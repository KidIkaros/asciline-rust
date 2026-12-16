//! The encoder's side of the rate control trait on a stream with spatial
//! layers (`plugged_rate.rs` drives single-layer streams): what a plugged
//! controller is asked and told per temporal unit, generally (nothing here
//! knows which controller it drives).
//!
//! Per input (`spatial_encode.rs`): `advance` once; the hold test (frame
//! hold reads the controller's view of the layer it probes); the encoder's
//! queue drains; `plan_unit` once, before any layer is analysed, with the
//! due layers' drop permissions ([`Encoder::plugged_unit_plan`]), its
//! answer clamped by `kept_prefix` and committed once (0: the input is
//! dropped and closes); then each kept picture bottom up:
//! `compute` ([`Encoder::plugged_compute_spatial`]), its codings and
//! `Trial`s (the single-layer retry, `plugged_rate.rs`), and one `Kept`
//! before the next picture's `compute`.
//!
//! Accounting: the encoder's queue (`plugged_strict.rs`) is charged with
//! each kept picture's bits at its `Kept`, and with the container's exact
//! bits (VP9's superframe index or escape byte) at the unit's last one
//! (`KeptStats::container_bits`), so the queue holds what is transmitted.
//! A strict picture's hard room is the queue's room less the most the
//! container can still add (each size field of the index sized for the
//! room, the lone picture's ending unknown): it reserves at most a byte
//! more than the container takes on a lone picture and three bytes per
//! picture on several, a bounded conservative difference. Statistics count
//! units, not pictures (`plugged_stats.rs`).

use super::Encoder;
use super::picture_coding::bit_count;
use super::plugged_rate::complexity;
use super::spatial_encode::SpatialReferenceStats;
use crate::backend::{CodecBackend, FrameType};
use crate::rate_control::RateControlConfig;
use crate::rate_control::api::{
    FrameKind, FrameParams, KeyCause, LayerDue, PictureIds, RateControl, ReceiverReport,
    ReferenceAreas, kept_prefix,
};
use crate::rate_control::default_controller::spatial::SpatialUnitDrop;
use crate::spatial::{MAX_SPATIAL_LAYERS, SpatialLayerPlan, TemporalUnitPlan};
use nc_analysis::FrameAnalysis;
use nc_common::{Picture, SourceFetch};
use std::collections::VecDeque;

/// Bits per byte of the container.
const BITS_PER_BYTE: u64 = 8;

/// Coded temporal units whose pictures' ids a receiver report can still
/// name ([`UnitPictures`]): reports come per RTCP packet, about a second
/// late at most; 256 units is eight seconds at 30 fps.
const REPORTED_UNITS: usize = 256;

/// The ids the latest coded temporal units gave their spatial pictures, so
/// a receiver report naming a unit and a layer reaches the controller as
/// the picture's own id (`ReceiverReport`, "Event identity").
#[derive(Clone, Debug, Default)]
pub(super) struct UnitPictures(VecDeque<(u64, [Option<u64>; MAX_SPATIAL_LAYERS])>);

impl UnitPictures {
    /// Unit `plan` was committed.
    fn record(&mut self, plan: &TemporalUnitPlan) {
        if self.0.len() == REPORTED_UNITS {
            self.0.pop_front();
        }
        let mut ids = [None; MAX_SPATIAL_LAYERS];
        for layer in plan.layer_plans() {
            ids[usize::from(layer.spatial_id)] = Some(layer.picture_index);
        }
        self.0.push_back((plan.tu_index, ids));
    }

    /// The ids of unit `tu_index`'s pictures (`None` for a unit not coded or
    /// too old): layer `spatial`'s alone, or all of them.
    fn pictures(&self, tu_index: u64, spatial: Option<u8>) -> impl Iterator<Item = u64> + '_ {
        self.0
            .iter()
            .filter(move |(tu, _)| *tu == tu_index)
            .flat_map(|(_, ids)| ids.iter().enumerate())
            .filter(move |(sid, _)| spatial.is_none_or(|s| usize::from(s) == *sid))
            .filter_map(|(_, id)| *id)
    }
}

/// The spatial temporal unit being coded under a plugged controller.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PluggedUnit {
    /// Pictures the unit codes (as committed) and how many were kept so far,
    /// with their payload lengths, bytes.
    pictures: usize,
    lengths: [usize; MAX_SPATIAL_LAYERS],
    kept: usize,
    /// Why the unit is a key (`None` for an inter unit).
    key_cause: Option<KeyCause>,
    /// The unit's kept bits so far (payload and container), the sum of its
    /// pictures' forecasts (`None` once one has none), and the strict
    /// queue's room before the unit: its statistics, counted per unit.
    bits: u64,
    forecast: Option<f64>,
    room_before: u64,
    /// The facts of the picture about to be reported kept, noted by
    /// [`Encoder::note_plugged_spatial_kept`].
    pending: Option<SpatialKept>,
    /// The container bytes charged with the unit's last picture (checked
    /// against the packer's own delta when the unit is packed).
    container_bytes: usize,
}

/// What the encoder adds to a spatial picture's `Kept`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SpatialKept {
    pub(super) reference_areas: Option<ReferenceAreas>,
    pub(super) container_bits: u64,
}

/// When a kept picture's statistics are counted
/// ([`Encoder::take_plugged_spatial_kept`]).
#[derive(Clone, Copy, Debug)]
pub(super) enum KeptCount {
    /// A single-layer stream's picture: counted as it is.
    Picture,
    /// A spatial unit's picture before its last: counted with the unit.
    InUnit,
    /// A spatial unit's last picture: the unit is counted, as one.
    Unit(UnitTotals),
}

/// A unit's totals for its statistics, at its last kept picture.
#[derive(Clone, Copy, Debug)]
pub(super) struct UnitTotals {
    pub(super) bits: u64,
    pub(super) forecast: Option<f64>,
    pub(super) room_before: u64,
}

impl PluggedUnit {
    /// The bytes the container may still add to a unit whose pictures not
    /// yet kept can take at most `room_bytes` each (`overhead`: the
    /// backend's exact count, given the lengths and an unknown ending).
    fn container_reserve(
        &self,
        room_bytes: usize,
        overhead: impl Fn(&[usize], Option<u8>) -> usize,
    ) -> usize {
        let mut lengths = self.lengths;
        for length in &mut lengths[self.kept..self.pictures] {
            *length = room_bytes;
        }
        overhead(&lengths[..self.pictures], None)
    }
}

impl<B: CodecBackend> Encoder<B> {
    /// The spatial layer being coded (0 on a single-layer stream).
    pub(super) fn active_spatial_layer(&self) -> u8 {
        self.spatial.as_ref().map_or(0, |s| s.active_spatial_id)
    }

    /// The controller codes the stream's spatial layers at `config`: the
    /// layers' backends signal its peak rate (`SpatialSession::rate_config`).
    pub(super) fn note_plugged_spatial_config(&mut self, config: RateControlConfig) {
        if let Some(spatial) = self.spatial.as_mut() {
            spatial.rate_config = Some(config);
        }
    }

    /// Ask the plugged controller which of the input's due layers to code
    /// (`RateControl::plan_unit`), before any is analysed: the input is a
    /// scheduled key when `scheduled_key`. The answer is clamped
    /// ([`kept_prefix`]); 0 drops the whole input.
    pub(super) fn plugged_unit_plan(&mut self, scheduled_key: bool) -> SpatialUnitDrop {
        let spatial = self.spatial.as_ref().expect("spatial mode");
        let frame_drop = self.plugged.as_ref().is_some_and(|p| p.config.frame_drop);
        let mut due = [LayerDue {
            spatial: 0,
            droppable: false,
            protected_after: 0,
        }; MAX_SPATIAL_LAYERS];
        let mut count = 0;
        for sid in 0..spatial.config.layers {
            if !spatial.structure.layer_due(sid, scheduled_key) {
                break;
            }
            let droppable = frame_drop && spatial.structure.layer_is_droppable(sid, scheduled_key);
            due[count] = LayerDue {
                spatial: sid,
                droppable,
                protected_after: if droppable {
                    spatial.structure.layer_protected_after_next(sid)
                } else {
                    0
                },
            };
            count += 1;
        }
        let due = &due[..count];
        let Some(plugged) = self.plugged.as_mut() else {
            return SpatialUnitDrop::KeepLayers(spatial.config.layers);
        };
        match kept_prefix(due, plugged.control.plan_unit(due)) {
            0 => SpatialUnitDrop::Unit,
            kept => SpatialUnitDrop::KeepLayers(kept),
        }
    }

    /// The unit `plan` was committed (a key for `key_cause`): its pictures
    /// are coded next.
    pub(super) fn begin_plugged_unit(
        &mut self,
        plan: &TemporalUnitPlan,
        key_cause: Option<KeyCause>,
    ) {
        let Some(plugged) = self.plugged.as_mut() else {
            return;
        };
        plugged.unit_pictures.record(plan);
        plugged.unit = PluggedUnit {
            pictures: 1 + plan.upper.iter().flatten().count(),
            key_cause: key_cause.filter(|_| plan.key_unit),
            forecast: Some(0.),
            room_before: plugged.queue.room_bits(),
            ..PluggedUnit::default()
        };
        self.follow_layer_patterns(plan);
    }

    /// An adaptive structure decides each spatial layer's pattern apart
    /// (its own inheritance loss): when a layer of committed unit `plan`
    /// codes another pattern than its rows describe, the controller is
    /// configured with every layer's own rows before the unit's first
    /// `compute`. A layer not coded in the unit keeps its pattern.
    fn follow_layer_patterns(&mut self, plan: &TemporalUnitPlan) {
        let Some(spatial) = self.spatial.as_ref() else {
            return;
        };
        let configured = [spatial.config.temporal_layers; MAX_SPATIAL_LAYERS];
        let Some(plugged) = self.plugged.as_ref() else {
            return;
        };
        let current = plugged.layer_patterns.unwrap_or(configured);
        let mut patterns = current;
        for layer in plan.layer_plans() {
            patterns[usize::from(layer.spatial_id)] = layer.references.position.pattern_layers();
        }
        if patterns == current {
            return;
        }
        let (config, pattern) = (plugged.config, plugged.active_pattern);
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.layer_patterns = Some(patterns);
        }
        let rate_config = self.plugged_rate_config(&config, pattern);
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.control.configure(&rate_config);
        }
    }

    /// Ask the plugged controller to decide the active layer's picture
    /// `plan`, which restarts its layer when `restart`, with its analysis
    /// `analysis`. Spatial pictures are never droppable (drops were decided
    /// per unit), so their `protected_after` is 0.
    pub(super) fn plugged_compute_spatial(
        &mut self,
        plan: &SpatialLayerPlan,
        restart: bool,
        analysis: Option<&FrameAnalysis>,
    ) {
        let Some(room_bits) = self.plugged.as_ref().map(|p| p.queue.room_bits()) else {
            return;
        };
        let references = plan.references;
        let intra = plan.frame_type == FrameType::Key;
        let inheritance_strength = self.inheritance_strength(analysis, &references);
        // The schedule's own horizon (`Encoder::key_horizon`), read once the
        // unit is recorded, in the layer's pictures: a late periodic key
        // counts to the deadline it has not served, a requested one a period.
        let frames_to_next_key = self
            .spatial_frames_to_next_key(plan.spatial_id)
            .map(|frames| u32::try_from(frames).unwrap_or(u32::MAX));
        let room_bytes = usize::try_from(room_bits / BITS_PER_BYTE).unwrap_or(usize::MAX);
        // A layered spatial picture's place in its temporal pattern, as a
        // layered single-layer picture's (`plugged_cadence`: position,
        // period, base on T0); none on a restart, nor on a flat layer (the
        // single-layer flat cadence is that stream's own, not a layer's).
        let cadence = (!restart && references.position.layers > 1)
            .then(|| self.plugged_cadence(plan.layer_frame_index, references.position))
            .flatten();
        let Some(mut plugged) = self.plugged.take() else {
            return;
        };
        let reserve = plugged.unit.container_reserve(room_bytes, |lengths, last| {
            self.backend.spatial_unit_overhead_bytes(lengths, last)
        });
        let size = (self.layer.width, self.layer.height);
        let blocks = plugged
            .blocks
            .stats(analysis, size, self.block_quantizer_grid());
        let mut referenced = plan.referenced_pictures.iter();
        let frame = FrameParams {
            kind: if restart {
                FrameKind::Key
            } else {
                FrameKind::Inter
            },
            spatial: plan.spatial_id,
            temporal: plan.temporal_id,
            referenced: !references.is_disposable(),
            droppable: false,
            protected_after: 0,
            scene_change: false,
            key_cause: restart.then(|| {
                // An enhancement repair is requested (a receiver's loss);
                // a key unit's pictures share its cause.
                plugged.unit.key_cause.unwrap_or(KeyCause::Requested)
            }),
            frames_to_next_key,
            repeat: false,
            hold: None,
            cadence,
            complexity: complexity(analysis, references.reference.distance, self.layer.width),
            reference_step: plugged.slot_steps[references.reference.slot].filter(|_| !intra),
            hard_room_bits: plugged.strict.then(|| {
                let reserve = BITS_PER_BYTE * reserve as u64;
                plugged.queue.room_bits().saturating_sub(reserve)
            }),
            blocks,
            // The plan's own pictures, not reference distances: the
            // inter-layer secondary is at distance 0.
            ids: PictureIds {
                picture: plan.picture_index,
                primary: referenced.next().filter(|_| !intra),
                secondary: referenced.next(),
            },
            inheritance_strength,
            // A forced quantizer is refused on a spatial stream
            // (`Encoder::force_next_quantizer`).
            forced: None,
        };
        (plugged.hard_room, plugged.ids) = (frame.hard_room_bits, Some(frame.ids));
        let dropped = self.plugged_decide(&mut plugged, &frame, analysis);
        debug_assert!(!dropped, "a picture that is not droppable is never dropped");
        self.plugged = Some(plugged);
    }

    /// The active layer's reference counters before its picture is coded,
    /// on a picture that counts them (one coded with the lower layer as a
    /// reference): a re-code restores them, so their change is the kept
    /// coding's (`KeptStats::reference_areas`).
    pub(super) fn spatial_reference_counters(&self) -> Option<SpatialReferenceStats> {
        let spatial = self.spatial.as_ref()?;
        spatial
            .coding_inter_layer_step
            .map(|step| spatial.step_ref_stats[step])
    }

    /// The active layer's picture `plan` (restarting its layer when
    /// `restart`) was kept: its payload `data` at native quantizer `coded`,
    /// coded with the reference counters at `before`, from its analysis
    /// `analysis` and reconstructed as `picture`. Tell the plugged
    /// controller (`Feedback::Kept`); nothing without one.
    pub(super) fn plugged_kept_spatial(
        &mut self,
        (plan, restart): (&SpatialLayerPlan, bool),
        (data, coded, before): (&[u8], u32, Option<SpatialReferenceStats>),
        analysis: Option<&FrameAnalysis>,
        picture: (&mut SourceFetch<'_>, &Picture),
    ) {
        if self.plugged.is_none() {
            return;
        }
        let areas = self.plugged_reference_areas(before);
        self.note_plugged_spatial_kept(data, areas);
        let base_inter = !restart && plan.temporal_id == 0;
        self.plugged_kept(
            (bit_count(data), coded),
            (plan.references.refresh, base_inter),
            analysis,
            Some(picture),
        );
    }

    /// The active layer's picture was kept as `data` (its payload), with the
    /// reference counters `areas` of its kept coding: note what its `Kept`
    /// carries ([`SpatialKept`]): on the unit's last picture, the
    /// container's exact bits.
    fn note_plugged_spatial_kept(&mut self, data: &[u8], areas: Option<SpatialReferenceStats>) {
        let Some(plugged) = self.plugged.as_ref() else {
            return;
        };
        let unit = &plugged.unit;
        let mut lengths = unit.lengths;
        lengths[unit.kept] = data.len();
        let kept = unit.kept + 1;
        let container_bytes = if kept == unit.pictures {
            self.backend
                .spatial_unit_overhead_bytes(&lengths[..kept], data.last().copied())
        } else {
            0
        };
        let Some(plugged) = self.plugged.as_mut() else {
            return;
        };
        let unit = &mut plugged.unit;
        (unit.lengths, unit.kept, unit.container_bytes) = (lengths, kept, container_bytes);
        unit.pending = Some(SpatialKept {
            reference_areas: areas.map(|a| ReferenceAreas {
                lower_layer: a.inter_layer_area,
                temporal: a.temporal_area,
                intra: a.intra_area,
            }),
            container_bits: BITS_PER_BYTE * container_bytes as u64,
        });
    }

    /// The container bytes charged with the unit just coded (0 without a
    /// plugged controller): what the packer must have added.
    pub(super) fn plugged_container_bytes(&self) -> Option<usize> {
        self.plugged.as_ref().map(|p| p.unit.container_bytes)
    }

    /// The picture about to be reported kept took `bits` of payload (its
    /// decision forecast `forecast`): the facts of its `Kept` noted for it
    /// (none on a single-layer stream), and how its statistics are counted.
    pub(super) fn take_plugged_spatial_kept(
        &mut self,
        bits: u64,
        forecast: Option<f64>,
    ) -> (SpatialKept, KeptCount) {
        let Some(plugged) = self.plugged.as_mut().filter(|_| self.spatial.is_some()) else {
            return (SpatialKept::default(), KeptCount::Picture);
        };
        let unit = &mut plugged.unit;
        let kept = unit.pending.take().unwrap_or_default();
        unit.bits += bits + kept.container_bits;
        unit.forecast = unit.forecast.zip(forecast).map(|(sum, f)| sum + f);
        let count = if unit.kept == unit.pictures {
            KeptCount::Unit(UnitTotals {
                bits: unit.bits,
                forecast: unit.forecast,
                room_before: unit.room_before,
            })
        } else {
            KeptCount::InUnit
        };
        (kept, count)
    }

    /// Pass the receiver's report on unit `tu_index` (layer `spatial`, or the
    /// whole unit) to the plugged controller, as `report` of each picture's
    /// own id; on a single-layer stream the unit's index is its picture's
    /// id. Nothing for a unit not coded, or older than [`REPORTED_UNITS`].
    pub(super) fn report_unit_to_plugged(
        &mut self,
        tu_index: u64,
        spatial: Option<u8>,
        report: fn(u64) -> ReceiverReport,
    ) {
        let Some(plugged) = self.plugged.as_mut() else {
            return;
        };
        if self.spatial.is_none() {
            plugged.control.receiver_report(report(tu_index));
            return;
        }
        let pictures: Vec<u64> = plugged.unit_pictures.pictures(tu_index, spatial).collect();
        for picture in pictures {
            plugged.control.receiver_report(report(picture));
        }
    }

    /// Frame hold's refinement reading of a unit output at layer `output`:
    /// the controller's view of that layer (its inter budget and level),
    /// else the mean unit and the layer's own inter level; `None` without a
    /// plugged controller.
    pub(super) fn plugged_unit_hold_reading(&self, output: u8) -> Option<(f64, Option<u32>)> {
        let plugged = self.plugged.as_ref()?;
        let level = self.plugged_inter_level_of(output);
        let budget = plugged.control.hold_view_of(output).map_or_else(
            || plugged.config.target_bps as f64 / self.nominal_fps().max(f64::MIN_POSITIVE),
            |view| view.inter_bits,
        );
        Some((budget, level))
    }

    /// Which picture a kept enhancement coding predicted from, from the
    /// reference counters before (`before`) and after it, on a picture that
    /// counts them (one coded with the lower layer as a reference).
    fn plugged_reference_areas(
        &self,
        before: Option<SpatialReferenceStats>,
    ) -> Option<SpatialReferenceStats> {
        let spatial = self.spatial.as_ref()?;
        let step = spatial.coding_inter_layer_step?;
        let before = before?;
        let now = spatial.step_ref_stats[step];
        Some(SpatialReferenceStats {
            temporal_area: now.temporal_area - before.temporal_area,
            inter_layer_area: now.inter_layer_area - before.inter_layer_area,
            intra_area: now.intra_area - before.intra_area,
            ..SpatialReferenceStats::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_container_reserve_sizes_the_pictures_to_come_at_the_room() {
        let unit = PluggedUnit {
            pictures: 3,
            lengths: [300, 0, 0],
            kept: 1,
            ..PluggedUnit::default()
        };
        let overhead = |lengths: &[usize], last: Option<u8>| {
            assert_eq!(last, None);
            lengths.iter().max().map_or(0, |&max| max + lengths.len())
        };
        // The two pictures to come at the 1,000 bytes of room each.
        assert_eq!(unit.container_reserve(1_000, overhead), 1_003);
    }
}
