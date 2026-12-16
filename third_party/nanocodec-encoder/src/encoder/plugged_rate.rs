//! The encoder's side of the rate control trait (`rate_control/api.rs`):
//! the frame loop talks to rate control only through [`RateControl`]
//! (whichever controller `rate.controller` built or the caller installed;
//! the `plugged` names of this module and its siblings say so):
//! - `configure` when rate control is set and on every rate, frame rate or
//!   picture size change;
//! - `advance` once per input (held, dropped or coded) with the time since
//!   the preceding one;
//! - `compute` once the input's structure is scheduled and its pre-analysis
//!   measured, before the structure is committed, so a drop is honoured
//!   there: the analyzer, which kept what the input's analysis replaced,
//!   forgets it (`Analyzer::undo_analysis`), and no structure, key clock or
//!   long-term reference state has moved (those advance in
//!   `decide_structure`, after the decision);
//! - `feedback`: a `Trial` for each coding over the decision's `max_bits`,
//!   then one `Kept` with the bits and step of the coding kept (a coded
//!   repeat included).
//!
//! The encoder maps steps onto the codec: it clamps a step to the
//! configured range, rounds it to the nearest native quantizer, re-codes
//! only at a strictly coarser one and stops at the coarsest, and at most
//! [`MAX_CODINGS`] times.
//!
//! What the encoder does and does not do for a controller:
//! - base-MC concentration and first-key refinement: the controller's own
//!   features (`api.rs`); the start-up look-ahead is not read by rate
//!   control;
//! - in-frame steering (`in_frame_rate.rs`): the encoder's, run from the
//!   decision's room and forecast for a controller that returns block maps
//!   (`plugged_steering.rs`);
//! - QP cadence and layer ladder offsets: off, the controller owns each
//!   picture's step (`FrameParams::temporal` names the layer);
//! - still refinement's rate part, skip budget, quality floor, rate window
//!   ledger: off;
//! - receiver reports (`receiver_reports.rs`): passed on as they arrive
//!   (`RateControl::receiver_report`), a loss-rate hint given before the
//!   controller was installed included; loss-aware CBR is the controller's;
//! - strict buffer: the encoder's own bucket (`plugged_strict.rs`) sets
//!   `FrameParams::hard_room_bits` and re-codes until a picture fits it;
//! - frame hold: held inputs reach the controller as `advance` only; its spare-budget refinement reads the fullness of
//!   the encoder's own queue (`plugged_strict.rs`) and hears every coding;
//! - temporal structure: the controller chooses it at each decision point
//!   (`plugged_structure.rs`); `RateConfig::layers` carries the chosen
//!   pattern's rows at main's measured per-picture split
//!   ([`picture_weights`]), not yet configurable;
//! - `FrameParams::scene_change`: always false (the encoder runs no
//!   scene-cut test);
//! - spatial layers: per temporal unit (`plugged_spatial.rs`);
//! - `--qp-replay`: the controller is told the forced step before it
//!   decides (`FrameParams::forced`); the picture is coded at it, never
//!   re-coded, and reported to the controller as kept at that step;
//! - the rate statistics and the misprediction watch: the encoder's own
//!   counts (`plugged_stats.rs`).
//!
//! The controller is always wrapped in [`Traced`], which forwards every call
//! unchanged and keeps an independent record and gross-failure warnings
//! (`rate_control/traced.rs`): the `--rate-log` is written from its rows ([`Encoder::take_rate_trace_row`]).

use super::frame_schedule::cadence_motion_hint;
use super::plugged_blocks::{KeptPicture, PluggedBlocks, picture_cells};
use super::plugged_layers::TemporalRows;
use super::plugged_spatial::{PluggedUnit, UnitPictures};
use super::plugged_stats::PluggedStats;
use super::plugged_steering::PluggedSteering;
use super::plugged_strict::{StrictQueue, step_to_fit};
use super::plugged_structure::PluggedStructure;
use super::{EncodedFrame, Encoder, FrameSchedule, FrameStart};
use crate::aq::BlockAq;
use crate::backend::{CodecBackend, FrameType};
use crate::layer::LayerPosition;
use crate::qp_cadence::nearest_quantizer;
use crate::rate_control::api::{
    Attempt, CodeDecision, Complexity, ComplexityValues, Decision, DropPolicy, Feedback,
    ForcedStep, FrameKind, FrameParams, KeptStats, KeyCause, LayerBudget, Measurements, PictureIds,
    RateConfig, RateControl, ReceiverReport, TemporalPattern,
};
use crate::rate_control::api::{
    CodedShares, CodingIntent, HoldView, KeptErrors, KeptLeaves, RealisedOffsets,
};
use crate::rate_control::traced::{InputRow, TraceCounts, Traced, Warning};
use crate::rate_control::{ForcedQuantizer, RateControlConfig, RunningStillness};
use crate::reference_refinement::RefineTools;
use crate::spatial::MAX_SPATIAL_LAYERS;
use crate::structure::FrameReferences;
use nc_analysis::FrameAnalysis;
use nc_analysis::link::{MAX_REFERENCE_SLOTS, SlotMask};
use nc_common::{Picture, SourceFetch};
use std::time::Duration;

/// Codings of one picture at most (the first and its re-codes), whatever
/// the implementation answers: a guard against one that never settles.
const MAX_CODINGS: u32 = 4;

/// Milliseconds per second, for buffer sizes given in milliseconds.
const MS_PER_SECOND: u64 = 1000;

/// The drop policy the caller's `--frame-drop` asks for: drop only with
/// the queue over 90 % of the buffer, at most two inputs in a row (libvpx's
/// RTC examples use a 30 % level threshold; this is the plain overflow
/// guard).
const DROP_POLICY: DropPolicy = DropPolicy {
    below_queue_share: 0.1,
    max_consecutive: 2,
};

/// A rate controller driven through the trait, and the picture in hand.
pub(super) struct PluggedRate {
    pub(super) control: Traced<Box<dyn RateControl>>,
    /// The caller's settings, kept to re-send on a frame rate or size change.
    pub(super) config: RateControlConfig,
    /// Whether an input has been seen (the first advances by zero).
    started: bool,
    /// The interval of the input in hand (what the encoder's queue drains).
    pub(super) elapsed: Duration,
    /// The pattern of the structure being coded (an adaptive stream
    /// switches between flat and layered): the rows last configured.
    pub(super) active_pattern: TemporalPattern,
    /// The controller's structure and cadence choices (`plugged_structure.rs`).
    pub(super) structure: PluggedStructure,
    /// The picture being coded: its room (`CodeDecision::max_bits`) and
    /// the native quantizer of its latest coding.
    pub(super) max_bits: Option<f64>,
    pub(super) quantizer: Option<u32>,
    /// The picture's target and forecast (`CodeDecision::target_bits`,
    /// `forecast_bits`), when given.
    pub(super) target_bits: Option<f64>,
    pub(super) forecast_bits: Option<f64>,
    /// The quantizer `--qp-replay` imposed on the picture being coded
    /// (`Encoder::force_next_quantizer`), with its level, both clamped to the
    /// stream's range (`clamped_force`): never re-coded.
    pub(super) forced: Option<ForcedQuantizer>,
    /// The running static share of the inter pictures planned.
    stillness: RunningStillness,
    /// The planned quantizer of the last base-layer inter picture kept (its
    /// re-codes included): the controller's inter level as the encoder saw
    /// it, which the encoder's own thresholds read as the inter level
    /// (`Encoder::reuse_sample_step`);
    /// one per spatial layer, indexed by its id.
    inter_level: [Option<u32>; MAX_SPATIAL_LAYERS],
    /// The step (sample levels) of the picture each reference slot holds
    /// (`FrameParams::reference_step`).
    pub(super) slot_steps: [Option<f64>; MAX_REFERENCE_SLOTS],
    /// The block state (`plugged_blocks.rs`): the grid handed with each
    /// analysed picture, the controller's map, the kept coding's refreshed
    /// cells.
    pub(super) blocks: PluggedBlocks,
    /// Whether the controller returns block maps
    /// (`RateControl::returns_block_maps`): the stream's block-quantizer
    /// syntax is set up for them.
    pub(super) returns_maps: bool,
    /// The extra work the controller asked for (`RateControl::measurements`).
    measurements: Measurements,
    /// The block-quantizer syntax to set up at the next key, for a
    /// controller installed mid-stream whose declaration the syntax in
    /// force does not match (`Encoder::stage_block_syntax`).
    pending_syntax: Option<bool>,
    /// The picture being coded and its references (`FrameParams::ids`),
    /// for its kept leaves.
    pub(super) ids: Option<PictureIds>,
    /// What the controller asked of the picture being coded, kept through
    /// its re-codes.
    asked: PictureAsk,
    /// The tools a reference-refining picture is coded with
    /// (`reference_refinement.rs`), from the stream's settings.
    refine_tools: Option<RefineTools>,
    /// The encoder's own bucket (`plugged_strict.rs`), kept whatever the
    /// settings: frame hold's spare-budget refinement reads its fullness,
    /// and with `strict_buffer` (`strict`) it sets the hard room of the
    /// picture being coded.
    pub(super) queue: StrictQueue,
    pub(super) strict: bool,
    pub(super) hard_room: Option<u64>,
    /// In-frame steering's state of the picture being coded
    /// (`plugged_steering.rs`).
    pub(super) steering: PluggedSteering,
    /// The kept picture's luma MSE where the encoder measured it
    /// (`KeptStats::luma_mse`, noted by [`Encoder::note_plugged_luma_mse`]).
    luma_mse: Option<f64>,
    /// The kept picture's noise-skipped share (`KeptStats::noise_skipped_share`,
    /// noted by [`Encoder::note_plugged_noise_skip`]).
    noise_skipped_share: Option<f64>,
    /// The block-data bits of the picture's last coding, noted where the
    /// controller asked (`Measurements::coded_shares`): with the backend's
    /// skip share, read when the picture is kept, `KeptStats::coded`.
    block_bits: Option<f64>,
    /// The encoder's own counts of the stream (`plugged_stats.rs`).
    pub(super) stats: PluggedStats,
    /// The key interval last configured (`RateConfig::key_period`).
    key_period: Option<u32>,
    /// The spatial temporal unit being coded, and the picture ids of the
    /// latest ones (`plugged_spatial.rs`).
    pub(super) unit: PluggedUnit,
    pub(super) unit_pictures: UnitPictures,
    /// Each spatial layer's temporal pattern, in temporal layers, as its
    /// rows were last configured (`plugged_spatial.rs`); `None`: the
    /// stream's configured count.
    pub(super) layer_patterns: Option<[u8; MAX_SPATIAL_LAYERS]>,
}

/// What a controller asked of the picture being coded
/// ([`Decision::Code`]), kept through its re-codes.
#[derive(Clone, Copy, Debug, Default)]
struct PictureAsk {
    /// What it is coded for (`CodeDecision::intent`).
    intent: CodingIntent,
    /// Whether its kept leaves are reported
    /// (`CodeDecision::record_leaves`).
    record_leaves: bool,
    /// Whether its kept coding's luma MSE is measured
    /// (`CodeDecision::picture_mse`).
    picture_mse: bool,
    /// Its place among the base layer's cadence anchors
    /// (`CodeDecision::cadence_anchor`).
    cadence_anchor: Option<bool>,
}

impl PluggedRate {
    /// The bits past which the picture being coded is coded again: the
    /// smaller of the decision's room and the encoder's hard room (`None`:
    /// neither).
    pub(super) fn recode_room(&self) -> Option<f64> {
        let hard = self.hard_room.map(|bits| bits as f64);
        match (self.max_bits, hard) {
            (Some(soft), Some(hard)) => Some(soft.min(hard)),
            (soft, hard) => soft.or(hard),
        }
    }
}

impl std::fmt::Debug for PluggedRate {
    // The controller is opaque: an implementation need not be `Debug`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluggedRate")
            .field("config", &self.config)
            .field("max_bits", &self.max_bits)
            .field("quantizer", &self.quantizer)
            .finish_non_exhaustive()
    }
}

/// Why the key at input `index` is coded: the stream's first, the
/// schedule's (`on_schedule`), or any other request.
fn key_cause(index: u64, on_schedule: bool) -> KeyCause {
    if index == 0 {
        KeyCause::First
    } else if on_schedule {
        KeyCause::Periodic
    } else {
        KeyCause::Requested
    }
}

/// The opaque ids (`PictureIds`) of the picture `index` and of the pictures
/// its `references` name (none for a key): the structure's index and its
/// reference distances, which a dropped picture can leave gaps in.
fn picture_ids(index: u64, key: bool, references: &FrameReferences) -> PictureIds {
    let back = |distance: u32| index.checked_sub(u64::from(distance));
    PictureIds {
        picture: index,
        primary: (!key)
            .then(|| back(references.reference.distance))
            .flatten(),
        secondary: references
            .secondary
            .filter(|_| !key)
            .and_then(|link| back(link.distance)),
    }
}

/// The input's pre-analysis as the trait's complexity view (zeros and
/// `None` without an analysis: a picture below the analysis pyramid's
/// minimum size, or a repeat frame, which is not analysed), for a picture
/// `distance` pictures after its reference on a picture `width` samples
/// wide: its block sums are made only where the controller reads them.
pub(super) fn complexity(
    analysis: Option<&FrameAnalysis>,
    distance: u32,
    width: usize,
) -> Complexity<'_> {
    let Some(analysis) = analysis else {
        return Complexity::from_values(ComplexityValues::default());
    };
    // Scene: how does the camera move, and how much of the change does
    // motion compensation remove? The QP cadence's motion gate's own
    // reading (`cadence_motion_hint`: the camera at any distance, the share
    // only at distance 1), measured in f32: the casts back are exact.
    let motion = cadence_motion_hint(analysis.scene(), distance, width).map(|m| {
        (
            m.camera_motion as f32,
            m.compensable.map(|share| share as f32),
        )
    });
    Complexity::measured(analysis, motion)
}

impl<B: CodecBackend> Encoder<B> {
    /// Start (or re-configure) `control`, with the refinement tools its
    /// refining pictures are planned with, or the plugged controller in
    /// place when `control` is `None`, with the caller's `config`.
    pub(super) fn set_plugged_rate_control(
        &mut self,
        control: Option<(Box<dyn RateControl>, Option<RefineTools>, PluggedStats)>,
        config: RateControlConfig,
    ) {
        let active_pattern = self.plugged.as_ref().map_or_else(
            || {
                TemporalPattern::of_layers(self.structure.stream_layers())
                    .unwrap_or(TemporalPattern::Flat)
            },
            |p| p.active_pattern,
        );
        let rate_config = self.plugged_rate_config(&config, active_pattern);
        let fresh = control.is_some();
        let plugged = match (self.plugged.take(), control) {
            (_, Some((control, refine_tools, stats))) => PluggedRate {
                blocks: PluggedBlocks::default(),
                returns_maps: control.returns_block_maps(),
                measurements: control.measurements(),
                pending_syntax: None,
                ids: None,
                asked: PictureAsk::default(),
                refine_tools,
                control: Traced::new(control),
                config,
                started: false,
                elapsed: Duration::ZERO,
                active_pattern,
                structure: PluggedStructure::default(),
                max_bits: None,
                quantizer: None,
                target_bits: None,
                forecast_bits: None,
                forced: None,
                stillness: RunningStillness::default(),
                inter_level: [None; MAX_SPATIAL_LAYERS],
                unit: PluggedUnit::default(),
                unit_pictures: UnitPictures::default(),
                layer_patterns: None,
                slot_steps: [None; MAX_REFERENCE_SLOTS],
                queue: StrictQueue::new(&rate_config),
                strict: config.strict_buffer,
                hard_room: None,
                steering: PluggedSteering::default(),
                luma_mse: None,
                noise_skipped_share: None,
                block_bits: None,
                stats,
                key_period: rate_config.key_period,
            },
            (Some(plugged), None) => PluggedRate { config, ..plugged },
            (None, None) => return,
        };
        let plugged = self.plugged.insert(plugged);
        if !fresh {
            plugged.queue.reconfigure(&rate_config);
        }
        plugged.strict = config.strict_buffer;
        plugged.key_period = rate_config.key_period;
        plugged.control.set_logged(self.rate_trace);
        plugged.control.set_warned(self.rate_trace_warnings);
        plugged.control.configure(&rate_config);
        if fresh {
            // A hint given before the controller was installed holds for it
            // too: the caller need not order the two calls.
            if let Some(rate) = self.packet_loss_rate {
                plugged
                    .control
                    .receiver_report(ReceiverReport::PacketLossRate(rate));
            }
            let returns_maps = plugged.returns_maps;
            if self.next_index == 0 {
                self.set_up_block_syntax(returns_maps);
            } else {
                let pending = self.stage_block_syntax(returns_maps);
                if let Some(plugged) = self.plugged.as_mut() {
                    plugged.pending_syntax = pending;
                }
            }
        }
        self.backend.set_rate_control_enabled(true);
    }

    /// Set the block-quantizer syntax of a new coded sequence (a new
    /// backend, `set_resolution`) up for the plugged controller's
    /// declaration, before its first header: a fresh backend carries the
    /// preset's syntax, not the controller's.
    pub(super) fn set_up_plugged_block_syntax(&mut self) {
        let Some(plugged) = self.plugged.as_mut() else {
            return;
        };
        plugged.pending_syntax = None;
        let returns_maps = plugged.returns_maps;
        self.set_up_block_syntax(returns_maps);
    }

    /// The inheritance's base-picture strength for the picture `analysis`
    /// describes, predicting through `references`
    /// (`FrameParams::inheritance_strength`): given to the controller with
    /// each picture before its plan (`Encoder::frame_plan`).
    pub(super) fn inheritance_strength(
        &self,
        analysis: Option<&FrameAnalysis>,
        references: &FrameReferences,
    ) -> Option<f64> {
        // Scene: how does the picture move (the inheritance's motion backoff)?
        let motion = analysis.and_then(|a| {
            cadence_motion_hint(a.scene(), references.reference.distance, self.layer.width)
        });
        self.inherited_depth(motion)
    }

    /// A key starts the sequence a staged syntax change waited for
    /// (`Encoder::stage_block_syntax`): make it.
    fn apply_staged_block_syntax(&mut self) {
        if let Some(returns_maps) = self.plugged.as_mut().and_then(|p| p.pending_syntax.take()) {
            self.set_up_block_syntax(returns_maps);
        }
    }

    /// The picture just coded is picture `index` (a `key` or not), coded
    /// with its final `references`: the ids its kept leaves report (the
    /// picture's `FrameParams::ids` came from the plan before its analysis,
    /// which may still have withdrawn or added the secondary).
    pub(super) fn note_plugged_coded_references(
        &mut self,
        index: u64,
        key: bool,
        references: &FrameReferences,
    ) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.ids = Some(picture_ids(index, key, references));
        }
    }

    /// The tools of the picture being coded when the plugged controller
    /// asked for it to refine a reference (`CodingIntent::RefineReference`)
    /// and the stream configures any (`reference_refinement.rs`).
    pub(super) fn plugged_refine_tools(&self) -> Option<RefineTools> {
        self.plugged
            .as_ref()
            .filter(|p| p.asked.intent == CodingIntent::RefineReference)
            .and_then(|p| p.refine_tools)
    }

    /// Whether the plugged controller asked for the kept leaves of the
    /// picture being coded (`CodeDecision::record_leaves`).
    pub(super) fn plugged_leaves_requested(&self) -> bool {
        self.plugged.as_ref().is_some_and(|p| p.asked.record_leaves)
    }

    /// Whether the plugged controller asked for the luma MSE of the picture
    /// being coded (`CodeDecision::picture_mse`).
    /// Whether the picture being coded is a base-layer picture the plugged
    /// controller codes like the ones around it, where it codes the base
    /// layer's cadence anchors finer (`CodeDecision::cadence_anchor`); false
    /// without a controller.
    pub(super) fn plugged_unboosted_base_layer(&self) -> bool {
        self.plugged
            .as_ref()
            .is_some_and(|p| p.asked.cadence_anchor == Some(false))
    }

    pub(super) fn plugged_mse_requested(&self) -> bool {
        self.plugged.as_ref().is_some_and(|p| p.asked.picture_mse)
    }

    /// The extra work the plugged controller asked for (none without one).
    pub(super) fn plugged_measurements(&self) -> Measurements {
        self.plugged
            .as_ref()
            .map_or_else(Measurements::default, |p| p.measurements)
    }

    /// Tell the plugged controller the key interval now in force
    /// (`RateConfig::key_period`) when it changed, at once. Only the
    /// controller is configured: the channel is unchanged, so the encoder's
    /// queue is left as it is, an overrun past the buffer included.
    pub(super) fn reconfigure_plugged_key_period(&mut self) {
        let key_period = self.periodic_key_interval();
        let Some(plugged) = self.plugged.as_ref().filter(|p| p.key_period != key_period) else {
            return;
        };
        let rate_config = self.plugged_rate_config(&plugged.config, plugged.active_pattern);
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.key_period = key_period;
            plugged.control.configure(&rate_config);
        }
    }

    /// Tell the plugged controller the frame rate or picture size now in
    /// force.
    pub(super) fn reconfigure_plugged_rate(&mut self) {
        if let Some(config) = self.plugged.as_ref().map(|p| p.config) {
            self.set_plugged_rate_control(None, config);
        }
    }

    /// The trait's view of the caller's `config` at the encoder's frame
    /// rate, picture size and quantizer range, coding `pattern`.
    pub(super) fn plugged_rate_config(
        &self,
        config: &RateControlConfig,
        pattern: TemporalPattern,
    ) -> RateConfig {
        // Every setting the caller gives is named here, none left to `..`
        // (review 2026-12-07: changes of `max_step`, `strict_buffer`, then
        // `keyframe_boost` reached no controller): each
        // has its form in the fields below, and all of them travel whole in
        // `requested`, the only form of the model tuning.
        let RateControlConfig {
            target_bps,
            peak_bps: _,
            buffer_ms,
            buffer_initial_ms,
            min_quantizer: _,
            max_quantizer: _,
            max_step: _,
            keyframe_boost: _,
            frame_drop,
            strict_buffer,
            // The controller's own choices read it (`requested`).
            compute_weight: _,
        } = *config;
        let bits_of = |ms: u32| target_bps * u64::from(ms) / MS_PER_SECOND;
        let buffer_bits = bits_of(buffer_ms);
        // `buffer_initial_ms` is the receiver's starting level: the rest of
        // the buffer is queued (`RateControlConfig::buffer_initial_ms`).
        let initial_queued_bits =
            buffer_initial_ms.map_or(0, |ms| buffer_bits.saturating_sub(bits_of(ms)));
        // The quantizer bounds, the codec's range where unset.
        let (low, high) = self.plugged_bounds(config);
        RateConfig {
            target_bps,
            // The effective peak, as the engine reads it: an unset
            // `--peak-bitrate` is twice the target, not the target.
            peak_bps: Some(config.peak_rate_bps()),
            buffer_bits,
            initial_queued_bits,
            optimal_queued_bits: None,
            frame_rate: self.nominal_rate,
            step_range: (self.plugged_step(low), self.plugged_step(high)),
            // `max_step`, measured in octaves.
            max_step_change: self.plugged_max_step_change(config),
            max_frame_bits: None,
            drop: frame_drop.then_some(DROP_POLICY),
            key_period: self.periodic_key_interval(),
            strict_buffer,
            layers: self
                .plugged_spatial_rows(
                    target_bps,
                    self.plugged.as_ref().and_then(|p| p.layer_patterns),
                )
                .unwrap_or_else(|| self.plugged_layers(target_bps, pattern)),
            requested: Some(*config),
        }
    }

    /// One row per temporal layer of `pattern`, at the encoder's intended
    /// split ([`TemporalRows::rows`]). The top layer carries the stream's top
    /// temporal id, as its pictures are signalled (`structure.rs`: an L1T2
    /// mini-GOP of a three-layer stream codes its leaf as T2).
    pub(super) fn plugged_layers(
        &self,
        target_bps: u64,
        pattern: TemporalPattern,
    ) -> Vec<LayerBudget> {
        let layers = pattern.layers();
        let top_id = if layers > 1 {
            self.structure.stream_layers().max(layers) - 1
        } else {
            0
        };
        TemporalRows {
            spatial: 0,
            size: (self.layer.width, self.layer.height),
            bps: target_bps,
            fps: self.nominal_fps(),
            layers,
            top_id,
        }
        .rows()
        .collect()
    }

    /// The quantizers the plugged controller's steps map onto: the codec's
    /// range within the caller's bounds and the quality ceiling
    /// (`plugged_config.rs`), past its coarsest by the engine's
    /// planning headroom when the caller sets no upper bound (a planned
    /// quantizer there is coded at the coarsest with a larger lambda,
    /// `FramePlan::lambda_scale`).
    fn plugged_bounds(&self, config: &RateControlConfig) -> (u32, u32) {
        let (low, high) = self.plugged_range(config);
        (self.plugged_quality_floor((low, high)), high)
    }

    /// [`Self::plugged_bounds`] before the quality ceiling: the range a
    /// forced quantizer is clamped to (`LevelEngine::force`: the caller's
    /// bounds, else the codec's with the planning headroom).
    fn plugged_range(&self, config: &RateControlConfig) -> (u32, u32) {
        let (low, high) = self.quantizer_bounds();
        let headroom = (self.rate_steps.len() - 1) as u32;
        let low = config.min_quantizer.map_or(low, |q| q.clamp(low, high));
        let high = config
            .max_quantizer
            .map_or(headroom, |q| q.clamp(low, high));
        (low, high)
    }

    /// The sample-level step of planned quantizer `quantizer` (headroom
    /// included).
    pub(super) fn plugged_step(&self, quantizer: u32) -> f64 {
        self.rate_steps[quantizer as usize] * self.backend.rate_model().sample_step_scale
    }

    /// The planned quantizer nearest sample-level `step`, within the bounds.
    fn plugged_quantizer_of(&self, config: &RateControlConfig, step: f64) -> u32 {
        let scale = self.backend.rate_model().sample_step_scale;
        let bounds = self.plugged_bounds(config);
        nearest_quantizer(&self.rate_steps, bounds, step / scale)
    }

    /// An input arrived at `interval` seconds after the preceding one
    /// (`None`: the nominal interval): the controller hears it before the
    /// input's hold decision, which may read its view (`hold_view`); the
    /// encoder's own queue drains at [`Self::drain_plugged_queue`].
    pub(super) fn plugged_advance(&mut self, interval: Option<f64>) {
        let nominal = Duration::from_micros(self.timeline.nominal_us().unsigned_abs());
        let Some(plugged) = self.plugged.as_mut() else {
            return;
        };
        let elapsed = if plugged.started {
            interval.map_or(nominal, Duration::from_secs_f64)
        } else {
            Duration::ZERO
        };
        plugged.started = true;
        plugged.elapsed = elapsed;
        plugged.control.advance(elapsed);
    }

    /// The encoder's own queue drains for the input's interval, after its
    /// hold decision, which reads the queue as the last picture left it.
    pub(super) fn drain_plugged_queue(&mut self) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.queue.drain(plugged.elapsed);
        }
        self.drain_plugged_stats();
    }

    /// Ask the plugged controller about the input `start` as `schedule`
    /// plans it, with its pre-analysis `analysis`: the dropped frame when
    /// it is to be dropped (its index and place given back, as a drop
    /// before analysis would). Otherwise the decided quantizer waits for
    /// [`Self::plugged_quantizer`].
    pub(super) fn plugged_drop(
        &mut self,
        start: &FrameStart,
        schedule: &FrameSchedule,
        analysis: Option<&FrameAnalysis>,
    ) -> Option<EncodedFrame> {
        if !self.plugged_drops(start, schedule, analysis) {
            return None;
        }
        self.note_plugged_drop();
        // A dropped boundary is offered again with the next input.
        self.abandon_plugged_structure();
        // `begin_frame` took the index; `drop_frame` gives it to the next
        // input or keeps the layered place, as for any drop.
        self.next_index -= 1;
        Some(self.drop_frame(start.index, start.time))
    }

    /// Whether the plugged controller may drop the input `start` as
    /// `schedule` plans it: with `--frame-drop`, an inter input no later
    /// picture needs ([`Encoder::droppable`]), not a recovery. A held input
    /// coded as a repeat may be dropped too: nothing of it is analysed or
    /// coded, so the shown reference stays, and the
    /// structure takes the drop as any other (`drop_frame`).
    pub(super) fn plugged_droppable(&self, start: &FrameStart, schedule: &FrameSchedule) -> bool {
        self.plugged.as_ref().is_some_and(|p| p.config.frame_drop)
            && schedule.scheduled != FrameType::Key
            && !schedule.recovery
            && self.droppable(start.index)
    }

    /// [`FrameParams::protected_after`] of a picture `droppable` or not:
    /// the structure's walk is read only where a drop is allowed.
    fn protected_after(&self, droppable: bool) -> u32 {
        if droppable {
            self.structure.protected_after_next()
        } else {
            0
        }
    }

    fn plugged_drops(
        &mut self,
        start: &FrameStart,
        schedule: &FrameSchedule,
        analysis: Option<&FrameAnalysis>,
    ) -> bool {
        let droppable = self.plugged_droppable(start, schedule);
        let key = schedule.scheduled == FrameType::Key;
        if key {
            self.apply_staged_block_syntax();
        }
        let references: FrameReferences = schedule.planned;
        // Read while the controller's cadence choice is in place.
        let mut cadence = (!key)
            .then(|| self.plugged_cadence(start.index, references.position))
            .flatten();
        if let (Some(place), Some(analysis)) = (&mut cadence, analysis)
            && references.position.is_flat()
            && !schedule.repeat
        {
            let depth = self.cadence_depth(analysis, &references);
            let distance = start.index.saturating_sub(self.layer.cadence_origin);
            place.flat_offsets = Some(self.layer.cadence.flat_offsets(distance, depth));
        }
        let inheritance_strength = self.inheritance_strength(analysis, &references);
        let Some(mut plugged) = self.plugged.take() else {
            return false;
        };
        self.follow_plugged_pattern(&mut plugged, references.position);
        let size = (self.layer.width, self.layer.height);
        let block_quantizers = self.block_quantizer_grid();
        let blocks = plugged.blocks.stats(analysis, size, block_quantizers);
        let frame = FrameParams {
            kind: if key {
                FrameKind::Key
            } else {
                FrameKind::Inter
            },
            spatial: 0,
            temporal: references.position.layer,
            referenced: key || !references.is_disposable(),
            droppable,
            protected_after: self.protected_after(droppable),
            scene_change: false,
            key_cause: key.then_some(key_cause(start.index, schedule.on_schedule)),
            frames_to_next_key: schedule
                .key_horizon
                .map(|frames| u32::try_from(frames).unwrap_or(u32::MAX)),
            repeat: schedule.repeat,
            hold: self.hold_trace,
            cadence,
            complexity: complexity(analysis, references.reference.distance, self.layer.width),
            reference_step: plugged.slot_steps[references.reference.slot].filter(|_| !key),
            hard_room_bits: plugged.strict.then(|| plugged.queue.room_bits()),
            blocks,
            ids: picture_ids(start.index, key, &references),
            inheritance_strength,
            forced: self.forced_step(&plugged.config, schedule.repeat),
        };
        (plugged.hard_room, plugged.ids) = (frame.hard_room_bits, Some(frame.ids));
        let dropped = self.plugged_decide(&mut plugged, &frame, analysis);
        self.plugged = Some(plugged);
        dropped
    }

    /// A structure switch (flat <-> layered) changes the layer rows: the
    /// controller of `plugged` sees them before the first picture of the
    /// new structure, the picture at `position`.
    pub(super) fn follow_plugged_pattern(
        &self,
        plugged: &mut PluggedRate,
        position: LayerPosition,
    ) {
        let active =
            TemporalPattern::of_layers(position.pattern_layers()).unwrap_or(TemporalPattern::Flat);
        if active != plugged.active_pattern {
            plugged.active_pattern = active;
            let rate_config = self.plugged_rate_config(&plugged.config, active);
            plugged.control.configure(&rate_config);
        }
    }

    /// Ask `plugged`'s controller to decide `frame` (with its pre-analysis
    /// `analysis`) and take its answer: whether it is dropped (only where
    /// the encoder can honour a drop; one it cannot is coded at the
    /// coarsest step), else the step, room, forecast and block map the
    /// picture is planned with.
    pub(super) fn plugged_decide(
        &mut self,
        plugged: &mut PluggedRate,
        frame: &FrameParams<'_>,
        analysis: Option<&FrameAnalysis>,
    ) -> bool {
        let (_, coarsest) = self.plugged_bounds(&plugged.config);
        let decision = plugged.control.compute(frame);
        let map = plugged.blocks.take_answers(&decision, plugged.returns_maps);
        self.plan_plugged_map(analysis, map, frame.kind == FrameKind::Key);
        match decision {
            Decision::Drop if frame.droppable => true,
            // A drop the encoder cannot honour codes at the coarsest step.
            Decision::Drop => {
                (plugged.quantizer, plugged.max_bits) = (Some(coarsest), None);
                (plugged.target_bits, plugged.forecast_bits) = (None, None);
                plugged.asked = PictureAsk::default();
                false
            }
            Decision::Code(CodeDecision {
                step,
                max_bits,
                target_bits,
                forecast_bits,
                record_leaves,
                picture_mse,
                intent,
                cadence_anchor,
                ..
            }) => {
                assert!(
                    !record_leaves || plugged.measurements.kept_leaves,
                    "a controller that declared no kept leaves (`Measurements::kept_leaves`) asked for them"
                );
                plugged.asked = PictureAsk {
                    intent,
                    record_leaves,
                    picture_mse,
                    cadence_anchor,
                };
                plugged.quantizer = Some(self.plugged_quantizer_of(&plugged.config, step));
                plugged.max_bits = max_bits;
                (plugged.target_bits, plugged.forecast_bits) = (target_bits, forecast_bits);
                false
            }
        }
    }

    /// The step `--qp-replay` imposes on the picture being decided
    /// ([`FrameParams::forced`]), within the stream's range as it is coded
    /// ([`Self::plugged_force`]): `None` without one, and on a repeat,
    /// which is not planned and leaves the forced quantizer to the next
    /// planned picture.
    fn forced_step(&self, config: &RateControlConfig, repeat: bool) -> Option<ForcedStep> {
        let forced = self.forced_quantizer.filter(|_| !repeat)?;
        let (quantizer, level) = self.clamped_force(config, forced);
        Some(ForcedStep {
            step: self.plugged_step(quantizer),
            level_step: self.plugged_step(level),
        })
    }

    /// The native quantizer and inter level `forced` codes at, within the
    /// stream's range, both clamped as `LevelEngine::force` clamps them
    /// (the level is the quantizer's own when not
    /// given): computed once, so the controller is told, the picture coded
    /// and the level kept for later pictures from the same pair.
    fn clamped_force(&self, config: &RateControlConfig, forced: ForcedQuantizer) -> (u32, u32) {
        let (low, high) = self.plugged_range(config);
        let quantizer = forced.quantizer.clamp(low, high);
        let level = forced
            .level
            .map_or(quantizer, |level| level.clamp(low, high));
        (quantizer, level)
    }

    /// The native quantizer the plugged controller decided for the frame
    /// being planned (`None` without one).
    pub(super) fn plugged_quantizer(&self) -> Option<u32> {
        self.plugged.as_ref().and_then(|p| p.quantizer)
    }

    /// Whether the recent inter pictures move (the duplicate-in-motion
    /// test, `Encoder::plan_rate`); false without a plugged controller.
    pub(super) fn plugged_in_motion(&self) -> bool {
        self.plugged
            .as_ref()
            .is_some_and(|p| p.stillness.in_motion())
    }

    /// Count the inter picture `analysis` describes into the running
    /// stillness (not measured: not counted, so a picture without an
    /// analysis neither starts nor ends a still stretch).
    pub(super) fn plugged_observe_stillness(&mut self, analysis: Option<&FrameAnalysis>) {
        // The input's own interval: stillness is judged in time, not frames.
        let fps = self
            .frame_time
            .interval
            .map_or_else(|| self.nominal_fps(), |seconds| 1. / seconds);
        // Scene: how much of the picture is static against its reference's source?
        let fraction = analysis.and_then(|a| a.pre().scene().static_share());
        if let (Some(plugged), Some(fraction)) = (self.plugged.as_mut(), fraction) {
            plugged.stillness.observe(f64::from(fraction), fps);
        }
    }

    /// Whether the picture being coded may be re-coded, for decision replay
    /// (`Encoder::may_overflow`, `rate.recode_replay`): every re-code; a
    /// `first` coding when it has a room to overflow below `record_room`
    /// times its forecast (its target without one; always without either,
    /// and always while `record_room` is 0): only a coding predicted near
    /// its room needs the record a re-code replays. False without a plugged
    /// controller.
    pub(crate) fn plugged_may_overflow(&self, first: bool, record_room: f64) -> bool {
        let Some(plugged) = self.plugged.as_ref() else {
            return false;
        };
        // A forced quantizer is never re-coded: it has no room to overflow
        // (`LevelEngine::in_frame_bounds`).
        if plugged.forced.is_some() {
            return false;
        }
        if !first || record_room <= 0. {
            return true;
        }
        let room = plugged.recode_room();
        let (_, coarsest) = self.plugged_bounds(&plugged.config);
        let Some(room) = room.filter(|_| plugged.quantizer.is_some_and(|q| q < coarsest)) else {
            return false;
        };
        plugged
            .forecast_bits
            .or(plugged.target_bits)
            .is_none_or(|predicted| room < record_room * predicted)
    }

    /// The share of the buffer queued (frame hold's `refine_fullness`
    /// gate): the controller's own queue where it gives frame hold a view
    /// (`RateControl::hold_view`), else the encoder's; `None` without a
    /// plugged controller.
    pub(super) fn plugged_fullness(&self) -> Option<f64> {
        self.plugged_fullness_of(self.active_spatial_layer())
    }

    /// [`Self::plugged_fullness`] as spatial layer `spatial` reads it.
    pub(super) fn plugged_fullness_of(&self, spatial: u8) -> Option<f64> {
        let plugged = self.plugged.as_ref()?;
        Some(
            self.plugged_view(plugged, spatial)
                .map_or_else(|| plugged.queue.fullness(), |view| view.queue_share),
        )
    }

    /// The plugged controller's inter level as a planned quantizer, of the
    /// active spatial layer: its own ([`RateControl::hold_view`]) where it
    /// gives one, else the planned quantizer of the last base-layer inter
    /// picture of that layer it had kept (`None` without one, or before the
    /// first).
    pub(super) fn plugged_inter_level(&self) -> Option<u32> {
        self.plugged_inter_level_of(self.active_spatial_layer())
    }

    /// [`Self::plugged_inter_level`] of spatial layer `spatial`.
    pub(super) fn plugged_inter_level_of(&self, spatial: u8) -> Option<u32> {
        let plugged = self.plugged.as_ref()?;
        match self.plugged_view(plugged, spatial) {
            // The controller's own level, where it gives one.
            Some(view) => view
                .inter_step
                .map(|step| self.plugged_quantizer_of(&plugged.config, step)),
            None => plugged.inter_level[usize::from(spatial)],
        }
    }

    /// The controller's view for frame hold (`RateControl::hold_view`), of
    /// spatial layer `spatial` on a stream with spatial layers.
    fn plugged_view(&self, plugged: &PluggedRate, spatial: u8) -> Option<HoldView> {
        if self.spatial.is_some() {
            plugged.control.hold_view_of(spatial)
        } else {
            plugged.control.hold_view()
        }
    }

    /// The quantizer of the picture being planned with `forced` imposed
    /// (`--qp-replay`, `LevelEngine::force`): the
    /// controller's decision stands for its learning, the picture is coded
    /// at the forced quantizer, never re-coded, and the controller is told
    /// it was kept at that step. `None` without a forced quantizer or a
    /// plugged controller.
    pub(super) fn plugged_force(&mut self, forced: Option<ForcedQuantizer>) -> Option<u32> {
        let forced = forced?;
        let (quantizer, level) = self.clamped_force(&self.plugged.as_ref()?.config, forced);
        let plugged = self.plugged.as_mut()?;
        plugged.quantizer = Some(quantizer);
        plugged.forced = Some(ForcedQuantizer {
            quantizer,
            level: Some(level),
        });
        Some(quantizer)
    }

    /// After coding `codings` times, the last taking `bits`: the native
    /// quantizer to code the frame at again, when it overflowed its room
    /// and the controller asks for a strictly coarser one, or when it
    /// overran the encoder's hard room (at the controller's coarser step,
    /// else at [`step_to_fit`]'s, and past [`MAX_CODINGS`]: a strict stream must
    /// never overrun, and each re-code is coarser, so this ends at the
    /// coarsest quantizer).
    pub(super) fn plugged_retry(&mut self, bits: u64, codings: u32) -> Option<u32> {
        self.note_plugged_coding(bits, codings);
        let plugged = self.plugged.as_ref()?;
        if plugged.forced.is_some() {
            return None;
        }
        let current = plugged.quantizer?;
        let config = plugged.config;
        let (_, coarsest) = self.plugged_bounds(&config);
        let over = plugged.max_bits.is_some_and(|room| bits as f64 > room);
        let hard_room = plugged.hard_room.filter(|&room| bits > room);
        if current >= coarsest {
            hard_room?;
            let attempt = self.plugged_attempt(current, bits);
            return self.flat_strict_retry(current, attempt);
        }
        if hard_room.is_none() && (codings >= MAX_CODINGS || !over) {
            return None;
        }
        let step = self.plugged_step(current);
        let attempt = self.plugged_attempt(current, bits);
        let plugged = self.plugged.as_mut()?;
        let asked = plugged.control.feedback(Feedback::Trial(attempt));
        let enforced = hard_room.map(|room| {
            self.plugged_quantizer_of(&config, step_to_fit(step, bits, room))
                .max(current + 1)
        });
        // A coarser step the controller asks for is coded as asked, even
        // over the hard room: a coding still over it comes back here, so
        // the bound holds. The encoder's own fit applies only where the
        // controller would keep the attempt (or asks nothing coarser), so a
        // controller's re-code rule (the default controller's measured slope
        // and fill of its room) is not overridden by the fit's coarser 1/step
        // guess (HEVC, 177 kbit/s fireworks frame 8: q40 at 5 kbit where the
        // rule codes q37 at 25 kbit within the room).
        let asked = asked
            .map(|retry| (self.plugged_quantizer_of(&config, retry.step), retry))
            .filter(|&(q, _)| q > current);
        // Steering paces the re-code against the controller's forecast of
        // it, where the controller's step is coded. A step outside the
        // stream's range is clamped to its end: the forecast priced another
        // step, so it is dropped and steering falls back.
        let (low, high) = self.plugged_bounds(&config);
        let codable = self.plugged_step(low)..=self.plugged_step(high);
        let (quantizer, forecast) = asked
            .map(|(q, retry)| {
                let forecast = retry
                    .forecast_bits
                    .filter(|_| codable.contains(&retry.step));
                (q, forecast)
            })
            .or(enforced.map(|q| (q, None)))?;
        let plugged = self.plugged.as_mut()?;
        (quantizer > current).then(|| {
            plugged.quantizer = Some(quantizer);
            plugged.steering.retried(forecast);
            quantizer
        })
    }

    /// The coding just made at planned quantizer `current`, taking `bits`,
    /// as the controller hears of it. Its step is the one it signalled: past
    /// the codec's coarsest quantizer the planned index only raises lambda
    /// (`coded_quantizer`), which does not change the step coded.
    pub(super) fn plugged_attempt(&self, current: u32, bits: u64) -> Attempt {
        let (coded, lambda_scale) = self.coded_quantizer(current);
        let signalled = self.plugged_step(coded);
        Attempt {
            bits,
            step: signalled,
            lambda_scale: f64::from(lambda_scale),
            effective_step: self.plugged_effective_step(signalled),
            steered: self.coding_steered(),
        }
    }

    /// The kept picture's luma MSE, where the frame's end measured one.
    pub(super) fn note_plugged_luma_mse(&mut self, mse: Option<f64>) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.luma_mse = mse;
        }
    }

    /// The kept picture's noise-skipped share (`None` on a repeat), taken
    /// at the frame's end before the count restarts.
    pub(super) fn note_plugged_noise_skip(&mut self, share: Option<f64>) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.noise_skipped_share = share;
        }
    }

    /// The block-data bits of the coding just made (the last one made is
    /// the kept one), where the controller asked for them.
    pub(super) fn note_plugged_block_bits(&mut self, bits: Option<f64>) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.block_bits = bits;
        }
    }

    /// The picture just coded was kept at native `coded` quantizer, taking
    /// `bits`, replacing the reference slots `refresh`; `base_inter` when
    /// it is an inter picture of the base temporal layer. Its step, reported
    /// and held as its slots' reference step, is the one `coded` signals,
    /// never the planned index past the coarsest quantizer, which raised
    /// only lambda (`coded_quantizer`).
    pub(super) fn plugged_kept(
        &mut self,
        (bits, coded): (u64, u32),
        (refresh, base_inter): (SlotMask, bool),
        analysis: Option<&FrameAnalysis>,
        picture: Option<(&mut SourceFetch<'_>, &Picture)>,
    ) {
        let forecast = self
            .plugged
            .as_ref()
            .and_then(|p| p.forecast_bits.filter(|_| p.forced.is_none()));
        let (spatial, count) = self.take_plugged_spatial_kept(bits, forecast);
        // The backend's block record is the kept picture's here, on the
        // single-layer and the spatial path alike (after `commit_frame`).
        let block_bits = self.plugged.as_mut().and_then(|p| p.block_bits.take());
        // A deferred coder prices its symbols (VP9's estimate ran 2-12 %
        // over small pictures' payloads): never more than the picture.
        let coded_shares = block_bits.map(|block_bits| CodedShares {
            skip_share: self.backend.coded_skip_share(),
            block_bits: block_bits.min(bits as f64) as f32,
        });
        self.note_plugged_kept(bits, coded, count);
        // The planned quantizer (headroom included) stays the encoder's own
        // level for hold and the inter level, which the encoder's own tools
        // read.
        let planned = self
            .plugged_quantizer()
            .filter(|_| !self.repeating)
            .unwrap_or(coded);
        let lambda_scale = f64::from(self.coded_quantizer(planned).1);
        let coded_step = self.sample_step(coded);
        let step = coded_step;
        let effective_step = self.plugged_effective_step(step);
        let total_weight = self.plugged_realised_planner().map(BlockAq::total_weight);
        let fps = self.nominal_fps().max(f64::MIN_POSITIVE);
        // A spatial unit is judged whole, when it is packed
        // (`Encoder::plugged_unit_hold_reading`).
        let view = self
            .plugged
            .as_ref()
            .filter(|_| self.spatial.is_none())
            .and_then(|p| p.control.hold_view());
        let view_level = view.map(|view| {
            let config = self.plugged.as_ref().map(|p| p.config);
            view.inter_step
                .zip(config)
                .map(|(step, config)| self.plugged_quantizer_of(&config, step))
        });
        let size = (self.layer.width, self.layer.height);
        let blocks =
            analysis.map(|analysis| picture_cells(analysis, size, self.block_quantizer_grid()));
        let kept = picture.map(|picture| KeptPicture::new(&self.dsp, picture, size));
        let (steered, flat_coding) = (self.coding_steered(), self.coding_flat());
        let Some(plugged) = self.plugged.as_mut() else {
            return;
        };
        // Frame hold's refinement ends on cheap codings at an unchanged
        // level (`FrameHold::coded`): the
        // controller's inter budget and level where it gives a view, else
        // the picture's share of its target (of the mean picture without
        // one) and its planned quantizer stand for them. A repeat decides
        // nothing: it says nothing of the content.
        let per_picture = self.spatial.is_none() && !self.repeating;
        if let Some(hold) = self.hold.as_mut().filter(|_| per_picture) {
            let mean_bits = plugged.config.target_bps as f64 / fps;
            let target = plugged.target_bits.unwrap_or(mean_bits);
            let budget = view.map_or(target, |view| view.inter_bits);
            hold.coded(
                bits as f64 / budget.max(1.),
                view_level.unwrap_or(Some(planned)),
            );
        }
        let refreshed = plugged.measurements.refreshed_cells
            && plugged.blocks.refresh(&self.layer.coded_blocks, coded_step);
        let refreshed_cells = refreshed.then(|| plugged.blocks.refreshed());
        let prediction = plugged
            .ids
            .filter(|_| plugged.asked.record_leaves)
            .map(|ids| KeptLeaves::new(&self.layer.coded_blocks, ids));
        plugged.control.feedback(Feedback::Kept(
            Attempt {
                bits,
                step,
                effective_step,
                lambda_scale,
                steered,
            },
            KeptStats {
                low_motion_share: None,
                refreshed_cells,
                luma_mse: plugged.luma_mse.take(),
                noise_skipped_share: plugged.noise_skipped_share.take(),
                coded: coded_shares,
                prediction,
                cell_errors: kept.as_ref().map(|kept| KeptErrors::new(kept)),
                blocks: blocks.as_ref(),
                realised_offsets: total_weight.map(|total_weight| RealisedOffsets {
                    leaves: &self.block_offsets,
                    total_weight,
                    total_area: (self.layer.coded_width * self.layer.coded_height) as u64,
                }),
                reference_areas: spatial.reference_areas,
                container_bits: spatial.container_bits,
                flat_coding,
            },
        ));
        plugged.queue.charge(bits + spatial.container_bits);
        plugged.control.note_native_quantizer(coded);
        for (slot, held) in plugged.slot_steps.iter_mut().enumerate() {
            if refresh.0 & (1 << slot) != 0 {
                *held = Some(step);
            }
        }
        // A repeat's quantizer is the last picture's, not a level.
        if base_inter && !self.repeating {
            let forced_level = plugged.forced.and_then(|f| f.level);
            let layer = self.spatial.as_ref().map_or(0, |s| s.active_spatial_id);
            plugged.inter_level[usize::from(layer)] = Some(forced_level.unwrap_or(planned));
        }
        plugged.forced = None;
        plugged.steering = PluggedSteering::default();
        (plugged.quantizer, plugged.max_bits, plugged.hard_room) = (None, None, None);
        (plugged.target_bits, plugged.forecast_bits) = (None, None);
    }
}

/// The rate trace of a plugged controller (`rate_control/traced.rs`): what
/// the CLI writes as its `--rate-log` and prints as warnings.
impl<B: CodecBackend> Encoder<B> {
    /// Whether the rate controller is traced: on every rate-controlled
    /// stream (a fixed-QP stream has no controller).
    #[must_use]
    pub fn rate_trace_active(&self) -> bool {
        self.plugged.is_some()
    }

    /// The oldest completed input of the trace (an input completes when
    /// the next one arrives, or at [`Self::finish_rate_trace`]).
    pub fn take_rate_trace_row(&mut self) -> Option<InputRow> {
        self.plugged.as_mut()?.control.take_row()
    }

    /// The oldest warning of the trace not yet taken.
    pub fn take_rate_trace_warning(&mut self) -> Option<Warning> {
        self.plugged.as_mut()?.control.take_warning()
    }

    /// How often each warning fired.
    #[must_use]
    pub fn rate_trace_counts(&self) -> Option<TraceCounts> {
        self.plugged.as_ref().map(|p| p.control.counts())
    }

    /// Complete the trace's last input (at the end of the stream).
    pub fn finish_rate_trace(&mut self) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.control.finish();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::engine_trial::tests::encoder;
    use super::*;
    use crate::rate_control::api::Retry;

    /// Codes keys at [`KEY_STEP`] and inter pictures at [`INTER_STEP`].
    struct Steps;

    const KEY_STEP: f64 = 4.;
    const INTER_STEP: f64 = 24.;

    impl RateControl for Steps {
        fn configure(&mut self, _: &RateConfig) {}
        fn advance(&mut self, _: Duration) {}
        fn compute(&mut self, frame: &FrameParams<'_>) -> Decision<'_> {
            let step = if frame.kind == FrameKind::Key {
                KEY_STEP
            } else {
                INTER_STEP
            };
            Decision::code(step)
        }
        fn feedback(&mut self, _: Feedback<'_>) -> Option<Retry> {
            None
        }
    }

    fn plugged_encoder() -> Encoder<super::super::engine_trial::tests::Inert> {
        let mut encoder = encoder();
        encoder
            .set_rate_controller(Box::new(Steps), RateControlConfig::new(300_000))
            .unwrap();
        encoder
    }

    /// A picture the controller asks to refine a reference is planned with
    /// the refinement tools (`reference_refinement.rs`), the ones the
    /// first-key refinement frame takes; an ordinary one keeps its own.
    #[test]
    fn a_refining_picture_is_planned_with_the_refinement_tools() {
        let mut encoder = plugged_encoder();
        let tools = RefineTools::of(&crate::params::RateParams::from_overrides(
            &encoder.config.params,
        ))
        .expect("refinement tools are on by default");
        let base = (encoder.decision_params, encoder.planner_params);
        let frame = (crate::frame_role::FrameRole::NonBase, false, None);
        let plan = |encoder: &Encoder<_>| {
            encoder.adjusted_for_frame(base, 1, &FrameReferences::FLAT, frame)
        };
        let (decision, planner) = plan(&encoder);
        encoder.plugged.as_mut().unwrap().asked.intent = CodingIntent::RefineReference;
        let (refined_decision, refined_planner) = plan(&encoder);
        assert!(tools.inter_8x8 && tools.rd_split && tools.lambda_scale > 0.);
        assert_eq!(refined_planner.inter_min_log2, 3.);
        assert_eq!(refined_planner.rd_split, 1.);
        let scale = tools.lambda_scale as f32;
        assert_eq!(refined_decision.lambda_scale, decision.lambda_scale * scale);
        assert_eq!(refined_planner.lambda_scale, planner.lambda_scale * scale);
        assert_ne!(
            (planner.inter_min_log2, planner.rd_split),
            (refined_planner.inter_min_log2, refined_planner.rd_split)
        );
    }

    /// Asks for a step a fifth coarser than any attempt over its room.
    struct AsksCoarser;

    /// How much coarser [`AsksCoarser`] asks.
    const COARSER: f64 = 1.2;

    impl RateControl for AsksCoarser {
        fn configure(&mut self, _: &RateConfig) {}
        fn advance(&mut self, _: Duration) {}
        fn compute(&mut self, _: &FrameParams<'_>) -> Decision<'_> {
            Decision::code(INTER_STEP)
        }
        fn feedback(&mut self, event: Feedback<'_>) -> Option<Retry> {
            match event {
                Feedback::Trial(attempt) => Some(Retry {
                    step: attempt.step * COARSER,
                    forecast_bits: None,
                }),
                Feedback::Kept(..) => None,
            }
        }
    }

    #[test]
    fn a_strict_retry_codes_the_controllers_coarser_step_and_fits_only_without_one() {
        let config = RateControlConfig::new(300_000);
        let over_hard_room = |control: Box<dyn RateControl>| {
            let mut encoder = encoder();
            encoder.set_rate_controller(control, config).unwrap();
            let level = encoder.plugged_quantizer_of(&config, INTER_STEP);
            let plugged = encoder.plugged.as_mut().unwrap();
            (plugged.quantizer, plugged.hard_room) = (Some(level), Some(1_000));
            let retry = encoder.plugged_retry(100_000, 1).unwrap();
            (encoder.sample_step(level), encoder.sample_step(retry))
        };
        // The controller's coarser step, though it may still overrun.
        let (step, retry) = over_hard_room(Box::new(AsksCoarser));
        let asked = step * COARSER;
        assert!(retry >= asked / COARSER.sqrt() && retry <= asked * COARSER.sqrt());
        // A controller that would keep it: the encoder's fit, 100x coarser
        // (here up to the coarsest step).
        let (step, retry) = over_hard_room(Box::new(Steps));
        assert!(retry > step * 4., "{step} -> {retry}");
    }

    /// Asks a retry at `ratio` times the attempt's step, forecast at
    /// [`RETRY_FORECAST`] bits.
    struct Forecasts {
        ratio: f64,
    }

    const RETRY_FORECAST: f64 = 777.5;

    /// A retry step ratio that passes any quantizer one above the attempt's.
    const FAR_COARSER: f64 = 4.;

    impl RateControl for Forecasts {
        fn configure(&mut self, _: &RateConfig) {}
        fn advance(&mut self, _: Duration) {}
        fn compute(&mut self, _: &FrameParams<'_>) -> Decision<'_> {
            Decision::code(INTER_STEP)
        }
        fn feedback(&mut self, event: Feedback<'_>) -> Option<Retry> {
            match event {
                Feedback::Trial(attempt) => Some(Retry {
                    step: attempt.step * self.ratio,
                    forecast_bits: Some(RETRY_FORECAST),
                }),
                Feedback::Kept(..) => None,
            }
        }
    }

    #[test]
    fn a_retry_forecast_paces_steering_only_where_the_controllers_step_is_coded() {
        let open = RateControlConfig::new(300_000);
        let forecast_after = |config: RateControlConfig, ratio: f64| {
            let mut encoder = encoder();
            let control = Box::new(Forecasts { ratio });
            encoder.set_rate_controller(control, config).unwrap();
            let level = encoder.plugged_quantizer_of(&config, INTER_STEP);
            let plugged = encoder.plugged.as_mut().unwrap();
            (plugged.quantizer, plugged.hard_room) = (Some(level), Some(1_000));
            encoder.plugged_retry(100_000, 1).unwrap();
            encoder.plugged.as_ref().unwrap().steering.recode_forecast()
        };
        // The controller's coarser step is coded: its forecast is the
        // re-code's.
        assert_eq!(forecast_after(open, COARSER), Some(RETRY_FORECAST));
        // A step no coarser is clamped away and the encoder's own fit is
        // coded: the forecast was for another step, and steering falls back.
        assert_eq!(forecast_after(open, 1.), None);
        // A step past the stream's coarsest is coded at that end, coarser
        // than the attempt but not the step the forecast priced.
        let level = encoder().plugged_quantizer_of(&open, INTER_STEP);
        let capped = RateControlConfig {
            max_quantizer: Some(level + 1),
            ..open
        };
        assert_eq!(forecast_after(capped, FAR_COARSER), None);
    }

    /// [`Steps`] with a view for frame hold.
    struct Viewing;

    /// The queue share [`Viewing`] reports.
    const VIEW_SHARE: f64 = 0.7;

    impl RateControl for Viewing {
        fn configure(&mut self, _: &RateConfig) {}
        fn advance(&mut self, _: Duration) {}
        fn compute(&mut self, _: &FrameParams<'_>) -> Decision<'_> {
            Decision::code(INTER_STEP)
        }
        fn feedback(&mut self, _: Feedback<'_>) -> Option<Retry> {
            None
        }
        fn hold_view(&self) -> Option<HoldView> {
            Some(HoldView {
                inter_bits: 1000.,
                inter_step: Some(INTER_STEP),
                queue_share: VIEW_SHARE,
            })
        }
    }

    #[test]
    fn frame_hold_reads_a_controllers_view_and_the_encoders_queue_without_one() {
        let config = RateControlConfig::new(300_000);
        let mut viewing = encoder();
        viewing
            .set_rate_controller(Box::new(Viewing), config)
            .unwrap();
        assert_eq!(viewing.plugged_fullness(), Some(VIEW_SHARE));
        // Its level is the encoder's inter level before any picture is kept.
        let level = viewing.plugged_quantizer_of(&config, INTER_STEP);
        assert_eq!(viewing.plugged_inter_level(), Some(level));
        // Without a view: the encoder's own queue, empty at the start.
        assert_eq!(plugged_encoder().plugged_fullness(), Some(0.));
    }

    #[test]
    fn the_reuse_step_follows_the_plugged_inter_level_not_the_seed() {
        let mut encoder = plugged_encoder();
        let seed = encoder.sample_step(encoder.config.quantizer);
        // Before an inter picture is kept: the seed.
        assert_eq!(encoder.reuse_sample_step(), seed);
        let config = RateControlConfig::new(300_000);
        let level = encoder.plugged_quantizer_of(&config, INTER_STEP);
        assert_ne!(encoder.sample_step(level), seed);
        // A key's quantizer is not the inter level.
        let key = encoder.plugged_quantizer_of(&config, KEY_STEP);
        encoder.plugged.as_mut().unwrap().quantizer = Some(key);
        encoder.plugged_kept((1000, key), (SlotMask::ALL, false), None, None);
        assert_eq!(encoder.reuse_sample_step(), seed);
        encoder.plugged.as_mut().unwrap().quantizer = Some(level);
        encoder.plugged_kept((1000, level), (SlotMask::NONE, true), None, None);
        assert_eq!(encoder.plugged_inter_level(), Some(level));
        assert_eq!(encoder.reuse_sample_step(), encoder.sample_step(level));
    }

    #[test]
    fn frame_hold_reads_the_queue_without_a_strict_buffer() {
        let mut encoder = plugged_encoder();
        let config = RateControlConfig::new(300_000);
        assert!(!config.strict_buffer);
        assert_eq!(encoder.plugged_fullness(), Some(0.));
        encoder.plugged_advance(None);
        encoder.drain_plugged_queue();
        let level = encoder.plugged_quantizer_of(&config, INTER_STEP);
        encoder.plugged.as_mut().unwrap().quantizer = Some(level);
        // A tenth of the buffer queued.
        let buffer = config.target_bps * u64::from(config.buffer_ms) / 1000;
        encoder.plugged_kept((buffer / 10, level), (SlotMask::NONE, true), None, None);
        let fullness = encoder.plugged_fullness().unwrap();
        assert!((fullness - 0.1).abs() < 1e-9, "{fullness}");
        // A second at the target drains it.
        encoder.plugged_advance(Some(1.));
        encoder.drain_plugged_queue();
        assert_eq!(encoder.plugged_fullness(), Some(0.));
    }

    /// A rate and buffer cut keeps the encoder's queue whole, and frame hold
    /// reads it for a controller without a view of its own (`FixedShare`,
    /// RTC; here `Steps`): a full queue still reads full a drain after the
    /// cut, where a queue clipped to the smaller buffer read 0.4 and passed
    /// `hold.refine_fullness` 0.5.
    #[test]
    fn frame_hold_reads_the_whole_queue_after_a_rate_cut() {
        let mut encoder = plugged_encoder();
        let config = RateControlConfig::new(300_000);
        // The first input starts the clock (no drain before it).
        encoder.plugged_advance(None);
        encoder.drain_plugged_queue();
        let level = encoder.plugged_quantizer_of(&config, INTER_STEP);
        encoder.plugged.as_mut().unwrap().quantizer = Some(level);
        let buffer = config.target_bps * u64::from(config.buffer_ms) / 1000;
        encoder.plugged_kept((buffer, level), (SlotMask::NONE, true), None, None);
        assert_eq!(encoder.plugged_fullness(), Some(1.));
        // A tenth of the rate and buffer (one second of the new rate): a
        // clipped queue would hold the new buffer and drain 60 % of it in
        // the next 0.6 s.
        let cut = RateControlConfig {
            target_bps: config.target_bps / 10,
            ..config
        };
        encoder.set_rate_control(cut).unwrap();
        encoder.plugged_advance(Some(0.6));
        encoder.drain_plugged_queue();
        assert_eq!(encoder.plugged_fullness(), Some(1.));
    }

    #[test]
    fn the_running_stillness_tells_motion_from_a_still_scene() {
        let fps = 30.;
        let mut stillness = RunningStillness::default();
        for _ in 0..30 {
            stillness.observe(0.3, fps);
        }
        assert!(stillness.in_motion());
        // A second of still pictures ends the motion.
        for _ in 0..30 {
            stillness.observe(1., fps);
        }
        assert!(!stillness.in_motion());
        let encoder = plugged_encoder();
        // Before any inter picture: in motion (no stillness measured yet).
        assert!(encoder.plugged_in_motion());
        assert!(!super::super::engine_trial::tests::encoder().plugged_in_motion());
    }

    #[test]
    fn a_plugged_picture_with_room_records_its_decisions_for_replay() {
        let mut encoder = plugged_encoder();
        let config = RateControlConfig::new(300_000);
        let level = encoder.plugged_quantizer_of(&config, INTER_STEP);
        // No plugged picture: as without rate control.
        assert!(!super::super::engine_trial::tests::encoder().plugged_may_overflow(true, 32.));
        let plugged = encoder.plugged.as_mut().unwrap();
        plugged.quantizer = Some(level);
        // Without a room nothing overflows.
        assert!(!encoder.plugged_may_overflow(true, 32.));
        assert!(encoder.plugged_may_overflow(false, 32.));
        let plugged = encoder.plugged.as_mut().unwrap();
        (plugged.max_bits, plugged.forecast_bits) = (Some(10_000.), Some(1_000.));
        assert!(encoder.plugged_may_overflow(true, 32.));
        // Room far above the forecast: not recorded.
        assert!(!encoder.plugged_may_overflow(true, 8.));
        assert!(encoder.plugged_may_overflow(true, 0.));
    }

    #[test]
    fn a_forced_quantizer_bypasses_the_plugged_controller_and_is_never_recoded() {
        let mut encoder = plugged_encoder();
        let config = RateControlConfig::new(300_000);
        let level = encoder.plugged_quantizer_of(&config, INTER_STEP);
        let plugged = encoder.plugged.as_mut().unwrap();
        (plugged.quantizer, plugged.max_bits) = (Some(level), Some(100.));
        assert_eq!(encoder.plugged_force(None), None);
        let forced = ForcedQuantizer {
            quantizer: level - 2,
            level: Some(level - 1),
        };
        assert_eq!(encoder.plugged_force(Some(forced)), Some(level - 2));
        // Far over its room, yet never re-coded.
        assert_eq!(encoder.plugged_retry(100_000, 1), None);
        encoder.plugged_kept((100_000, level - 2), (SlotMask::NONE, true), None, None);
        assert_eq!(encoder.plugged_inter_level(), Some(level - 1));
        assert!(encoder.plugged.as_ref().unwrap().forced.is_none());
    }

    /// The reviewer's sequence (`--max-qp 30`, replay lines `20`, `20 40`,
    /// `-`): the forced level past the caller's bound is clamped once, and
    /// the clamped level is the one kept for later pictures (frame hold,
    /// adaptive resolution and the label read it), as the controller was
    /// told it.
    #[test]
    fn a_forced_level_is_kept_as_clamped() {
        let mut encoder = plugged_encoder();
        encoder.plugged.as_mut().unwrap().config.max_quantizer = Some(30);
        let config = encoder.plugged.as_ref().unwrap().config;
        let kept = |encoder: &mut Encoder<_>, coded| {
            encoder.plugged_kept((10_000, coded), (SlotMask::NONE, true), None, None);
        };
        for (quantizer, level, expected) in [(20, None, 20), (20, Some(40), 30)] {
            let forced = ForcedQuantizer { quantizer, level };
            encoder.forced_quantizer = Some(forced);
            let told = encoder.forced_step(&config, false).unwrap();
            assert_eq!(told.level_step, encoder.plugged_step(expected));
            assert_eq!(encoder.plugged_force(Some(forced)), Some(20));
            kept(&mut encoder, 20);
            assert_eq!(encoder.plugged_inter_level(), Some(expected));
        }
        // `-`: the plan; nothing forced, the level is not reset by it.
        encoder.forced_quantizer = None;
        assert_eq!(encoder.forced_step(&config, false), None);
        assert_eq!(encoder.plugged_force(None), None);
        assert_eq!(encoder.plugged_inter_level(), Some(30));
    }
}
