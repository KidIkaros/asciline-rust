//! One picture stream's controller inside the default controller
//! ([`super::DefaultController`]): the per-picture logic that drives one
//! [`LevelEngine`] (the hints, the block terms' map, the quantizer, the
//! kept coding's charge), given the share of the stream's budget its
//! pictures may spend ([`LayerShare`]). A single-layer stream has one, with
//! the whole budget; a spatially scalable stream has one per spatial layer,
//! each with its own level and model.

use super::concentration::DefaultConcentration;
use super::flat_price::FlatPrice;
use super::learned_inputs::{picture_facts, picture_inputs, role_inputs};
use super::propagation::{DefaultPropagation, Opens, Place};
use super::reuse::{DefaultReuse, PlanInputs};
use crate::layer::LayerPosition;
use crate::qp_cadence::{MotionHint, nearest_quantizer};
use crate::rate_control::api::{
    Attempt, BlockMap, CodeDecision, CodingIntent, ControllerStats, Decision, Feedback, ForcedStep,
    FrameKind, FrameParams, Grid8, HoldVerdict, HoldView, KEY_LOAN_STATE, KeyRequest, Measurements,
    PictureCells, RealisedOffsets, ReceiverReport, Retry,
};
use crate::rate_control::block_terms::first_key::{FirstKeyRefinement, RefineCell};
use crate::rate_control::block_terms::pool::pool_squares;
use crate::rate_control::block_terms::price::effective_block_offset;
use crate::rate_control::rtc::PacketForecast;
use crate::rate_control::{Complexity, ForcedQuantizer, LayerShare, LevelEngine};

/// Static-block share from which a coded input counts as a duplicate of its
/// reference (`Encoder::plan_rate`'s `DUPLICATE_STATIC_SHARE`).
const DUPLICATE_STATIC_SHARE: f64 = 0.95;

/// Luma samples of an 8x8 cell, and the variance floor that keeps flat
/// cells from dominating the log mean (`aq.rs` `CELL_SAMPLES`,
/// `MIN_VARIANCE`).
const CELL_SAMPLES: f64 = 64.;
const MIN_VARIANCE: f64 = 1.;
/// The least motion-compensated SAD per sample an inter picture's hint
/// (the rate log's `temporal_hint`) takes: a static picture's SAD is about
/// 0, and a hundredth of a level keeps the hint a positive measure.
const MIN_MC_SAD_PER_SAMPLE: f64 = 0.01;

/// The encoder's variance AQ (`rate.aq_strength`, `aq.rs`), planned by the
/// port as its block map: each cell `strength` QP units per octave of
/// variance from the picture's log mean, within `max_offset`. The encoder
/// pools the map onto the codec's quantizer squares as it pools its own.
/// Differences from the encoder's term: each cell is clamped before
/// pooling (the encoder clamps the pooled value), and the offsets are not
/// rounded to the few a segment codec codes (VP9: its own projection
/// does that); every picture with an analysis is mapped (the encoder's
/// planner skips a picture without a still map, the first key).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VarianceAq {
    /// `rate.aq_strength`, QP units per octave of variance.
    pub strength: f64,
    /// `rate.aq_max_offset`, QP units.
    pub max_offset: f64,
}

impl VarianceAq {
    /// The term of `params`, or `None` when it is off.
    pub(crate) fn of(params: &crate::params::RateParams) -> Option<Self> {
        (params.aq_strength > 0.).then(|| Self {
            strength: f64::from(params.aq_strength),
            max_offset: f64::from(params.aq_max_offset),
        })
    }
}

/// Which of the port's buffers holds the picture's map.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum MapSource {
    /// The picture in hand has no map.
    #[default]
    None,
    /// The port's offsets (variance, propagation, concentration, and the
    /// reuse term added to them).
    Offsets,
    /// The first-key refinement's composed map.
    Composed,
    /// The reuse term's planned offsets alone.
    Reuse,
}

/// The picture's map as the port lends it with a decision
/// ([`BlockMap`]): which buffer holds it, in QP units as the port plans
/// it (lent as it is, never converted or copied), and the list of its
/// non-zero cells.
#[derive(Debug, Default)]
pub(super) struct LentMap {
    source: MapSource,
    /// Whether the map holds one value per codec square ([`BlockMap::squares`]).
    squares: bool,
    /// The map's non-zero cells, ascending.
    cells: Vec<usize>,
}

impl LentMap {
    /// The picture in hand has no map.
    fn withdraw(&mut self) {
        self.source = MapSource::None;
    }

    /// The picture's map is now `source`'s, pooled on the codec's squares
    /// or not (`squares`); listed once, when lent ([`Layer::list_map`]).
    pub(super) fn lend(&mut self, source: MapSource, squares: bool) {
        (self.source, self.squares) = (source, squares);
    }

    /// Whether the map lent so far is pooled on the codec's squares (true
    /// without one: a term composed onto nothing pools its own).
    pub(super) fn pooled(&self) -> bool {
        self.source == MapSource::None || self.squares
    }

    /// Whether the picture in hand has a map.
    fn lent(&self) -> bool {
        self.source != MapSource::None
    }
}

/// One stream of pictures' level engine and block terms.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent facts of the input in hand, as the legacy encoder keeps them"
)]
pub(crate) struct Layer {
    pub(super) rc: LevelEngine,
    pub(super) packet_forecast: Option<PacketForecast>,
    flat_price: Option<FlatPrice>,
    unrefined_step: Option<f64>,
    max_signalled_step: f64,
    /// The variance AQ the port maps (`None`: off).
    variance: Option<VarianceAq>,
    /// The variance map, QP units per cell (empty without the term), and
    /// the picture's map the decision borrows.
    pub(super) offsets: Vec<f64>,
    pub(super) map: LentMap,
    /// The frame index of the picture being computed (its id,
    /// [`FrameParams::ids`]).
    pub(super) index: u64,
    /// Whether the structure configured is layered, and the temporal
    /// layers the stream signals.
    pub(super) layered: bool,
    stream_layers: u8,
    /// The picture in hand is a repeat (`FrameParams::repeat`).
    repeat: bool,
    /// The base-layer picture in hand's place among the cadence anchors
    /// (`LevelEngine::layered_cadence_base`, `CodeDecision::cadence_anchor`).
    cadence_anchor: Option<bool>,
    /// The picture in hand passes its cadence place to the next.
    passes_place: bool,
    /// The previous picture passed its place as a duplicate (or a repeat
    /// followed one): the next is never one (`Encoder::deferred_last`).
    deferred_last: bool,
    /// Whether the controller wanted the picture's distortion when it was
    /// planned (it asks for the measurement only then,
    /// [`CodeDecision::picture_mse`]).
    wanted_distortion: bool,
    /// The reuse term (`persist.reuse`), the quantizer its level is before
    /// the controller has an inter level (the encoder's configured one), and
    /// the codec's coarsest native quantizer, past which a level (in the
    /// controller's headroom) reads as that quantizer's step, as the
    /// encoder reads it (`Encoder::reuse_sample_step`).
    pub(super) reuse: Option<DefaultReuse>,
    fixed_quantizer: u32,
    native_max: u32,
    /// The reuse map pooled on the codec's squares, and its cells
    /// (scratch).
    pooled: Vec<f64>,
    pooled_cells: Vec<usize>,
    /// The reuse map's non-zero cells, ascending (scratch).
    nonzero: Vec<usize>,
    /// The first-key refinement term, on the presets that refine the first
    /// key (those whose encoder builds a block planner to refine through),
    /// and the composed map of a refining picture (scratch).
    first_key: Option<FirstKeyRefinement>,
    composed: Vec<f64>,
    /// The cells of `composed` the pooled reuse offsets set (scratch).
    composed_cells: Vec<usize>,
    /// The layer propagation term (`None`: off), and the pooling scratch of
    /// the map it composes.
    propagation: Option<DefaultPropagation>,
    term_scratch: Vec<f64>,
    /// Base-MC concentration and key AQ (`None`: both off).
    pub(super) concentration: Option<DefaultConcentration>,
    /// Whether the kept coding's realised offsets are the model's: the
    /// picture has a map and does not hold its still cells. A picture
    /// holding them (`rate.prekey_quiet`, `StillPlan::without_offsets`,
    /// since 048b36a32) is planned and learnt without its block offsets in
    /// one coordinate: its held blocks are copies, whose bits do not follow
    /// their offsets. Its realised offsets would barely move it: on held
    /// pictures (H.264 and AV1 medium, flat, 300 kbps, key 150, 300 frames:
    /// `static_otw_homes390`, `static_london_bus`; `static_chirla_s000c3` held
    /// none) realised over assumed ratio is a median 0.999-1.008 per run,
    /// p10-p90 0.982-1.020, extremes 0.970 and 1.035.
    reads_realised: bool,
    /// On one spatial layer of a scalable stream
    /// ([`Self::in_spatial_stream`]), the pictures it has computed (the
    /// layer's index of the next); `None` on a single-layer
    /// stream.
    spatial_pictures: Option<u64>,
    /// The block terms as built (before any picture), what a new picture
    /// size restarts them from, and whether the size changed since the last
    /// picture ([`Self::picture_size_changed`]).
    initial: Box<InitialTerms>,
    resized: bool,
}

/// A layer's block terms as built, before any picture ([`Layer::initial`]).
#[derive(Debug, Default)]
struct InitialTerms {
    reuse: Option<DefaultReuse>,
    propagation: Option<DefaultPropagation>,
    concentration: Option<DefaultConcentration>,
}

impl Layer {
    /// Price packets from observed codings. In a fixed three-layer stream,
    /// halve the default log-step spacing to reduce the quality pulse between
    /// a base picture and its neighbours. Explicit layer ratios take priority.
    pub(crate) fn enable_rtc_policy(&mut self, config: &crate::EncoderConfig, adaptive: bool) {
        self.packet_forecast = Some(PacketForecast::default());
        self.flat_price = Some(FlatPrice::default());
        if config.temporal_layers == 3 && !adaptive {
            let mut layers = crate::LayerParams::from_overrides(&config.params);
            if config.params.get("layers.cbr_base_step_ratio").is_none() {
                layers.cbr_base_step_ratio = layers.cbr_base_step_ratio.sqrt();
            }
            if config.params.get("layers.cbr_middle_step_ratio").is_none() {
                layers.cbr_middle_step_ratio = layers.cbr_middle_step_ratio.sqrt();
            }
            self.rc.ladder = layers.rate_control_ladder(config.temporal_layers, adaptive);
        }
    }

    pub(super) fn change_forecast_rate(&mut self) {
        if let Some(model) = &mut self.packet_forecast {
            model.reset_for_rate_change();
        }
    }

    /// The configured step range's top, `max_signalled_step`: the caller's
    /// coarsest quantizer, or without one the planning limit (lambda
    /// headroom past the codec's coarsest native quantizer).
    pub(super) fn configure_prices(&mut self, max_signalled_step: f64) {
        self.max_signalled_step = max_signalled_step;
        // The learned size model forecasts at the step the encoder signals:
        // past the codec's coarsest native quantizer only lambda grows
        // (`LearnedSizeModel::signalled`). Given the planning limit, it
        // forecast a planned H.264 QP 57 as signalled while the encoder
        // codes 51 and learns there (review 2026-12-09, finding 1).
        let native = if self.native_max == u32::MAX {
            f64::INFINITY
        } else {
            self.step_of(self.native_max)
        };
        self.rc
            .set_max_signalled_step(max_signalled_step.min(native));
        if let Some(model) = &mut self.flat_price {
            *model = FlatPrice::default();
        }
    }

    pub(super) fn advance_prices(&mut self, uncomputed: bool) {
        self.unrefined_step = None;
        if let Some(model) = &mut self.flat_price {
            if uncomputed {
                *model = FlatPrice::default();
            }
            model.quote = None;
        }
    }

    /// The layer driving `rc`, a controller built for the stream's settings,
    /// planning `variance` AQ as its block map.
    pub(crate) fn new(rc: LevelEngine, variance: Option<VarianceAq>) -> Self {
        Self {
            rc,
            packet_forecast: None,
            flat_price: None,
            unrefined_step: None,
            max_signalled_step: f64::INFINITY,
            variance,
            offsets: Vec::new(),
            map: LentMap::default(),
            index: 0,
            layered: false,
            stream_layers: 1,
            repeat: false,
            cadence_anchor: None,
            passes_place: false,
            deferred_last: false,
            wanted_distortion: false,
            reuse: None,
            fixed_quantizer: 0,
            native_max: u32::MAX,
            pooled: Vec::new(),
            pooled_cells: Vec::new(),
            nonzero: Vec::new(),
            first_key: None,
            composed: Vec::new(),
            composed_cells: Vec::new(),
            propagation: None,
            term_scratch: Vec::new(),
            concentration: None,
            reads_realised: false,
            spatial_pictures: None,
            initial: Box::default(),
            resized: false,
        }
    }

    /// The layer with the reuse term `reuse`, whose level before the
    /// controller has an inter level is `fixed_quantizer` (the encoder's
    /// configured quantizer), on a codec whose coarsest native quantizer is
    /// `native_max`.
    pub(crate) fn with_reuse(
        mut self,
        reuse: Option<DefaultReuse>,
        (fixed_quantizer, native_max): (u32, u32),
    ) -> Self {
        self.initial.reuse.clone_from(&reuse);
        Self {
            reuse,
            fixed_quantizer,
            native_max,
            ..self
        }
    }

    /// The layer refining the first key (`rate.first_key_refine_*`, which
    /// its controller plans) where `refines` (the encoder builds a block
    /// planner to refine through).
    pub(crate) fn with_first_key(mut self, refines: bool) -> Self {
        self.first_key = refines.then(FirstKeyRefinement::default);
        self
    }

    /// The layer with base-MC concentration `concentration`.
    pub(crate) fn with_concentration(
        mut self,
        concentration: Option<DefaultConcentration>,
    ) -> Self {
        self.initial.concentration.clone_from(&concentration);
        self.concentration = concentration;
        self
    }

    /// The layer with the layer propagation term `propagation`.
    pub(crate) fn with_propagation(mut self, propagation: Option<DefaultPropagation>) -> Self {
        self.initial.propagation.clone_from(&propagation);
        self.propagation = propagation;
        self
    }

    /// The picture size changed (its controller was told): the block terms,
    /// whose per-cell state is laid out for the old size, restart before the
    /// next picture ([`Self::restart_terms`]).
    pub(super) fn picture_size_changed(&mut self) {
        self.resized = true;
        if let Some(model) = &mut self.packet_forecast {
            *model = PacketForecast::default();
        }
    }

    /// Restart the block terms for a new picture size, before picture
    /// `frame`: a resize with a key (`Encoder::set_resolution`) restarts
    /// every term afresh (its level engine kept); a coded-resolution change
    /// without one
    /// (`Encoder::set_coded_resolution`) restarts the reuse term alone,
    /// whose history is laid out per cell.
    fn restart_terms(&mut self, frame: &FrameParams<'_>) {
        self.resized = false;
        self.reuse.clone_from(&self.initial.reuse);
        if frame.kind == FrameKind::Key {
            self.restart_other_terms();
        }
    }

    /// The layer restarted whole with its new controller `rc` (a spatial
    /// stream resized: each layer's controller is built anew),
    /// its block terms as built and its picture count from 0.
    pub(super) fn restart(&mut self, rc: LevelEngine) {
        self.rc = rc;
        self.resized = false;
        if let Some(model) = &mut self.packet_forecast {
            *model = PacketForecast::default();
        }
        self.reuse.clone_from(&self.initial.reuse);
        self.restart_other_terms();
        if self.spatial_pictures.is_some() {
            self.spatial_pictures = Some(0);
        }
    }

    /// The block terms other than the reuse term as built, and the
    /// frame-end flags cleared, as a resized layer starts.
    fn restart_other_terms(&mut self) {
        self.propagation.clone_from(&self.initial.propagation);
        self.concentration.clone_from(&self.initial.concentration);
        if self.first_key.is_some() {
            self.first_key = Some(FirstKeyRefinement::default());
        }
        (self.repeat, self.passes_place, self.deferred_last) = (false, false, false);
    }

    /// The layer as one spatial layer of a scalable stream, which plans its
    /// pictures unlike a single-layer stream in four ways (the spatial
    /// planning of main 0da8707d6, kept):
    /// - its index is its own count of pictures, not the picture's id;
    /// - the key horizon is not handed to it: only a single-layer stream is
    ///   told it, and the layers keep their own schedule;
    /// - no duplicate-in-motion test: spatial pictures never ran it;
    /// - no hold of the still cells before a key: the reuse term holds them
    ///   only on a single-layer stream.
    ///
    /// Measured (spike S2, 2026-12-07): without the last three, a layer
    /// decided each of 4,440 AV1 and VP9 L2T1/L3T1 pictures as the former
    /// spatial path's layer controller did; with the prekey hold kept, S1
    /// differed from the picture before the second key on (key period 20).
    pub(crate) fn in_spatial_stream(mut self) -> Self {
        self.spatial_pictures = Some(0);
        self
    }

    /// The stream's temporal structure: `layered` or flat, signalling
    /// `stream_layers` temporal layers.
    pub(super) fn set_structure(&mut self, layered: bool, stream_layers: u8) {
        (self.layered, self.stream_layers) = (layered, stream_layers);
    }

    /// The index of the next picture of a spatial layer (its count so
    /// far), or of the last picture computed.
    pub(super) fn next_index(&self) -> u64 {
        self.spatial_pictures.unwrap_or(self.index)
    }

    /// The sample-level step of planned quantizer `q`.
    pub(super) fn step_of(&self, q: u32) -> f64 {
        self.rc.steps[q as usize] * self.rc.calibration.sample_step_scale
    }

    /// The structure position of a picture at temporal layer `temporal`
    /// with cadence place `place` (position and length).
    fn position(&self, temporal: u8, place: Option<(u32, u32)>) -> LayerPosition {
        if !self.layered {
            return LayerPosition::FLAT;
        }
        let (position, period) = place.unwrap_or((0, 1));
        LayerPosition {
            layer: temporal,
            layers: self.stream_layers,
            position: u8::try_from(position).unwrap_or(u8::MAX),
            period: u8::try_from(period).unwrap_or(u8::MAX),
        }
    }

    /// The level engine's hints of the picture `frame` describes, from its
    /// cells where it has them, at the duplicate test's verdict `repeat`.
    // Kept out of `compute`: inlined there, its passes over the cells lost
    // their vectorisation (measured +1.2M instructions per 40 720p frames).
    #[inline(never)]
    fn hints(&self, frame: &FrameParams<'_>, key: bool, repeat: bool) -> Complexity {
        // The camera motion at any reference distance, the share only where
        // the view has it: the cadence's low-motion bonus needs both, the
        // camera readers only the motion.
        let motion = frame.complexity.camera_motion().map(|camera| MotionHint {
            camera_motion: f64::from(camera),
            compensable: frame.complexity.compensable_share().map(f64::from),
        });
        let mut hint = match frame.blocks {
            Some(cells) => Complexity {
                // A key's plan reads its spatial hint; an inter picture's
                // nothing but its learned facts (`picture_facts`).
                spatial: key.then(|| spatial_hint(&cells)),
                // The learned model reads its own facts; its hint only
                // marks the picture measured.
                temporal: frame
                    .complexity
                    .unclamped_mc_sad()
                    .map(|sad| f64::from(sad).max(MIN_MC_SAD_PER_SAMPLE) * self.rc.pixels),
                static_fraction: frame.complexity.low_motion_share().map(f64::from),
                block_qp_offset: 0.,
                motion: None,
                repeat: false,
            },
            // No analysis (a picture below the analysis pyramid's size).
            None => Complexity::UNANALYSED,
        };
        hint.motion = motion;
        hint.repeat = repeat;
        hint
    }

    /// The encoder's duplicate-in-motion test (`Encoder::plan_rate`) on the
    /// inter picture `frame` at flat position `flat`.
    fn duplicate_in_motion(&mut self, frame: &FrameParams<'_>, flat: bool) -> bool {
        let deferred_last = std::mem::take(&mut self.deferred_last);
        let duplicate = !deferred_last
            && frame
                .complexity
                .low_motion_share()
                .is_some_and(|share| f64::from(share) >= DUPLICATE_STATIC_SHARE)
            && flat
            && self.rc.in_motion()
            && self.rc.is_cadence_base(self.index);
        self.deferred_last = duplicate;
        duplicate
    }

    /// Hand the learned size model the picture's pre-coding facts before
    /// its plan.
    fn plan_size_model(&mut self, frame: &FrameParams<'_>, key: bool) {
        if key {
            // The key's spatial hint per cell, as a sample sd (its `1 + sqrt`
            // of a cell's sum of squared deviations is 1 + 8 sd): a key's
            // plan already walks every cell for it (`hints`).
            let cell_sd = frame.blocks.as_ref().map_or(0., |cells| {
                let count = cells.cells.variance_sums().len().max(1) as f64;
                (spatial_hint(cells) / count - 1.) / CELL_SAMPLES.sqrt()
            });
            self.rc.plan_learned_key(cell_sd as f32);
        } else {
            self.rc.plan_learned(
                &picture_facts(frame),
                &role_inputs(frame, self.layered, self.stream_layers),
                picture_inputs(frame),
            );
        }
    }

    /// Plan the variance map of a picture with `cells` (none without the
    /// term), and its offset as the legacy model reads it
    /// (`effective_block_offset`, weighted by the cells' expected bits).
    fn plan_map(&mut self, cells: Option<&PictureCells<'_>>) -> f64 {
        self.offsets.clear();
        self.map.withdraw();
        let (Some(aq), Some(cells)) = (self.variance, cells) else {
            return 0.;
        };
        let n = cells.grid.len();
        self.offsets.extend((0..n).map(|cell| {
            let variance = f64::from(cells.cells.variance_sum(cell)) / CELL_SAMPLES;
            variance.max(MIN_VARIANCE).log2()
        }));
        let mean = self.offsets.iter().sum::<f64>() / n.max(1) as f64;
        for offset in &mut self.offsets {
            *offset = (aq.strength * (*offset - mean)).clamp(-aq.max_offset, aq.max_offset);
        }
        self.map.lend(MapSource::Offsets, false);
        let weight = |cell: usize| {
            // A cell's expected bits (`aq.rs` `bit_weight`): its zero-vector
            // SAD against the reference where it has one, else its variance.
            let activity = cells
                .cells
                .zero_motion_sad(cell)
                .map_or(cells.cells.variance_sum(cell), u32::from);
            f64::from(1. + (activity as f32).sqrt())
        };
        let total: f64 = (0..n).map(weight).sum();
        let offsets = &self.offsets;
        effective_block_offset(total, (0..n).map(|cell| (weight(cell), offsets[cell])))
    }

    /// The block ratio a discarded coding is learnt and re-coded from
    /// (`LevelEngine::recode_quantizer`): the one its blocks realised where
    /// the kept coding's realised offset would be read (`feedback`), else the
    /// planned one (a picture holding its still cells, a repeat). The
    /// attempt's effective step is the bit-weighted harmonic mean of its
    /// leaves' steps, where the kept path reads the leaves at the rate
    /// exponent (by area without a map), as the trial reports no leaves: on
    /// kept codings with offsets (8 stability clips x 2 rates, all codecs)
    /// the two ratios agree to a median 1.000, p10-p90 0.996-1.009 on AV1
    /// veryfast and within 0.1 % elsewhere, against trial ratios to the
    /// plan of up to 2.4.
    pub(super) fn trial_block_ratio(&self, attempt: &Attempt) -> f64 {
        let reads_realised = self.reads_realised || !self.map.lent();
        if reads_realised && !self.repeat {
            attempt.effective_step / attempt.step
        } else {
            self.rc.block_ratio
        }
    }

    /// Whether the picture being decided reports its kept leaves: layer
    /// propagation reads every picture's, the reuse term only those of the
    /// pictures it planned (recording a picture no one reads costs CPU).
    fn records_leaves(&self) -> bool {
        self.propagation.is_some() || self.reuse.as_ref().is_some_and(DefaultReuse::is_planned)
    }

    /// List the non-zero cells of the picture's map, once its last term
    /// has written it, where the map is the reuse term's few cells (from
    /// the term's own list, not a scan); a composed map is dense and lent
    /// unlisted ([`BlockMap::cells`]).
    fn list_map(&mut self) {
        let cells = &mut self.map.cells;
        cells.clear();
        if let Some(reuse) = self
            .reuse
            .as_ref()
            .filter(|_| self.map.source == MapSource::Reuse)
        {
            reuse.offset_cells(cells);
            let offsets = reuse.offsets();
            cells.retain(|&cell| offsets[cell] != 0.);
        }
    }

    /// The picture's map, as the decision lends it.
    fn lent_map(&self) -> Option<BlockMap<'_>> {
        let qp_offsets = match self.map.source {
            MapSource::None => return None,
            MapSource::Offsets => &self.offsets[..],
            MapSource::Composed => &self.composed[..],
            MapSource::Reuse => self.reuse.as_ref().map_or(&[][..], DefaultReuse::offsets),
        };
        Some(BlockMap {
            qp_offsets,
            cells: (self.map.source == MapSource::Reuse).then_some(&self.map.cells[..]),
            squares: self.map.squares,
        })
    }

    /// Code the picture just selected at the imposed `forced` step
    /// (`LevelEngine::force`): its budget and buffers
    /// stay as planned, its model learns from the kept coding at the
    /// forced quantizer, and the inter level becomes the forced level.
    /// Returns the forced quantizer.
    fn force(&mut self, forced: ForcedStep) -> u32 {
        let quantizer = |step: f64| {
            let bounds = (self.rc.settings.min, self.rc.settings.max);
            nearest_quantizer(
                &self.rc.steps,
                bounds,
                step / self.rc.calibration.sample_step_scale,
            )
        };
        self.rc.force(ForcedQuantizer {
            quantizer: quantizer(forced.step),
            level: Some(quantizer(forced.level_step)),
        })
    }

    /// The decision to code at planned quantizer `q`, with the room before
    /// the controller's re-code, its target and forecast, and the map.
    fn code(&self, q: u32, intent: CodingIntent, price: Option<f64>) -> Decision<'_> {
        let room = self.rc.recode_room();
        Decision::Code(CodeDecision {
            max_bits: room.is_finite().then(|| room.max(0.)),
            target_bits: Some(self.rc.last_budget.max(0.)),
            forecast_bits: Some(price.unwrap_or(self.rc.last_predicted).max(0.)),
            block_offsets: self.lent_map(),
            record_leaves: self.records_leaves(),
            picture_mse: self.wanted_distortion,
            intent,
            cadence_anchor: self.cadence_anchor,
            ..CodeDecision::at(self.step_of(q))
        })
    }

    /// Plan the reuse term on picture `frame` at layer position `position`,
    /// within the layer's `share` of the budget, where it plans one
    /// ([`DefaultReuse::plans`]), from what the level engine knows: whether a
    /// key is bounded by its allowance, the inter level, the role offset at
    /// the picture's cadence depth, and the prekey quiet strength.
    fn plan_reuse(
        &mut self,
        frame: &FrameParams<'_>,
        position: LayerPosition,
        hint: &Complexity,
        share: &LayerShare,
    ) {
        let Some(reuse) = self
            .reuse
            .as_mut()
            .filter(|_| DefaultReuse::on_chain(frame))
        else {
            return;
        };
        if !DefaultReuse::plans(frame) {
            reuse.unanalysed(frame);
            return;
        }
        let reuse = &*reuse;
        let key = frame.kind == FrameKind::Key;
        let (wants_bound, level_priced) = (reuse.wants_key_bound(), reuse.prices_at_level());
        let key_bound = key && wants_bound && self.rc.key_bound_by_allowance(self.index, share);
        let level = self
            .rc
            .inter_level()
            .unwrap_or(self.fixed_quantizer)
            .min(self.native_max);
        let role_offset = if level_priced && !key {
            let depth = self
                .rc
                .cadence_strength_at(hint, frame.inheritance_strength);
            self.rc.role_offset(position, self.index, depth).max(0.)
        } else {
            0.
        };
        let inputs = PlanInputs {
            sample_step: self.step_of(level),
            role_offset,
            key_bound,
            // No prekey hold on a spatial layer ([`Self::in_spatial_stream`]):
            // a strength of 0 is below the hold's threshold.
            prekey_strength: if self.spatial_pictures.is_some() {
                0.
            } else {
                self.rc.prekey_quiet_strength()
            },
            flat: position.is_flat(),
        };
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.plan(frame, inputs);
        }
    }

    /// Plan layer propagation on picture `frame` at layer position
    /// `position`, its period opened as [`Opens`] says, its room the
    /// cadence's span at its strength (flat) or the ladder's top-layer offset,
    /// from a cadence base plus the base layer's share of its boost.
    fn plan_propagation(
        &mut self,
        frame: &FrameParams<'_>,
        position: LayerPosition,
        hint: &Complexity,
    ) {
        if self.propagation.is_none() {
            return;
        }
        let strength = self
            .rc
            .cadence_strength_at(hint, frame.inheritance_strength);
        // An upper-layer picture continues a period either way.
        let (opens, top_offset) = match (position.is_flat(), self.cadence_anchor) {
            (true, _) => (
                Opens::FlatCadence,
                self.rc.cadence_span(self.index, strength),
            ),
            (false, Some(anchor)) => (
                Opens::LayeredCadence(anchor),
                self.rc.layered_cadence_span(position, self.index, strength),
            ),
            (false, None) => (Opens::BaseLayer, self.rc.ladder.top_offset(position)),
        };
        let place = Place {
            opens,
            top_offset,
            fps: self.rc.frame_fps,
        };
        if let Some(term) = self.propagation.as_mut() {
            term.plan(frame, place);
        }
    }

    /// The picture's map where layer propagation has offsets on it: the
    /// variance map, the reuse offsets and the term's, composed as the
    /// encoder's block planner composes them (`BlockAq::plan`), and its
    /// effect on the level (none on a picture holding its still cells);
    /// `None` where the term has none.
    fn add_propagation(&mut self, cells: Option<&PictureCells<'_>>) -> Option<f64> {
        let (Some(term), Some(cells)) = (self.propagation.as_mut(), cells) else {
            return None;
        };
        let reuse = self.reuse.as_ref().map_or(&[][..], DefaultReuse::offsets);
        // The term and the reuse offsets are pooled on the codec's squares;
        // the variance map under them is not.
        let pooled = self.map.pooled();
        if !term.compose(cells, reuse, (&mut self.offsets, &mut self.term_scratch)) {
            return None;
        }
        self.map.lend(MapSource::Offsets, pooled);
        if self.reuse.as_ref().is_some_and(DefaultReuse::holds) {
            return Some(0.);
        }
        let offsets = &self.offsets;
        let weighed = (0..offsets.len())
            .filter(|&cell| offsets[cell] != 0.)
            .map(|cell| (f64::from(cells.cells.bit_weight(cell)), offsets[cell]));
        Some(effective_block_offset(
            cells.cells.total_bit_weight(),
            weighed,
        ))
    }

    /// Refine the first key on the inter picture with `cells`, selected at
    /// quantizer `q`, the
    /// controller plans as its refining one
    /// (`LevelEngine::first_key_mc_block_refine`), at the camera motion
    /// of `hint`: the term's centred map is added to the picture's map (the
    /// reuse offsets pooled as the encoder pools them), and the step is
    /// shifted by its mean, so the picture's mean quantizer stays the
    /// planned one. Returns the shifted quantizer; `None` where
    /// the picture does not refine.
    fn refine_first_key(
        &mut self,
        q: u32,
        cells: Option<&PictureCells<'_>>,
        hint: &Complexity,
    ) -> Option<u32> {
        let term = self.first_key.as_mut()?;
        let cells = cells?;
        let scene = cells
            .scene_motion
            .filter(|scene| scene.len() == cells.grid.len())?;
        let mut plan = self.rc.first_key_mc_block_refine(q)?;
        let frame_camera = hint.motion.map_or(0., |m| m.camera_motion);
        plan.camera_motion = plan.camera_motion.max(frame_camera);
        let unit_log2 = cells
            .block_quantizers
            .map_or(Grid8::CELL.trailing_zeros() as u8, |grid| grid.side_log2);
        let facts = |cell: usize| {
            let motion = scene.get(cell);
            RefineCell {
                variance_sum: cells.cells.variance_sum(cell),
                vector: motion.vector,
                sad: u64::from(motion.sad),
            }
        };
        let shift = term.plan(&plan, (cells.grid.len(), cells.grid.cols, unit_log2), facts)?;
        self.compose_refinement(cells.grid.cols, unit_log2);
        Some(self.rc.apply_first_key_mc_frame_shift(shift))
    }

    /// The refining picture's map: the offsets planned so far, as the
    /// encoder's planner holds them (the variance map, or the reuse
    /// offsets pooled on the codec's squares), plus the first-key term's
    /// centred map.
    fn compose_refinement(&mut self, cols: usize, unit_log2: u8) {
        let Some(term) = self.first_key.as_ref() else {
            return;
        };
        let centred = term.centred();
        let planned = self.reuse.as_ref().map_or(&[][..], DefaultReuse::offsets);
        // The centred map and pooled reuse offsets are on the codec's
        // squares; offsets planned before them are as they were lent.
        let pooled = self.offsets.is_empty() || self.map.pooled();
        self.composed.clear();
        if self.offsets.is_empty() {
            self.composed.resize(centred.len(), 0.);
            if let Some(reuse) = self
                .reuse
                .as_ref()
                .filter(|_| planned.len() == centred.len())
            {
                let side = 1usize << unit_log2.saturating_sub(Grid8::CELL.trailing_zeros() as u8);
                // The term's own list of its offset cells, not a scan of the
                // grid (as `add_reuse` pools them).
                reuse.offset_cells(&mut self.nonzero);
                self.composed_cells.clear();
                pool_squares(
                    planned,
                    self.nonzero.iter().copied(),
                    (cols, side),
                    (&mut self.composed, &mut self.composed_cells),
                );
            }
        } else {
            self.composed.extend_from_slice(&self.offsets);
        }
        for (offset, &add) in self.composed.iter_mut().zip(centred) {
            if add != 0. {
                *offset += add;
            }
        }
        self.map.lend(MapSource::Composed, pooled);
        self.reads_realised = !self.reuse.as_ref().is_some_and(DefaultReuse::holds);
    }

    /// Add the planned reuse offsets to the picture's map and return their
    /// effect on the level: pooled on the
    /// codec's squares (`block_terms/pool.rs`), weighed by the planner's
    /// weights against its whole weight; none on a picture holding its
    /// still cells. With variance AQ on as well, `variance_hint` (the
    /// variance term's reading) over the summed map instead.
    fn add_reuse(&mut self, cells: Option<&PictureCells<'_>>, variance_hint: f64) -> f64 {
        let (Some(reuse), Some(cells)) = (self.reuse.as_ref(), cells) else {
            return variance_hint;
        };
        let planned = reuse.offsets();
        if planned.is_empty() {
            return variance_hint;
        }
        let holds = reuse.holds();
        let variance = !self.offsets.is_empty();
        reuse.offset_cells(&mut self.nonzero);
        if variance {
            for (offset, &add) in self.offsets.iter_mut().zip(planned) {
                *offset += add;
            }
            self.map.lend(MapSource::Offsets, false);
            return if holds { 0. } else { variance_hint };
        }
        self.map.lend(MapSource::Reuse, false);
        if holds {
            return 0.;
        }
        let Some(grid) = cells.block_quantizers else {
            return 0.;
        };
        let side = 1usize
            << grid
                .side_log2
                .saturating_sub(Grid8::CELL.trailing_zeros() as u8);
        // Only the cells pooled last picture hold a value.
        if self.pooled.len() == planned.len() {
            for &cell in &self.pooled_cells {
                self.pooled[cell] = 0.;
            }
        } else {
            self.pooled.clear();
            self.pooled.resize(planned.len(), 0.);
        }
        self.pooled_cells.clear();
        pool_squares(
            planned,
            self.nonzero.iter().copied(),
            (cells.grid.cols, side),
            (&mut self.pooled, &mut self.pooled_cells),
        );
        if self.pooled_cells.is_empty() {
            return 0.;
        }
        let pooled = &self.pooled;
        let weighed = self
            .pooled_cells
            .iter()
            .map(|&cell| (f64::from(cells.cells.bit_weight(cell)), pooled[cell]));
        effective_block_offset(cells.cells.total_bit_weight(), weighed)
    }

    /// A spare-budget refinement of a held picture plans at least one step
    /// finer than the picture shown (`LevelEngine::set_refine_cap`).
    fn cap_refinement(&mut self, frame: &FrameParams<'_>) {
        if let Some(shown) = frame.reference_step.filter(|_| {
            frame
                .hold
                .is_some_and(|h| h.verdict == HoldVerdict::Refinement)
        }) {
            self.rc.set_refine_cap(shown);
        }
    }

    /// The decision on picture `frame`, which may spend `share` of the
    /// stream's budget.
    pub(super) fn compute(&mut self, frame: &FrameParams<'_>, share: &LayerShare) -> Decision<'_> {
        if let Some(model) = &mut self.packet_forecast {
            if frame.scene_change {
                *model = PacketForecast::default();
            }
            model.begin_picture();
            if frame.kind == FrameKind::Key {
                model.plan_key(frame.ids.picture, frame.key_cause);
            }
        }
        // A spatial layer indexes its own pictures (its count of them); a
        // single-layer stream, by the picture's id.
        self.index = match self.spatial_pictures.as_mut() {
            Some(count) => {
                let index = *count;
                *count += 1;
                index
            }
            None => frame.ids.picture,
        };
        if self.spatial_pictures.is_none() {
            self.rc
                .set_frames_to_key(frame.frames_to_next_key.map(u64::from));
        }
        if self.resized {
            self.restart_terms(frame);
        }
        let key = frame.kind == FrameKind::Key;
        let place = frame.cadence.map(|c| (c.position, c.length));
        let position = self.position(frame.temporal, place);
        let base_layer = !key && !frame.repeat && position.layer == 0;
        self.cadence_anchor = base_layer
            .then(|| self.rc.layered_cadence_base(position, self.index))
            .flatten();
        if frame.droppable && self.rc.should_drop(frame.protected_after) {
            if let Some(shadow) = &mut self.flat_price {
                *shadow = FlatPrice::default();
            }
            self.rc.drop_frame();
            return Decision::Drop;
        }
        self.repeat = frame.repeat;
        if frame.repeat {
            return self.code_repeat(frame, position);
        }
        let duplicate = !key
            && self.spatial_pictures.is_none()
            && self.duplicate_in_motion(frame, position.is_flat());
        self.passes_place = duplicate;
        // One pass over the picture's cells, read by the block plan and the
        // rate plan.
        let mut hint = self.hints(frame, key, duplicate);
        // The learned model's facts first: a key's allowance read by the
        // block plan is its forecast.
        self.plan_size_model(frame, key);
        // The block plan comes first: the rate plan reads its offsets'
        // effect on the level.
        self.plan_reuse(frame, position, &hint, share);
        self.plan_propagation(frame, position, &hint);
        // Set before each picture's plan, which reads it.
        self.rc.set_cadence_depth(frame.inheritance_strength);
        let previous_was_key = self.rc.last_key;
        let variance_hint = self.plan_map(frame.blocks.as_ref());
        hint.block_qp_offset = match self.add_propagation(frame.blocks.as_ref()) {
            Some(offset) => offset,
            None => self.add_reuse(frame.blocks.as_ref(), variance_hint),
        };
        if let Some(offset) = self.concentrate(frame, &hint) {
            hint.block_qp_offset = offset;
        }
        self.reads_realised =
            self.map.lent() && !self.reuse.as_ref().is_some_and(DefaultReuse::holds);
        self.cap_refinement(frame);
        let q = self
            .rc
            .select_within(key, self.index, hint, position, share, frame.hard_room_bits);
        // As the legacy path: the selected step, then the imposed one or the
        // refinement (never both), then its shift of the step.
        let refined = if key || frame.forced.is_some() {
            None
        } else {
            self.refine_first_key(q, frame.blocks.as_ref(), &hint)
        };
        self.unrefined_step = refined.filter(|&shifted| shifted < q).map(|_| {
            self.step_of(q.min(self.native_max))
                .min(self.max_signalled_step)
        });
        let q = if let Some(forced) = frame.forced {
            self.force(forced)
        } else {
            refined.unwrap_or(q)
        };
        self.wanted_distortion = self.rc.wants_distortion();
        let intent = if self.rc.refine_tool_overrides().is_some() {
            CodingIntent::RefineReference
        } else {
            CodingIntent::Ordinary
        };
        self.list_map();
        let price = self.rtc_price(
            frame,
            q,
            previous_was_key,
            refined.is_some(),
            intent,
            position,
        );
        let (q, price) = self.fit_ordinary_inter(frame, q, refined.is_some(), intent, price);
        self.code(q, intent, price)
    }

    fn fit_ordinary_inter(
        &mut self,
        frame: &FrameParams<'_>,
        q: u32,
        refined: bool,
        intent: CodingIntent,
        price: Option<f64>,
    ) -> (u32, Option<f64>) {
        let Some(model) = &self.packet_forecast else {
            return (q, price);
        };
        if frame.kind == FrameKind::Key
            || self.passes_place
            || frame.scene_change
            || frame.forced.is_some()
            || refined
            || intent != CodingIntent::Ordinary
        {
            return (q, price);
        }
        let measured = model.used()
            || self
                .flat_price
                .as_ref()
                .is_some_and(|model| model.quote.is_some());
        let reference_static_share = if frame.referenced {
            f64::from(frame.complexity.low_motion_share().unwrap_or(0.)).clamp(0., 1.)
        } else {
            0.
        };
        let fitted = self.rc.fit_inter_packet(
            price.filter(|_| measured),
            PacketForecast::inter_elasticity(),
            reference_static_share,
        );
        (self.rc.current, fitted.or(price))
    }

    /// Carry the reference and advance the cadence on a coded repeat.
    fn code_repeat(&mut self, frame: &FrameParams<'_>, position: LayerPosition) -> Decision<'_> {
        if let Some(shadow) = &mut self.flat_price {
            *shadow = FlatPrice::default();
        }
        self.map.withdraw();
        self.reads_realised = false;
        if let Some(reuse) = self
            .reuse
            .as_mut()
            .filter(|_| DefaultReuse::on_chain(frame))
        {
            reuse.unanalysed(frame);
        }
        // A repeat is not planned: it passes a base place on, and is
        // charged as held time with bits (`repeat_frame`).
        self.passes_place = position.is_flat() && self.rc.is_cadence_base(self.index);
        let q = self.rc.current;
        Decision::Code(CodeDecision {
            record_leaves: self.records_leaves(),
            // A repeat feeds no distortion (`feedback`).
            picture_mse: false,
            ..CodeDecision::at(self.step_of(q))
        })
    }

    /// Price the first coding from the hybrid's prior measurements.
    fn rtc_price(
        &mut self,
        frame: &FrameParams<'_>,
        q: u32,
        previous_was_key: bool,
        refined: bool,
        intent: CodingIntent,
        position: LayerPosition,
    ) -> Option<f64> {
        self.packet_forecast.as_ref()?;
        let key = frame.kind == FrameKind::Key;
        let eligible = !key && !self.passes_place && frame.forced.is_none() && !frame.scene_change;
        let step = self.step_of(q);
        let mapped = self.map.lent();
        let price = if self.packet_forecast.is_some()
            // Refinement can compose a map even without a backend tool override.
            && !refined
            && intent == CodingIntent::Ordinary
            && eligible
        {
            self.packet_forecast
                .as_mut()
                .and_then(|model| {
                    let learned =
                        model.plan(frame, self.rc.pixels, step, self.rc.last_budget, mapped);
                    if frame.temporal == 0 && !mapped {
                        model.child_price(
                            frame.ids.primary,
                            self.rc.pixels,
                            step,
                            self.rc.last_predicted,
                            learned,
                        )
                    } else {
                        learned
                    }
                })
                .or_else(|| {
                    if !previous_was_key || mapped {
                        return None;
                    }
                    self.packet_forecast.as_ref()?.opening_price(
                        frame,
                        self.rc.pixels,
                        step,
                        self.rc.last_predicted,
                    )
                })
        } else if refined && mapped {
            self.packet_forecast.as_mut().and_then(|model| {
                model.refinement_price(
                    frame.ids.picture,
                    self.rc.pixels,
                    step,
                    self.rc.predicted_bits(q),
                    self.rc.last_budget,
                )
            })
        } else {
            None
        };
        if self.flat_price.is_some() {
            let drain = self.rc.channel_drain();
            let place = frame.cadence.filter(|_| {
                eligible
                    && position.is_flat()
                    && frame.temporal == 0
                    && frame.spatial == 0
                    && !refined
                    && intent == CodingIntent::Ordinary
            });
            if let Some(shadow) = &mut self.flat_price {
                shadow.plan(place, step, drain);
            }
        }
        let base_price = self.flat_price.as_ref().and_then(|model| model.quote);
        base_price.map(|(bits, _)| bits).or(price)
    }

    /// A coding of the picture last decided: a trial's re-code, or the
    /// kept coding's charge.
    // With 32-bit pointers (wasm32) `Feedback` stays under the lint's
    // by-value limit and it does not fire.
    #[cfg_attr(
        target_pointer_width = "64",
        expect(
            clippy::large_types_passed_by_value,
            reason = "as `RateControl::feedback` passes it: one `Copy` value a coding"
        )
    )]
    pub(super) fn feedback(&mut self, event: Feedback<'_>) -> Option<Retry> {
        match event {
            // The level engine predicts its re-code at the size it aimed it
            // at (`recode_fill` of its room).
            Feedback::Trial(attempt) => {
                if let Some(model) = &mut self.packet_forecast {
                    model.trial(attempt);
                }
                self.rc
                    .observe_coding(attempt.step, attempt.effective_step, attempt.bits);
                self.rc
                    .note_trial(attempt.effective_step, attempt.lambda_scale);
                let quantizer = self.rc.recode_quantizer(
                    attempt.bits,
                    self.trial_block_ratio(&attempt),
                    attempt.steered,
                );
                quantizer.map(|q| Retry {
                    step: self.step_of(q),
                    forecast_bits: Some(self.rc.last_predicted),
                })
            }
            Feedback::Kept(attempt, stats) => {
                if let Some(shadow) = &mut self.flat_price {
                    shadow.kept(attempt.bits, attempt.step * attempt.lambda_scale.sqrt());
                }
                if let Some(model) = &mut self.packet_forecast {
                    if self.rc.last_key && !self.repeat {
                        model.kept_key(attempt, self.rc.pixels);
                    }
                    model.kept(attempt, self.rc.pixels);
                }
                if std::mem::take(&mut self.passes_place) {
                    self.rc.pass_cadence_place();
                }
                // The reuse term follows every picture of its chain, a
                // repeat included.
                if let Some(reuse) = self.reuse.as_mut() {
                    reuse.kept(attempt.step, &stats);
                }
                if let Some(propagation) = self.propagation.as_mut() {
                    propagation.kept(&stats);
                }
                if self.repeat {
                    self.rc.repeat_frame(attempt.bits);
                    return None;
                }
                // Without its map, offsets the encoder's in-frame steering
                // realised, which the level engine reads as well.
                let steered = !self.map.lent();
                if stats.flat_coding {
                    // The encoder dropped the map (its last-resort strict
                    // re-code): learnt at the planned ratio, the flat result
                    // would read as the map's.
                    self.rc.set_realised_block_offset(0.);
                } else if let Some(realised) = stats
                    .realised_offsets
                    .filter(|_| self.reads_realised || steered)
                {
                    let offset = realised_offset(&realised, steered);
                    self.rc.set_realised_block_offset(offset);
                }
                self.rc
                    .observe_coding(attempt.step, attempt.effective_step, attempt.bits);
                self.rc.observe_kept_coding(
                    attempt.bits,
                    stats.coded.map(|c| f64::from(c.skip_share)),
                );
                self.rc.feedback(attempt.bits);
                if let Some(share) = stats.noise_skipped_share {
                    self.rc.observe_noise_skip(share);
                }
                if let Some(mse) = stats
                    .luma_mse
                    .filter(|_| self.wanted_distortion && self.rc.wants_distortion())
                {
                    self.rc.observe_distortion(mse);
                }
                None
            }
        }
    }

    /// Whether a block term is on (the port then returns block maps,
    /// [`super::DefaultController`]'s `returns_block_maps`).
    pub(super) fn maps_blocks(&self) -> bool {
        self.variance.is_some()
            || self.reuse.is_some()
            || self.first_key.is_some()
            || self.propagation.is_some()
            || self.concentration.is_some()
    }

    /// What the engine counts and plans, for the encoder's statistics.
    pub(super) fn statistics(&self) -> ControllerStats {
        let stats = self.rc.stats();
        ControllerStats {
            peak_overflows: stats.peak_overflows,
            target_unreachable_frames: stats.target_unreachable_frames,
            plan: stats.plan,
        }
    }

    /// The rate log's columns.
    pub(super) fn debug_state(&self) -> Vec<(&'static str, f64)> {
        // The plan of the last picture planned and the buffer after it, as
        // the rate log's columns.
        let stats = self.rc.stats();
        let plan = stats.plan;
        let mut state = vec![
            ("budget_bits", plan.budget_bits),
            ("predicted_bits", plan.predicted_bits),
            ("level_q", f64::from(plan.level_quantizer)),
            ("cadence_offset", plan.cadence_offset),
            ("static_fraction", plan.static_fraction),
            ("spatial_hint", plan.spatial_hint),
            ("temporal_hint", plan.temporal_hint),
            ("camera_motion", plan.camera_motion),
            ("compensable", plan.compensable),
            ("excess_bits", plan.excess_bits),
            ("debit_bits", plan.debit_bits),
            ("buffer_fullness", stats.buffer_fullness),
            // The last key's planned loan not yet repaid: what the benchmark
            // excludes from the rate error of a window that ends before the
            // loan is repaid (`eval/nceval/cbr.py` `final_key_loan_bits`).
            (KEY_LOAN_STATE, stats.key_loan_bits),
        ];
        state.push(("learned_margin", self.rc.learned_margin()));
        state.push((
            crate::rate_control::api::LEARNED_SIGNALLED_STEP_STATE,
            self.rc.learned_signalled_step(),
        ));
        if let Some(step) = self.unrefined_step {
            state.push((crate::rate_control::api::UNREFINED_STEP_STATE, step));
        }
        if let Some((price, step)) = self.flat_price.as_ref().and_then(|s| s.quote) {
            state.push(("flat_shadow_bits", price));
            state.push(("flat_shadow_step", step));
        }
        if let Some(model) = &self.packet_forecast {
            state.push((
                "rtc_inter_price",
                f64::from(
                    model.used() && self.flat_price.as_ref().is_none_or(|s| s.quote.is_none()),
                ),
            ));
            state.push((
                "rtc_refinement_map",
                f64::from(self.map.source == MapSource::Composed),
            ));
        }
        state
    }

    /// What frame hold reads of the layer.
    pub(super) fn hold_view(&self) -> HoldView {
        HoldView {
            inter_bits: self.rc.inter_frame_budget(),
            inter_step: self.rc.inter_level().map(|q| self.step_of(q)),
            queue_share: self.rc.stats().buffer_fullness,
        }
    }

    /// A receiver's report, passed to the level engine: picture ids are
    /// its frame indices (the layer indexes pictures by their id).
    pub(super) fn receiver_report(&mut self, report: ReceiverReport) {
        match report {
            ReceiverReport::Acknowledged { picture } => self.rc.acknowledge_frame(picture),
            ReceiverReport::Lost { picture } => self.rc.report_frame_loss(picture),
            // A repair key is noted as a request: the engine's backoff marks
            // an unacknowledged key lost either way.
            ReceiverReport::KeyRequested(KeyRequest::Receiver | KeyRequest::LossRepair) => {
                self.rc.note_keyframe_requested();
            }
            ReceiverReport::PacketLossRate(rate) => self.rc.set_packet_loss_rate(rate),
        }
    }

    /// What the layer reads of a kept coding.
    pub(super) fn measurements(&self) -> Measurements {
        // The reuse term reads the kept leaves (it measures the cells' errors
        // it reads); layer propagation the kept leaves with their survival
        // shares. The key quality match's luma MSE is asked picture by
        // picture (`code`).
        let (reuse, propagation) = (self.reuse.is_some(), self.propagation.is_some());
        Measurements {
            kept_leaves: reuse || propagation,
            leaf_survival: propagation,
            // The learned model's second stage reads each kept picture's
            // skip share.
            coded_shares: true,
            ..Measurements::default()
        }
    }
}

/// The key's planning hint: per 8x8 cell, `1 + sqrt` of its sum of squared
/// deviations.
fn spatial_hint(cells: &PictureCells<'_>) -> f64 {
    cells
        .cells
        .variance_sums()
        .map(|sum| 1. + f64::from(sum).sqrt())
        .sum()
}

/// The single offset, QP units, the level engine reads for the blocks
/// a kept coding realised: its effective offset (`RATE_EXPONENT` over
/// the planner's weights), from the leaves the encoder lists, as
/// `Encoder::realised_block_offset` computes it. Without its map
/// (`by_area`), the offsets are in-frame steering's, which the engine
/// weighs by area.
pub(super) fn realised_offset(realised: &RealisedOffsets<'_>, by_area: bool) -> f64 {
    if by_area {
        let leaves = realised
            .leaves
            .iter()
            .map(|leaf| (f64::from(leaf.area), leaf.qp_offset));
        effective_block_offset(realised.total_area as f64, leaves)
    } else {
        let leaves = realised
            .leaves
            .iter()
            .map(|leaf| (leaf.weight, leaf.qp_offset));
        effective_block_offset(realised.total_weight, leaves)
    }
}
