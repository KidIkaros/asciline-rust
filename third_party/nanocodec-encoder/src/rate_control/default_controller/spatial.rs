//! The rate control of a spatially scalable stream: `DefaultController`'s
//! spatial mode ([`DefaultSpatialController`], `rate.controller` 0 on a stream with
//! spatial layers), driven through the rate control trait.
//!
//! Its pieces: the per-layer controllers' budgets
//! ([`split_rate_control`]), the combined buffer every layer of a temporal
//! unit shares and its upward rate split ([`CombinedCbrBuffer`]), the
//! top-down unit drop rule ([`decide_unit_drop_layers`]) and a decimated
//! enhancement layer's clock ([`EnhancementClock`]). They live here rather
//! than in the encoder's spatial planner so that the controller does not
//! depend on the encoder's internals: they read only the stream's rate
//! settings and the public spatial configuration ([`crate::InterLayerMode`]).
//!
//! The controller holds one [`Layer`] per spatial layer (its own level
//! controller and block terms, `Layer::in_spatial_stream`), the combined
//! buffer, the enhancement clock and the unit in hand, and makes each
//! layer's calls, in the spatial encode's order (`spatial_encode.rs`,
//! `spatial_encode/*.rs`), from the trait's:
//! - `advance`: the input's interval; an input that advanced and was never
//!   planned was held (`hold_spatial_tu`), which the port settles at the
//!   next `advance` or `configure`;
//! - `plan_unit`: the layers' intervals and the top-down drop rule
//!   (`plan_unit_drop`) from the due layers' permissions; a dropped unit's
//!   or layer's controller calls (`drop_spatial_tu`, `analyze_and_commit_s0`);
//! - `compute`, bottom up: the layer's share of the unit
//!   ([`CombinedCbrBuffer::plan_share`], `layer_share`), with the upward
//!   reallocation of a lower layer's unspent bits (`prepare_upper_layer_budget`),
//!   and the layer's decision on it; its room is the smaller of the layer
//!   controller's and the unit's (the combined re-code's);
//! - `feedback`: a trial asks the layer's re-code, then the combined one
//!   (`spatial_recode_plan`); the kept coding charges the layer, the hit
//!   rate and the forfeit of unspent bits (`finish_upper_layer_reallocation`,
//!   `encode_s0_layer`), and the unit's last kept picture closes the combined
//!   buffer with the unit's bits, the container's included
//!   ([`KeptStats::container_bits`]: the layers' size models learn their
//!   payload alone);
//! - `hold_view_of`: every layer's inter budget, the probed layer's level,
//!   the combined buffer's fullness (`spatial_hold_due`, `finish_spatial_tu`).
//!
//! Deliberate choices where the rate-control path deleted on 2026-12-08
//! had a gap (owner, 2026-12-07: a replacement need not reproduce a defect):
//! - receiver reports: that path told its layer controllers of no
//!   acknowledgement or loss on a spatial stream, and a key request or loss
//!   rate only to the controller of the layer last coded (the active one,
//!   `encoder/receiver_reports.rs`). The port gives each acknowledged or lost
//!   picture to the layer that coded it, at that layer's own index (the
//!   encoder names each spatial picture by its id), and a key request and the
//!   loss rate to every layer;
//! - a key period change reaches every layer, at its own picture rate (the
//!   old path told the active layer alone);
//! - at a strict rate cut the encoder's queue keeps the bits it holds, where
//!   the old combined buffer clipped its occupancy to the new buffer and
//!   then overruns the channel (`tools/dev/rc_feature_identity.py`,
//!   `l2_strict_cut`, with the replay's numbers).
//!
//! Its parity with the old path (selector 0, before 2026-12-08) was checked by the
//! spatial features of `tools/dev/rc_feature_identity.py`: every one identical on AV1 and
//! VP9 but `l2_strict_cut` (above); an L3 unit keeping S0 alone was not
//! reached there (the encoder's own tests code it under selector 2).
//!
//! The key horizon the encoder gives each picture
//! ([`FrameParams::frames_to_next_key`], from `Encoder::key_horizon` in the
//! layer's cadence) reaches the layers' block terms (the reuse term's
//! horizon) but not their controllers, which keep their own schedule as
//! in a spatial stream (`Layer::in_spatial_stream`).

mod rate_split;
mod unit_drop;
pub(crate) use rate_split::ShareRequest;
pub use rate_split::{CombinedCbrBuffer, LayerRateBudget, split_rate_control};
pub use unit_drop::{EnhancementClock, LayerDropFacts, SpatialUnitDrop, decide_unit_drop_layers};

use super::layer::Layer;
use super::{changed_settings, nominal_interval};
use crate::config::{Codec, FrameRate};
use crate::loss_rate::HISTORY_LEN;
use crate::params::RateParams;
use crate::qp_cadence::LayerLadder;
use crate::rate_control::api::{
    Attempt, CodeDecision, ControllerStats, Decision, Feedback, FrameKind, FrameParams, HoldView,
    KEY_LOAN_STATE, KeptStats, LayerBudget, LayerDue, Measurements, RateConfig, RateControl,
    ReceiverReport, Retry, StructureChoice, StructureOptions, kept_prefix,
};
use crate::rate_control::{
    LayerShare, LevelEngine, RateControlConfig, RateControlError, RateModel, RecodeRule,
    quantizer_for_step,
};
use crate::spatial::{InterLayerMode, MAX_SPATIAL_LAYERS};
use std::collections::VecDeque;
use std::time::Duration;

/// What the spatial controllers are set up from: the stream's spatial
/// configuration (`SpatialConfig`) and codec, as `set_spatial_rate_control`
/// reads them.
#[derive(Clone, Debug)]
pub(crate) struct SpatialSetup {
    /// Each layer's nominal share of the target
    /// (`SpatialConfig::layer_rate_shares`).
    pub shares: Vec<f64>,
    /// A two-layer stream's `S1` codes every this many units.
    pub enhancement_interval: u32,
    /// `spatial.inter_layer`.
    pub inter_layer: InterLayerMode,
    /// Each layer's coded picture width and height, luma samples.
    pub layer_sizes: Vec<(usize, usize)>,
    /// The re-code rule (`rate.recode_*`) the combined re-code reads.
    pub recode: RecodeRule,
    /// The stream's key period, units.
    pub intra_period: u32,
    /// The configured quantizer: each layer's last quantizer before its
    /// first picture.
    pub fixed_quantizer: u32,
    /// The codec's coarsest native quantizer (`max_quantizer`).
    pub native_max: u32,
    /// The stream's codec (the learned size model's codec input).
    pub codec: Codec,
    /// What each layer's controller is built from: the codec's model (with
    /// its planning headroom), steps, the stream's `rate.*` parameters and
    /// each layer's ladder.
    pub model: RateModel,
    pub steps: Vec<f64>,
    pub params: RateParams,
    pub ladders: Vec<LayerLadder>,
}

impl SpatialSetup {
    /// Layer `sid`'s luma samples.
    fn layer_pixels(&self, sid: usize) -> usize {
        let (width, height) = self.layer_sizes[sid];
        width * height
    }

    /// Each layer's controller settings for the stream's `stream` settings
    /// at `frame_rate` ([`split_rate_control`]).
    ///
    /// # Errors
    /// A target below a bit per second per layer, or no buffer.
    pub(crate) fn layer_budgets(
        &self,
        stream: RateControlConfig,
        frame_rate: FrameRate,
    ) -> Result<Vec<LayerRateBudget>, RateControlError> {
        split_rate_control(
            stream,
            &self.shares,
            frame_rate,
            self.intra_period,
            self.enhancement_interval,
            self.inter_layer,
        )
    }

    /// One level controller per layer, at its share of `stream` and its
    /// picture size, as `set_spatial_rate_control` builds them.
    ///
    /// # Errors
    /// Settings a layer's controller refuses.
    pub(crate) fn layer_controllers(
        &self,
        stream: RateControlConfig,
        frame_rate: FrameRate,
    ) -> Result<Vec<LevelEngine>, RateControlError> {
        let budgets = self.layer_budgets(stream, frame_rate)?;
        let layers = budgets
            .into_iter()
            .zip(&self.layer_sizes)
            .zip(&self.ladders);
        layers
            .enumerate()
            .map(|(sid, ((budget, &(width, height)), &ladder))| {
                let mut rc = LevelEngine::new(
                    budget.config,
                    self.model,
                    budget.frame_rate,
                    budget.intra_period,
                    self.fixed_quantizer,
                    self.steps.clone(),
                    width * height,
                    &self.params,
                    ladder,
                )?;
                rc.mark_spatial_layer();
                rc.set_codec(self.codec);
                if sid == 1 && self.clears_enhancement_loan() {
                    rc.clear_key_loan();
                }
                Ok(rc)
            })
            .collect()
    }

    /// Whether `S1` of a two-layer stream is decimated and predicts from
    /// `S0` on inter units, so its controller starts with no key loan
    /// (`set_spatial_rate_control`).
    pub(crate) fn clears_enhancement_loan(&self) -> bool {
        self.inter_layer.active_on_inter_unit() && self.enhancement_interval > 1
    }

    /// The decimation of layer `spatial`'s pictures: `N` for `S1` of a
    /// two-layer stream, else every unit.
    fn decimation(&self, spatial: usize) -> u32 {
        if spatial == 1 && self.shares.len() == 2 {
            self.enhancement_interval.max(1)
        } else {
            1
        }
    }
}

/// The temporal unit in hand.
#[derive(Clone, Copy, Debug, Default)]
struct Unit {
    /// Layers coded, from the bottom.
    kept: u8,
    /// `S1`'s interval when it codes in this unit (its clock's).
    s1_interval: Option<f64>,
    /// Whether the unit is a key unit (its base picture is a key).
    key: bool,
    /// The layer being coded, whether it restarts, whether a layer above it
    /// is coded, and its codings so far.
    layer: usize,
    restarts: bool,
    has_upper: bool,
    codings: u32,
    /// Bits the unit's kept pictures took so far.
    spent: u64,
    /// Unspent lower-layer bits reallocated to the layer being coded, and
    /// those `S0` carries directly to `S2`.
    reallocated: f64,
    carry_s2: f64,
    /// The layer's nominal inter budget before it is coded (0 where it
    /// forfeits nothing), and the reallocated bits it received.
    nominal: f64,
    incoming: f64,
}

/// `DefaultController`'s spatial mode: one level controller per spatial layer,
/// driven only through the trait (module doc).
#[derive(Debug)]
pub(crate) struct DefaultSpatialController {
    layers: Vec<Layer>,
    /// How the structure is chosen (`structure_chooser.rs`), reading the
    /// base layer's engine: every spatial layer follows the base layer's
    /// pattern. `None` only before [`Self::with_structure_choice`].
    structure: Option<super::StructureChooser>,
    cbr: CombinedCbrBuffer,
    clock: EnhancementClock,
    setup: SpatialSetup,
    /// The stream's rate settings in force (`RateControlConfig`), the layers'
    /// split of them.
    stream: RateControlConfig,
    /// The settings last configured (`None` before the first), the nominal
    /// interval of untimed inputs and its length, seconds.
    config: Option<RateConfig>,
    nominal: Duration,
    nominal_dt: f64,
    /// The input's interval (`None`: the nominal one), whether it advanced
    /// and was not planned yet, and how many inputs were planned.
    interval: Option<f64>,
    unplanned: bool,
    planned: u64,
    unit: Unit,
    /// Each layer's quantizer of its last kept picture, native.
    last_quantizer: [u32; MAX_SPATIAL_LAYERS],
    /// The last layer coded (its plan is the rate log's), and the unit's
    /// output layer.
    active: usize,
    output: usize,
    /// Each layer's recent pictures: their ids and the layer controller's
    /// index of each, which receiver reports resolve against (as many as the
    /// controller's own record keeps, `loss_rate.rs`).
    sent: Vec<VecDeque<(u64, u64)>>,
    /// As [`super::DefaultController`]: in-frame steering.
    steered: bool,
}

impl DefaultSpatialController {
    /// The port driving `layers` (bottom up, each built for its budget of
    /// `stream` from `setup.layer_budgets`) at `frame_rate`.
    /// The controller choosing its temporal structure as `params` set, from
    /// its base layer's engine.
    ///
    /// # Errors
    ///
    /// A fold set (`rate.structure_model_fold`) the build's table does not
    /// hold.
    pub(crate) fn with_structure_choice(
        mut self,
        params: &crate::params::RateParams,
    ) -> Result<Self, RateControlError> {
        self.structure = Some(super::StructureChooser::new(params, &self.layers[0].rc)?);
        Ok(self)
    }

    pub(crate) fn new(
        layers: Vec<Layer>,
        stream: RateControlConfig,
        frame_rate: FrameRate,
        setup: SpatialSetup,
    ) -> Self {
        let cbr = CombinedCbrBuffer::with_share_caps(stream, frame_rate, &setup.shares)
            .with_inter_layer(setup.inter_layer);
        let top = layers.len().saturating_sub(1);
        let sent = layers
            .iter()
            .map(|_| VecDeque::with_capacity(HISTORY_LEN))
            .collect();
        Self {
            sent,
            layers,
            structure: None,
            cbr,
            clock: EnhancementClock::default(),
            stream,
            config: None,
            nominal: nominal_interval(frame_rate),
            nominal_dt: rate_split::nominal_dt(frame_rate),
            interval: None,
            unplanned: false,
            planned: 0,
            unit: Unit::default(),
            last_quantizer: [setup.fixed_quantizer; MAX_SPATIAL_LAYERS],
            active: top,
            output: 0,
            setup,
            steered: false,
        }
    }

    /// As [`super::DefaultController::with_steering`].
    pub(crate) fn with_steering(mut self, steered: bool) -> Self {
        self.steered = steered;
        self
    }

    /// An input that advanced and was never planned was held: the base layer
    /// (and every layer, when each is due every unit) holds its interval, the
    /// enhancement clock advances and the combined buffer drains
    /// (`hold_spatial_tu`).
    fn settle_hold(&mut self) {
        if !std::mem::take(&mut self.unplanned) {
            return;
        }
        let interval = self.interval;
        let every_unit = self.setup.enhancement_interval <= 1;
        for (sid, layer) in self.layers.iter_mut().enumerate() {
            if sid == 0 || every_unit {
                layer.rc.set_frame_interval(interval);
                layer.rc.hold_frame();
            }
        }
        if !every_unit {
            self.clock.advance(interval, self.nominal_dt);
        }
        self.cbr.observe_tu(0, interval, false);
    }

    /// The share of the unit the re-code may fill (`recode_ceiling`).
    fn ceiling(&self) -> f64 {
        self.setup.recode.ceiling(self.stream.strict_buffer)
    }

    /// The native quantizer of sample-level `step` on layer `sid`.
    fn quantizer_of(&self, sid: usize, step: f64) -> u32 {
        let rc = &self.layers[sid].rc;
        let top = u32::try_from(rc.steps.len() - 1).unwrap_or(u32::MAX);
        quantizer_for_step(&rc.steps, (0, top), step / rc.calibration.sample_step_scale)
    }

    /// Replay a dropped unit's controller calls (`drop_spatial_tu`).
    fn drop_unit(&mut self, s1_due: bool) {
        let interval = self.interval;
        if s1_due && self.setup.enhancement_interval <= 1 {
            for layer in &mut self.layers[1..] {
                layer.rc.set_frame_interval(interval);
                layer.rc.drop_frame();
            }
            self.clock = EnhancementClock::default();
        }
        self.layers[0].rc.drop_frame();
        self.cbr.observe_tu(0, interval, false);
    }

    /// Commit a unit keeping `kept` of its layers (`analyze_and_commit_s0`):
    /// `S1`'s interval taken from its clock, and the controllers of the
    /// layers left out told.
    fn commit_unit(&mut self, kept: u8, s1_due: bool, first: bool) {
        let s1_interval = if !s1_due {
            None
        } else if first {
            self.clock = EnhancementClock::default();
            None
        } else {
            self.clock.take(self.setup.enhancement_interval)
        };
        if s1_due && kept < 2 {
            let s1 = &mut self.layers[1].rc;
            s1.set_frame_interval(s1_interval);
            s1.drop_frame();
        }
        for layer in self.layers.iter_mut().skip(2.max(usize::from(kept))) {
            layer.rc.drop_frame();
        }
        self.unit = Unit {
            kept,
            s1_interval,
            ..Unit::default()
        };
    }

    /// Start layer `sid`'s picture `frame`: the unit's state for it, as the
    /// spatial encode sets it before the layer's plan (`encode_s0_layer`,
    /// `prepare_upper_layer_state`, `prepare_upper_layer_budget`).
    fn start_layer(&mut self, sid: usize, frame: &FrameParams<'_>) {
        let restarts = frame.kind == FrameKind::Key;
        let has_upper = sid + 1 < usize::from(self.unit.kept);
        let unit = &mut self.unit;
        (unit.layer, unit.restarts, unit.has_upper, unit.codings) = (sid, restarts, has_upper, 0);
        if sid == 0 {
            unit.key = restarts;
            (unit.spent, unit.reallocated, unit.carry_s2) = (0, 0., 0.);
            unit.nominal = if restarts {
                0.
            } else {
                self.layers[0].rc.inter_frame_budget()
            };
            unit.incoming = 0.;
            return;
        }
        let interval = if sid == 1 {
            unit.s1_interval
        } else {
            self.interval
        };
        self.layers[sid].rc.set_frame_interval(interval);
        if sid == 1 && has_upper && !restarts && self.unit.reallocated > 0. {
            let s2_level = self.layers.get(2).and_then(|l| l.rc.inter_level());
            let (r1, carry) = self.cbr.split_s0_reallocation_for_s1(
                self.unit.reallocated,
                static_fraction(frame),
                self.setup.layer_pixels(1),
                s2_level,
            );
            (self.unit.reallocated, self.unit.carry_s2) = (r1, carry);
        }
        self.unit.nominal = if !restarts && has_upper {
            self.layers[sid].rc.inter_frame_budget()
        } else {
            0.
        };
        self.unit.incoming = self.unit.reallocated;
    }

    /// Layer `sid`'s share of the unit (`layer_share`).
    fn share(&self, sid: usize, frame: &FrameParams<'_>) -> LayerShare {
        let restarts = frame.kind == FrameKind::Key;
        // A restart from the lower layer names it as its primary reference.
        let from_lower_key = sid > 0 && restarts && frame.ids.primary.is_some();
        let lower_quantizer = if from_lower_key {
            self.last_quantizer[sid - 1]
        } else {
            self.last_quantizer[sid]
        };
        self.cbr.plan_share(&ShareRequest {
            spatial_id: u8::try_from(sid).unwrap_or(u8::MAX),
            key: restarts,
            from_lower_key,
            has_coded_upper_layer: self.unit.has_upper,
            inter_layer: self.setup.inter_layer,
            enhancement_interval: self.setup.enhancement_interval,
            interval: self.interval,
            ceiling: self.ceiling(),
            prior_layer_bits: self.unit.spent,
            lower_quantizer,
            reallocated_bits: self.unit.reallocated,
            static_fraction: static_fraction(frame),
            layer_pixels: self.setup.layer_pixels(sid),
            upper_inter_level: self.layers.get(sid + 1).and_then(|l| l.rc.inter_level()),
            // The start-up look-ahead does not reach a plugged controller.
        })
    }

    /// The unit's room for the layer being coded: what the combined
    /// re-code tests a coding against (`combined_recode_step`); `None`
    /// with the re-code off.
    fn unit_room(&self) -> Option<f64> {
        let ceiling = self.ceiling();
        (ceiling > 0.).then(|| {
            self.cbr
                .remaining_tu_room(self.interval, ceiling, self.unit.spent)
        })
    }

    /// The combined re-code of a coding of `bits` at `step` the layer's own
    /// re-code kept (`combined_recode_step`): a coarser step by the share of
    /// the unit's room it overran. Its blocks realised `realised_ratio`
    /// (`Layer::trial_block_ratio`), which the layer learns the discarded
    /// coding at and the retry is solved from, as a layer's own re-code;
    /// past it only where steering acted in the coding (`steered`,
    /// `Attempt::steered`).
    fn combined_retry(
        &mut self,
        bits: u64,
        step: f64,
        realised_ratio: f64,
        steered: bool,
    ) -> Option<Retry> {
        let sid = self.unit.layer;
        let quantizer = self.quantizer_of(sid, step);
        let rule = self.setup.recode;
        let max = self.setup.native_max;
        if self.unit.codings > rule.max || quantizer >= max {
            return None;
        }
        let ceiling = self.ceiling();
        let spent = self.unit.spent;
        if !self
            .cbr
            .would_exceed_ceiling(spent.saturating_add(bits), self.interval, ceiling)
        {
            return None;
        }
        let room = self.cbr.remaining_tu_room(self.interval, ceiling, spent);
        if bits as f64 <= room {
            return None;
        }
        let layer = &mut self.layers[sid];
        let current = layer.rc.steps[quantizer as usize];
        let target = current
            * layer.rc.retry_realisation(realised_ratio, steered)
            * (bits as f64 / room).powf(1. / rule.first_exponent);
        let planned = quantizer_for_step(&layer.rc.steps, (quantizer + 1, max), target);
        layer
            .rc
            .record_external_recode(planned, bits, realised_ratio);
        Some(Retry {
            step: layer.step_of(planned),
            forecast_bits: None,
        })
    }

    /// The layer being coded was kept: the unit's accounts
    /// (`encode_s0_layer`, `finish_upper_layer_reallocation`), and the
    /// combined buffer closed on the unit's last kept picture.
    fn kept(&mut self, attempt: Attempt, stats: &KeptStats<'_>) {
        let sid = self.unit.layer;
        let bits = attempt.bits;
        let quantizer = self.quantizer_of(sid, attempt.step);
        let forfeits = self.setup.inter_layer.active_on_key_unit();
        if sid == 0 {
            self.unit.spent = bits;
            if !self.unit.key
                && self.unit.kept > 1
                && forfeits
                && self.setup.enhancement_interval <= 1
            {
                let unspent =
                    self.cbr
                        .reallocate_unspent_lower_bits(0, self.unit.nominal, 0., bits);
                self.layers[0].rc.forfeit_unspent_inter_bits(unspent);
                self.unit.reallocated = unspent;
            }
        } else {
            if let Some(areas) = stats.reference_areas {
                let total = areas.lower_layer + areas.temporal + areas.intra;
                self.cbr
                    .observe_step_inter_layer_hit_rate(sid - 1, areas.lower_layer, total);
            }
            self.unit.spent = self.unit.spent.saturating_add(bits);
            if self.unit.has_upper && !self.unit.restarts && forfeits {
                let spatial = u8::try_from(sid).unwrap_or(u8::MAX);
                let unspent = self.cbr.reallocate_unspent_lower_bits(
                    spatial,
                    self.unit.nominal,
                    self.unit.incoming,
                    bits,
                );
                self.layers[sid].rc.forfeit_unspent_inter_bits(unspent);
                self.unit.reallocated = self.unit.carry_s2 + unspent;
                self.unit.carry_s2 = 0.;
            } else {
                self.unit.reallocated = 0.;
            }
        }
        self.last_quantizer[sid] = quantizer;
        if sid + 1 == usize::from(self.unit.kept) {
            let unit_bits = self.unit.spent.saturating_add(stats.container_bits);
            self.cbr.observe_tu(unit_bits, self.interval, true);
            self.output = sid;
        }
    }

    /// New layer sizes (a resize, `Encoder::set_resolution`): every layer's
    /// controller, block terms and the combined buffer restart at `sizes`
    /// from the settings in force, and the unit and picture records with
    /// the new structure: a resized stream's layers start afresh, as on a
    /// new stream.
    fn restart(&mut self, sizes: Vec<(usize, usize)>, frame_rate: FrameRate) {
        self.setup.layer_sizes = sizes;
        let Ok(controllers) = self.setup.layer_controllers(self.stream, frame_rate) else {
            // Settings the controllers took at the old sizes: not refused.
            return;
        };
        for (layer, rc) in self.layers.iter_mut().zip(controllers) {
            layer.restart(rc);
        }
        self.cbr = CombinedCbrBuffer::with_share_caps(self.stream, frame_rate, &self.setup.shares)
            .with_inter_layer(self.setup.inter_layer);
        self.clock = EnhancementClock::default();
        self.nominal_dt = rate_split::nominal_dt(frame_rate);
        (self.planned, self.unit) = (0, Unit::default());
        self.last_quantizer = [self.setup.fixed_quantizer; MAX_SPATIAL_LAYERS];
        (self.active, self.output) = (self.layers.len().saturating_sub(1), 0);
        self.sent.iter_mut().for_each(VecDeque::clear);
    }

    /// Remember layer `sid`'s picture `picture`, about to be computed, at
    /// its controller's index. Picture ids that restart (a new structure)
    /// leave no older picture to resolve a report against.
    fn remember(&mut self, sid: usize, picture: u64) {
        let restarted = self
            .sent
            .iter()
            .filter_map(VecDeque::back)
            .any(|&(last, _)| picture <= last);
        if restarted {
            self.sent.iter_mut().for_each(VecDeque::clear);
        }
        let index = self.layers[sid].next_index();
        let sent = &mut self.sent[sid];
        if sent.len() == HISTORY_LEN {
            sent.pop_front();
        }
        sent.push_back((picture, index));
    }

    /// The layer that coded picture `picture` and its controller's index of
    /// it (`None`: not among the recent pictures any layer remembers).
    fn sent_picture(&self, picture: u64) -> Option<(usize, u64)> {
        self.sent.iter().enumerate().find_map(|(sid, sent)| {
            sent.iter()
                .find(|&&(id, _)| id == picture)
                .map(|&(_, index)| (sid, index))
        })
    }

    /// The stream's changed settings `stream` re-applied to every layer and
    /// the combined buffer (`set_spatial_rate_control`).
    fn reconfigure_rate(&mut self, stream: RateControlConfig, config: &RateConfig) {
        let Ok(budgets) = self.setup.layer_budgets(stream, config.frame_rate) else {
            // The encoder checked the caller's settings (`validate_config`).
            return;
        };
        for (layer, budget) in self.layers.iter_mut().zip(budgets) {
            // A layer's budget the engine refuses keeps those in force.
            let _refused = layer.rc.reconfigure(budget.config);
        }
        self.cbr.reconfigure(stream);
        self.stream = stream;
    }

    /// A new frame rate (`SpatialSession::set_frame_rate`).
    fn set_frame_rate(&mut self, rate: FrameRate) {
        let fps = f64::from(rate.num) / f64::from(rate.den);
        self.nominal_dt = 1. / fps;
        self.cbr.set_frame_rate(rate);
        for (sid, layer) in self.layers.iter_mut().enumerate() {
            let decimation = f64::from(self.setup.decimation(sid));
            layer.rc.set_nominal_rate(fps / decimation);
        }
    }
}

/// Each of `count` spatial layers' coded width and height in `config`'s
/// rows (zero for a layer with none).
fn layer_sizes(config: &RateConfig, count: usize) -> Vec<(usize, usize)> {
    (0..count)
        .map(|sid| {
            config
                .layers
                .iter()
                .find(|row| usize::from(row.spatial) == sid)
                .map_or((0, 0), LayerBudget::size)
        })
        .collect()
}

/// The static share of the picture `frame` describes (`pre.scene().static_share()`).
fn static_fraction(frame: &FrameParams<'_>) -> f32 {
    frame.complexity.low_motion_share().unwrap_or(0.)
}

impl RateControl for DefaultSpatialController {
    fn configure(&mut self, config: &RateConfig) {
        self.settle_hold();
        // The caller's exchange rate, the first configuration's included.
        if let (Some(structure), Some(requested)) = (&mut self.structure, &config.requested) {
            structure.set_compute_weight(requested.compute_weight);
        }
        // The geometry, not its area: a rotation to the same area is a new
        // picture to every layer's controller.
        let sizes = layer_sizes(config, self.layers.len());
        if sizes
            .iter()
            .zip(&self.setup.layer_sizes)
            .any(|(new, old)| new != old)
        {
            self.restart(sizes, config.frame_rate);
            if let Some(structure) = &mut self.structure {
                structure.resized();
            }
        }
        for (sid, layer) in self.layers.iter_mut().enumerate() {
            layer.configure_prices(config.step_range.1);
            let rows = config
                .layers
                .iter()
                .filter(|row| usize::from(row.spatial) == sid);
            let top = rows.map(|row| row.temporal).max().unwrap_or(0);
            layer.set_structure(top > 0, top + 1);
        }
        self.nominal = nominal_interval(config.frame_rate);
        let Some(previous) = self.config.replace(config.clone()) else {
            return;
        };
        if let Some(stream) = changed_settings(&previous, config) {
            self.reconfigure_rate(stream, config);
        }
        if previous.key_period != config.key_period {
            // Every layer, at its own picture rate, not the active layer
            // alone (module doc).
            for (sid, layer) in self.layers.iter_mut().enumerate() {
                let period = config
                    .key_period
                    .map_or(u32::MAX, |p| p.div_ceil(self.setup.decimation(sid)));
                layer.rc.set_key_period(period);
            }
        }
        if previous.frame_rate != config.frame_rate {
            self.set_frame_rate(config.frame_rate);
        }
    }

    fn advance(&mut self, elapsed: Duration) {
        self.settle_hold();
        // The first input and untimed ones run at the nominal rate.
        self.interval =
            (!elapsed.is_zero() && elapsed != self.nominal).then_some(elapsed.as_secs_f64());
        if let Some(structure) = &mut self.structure {
            let seen = self.interval.unwrap_or(self.nominal.as_secs_f64());
            structure.input_advanced(self.unplanned, seen);
        }
        self.unplanned = true;
    }

    fn plan_unit(&mut self, due: &[LayerDue]) -> u8 {
        self.unplanned = false;
        let first = self.planned == 0;
        self.planned += 1;
        let interval = self.interval;
        if !first {
            self.clock.advance(interval, self.nominal_dt);
        }
        let s1_due = due.len() > 1;
        let s1_interval = (!first)
            .then(|| self.clock.interval(self.setup.enhancement_interval))
            .flatten();
        for (sid, layer) in self.layers.iter_mut().enumerate() {
            match sid {
                1 if s1_due => layer.rc.set_frame_interval(s1_interval),
                1 => {}
                _ => layer.rc.set_frame_interval(interval),
            }
        }
        let mut facts = [LayerDropFacts {
            droppable: false,
            controller_drop: false,
            floor_bits: None,
        }; MAX_SPATIAL_LAYERS];
        for (fact, (layer, due)) in facts.iter_mut().zip(self.layers.iter().zip(due)) {
            *fact = LayerDropFacts {
                droppable: due.droppable,
                controller_drop: layer.rc.should_drop(due.protected_after),
                floor_bits: layer.rc.smallest_inter_bits(),
            };
        }
        let cbr = &self.cbr;
        // A key unit comes with no layer droppable, which keeps every one.
        let decided = decide_unit_drop_layers(
            self.layers[0].rc.frame_drop_enabled(),
            false,
            &[true; MAX_SPATIAL_LAYERS][..due.len()],
            &facts[..due.len()],
            |bits| cbr.would_overflow(bits, interval),
        );
        match decided {
            SpatialUnitDrop::Unit => {
                self.drop_unit(s1_due);
                0
            }
            SpatialUnitDrop::KeepLayers(kept) => {
                let kept = kept_prefix(due, kept);
                self.commit_unit(kept, s1_due, first);
                kept
            }
        }
    }

    fn compute(&mut self, frame: &FrameParams<'_>) -> Decision<'_> {
        let sid = usize::from(frame.spatial);
        self.active = sid;
        self.remember(sid, frame.ids.picture);
        self.start_layer(sid, frame);
        if let Some(structure) = &mut self.structure {
            // Every layer codes the base layer's pattern at its allocation;
            // the inputs read the base layer only.
            structure.apply_allocation(&mut self.layers[sid].rc);
            if sid == 0 {
                // The base layer's own clock: its coded pictures, as the
                // encoder's spatial structure offers count them.
                let history = &self.sent[0];
                if let Some(&(_, picture)) = history.back() {
                    let distance = frame.ids.primary.and_then(|primary| {
                        history
                            .iter()
                            .find(|&&(id, _)| id == primary)
                            .map(|&(_, index)| picture.saturating_sub(index))
                    });
                    structure.computed(frame, picture, distance);
                }
            }
        }
        let share = self.share(sid, frame);
        let unit_room = self.unit_room();
        match self.layers[sid].compute(frame, &share) {
            Decision::Code(code) => Decision::Code(CodeDecision {
                // A coding past either room is re-coded (`spatial_recode_plan`).
                max_bits: match (code.max_bits, unit_room) {
                    (Some(layer), Some(unit)) => Some(layer.min(unit)),
                    (layer, unit) => layer.or(unit),
                },
                ..code
            }),
            Decision::Drop => Decision::Drop,
        }
    }

    fn feedback(&mut self, event: Feedback<'_>) -> Option<Retry> {
        let sid = self.unit.layer;
        match event {
            Feedback::Trial(attempt) => {
                self.unit.codings += 1;
                let layer = &mut self.layers[sid];
                let realised_ratio = layer.trial_block_ratio(&attempt);
                if let Some(retry) = layer.feedback(event) {
                    layer.rc.sync_inter_level_after_recode();
                    return Some(retry);
                }
                self.combined_retry(attempt.bits, attempt.step, realised_ratio, attempt.steered)
            }
            Feedback::Kept(attempt, stats) => {
                if let Some(structure) = self.structure.as_mut().filter(|_| sid == 0) {
                    structure.kept(attempt.bits, &self.layers[0].rc);
                }
                let _ = self.layers[sid].feedback(event);
                self.kept(attempt, &stats);
                None
            }
        }
    }

    fn returns_block_maps(&self) -> bool {
        self.steered || self.layers.iter().any(Layer::maps_blocks)
    }

    fn debug_state(&self) -> Vec<(&'static str, f64)> {
        // The last layer's plan; the key loan is the stream's: every layer's.
        let mut state = self.layers[self.active].debug_state();
        let loan = self
            .layers
            .iter()
            .map(|layer| layer.rc.stats().key_loan_bits)
            .sum();
        for (name, value) in &mut state {
            if *name == KEY_LOAN_STATE {
                *value = loan;
            }
        }
        if let Some(structure) = &self.structure {
            structure.debug_state(&mut state);
        }
        state
    }

    fn plan_structure(&mut self, options: &StructureOptions<'_>) -> StructureChoice {
        self.structure
            .as_mut()
            .map_or(StructureChoice::EncoderChoice, |structure| {
                structure.plan(options, &self.layers[0].rc)
            })
    }

    fn statistics(&self) -> Option<ControllerStats> {
        // Every layer's counts summed; the base layer's plan, as the
        // encoder's statistics reported it before the interface
        // (`combined_rate_control_stats`). The rate log's columns are the
        // last planned layer's (`debug_state`).
        let (base, upper) = self.layers.split_first()?;
        Some(upper.iter().fold(base.statistics(), |mut sum, layer| {
            let stats = layer.statistics();
            sum.peak_overflows += stats.peak_overflows;
            sum.target_unreachable_frames += stats.target_unreachable_frames;
            sum
        }))
    }

    fn hold_view(&self) -> Option<HoldView> {
        self.hold_view_of(u8::try_from(self.output).unwrap_or(u8::MAX))
    }

    fn hold_view_of(&self, spatial: u8) -> Option<HoldView> {
        let layer = self.layers.get(usize::from(spatial))?;
        Some(HoldView {
            inter_bits: self.layers.iter().map(|l| l.rc.inter_frame_budget()).sum(),
            queue_share: self.cbr.buffer_fullness(),
            ..layer.hold_view()
        })
    }

    fn receiver_report(&mut self, report: ReceiverReport) {
        match report {
            ReceiverReport::Acknowledged { picture } => {
                if let Some((sid, index)) = self.sent_picture(picture) {
                    self.layers[sid].rc.acknowledge_frame(index);
                }
            }
            ReceiverReport::Lost { picture } => {
                if let Some((sid, index)) = self.sent_picture(picture) {
                    self.layers[sid].rc.report_frame_loss(index);
                }
            }
            // The stream's: every layer hears it (module doc).
            ReceiverReport::KeyRequested(_) | ReceiverReport::PacketLossRate(_) => {
                for layer in &mut self.layers {
                    layer.receiver_report(report);
                }
            }
        }
    }

    fn measurements(&self) -> Measurements {
        self.layers[0].measurements()
    }
}

#[cfg(test)]
mod controller_tests;
#[cfg(test)]
mod tests;
