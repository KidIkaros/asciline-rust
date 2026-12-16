//! The default rate controller (`rate.controller` 0): one [`LevelEngine`](super::LevelEngine)
//! (the level model, its budgets and buffers, `rate_control.rs`) driven only
//! from [`RateControl`]'s calls, as every controller is. It began as the
//! port of the encoder's former built-in controller (2026-12), checked
//! byte for byte against it before that path was deleted.
//!
//! How each trait call drives it:
//! - `configure`: the first is the stream's own (the encoder built the
//!   controller from the caller's settings, `ControllerKind::DefaultController`);
//!   later ones re-apply changed rate, buffer or bounds (the caller's
//!   settings whole, [`changed_settings`];
//!   [`LevelEngine::reconfigure`](super::LevelEngine::reconfigure)), a new
//!   frame rate, picture size or
//!   key period (intra refresh turned on or off: the key loan's repayment
//!   reads it);
//! - `advance`: the input's interval (`set_frame_interval`); an input that
//!   advanced and was never computed was held (`hold_frame`), which the
//!   controller learns at the next input's `advance`, before anything else
//!   reads it (that input's hold decision included);
//! - `compute`: the key horizon, then the quantizer (`select`) from hints
//!   rebuilt exactly from the per-cell view ([`FrameParams::blocks`]),
//!   at a layer position rebuilt from the temporal id, the cadence place and
//!   the rows configured; a repeat is not planned; an imposed step
//!   ([`FrameParams::forced`]) is taken as a forced quantizer
//!   (`LevelEngine::force`, after `select`), without base-MC concentration,
//!   key AQ or the first-key refinement;
//! - `feedback`: a trial asks `recode_quantizer`, the kept coding charges
//!   `feedback` (`repeat_frame` for a repeat) and the key quality match's
//!   distortion (asked only while it wants it,
//!   [`CodeDecision::picture_mse`](crate::rate_control::api::CodeDecision::picture_mse));
//! - `plan_structure`: the encoder's own choice, unless a measurement forces
//!   one (`rate.structure_force`, `default_controller/structure_force.rs`);
//! - `hold_view`: the inter budget, inter level and buffer fullness frame
//!   hold reads;
//! - `debug_state`: the last picture's plan (level, budget, cadence offset,
//!   hints, key loan), which the `--rate-log`'s `state_after` carries;
//! - `receiver_report`: loss-aware CBR's acknowledgement, loss, key request
//!   and loss-rate calls.
//!
//! The per-picture logic is a [`Layer`] (`default_controller/layer.rs`), given
//! the whole budget ([`LayerShare::WHOLE`]); the controller keeps what
//! belongs to the stream (the settings, the timeline, an input's hold). On
//! a stream with spatial layers, `default_controller/spatial.rs` runs one
//! Layer per spatial layer within a combined buffer.
//!
//! The engine's frame index is the picture's id ([`FrameParams::ids`]): on
//! a single-layer stream the encoder's frame index, the one the application
//! names a picture by in its receiver reports, so the sent-picture record
//! that acknowledgements and losses resolve against holds the same index on
//! a stream whose rate control started mid-stream. The controller keeps its
//! own cadence origin, passing a place for a repeat on a base place and for
//! a duplicate inside motion (the encoder's test, `Encoder::plan_rate`, run
//! on the controller's own stillness).
//!
//! The block map holds variance AQ ([`VarianceAq`]), the reuse term with
//! its prekey hold (`default_controller/reuse.rs`, `persist.reuse`) and
//! layer propagation (`default_controller/propagation.rs`,
//! `layers.propagation`): their effect on the level read as the model reads
//! it (the maps pooled on the codec's squares as the encoder pools them,
//! `block_terms/pool.rs`), and the realised offset from the leaves the
//! encoder lists. With variance AQ and the reuse term alone on, the map is
//! their sum and the level's reading the variance term's approximation;
//! variance AQ is off by default. The first-key refinement adds its centred
//! map to the map planned so far, and shifts the step by its mean. Base-MC
//! concentration and key AQ add theirs (`default_controller/concentration.rs`).
//!
//! In-frame steering stays the encoder's under any controller
//! (`encoder/plugged_steering.rs`); a requested key is told the key period
//! as its horizon (the trait gives no other).

use super::api::{
    ControllerStats, Decision, Feedback, FrameParams, HoldView, Measurements, RateConfig,
    RateControl, ReceiverReport, Retry, StructureChoice, StructureOptions,
};
use super::{LayerShare, RateControlConfig, RateControlError};
use crate::FrameRate;
pub(crate) use concentration::DefaultConcentration;
pub(crate) use layer::{Layer, VarianceAq};
pub(crate) use propagation::DefaultPropagation;
pub(crate) use reuse::DefaultReuse;

mod concentration;
mod flat_price;
mod layer;
mod learned_inputs;
mod propagation;
mod reuse;
pub(crate) mod spatial;
mod structure_chooser;
mod structure_features;
mod structure_force;
mod structure_model;
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::unreadable_literal,
    reason = "generated by eval/learned/structure_train.py as is"
)]
mod structure_model_weights;
use std::time::Duration;
pub(crate) use structure_chooser::StructureChooser;
pub(crate) use structure_force::forced_allocation;

/// Microseconds per second, for the encoder's nominal interval.
const MICROS_PER_SECOND: u64 = 1_000_000;

/// The default controller: the level engine, driven through the trait.
#[derive(Debug)]
pub(crate) struct DefaultController {
    /// The stream's pictures' controller and block terms.
    layer: Layer,
    /// The settings last configured (`None` before the first).
    config: Option<RateConfig>,
    /// The nominal interval as the encoder times untimed inputs
    /// (`Timeline::nominal_us`): an input that advances by it is untimed.
    nominal: Duration,
    /// An input advanced and no picture of it was computed yet.
    uncomputed: bool,
    /// Whether the encoder steers pictures inside the frame (`in_frame_rate.rs`,
    /// on a codec that supports it): steering moves leaves' quantizers, so
    /// the stream needs block-quantizer syntax though no term maps.
    steered: bool,
    /// How the structure is chosen (`structure_chooser.rs`); `None` only
    /// before [`Self::with_structure_choice`] (unit tests of the port).
    structure: Option<StructureChooser>,
}

impl DefaultController {
    /// The port driving `layer`, the stream's controller and block terms.
    pub(crate) fn new(layer: Layer) -> Self {
        Self {
            layer,
            config: None,
            nominal: Duration::ZERO,
            uncomputed: false,
            steered: false,
            structure: None,
        }
    }

    /// The port choosing its temporal structure as `params` set
    /// (`structure_chooser.rs`).
    ///
    /// # Errors
    ///
    /// A fold set (`rate.structure_model_fold`) the build's table does not
    /// hold: a held-out measurement must not silently score the shipped set.
    pub(crate) fn with_structure_choice(
        mut self,
        params: &crate::params::RateParams,
    ) -> Result<Self, RateControlError> {
        self.structure = Some(StructureChooser::new(params, &self.layer.rc)?);
        Ok(self)
    }

    /// The port of an encoder that steers pictures inside the frame where
    /// `steered`.
    pub(crate) fn with_steering(mut self, steered: bool) -> Self {
        self.steered = steered;
        self
    }
}

/// The engine's settings to reconfigure with when `config` changes one from
/// `previous` ([`rate_settings_changed`]): the caller's own, whole
/// (`RateConfig::requested`), as the engine took them when it was the
/// encoder's built-in controller, so every setting the caller changes
/// reaches it. The encoder always sends them; a configuration without them
/// (`None`) keeps the settings in force, since the trait's fields have no
/// form for the model tuning (`keyframe_boost`).
pub(super) fn changed_settings(
    previous: &RateConfig,
    config: &RateConfig,
) -> Option<RateControlConfig> {
    config
        .requested
        .filter(|_| rate_settings_changed(previous, config))
}

/// Whether `config` changes a setting the engine is reconfigured with from
/// `previous`. Every field is named (none left to `..`): the ones handled
/// apart in `configure` (key period, frame rate, the layers' geometry) say
/// so.
fn rate_settings_changed(previous: &RateConfig, config: &RateConfig) -> bool {
    let RateConfig {
        target_bps,
        peak_bps,
        buffer_bits,
        // The first configuration's only.
        initial_queued_bits: _,
        // The engine steers by its own level.
        optimal_queued_bits: _,
        frame_rate: _,
        step_range,
        max_step_change,
        // Not set by the encoder; the engine caps keys itself.
        max_frame_bits: _,
        drop,
        key_period: _,
        strict_buffer,
        layers: _,
        requested,
    } = config;
    (
        *target_bps,
        *peak_bps,
        *buffer_bits,
        *step_range,
        drop.is_some(),
        *max_step_change,
        *strict_buffer,
        *requested,
    ) != (
        previous.target_bps,
        previous.peak_bps,
        previous.buffer_bits,
        previous.step_range,
        previous.drop.is_some(),
        previous.max_step_change,
        previous.strict_buffer,
        previous.requested,
    )
}

/// The encoder's nominal interval of untimed inputs at `rate`, rounded to
/// microseconds as the encoder's timeline does.
pub(super) fn nominal_interval(rate: FrameRate) -> Duration {
    let (num, den) = (u64::from(rate.num.max(1)), u64::from(rate.den));
    Duration::from_micros((MICROS_PER_SECOND * den + num / 2) / num)
}

impl RateControl for DefaultController {
    fn configure(&mut self, config: &RateConfig) {
        let top = config.layers.iter().map(|l| l.temporal).max().unwrap_or(0);
        self.layer.configure_prices(config.step_range.1);
        self.layer.set_structure(config.layers.len() > 1, top + 1);
        self.nominal = nominal_interval(config.frame_rate);
        // The caller's exchange rate, the first configuration's included.
        if let (Some(structure), Some(requested)) = (&mut self.structure, &config.requested) {
            structure.set_compute_weight(requested.compute_weight);
        }
        let Some(previous) = self.config.replace(config.clone()) else {
            return;
        };
        if let Some(settings) = changed_settings(&previous, config) {
            // The encoder checked the caller's settings as the engine does
            // (`validate_config`); settings it refuses keep those in force.
            let _refused = self.layer.rc.reconfigure(settings);
        }
        if previous.target_bps != config.target_bps {
            self.layer.change_forecast_rate();
        }
        if previous.key_period != config.key_period {
            // `u32::MAX`: the engine's value for no periodic key.
            self.layer
                .rc
                .set_key_period(config.key_period.unwrap_or(u32::MAX));
        }
        if previous.frame_rate != config.frame_rate {
            let rate = config.frame_rate;
            self.layer
                .rc
                .set_nominal_rate(f64::from(rate.num) / f64::from(rate.den));
        }
        // The geometry, not its area: a rotation keeps the area but not the
        // picture the block terms and the size model were learning.
        let first = |c: &RateConfig| c.layers.first().copied();
        if let Some(layer) =
            first(config).filter(|l| first(&previous).map(|p| p.size()) != Some(l.size()))
        {
            self.layer.rc.set_picture_size(layer.pixels());
            self.layer.picture_size_changed();
            if let Some(structure) = &mut self.structure {
                structure.resized();
            }
        }
    }

    fn advance(&mut self, elapsed: Duration) {
        self.layer.advance_prices(self.uncomputed);
        let held = std::mem::replace(&mut self.uncomputed, true);
        // The first input and untimed ones run at the nominal rate.
        let timed = !elapsed.is_zero() && elapsed != self.nominal;
        if let Some(structure) = &mut self.structure {
            let seen = if timed { elapsed } else { self.nominal };
            structure.input_advanced(held, seen.as_secs_f64());
        }
        if held {
            self.layer.rc.hold_frame();
        }
        let interval = timed.then_some(elapsed.as_secs_f64());
        self.layer.rc.set_frame_interval(interval);
    }

    fn compute(&mut self, frame: &FrameParams<'_>) -> Decision<'_> {
        self.uncomputed = false;
        if let Some(structure) = &mut self.structure {
            structure.apply_allocation(&mut self.layer.rc);
            let picture = frame.ids.picture;
            structure.computed(
                frame,
                picture,
                frame.ids.primary.map(|p| picture.saturating_sub(p)),
            );
        }
        self.layer.compute(frame, &LayerShare::WHOLE)
    }

    fn feedback(&mut self, event: Feedback<'_>) -> Option<Retry> {
        if let (Some(structure), Feedback::Kept(attempt, _)) = (&mut self.structure, &event) {
            structure.kept(attempt.bits, &self.layer.rc);
        }
        self.layer.feedback(event)
    }

    // Maps only where a block term is on or the encoder steers: without
    // either the encoder builds no block planner and codes no block-quantizer
    // syntax (`BlockAq::planned`, `in_frame`), so the stream has no such
    // syntax and no per-leaf offset lookups (H.264
    // veryfast: 7 k instructions a 720p picture in `leaf_qp_offset`). The
    // declaration is also what lets steering run (`in_frame_bounds`).
    fn returns_block_maps(&self) -> bool {
        self.steered || self.layer.maps_blocks()
    }

    fn debug_state(&self) -> Vec<(&'static str, f64)> {
        let mut state = self.layer.debug_state();
        if let Some(structure) = &self.structure {
            structure.debug_state(&mut state);
        }
        state
    }

    fn statistics(&self) -> Option<ControllerStats> {
        Some(self.layer.statistics())
    }

    fn plan_structure(&mut self, options: &StructureOptions<'_>) -> StructureChoice {
        self.structure
            .as_mut()
            .map_or(StructureChoice::EncoderChoice, |structure| {
                structure.plan(options, &self.layer.rc)
            })
    }

    fn hold_view(&self) -> Option<HoldView> {
        Some(self.layer.hold_view())
    }

    fn receiver_report(&mut self, report: ReceiverReport) {
        self.layer.receiver_report(report);
    }

    fn measurements(&self) -> Measurements {
        self.layer.measurements()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PictureIds;
    use crate::params::RateParams;
    use crate::qp_cadence::QP_UNITS_PER_OCTAVE;
    use crate::rate_control::api::{
        Attempt, CodeDecision, Complexity as Measured, ComplexityValues as MeasuredValues,
        ForcedStep, FrameKind, KeptStats, RealisedLeaf, RealisedOffsets,
    };
    use crate::rate_control::{LevelEngine, RateModel};

    use crate::rate_control::rtc::PacketForecast;

    const TARGET_BPS: u64 = 300_000;

    fn port() -> DefaultController {
        port_with(&crate::ParamOverrides::default())
    }

    /// [`port`] with parameter overrides `params`.
    fn port_with(params: &crate::ParamOverrides) -> DefaultController {
        let rc = LevelEngine::new(
            RateControlConfig::new(TARGET_BPS),
            RateModel::QP,
            FrameRate { num: 30, den: 1 },
            30,
            32,
            (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
            640 * 360,
            &RateParams::from_overrides(params),
            crate::LayerParams::default().rate_control_ladder(1, false),
        )
        .unwrap();
        let mut port = DefaultController::new(Layer::new(rc, None));
        port.configure(&RateConfig {
            target_bps: TARGET_BPS,
            peak_bps: Some(2 * TARGET_BPS),
            buffer_bits: TARGET_BPS,
            initial_queued_bits: 0,
            optimal_queued_bits: None,
            frame_rate: FrameRate { num: 30, den: 1 },
            step_range: (1., 200.),
            max_step_change: None,
            max_frame_bits: None,
            drop: None,
            key_period: None,
            strict_buffer: false,
            requested: None,
            layers: Vec::new(),
        });
        port
    }

    fn frame(kind: FrameKind, repeat: bool) -> FrameParams<'static> {
        FrameParams {
            kind,
            referenced: true,
            frames_to_next_key: Some(30),
            repeat,
            complexity: Measured::from_values(MeasuredValues {
                intra_variance: 100.,
                ..MeasuredValues::default()
            }),
            ..FrameParams::default()
        }
    }

    /// [`port`] with the learned structure choice on, choosing only L1T3
    /// with its base cadence share (its `rate.structure_model_options` bit).
    fn port_choosing_l1t3_shared() -> DefaultController {
        let mut params = crate::ParamOverrides::default();
        let shared = structure_model_weights::OPTIONS
            .iter()
            .position(|o| {
                o.pattern == Some(crate::rate_control::api::TemporalPattern::ThreeLayer)
                    && o.base_cadence > 0.5
            })
            .expect("the table offers L1T3 with its base share");
        params.set("rate.structure_model_options", f32::from(1_u16 << shared));
        port_with(&params)
            .with_structure_choice(&RateParams::from_overrides(&params))
            .expect("set 0 exists")
    }

    #[test]
    fn a_learned_choice_does_not_carry_across_a_coded_size_change() {
        use crate::rate_control::api::{
            FlatCadence, LayerBudget, Restart, StretchFacts, StructureOption, TemporalPattern,
        };
        let mut port = port_choosing_l1t3_shared();
        let options = [
            StructureOption {
                pattern: TemporalPattern::Flat,
                layers: &[],
                flat_cadences: &FlatCadence::ALL,
            },
            StructureOption {
                pattern: TemporalPattern::ThreeLayer,
                layers: &[],
                flat_cadences: &[],
            },
        ];
        let offer = StructureOptions {
            picture: 4,
            cadence_distance: 4,
            options: &options,
            current: TemporalPattern::Flat,
            encoder_pattern: TemporalPattern::Flat,
            encoder_cadence: Some(FlatCadence::NoBoost),
            stream_layers: 3,
            restart: Restart::Continue,
            frames_to_next_key: None,
            facts: StretchFacts::default(),
        };
        assert!(matches!(
            port.plan_structure(&offer),
            StructureChoice::Pattern { .. }
        ));
        let model = |port: &DefaultController| {
            port.structure
                .as_ref()
                .and_then(StructureChooser::model_allocation)
        };
        assert_eq!(model(&port), Some((-1., 1., None)));
        let mut config = port.config.clone().expect("configured");
        config.layers = vec![LayerBudget {
            spatial: 0,
            temporal: 0,
            width: 320,
            height: 180,
            cumulative_temporal_bps: TARGET_BPS,
            cumulative_fps: 30.,
            step_range: None,
        }];
        port.configure(&config);
        assert_eq!(model(&port), None);
        let structure = port.structure.as_ref().expect("chooses");
        assert_eq!(structure.allocation(), structure.configured());
    }

    #[test]
    fn a_fold_set_the_build_does_not_hold_is_a_configuration_error() {
        let mut params = crate::ParamOverrides::default();
        params.set("rate.structure_model_fold", 3.);
        assert!(
            port()
                .with_structure_choice(&RateParams::from_overrides(&params))
                .is_err()
        );
    }

    /// The step the port asks to re-code its first inter picture at, after
    /// a trial far over its room realised `1.5` times its planned step,
    /// steered or not.
    fn retry_step(steered: bool) -> f64 {
        let mut port = port();
        port.advance(Duration::ZERO);
        let Decision::Code(CodeDecision { step, .. }) = port.compute(&frame(FrameKind::Key, false))
        else {
            panic!("the key is coded");
        };
        let kept = Attempt::at(20_000, step);
        port.feedback(Feedback::Kept(kept, KeptStats::default()));
        port.advance(Duration::from_millis(33));
        let mut inter = frame(FrameKind::Inter, false);
        inter.ids = PictureIds {
            picture: 1,
            primary: Some(0),
            secondary: None,
        };
        let Decision::Code(CodeDecision { step, .. }) = port.compute(&inter) else {
            panic!("the inter picture is coded");
        };
        let trial = Attempt {
            effective_step: step * 1.5,
            steered,
            ..Attempt::at(1_000_000, step)
        };
        port.feedback(Feedback::Trial(trial))
            .expect("a trial far over the room is re-coded")
            .step
    }

    /// A kept picture the encoder coded flat (its last-resort strict
    /// re-code) is learnt at a unit block ratio, whatever the map planned;
    /// another keeps the planned ratio where it reports no realised offsets.
    #[test]
    fn a_flat_kept_coding_is_learnt_at_a_unit_block_ratio() {
        for flat_coding in [false, true] {
            let mut port = port();
            port.advance(Duration::ZERO);
            let Decision::Code(CodeDecision { step, .. }) =
                port.compute(&frame(FrameKind::Key, false))
            else {
                panic!("the key is coded");
            };
            // As planned for a map of finer offsets.
            let planned = 0.7;
            port.layer.rc.block_ratio = planned;
            let stats = KeptStats {
                flat_coding,
                ..KeptStats::default()
            };
            port.feedback(Feedback::Kept(Attempt::at(20_000, step), stats));
            let learnt = if flat_coding { 1. } else { planned };
            assert_eq!(port.layer.rc.block_ratio, learnt, "flat {flat_coding}");
        }
    }

    #[test]
    fn only_a_steered_trial_retries_past_its_realised_ratio() {
        // Steering that coarsened the trial need not act on the retry, so
        // the retry is solved from the realised step; a map's miss (no
        // steering) repeats on every coding and is not counted twice.
        assert!(retry_step(true) > retry_step(false));
    }

    #[test]
    fn inter_packet_price_needs_kept_residuals_from_the_same_layer() {
        let mut prices = PacketForecast::default();
        let mut inter = frame(FrameKind::Inter, false);
        let target = 8_000.;
        let step = 10.;
        let pixels = 1024.;
        let kept = Attempt::at(4_000, step);
        let price = |model: &mut PacketForecast, params: &FrameParams<'_>, area| {
            model.plan(params, area, step, target, false)
        };
        assert_eq!(price(&mut prices, &inter, pixels), None);
        prices.kept(Attempt { bits: 64, ..kept }, pixels);
        assert_eq!(price(&mut prices, &inter, pixels), None);
        prices.kept(kept, pixels);
        assert_eq!(price(&mut prices, &inter, pixels), Some(4_000.));
        prices.begin_picture();
        // A key or coded repeat with no inter plan cannot train its curve.
        prices.kept(
            Attempt {
                bits: 80_000,
                ..kept
            },
            pixels,
        );
        inter.temporal = 1;
        assert_eq!(price(&mut prices, &inter, pixels), None);
        inter.temporal = 0;
        assert_eq!(price(&mut prices, &inter, pixels), Some(4_000.));
        assert_eq!(prices.plan(&inter, pixels, step, target, true), None);
        // At the same per-pixel work and step the curve prices the new area.
        assert_eq!(price(&mut prices, &inter, pixels / 4.), Some(1_000.));
        assert_eq!(price(&mut prices, &inter, pixels * 4.), Some(16_000.));
    }

    #[test]
    fn a_censored_retry_keeps_the_first_residual_price_at_its_own_step() {
        let mut model = PacketForecast::default();
        let inter = frame(FrameKind::Inter, false);
        let first = Attempt {
            effective_step: 6.,
            lambda_scale: 4.,
            ..Attempt::at(4000, 8.)
        };
        let crushed = Attempt::at(80, 32.);
        assert_eq!(model.plan(&inter, 1024., 12., 8000., false), None);
        model.trial(first);
        model.trial(crushed);
        model.kept(crushed, 1024.);
        assert_eq!(model.plan(&inter, 1024., 12., 8000., false), Some(4000.));
        model.begin_picture();
        let mut leaf = inter;
        leaf.temporal = 2;
        assert_eq!(model.plan(&leaf, 1024., 12., 8000., false), None);
        model.trial(crushed);
        model.kept(crushed, 1024.);
        assert_eq!(model.plan(&leaf, 1024., 12., 8000., false), None);
    }

    #[test]
    fn the_opening_quote_requires_the_kept_first_key_and_a_supported_density() {
        use crate::rate_control::api::KeyCause;
        let mut model = PacketForecast::default();
        let key = Attempt::at(20_000, 12.);
        let mut inter = frame(FrameKind::Inter, false);
        inter.complexity = Measured::from_values(MeasuredValues {
            intra_variance: 400.,
            mc_sad: Some(6.),
            ..inter.complexity.values()
        });
        inter.ids.primary = Some(82);
        model.plan_key(82, Some(KeyCause::Requested));
        model.kept_key(key, 921_600.);
        assert_eq!(model.opening_price(&inter, 921_600., 96., 20_000.), None);
        model.plan_key(82, Some(KeyCause::First));
        model.kept_key(key, 921_600.);
        let facts = inter.complexity.values();
        inter.complexity = Measured::from_values(MeasuredValues {
            zero_motion_sad: None,
            ..facts
        });
        let unchanged = model.opening_price(&inter, 921_600., 96., 20_000.).unwrap();
        let empirical_log = -11.787_500_652_327_92
            + 16.402_084_463_209_206 * (1_f64 + 6. / 96.).log2()
            + 6.553_484_295_010_277 * (1_f64 + 20. / 96.).log2();
        let expected = ((20_000_f64.log2() + 921_600_f64.log2() + empirical_log) / 2.).exp2();
        assert!((unchanged / expected - 1.).abs() < 1e-12);
        inter.complexity = Measured::from_values(MeasuredValues {
            zero_motion_sad: Some(100.),
            ..facts
        });
        let corrected = model.opening_price(&inter, 921_600., 96., 20_000.).unwrap();
        assert!((corrected / unchanged - 2.).abs() < 1e-12);
        assert_eq!(model.opening_price(&inter, 921_600., 12., 20_000.), None);
        assert_eq!(model.opening_price(&inter, 230_400., 96., 20_000.), None);
        inter.ids.primary = Some(83);
        assert_eq!(model.opening_price(&inter, 921_600., 96., 20_000.), None);
    }

    #[test]
    fn dropping_a_leaf_preserves_the_price_of_its_still_referenced_parent() {
        use crate::rate_control::api::KeyCause;
        use crate::rate_control::size_model::{PictureFacts, RoleInputs};
        for (primary, expected) in [(Some(2), Some(400.)), (Some(3), None)] {
            let mut port = port_with(&crate::ParamOverrides::default());
            let mut model = PacketForecast::default();
            let attempt = Attempt::at(1600, 8.);
            model.plan_key(0, Some(KeyCause::First));
            model.kept_key(attempt, 4096.);
            model.begin_picture();
            assert!(model.refinement_price(2, 4096., 8., 100., 1000.).is_some());
            model.kept(attempt, 4096.);
            port.layer.packet_forecast = Some(model);

            let mut leaf = frame(FrameKind::Inter, false);
            leaf.ids.picture = 3;
            leaf.ids.primary = Some(2);
            leaf.temporal = 2;
            leaf.referenced = false;
            leaf.droppable = true;
            port.layer.rc.settings.config.frame_drop = true;
            // The learned model gives a drop floor once it has planned an
            // inter picture from measured motion facts.
            let role = RoleInputs {
                temporal: 0,
                base: false,
                referenced: true,
            };
            let facts = PictureFacts {
                mc_sad: Some(3.),
                ..PictureFacts::default()
            };
            port.layer.rc.plan_learned(
                &facts,
                &[role; crate::qp_cadence::CadenceRole::COUNT],
                role,
            );
            port.layer.rc.target_occupancy = 2. * port.layer.rc.settings.capacity;
            port.advance(Duration::ZERO);
            assert!(matches!(port.compute(&leaf), Decision::Drop));
            let model = port.layer.packet_forecast.as_mut().unwrap();
            model.begin_picture();
            assert_eq!(model.child_price(primary, 4096., 8., 100., None), expected);
        }
    }

    fn kept(port: &mut DefaultController, bits: u64) {
        let attempt = Attempt::at(bits, 10.);
        port.feedback(Feedback::Kept(attempt, KeptStats::default()));
    }

    /// A configuration without the caller's settings (`requested: None`;
    /// the encoder always sends them) keeps the settings in force, though
    /// its trait fields change: the engine has no other source for the
    /// model tuning, so it takes no half of a configuration.
    #[test]
    fn a_configuration_without_the_callers_settings_keeps_those_in_force() {
        let mut port = port();
        let held = port.layer.rc.settings.config;
        let mut config = port.config.clone().expect("configured");
        config.target_bps /= 2;
        config.strict_buffer = !config.strict_buffer;
        port.configure(&config);
        assert_eq!(port.layer.rc.settings.config, held);
    }

    /// Every setting the caller can change mid-stream reaches the engine
    /// whole (review 2026-12-07: `keyframe_boost` and a since retired setting were
    /// accepted and dropped, as `max_step` and `strict_buffer` had been):
    /// each field changed alone, through `RateConfig::requested` as the
    /// encoder sends it, is the engine's after `configure`. The fields are
    /// named without `..`, so a new one fails to compile here until listed.
    #[test]
    fn every_requested_setting_reaches_the_engine() {
        let held = RateControlConfig::new(TARGET_BPS);
        let RateControlConfig {
            target_bps,
            peak_bps,
            buffer_ms,
            buffer_initial_ms,
            min_quantizer,
            max_quantizer,
            max_step,
            keyframe_boost,
            frame_drop,
            strict_buffer,
            compute_weight,
        } = held;
        let changed = [
            RateControlConfig {
                target_bps: target_bps / 2,
                ..held
            },
            RateControlConfig {
                peak_bps: Some(peak_bps.unwrap_or(target_bps) * 3),
                ..held
            },
            RateControlConfig {
                buffer_ms: buffer_ms / 2,
                ..held
            },
            RateControlConfig {
                buffer_initial_ms: Some(buffer_initial_ms.unwrap_or(buffer_ms) / 2),
                ..held
            },
            RateControlConfig {
                min_quantizer: Some(min_quantizer.unwrap_or(0) + 10),
                ..held
            },
            RateControlConfig {
                max_quantizer: Some(max_quantizer.unwrap_or(51) - 10),
                ..held
            },
            RateControlConfig {
                max_step: Some(max_step.unwrap_or(4) + 1),
                ..held
            },
            RateControlConfig {
                keyframe_boost: keyframe_boost / 2.,
                ..held
            },
            RateControlConfig {
                frame_drop: !frame_drop,
                ..held
            },
            RateControlConfig {
                strict_buffer: !strict_buffer,
                ..held
            },
            RateControlConfig {
                compute_weight: Some(compute_weight.unwrap_or(0.35) * 2.),
                ..held
            },
        ];
        for requested in changed {
            assert_ne!(requested, held);
            let mut port = port();
            let mut config = port.config.clone().expect("configured");
            config.requested = Some(requested);
            port.configure(&config);
            assert_eq!(port.layer.rc.settings.config, requested);
        }
    }

    /// The port reads only the static share and the camera motion: a
    /// picture it plans makes none of the analysis' block totals, which a
    /// rate log reads (`Complexity::values`) and then makes once.
    #[test]
    fn the_port_makes_no_block_totals_a_log_would_read() {
        use nc_analysis::FrameAnalysis;
        use nc_analysis::Grid;
        use nc_analysis::preanalysis::{BlockStats, PreAnalysis};
        let block = BlockStats::new(128 * 64, 40, Some(300), false);
        let analysis =
            FrameAnalysis::from_pre(PreAnalysis::from_blocks(Grid::filled(8, 6, block), 0.25));
        let mut port = port();
        port.advance(Duration::ZERO);
        let mut key = frame(FrameKind::Key, false);
        key.complexity = Measured::measured(&analysis, None);
        let _ = port.compute(&key);
        assert!(!analysis.pre().totals_made());
        assert_eq!(key.complexity.low_motion_share(), Some(0.25));
        let logged = key.complexity.values();
        assert!(analysis.pre().totals_made());
        assert!(logged.zero_motion_sad.is_some() && logged.source_change_sad.is_some());
    }

    #[test]
    fn untimed_inputs_advance_by_the_encoders_rounded_nominal_interval() {
        assert_eq!(
            nominal_interval(FrameRate { num: 30, den: 1 }),
            Duration::from_micros(33_333)
        );
        assert_eq!(
            nominal_interval(FrameRate {
                num: 30_000,
                den: 1001
            }),
            Duration::from_micros(33_367)
        );
    }

    #[test]
    fn an_input_advanced_and_never_computed_is_accounted_as_held() {
        let mut port = port();
        port.advance(Duration::ZERO);
        assert!(matches!(
            port.compute(&frame(FrameKind::Key, false)),
            Decision::Code(_)
        ));
        kept(&mut port, 40_000);
        port.advance(port.nominal);
        assert_eq!(port.layer.rc.held_pending, 0.);
        // The next input arrives with no picture computed for this one.
        port.advance(port.nominal);
        assert!(port.layer.rc.held_pending > 0.);
    }

    #[test]
    fn a_repeat_is_not_planned_and_is_charged_as_held_time_with_bits() {
        let mut port = port();
        port.advance(Duration::ZERO);
        port.compute(&frame(FrameKind::Key, false));
        kept(&mut port, 40_000);
        port.advance(port.nominal);
        let planned = port.layer.rc.stats().plan;
        let mut repeat = frame(FrameKind::Inter, true);
        repeat.ids.picture = 1;
        let Decision::Code(CodeDecision { max_bits, .. }) = port.compute(&repeat) else {
            panic!("a repeat is coded");
        };
        assert_eq!(max_bits, None);
        assert_eq!(port.layer.rc.stats().plan, planned);
        kept(&mut port, 100);
        assert_eq!(port.layer.rc.stats().total_bits, 40_100);
        // The repeat holds its own frame index.
        assert_eq!(port.layer.index, 1);
    }

    /// An imposed step is taken as a forced quantizer
    /// (`LevelEngine::force`): the picture is planned at it, its model
    /// learns at it, and its level becomes the inter level.
    #[test]
    fn an_imposed_step_is_taken_as_the_legacy_force() {
        let mut port = port();
        port.advance(Duration::ZERO);
        port.compute(&frame(FrameKind::Key, false));
        kept(&mut port, 40_000);
        port.advance(port.nominal);
        let mut inter = frame(FrameKind::Inter, false);
        inter.ids.picture = 1;
        inter.forced = Some(ForcedStep {
            step: port.layer.step_of(20),
            level_step: port.layer.step_of(24),
        });
        let Decision::Code(CodeDecision { step, .. }) = port.compute(&inter) else {
            panic!("a forced picture is coded");
        };
        assert_eq!(step.to_bits(), port.layer.step_of(20).to_bits());
        assert_eq!(port.layer.rc.current, 20);
        assert_eq!(port.layer.rc.inter_level(), Some(24));
    }

    /// The reviewer's fixture: one leaf an octave finer beside one at the
    /// base step, equal weights. The level engine's own mean (rate exponent
    /// 1.1) and an exponent-1 estimate read from the effective step differ;
    /// the controller computes the engine's, bit for bit.
    #[test]
    fn the_realised_offset_is_the_legacy_models_mean() {
        let leaves = [RealisedLeaf {
            weight: 1.,
            step_ratio: 0.5,
            area: 64,
            qp_offset: -6.,
        }];
        let realised = RealisedOffsets {
            leaves: &leaves,
            total_weight: 2.,
            total_area: 128,
        };
        let legacy = crate::rate_control::block_terms::price::effective_block_offset(
            2.,
            std::iter::once((1., -QP_UNITS_PER_OCTAVE)),
        );
        assert_eq!(
            layer::realised_offset(&realised, false).to_bits(),
            legacy.to_bits()
        );
        // The effective step's harmonic mean, 2 / (1 / 0.5 + 1) of the step:
        // -3.51 QP units against the model's -3.56.
        let harmonic = QP_UNITS_PER_OCTAVE * (2. / 3_f64).log2();
        assert!((legacy - harmonic).abs() > 0.01, "{legacy} {harmonic}");
    }

    /// Sparse leaves of unequal area and weight (a small leaf an octave
    /// finer, a large one an octave coarser, the rest of the picture at the
    /// base step): read by area, as for a picture steered without a map,
    /// the controller's offset is the level engine's in-frame reading bit
    /// for bit (`Encoder::realised_block_offset`: leaf areas over the coded
    /// area);
    /// read by weight it is another number.
    #[test]
    fn a_steered_picture_without_a_map_is_read_by_area() {
        let leaves = [
            RealisedLeaf {
                weight: 10.,
                step_ratio: 0.5,
                area: 64,
                qp_offset: -6.,
            },
            RealisedLeaf {
                weight: 1.,
                step_ratio: 2.,
                area: 1024,
                qp_offset: 6.,
            },
        ];
        let realised = RealisedOffsets {
            leaves: &leaves,
            total_weight: 20.,
            total_area: 4096,
        };
        let by_area = [(64., -QP_UNITS_PER_OCTAVE), (1024., QP_UNITS_PER_OCTAVE)];
        let legacy = crate::rate_control::block_terms::price::effective_block_offset(
            4096.,
            by_area.into_iter(),
        );
        let read = layer::realised_offset(&realised, true);
        assert_eq!(read.to_bits(), legacy.to_bits());
        assert!((layer::realised_offset(&realised, false) - read).abs() > 0.1);
    }
}
