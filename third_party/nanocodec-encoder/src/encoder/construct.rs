//! Building an encoder from its configuration: the engine and backend
//! settings validated and layered (backend defaults, rate-mode profiles), the
//! temporal structure, reference pool, analysis and quantizer tables an
//! [`Encoder`] starts with.

use super::block_walk::LeafRecording;
use super::decision_replay::DecisionReplay;
use super::spatial_encode::SpatialSession;
use super::staging::{Padding, padding_buffers};
use super::{CHROMA_SUBSAMPLING, Encoder, LayerState, RECON_BORDER, StopRule};
use crate::aq::BlockAq;
use crate::backend::{CodecBackend, PictureUse};
use crate::config::{Codec, ConfigError, EncoderConfig};
use crate::context_chain::ContextChain;
use crate::decision::DecisionScratch;
use crate::depth_context::DepthContext;
use crate::effort_class::{LIGHT_PREFIX, LightOverlay};
use crate::encoder_info::EncoderInfo;
use crate::feedback::LossFeedback;
use crate::filter_outcome::FilterOutcomeStats;
use crate::frame_context::FrameContext;
use crate::frame_role::{EffortOverlay, KEY_PREFIX, NONBASE_PREFIX};
use crate::hold::{FrameHold, signalled_timing};
use crate::in_frame_rate::InFrameRate;
use crate::inheritance::Inheritance;
use crate::key_clock::KeyClock;
use crate::ltr::{LongTermReference, long_term_slot, reference_reach};
use crate::moving_camera::MovingCamera;
use crate::noise_skip::NoiseMap;
use crate::params::{
    AdaptParams, AnalysisParams, DebugParams, DecisionParams, FilterParams, LayerParams, LtrParams,
    ParamOverrides, PersistParams, PlannerParams, RateParams, RefParams, RefreshParams,
    ResolutionParams, SpatialParams, StillParams, StructureParams, engine_specs,
};
use crate::psy::ActivityMap;
use crate::psy_rd::{PsyParams, SourceEnergies};
use crate::qp_cadence::{QpCadence, cadence_grid_refusal};
use crate::quality_cap::max_quality_step;
use crate::random_decisions::{DebugRng, RandomDecisions};
use crate::rate_control::block_terms::reuse::ReuseRefine;
use crate::rate_control::rate_cadence;
use crate::references::ReferencePool;
use crate::refresh::IntraRefresh;
use crate::resolution::{ResolutionPolicy, half_size};
use crate::resolution_evidence::HalfSizeProbe;
use crate::second_reference::{
    SecondReference, TierPlan, second_reference_enabled, second_reference_steps_aside,
};
use crate::source_scale::PictureResampler;
use crate::spatial::SpatialConfig;
use crate::startup_lookahead::StartupLookahead;
use crate::still_plan::StillPlan;
use crate::structure::{MAX_TEMPORAL_LAYERS, TemporalStructure};
use crate::threshold_control::ThresholdControl;
use crate::timeline::{FrameTime, Timeline};
use nc_analysis::Analyzer;
use nc_analysis::link::MAX_REFERENCE_SLOTS;
use nc_common::Picture;
use nc_dsp::Dsp;

impl<B: CodecBackend> Encoder<B> {
    /// Create an encoder for `config`.
    ///
    /// # Errors
    ///
    /// A [`ConfigError`] if the engine or the backend rejects the settings.
    #[allow(clippy::too_many_lines)]
    pub fn new(mut config: EncoderConfig) -> Result<Self, ConfigError> {
        let caller_temporal_layers = config.temporal_layers;
        fixed_layers_for_refresh(&mut config);
        let caller_params = config.params.clone();
        config.params =
            rate_mode_settings(&config.params.layered_over(&backend_defaults::<B>(&config)));
        crate::constant_qp::apply(&mut config);
        config.temporal_layers = configured_temporal_layers(&config);
        config.signal.timing = signalled_timing(&config);
        let info = EncoderInfo::new(&config, &caller_params);
        validate_stream(&config)?;
        let (effort_overlay, light_overlay) = validated_params::<B>(&config.params)?;
        crate::capability::check(
            config.codec,
            &config.params,
            &crate::capability::needs::<B>(),
            crate::capability::engine_default,
        )?;
        let planner_params = PlannerParams::from_overrides(&config.params);
        let psy_params = PsyParams::from_overrides(&config.params);
        let decision_params = DecisionParams::from_overrides(&config.params);
        let filter_params = FilterParams::from_overrides(&config.params);
        let threshold_control = ThresholdControl::new(AdaptParams::from_overrides(&config.params));
        let motion_shifts = Some(AnalysisParams::from_overrides(&config.params))
            .filter(AnalysisParams::has_motion_shifts);
        let mut backend = B::new(&config)?;
        check_temporal_layers(&config, &backend)?;
        let spatial_cfg =
            SpatialConfig::from_encoder_config_max(&config, backend.max_spatial_layers())?;
        if let Some(ref scfg) = spatial_cfg {
            backend.configure_spatial(scfg)?;
        }
        let structure = temporal_structure(&config);
        let multiple = 1usize << backend.min_block_log2();
        let (picture, (coded_width, coded_height)) = picture_geometry(&config, &backend)?;
        let (width, height) = (picture.width, picture.height);
        let bad_dims = |_| ConfigError::Dimensions {
            width: config.width,
            height: config.height,
            multiple,
        };
        let ltr = long_term_reference(&config, &backend)?;
        let second = second_reference(&config, &backend, ltr.is_some())?;
        let (quantizer_steps, rate_steps) = quantizer_step_tables(&backend, &config);
        let cadence = configured_cadence(&config);
        let (qp_log2, qp_offsets) = backend.block_qp_grid();
        let aq = BlockAq::new(&config.params, qp_log2, qp_offsets).filter(|_| B::SUPPORTS_BLOCK_QP);
        let persist = PersistParams::from_overrides(&config.params);
        let reuse = (persist.reuse >= 0.5).then(|| {
            ReuseRefine::new(B::SUPPORTS_BLOCK_QP)
                .level_priced(persist.reuse_level_price >= 0.5)
                .key_cells(f64::from(persist.reuse_keys))
        });
        let rate_params = RateParams::from_overrides(&config.params);
        let cadence_fixed_qp = rate_params.cadence_fixed_qp >= 0.5;
        let quality_ceiling_step =
            max_quality_step(&rate_params, backend.rate_model().sample_step_scale);
        let lookahead = StartupLookahead::new(&rate_params);
        let moving_camera = MovingCamera::new(&rate_params, config.key_qp_offset.is_some());
        let fixed_qp_key_per_ln = f64::from(rate_params.fixed_qp_key_ln_interval);
        let use_aq = aq.is_some();
        let still = StillPlan::new(
            &rate_params,
            f64::from(config.frame_rate.num) / f64::from(config.frame_rate.den),
            spatial_cfg.is_none() && use_aq && reuse.is_some(),
        );
        let (spatial, mut layer) = if let Some(scfg) = spatial_cfg {
            let (session, enhancement) =
                SpatialSession::new(&config, &backend, scfg, (use_aq, reuse.is_some()))?;
            (Some(Box::new(session)), enhancement)
        } else {
            let slots = pool_slots(&structure, &config, ltr.is_some() || second.is_some());
            let (references, padding) =
                frame_buffers(&picture, (coded_width, coded_height), slots).map_err(bad_dims)?;
            let analyzer = backend
                .supports_inter()
                .then(|| {
                    let reads = (structure.reads_repeats(), B::CODED_COPIES.provided());
                    frame_analyzer(&picture, slots, reads)
                })
                .flatten();
            let layer_params = LayerParams::from_overrides(&config.params);
            let layer = LayerState {
                width,
                height,
                coded_width,
                coded_height,
                references: Some(references),
                padding,
                analyzer,
                input: None,
                second,
                context_chain: context_chain::<B>(&config, &layer_params),
                inheritance: Inheritance::new(&StructureParams::from_overrides(&config.params)),
                aq,
                reuse,
                reuse_last_frame: None,
                coded_blocks: Vec::new(),
                key_aq_qp: f64::from(rate_params.key_aq_qp),
                prekey_quiet: f64::from(rate_params.prekey_quiet),
                last_camera_motion: 0.,
                ladder: layer_params.fixed_ladder(config.temporal_layers),
                rate_control_ladder: layer_params
                    .rate_control_ladder(config.temporal_layers, structure.is_adaptive()),
                cadence,
                last_key_index: 0,
                cadence_origin: 0,
                noise_map: NoiseMap::new(),
                noise_skipped_area: 0,
                last_quantizer: 0,
            };
            (None, layer)
        };
        let (scaler, resolution) = if spatial.is_some() {
            (None, None)
        } else {
            let scaler =
                PictureResampler::of_stream_source((config.width, config.height), (width, height));
            let resolution = adaptive_resolution(&config, &backend, (width, height))?;
            (scaler, resolution)
        };
        if scaler.is_some() {
            // The resampled frame: a new picture at the coded size.
            layer.input = Some(Picture::new(width, height, 0).map_err(bad_dims)?);
        }
        let resolution_probe = match resolution {
            Some(_) => Some(
                HalfSizeProbe::new(
                    (config.width, config.height),
                    half_size(config.width, config.height),
                )
                .map_err(bad_dims)?,
            ),
            None => None,
        };
        let timeline = Timeline::new(config.frame_rate);
        let nominal_rate = config.frame_rate;
        let key_clock = KeyClock::new(timeline.nominal_us());
        let debug = DebugParams::from_overrides(&config.params);
        let random = RandomDecisions::from_seed(debug.random_decisions);
        let recode_identity = debug.recode_identity >= 0.5;
        let replay_identity = debug.replay_identity >= 0.5 && B::RECODE && random.is_none();
        let first_stop = if debug.stop_identity >= 0.5 && B::RECODE && random.is_none() {
            StopRule::Halfway
        } else {
            StopRule::Never
        };
        let recode_replay = rate_params.recode_replay >= 0.5;
        let replay_max_octaves = f64::from(rate_params.recode_replay_max_octaves);
        let replay_record_room = f64::from(rate_params.recode_replay_record_room);
        // Steered frames need block QP syntax; random decisions choose
        // their own offsets. Spatial streams are not steered: with each
        // layer steered from its own history (`InFrameRate::set_layer`),
        // 12 pool clips x AV1 L3T1 / L2T3, VP9 L3T1 / L2T1 (medium, 150
        // frames) re-coded more (AV1 L2T3 8 -> 21, VP9 L2T1 4 -> 22 units of
        // 1,800, at the frames before the next key, where a retry coarser
        // than its steered trial came out larger), at +0.2..+0.9 % bytes and
        // no buffer overflow either way. Open: the spatial re-code of a
        // steered layer picture.
        let in_frame = (B::SUPPORTS_BLOCK_QP && random.is_none() && spatial.is_none())
            .then(|| InFrameRate::new(&rate_params));
        let steers = in_frame.is_some();
        enable_backend_options(&mut backend, random.as_ref(), use_aq || steers);
        backend.set_encoder_info(info.payload(config.quantizer));
        let encoder = Self {
            info,
            recode_identity,
            coded_luma_mse: None,
            replay_identity,
            recode_replay,
            replay_max_octaves,
            replay_record_room,
            replay: DecisionReplay::default(),
            first_stop,
            hold: FrameHold::new(&config),
            hold_trace: None,
            repeating: false,
            input_repeats: false,
            deferred_last: false,
            passes_cadence_place: false,
            early_static: super::static_skip::EarlyStatic::default(),
            settled: crate::settled_squares::SettledSquares::default(),
            forced_skips: crate::forced_skip::ForcedSkips::default(),
            packet_loss_rate: None,
            config,
            backend,
            layer,
            scaler,
            resolution,
            resolution_probe,
            switched_recon: None,
            source_buffers: nc_common::SourceBuffers::new(),
            reconstruction_read: true,
            rate_trace: false,
            rate_trace_warnings: false,
            frame_reconstruction_unread: false,
            frame_picture_use: PictureUse::KEPT,
            frame_disposable: false,
            structure,
            caller_temporal_layers,
            dsp: Dsp::new(),
            next_index: 0,
            timeline,
            nominal_rate,
            frame_time: FrameTime {
                timestamp_us: 0,
                interval: None,
                timed: false,
                ordinal: 0,
            },
            key_clock,
            plugged: None,
            quantizer_steps,
            rate_steps,
            quality_ceiling_step,
            cadence_fixed_qp,
            lookahead,
            moving_camera,
            fixed_qp_key_per_ln,
            reuse_frame: None,
            leaf_recording: LeafRecording::default(),
            block_offsets: Vec::new(),
            in_frame,
            in_frame_offsets: Vec::new(),
            still,
            frame_quantizer: 0,
            static_evidence: crate::static_evidence::StaticEvidence::default(),
            force_keyframe: false,
            forced_quantizer: None,
            key_offsets: None,
            transplant: None,
            ltr,
            feedback: LossFeedback::default(),
            refresh: None,
            window: None,
            decision_scratch: DecisionScratch::default(),
            plan_margins: None,
            depths: DepthContext::default(),
            kept_pool: Vec::new(),
            labels: None,
            filter_outcomes: FilterOutcomeStats::default(),
            planner_params,
            decision_params,
            frame_decision_params: decision_params,
            activity_map: ActivityMap::default(),
            psy_params,
            frame_psy_rd: None,
            frame_context: FrameContext::default(),
            psy_source: SourceEnergies::default(),
            effort_overlay,
            light_overlay,
            frame_light: None,
            filter_params,
            previous_skip_share: None,
            last_relative_quantizer: None,
            threshold_control,
            motion_shifts,
            random,
            spatial,
        };
        encoder.with_parameter_refresh()
    }

    /// This encoder with the intra refresh `refresh.period` asks for.
    pub(super) fn with_parameter_refresh(mut self) -> Result<Self, ConfigError> {
        let period = RefreshParams::from_overrides(&self.config.params)
            .period
            .round() as u32;
        if period > 0 {
            self.set_intra_refresh(Some(IntraRefresh { period }))?;
        }
        Ok(self)
    }
}

/// Turn on the backend options the engine's settings need: the syntax
/// stress test's random choices, and block-QP syntax when blocks may carry
/// quantizer offsets (block AQ or random offsets).
pub(super) fn enable_backend_options<B: CodecBackend>(
    backend: &mut B,
    random: Option<&RandomDecisions>,
    aq: bool,
) {
    if let Some(random) = random {
        backend.enable_random_decisions(DebugRng::new(random.backend_seed()));
    }
    if B::SUPPORTS_BLOCK_QP && (aq || random.is_some()) {
        backend.set_block_qp(true);
    }
}

/// Refuse temporal layers a backend cannot code.
pub(super) fn check_temporal_layers<B: CodecBackend>(
    config: &EncoderConfig,
    backend: &B,
) -> Result<(), ConfigError> {
    if config.temporal_layers > 1
        && !(backend.supports_inter() && backend.supports_temporal_layers())
    {
        return Err(ConfigError::TemporalLayers(config.temporal_layers));
    }
    Ok(())
}

/// The configuration of the pictures the engine codes (the stream's, at
/// [`CodecBackend::frame_size`]) and their coded size, both checked, as is
/// the block size.
pub(super) fn picture_geometry<B: CodecBackend>(
    config: &EncoderConfig,
    backend: &B,
) -> Result<(EncoderConfig, (usize, usize)), ConfigError> {
    if config.block_log2 < backend.min_block_log2() || config.block_log2 > backend.superblock_log2()
    {
        return Err(ConfigError::BlockSize(config.block_log2));
    }
    let (width, height) = backend.frame_size(config.width, config.height);
    let picture = EncoderConfig {
        width,
        height,
        ..config.clone()
    };
    let coded = backend.coded_size(width, height);
    check_dimensions(config, (config.width, config.height), CHROMA_SUBSAMPLING)?;
    check_dimensions(&picture, coded, 1usize << backend.min_block_log2())?;
    Ok((picture, coded))
}

/// Check the visible size (even for 4:2:0) and the backend's coded size
/// (whole minimum blocks; backends pad to it, the engine replicates edges).
pub(super) fn check_dimensions(
    config: &EncoderConfig,
    (coded_width, coded_height): (usize, usize),
    multiple: usize,
) -> Result<(), ConfigError> {
    let fits = |d: usize, m: usize| d > 0 && d.is_multiple_of(m);
    let error = |multiple| ConfigError::Dimensions {
        width: config.width,
        height: config.height,
        multiple,
    };
    if !fits(config.width, CHROMA_SUBSAMPLING) || !fits(config.height, CHROMA_SUBSAMPLING) {
        Err(error(CHROMA_SUBSAMPLING))
    } else if !fits(coded_width, multiple) || !fits(coded_height, multiple) {
        Err(error(multiple))
    } else {
        Ok(())
    }
}

/// Check the frame rate, intra period, temporal structure and colour
/// signalling of `config`.
/// The stream's temporal layer count: `layers.count` when a preset or
/// `--param` sets it, so that presets can turn layering on, otherwise
/// `EncoderConfig::temporal_layers`. Every later reader sees this one value;
/// `validate_stream` rejects counts outside `1..=MAX_TEMPORAL_LAYERS`.
pub(super) fn configured_temporal_layers(config: &EncoderConfig) -> u8 {
    if config.params.names().any(|name| name == LAYER_COUNT_PARAM) {
        let count = LayerParams::from_overrides(&config.params).count;
        count.round().clamp(0.0, f32::from(u8::MAX)) as u8
    } else {
        config.temporal_layers
    }
}

/// The parameter that sets the temporal layer count from presets.
pub(super) const LAYER_COUNT_PARAM: &str = "layers.count";

/// A codec's default temporal structure: the settings a caller's own layer
/// count replaces (`backend_defaults`).
const STRUCTURE_PARAMS: [&str; 2] = [LAYER_COUNT_PARAM, "layers.adaptive"];

/// Prefix of settings (a preset's or `--param`'s) that apply only under the
/// fixed-QP profile (`rate.fixed_qp_profile`), over the plain ones: a rung's
/// fixed-QP values beside its rate-controlled ones, where the two modes were
/// screened apart (2026-11-24: AV1 and VP9 fast code fixed QP at period 8, base
/// boost 4 and no start-up cadence while their rate control keeps its pins).
pub(super) const FIXED_QP_PREFIX: &str = "fixed_qp.";

/// `params` for the stream's rate mode: the `fixed_qp.` settings over the rest
/// under the fixed-QP profile, and dropped otherwise.
pub(super) fn rate_mode_settings(params: &ParamOverrides) -> ParamOverrides {
    let (fixed_qp_only, plain) = params.split_prefix(FIXED_QP_PREFIX);
    if RateParams::from_overrides(&plain).fixed_qp_profile >= 0.5 {
        plain.overlaid_with(&fixed_qp_only)
    } else {
        plain
    }
}

/// The backend's `DEFAULT_PARAMS` that apply to `config`. Only the codec's
/// default structure ([`STRUCTURE_PARAMS`]: H.264's gated L1T3) steps aside,
/// when the caller sets a layer count above 1 itself (front ends pass it with
/// `requested_temporal_layers`); every other `layers.*` default holds
/// whoever sets the structure, and a codec that cannot code a second
/// reference beside layers says so in one place (`second_reference`,
/// `CodecBackend::SECOND_REFERENCE_WITH_LAYERS`). 2026-12-09: all of a
/// codec's `layers.*` defaults used to step aside, so a caller's layered
/// AV1, AV2 or VVC stream silently ran without layer propagation, and a
/// second reference turned it off too.
/// With `rate.fixed_qp_profile` the backend's `FIXED_QP_PARAMS` follow.
pub(super) fn backend_defaults<B: CodecBackend>(
    config: &EncoderConfig,
) -> Vec<(&'static str, f32)> {
    let own_structure = config.temporal_layers > 1;
    let spatial = SpatialParams::from_overrides(&config.params).layers.round() as u8 > 1;
    let fixed_qp = RateParams::from_overrides(&config.params).fixed_qp_profile >= 0.5;
    // Later entries win (`ParamOverrides::layered_over`): the fixed-QP
    // profile replaces the plain defaults it names.
    let profile: &[(&str, f32)] = if fixed_qp { B::FIXED_QP_PARAMS } else { &[] };
    B::DEFAULT_PARAMS
        .iter()
        .chain(profile)
        .copied()
        .filter(|(name, _)| !(own_structure && STRUCTURE_PARAMS.contains(name)))
        .filter(|(name, _)| !(spatial && *name == "resolution.adaptive"))
        .collect()
}

pub(super) fn validate_stream(config: &EncoderConfig) -> Result<(), ConfigError> {
    if config.frame_rate.num == 0 || config.frame_rate.den == 0 {
        Err(ConfigError::FrameRate)
    } else if config.intra_period == 0 {
        Err(ConfigError::IntraPeriod)
    } else if !(1..=MAX_TEMPORAL_LAYERS).contains(&config.temporal_layers) {
        Err(ConfigError::TemporalLayers(config.temporal_layers))
    } else if !config.signal.colour.is_valid_for_420() {
        Err(ConfigError::Colour)
    } else {
        Ok(())
    }
}

/// The reconstruction pool (`slots` reference slots) and, when the coded
/// size exceeds the visible one, the padding buffers.
pub(super) fn frame_buffers(
    config: &EncoderConfig,
    (coded_width, coded_height): (usize, usize),
    slots: usize,
) -> nc_common::Result<(ReferencePool, Option<Padding>)> {
    let references = ReferencePool::new(coded_width, coded_height, RECON_BORDER, slots)?;
    let padding = padding_buffers(config, (coded_width, coded_height))?;
    Ok((references, padding))
}

/// The adaptive-resolution policy `resolution.adaptive` asks for, checked
/// against the backend (scaled references), intra refresh and the half
/// size's dimensions; `None` when off or when the backend codes reduced
/// pictures already (AV1 superres).
pub(super) fn adaptive_resolution<B: CodecBackend>(
    config: &EncoderConfig,
    backend: &B,
    picture: (usize, usize),
) -> Result<Option<ResolutionPolicy>, ConfigError> {
    let frame_rate = f64::from(config.frame_rate.num) / f64::from(config.frame_rate.den);
    let Some(policy) = ResolutionPolicy::new(
        &ResolutionParams::from_overrides(&config.params),
        frame_rate,
    ) else {
        return Ok(None);
    };
    // A backend already coding reduced pictures (AV1 superres) keeps its
    // own scheme.
    if picture != (config.width, config.height) {
        return Ok(None);
    }
    if !backend.supports_scaled_references() {
        return Err(ConfigError::Resolution(
            "resolution.adaptive needs a codec with scaled references",
        ));
    }
    // Intra refresh lays its sweep out for one picture size: it keeps the
    // full size (`Encoder::adapt_coded_resolution` holds the size while a
    // sweep runs).
    if RefreshParams::from_overrides(&config.params).period > 0.0 {
        return Ok(None);
    }
    let (width, height) = half_size(config.width, config.height);
    let half = EncoderConfig {
        width,
        height,
        ..config.clone()
    };
    check_dimensions(
        &half,
        backend.coded_size(width, height),
        1usize << backend.min_block_log2(),
    )?;
    Ok(Some(policy))
}

/// The long-term reference `ltr.interval` asks for, if the configuration
/// and backend allow it (flat structures, backends that can reference any
/// slot).
pub(super) fn long_term_reference<B: CodecBackend>(
    config: &EncoderConfig,
    backend: &B,
) -> Result<Option<LongTermReference>, ConfigError> {
    let interval = LtrParams::from_overrides(&config.params).interval.round() as u32;
    if interval == 0 {
        return Ok(None);
    }
    if long_term_slot(config.temporal_layers) >= MAX_REFERENCE_SLOTS {
        return Err(ConfigError::LongTermReference(
            "no reference slot left beside this many temporal layers",
        ));
    }
    if !backend.supports_long_term_reference() {
        return Err(ConfigError::LongTermReference(
            "not supported by this codec yet",
        ));
    }
    Ok(Some(LongTermReference::new(
        interval,
        long_term_slot(config.temporal_layers),
        config.intra_period,
    )))
}

/// Reference slots the pool keeps: the structure's, and the long-term slot
/// beside them when the long-term or second reference (`long_term`) uses it.
pub(super) fn pool_slots(
    structure: &TemporalStructure,
    config: &EncoderConfig,
    long_term: bool,
) -> usize {
    let long_term_slots = if long_term {
        long_term_slot(config.temporal_layers) + 1
    } else {
        1
    };
    structure.slot_count().max(long_term_slots)
}

/// The second reference `refs.second` asks for, if the configuration and
/// backend allow it. It takes the long-term slot, so not beside a
/// long-term reference (`ltr_active`) yet.
pub(super) fn second_reference<B: CodecBackend>(
    config: &EncoderConfig,
    backend: &B,
    ltr_active: bool,
) -> Result<Option<SecondReference>, ConfigError> {
    if !second_reference_enabled(&config.params) || !backend.supports_inter() {
        return Ok(None);
    }
    // Beside temporal layers the HQ frame's slot follows the layer
    // pattern's, which each codec must be able to signal.
    if config.temporal_layers > 1 && !B::SECOND_REFERENCE_WITH_LAYERS {
        // An explicit `refs.second` 1 is refused; the unified plan, a default
        // way of coding, and `refs.second` 2 (a preset's) step aside and the
        // stream is coded without it.
        return if RefParams::from_overrides(&config.params).second >= 0.5
            && !second_reference_steps_aside(&config.params)
        {
            Err(ConfigError::SecondReference(
                "not with temporal layers in this codec yet",
            ))
        } else {
            Ok(None)
        };
    }
    let slot = long_term_slot(config.temporal_layers);
    if !backend.supports_second_reference() {
        return Err(ConfigError::SecondReference(
            "not supported by this codec yet",
        ));
    }
    if ltr_active {
        return Err(ConfigError::SecondReference(
            "not with a long-term reference yet",
        ));
    }
    if RefreshParams::from_overrides(&config.params).period > 0.0 {
        return Err(ConfigError::SecondReference("not with intra refresh"));
    }
    let refs = RefParams::from_overrides(&config.params);
    let rate = config.frame_rate;
    let hold = (f64::from(refs.second_hold) * f64::from(rate.num) / f64::from(rate.den)).round();
    Ok(Some(
        SecondReference::new(slot, &refs)
            .with_plan(TierPlan::new(&config.params))
            .with_hold(hold as u64, B::SECOND_REFERENCE_REACH),
    ))
}

/// The upper layers' entropy-context chain (`context_chain.rs`) of a
/// layered stream whose codec carries it, in the slot after the long-term
/// one (the second reference's or the long-term reference's; nothing
/// predicts from it), at the period `layers.context_chain` sets (0: off,
/// which the runtime control may change). `None` where the stream has no
/// upper layer, the codec cannot signal it, or no slot is left.
pub(super) fn context_chain<B: CodecBackend>(
    config: &EncoderConfig,
    layers: &LayerParams,
) -> Option<ContextChain> {
    let slot = long_term_slot(config.temporal_layers) + 1;
    (B::CONTEXT_CHAIN && config.temporal_layers > 1 && slot < MAX_REFERENCE_SLOTS).then(|| {
        ContextChain::new(
            slot,
            layers.context_chain.round() as u64,
            reference_reach(config),
        )
    })
}

/// Intra refresh asked for at creation (`refresh.period`) beside temporal
/// layers the caller asked for selects the fixed layer structure
/// (`layers.adaptive` 0, unless the caller set it): an adaptive one is held
/// flat for the sweep, which would silently code none of the layers, while a
/// fixed one sweeps on its base-layer frames (`Encoder::set_intra_refresh`).
pub(super) fn fixed_layers_for_refresh(config: &mut EncoderConfig) {
    if config.temporal_layers > 1
        && RefreshParams::from_overrides(&config.params).period > 0.0
        && !config.params.contains(LAYER_ADAPTIVE_PARAM)
    {
        config.params.set(LAYER_ADAPTIVE_PARAM, 0.0);
    }
}

/// The parameter that chooses adaptive or fixed temporal layers.
pub(super) const LAYER_ADAPTIVE_PARAM: &str = "layers.adaptive";

/// The reference structure `config` asks for: fixed or adaptive layers.
pub(super) fn temporal_structure(config: &EncoderConfig) -> TemporalStructure {
    if LayerParams::from_overrides(&config.params).chooses() && config.temporal_layers > 1 {
        TemporalStructure::adaptive(config.temporal_layers)
    } else {
        TemporalStructure::new(config.temporal_layers)
    }
}

/// Check every setting in `params` (non-base `nonbase.*` settings too)
/// against the engine's and `B`'s registries, exactly as [`Encoder::new`]
/// does: front ends use it to report a bad setting before encoding.
///
/// # Errors
///
/// [`ConfigError::Param`] for the first unknown or out-of-range setting.
pub fn validate_params<B: CodecBackend>(params: &ParamOverrides) -> Result<(), ConfigError> {
    validated_params::<B>(params).map(|_| ())
}

/// Check every setting in `params` against the engine's and `B`'s
/// registries, and build the non-base effort overlay they ask for.
pub(super) fn validated_params<B: CodecBackend>(
    params: &ParamOverrides,
) -> Result<(Option<EffortOverlay>, Option<LightOverlay>), ConfigError> {
    let specs = [engine_specs(), B::PARAM_SPECS.to_vec()].concat();
    // Fixed-QP-only settings are checked whatever the stream's rate mode.
    let (fixed_qp_only, params) = params.split_prefix(FIXED_QP_PREFIX);
    fixed_qp_only.validate(&specs).map_err(ConfigError::Param)?;
    // Cadence periods on the chunk grid only (`chunk.rs`).
    if let Some(refusal) =
        cadence_grid_refusal(&params).or_else(|| cadence_grid_refusal(&fixed_qp_only))
    {
        return Err(ConfigError::Unsupported(refusal));
    }
    let (light, framed) = params.split_prefix(LIGHT_PREFIX);
    let (nonbase, ordinary) = framed.split_prefix(NONBASE_PREFIX);
    let (_, ordinary) = ordinary.split_prefix(KEY_PREFIX);
    ordinary.validate(&specs).map_err(ConfigError::Param)?;
    let effort =
        EffortOverlay::from_overrides(&framed, B::FRAME_PARAM_SPECS, B::STREAM_FIXED_PARAMS)
            .map_err(ConfigError::Param)?;
    let light = LightOverlay::from_overrides(
        &light,
        &ordinary,
        // Key-only settings leave the non-base frames' backend values alone.
        effort
            .as_ref()
            .filter(|_| !nonbase.is_empty())
            .map(|e| &e.nonbase_overrides),
        (B::PARAM_SPECS, B::SUPERBLOCK_PARAMS),
    )
    .map_err(ConfigError::Param)?;
    Ok((effort, light))
}

/// The QP cadence of `config`.
pub(super) fn configured_cadence(config: &EncoderConfig) -> QpCadence {
    rate_cadence(&RateParams::from_overrides(&config.params))
}

/// The frame analyzer for `config`, serving `slots` reference slots and
/// detecting repeated inputs if the structure reads them; `None` when the
/// picture is too small for the analysis pyramid. A single-layer stream
/// and each spatial layer have one, matched against the reconstructions
/// in that layer's own reference pool.
/// `refined_capable`: whether the codec can run the refined fast path
/// (`CodecBackend::CODED_COPIES`).
pub(super) fn frame_analyzer(
    config: &EncoderConfig,
    slots: usize,
    (detect_repeats, refined_capable): (bool, bool),
) -> Option<Analyzer> {
    let mut analyzer =
        Analyzer::with_reference_slots(config.width, config.height, Dsp::new(), slots).ok()?;
    analyzer.set_repeat_detection(detect_repeats);
    let analysis = AnalysisParams::from_overrides(&config.params);
    // Frame hold confirms a repeat on the marks of the luma rows
    // (`hold.rs`, "Decision").
    analyzer.set_row_marks(crate::hold::holds_frames(config));
    analyzer.set_search_config(analysis.search_config());
    analyzer.set_refined_fractions(
        analysis.refined_step,
        analysis.refined_luma,
        analysis.refined_drift,
    );
    analyzer.set_still_config(StillParams::from_overrides(&config.params).still_config());
    // The static skip's SAD form and the refined fast path's chroma veto
    // read the chroma cells pre-analysis measures
    // (`nc_analysis::chroma_cells`), where the preset runs either
    // (`decision.static_skip`, `decision.refined_skip` on a codec that can
    // run it: forced on elsewhere it buys no work; the early test's own form
    // reads frequencies).
    let decision = DecisionParams::from_overrides(&config.params);
    let refined = refined_capable && decision.refined_skip >= 0.5;
    analyzer.set_chroma_cells(decision.static_skip > 0. || refined);
    Some(analyzer)
}

/// The step of every native quantizer, and that table extended by
/// `rate.lambda_headroom_octaves` for rate control ([`extend_steps`]).
pub(super) fn quantizer_step_tables<B: CodecBackend>(
    backend: &B,
    config: &EncoderConfig,
) -> (Vec<f64>, Vec<f64>) {
    let steps: Vec<f64> = (0..=max_quantizer(config.codec))
        .map(|q| backend.rate_control_quantizer_step(q))
        .collect();
    let headroom = if B::SUPPORTS_LAMBDA_HEADROOM {
        RateParams::from_overrides(&config.params).lambda_headroom_octaves
    } else {
        0.0
    };
    let rate_steps = extend_steps(&steps, f64::from(headroom));
    (steps, rate_steps)
}

/// Native quantizers used to extrapolate the step table past its end.
pub(super) const STEP_EXTRAPOLATION_UNITS: usize = 8;

/// `steps` continued past its last quantizer until the step is `octaves`
/// octaves larger, at the mean per-unit ratio of its last
/// [`STEP_EXTRAPOLATION_UNITS`] (exactly `2^(1/6)` for the QP scale; the
/// AC-table slope for qindex).
pub(super) fn extend_steps(steps: &[f64], octaves: f64) -> Vec<f64> {
    let mut extended = steps.to_vec();
    let last = steps.len() - 1;
    let ratio = (steps[last] / steps[last - STEP_EXTRAPOLATION_UNITS])
        .powf(1.0 / STEP_EXTRAPOLATION_UNITS as f64);
    let limit = steps[last] * 2f64.powf(octaves) * (1.0 + 1e-9);
    loop {
        let next = extended[extended.len() - 1] * ratio;
        if next > limit {
            break extended;
        }
        extended.push(next);
    }
}

/// Largest native quantizer: AV1/VP9/AV2 qindex 255, H.264/HEVC QP 51, VVC QP 63.
pub(super) const fn max_quantizer(codec: Codec) -> u32 {
    match codec {
        Codec::Av1 | Codec::Vp9 | Codec::Av2 => 255,
        Codec::Vvc => 63,
        _ => 51,
    }
}

/// Smallest lossy native quantizer (AV1, VP9 and AV2 qindex 0 is lossless coding).
pub(super) const fn min_quantizer(codec: Codec) -> u32 {
    match codec {
        Codec::Av1 | Codec::Vp9 | Codec::Av2 => 1,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_qp_settings_apply_only_under_the_fixed_qp_profile() {
        let mut params = ParamOverrides::default();
        params.set("rate.cadence_period", 4.0);
        params.set("fixed_qp.rate.cadence_period", 8.0);
        let rate_controlled = rate_mode_settings(&params);
        assert_eq!(rate_controlled.get("rate.cadence_period"), Some(4.0));
        assert!(
            rate_controlled
                .names()
                .all(|name| !name.starts_with(FIXED_QP_PREFIX))
        );
        params.set("rate.fixed_qp_profile", 1.0);
        assert_eq!(
            rate_mode_settings(&params).get("rate.cadence_period"),
            Some(8.0)
        );
    }
}
