//! Multi-layer spatial SVC execution loop (`spatial.layers == 2` or `3`) for
//! [`Encoder`].
//!
//! When `spatial.layers == 1`, [`Encoder::spatial`] is `None` and the single-layer
//! frame loop in `encoder.rs` runs untouched (byte-identical across all codecs).
//! When `spatial.layers > 1`, each input frame is encoded as one multi-layer
//! temporal unit (`S0` lowest spatial layer first, then `S1`, and in 3-layer
//! mode `S2` full-size top enhancement). Each layer has its own [`LayerState`]:
//! the active one is [`Encoder::layer`], the inactive ones live in
//! [`SpatialSession::parked`] indexed by `spatial_id`, and [`SpatialSession::activate`]
//! swaps the whole [`LayerState`] on layer switch so all layers share the exact
//! partition planner, leaf mode decision, AQ, reuse term and recode machinery.

use super::RetainedSamples;
use crate::aq::BlockAq;
use crate::config::{ConfigError, EncoderConfig};
use crate::feedback::ReferencedFrames;
use crate::inheritance::Inheritance;
use crate::noise_skip::NoiseMap;
use crate::params::{LayerParams, PersistParams, RateParams, RefParams, StructureParams};
use crate::rate_control::block_terms::reuse::ReuseRefine;
use crate::second_reference::{SecondReference, TierPlan};
use crate::source_scale::{LumaUpscaler, PictureResampler};
use crate::timeline::FrameTime;
use nc_analysis::Analyzer;
use nc_analysis::grid::Grid;
use nc_analysis::mv::Mv;
use nc_common::{FrameSource, Picture, PlaneView, PlaneViewMut, RawFrame};

use crate::backend::{CodecBackend, FrameType, PredictionMode, ReferenceChoice};
use crate::encoder::construct::{
    check_dimensions, configured_cadence, frame_analyzer, frame_buffers,
};
use crate::encoder::picture_coding::bit_count;
use crate::encoder::staging::source_padding;
use crate::encoder::{EncodedFrame, Encoder, FrameMetadata, LayerState};
use crate::rate_control::RateControlConfig;
use crate::rate_control::api::KeyCause;
use crate::rate_control::default_controller::spatial::SpatialUnitDrop;
use crate::spatial::{
    EnhancementIntra, InterLayerMode, MAX_SPATIAL_LAYERS, SpatialConfig, SpatialLayerPlan,
    SpatialStructure, TemporalUnitPlan, spatial_hq_slot, spatial_pool_slots,
};
// `spatial_encode` is loaded by `#[path]` from encoder.rs, so its children are found by path too.
#[path = "spatial_encode/base_layer.rs"]
mod base_layer;
#[path = "spatial_encode/layer_rate.rs"]
mod layer_rate;
#[path = "spatial_encode/unit_schedule.rs"]
mod unit_schedule;
#[path = "spatial_encode/upper_layers.rs"]
mod upper_layers;

/// Metadata for one coded spatial layer picture inside [`EncodedFrame::layers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerFrameMetadata {
    /// Spatial layer (`0` = base, `1` = first enhancement, `2` = top enhancement; `AV1 §5.3.3`).
    pub spatial_id: u8,
    /// Temporal layer (`0..=2`; `AV1 §5.3.3`).
    pub temporal_layer: u8,
    /// Monotone index among coded layer pictures across the stream.
    pub picture_index: u64,
    /// Engine frame type (`Key` on `S0` keyframes and `S1`/`S2` `INTRA_ONLY_FRAME`s; `Inter` otherwise).
    pub frame_type: FrameType,
    /// True when `spatial_id >= 1` is an enhancement-only repair picture.
    pub enhancement_repair: bool,
    /// Visible width of this layer's picture.
    pub width: usize,
    /// Visible height of this layer's picture.
    pub height: usize,
    /// Start offset of this layer's OBU slice in [`EncodedFrame::data`].
    pub byte_offset: usize,
    /// Byte length of this layer's OBU slice in [`EncodedFrame::data`].
    pub byte_len: usize,
    /// Actual frame quantizer in the codec's native scale.
    pub quantizer: u32,
    /// Earlier `picture_index` values this layer picture predicts from.
    pub references: ReferencedFrames,
    /// True when `spatial_id >= 1` predicts from `spatial_id - 1` in this
    /// temporal unit (`AV1 §7.18` / `VP9` inter-layer dependency; true on all
    /// units in `InterLayerMode::On` and on key units in `InterLayerMode::KeyOnly`,
    /// false on `S0`, non-key units in `KeyOnly`, `INTRA_ONLY` repairs, and `Off`).
    pub inter_layer_ref: bool,
    /// True when this layer picture can be dropped relative to base operating
    /// points (true on enhancement layers `spatial_id >= 1`, and on non-reference
    /// top temporal layer `S0` pictures).
    pub droppable: bool,
    /// Bitmask over [`SpatialConfig::operating_points`] (`0..operating_points.len()`,
    /// up to 9 operating points in `L3T3`): bit `i` is `1` when operating point
    /// `i` includes this layer picture, and `0` when operating point `i` drops it.
    pub operating_point_mask: u32,
}

impl LayerFrameMetadata {
    /// Whether this layer picture is an enhancement-layer `INTRA_ONLY_FRAME`
    /// (`AV1 §5.9.2` / `§6.8.2`: `spatial_id >= 1` and `frame_type == Key`).
    #[must_use]
    pub const fn is_intra_only(&self) -> bool {
        self.spatial_id > 0 && matches!(self.frame_type, FrameType::Key)
    }

    /// Whether operating point `op_index` (`0` = highest quality) includes this
    /// layer picture.
    #[must_use]
    pub const fn included_in_operating_point(&self, op_index: u8) -> bool {
        op_index < 32 && (self.operating_point_mask & (1u32 << op_index)) != 0
    }

    /// Whether operating point `op_index` (`0` = highest quality) drops this
    /// layer picture.
    #[must_use]
    pub const fn droppable_at_operating_point(&self, op_index: u8) -> bool {
        !self.included_in_operating_point(op_index)
    }
}

fn operating_point_mask(config: &SpatialConfig, spatial_id: u8, temporal_id: u8) -> u32 {
    let mut mask = 0u32;
    for (idx, op) in config.operating_points.iter().enumerate().take(32) {
        if spatial_id <= op.max_spatial_id && temporal_id <= op.max_temporal_id {
            mask |= 1u32 << idx;
        }
    }
    mask
}

/// Cumulative reference-selection tally on dual-reference enhancement inter
/// frames (where both the layer's temporal reference and the same-instant
/// lower-layer reference are available; §2.6, §4).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpatialReferenceStats {
    /// Leaf blocks coded from the temporal enhancement reference (`Primary`).
    pub temporal_blocks: u64,
    /// Leaf blocks coded from the same-instant lower-layer reference (`Secondary`).
    pub inter_layer_blocks: u64,
    /// Leaf blocks coded intra on dual-reference enhancement frames.
    pub intra_blocks: u64,
    /// Luma sample area coded from the temporal enhancement reference.
    pub temporal_area: u64,
    /// Luma sample area coded from the same-instant lower-layer reference.
    pub inter_layer_area: u64,
    /// Luma sample area coded intra on dual-reference enhancement frames.
    pub intra_area: u64,
}

impl SpatialReferenceStats {
    fn add(self, other: Self) -> Self {
        Self {
            temporal_blocks: self.temporal_blocks + other.temporal_blocks,
            inter_layer_blocks: self.inter_layer_blocks + other.inter_layer_blocks,
            intra_blocks: self.intra_blocks + other.intra_blocks,
            temporal_area: self.temporal_area + other.temporal_area,
            inter_layer_area: self.inter_layer_area + other.inter_layer_area,
            intra_area: self.intra_area + other.intra_area,
        }
    }
}

/// Multi-layer spatial scalability session owned by [`Encoder`] when
/// `spatial.layers > 1`.
#[derive(Debug)]
pub(super) struct SpatialSession {
    pub(super) config: SpatialConfig,
    pub(super) structure: SpatialStructure,
    /// Inactive layers' states indexed by `spatial_id` (`None` at `active_spatial_id`,
    /// which lives in [`Encoder::layer`]). Boxed so [`Encoder`] stays compact.
    parked: Box<[Option<LayerState>]>,
    /// `spatial_id` currently swapped into [`Encoder::layer`].
    pub(super) active_spatial_id: u8,
    /// Each layer's visible reconstruction of its last coded picture, lent
    /// to the layer while it codes its next one.
    visible_recon: [Option<Picture>; MAX_SPATIAL_LAYERS],
    /// Source downscalers for each adjacent step `s + 1 -> s` (`0..num_layers - 1`).
    down_resamplers: Vec<PictureResampler>,
    /// Inter-layer proxy upscalers for each adjacent step `s -> s + 1` (`0..num_layers - 1`).
    up_resamplers: Vec<LumaUpscaler>,
    /// The stream's rate control settings, whose peak rate the layers'
    /// backends signal (`SpatialLayerFrame::max_bitrate_bps`); `None` at
    /// fixed QP.
    pub(super) rate_config: Option<RateControlConfig>,
    /// Highest `spatial_id` coded in the most recent temporal unit (`0..num_layers`).
    pub(super) output_spatial_id: u8,
    /// Enhancement step (`0` = `S1`, `1` = `S2`) currently coding a dual-reference
    /// inter frame, if any.
    pub(super) coding_inter_layer_step: Option<usize>,
    pub(super) step_ref_stats: [SpatialReferenceStats; MAX_SPATIAL_LAYERS - 1],
}

/// A spatial layer's engine state at `(w, h)`, and its visible
/// reconstruction buffer.
fn spatial_layer_state<B: CodecBackend>(
    config: &EncoderConfig,
    backend: &B,
    (w, h): (usize, usize),
    pool_slots: usize,
    temporal_layers: u8,
    reads_repeats: bool,
    second: Option<SecondReference>,
    (use_aq, use_reuse): (bool, bool),
) -> Result<(LayerState, Picture), ConfigError> {
    let multiple = 1usize << backend.min_block_log2();
    let bad_dims = |_| ConfigError::Dimensions {
        width: config.width,
        height: config.height,
        multiple,
    };
    let layer_cfg = EncoderConfig {
        width: w,
        height: h,
        temporal_layers,
        ..config.clone()
    };
    let coded = backend.coded_size(w, h);
    check_dimensions(&layer_cfg, coded, multiple)?;
    let (references, padding) = frame_buffers(&layer_cfg, coded, pool_slots).map_err(bad_dims)?;
    let analyzer = backend
        .supports_inter()
        .then(|| {
            let reads = (reads_repeats, B::CODED_COPIES.provided());
            frame_analyzer(&layer_cfg, pool_slots, reads)
        })
        .flatten();
    // A lower layer codes the frame resampled to its size, a new picture;
    // the top layer reads the stream-size frame in place.
    let input = ((w, h) != (config.width, config.height))
        .then(|| Picture::new(w, h, 0))
        .transpose()
        .map_err(bad_dims)?;
    let (qp_log2, qp_offsets) = backend.block_qp_grid();
    let aq = use_aq
        .then(|| BlockAq::new(&config.params, qp_log2, qp_offsets))
        .flatten();
    let persist = PersistParams::from_overrides(&config.params);
    let reuse = use_reuse.then(|| {
        ReuseRefine::new(B::SUPPORTS_BLOCK_QP)
            .level_priced(persist.reuse_level_price >= 0.5)
            .key_cells(f64::from(persist.reuse_keys))
    });
    let last_visible_recon = Picture::new(w, h, 0).map_err(bad_dims)?;
    let layer_params = LayerParams::from_overrides(&config.params);
    let structure_params = StructureParams::from_overrides(&config.params);
    let state = LayerState {
        width: w,
        height: h,
        coded_width: coded.0,
        coded_height: coded.1,
        references: Some(references),
        padding,
        analyzer,
        input,
        second,
        // Spatial layers fill the slots by layer (`spatial.rs`): no chain.
        context_chain: None,
        inheritance: Inheritance::new(&structure_params),
        aq,
        reuse,
        reuse_last_frame: None,
        coded_blocks: Vec::new(),
        key_aq_qp: 0.0,
        prekey_quiet: f64::from(RateParams::from_overrides(&config.params).prekey_quiet),
        last_camera_motion: 0.0,
        ladder: layer_params.fixed_ladder(temporal_layers),
        // The base-layer cadence only on fixed structures; an adaptive rule
        // counts as adaptive even where an enhancement interval fixes the
        // structure (no base-layer cadence there).
        rate_control_ladder: layer_params
            .rate_control_ladder(temporal_layers, layer_params.chooses()),
        cadence: configured_cadence(&layer_cfg),
        last_key_index: 0,
        cadence_origin: 0,
        noise_map: NoiseMap::new(),
        noise_skipped_area: 0,
        last_quantizer: 0,
    };
    Ok((state, last_visible_recon))
}

fn build_step_resamplers(spatial: &SpatialConfig) -> (Vec<PictureResampler>, Vec<LumaUpscaler>) {
    let steps = usize::from(spatial.layers).saturating_sub(1);
    let mut down_resamplers = Vec::with_capacity(steps);
    let mut up_resamplers = Vec::with_capacity(steps);
    for step in 0..steps {
        let lower = spatial.layer_sizes[step];
        let upper = spatial.layer_sizes[step + 1];
        let exact_2x = (lower.0 * 2, lower.1 * 2) == upper;
        down_resamplers.push(if spatial.base_box_downscale && exact_2x {
            PictureResampler::box_downscale_2x(upper, lower)
        } else {
            PictureResampler::new(upper, lower)
        });
        up_resamplers.push(if spatial.proxy_bilinear && exact_2x {
            LumaUpscaler::bilinear_2x(lower, upper)
        } else {
            LumaUpscaler::lanczos(lower, upper)
        });
    }
    (down_resamplers, up_resamplers)
}

type SpatialLayerStates = (
    Box<[Option<LayerState>]>,
    [Option<Picture>; MAX_SPATIAL_LAYERS],
    LayerState,
);

fn build_spatial_layer_states<B: CodecBackend>(
    config: &EncoderConfig,
    backend: &B,
    spatial: &SpatialConfig,
    s0_reads_repeats: bool,
    flags: (bool, bool),
) -> Result<SpatialLayerStates, ConfigError> {
    let ref_params = RefParams::from_overrides(&config.params);
    let tier_plan = TierPlan::new_for_spatial(&config.params)
        .filter(|_| backend.supports_inter() && backend.supports_second_reference());
    let enh_temporal_layers = if spatial.enhancement_interval == 1 {
        spatial.temporal_layers
    } else {
        1
    };
    let mut pool_slots = spatial_pool_slots(spatial.layers, spatial.inter_layer);
    if tier_plan.is_some() {
        for sid in 0..spatial.layers {
            let tl = if sid == 0 {
                spatial.temporal_layers
            } else {
                enh_temporal_layers
            };
            if (tl == 1 || B::SECOND_REFERENCE_WITH_LAYERS)
                && let Some(hq_slot) = spatial_hq_slot(
                    spatial.layers,
                    spatial.temporal_layers,
                    spatial.inter_layer,
                    sid,
                )
            {
                pool_slots = pool_slots.max(hq_slot + 1);
            }
        }
    }

    let mut parked: Box<[Option<LayerState>]> = (0..MAX_SPATIAL_LAYERS)
        .map(|_| None)
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let mut visible_recon: [Option<Picture>; MAX_SPATIAL_LAYERS] = [None, None, None];
    let mut top_state = None;
    for sid in 0..spatial.layers {
        let s = usize::from(sid);
        let tl = if sid == 0 {
            spatial.temporal_layers
        } else {
            enh_temporal_layers
        };
        let second = if sid > 0 && spatial.inter_layer.active_on_inter_unit() {
            Some(SecondReference::new(0, &ref_params))
        } else if let Some(plan) = tier_plan.filter(|_| tl == 1 || B::SECOND_REFERENCE_WITH_LAYERS)
            && let Some(hq_slot) = spatial_hq_slot(
                spatial.layers,
                spatial.temporal_layers,
                spatial.inter_layer,
                sid,
            )
        {
            Some(SecondReference::new(hq_slot, &ref_params).with_plan(Some(plan)))
        } else {
            None
        };
        let (mut state, recon) = spatial_layer_state(
            config,
            backend,
            spatial.layer_sizes[s],
            pool_slots,
            tl,
            sid == 0 && s0_reads_repeats,
            second,
            flags,
        )?;
        if s > 0
            && spatial.enhancement_interval == 1
            && can_seed_cross_layer_hme(spatial.layer_sizes[s - 1], spatial.layer_sizes[s])
            && let Some(a) = state.analyzer.as_mut()
        {
            a.set_external_hme_seeded(true);
        }
        visible_recon[s] = Some(recon);
        if sid + 1 == spatial.layers {
            top_state = Some(state);
        } else {
            parked[s] = Some(state);
        }
    }
    Ok((
        parked,
        visible_recon,
        top_state.expect("at least 2 spatial layers"),
    ))
}

impl SpatialSession {
    pub(super) fn new<B: CodecBackend>(
        config: &EncoderConfig,
        backend: &B,
        spatial: SpatialConfig,
        flags: (bool, bool),
    ) -> Result<(Self, LayerState), ConfigError> {
        let adaptive = LayerParams::from_overrides(&config.params).chooses();
        let structure = SpatialStructure::with_layers(
            spatial.layers,
            spatial.temporal_layers,
            spatial.enhancement_interval,
            spatial.inter_layer,
            adaptive,
        );
        let (parked, visible_recon, top_state) = build_spatial_layer_states(
            config,
            backend,
            &spatial,
            structure.reads_repeats(),
            flags,
        )?;

        let (down_resamplers, up_resamplers) = build_step_resamplers(&spatial);
        let top_spatial_id = spatial.layers - 1;

        let session = Self {
            config: spatial,
            structure,
            parked,
            active_spatial_id: top_spatial_id,
            visible_recon,
            down_resamplers,
            up_resamplers,
            rate_config: None,
            output_spatial_id: 0,
            coding_inter_layer_step: None,
            step_ref_stats: [SpatialReferenceStats::default(); MAX_SPATIAL_LAYERS - 1],
        };
        Ok((session, top_state))
    }

    /// Layer `spatial_id`'s state, `active` being [`Encoder::layer`].
    pub(super) fn layer<'a>(&'a self, active: &'a LayerState, spatial_id: u8) -> &'a LayerState {
        if spatial_id == self.active_spatial_id {
            active
        } else {
            self.parked[usize::from(spatial_id)]
                .as_ref()
                .expect("inactive spatial layer is parked")
        }
    }

    /// Layer `spatial_id`'s state, mutably, `active` being [`Encoder::layer`].
    pub(super) fn layer_mut<'a>(
        &'a mut self,
        active: &'a mut LayerState,
        spatial_id: u8,
    ) -> &'a mut LayerState {
        if spatial_id == self.active_spatial_id {
            active
        } else {
            self.parked[usize::from(spatial_id)]
                .as_mut()
                .expect("inactive spatial layer is parked")
        }
    }

    /// Swap `spatial_id` whole into `active` ([`Encoder::layer`]), parking the
    /// previously active layer back into `self.parked`.
    fn activate(&mut self, active: &mut LayerState, spatial_id: u8) {
        if spatial_id != self.active_spatial_id {
            let next = self.parked[usize::from(spatial_id)]
                .take()
                .expect("target spatial layer is parked");
            let prev = std::mem::replace(active, next);
            self.parked[usize::from(self.active_spatial_id)] = Some(prev);
            self.active_spatial_id = spatial_id;
        }
    }

    /// What the session keeps beside the active layer: the parked layers'
    /// buffers, every layer's visible reconstruction, and the scratch of
    /// the source downscalers and of the proxy upscalers
    /// (`RetainedSamples`).
    pub(super) fn retained_samples(&self, stream: (usize, usize)) -> RetainedSamples {
        let mut kept = RetainedSamples::default();
        for layer in self.parked.iter().flatten() {
            kept += layer.retained_samples(stream);
        }
        let visible = self.visible_recon.iter().flatten();
        kept.other_reconstructions += visible.map(Picture::allocated_bytes).sum::<usize>();
        let upscalers = self.up_resamplers.iter();
        kept.other_reconstructions += upscalers.map(LumaUpscaler::scratch_bytes).sum::<usize>();
        let downscalers = self.down_resamplers.iter();
        kept.resampled_input += downscalers
            .map(PictureResampler::scratch_bytes)
            .sum::<usize>();
        kept
    }

    pub(super) fn output_reconstruction(&self) -> &Picture {
        self.layer_reconstruction(self.output_spatial_id)
            .expect("the output layer exists")
    }

    pub(super) fn layer_reconstruction(&self, spatial_id: u8) -> Option<&Picture> {
        if usize::from(spatial_id) >= usize::from(self.config.layers) {
            return None;
        }
        self.visible_recon[usize::from(spatial_id)].as_ref()
    }
}

impl<B: CodecBackend> Encoder<B> {
    /// Apply [`EnhancementIntra::Gated`] to an enhancement-layer inter
    /// frame's decision parameters.
    fn gate_enhancement_intra(
        &self,
        layer_plan: &SpatialLayerPlan,
        params: &mut crate::DecisionParams,
    ) {
        let Some(scfg) = self.spatial_config() else {
            return;
        };
        // The gate leans on the lower layer's prediction to stand in for
        // intra, so K-SVC gates only the pictures that have it. Independent
        // layers keep their original rule (every inter picture), which their
        // streams were tuned with.
        let has_gate_reference = match scfg.inter_layer {
            InterLayerMode::Off => !layer_plan.intra_only,
            _ => layer_plan.predicts_from_lower,
        };
        let apply_gate = scfg.enhancement_intra == EnhancementIntra::Gated
            && layer_plan.spatial_id > 0
            && has_gate_reference;
        if apply_gate {
            params.intra_test_dc = 0.0;
            // The layer's fixed floor, never the λ-relative gate.
            params.intra_gate_lambdas = 0.0;
            params.intra_gate_variance = params
                .intra_gate_variance
                .max(crate::DecisionParams::default().intra_gate_variance);
        }
    }

    /// Spatial scalability configuration when `spatial.layers > 1`, or `None`
    /// for single-layer streams.
    #[must_use]
    pub fn spatial_config(&self) -> Option<&SpatialConfig> {
        self.spatial.as_ref().map(|s| &s.config)
    }

    /// Visible reconstruction of `spatial_id` (`0..layers`) from the last
    /// temporal unit that coded that layer.
    #[must_use]
    pub fn layer_reconstruction(&self, spatial_id: u8) -> Option<&Picture> {
        self.spatial
            .as_ref()
            .and_then(|s| s.layer_reconstruction(spatial_id))
    }

    pub(super) fn observe_spatial_leaf_choice(
        &mut self,
        area: usize,
        mode: Option<(PredictionMode, ReferenceChoice)>,
    ) {
        let Some(spatial) = self.spatial.as_mut() else {
            return;
        };
        let Some(step) = spatial.coding_inter_layer_step else {
            return;
        };
        let stats = &mut spatial.step_ref_stats[step];
        let area = area as u64;
        match mode {
            None
            | Some((
                PredictionMode::Inter(_),
                ReferenceChoice::Primary | ReferenceChoice::PrimaryPair { .. },
            )) => {
                stats.temporal_blocks += 1;
                stats.temporal_area += area;
            }
            Some((
                PredictionMode::Inter(_),
                ReferenceChoice::Secondary | ReferenceChoice::Compound { .. },
            )) => {
                stats.inter_layer_blocks += 1;
                stats.inter_layer_area += area;
            }
            Some((PredictionMode::IntraDc, _)) => {
                stats.intra_blocks += 1;
                stats.intra_area += area;
            }
        }
    }

    /// Make `spatial_id` the active layer ([`Encoder::layer`]) and lend it
    /// its visible reconstruction buffer for the picture it codes next.
    fn activate_spatial_layer(&mut self, spatial_id: u8) -> Picture {
        let spatial = self.spatial.as_mut().expect("spatial mode");
        spatial.activate(&mut self.layer, spatial_id);
        spatial.visible_recon[usize::from(spatial_id)]
            .take()
            .expect("visible reconstructions are present between temporal units")
    }

    /// Give the active layer's visible reconstruction back to the session.
    fn store_visible_recon(&mut self, recon: Picture) {
        let spatial = self.spatial.as_mut().expect("spatial mode");
        spatial.visible_recon[usize::from(spatial.active_spatial_id)] = Some(recon);
    }

    /// Run `passes` (the active layer's analysis, then its coding) on the
    /// layer's picture, started once on the source buffers, as a single
    /// layer's frame is (`Encoder::encode_frame`): every pass reads it in
    /// place and shares the edge blocks and NV12 band built of it. The
    /// picture is the layer's own (a lower layer's resampled source), else
    /// the caller's `full_src` (the top layer); the layer's input is lent
    /// to the frame for the passes' duration.
    fn with_layer_frame<T>(
        &mut self,
        full_src: RawFrame<'_>,
        passes: impl FnOnce(&mut Self, &mut FrameSource<'_>) -> T,
    ) -> T {
        let own_input = self.layer.input.take();
        let frame = own_input.as_ref().map_or(full_src, RawFrame::from_picture);
        let mut buffers = std::mem::take(&mut self.source_buffers);
        let dsp = self.dsp;
        let deinterleave =
            move |uv: &PlaneView<'_>, u: &mut PlaneViewMut<'_>, v: &mut PlaneViewMut<'_>| {
                dsp.deinterleave_uv(uv, u, v);
            };
        let coded_size = (self.layer.coded_width, self.layer.coded_height);
        let edges = source_padding(&self.backend, coded_size);
        let done = passes(self, &mut buffers.frame(frame, edges, &deinterleave));
        self.source_buffers = buffers;
        self.layer.input = own_input;
        done
    }

    /// Encode one temporal unit from the caller's stream-size frame
    /// `full_src`, read in place for the duration of the call: the top
    /// layer analyses and codes it where it lies, and each lower layer
    /// codes its own smaller picture resampled from it.
    pub(super) fn encode_spatial_tu(
        &mut self,
        full_src: RawFrame<'_>,
        timestamp_us: Option<i64>,
    ) -> EncodedFrame {
        self.downscale_lower_sources(full_src);

        let tu_index = self
            .spatial
            .as_ref()
            .expect("spatial mode")
            .structure
            .next_tu_index();
        // The unit is dated once, coded or not: the key schedule counts it
        // (`key_clock.rs`), and a due key unit is never held or dropped.
        let time = self.timeline.next(timestamp_us);
        self.frame_time = time;
        // A plugged controller hears of the input before its hold decision.
        self.plugged_advance(time.interval);
        let scheduled_key = self.spatial_key_due();
        if self.spatial_hold_due(tu_index, scheduled_key, full_src) {
            return self.hold_spatial_tu(tu_index, time);
        }
        self.drain_plugged_queue();
        // The rate controller chooses the unit's structure, for every layer,
        // before the unit is planned and analysed.
        self.plan_spatial_structure(scheduled_key || tu_index == 0);
        let kept_layers = match self.plugged_unit_plan(scheduled_key) {
            SpatialUnitDrop::Unit => return self.drop_spatial_tu(tu_index, time),
            SpatialUnitDrop::KeepLayers(k) => k,
        };
        let on_schedule = self.periodic_key();
        let key_cause = if tu_index == 0 {
            KeyCause::First
        } else if on_schedule {
            KeyCause::Periodic
        } else {
            KeyCause::Requested
        };
        self.key_schedule_coded(scheduled_key, on_schedule);
        self.force_keyframe = false;
        // The unit is kept and coded from its input: it is the picture
        // shown (exact repeats only, `hold.rs` "Near repeats").
        if let Some(hold) = self.hold.as_mut() {
            hold.shown_coded(&self.dsp, full_src, None);
        }

        let s0_recon_buf = self.activate_spatial_layer(0);
        // `S0`'s picture is started once for its analysis and its coding.
        let (mut tu_plan, mut prev_layer_hme, s0_coded) =
            self.with_layer_frame(full_src, |encoder, frame| {
                let (s0_analyzer, mut tu_plan) =
                    encoder.analyze_and_commit_s0(frame, scheduled_key, kept_layers);
                encoder.begin_plugged_unit(&tu_plan, Some(key_cause));
                let hme = tu_plan.upper[0].as_ref().and_then(|s1| {
                    let scfg = &encoder.spatial.as_ref().expect("spatial mode").config;
                    next_layer_hme_seed(
                        s0_analyzer.as_ref().and_then(Analyzer::analysis),
                        scfg.base_size,
                        tu_plan.base.references.reference.distance,
                        scfg.layer_sizes[1],
                        tu_plan.key_unit,
                        s1,
                    )
                });
                let coded = encoder.encode_s0_layer(&mut tu_plan, s0_analyzer, s0_recon_buf, frame);
                (tu_plan, hme, coded)
            });
        let (mut data, mut out_quantizer, s0_meta) = s0_coded;
        let mut layers = vec![s0_meta];
        let mut output_spatial_id = 0u8;
        for s in 0..tu_plan.upper.len() {
            let next_upper = tu_plan.upper.get(s + 1).copied().flatten();
            let Some(plan) = tu_plan.upper[s].as_mut() else {
                break;
            };
            let sid = plan.spatial_id;
            let (bytes, quantizer, meta, next_hme) = self.encode_upper_layer(
                tu_plan.key_unit,
                plan,
                next_upper.as_ref(),
                prev_layer_hme.as_ref(),
                full_src,
                data.len(),
            );
            prev_layer_hme = next_hme;
            data.extend_from_slice(&bytes);
            layers.push(meta);
            out_quantizer = quantizer;
            output_spatial_id = sid;
        }
        self.finish_spatial_tu(
            &tu_plan,
            data,
            layers,
            out_quantizer,
            output_spatial_id,
            time,
        )
    }

    fn finish_spatial_tu(
        &mut self,
        tu_plan: &TemporalUnitPlan,
        mut data: Vec<u8>,
        layers: Vec<LayerFrameMetadata>,
        out_quantizer: u32,
        output_spatial_id: u8,
        time: FrameTime,
    ) -> EncodedFrame {
        let layer_lengths: Vec<usize> = layers.iter().map(|l| l.byte_len).collect();
        let payload_bytes = data.len();
        self.backend.finish_spatial_tu(&mut data, &layer_lengths);
        // The container bits charged with the last picture were the
        // packer's own.
        debug_assert!(
            self.plugged_container_bytes()
                .is_none_or(|bytes| bytes == data.len() - payload_bytes),
            "the container bits charged differ from the packed unit's"
        );
        let tu_refs = union_tu_references(&layers);
        let out_temporal_layer = layers
            .iter()
            .map(|l| l.temporal_layer)
            .max()
            .unwrap_or(tu_plan.base.temporal_id);
        let tu_bits = bit_count(&data);
        if self.hold.is_some() {
            // The refinement test (`hold.rs`) of the whole unit: its bits
            // against the controller's view of the output layer (nothing
            // to refine against at fixed QP).
            let (budget, level) = self
                .plugged_unit_hold_reading(output_spatial_id)
                .unwrap_or((0.0, None));
            if let Some(hold) = self.hold.as_mut() {
                hold.coded(tu_bits as f64 / budget.max(1.), level);
            }
        }
        let spatial = self.spatial.as_mut().expect("spatial mode");
        spatial.output_spatial_id = output_spatial_id;
        EncodedFrame {
            data,
            metadata: FrameMetadata {
                index: tu_plan.tu_index,
                frame_type: if tu_plan.key_unit {
                    FrameType::Key
                } else {
                    FrameType::Inter
                },
                temporal_layer: out_temporal_layer,
                timestamp_us: time.timestamp_us,
                dropped: false,
                held: false,
                repeat: false,
                quantizer: out_quantizer,
                references: tu_refs,
                rate_misprediction: None,
                context_saved: false,
            },
            layers,
        }
    }
}

/// External `picture_index` dependencies of a temporal unit as a whole
/// (excluding intra-TU `S1 -> S0` and `S2 -> S1` dependencies so single-unit
/// callers see earlier TUs' picture indices).
fn union_tu_references(layers: &[LayerFrameMetadata]) -> ReferencedFrames {
    let mut local = [None; MAX_SPATIAL_LAYERS];
    for (dst, l) in local.iter_mut().zip(layers.iter()) {
        *dst = Some(l.picture_index);
    }
    let mut deps = [None; 2];
    let mut n = 0;
    for layer in layers {
        for dep in layer.references.iter() {
            if !local.contains(&Some(dep)) && !deps[..n].contains(&Some(dep)) && n < 2 {
                deps[n] = Some(dep);
                n += 1;
            }
        }
    }
    ReferencedFrames::from_pair(deps[0], deps[1])
}

/// The picture a lower layer's source is resampled into: the layer's own,
/// at its smaller size (a new picture, not a copy of the caller's frame).
fn lower_source_mut(layer: &mut LayerState) -> &mut Picture {
    layer
        .input
        .as_mut()
        .expect("a lower layer owns its source picture")
}

/// The only layer step whose lower layer's motion seeds the upper layer's HME
/// (`next_layer_hme_seed`): an exact 2:1 step, where a lower layer's 32x32
/// cell covers the same area as an upper layer's 64x64 superblock.
const HME_SEED_STEP: u8 = 2;
/// log2 of the side of the lower layer's blocks whose vectors seed the
/// upper layer's superblocks: half a superblock.
const SEED_FIELD_LOG2: u8 = 5;

/// Whether `lower_size -> upper_size` is an exact 2:1 spatial step whose lower
/// layer covers at least a full `HME_BLOCK` (`SB` luma samples) vertically and
/// two `32x32` cells (`2 * SB`) horizontally without matching quarter-level
/// border padding (`nc_analysis::motion::hme`).
fn can_seed_cross_layer_hme(lower_size: (usize, usize), upper_size: (usize, usize)) -> bool {
    let sb = nc_analysis::motion::SB;
    let step = usize::from(HME_SEED_STEP);
    upper_size == (lower_size.0 * step, lower_size.1 * step)
        && lower_size.0 >= 2 * sb
        && lower_size.1 >= sb
}

/// Scale `S_{k-1}`'s 32x32 motion vectors by 2 to seed `S_k`'s 64x64 SB HME
/// window centres when `S_k` runs motion search across an exact 2:1 spatial
/// step at the same temporal reference distance.
fn next_layer_hme_seed(
    lower_analysis: Option<&nc_analysis::FrameAnalysis>,
    lower_size: (usize, usize),
    lower_dist: u32,
    upper_size: (usize, usize),
    key_unit: bool,
    upper_plan: &SpatialLayerPlan,
) -> Option<Grid<Mv>> {
    let upper_reset = key_unit || upper_plan.enhancement_repair;
    if !upper_plan.uses_temporal_motion(upper_reset)
        || !can_seed_cross_layer_hme(lower_size, upper_size)
        || upper_plan.analysis_distance(upper_reset) != lower_dist
    {
        return None;
    }
    // The 32x32 field (as `TemporalSeeds`' `field_32x32`).
    // Residual: the lower layer's 32x32 vectors, as search seeds.
    let limit = nc_analysis::motion::HME_LIMIT * nc_analysis::motion::HME_SCALE;
    let step = i16::from(HME_SEED_STEP);
    lower_analysis?
        .residual()
        .map_vectors(SEED_FIELD_LOG2, |mv| mv.scaled(step).clamped(limit))
}
