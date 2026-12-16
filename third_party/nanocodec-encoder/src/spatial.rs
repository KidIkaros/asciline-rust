//! Spatial scalability (`spatial.*`): scheduling, reference-slot allocation
//! and operating-point descriptors for two- and three-layer spatial SVC
//! streams (`spatial_id = 0..layers`, `AV1 §5.3.3`, `§5.5.1`, `§6.4.1`,
//! `§7.11.3.3`, `§7.18`, `§7.20`). Their rate split across layers is legacy
//! rate control's (`rate_control/default_controller/spatial.rs`).
//!
//! # Reference-Slot Map (AV1's 8 slots, AV1 §7.20)
//!
//! AV1 provides 8 reference frame slots (`0..8`, `AV1 §7.20`). Slots are
//! partitioned with named constants so every lower spatial operating point
//! (`S0` alone, or `S0 + S1`) is strictly reference-closed and never depends
//! on a higher spatial layer (`libaom` `examples/svc_encoder_rtc.cc`,
//! `set_layer_pattern` modes `6` = `L3T1`, `8` = `L3T2`, `9` = `L3T3`,
//! `10` = `L3T3` K-SVC):
//!
//! - Slots `0..=1` ([`BASE_TEMPORAL_SLOTS`], `layer_temporal_slots(0)`):
//!   `S0` temporal hierarchy (slot `0` for `T0` in `T1`/`T2`/`T3`; slot `1`
//!   for `T1` in `T3`).
//! - Slots `2..=3` ([`ENHANCEMENT_TEMPORAL_SLOTS`], `layer_temporal_slots(1)`):
//!   `S1` temporal hierarchy (slot `2` for `T0`; slot `3` for `T1` in `T3`).
//! - Slots `4..=5` ([`TOP_ENHANCEMENT_TEMPORAL_SLOTS`], `layer_temporal_slots(2)`):
//!   in 3-layer mode (`L3T1`/`L3T2`/`L3T3`), `S2`'s temporal hierarchy (slot
//!   `4` for `T0`; slot `5` for `T1` in `L3T3`).
//! - Disposable (`T2`) inter-layer scratch slots ([`inter_layer_scratch_slot`]):
//!   on non-reference `T2` temporal units (`T3` hierarchies) with full SVC
//!   (`spatial.inter_layer = 1`, [`InterLayerMode::On`]), a disposable
//!   lower-layer picture refreshes its dedicated scratch slot so the layer
//!   immediately above can predict from the same instant's lower picture
//!   without overwriting `T0`/`T1` temporal slots:
//!   - In 2-layer full SVC (`num_layers = 2`): `S0 -> S1` uses slot `4`
//!     ([`INTER_LAYER_SCRATCH_SLOT`]); slots `5..=7` stay unused (`SPATIAL_POOL_SLOTS = 5`).
//!   - In 3-layer full SVC (`num_layers = 3`): `S0 -> S1` uses slot `6`
//!     (`inter_layer_scratch_slot(3, 0)`), `S1 -> S2` uses slot `7`
//!     (`inter_layer_scratch_slot(3, 1)`), and `S2` refreshes `SlotMask::NONE`,
//!     filling all 8 DPB slots (`spatial_pool_slots(3, InterLayerMode::On) = 8`)
//!     with zero cross-layer collisions across `L3T1`, `L3T2`, and `L3T3`.
//!   - In K-SVC (`spatial.inter_layer = 2`, [`InterLayerMode::KeyOnly`],
//!     `L2T*_KEY` / `L3T*_KEY`) and independent layers ([`InterLayerMode::Off`]),
//!     non-key temporal units never cross spatial layers, so disposable `T2`
//!     pictures never refresh scratch slots: 2-layer K-SVC uses only `4` slots
//!     (`0..=3`, leaving slots `4..=7` free) and 3-layer K-SVC only `6`
//!     (`0..=5`, leaving `6..=7` free). The freed slots shrink each layer's
//!     `ReferencePool` and `Analyzer` allocations (`4`/`6` vs `5`/`8`) and are
//!     the `AV1 §7.20` / `VP9 §6.2` headroom a per-layer second temporal or
//!     long-term reference would use (as `libaom` `svc_encoder_rtc` `-lm 10`
//!     and `libvpx` `INTER_LAYER_PRED_OFF_NONKEY` use `GOLDEN`/`ALTREF`); no
//!     such reference is coded yet.
//! - Why `S2` predicts from `S1` + earlier `S2` (and not directly from `S0`):
//!   matching `libaom` `svc_encoder_rtc.cc` modes `6`/`8`/`9`, `S1` already
//!   reconstructs both upscaled `S0` content and `360p` mid-frequency detail,
//!   so a `2:1` upscale from `S1` dominates a `4:1` upscale from `S0` while
//!   keeping `S2` in the fast two-reference (`LAST_FRAME`, `LAST2_FRAME`)
//!   signalling path.
//! - Long-term references (`ltr.interval > 0`), intra refresh
//!   (`refresh.period > 0`), temporal second reference (`refs.second = 1`),
//!   adaptive coded resolution (`resolution.adaptive = 1`), and decimated
//!   `enhancement_interval > 1` on 3 spatial layers are rejected cleanly with
//!   [`ConfigError`].
//!
//! # Key Temporal Units and Display Semantics
//!
//! On a key temporal unit (`tu_index == 0`, periodic `intra_period`, scene
//! cut, or [`crate::Encoder::request_keyframe`]):
//!
//! - `S0` is a standard `KEY_FRAME` (`frame_type = 0`, refreshing all 8 slots
//!   with `S0`, `AV1 §5.9.2` / `§7.20`).
//! - When `spatial.inter_layer = 1`, `S1` is an `INTER_FRAME` (`frame_type = 1`)
//!   predicting solely from the same temporal unit's `S0` picture upscaled via
//!   `AV1 §7.11.3.3` and refreshing [`ENHANCEMENT_TEMPORAL_SLOTS`]; in 3-layer
//!   mode, `S2` is an `INTER_FRAME` predicting solely from the same temporal
//!   unit's reconstructed `S1` picture upscaled via `AV1 §7.11.3.3` and
//!   refreshing [`TOP_ENHANCEMENT_TEMPORAL_SLOTS`]. Any receiver at any of the
//!   up to 9 operating points can therefore join cleanly at any key TU.
//! - When `spatial.inter_layer = 0`, `S1` and `S2` are `INTRA_ONLY_FRAME`s
//!   (`frame_type = 2`, `AV1 §5.9.2` / `§6.8.2`) refreshing only their own
//!   temporal slots (`2..=3` for `S1`, `4..=5` for `S2`).
//!
//! Every coded spatial layer picture carries `show_frame = 1`: per `AV1 §7.5`
//! ("Ordering of OBUs") and `§7.18` ("Choosing an operating point"), a decoder
//! targeting operating point `op` drops pictures outside `operating_point_idc`
//! (`AV1 §6.4.1`) and outputs the highest spatial layer kept in each temporal
//! unit.

use crate::backend::FrameType;
use crate::config::{ConfigError, EncoderConfig};
use crate::feedback::ReferencedFrames;
use crate::layer::LayerPosition;
use crate::params::{LtrParams, RefreshParams, ResolutionParams, SpatialParams};
use crate::second_reference::second_reference_enabled;
use crate::structure::{ContextLink, FrameReferences, MAX_TEMPORAL_LAYERS, TemporalStructure};
use nc_analysis::link::{MAX_REFERENCE_SLOTS, ReferenceLink, SlotMask};
use slots::{first_slot, shift_mask, shift_references};
use std::collections::VecDeque;

mod layer_frame;
mod operating_points;
mod slots;
pub use layer_frame::SpatialLayerFrame;
pub use operating_points::{
    OperatingPointSpec, ScalabilityMode, base_layer_size, build_operating_points,
    build_three_layer_operating_points, decimated_enhancement_temporal_id, three_layer_sizes,
};
pub use slots::{
    BASE_SLOT_OFFSET, BASE_TEMPORAL_SLOTS, ENHANCEMENT_TEMPORAL_SLOTS, INTER_LAYER_SCRATCH_MASK,
    INTER_LAYER_SCRATCH_SLOT, SPATIAL_POOL_SLOTS, TOP_ENHANCEMENT_TEMPORAL_SLOTS,
    inter_layer_scratch_slot, layer_slot_offset, layer_temporal_slots, spatial_hq_slot,
    spatial_pool_slots,
};

/// Maximum spatial layers supported by the shared engine (`S0`, `S1`, `S2`).
pub const MAX_SPATIAL_LAYERS: usize = 3;
/// Temporal DPB slots reserved per spatial layer (`T0` and `T1`).
pub const SLOTS_PER_SPATIAL_LAYER: usize = 2;

/// Minimum allowed `spatial.base_rate_share`.
const MIN_BASE_RATE_SHARE: f64 = 0.1;

/// Maximum allowed `spatial.base_rate_share`.
const MAX_BASE_RATE_SHARE: f64 = 0.8;

/// Minimum allowed `spatial.s0_rate_share` in 3-layer mode.
const MIN_S0_RATE_SHARE: f64 = 0.05;

/// Maximum allowed `spatial.s0_rate_share` in 3-layer mode.
const MAX_S0_RATE_SHARE: f64 = 0.60;

/// Minimum allowed `spatial.s1_rate_share` in 3-layer mode.
const MIN_S1_RATE_SHARE: f64 = 0.10;

/// Maximum allowed `spatial.s1_rate_share` in 3-layer mode.
const MAX_S1_RATE_SHARE: f64 = 0.70;

/// Maximum combined `s0_rate_share + s1_rate_share` so `S2` retains at least `10%`.
const MAX_LOWER_RATE_SHARE_SUM: f64 = 0.90;

/// Inter-layer prediction mode (`spatial.inter_layer`, `AV1 §7.11.3.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterLayerMode {
    /// Independent spatial layers (`spatial.inter_layer = 0`): no inter-layer
    /// prediction on any temporal unit (`S1`/`S2` start with `INTRA_ONLY_FRAME`).
    Off,
    /// Full spatial SVC (`spatial.inter_layer = 1`): enhancement layers predict
    /// from the immediately-lower layer on both key and non-key temporal units.
    On,
    /// K-SVC (`spatial.inter_layer = 2`, `L*T*_KEY`): enhancement layers predict
    /// from the immediately-lower layer on key temporal units only, and from
    /// their own temporal slots only on all non-key temporal units.
    KeyOnly,
}

impl InterLayerMode {
    /// Decode `spatial.inter_layer` (`< 0.5` = [`Self::Off`], `< 1.5` = [`Self::On`],
    /// `>= 1.5` = [`Self::KeyOnly`]).
    #[must_use]
    pub fn from_param(value: f32) -> Self {
        if value < 0.5 {
            Self::Off
        } else if value < 1.5 {
            Self::On
        } else {
            Self::KeyOnly
        }
    }

    /// The `spatial.inter_layer` value that selects this mode.
    #[must_use]
    pub const fn param_value(self) -> f32 {
        match self {
            Self::Off => 0.0,
            Self::On => 1.0,
            Self::KeyOnly => 2.0,
        }
    }

    /// Whether enhancement layers predict from the immediately-lower layer on key TUs.
    #[must_use]
    pub const fn active_on_key_unit(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Whether enhancement layers predict from the immediately-lower layer on non-key TUs.
    #[must_use]
    pub const fn active_on_inter_unit(self) -> bool {
        matches!(self, Self::On)
    }

    /// Whether an enhancement picture of a key (`key_unit`) or non-key unit
    /// predicts from the layer immediately below it: the one rule every
    /// reference, repair and rate decision of a mode follows.
    #[must_use]
    pub const fn active_in_unit(self, key_unit: bool) -> bool {
        if key_unit {
            self.active_on_key_unit()
        } else {
            self.active_on_inter_unit()
        }
    }
}

/// Maximum allowed `spatial.enhancement_interval` (`1..=30` TUs).
const MAX_ENHANCEMENT_INTERVAL: f32 = 30.0;

/// Maximum reference downscale (`RefWidth <= 2 * FrameWidth`, `AV1 §7.11.3.3`).
const AV1_MAX_REF_DOWNSCALE: usize = 2;
/// Maximum reference upscale (`FrameWidth <= 16 * RefWidth`, `AV1 §7.11.3.3`).
const AV1_MAX_REF_UPSCALE: usize = 16;

/// The intra search of enhancement-layer (`S1` / `S2`) inter frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnhancementIntra {
    /// The frame's own decision parameters.
    AsFrame,
    /// No DC intra test, and intra gated by at least the engine's default
    /// variance (`spatial.enhancement_intra_gate`): the upscaled lower
    /// picture already predicts the low frequencies an intra block adds.
    Gated,
}

/// Validated spatial scalability configuration (`spatial.layers == 2` or `3`).
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialConfig {
    /// Number of spatial layers (`2` or `3`).
    pub layers: u8,
    /// Visible dimensions `(width, height)` per spatial layer (`0..layers`).
    pub layer_sizes: Vec<(usize, usize)>,
    /// Nominal CBR bitrate share per spatial layer (`0..layers`, summing to
    /// `1.0`): every lower layer's share is a cap, the top layer takes the
    /// rest (`spatial.base_rate_share` in two-layer mode,
    /// `spatial.s0_rate_share` / `spatial.s1_rate_share` in three-layer mode).
    /// The one place the configured split is resolved: the rate controllers,
    /// the combined buffer and the level signalling all read it.
    pub layer_rate_shares: Vec<f64>,
    /// Visible dimensions `(width, height)` of the lowest spatial layer (`spatial_id = 0`).
    pub base_size: (usize, usize),
    /// Visible dimensions `(width, height)` of the highest spatial layer (`spatial_id = layers - 1`).
    pub full_size: (usize, usize),
    /// Inter-layer prediction mode (`Off`, `On`, or `KeyOnly`).
    pub inter_layer: InterLayerMode,
    /// `S1` is coded in every `enhancement_interval`-th temporal unit (`1..=30`, 2-layer only).
    pub enhancement_interval: u32,
    /// Whether exact `2:1` inter-layer steps use a bilinear `[1 3]/4` search proxy
    /// (`spatial.proxy_bilinear`) instead of Lanczos-3.
    pub proxy_bilinear: bool,
    /// Whether exact `2:1` source downscales use the `2x2` box mean
    /// (`spatial.base_box_downscale`) instead of Lanczos-3.
    pub base_box_downscale: bool,
    /// The intra search of enhancement-layer inter frames
    /// (`spatial.enhancement_intra_gate`).
    pub enhancement_intra: EnhancementIntra,
    /// Temporal layer count (`1..=3`).
    pub temporal_layers: u8,
    /// Operating points ordered from highest quality (`0`) to lowest (`AV1 §5.5.1`).
    pub operating_points: Vec<OperatingPointSpec>,
}

impl SpatialConfig {
    /// Parse and validate `spatial.*` from `config`; returns `Ok(None)` when
    /// `spatial.layers == 1` so single-layer streams take their untouched path.
    ///
    /// # Errors
    ///
    /// Rejects unsupported codecs, incompatible engine tools (`ltr.interval`,
    /// `refresh.period`, `refs.second`, `resolution.adaptive`), or dimensions
    /// outside AV1's reference-scaling limits.
    pub fn from_encoder_config(
        config: &EncoderConfig,
        supports_spatial_layers: bool,
    ) -> Result<Option<Self>, ConfigError> {
        let max_layers = if supports_spatial_layers {
            MAX_SPATIAL_LAYERS as u8
        } else {
            1
        };
        Self::from_encoder_config_max(config, max_layers)
    }

    /// Parse and validate `spatial.*` against a backend supporting up to
    /// `max_spatial_layers` (`1`, `2` for VP9, `3` for AV1).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] on unsupported layer counts, incompatible engine
    /// tools, invalid rate-share caps, or step ratios outside `AV1 §7.11.3.3`.
    pub fn from_encoder_config_max(
        config: &EncoderConfig,
        max_spatial_layers: u8,
    ) -> Result<Option<Self>, ConfigError> {
        let params = SpatialParams::from_overrides(&config.params);
        let layers = params.layers.round() as u8;
        if layers <= 1 {
            return Ok(None);
        }
        let enhancement_interval = params
            .enhancement_interval
            .round()
            .clamp(1.0, MAX_ENHANCEMENT_INTERVAL) as u32;
        validate_spatial_compatible_tools(
            config,
            layers,
            max_spatial_layers,
            enhancement_interval,
        )?;
        let full_size = (config.width, config.height);
        let inter_layer = InterLayerMode::from_param(params.inter_layer);
        let (layer_sizes, layer_rate_shares, operating_points) = if layers == 2 {
            let base_size = base_layer_size(full_size, params.base_scale)?;
            let raw_base = if inter_layer == InterLayerMode::KeyOnly {
                params.key_base_rate_share
            } else {
                params.base_rate_share
            };
            let s0_share = f64::from(raw_base).clamp(MIN_BASE_RATE_SHARE, MAX_BASE_RATE_SHARE);
            let ops = build_operating_points(
                base_size,
                full_size,
                config.frame_rate,
                config.temporal_layers,
                enhancement_interval,
                inter_layer.active_on_inter_unit(),
            );
            (
                vec![base_size, full_size],
                vec![s0_share, (1.0 - s0_share).max(0.0)],
                ops,
            )
        } else {
            let sizes = three_layer_sizes(full_size, params.s0_scale, params.s1_scale)?;
            let (raw_s0, raw_s1) = if inter_layer == InterLayerMode::KeyOnly {
                (params.key_s0_rate_share, params.key_s1_rate_share)
            } else {
                (params.s0_rate_share, params.s1_rate_share)
            };
            let s0_share = f64::from(raw_s0).clamp(MIN_S0_RATE_SHARE, MAX_S0_RATE_SHARE);
            let s1_share = f64::from(raw_s1).clamp(MIN_S1_RATE_SHARE, MAX_S1_RATE_SHARE);
            if s0_share + s1_share > MAX_LOWER_RATE_SHARE_SUM {
                return Err(ConfigError::SpatialScalability(
                    "s0_rate_share + s1_rate_share must not exceed 0.90 (leave >= 10% for S2)",
                ));
            }
            let s2_share = 1.0 - s0_share - s1_share;
            let ops = build_three_layer_operating_points(
                sizes,
                config.frame_rate,
                config.temporal_layers,
            );
            (sizes.to_vec(), vec![s0_share, s1_share, s2_share], ops)
        };
        let base_size = layer_sizes[0];
        let any_exact_2x = layer_sizes
            .windows(2)
            .any(|pair| (pair[0].0 * 2, pair[0].1 * 2) == pair[1]);
        Ok(Some(Self {
            layers,
            layer_sizes,
            layer_rate_shares,
            base_size,
            full_size,
            inter_layer,
            enhancement_interval,
            proxy_bilinear: params.proxy_bilinear >= 0.5 && any_exact_2x,
            base_box_downscale: params.base_box_downscale >= 0.5 && any_exact_2x,
            enhancement_intra: if params.enhancement_intra_gate >= 0.5 {
                EnhancementIntra::Gated
            } else {
                EnhancementIntra::AsFrame
            },
            temporal_layers: config.temporal_layers,
            operating_points,
        }))
    }
}

fn validate_spatial_compatible_tools(
    config: &EncoderConfig,
    layers: u8,
    max_spatial_layers: u8,
    enhancement_interval: u32,
) -> Result<(), ConfigError> {
    if max_spatial_layers <= 1 {
        return Err(ConfigError::SpatialScalability(
            "not supported by this codec yet",
        ));
    }
    if layers > MAX_SPATIAL_LAYERS as u8 {
        return Err(ConfigError::SpatialScalability(
            "at most 3 spatial layers are supported",
        ));
    }
    if layers > max_spatial_layers {
        return Err(ConfigError::SpatialScalability(
            "this codec supports at most 2 spatial layers",
        ));
    }
    if !(1..=MAX_TEMPORAL_LAYERS).contains(&config.temporal_layers) {
        return Err(ConfigError::TemporalLayers(config.temporal_layers));
    }
    if LtrParams::from_overrides(&config.params).interval.round() as u32 > 0 {
        return Err(ConfigError::LongTermReference(
            "not supported with spatial layers",
        ));
    }
    if RefreshParams::from_overrides(&config.params).period > 0.0 {
        return Err(ConfigError::IntraRefresh(
            "not supported with spatial layers",
        ));
    }
    if second_reference_enabled(&config.params) {
        return Err(ConfigError::SecondReference(
            "not supported with spatial layers (inter-layer prediction uses the second reference)",
        ));
    }
    if ResolutionParams::from_overrides(&config.params).adaptive >= 0.5 {
        return Err(ConfigError::SpatialScalability(
            "not supported with adaptive coded resolution (resolution.adaptive)",
        ));
    }
    if layers == 3 && enhancement_interval > 1 {
        return Err(ConfigError::SpatialScalability(
            "decimated enhancement_interval > 1 is only supported with 2 spatial layers",
        ));
    }
    Ok(())
}

/// Planned coding metadata for one spatial layer within a temporal unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialLayerPlan {
    /// Spatial layer (`0` = base, `1` = first enhancement, `2` = top enhancement).
    pub spatial_id: u8,
    /// `temporal_id` carried in `obu_extension_header()` (`AV1 §5.3.3`).
    pub temporal_id: u8,
    /// Monotone index among coded layer pictures across the whole stream.
    pub picture_index: u64,
    /// Layer-local coded picture index (`0, 1, 2, ...` within this spatial layer).
    pub layer_frame_index: u64,
    /// Engine frame type (`Key` for `S0` keys and `S1`/`S2` `IntraOnly`; `Inter` otherwise).
    pub frame_type: FrameType,
    /// True when `frame_type == Key` represents an AV1 `INTRA_ONLY_FRAME`
    /// (`frame_type = 2`, refreshing only `references.refresh`, `AV1 §5.9.2`).
    pub intra_only: bool,
    /// True when this enhancement picture (`spatial_id >= 1`) resets its own
    /// temporal reference chain on a non-key repair temporal unit.
    pub enhancement_repair: bool,
    /// True when this enhancement picture predicts from the same unit's
    /// picture of the layer below ([`InterLayerMode::active_in_unit`]; never
    /// on `S0` or an `INTRA_ONLY_FRAME`). A relay must forward that lower
    /// picture to this layer's receivers in this unit, and only then.
    pub predicts_from_lower: bool,
    /// Reference slot links and refresh mask in the 8-slot DPB (`0..8`).
    pub references: FrameReferences,
    /// Earlier coded `picture_index` values this picture predicts from.
    pub referenced_pictures: ReferencedFrames,
}

impl SpatialLayerPlan {
    /// Whether the analysis measures motion against this layer's own
    /// previous picture (`reset`: a key unit, or this layer's repair unit).
    /// An intra-only picture, or a reset picture coded from the layer below,
    /// would discard that motion, so it is not searched.
    #[must_use]
    pub fn uses_temporal_motion(&self, reset: bool) -> bool {
        !(self.intra_only || (reset && self.predicts_from_lower))
    }

    /// Distance (in this layer's pictures) of the reference the analysis
    /// measures motion against: a reset picture analyses against its own
    /// previous picture (stillness runs carry across starved keys).
    #[must_use]
    pub fn analysis_distance(&self, reset: bool) -> u32 {
        if reset {
            1
        } else {
            self.references.reference.distance
        }
    }
}

/// Planned coding schedule for one multi-layer temporal unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalUnitPlan {
    /// Capture-order index among coded temporal units.
    pub tu_index: u64,
    /// Whether this temporal unit starts a random-access GOP (`SequenceHeader` + `S0` key).
    pub key_unit: bool,
    /// Lowest spatial layer (`1` or `2`) repaired on this non-key TU, if any.
    pub repair_from_layer: Option<u8>,
    /// Base spatial layer (`spatial_id = 0`), always present in a coded TU.
    pub base: SpatialLayerPlan,
    /// Enhancement layers `spatial_id = 1..layers` (index `spatial_id - 1`),
    /// each present when scheduled and not dropped.
    pub upper: [Option<SpatialLayerPlan>; MAX_SPATIAL_LAYERS - 1],
}

impl TemporalUnitPlan {
    /// The plan of `spatial_id`, if that layer is coded in this unit.
    #[must_use]
    pub fn layer(&self, spatial_id: u8) -> Option<&SpatialLayerPlan> {
        match spatial_id {
            0 => Some(&self.base),
            s => self.upper.get(usize::from(s) - 1)?.as_ref(),
        }
    }

    /// Iterate over all coded layer plans in ascending `spatial_id` order.
    pub fn layer_plans(&self) -> impl Iterator<Item = &SpatialLayerPlan> {
        std::iter::once(&self.base).chain(self.upper.iter().flatten())
    }
}

/// Recent non-reference picture or TU indices remembered for loss-repair filtering.
const NON_REFERENCE_MEMORY: usize = 256;

/// Stateful scheduler and slot tracker for two- and three-layer spatial SVC,
/// testable in isolation without a codec backend.
#[derive(Debug, Clone)]
pub struct SpatialStructure {
    num_layers: u8,
    temporal: [TemporalStructure; MAX_SPATIAL_LAYERS],
    temporal_layers: u8,
    enhancement_interval: u32,
    inter_layer: InterLayerMode,
    s1_min_temporal_id: u8,
    tu_index: u64,
    last_key_tu: u64,
    next_picture_index: u64,
    coded_counts: [u64; MAX_SPATIAL_LAYERS],
    slot_picture: [Option<u64>; MAX_REFERENCE_SLOTS],
    layer_repaired_from_tu: [u64; MAX_SPATIAL_LAYERS],
    layer_non_reference_tus: [VecDeque<u64>; MAX_SPATIAL_LAYERS],
    repair_layers: [bool; MAX_SPATIAL_LAYERS - 1],
}

impl SpatialStructure {
    /// Create an `N`-layer (`2` or `3`) spatial scheduler.
    #[must_use]
    pub fn with_layers(
        num_layers: u8,
        temporal_layers: u8,
        enhancement_interval: u32,
        inter_layer: InterLayerMode,
        adaptive: bool,
    ) -> Self {
        let num_layers = num_layers.clamp(2, MAX_SPATIAL_LAYERS as u8);
        let interval = if num_layers == 2 {
            enhancement_interval.max(1)
        } else {
            1
        };
        let enh_temporal_layers = if interval == 1 { temporal_layers } else { 1 };
        let make_ts = |tl: u8| {
            if adaptive && interval == 1 && tl > 1 {
                TemporalStructure::adaptive(tl)
            } else {
                TemporalStructure::new(tl)
            }
        };
        Self {
            num_layers,
            temporal: [
                make_ts(temporal_layers),
                make_ts(enh_temporal_layers),
                make_ts(enh_temporal_layers),
            ],
            temporal_layers,
            enhancement_interval: interval,
            inter_layer,
            s1_min_temporal_id: decimated_enhancement_temporal_id(
                temporal_layers,
                interval,
                inter_layer.active_on_inter_unit(),
            ),
            tu_index: 0,
            last_key_tu: 0,
            next_picture_index: 0,
            coded_counts: [0; MAX_SPATIAL_LAYERS],
            slot_picture: [None; MAX_REFERENCE_SLOTS],
            layer_repaired_from_tu: [0; MAX_SPATIAL_LAYERS],
            layer_non_reference_tus: std::array::from_fn(|_| {
                VecDeque::with_capacity(NON_REFERENCE_MEMORY)
            }),
            repair_layers: [false; MAX_SPATIAL_LAYERS - 1],
        }
    }

    /// Configured spatial layer count (`2` or `3`).
    #[must_use]
    pub const fn num_layers(&self) -> u8 {
        self.num_layers
    }

    /// Configured temporal layer count on the base layer (`1..=3`).
    #[must_use]
    pub const fn temporal_layers(&self) -> u8 {
        self.temporal_layers
    }

    /// Capture-order index of the most recent key temporal unit.
    #[must_use]
    pub const fn last_key_tu(&self) -> u64 {
        self.last_key_tu
    }

    /// The base layer's temporal structure: the one a spatial stream's rate
    /// controller chooses for (`plugged_structure.rs`).
    #[must_use]
    pub fn base(&self) -> &TemporalStructure {
        &self.temporal[0]
    }

    /// Whether the next unit restarts the layered schedule to repair an
    /// enhancement layer (`next_temporal_unit_layers`).
    #[must_use]
    pub fn restarts_for_repair(&self) -> bool {
        self.temporal_layers > 1 && self.repair_layers.iter().any(|&r| r)
    }

    /// Forget a pattern staged for a unit that is not coded (held or dropped
    /// whole): the next unit is offered again.
    pub fn clear_chosen_pattern(&mut self) {
        for structure in &mut self.temporal {
            structure.choose_next_pattern(None);
        }
    }

    /// Every spatial layer's next mini-GOP takes `pattern` layers (within
    /// each layer's own legal patterns): the layers follow the base layer's
    /// choice.
    pub fn choose_next_pattern(&mut self, pattern: u8) {
        let patterns = self.layer_patterns(pattern);
        let layers = usize::from(self.num_layers);
        for (structure, &layer) in self.temporal[..layers].iter_mut().zip(&patterns) {
            structure.choose_next_pattern(Some(layer));
        }
    }

    /// Each spatial layer's temporal layers when the base layer's choice is
    /// `pattern` layers ([`Self::choose_next_pattern`]: within each layer's
    /// own legal patterns); the stream's configured count past the last
    /// layer.
    #[must_use]
    pub fn layer_patterns(&self, pattern: u8) -> [u8; MAX_SPATIAL_LAYERS] {
        let mut patterns = [self.temporal_layers; MAX_SPATIAL_LAYERS];
        for (slot, structure) in patterns
            .iter_mut()
            .zip(&self.temporal[..usize::from(self.num_layers)])
        {
            let legal = structure.legal_patterns();
            *slot = pattern.clamp(*legal.start(), *legal.end());
        }
        patterns
    }

    /// Whether a chosen structure's facts read repeat detection on the base
    /// analyzer.
    #[must_use]
    pub fn reads_repeats(&self) -> bool {
        self.temporal[0].reads_repeats()
    }

    /// Whether losing `spatial_id` (`0..num_layers`) on `tu_index` breaks future
    /// references of `spatial_id` and is not already covered by an earlier or
    /// pending repair.
    #[must_use]
    pub fn needs_layer_repair(&self, spatial_id: u8, tu_index: u64) -> bool {
        let s = usize::from(spatial_id);
        if s >= usize::from(self.num_layers) {
            return false;
        }
        if spatial_id > 0 && self.repair_layers[s - 1] {
            return false;
        }
        tu_index >= self.layer_repaired_from_tu[s]
            && tu_index < self.tu_index
            && !self.layer_non_reference_tus[s].contains(&tu_index)
    }

    /// Schedule an enhancement-only repair on the next coded temporal unit:
    /// - In [`InterLayerMode::On`], cascades from `spatial_id` upward (`S1`
    ///   repair also repairs `S2`) predicting from the layer immediately below.
    /// - In [`InterLayerMode::KeyOnly`] and [`InterLayerMode::Off`], repairs
    ///   `spatial_id` alone via `INTRA_ONLY_FRAME` while lower (and intact
    ///   higher) spatial layers carry on untouched.
    pub fn request_layer_repair(&mut self, spatial_id: u8) {
        if spatial_id >= 1 && spatial_id < self.num_layers {
            if self.inter_layer.active_on_inter_unit() {
                for s in spatial_id..self.num_layers {
                    self.repair_layers[usize::from(s - 1)] = true;
                }
            } else {
                self.repair_layers[usize::from(spatial_id - 1)] = true;
            }
        }
    }

    /// Whether any enhancement-layer repair (`S1` or `S2`) is pending.
    #[must_use]
    pub fn enhancement_repair_pending(&self) -> bool {
        self.repair_layers.contains(&true)
    }

    /// Next temporal unit's index.
    #[must_use]
    pub const fn next_tu_index(&self) -> u64 {
        self.tu_index
    }

    /// Coded-frame count of `spatial_id` (`0..num_layers`) so far.
    #[must_use]
    pub const fn layer_coded_count(&self, spatial_id: u8) -> u64 {
        let s = spatial_id as usize;
        if s < MAX_SPATIAL_LAYERS {
            self.coded_counts[s]
        } else {
            0
        }
    }

    /// Whether `spatial_id` (`0..num_layers`) is scheduled in the next temporal
    /// unit if coded (`key_unit` and a pending repair always schedule all layers).
    #[must_use]
    pub fn layer_due(&self, spatial_id: u8, key_unit: bool) -> bool {
        if spatial_id >= self.num_layers {
            return false;
        }
        if spatial_id == 0 || self.num_layers == 3 {
            return true;
        }
        if key_unit || self.tu_index == 0 || self.enhancement_repair_pending() {
            return true;
        }
        (self.tu_index - self.last_key_tu).is_multiple_of(u64::from(self.enhancement_interval))
    }

    /// Preview the base layer's references for the next temporal unit (for
    /// pre-analysis / scene-cut detection before committing the TU).
    #[must_use]
    pub fn peek_base(&self, key_unit: bool) -> FrameReferences {
        let key = key_unit || self.tu_index == 0;
        if !key && self.enhancement_repair_pending() && self.temporal_layers > 1 {
            let mut refs = self.temporal[0].peek(self.coded_counts[0], true);
            refs.refresh = BASE_TEMPORAL_SLOTS;
            return refs;
        }
        self.temporal[0].peek(self.coded_counts[0], key)
    }

    /// Preview `spatial_id`'s temporal references (`spatial_id >= 1`, with slots
    /// shifted into `layer_temporal_slots(spatial_id)`).
    #[must_use]
    pub fn peek_layer_temporal(&self, spatial_id: u8) -> FrameReferences {
        let s = usize::from(spatial_id).min(MAX_SPATIAL_LAYERS - 1);
        shift_references(
            self.temporal[s].peek(self.coded_counts[s], false),
            layer_slot_offset(spatial_id),
        )
    }

    /// Whether `spatial_id` (`0..num_layers`) may be dropped by rate control on
    /// this non-key TU without breaking later references in `spatial_id`.
    #[must_use]
    pub fn layer_is_droppable(&self, spatial_id: u8, key_unit: bool) -> bool {
        let s = usize::from(spatial_id);
        s < usize::from(self.num_layers)
            && !key_unit
            && !self.enhancement_repair_pending()
            && self.tu_index > 0
            && self.temporal[s].next_is_droppable()
    }

    /// Protected frames after `spatial_id`'s next picture in its temporal structure.
    #[must_use]
    pub fn layer_protected_after_next(&self, spatial_id: u8) -> u32 {
        let s = usize::from(spatial_id).min(MAX_SPATIAL_LAYERS - 1);
        self.temporal[s].protected_after_next()
    }

    /// Feed motion observation into adaptive temporal gating across all layers.
    pub fn observe_motion(&mut self, motion: crate::structure::MotionSignal) {
        for s in 0..usize::from(self.num_layers) {
            self.temporal[s].observe(motion);
        }
    }

    /// Feed per-layer measured inheritance loss (`inheritance.rs`) into `spatial_id`.
    pub fn observe_layer_inheritance(&mut self, spatial_id: u8, loss: Option<f32>) {
        if let Some(t) = self.temporal.get_mut(usize::from(spatial_id)) {
            t.observe_inheritance(loss);
        }
    }

    /// Apply finalized `references` (such as a same-layer `structure.unified`
    /// second reference) to `plan`, updating `slot_picture` for any newly added
    /// refresh slots and refreshing `referenced_pictures`.
    pub fn update_layer_references(&mut self, plan: &mut SpatialLayerPlan, refs: FrameReferences) {
        let primary_pic = plan.referenced_pictures.iter().next();
        let added_refresh = SlotMask(refs.refresh.0 & !plan.references.refresh.0);
        plan.references = refs;
        if !(plan.intra_only || plan.spatial_id == 0 && plan.frame_type == FrameType::Key) {
            plan.referenced_pictures = ReferencedFrames::from_pair(
                primary_pic,
                refs.secondary.and_then(|sec| self.slot_picture[sec.slot]),
            );
        }
        for (slot, held) in self.slot_picture.iter_mut().enumerate() {
            if added_refresh.contains(slot) {
                *held = Some(plan.picture_index);
            }
        }
    }

    /// Drop the entire temporal unit (only valid when `!key_unit`, all upper
    /// layers are absent or dropped, and [`Self::layer_is_droppable`]`(0)`): returns
    /// the dropped `temporal_id`.
    pub fn drop_temporal_unit(&mut self) -> u8 {
        let dropped_tu = self.tu_index;
        for s in 0..usize::from(self.num_layers) {
            push_bounded(&mut self.layer_non_reference_tus[s], dropped_tu);
        }
        for s in 1..usize::from(self.num_layers) {
            if self.layer_due(s as u8, false) && self.enhancement_interval == 1 {
                let _ = self.temporal[s].drop_next();
            }
        }
        let layer = self.temporal[0].drop_next().unwrap_or(0);
        self.tu_index += 1;
        layer
    }

    /// Advance the `N`-layer schedule by one coded temporal unit, keeping at most
    /// `kept_layers` (`1..=num_layers`) spatial layers when rate control drops
    /// upper layers from the top down (`S2` first, then `S1`).
    pub fn next_temporal_unit_layers(
        &mut self,
        key_unit: bool,
        kept_layers: u8,
    ) -> TemporalUnitPlan {
        let key = key_unit || self.tu_index == 0;
        let repaired = if key {
            self.repair_layers = [false; MAX_SPATIAL_LAYERS - 1];
            self.last_key_tu = self.tu_index;
            [false; MAX_SPATIAL_LAYERS - 1]
        } else {
            std::mem::take(&mut self.repair_layers)
        };
        let repair_from = repaired.iter().position(|&r| r).map(|idx| (idx + 1) as u8);
        let any_repair = repair_from.is_some();
        let n = usize::from(self.num_layers);
        let kept = kept_layers.clamp(1, self.num_layers);
        let mut code_layer = [false; MAX_SPATIAL_LAYERS];
        code_layer[0] = true;
        for (s, coded) in code_layer.iter_mut().enumerate().take(n).skip(1) {
            let sid = s as u8;
            let due = any_repair || self.layer_due(sid, key);
            let can_drop =
                sid >= kept && !key && !any_repair && self.temporal[s].next_is_droppable();
            *coded = due && !can_drop;
        }
        // Never code a higher spatial layer when the layer below it was dropped.
        for s in 2..n {
            if !code_layer[s - 1] {
                code_layer[s] = false;
            }
        }
        for (s, &coded) in code_layer.iter().enumerate().take(n).skip(1) {
            let due = any_repair || self.layer_due(s as u8, key);
            if due && !coded && self.enhancement_interval == 1 {
                let _ = self.temporal[s].drop_next();
            }
        }

        let (base, mut lower_slot) = self.advance_base_layer(key, any_repair, code_layer[1]);
        let mut lower_temporal_id = base.temporal_id;
        let mut upper = [None; MAX_SPATIAL_LAYERS - 1];
        // Upper layers code in order while the layer below them was coded
        // (`code_layer` is already closed downward).
        for s in 1..n {
            if !code_layer[s] {
                break;
            }
            let sid = s as u8;
            let mode = if key {
                UpperLayerMode::KeyUnit
            } else if repaired[s - 1] {
                UpperLayerMode::LayerRepair
            } else if any_repair && self.temporal_layers > 1 {
                // Keep all spatial layers' temporal mini-GOP positions aligned at
                // `T0` on a repair TU so `T0`-only operating points receive the
                // repaired layer's `INTRA_ONLY` refresh without phase drift;
                // intact layers remain ordinary `Inter` frames (and in K-SVC still
                // predict solely from their own `T0` slot).
                UpperLayerMode::RestartIntactTemporal
            } else {
                UpperLayerMode::Normal
            };
            let (plan, slot_for_next) = self.advance_upper_layer(UpperLayerAdvance {
                spatial_id: sid,
                mode,
                code_next_upper: s + 1 < n && code_layer[s + 1],
                lower_temporal_id,
                lower_slot,
            });
            lower_slot = slot_for_next;
            lower_temporal_id = plan.temporal_id;
            upper[s - 1] = Some(plan);
        }

        let current_tu = self.tu_index;
        self.record_repair_tracking(current_tu, key, repaired, &base, &upper);
        self.tu_index += 1;
        TemporalUnitPlan {
            tu_index: current_tu,
            key_unit: key,
            repair_from_layer: repair_from,
            base,
            upper,
        }
    }

    fn advance_base_layer(
        &mut self,
        key: bool,
        cascade_repair: bool,
        code_s1: bool,
    ) -> (SpatialLayerPlan, usize) {
        let base_layer_index = self.coded_counts[0];
        self.coded_counts[0] += 1;
        let restart_base = key || (cascade_repair && self.temporal_layers > 1);
        let mut base_refs = self.temporal[0].next(base_layer_index, restart_base);
        if key {
            base_refs.refresh = SlotMask::ALL;
        } else if cascade_repair && self.temporal_layers > 1 {
            base_refs.refresh = BASE_TEMPORAL_SLOTS;
        } else if code_s1 && self.inter_layer.active_on_inter_unit() && base_refs.refresh.is_empty()
        {
            // Disposable S0 frame needed as S1's inter-layer reference in this TU:
            // place it in S0's dedicated scratch slot (4 in 2-layer, 6 in 3-layer)
            // so slots 0..=1 stay untouched.
            let scratch = inter_layer_scratch_slot(self.num_layers, 0);
            base_refs.refresh = SlotMask::only(scratch);
        }
        let base_picture_index = self.next_picture_index;
        self.next_picture_index += 1;
        let base_referenced = if key {
            ReferencedFrames::NONE
        } else {
            ReferencedFrames::from_pair(self.slot_picture[base_refs.reference.slot], None)
        };
        for (slot, held) in self.slot_picture.iter_mut().enumerate() {
            if key || base_refs.refresh.contains(slot) {
                *held = Some(base_picture_index);
            }
        }
        let base_slot_for_s1 = if key {
            BASE_SLOT_OFFSET
        } else {
            first_slot(base_refs.refresh).unwrap_or(BASE_SLOT_OFFSET)
        };
        let plan = SpatialLayerPlan {
            spatial_id: 0,
            temporal_id: base_refs.position.layer,
            picture_index: base_picture_index,
            layer_frame_index: base_layer_index,
            frame_type: if key {
                FrameType::Key
            } else {
                FrameType::Inter
            },
            intra_only: false,
            enhancement_repair: false,
            predicts_from_lower: false,
            references: base_refs,
            referenced_pictures: base_referenced,
        };
        (plan, base_slot_for_s1)
    }

    fn advance_upper_layer(&mut self, req: UpperLayerAdvance) -> (SpatialLayerPlan, usize) {
        let UpperLayerAdvance {
            spatial_id,
            mode,
            code_next_upper,
            lower_temporal_id,
            lower_slot,
        } = req;
        let s = usize::from(spatial_id);
        let offset = layer_slot_offset(spatial_id);
        let layer_reset = matches!(mode, UpperLayerMode::KeyUnit | UpperLayerMode::LayerRepair);
        let restart_temporal = layer_reset || matches!(mode, UpperLayerMode::RestartIntactTemporal);
        let inter_layer_active = self
            .inter_layer
            .active_in_unit(matches!(mode, UpperLayerMode::KeyUnit));
        let layer_index = self.coded_counts[s];
        self.coded_counts[s] += 1;
        let raw = self.temporal[s].next(layer_index, restart_temporal);
        let mut shifted_refresh = if restart_temporal {
            layer_temporal_slots(spatial_id)
        } else {
            shift_mask(raw.refresh, offset)
        };
        if !layer_reset
            && code_next_upper
            && self.inter_layer.active_on_inter_unit()
            && shifted_refresh.is_empty()
        {
            // Disposable (`T2`) picture the layer above predicts from in this
            // TU: place it in this layer's scratch slot so its own `T0`/`T1`
            // slots stay untouched.
            let scratch = inter_layer_scratch_slot(self.num_layers, spatial_id);
            shifted_refresh = SlotMask::only(scratch);
        }
        let temporal_id = if spatial_id == 1 && self.enhancement_interval > 1 {
            self.s1_min_temporal_id
                .max(if self.inter_layer.active_on_inter_unit() {
                    lower_temporal_id
                } else {
                    0
                })
        } else {
            raw.position.layer
        };
        let position = LayerPosition {
            layer: temporal_id,
            ..raw.position
        };
        let interval = if spatial_id == 1 {
            self.enhancement_interval
        } else {
            1
        };
        let (frame_type, intra_only, references, referenced_pictures) = self
            .build_upper_layer_references(
                position,
                raw.reference,
                shifted_refresh,
                offset,
                interval,
                lower_slot,
                layer_reset,
                inter_layer_active,
            );
        let pic_index = self.next_picture_index;
        self.next_picture_index += 1;
        for (slot, held) in self.slot_picture.iter_mut().enumerate() {
            if references.refresh.contains(slot) {
                *held = Some(pic_index);
            }
        }
        let slot_for_next = first_slot(references.refresh).unwrap_or(offset);
        let plan = SpatialLayerPlan {
            spatial_id,
            temporal_id,
            picture_index: pic_index,
            layer_frame_index: layer_index,
            frame_type,
            intra_only,
            enhancement_repair: matches!(mode, UpperLayerMode::LayerRepair),
            predicts_from_lower: inter_layer_active,
            references,
            referenced_pictures,
        };
        (plan, slot_for_next)
    }

    fn build_upper_layer_references(
        &self,
        position: LayerPosition,
        raw_ref: ReferenceLink,
        shifted_refresh: SlotMask,
        offset: usize,
        interval: u32,
        lower_slot: usize,
        layer_reset: bool,
        inter_layer_active: bool,
    ) -> (FrameType, bool, FrameReferences, ReferencedFrames) {
        if layer_reset && inter_layer_active {
            let refs = FrameReferences {
                position,
                reference: ReferenceLink {
                    slot: lower_slot,
                    distance: 1,
                },
                refresh: shifted_refresh,
                secondary: None,
                context: ContextLink::PRIMARY,
            };
            let dep = ReferencedFrames::from_pair(self.slot_picture[lower_slot], None);
            (FrameType::Inter, false, refs, dep)
        } else if layer_reset {
            let refs = FrameReferences {
                position,
                reference: ReferenceLink {
                    slot: offset,
                    distance: 1,
                },
                refresh: shifted_refresh,
                secondary: None,
                context: ContextLink::PRIMARY,
            };
            (FrameType::Key, true, refs, ReferencedFrames::NONE)
        } else {
            let primary_slot = raw_ref.slot + offset;
            let primary_distance = raw_ref.distance.saturating_mul(interval);
            let secondary = inter_layer_active.then_some(ReferenceLink {
                slot: lower_slot,
                distance: 0,
            });
            let refs = FrameReferences {
                position,
                reference: ReferenceLink {
                    slot: primary_slot,
                    distance: primary_distance,
                },
                refresh: shifted_refresh,
                secondary,
                context: ContextLink::PRIMARY,
            };
            let dep = ReferencedFrames::from_pair(
                self.slot_picture[primary_slot],
                secondary.and_then(|sec| self.slot_picture[sec.slot]),
            );
            (FrameType::Inter, false, refs, dep)
        }
    }

    fn record_repair_tracking(
        &mut self,
        current_tu: u64,
        key: bool,
        repaired: [bool; MAX_SPATIAL_LAYERS - 1],
        base: &SpatialLayerPlan,
        upper: &[Option<SpatialLayerPlan>; MAX_SPATIAL_LAYERS - 1],
    ) {
        let n = usize::from(self.num_layers);
        if key {
            self.layer_repaired_from_tu[..n].fill(current_tu);
        } else {
            for s in 1..n {
                if repaired[s - 1] {
                    self.layer_repaired_from_tu[s] = current_tu;
                }
            }
        }
        let plans = [Some(base), upper[0].as_ref(), upper[1].as_ref()];
        let mut layer_ref = [false; MAX_SPATIAL_LAYERS];
        layer_ref[0] = key || (base.references.refresh.0 & BASE_TEMPORAL_SLOTS.0) != 0;
        for (s, (&plan, is_ref)) in plans
            .iter()
            .zip(layer_ref.iter_mut())
            .enumerate()
            .take(n)
            .skip(1)
        {
            let mask = layer_temporal_slots(s as u8);
            *is_ref = plan.is_some_and(|p| (p.references.refresh.0 & mask.0) != 0);
        }
        for (non_ref, &is_ref) in self
            .layer_non_reference_tus
            .iter_mut()
            .zip(layer_ref.iter())
            .take(n)
        {
            if !is_ref {
                push_bounded(non_ref, current_tu);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum UpperLayerMode {
    Normal,
    RestartIntactTemporal,
    LayerRepair,
    KeyUnit,
}

#[derive(Clone, Copy)]
struct UpperLayerAdvance {
    spatial_id: u8,
    mode: UpperLayerMode,
    code_next_upper: bool,
    lower_temporal_id: u8,
    lower_slot: usize,
}

fn push_bounded(queue: &mut VecDeque<u64>, value: u64) {
    if queue.len() == NON_REFERENCE_MEMORY {
        queue.pop_front();
    }
    queue.push_back(value);
}

#[cfg(test)]
mod tests;
