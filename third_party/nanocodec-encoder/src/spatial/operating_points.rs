//! Spatial scalability modes and operating points: the mode syntax, layer
//! sizes (two and three layers), enhancement temporal ids, and the operating
//! points each stream signals.

use super::{AV1_MAX_REF_DOWNSCALE, AV1_MAX_REF_UPSCALE};
use crate::config::{ConfigError, FrameRate};
use crate::resolution::half_size;

/// `operating_point_idc` spatial-layer mask for `S0` only (`AV1 §6.4.1`).
const SPATIAL_LAYER_0_IDC: u16 = 0b0001 << 8;

/// `operating_point_idc` spatial-layer mask for `S0 + S1` (`AV1 §6.4.1`).
const SPATIAL_LAYERS_0_AND_1_IDC: u16 = 0b0011 << 8;

/// `operating_point_idc` spatial-layer mask for `S0 + S1 + S2` (`AV1 §6.4.1`).
const SPATIAL_LAYERS_0_1_AND_2_IDC: u16 = 0b0111 << 8;

/// WebRTC-style scalability mode identifiers (`--scalability`, W3C WebRTC-SVC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalabilityMode {
    /// 1 spatial layer, 1 temporal layer (flat single-layer).
    L1T1,
    /// 1 spatial layer, 2 temporal layers.
    L1T2,
    /// 1 spatial layer, 3 temporal layers.
    L1T3,
    /// 2 spatial layers, 1 temporal layer (full SVC).
    L2T1,
    /// 2 spatial layers, 2 temporal layers (full SVC).
    L2T2,
    /// 2 spatial layers, 3 temporal layers (full SVC).
    L2T3,
    /// 2 spatial layers, 1 temporal layer, key-frame inter-layer only (K-SVC).
    L2T1Key,
    /// 2 spatial layers, 2 temporal layers, key-frame inter-layer only (K-SVC).
    L2T2Key,
    /// 2 spatial layers, 3 temporal layers, key-frame inter-layer only (K-SVC).
    L2T3Key,
    /// 3 spatial layers, 1 temporal layer (full SVC).
    L3T1,
    /// 3 spatial layers, 2 temporal layers (full SVC).
    L3T2,
    /// 3 spatial layers, 3 temporal layers (full SVC).
    L3T3,
    /// 3 spatial layers, 1 temporal layer, key-frame inter-layer only (K-SVC).
    L3T1Key,
    /// 3 spatial layers, 2 temporal layers, key-frame inter-layer only (K-SVC).
    L3T2Key,
    /// 3 spatial layers, 3 temporal layers, key-frame inter-layer only (K-SVC).
    L3T3Key,
}

impl ScalabilityMode {
    /// Parse a case-insensitive mode name (`L1T1`..`L3T3`, `L2T1_KEY`..`L3T3_KEY`).
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text.to_ascii_uppercase().as_str() {
            "L1T1" => Some(Self::L1T1),
            "L1T2" => Some(Self::L1T2),
            "L1T3" => Some(Self::L1T3),
            "L2T1" => Some(Self::L2T1),
            "L2T2" => Some(Self::L2T2),
            "L2T3" => Some(Self::L2T3),
            "L2T1_KEY" => Some(Self::L2T1Key),
            "L2T2_KEY" => Some(Self::L2T2Key),
            "L2T3_KEY" => Some(Self::L2T3Key),
            "L3T1" => Some(Self::L3T1),
            "L3T2" => Some(Self::L3T2),
            "L3T3" => Some(Self::L3T3),
            "L3T1_KEY" => Some(Self::L3T1Key),
            "L3T2_KEY" => Some(Self::L3T2Key),
            "L3T3_KEY" => Some(Self::L3T3Key),
            _ => None,
        }
    }

    /// Number of spatial layers (`1`, `2`, or `3`).
    #[must_use]
    pub const fn spatial_layers(self) -> u8 {
        match self {
            Self::L1T1 | Self::L1T2 | Self::L1T3 => 1,
            Self::L2T1
            | Self::L2T2
            | Self::L2T3
            | Self::L2T1Key
            | Self::L2T2Key
            | Self::L2T3Key => 2,
            Self::L3T1
            | Self::L3T2
            | Self::L3T3
            | Self::L3T1Key
            | Self::L3T2Key
            | Self::L3T3Key => 3,
        }
    }

    /// Number of temporal layers (`1`, `2`, or `3`).
    #[must_use]
    pub const fn temporal_layers(self) -> u8 {
        match self {
            Self::L1T1 | Self::L2T1 | Self::L2T1Key | Self::L3T1 | Self::L3T1Key => 1,
            Self::L1T2 | Self::L2T2 | Self::L2T2Key | Self::L3T2 | Self::L3T2Key => 2,
            Self::L1T3 | Self::L2T3 | Self::L2T3Key | Self::L3T3 | Self::L3T3Key => 3,
        }
    }

    /// Whether this mode restricts inter-layer prediction to key temporal units (`*_KEY`).
    #[must_use]
    pub const fn is_key_mode(self) -> bool {
        matches!(
            self,
            Self::L2T1Key
                | Self::L2T2Key
                | Self::L2T3Key
                | Self::L3T1Key
                | Self::L3T2Key
                | Self::L3T3Key
        )
    }

    /// Canonical uppercase mode name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::L1T1 => "L1T1",
            Self::L1T2 => "L1T2",
            Self::L1T3 => "L1T3",
            Self::L2T1 => "L2T1",
            Self::L2T2 => "L2T2",
            Self::L2T3 => "L2T3",
            Self::L2T1Key => "L2T1_KEY",
            Self::L2T2Key => "L2T2_KEY",
            Self::L2T3Key => "L2T3_KEY",
            Self::L3T1 => "L3T1",
            Self::L3T2 => "L3T2",
            Self::L3T3 => "L3T3",
            Self::L3T1Key => "L3T1_KEY",
            Self::L3T2Key => "L3T2_KEY",
            Self::L3T3Key => "L3T3_KEY",
        }
    }
}

/// One AV1 operating point in the sequence header (`AV1 §5.5.1`, `§6.4.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OperatingPointSpec {
    /// `operating_point_idc`: bits `0..=7` select temporal layers, bits
    /// `8..=11` select spatial layers (`AV1 §6.4.1`).
    pub idc: u16,
    /// Highest `spatial_id` included in this operating point (`0..=2`).
    pub max_spatial_id: u8,
    /// Highest `temporal_id` included in this operating point (`0..=2`).
    pub max_temporal_id: u8,
    /// Maximum visible width of any picture decoded at this operating point.
    pub width: usize,
    /// Maximum visible height of any picture decoded at this operating point.
    pub height: usize,
    /// Effective output frame rate of this operating point, for `seq_level_idx`.
    pub frame_rate: FrameRate,
}

fn legal_step_axis(lower: usize, upper: usize) -> bool {
    lower >= 2
        && lower.is_multiple_of(2)
        && lower <= AV1_MAX_REF_DOWNSCALE * upper
        && upper <= AV1_MAX_REF_UPSCALE * lower
}

/// Even 4:2:0 base-layer dimensions for `full_size` at `base_scale`, checked
/// against AV1's `[1/2x, 16x]` reference-scaling bounds (`AV1 §7.11.3.3`).
///
/// Exact `0.5` uses [`half_size`] so 2:1 spatial SVC matches adaptive
/// resolution's half-size grid (`1280x720 -> 640x360`); other scales round to
/// the nearest even sample count (`1280x720` at `2/3 -> 854x480`, at
/// `0.8 -> 1024x576`).
///
/// # Errors
///
/// Returns [`ConfigError::SpatialScalability`] if the scaled dimensions violate
/// 4:2:0 alignment or AV1's reference-scaling ratio limits.
pub fn base_layer_size(
    (full_w, full_h): (usize, usize),
    base_scale: f32,
) -> Result<(usize, usize), ConfigError> {
    if full_w < 4 || full_h < 4 || !full_w.is_multiple_of(2) || !full_h.is_multiple_of(2) {
        return Err(ConfigError::SpatialScalability(
            "stream dimensions must be even and at least 4x4 for spatial layers",
        ));
    }
    let scale = f64::from(base_scale);
    let (base_w, base_h) = if (scale - 0.5).abs() < 1e-6 {
        half_size(full_w, full_h)
    } else {
        let even = |full: usize| {
            let min_even = full
                .div_ceil(AV1_MAX_REF_UPSCALE)
                .next_multiple_of(2)
                .max(2);
            (((full as f64 * scale) / 2.0).round() as usize * 2).clamp(min_even, full)
        };
        (even(full_w), even(full_h))
    };
    if !legal_step_axis(base_w, full_w) || !legal_step_axis(base_h, full_h) {
        return Err(ConfigError::SpatialScalability(
            "base_scale produces dimensions outside AV1 §7.11.3.3 scaling bounds",
        ));
    }
    Ok((base_w, base_h))
}

/// Validated even 4:2:0 dimensions `[S0, S1, S2]` for three-layer spatial SVC.
///
/// Default `(0.25, 0.5)` cascades [`half_size`] twice (`1280x720 -> 640x360 -> 320x180`);
/// custom `(s0_scale, s1_scale)` round to even sample counts and validate both
/// `S0 -> S1` and `S1 -> S2` against `AV1 §7.11.3.3` (`[1/2x, 16x]`).
///
/// # Errors
///
/// Returns [`ConfigError::SpatialScalability`] if dimensions are odd, `< 8x8`,
/// `s0_scale > s1_scale`, or either adjacent step violates `AV1 §7.11.3.3`.
pub fn three_layer_sizes(
    (full_w, full_h): (usize, usize),
    s0_scale: f32,
    s1_scale: f32,
) -> Result<[(usize, usize); 3], ConfigError> {
    if full_w < 8 || full_h < 8 || !full_w.is_multiple_of(2) || !full_h.is_multiple_of(2) {
        return Err(ConfigError::SpatialScalability(
            "stream dimensions must be even and at least 8x8 for 3 spatial layers",
        ));
    }
    if s0_scale > s1_scale {
        return Err(ConfigError::SpatialScalability(
            "s0_scale must not exceed s1_scale",
        ));
    }
    let s1 = base_layer_size((full_w, full_h), s1_scale)?;
    let s0 =
        if (f64::from(s0_scale) - 0.25).abs() < 1e-6 && (f64::from(s1_scale) - 0.5).abs() < 1e-6 {
            half_size(s1.0, s1.1)
        } else {
            let even = |full: usize, limit: usize| {
                let min_even = limit
                    .div_ceil(AV1_MAX_REF_UPSCALE)
                    .next_multiple_of(2)
                    .max(2);
                (((full as f64 * f64::from(s0_scale)) / 2.0).round() as usize * 2)
                    .clamp(min_even, limit)
            };
            (even(full_w, s1.0), even(full_h, s1.1))
        };
    if !legal_step_axis(s0.0, s1.0)
        || !legal_step_axis(s0.1, s1.1)
        || !legal_step_axis(s1.0, full_w)
        || !legal_step_axis(s1.1, full_h)
    {
        return Err(ConfigError::SpatialScalability(
            "three-layer scales violate AV1 §7.11.3.3 adjacent-layer scaling bounds",
        ));
    }
    Ok([s0, s1, (full_w, full_h)])
}

/// Minimum `temporal_id` that `S1` pictures carry when `enhancement_interval > 1`:
/// if `S1` predicts from `S0` (`inter_layer`), any operating point that keeps
/// `S1` must also keep every `S0` picture at `k * enhancement_interval`.
#[must_use]
pub const fn decimated_enhancement_temporal_id(
    temporal_layers: u8,
    enhancement_interval: u32,
    inter_layer: bool,
) -> u8 {
    if !inter_layer || temporal_layers <= 1 {
        return 0;
    }
    match temporal_layers {
        2 => {
            if enhancement_interval.is_multiple_of(2) {
                0
            } else {
                1
            }
        }
        _ => {
            // 3-layer dyadic pattern `[T0, T2, T1, T2]`: multiples of 4 hit T0
            // only; even multiples hit `{T0, T1}`; odd intervals hit `T2`.
            if enhancement_interval.is_multiple_of(4) {
                0
            } else if enhancement_interval.is_multiple_of(2) {
                1
            } else {
                2
            }
        }
    }
}

/// Build all valid two-layer `(spatial, temporal)` operating points ordered
/// highest quality first (`AV1 §5.5.1`, `§6.4.1`).
#[must_use]
pub fn build_operating_points(
    base_size: (usize, usize),
    full_size: (usize, usize),
    frame_rate: FrameRate,
    temporal_layers: u8,
    enhancement_interval: u32,
    inter_layer: bool,
) -> Vec<OperatingPointSpec> {
    let mut points = Vec::with_capacity(usize::from(temporal_layers) * 2);
    let min_enh_t = if enhancement_interval == 1 {
        0
    } else {
        decimated_enhancement_temporal_id(temporal_layers, enhancement_interval, inter_layer)
    };
    let subset_rate = |max_t: u8| {
        let drop_levels = temporal_layers.saturating_sub(1).saturating_sub(max_t);
        FrameRate {
            num: frame_rate.num,
            den: frame_rate.den.saturating_mul(1u32 << drop_levels),
        }
    };
    // Full spatial (`S0 + S1`, spatial bits `0b11 << 8`), highest frame rate first.
    for max_t in (min_enh_t..temporal_layers).rev() {
        let t_mask = (1u16 << (max_t + 1)) - 1;
        points.push(OperatingPointSpec {
            idc: SPATIAL_LAYERS_0_AND_1_IDC | t_mask,
            max_spatial_id: 1,
            max_temporal_id: max_t,
            width: full_size.0,
            height: full_size.1,
            frame_rate: subset_rate(max_t),
        });
    }
    // Base spatial only (`S0`, spatial bit `0b01 << 8`), highest frame rate first.
    for max_t in (0..temporal_layers).rev() {
        let t_mask = (1u16 << (max_t + 1)) - 1;
        points.push(OperatingPointSpec {
            idc: SPATIAL_LAYER_0_IDC | t_mask,
            max_spatial_id: 0,
            max_temporal_id: max_t,
            width: base_size.0,
            height: base_size.1,
            frame_rate: subset_rate(max_t),
        });
    }
    points
}

/// Build all valid three-layer `(spatial, temporal)` operating points (`3` in
/// `L3T1`, `6` in `L3T2`, `9` in `L3T3`) ordered highest quality first (`op 0`
/// = `S0 + S1 + S2` at full frame rate; last op = `S0` at `T0`; `AV1 §5.5.1`,
/// `§6.4.1`).
#[must_use]
pub fn build_three_layer_operating_points(
    sizes: [(usize, usize); 3],
    frame_rate: FrameRate,
    temporal_layers: u8,
) -> Vec<OperatingPointSpec> {
    let mut points = Vec::with_capacity(usize::from(temporal_layers) * 3);
    let subset_rate = |max_t: u8| {
        let drop_levels = temporal_layers.saturating_sub(1).saturating_sub(max_t);
        FrameRate {
            num: frame_rate.num,
            den: frame_rate.den.saturating_mul(1u32 << drop_levels),
        }
    };
    for (max_s, s_idc) in [
        (2u8, SPATIAL_LAYERS_0_1_AND_2_IDC),
        (1u8, SPATIAL_LAYERS_0_AND_1_IDC),
        (0u8, SPATIAL_LAYER_0_IDC),
    ] {
        let (w, h) = sizes[usize::from(max_s)];
        for max_t in (0..temporal_layers).rev() {
            let t_mask = (1u16 << (max_t + 1)) - 1;
            points.push(OperatingPointSpec {
                idc: s_idc | t_mask,
                max_spatial_id: max_s,
                max_temporal_id: max_t,
                width: w,
                height: h,
                frame_rate: subset_rate(max_t),
            });
        }
    }
    points
}
