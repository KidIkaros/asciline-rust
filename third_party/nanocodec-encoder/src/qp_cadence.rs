//! Pseudo-layer quantizer cadence for flat low-delay P streams.
//!
//! SVT-AV1's real-time flat IPP gives every fourth frame "base" treatment and
//! its rate control spends more bits there (a virtual three-layer allocation,
//! `rc_rtc_cbr.c: calc_pframe_target_size`). Each P frame still references the
//! previous frame, so the stream stays plain IPP and standard-conformant: only
//! the frame (slice) quantizer changes. A finer base frame is inherited by the
//! following frames wherever they copy or skip (static background), which
//! costs fewer bits than refining every frame equally.
//!
//! Offsets are in *QP units*: one unit is a 2^(1/6) quantizer-step ratio, the
//! H.264/HEVC QP step. AV1 converts them through its qindex step table, so the
//! same parameter means the same step ratio in every codec.
//!
//! Positions count from the most recent key frame: position 0 is the key
//! itself. Base frames are the first frames of the chunks the period boosts
//! (`chunk.rs`: period 4, every chunk; period 8, the even chunks; the only
//! periods the grid allows), odd positions are leaf frames and the rest are
//! middle frames.
//!
//! The offsets apply in proportion to a strength (0..1): by default the
//! frame's still-block share (`rate.cadence_static_scaling`). With
//! `rate.cadence_motion_gate` a frame with little camera motion and a low
//! compensable share also gets the full cadence: on clean talking-head
//! content (conference) the still-block share is low although later frames
//! inherit most of the picture, and the scaled cadence left those streams
//! almost flat (layers-conf, docs/handoff/hierarchical-p.md "Conference
//! content": period 8 unscaled -10..-20% PSNR-YUV vs flat CBR in HEVC, H.264
//! and AV1). Camera motion still turns it off.
//!
//! An optional start-up period (`rate.cadence_startup_period`) applies to the
//! first `rate.cadence_startup_frames` after a key, rounded up to a whole
//! start-up cycle so the period changes only at a base frame. A deeper
//! cadence pays while the frames still inherit a recent key, but over a long
//! static scene its rarer base frames must each re-refine more decay (VVC
//! `long_static_chirla_s024c2`, one key, 300 kbps: period 8 base frames took
//! ~70% of every 8-frame budget and the other frames ran ~3 QP coarser,
//! -0.13 dB Y vs period 4; with 5 s keys period 8 won +0.28 dB).

use crate::chunk::{ChunkPosition, HqChunks, cadence_period_on_grid};
use crate::layer::LayerPosition;
use crate::params::{LayerParams, ParamOverrides, RateParams};
use crate::structure::MAX_TEMPORAL_LAYERS;

/// QP units per octave of quantizer step (H.264 §8.5.12.1: step doubles every 6 QP).
pub(crate) const QP_UNITS_PER_OCTAVE: f64 = 6.;

/// Fraction of each motion limit below which the motion gate gives the full
/// cadence; between it and the limit the strength falls linearly to 0, so
/// a scene near a limit does not flip between full and no cadence.
const MOTION_FULL_FRACTION: f64 = 0.75;

/// The motion of one inter frame against its reference, as the motion
/// gate reads it (`structure::MotionSignal`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MotionHint {
    /// Camera motion in luma samples per frame: the global motion fit over
    /// the reference distance, at any distance. Over more than one picture
    /// the fit sees the net displacement, so jitter that reverses within
    /// the interval cancels.
    pub camera_motion: f64,
    /// Compensable share of the frame difference; `None` unless the
    /// reference is the immediately preceding picture (the share is not
    /// comparable over longer distances).
    pub compensable: Option<f64>,
}

/// The motion gate's limits: the camera motion and the compensable share at
/// which the low-motion bonus is gone.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MotionLimits {
    camera_motion: f64,
    compensable: f64,
}

/// Pseudo-layer role of an inter frame within the cadence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CadenceRole {
    /// Every `period`th frame after a key: coded finer.
    Base,
    /// Even positions between base frames (period 4: position 2).
    Middle,
    /// Odd positions: never the reference of a base-level frame.
    Leaf,
}

impl CadenceRole {
    /// Number of roles, for per-role rate models.
    pub const COUNT: usize = 3;

    /// The role of a real temporal layer: T0 is the base, the top
    /// (non-reference) layer is the leaf, and T1 of three layers the middle.
    pub const fn of_layer(position: LayerPosition) -> Self {
        if position.layer == 0 {
            Self::Base
        } else if position.is_top_layer() {
            Self::Leaf
        } else {
            Self::Middle
        }
    }

    /// Dense index for per-role tables.
    pub const fn index(self) -> usize {
        match self {
            Self::Base => 0,
            Self::Middle => 1,
            Self::Leaf => 2,
        }
    }
}

/// The configured cadence: period and per-role QP offsets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct QpCadence {
    /// The chunks whose first frame is a base frame (`None`: no cadence).
    steady: Option<HqChunks>,
    /// The same for the first `startup_frames` frames after a key (`None`:
    /// no start-up cadence).
    startup: Option<HqChunks>,
    /// QP units subtracted on the start-up base frames.
    startup_base_boost: f64,
    /// The last start-up frame: a chunk's first frame, a base frame of the
    /// start-up cadence.
    startup_end: u64,
    /// QP units subtracted on base frames.
    base_boost: f64,
    /// QP units added on leaf frames.
    leaf_penalty: f64,
    /// 0: full offsets on every frame; 1: offsets scaled by the static share.
    static_scaling: f64,
    /// Motion limits of the motion gate, or `None` when it is off.
    motion_limits: Option<MotionLimits>,
}

impl QpCadence {
    /// The cadence `params` configure.
    ///
    /// # Panics
    ///
    /// If a cadence period is off the chunk grid: configured values are
    /// refused at the configuration boundary (`cadence_grid_refusal`), so
    /// only a backend default could be.
    pub fn from_params(params: &RateParams) -> Self {
        let on_grid = |period: f32| {
            let period = period.round() as u64;
            assert!(
                cadence_period_on_grid(period),
                "cadence period {period} is off the chunk grid"
            );
            HqChunks::of_period(period)
        };
        let startup = on_grid(params.cadence_startup_period);
        let startup_frames = params.cadence_startup_frames.round() as u64;
        Self {
            steady: on_grid(params.cadence_period),
            startup,
            // A whole start-up cycle: a whole number of chunks.
            startup_end: startup.map_or(0, |hq| startup_frames.div_ceil(hq.period()) * hq.period()),
            base_boost: f64::from(params.cadence_base_boost),
            startup_base_boost: if params.cadence_startup_base_boost > 0. {
                f64::from(params.cadence_startup_base_boost)
            } else {
                f64::from(params.cadence_base_boost)
            },
            leaf_penalty: f64::from(params.cadence_leaf_penalty),
            static_scaling: f64::from(params.cadence_static_scaling),
            motion_limits: (params.cadence_motion_gate >= 0.5).then(|| MotionLimits {
                camera_motion: f64::from(params.cadence_max_camera_motion),
                compensable: f64::from(params.cadence_max_compensable),
            }),
        }
    }

    /// The QP units added on leaf frames.
    pub(crate) fn leaf_penalty(&self) -> f64 {
        self.leaf_penalty
    }

    /// This cadence with `leaf_penalty` QP units on its leaf frames (a
    /// structure option's allocation, `default_controller/structure_chooser.rs`).
    pub(crate) fn with_leaf_penalty(self, leaf_penalty: f64) -> Self {
        Self {
            leaf_penalty,
            ..self
        }
    }

    /// Whether every inter frame gets the same quantizer (the cadence is off).
    pub fn is_flat(&self) -> bool {
        (self.steady.is_none() && self.startup_end == 0)
            || (self.base_boost == 0. && self.startup_base_boost == 0. && self.leaf_penalty == 0.)
    }

    /// The boosted chunks in force at `distance` frames after the last key,
    /// and the distance its cycles count from: 0, or the start-up end, a
    /// whole number of chunks from the key.
    fn period_at(&self, distance: u64) -> (Option<HqChunks>, u64) {
        if distance <= self.startup_end {
            (self.startup, 0)
        } else {
            (self.steady, self.startup_end)
        }
    }

    /// The place of the inter frame `distance` frames after the last key
    /// in its cadence period, and the period: its base frame is at place 0
    /// ([`Self::role`]); `None` without a cadence.
    pub fn place(&self, distance: u64) -> Option<(u64, u64)> {
        let (boosted, origin) = self.period_at(distance);
        boosted.map(|hq| ((distance - origin) % hq.period(), hq.period()))
    }

    /// Role of the inter frame `distance` frames after the last key (`distance >= 1`).
    ///
    /// The chunk parity counts from the cadence's origin: the key, or after
    /// a start-up, its end. Every shipped start-up ends on an even chunk
    /// (period 8), so the parity is the key's; a period-4 start-up of an odd
    /// number of chunks starts the steady period-8 cadence on an odd chunk
    /// from the key, as the cadence did before chunks.
    pub fn role(&self, distance: u64) -> CadenceRole {
        let (boosted, origin) = self.period_at(distance);
        let chunk = ChunkPosition::at(distance - origin);
        if chunk.is_start() && boosted.is_some_and(|hq| hq.full(chunk.parity())) {
            CadenceRole::Base
        } else if distance % 2 == 1 {
            CadenceRole::Leaf
        } else {
            CadenceRole::Middle
        }
    }

    /// Offset strength (0..1) for a frame with this share of static blocks
    /// and, with the motion gate, this motion. A finer base frame pays off
    /// only where later frames inherit it; under camera motion every frame
    /// re-codes the picture. The low-motion bonus needs both the camera
    /// motion and the compensable share: without the share (a reference
    /// further back than the previous picture) only the still share counts.
    pub fn strength(&self, static_fraction: f64, motion: Option<MotionHint>) -> f64 {
        let still = static_strength(self.static_scaling, static_fraction);
        let measured = motion.and_then(|m| Some((m.camera_motion, m.compensable?)));
        match (self.motion_limits, measured) {
            (Some(limits), Some(measured)) => still.max(low_motion_strength(measured, limits)),
            _ => still,
        }
    }

    /// Quantizer offset of the inter frame `distance` frames after the last
    /// key at `strength`, in QP units (negative is finer).
    pub fn offset(&self, distance: u64, strength: f64) -> f64 {
        if self.is_flat() {
            return 0.;
        }
        strength
            * match self.role(distance) {
                CadenceRole::Base => -self.base_boost_at(distance),
                CadenceRole::Middle => 0.,
                CadenceRole::Leaf => self.leaf_penalty,
            }
    }

    /// QP units from the base (finest) to the leaf (coarsest) frames of the
    /// cycle holding the inter frame `distance` frames after the last key,
    /// at `strength`: the room the layer propagation term moves a flat
    /// stream's base blocks within (`block_terms/propagation.rs`), as the ladder's
    /// top-layer offset is on a layered one.
    pub fn span(&self, distance: u64, strength: f64) -> f64 {
        if self.is_flat() {
            return 0.;
        }
        strength * (self.base_boost_at(distance) + self.leaf_penalty)
    }

    /// Both roles at the current cadence depth for a controller pricing a full cycle.
    pub(crate) fn flat_offsets(&self, distance: u64, strength: f64) -> (f64, f64) {
        (
            -self.base_boost_at(distance) * strength,
            self.leaf_penalty * strength,
        )
    }

    /// The base boost in force `distance` frames after the last key.
    fn base_boost_at(&self, distance: u64) -> f64 {
        if distance <= self.startup_end {
            self.startup_base_boost
        } else {
            self.base_boost
        }
    }

    /// The distances from the last key of the cadence cycle holding the
    /// frame `distance` frames after it (`distance >= 1`), in coding order.
    pub fn cycle(&self, distance: u64) -> std::ops::RangeInclusive<u64> {
        let (boosted, origin) = self.period_at(distance);
        let period = boosted.map_or(1, HqChunks::period);
        let start = origin + (distance - origin - 1) / period * period;
        start + 1..=start + period
    }
}

/// The cadence periods, which must lie on the chunk grid (`chunk.rs`).
const GRID_PERIOD_PARAMS: [&str; 2] = ["rate.cadence_period", "rate.cadence_startup_period"];

/// Why `overrides` is refused, if it sets a cadence period off the chunk
/// grid (the configuration boundary reports it, `ConfigError::Unsupported`).
pub(crate) fn cadence_grid_refusal(overrides: &ParamOverrides) -> Option<&'static str> {
    GRID_PERIOD_PARAMS
        .iter()
        .any(|name| {
            overrides
                .get(name)
                .is_some_and(|period| !cadence_period_on_grid(period.round() as u64))
        })
        .then_some(
            "rate.cadence_period and rate.cadence_startup_period must lie on the four-frame chunk grid: 1 (none), 4 (every chunk) or 8 (every even chunk); 0 also leaves the start-up period off",
        )
}

/// Per-layer quantizer offsets of a hierarchical-P structure, in QP units,
/// from the `layers.*` step ratios. T0 keeps the level (configured)
/// quantizer and upper layers are coarser. Anchoring the ladder at T0
/// rather than at the top layer keeps the lowest rates reachable: with the
/// top layer at the maximum quantizer, T0 would be pinned eight QP finer
/// (H.264 L1T2 bodycam: 751 kbps at QP 51 vs 319 kbps flat).
///
/// A two-layer mini-GOP (an L1T2 stream, or an L1T2 mini-GOP of an
/// adaptive three-layer stream, whose leaf is labelled T2) has its own T0
/// ratio: its base frame is two frames from the last, not four, so less of
/// its boost is passed on before the next one, and it wants less of it
/// (CBR, H.264 Veryfast, 4 clips x 2 rates, forced L1T2: 0.5 beat 0.35 by
/// +0.03 to +0.10 dB luma on every clip at equal rate).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LayerLadder {
    /// Offsets of T0, T1 and T2 in a period-4 (three-layer) mini-GOP.
    offsets: [f64; MAX_TEMPORAL_LAYERS as usize],
    /// Offset of the leaf of a period-2 (two-layer) mini-GOP.
    two_layer_leaf: f64,
    /// Share of the flat QP cadence's offsets the T0 frames take on top of
    /// the ladder (`layers.base_cadence`).
    base_cadence: f64,
}

/// Mini-GOP length of the two-layer pattern.
const TWO_LAYER_PERIOD: u8 = 2;

impl LayerLadder {
    /// The ladder of step ratios (to the top layer's step): `base` and
    /// `middle` for T0 and T1 of three-layer mini-GOPs, `base_two` for T0 of
    /// two-layer ones, in a structure of up to `layers` layers.
    pub fn new((base, middle): (f32, f32), base_two: f32, layers: u8) -> Self {
        let offset = |ratio: f32, base: f32| {
            QP_UNITS_PER_OCTAVE * (f64::from(ratio) / f64::from(base)).log2()
        };
        if layers <= 1 {
            return Self {
                offsets: [0.; MAX_TEMPORAL_LAYERS as usize],
                two_layer_leaf: 0.,
                base_cadence: 0.,
            };
        }
        Self {
            offsets: [0., offset(middle, base), offset(1., base)],
            two_layer_leaf: offset(1., base_two),
            base_cadence: 0.,
        }
    }

    /// The ladder with the T0 frames also taking `share` of the flat QP
    /// cadence's offsets.
    #[must_use]
    pub fn with_base_cadence(self, share: f32) -> Self {
        Self {
            base_cadence: f64::from(share),
            ..self
        }
    }

    /// Share of the flat QP cadence's offsets the T0 frames take.
    pub fn base_cadence(&self) -> f64 {
        self.base_cadence
    }

    /// Offset of the frame at `position` (0 for T0, positive is coarser).
    pub fn offset(&self, position: LayerPosition) -> f64 {
        if position.layer == 0 {
            0.
        } else if position.period == TWO_LAYER_PERIOD {
            self.two_layer_leaf
        } else {
            self.offsets[usize::from(position.layer)]
        }
    }

    /// Offset of the top layer of the mini-GOP holding `position` (the
    /// coarsest; 0 for a flat structure).
    pub fn top_offset(&self, position: LayerPosition) -> f64 {
        if position.period == TWO_LAYER_PERIOD {
            self.two_layer_leaf
        } else {
            self.offsets[self.offsets.len() - 1]
        }
    }
}

/// The `layers.*` ladders (the parameters live in `params.rs`).
impl LayerParams {
    /// The fixed-QP ladder for `layers` temporal layers.
    #[must_use]
    pub(crate) fn fixed_ladder(&self, layers: u8) -> LayerLadder {
        LayerLadder::new(
            (self.base_step_ratio, self.middle_step_ratio),
            self.base_step_ratio,
            layers,
        )
    }

    /// The rate-control ladder for `layers` temporal layers; an
    /// `adaptive` structure takes no base-layer cadence (`layers.base_cadence`).
    #[must_use]
    pub(crate) fn rate_control_ladder(&self, layers: u8, adaptive: bool) -> LayerLadder {
        LayerLadder::new(
            (self.cbr_base_step_ratio, self.cbr_middle_step_ratio),
            self.cbr_base_step_ratio_two,
            layers,
        )
        .with_base_cadence(if adaptive { 0. } else { self.base_cadence })
    }
}

/// Strength (0..1) the motion gate gives a frame of camera motion and
/// compensable share `(camera_motion, compensable)`: 1 below
/// `MOTION_FULL_FRACTION` of both limits, 0 at either limit.
fn low_motion_strength((camera_motion, compensable): (f64, f64), limits: MotionLimits) -> f64 {
    let load = |value: f64, limit: f64| {
        if limit > 0. {
            value / limit
        } else {
            f64::INFINITY
        }
    };
    let worst =
        load(camera_motion, limits.camera_motion).max(load(compensable, limits.compensable));
    ((1. - worst) / (1. - MOTION_FULL_FRACTION)).clamp(0., 1.)
}

/// Strength (0..1) of a static-content boost: `scaling` 0 applies it fully,
/// 1 in proportion to the share of static blocks.
pub(crate) fn static_strength(scaling: f64, static_fraction: f64) -> f64 {
    1. - scaling * (1. - static_fraction.clamp(0., 1.))
}

/// Quantizer-step multiplier for an offset in QP units.
pub(crate) fn step_ratio(offset: f64) -> f64 {
    (offset / QP_UNITS_PER_OCTAVE).exp2()
}

/// The quantizer in `bounds` whose step is nearest (in log step) to `step`,
/// the first one on a tie. `steps[q]` must be increasing over `bounds`.
///
/// Log distances fall, then rise along increasing steps, so only the step
/// just below `step` (the first of a run of equal steps) and the first at
/// or above it can be nearest: two binary searches find them, instead of
/// a logarithm per quantizer. Block AQ asks once per leaf, over up to 256
/// AV1 quantizers (about 1 % of WASM AV1 encode time); the answer is the
/// full scan's ([`nearest_by_scan`], which also takes non-positive or
/// non-finite steps).
pub(crate) fn nearest_quantizer(steps: &[f64], bounds: (u32, u32), step: f64) -> u32 {
    let (low, high) = bounds;
    if low > high || !(step.is_finite() && step > 0.) {
        return nearest_by_scan(steps, low..=high, step).unwrap_or(low);
    }
    let range = &steps[low as usize..=high as usize];
    let first_at_or_above = |value: f64| low + range.partition_point(|&s| s < value) as u32;
    let above = first_at_or_above(step);
    let below = if above > low {
        first_at_or_above(steps[above as usize - 1])
    } else {
        low
    };
    nearest_by_scan(steps, [below, above.min(high)], step).unwrap_or(low)
}

/// The first of `candidates` whose step is nearest (in log step) to `step`.
fn nearest_by_scan(
    steps: &[f64],
    candidates: impl IntoIterator<Item = u32>,
    step: f64,
) -> Option<u32> {
    let distance = |q: u32| (steps[q as usize] / step).ln().abs();
    candidates
        .into_iter()
        .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::ParamOverrides;

    fn cadence(period: f32, boost: f32, penalty: f32) -> QpCadence {
        let mut o = ParamOverrides::default();
        o.set("rate.cadence_period", period);
        o.set("rate.cadence_base_boost", boost);
        o.set("rate.cadence_leaf_penalty", penalty);
        o.set("rate.cadence_static_scaling", 0.);
        o.set("rate.cadence_startup_period", 0.);
        QpCadence::from_params(&RateParams::from_overrides(&o))
    }

    #[test]
    fn default_after_start_up_is_the_static_scaled_four_frame_cadence() {
        let mut o = ParamOverrides::default();
        o.set("rate.cadence_startup_period", 0.);
        let c = QpCadence::from_params(&RateParams::from_overrides(&o));
        assert_eq!(c.cycle(1).count(), 4);
        // The engine's base boost, 4.2 QP units (`rate.cadence_base_boost`).
        assert!((c.offset(4, c.strength(1., None)) + 4.2).abs() < 1e-6);
        assert_eq!(c.offset(4, c.strength(0., None)), 0.);
        let flat = cadence(1., 3., 1.);
        assert!(flat.is_flat());
        assert!((1..9).all(|d| flat.offset(d, 1.) == 0.));
    }

    #[test]
    fn four_frame_roles_follow_svt_pseudo_layers() {
        use CadenceRole::{Base, Leaf, Middle};
        let c = cadence(4., 3., 1.);
        assert_eq!(
            c.cycle(3).map(|d| c.role(d)).collect::<Vec<_>>(),
            [Leaf, Middle, Leaf, Base]
        );
        assert_eq!(c.offset(4, 1.), -3.);
        assert_eq!(c.offset(5, 1.), 1.);
        assert_eq!(c.offset(6, 1.), 0.);
        assert_eq!(c.offset(8, 0.5), -1.5);
    }

    #[test]
    fn span_runs_from_the_base_to_the_leaf_offset() {
        let c = cadence(4., 3., 1.);
        assert_eq!(c.span(6, 1.), c.offset(5, 1.) - c.offset(4, 1.));
        assert_eq!(c.span(6, 0.5), 2.);
        assert_eq!(cadence(1., 3., 1.).span(4, 1.), 0.);
    }

    #[test]
    fn startup_period_switches_at_a_base_frame() {
        use CadenceRole::{Base, Leaf, Middle};
        let mut o = ParamOverrides::default();
        o.set("rate.cadence_period", 4.);
        o.set("rate.cadence_startup_period", 8.);
        o.set("rate.cadence_startup_frames", 12.);
        o.set("rate.cadence_startup_base_boost", 6.);
        o.set("rate.cadence_static_scaling", 0.);
        let c = QpCadence::from_params(&RateParams::from_overrides(&o));
        // 12 frames round up to the start-up base frame 16.
        assert_eq!(c.role(4), Middle);
        assert_eq!(c.role(8), Base);
        assert_eq!(c.role(12), Middle);
        assert_eq!(c.role(16), Base);
        assert_eq!(c.role(20), Base);
        assert_eq!(c.cycle(10), 9..=16);
        assert_eq!(
            c.cycle(17).map(|d| c.role(d)).collect::<Vec<_>>(),
            [Leaf, Middle, Leaf, Base]
        );
        assert_eq!(c.cycle(16), 9..=16);
        assert_eq!(c.offset(16, 1.), -6.);
        assert!((c.offset(20, 1.) + 4.2).abs() < 1e-6);
        let plain = cadence(4., 3., 1.);
        assert_eq!(plain.role(8), Base);
        assert_eq!(plain.role(6), Middle);
    }

    #[test]
    fn a_period_of_eight_boosts_even_chunks_on_the_grid() {
        use CadenceRole::{Base, Middle};
        let c = cadence(8., 3., 1.);
        let starts: Vec<_> = (1..=4).map(|chunk| c.role(chunk * 4)).collect();
        assert_eq!(starts, [Middle, Base, Middle, Base]);
        // A start-up of one chunk: the steady cadence counts its parity
        // from the start-up end.
        let mut o = ParamOverrides::default();
        o.set("rate.cadence_period", 8.);
        o.set("rate.cadence_startup_period", 4.);
        o.set("rate.cadence_startup_frames", 4.);
        let c = QpCadence::from_params(&RateParams::from_overrides(&o));
        assert_eq!(
            [c.role(4), c.role(8), c.role(12), c.role(16)],
            [Base, Middle, Base, Middle]
        );
    }

    /// The role the cadence gave before the chunk grid (01b408e05), from its
    /// periods: the grid must reproduce it for every setting it accepts.
    fn role_before_chunks(period: u64, startup: u64, startup_frames: u64, d: u64) -> CadenceRole {
        let startup_end = if startup > 1 {
            startup_frames.div_ceil(startup) * startup
        } else {
            0
        };
        let (period, origin) = if d <= startup_end {
            (startup, 0)
        } else {
            (period.max(1), startup_end)
        };
        if period > 1 && (d - origin).is_multiple_of(period) {
            CadenceRole::Base
        } else if d % 2 == 1 {
            CadenceRole::Leaf
        } else {
            CadenceRole::Middle
        }
    }

    #[test]
    fn every_accepted_setting_keeps_its_roles() {
        for period in [1u8, 4, 8] {
            for startup in [0u8, 1, 4, 8] {
                for startup_frames in 0u8..=32 {
                    let mut overrides = ParamOverrides::default();
                    overrides.set("rate.cadence_period", f32::from(period));
                    overrides.set("rate.cadence_startup_period", f32::from(startup));
                    overrides.set("rate.cadence_startup_frames", f32::from(startup_frames));
                    let cadence = QpCadence::from_params(&RateParams::from_overrides(&overrides));
                    let before = |d| {
                        role_before_chunks(period.into(), startup.into(), startup_frames.into(), d)
                    };
                    for distance in 1..=64 {
                        assert_eq!(
                            cadence.role(distance),
                            before(distance),
                            "period {period} start-up {startup} for {startup_frames}, frame {distance}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cadence_periods_off_the_grid_are_refused() {
        let with = |name: &str, value: f32| {
            let mut o = ParamOverrides::default();
            o.set(name, value);
            cadence_grid_refusal(&o)
        };
        for name in GRID_PERIOD_PARAMS {
            assert!(
                with(name, 1.).is_none() && with(name, 4.).is_none() && with(name, 8.).is_none()
            );
            assert!(with(name, 2.).is_some() && with(name, 6.).is_some());
        }
        assert!(with("rate.cadence_startup_period", 0.).is_none());
        // Rounded first, as the cadence reads it.
        assert!(with("rate.cadence_period", 7.6).is_none());
        assert!(with("rate.cadence_period", 2.4).is_some());
    }

    #[test]
    fn motion_gate_gives_low_motion_frames_the_full_cadence() {
        let mut o = ParamOverrides::default();
        o.set("rate.cadence_motion_gate", 1.);
        o.set("rate.cadence_max_camera_motion", 2.);
        o.set("rate.cadence_max_compensable", 0.6);
        let c = QpCadence::from_params(&RateParams::from_overrides(&o));
        let motion = |camera_motion, compensable| {
            Some(MotionHint {
                camera_motion,
                compensable: Some(compensable),
            })
        };
        // A talking head: few still blocks, little motion.
        assert_eq!(c.strength(0.1, motion(0.2, 0.3)), 1.);
        // Halfway between 75% of the camera limit and the limit.
        assert!((c.strength(0., motion(1.75, 0.1)) - 0.5).abs() < 1e-12);
        // A pan: only the still share counts.
        assert!((c.strength(0.3, motion(3., 0.1)) - 0.3).abs() < 1e-12);
        assert!((c.strength(0.3, motion(0.1, 0.9)) - 0.3).abs() < 1e-12);
        assert!((c.strength(0.3, None) - 0.3).abs() < 1e-12);
        // Camera motion alone (a reference two pictures back): no bonus.
        let camera_only = MotionHint {
            camera_motion: 0.2,
            compensable: None,
        };
        assert!((c.strength(0.3, Some(camera_only)) - 0.3).abs() < 1e-12);
        o.set("rate.cadence_motion_gate", 0.);
        let off = QpCadence::from_params(&RateParams::from_overrides(&o));
        assert!((off.strength(0.1, motion(0.2, 0.3)) - 0.1).abs() < 1e-12);
    }

    #[test]
    fn static_scaling_fades_offsets_under_motion() {
        let mut c = cadence(4., 3., 1.);
        assert_eq!(c.strength(0.2, None), 1.);
        c.static_scaling = 1.;
        assert!((c.strength(0.2, None) - 0.2).abs() < 1e-12);
        assert_eq!(c.strength(1., None), 1.);
    }

    #[test]
    fn svt_layer_ladder_in_qp_units() {
        let three = LayerLadder::new((0.4, 0.7), 0.5, 3);
        let at = |layer| LayerPosition {
            layer,
            layers: 3,
            position: 0,
            period: 4,
        };
        assert_eq!(three.offset(at(0)), 0.);
        assert!((three.offset(at(1)) - 6. * (0.7f64 / 0.4).log2()).abs() < 1e-6);
        assert!((three.offset(at(2)) - 6. * (1f64 / 0.4).log2()).abs() < 1e-6);
        assert_eq!(CadenceRole::of_layer(at(1)), CadenceRole::Middle);
        assert_eq!(CadenceRole::of_layer(at(2)), CadenceRole::Leaf);
        // A two-layer mini-GOP, alone or inside a three-layer stream (its
        // leaf labelled T2), takes the two-layer base ratio.
        for layers in [2, 3] {
            let leaf = LayerPosition {
                layer: layers - 1,
                layers,
                position: 1,
                period: 2,
            };
            let two = LayerLadder::new((0.4, 0.7), 0.5, layers);
            assert!((two.offset(leaf) - 6.).abs() < 1e-6);
            assert!((two.top_offset(leaf) - 6.).abs() < 1e-6);
        }
    }

    #[test]
    fn base_cadence_applies_to_fixed_structures_only() {
        let params = LayerParams::default();
        assert_eq!(params.rate_control_ladder(2, false).base_cadence(), 1.);
        assert_eq!(params.rate_control_ladder(2, true).base_cadence(), 0.);
    }

    #[test]
    fn integer_offsets_are_exact_on_qp_tables() {
        let steps: Vec<f64> = (0..52).map(|q| step_ratio(f64::from(q))).collect();
        for q in 10..40u32 {
            let step = steps[q as usize] * step_ratio(-3.);
            assert_eq!(nearest_quantizer(&steps, (0, 51), step), q - 3);
        }
        assert_eq!(nearest_quantizer(&steps, (20, 30), steps[5]), 20);
    }

    #[test]
    fn nearest_quantizer_matches_the_full_scan() {
        // Codec-like tables, one with runs of equal steps, against targets
        // between, on and beyond the steps, and degenerate ones.
        let smooth: Vec<f64> = (0..256).map(|q| 4. + f64::from(q).powf(1.3)).collect();
        let runs: Vec<f64> = (0..64).map(|q| f64::from(q / 3 + 1)).collect();
        for steps in [&smooth, &runs] {
            let last = steps.len() as u32 - 1;
            for bounds in [(0, last), (3, last / 2), (7, 7), (9, 8)] {
                let probes = (0..400)
                    .map(|i| f64::from(i) * steps[last as usize] / 300.)
                    .chain(steps.iter().copied())
                    .chain([0., -1., f64::INFINITY, f64::NAN]);
                for step in probes {
                    let scan =
                        nearest_by_scan(steps, bounds.0..=bounds.1, step).unwrap_or(bounds.0);
                    assert_eq!(
                        nearest_quantizer(steps, bounds, step),
                        scan,
                        "bounds {bounds:?} step {step}"
                    );
                }
            }
        }
    }
}
