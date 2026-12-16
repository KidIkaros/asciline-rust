//! Rate across spatial layers: each layer's budget and rate controller, the
//! adaptive base share (scene activity, inter-layer reliance, low-rate guards),
//! the combined CBR buffer, and the enhancement key's anchor.

use crate::config::FrameRate;
use crate::rate_control::{KeyAnchor, LayerShare, RateControlConfig, RateControlError};
use crate::spatial::{InterLayerMode, MAX_SPATIAL_LAYERS};

// The enhancement controller's key boost ([`split_rate_control`]), tuned by
// Gemini so `TU 0` and `TU 1` start at a balanced step ratio (an unscaled
// start left `TU 0` `S1` above qindex 240); not measured one by one.

/// Every-unit inter-layer enhancement: its key boost is this share of the stream's.
const ENHANCEMENT_KEY_BOOST_SCALE: f64 = 0.5;

/// Per-layer CBR controller configuration produced by [`split_rate_control`].
#[derive(Debug, Clone, Copy)]
pub struct LayerRateBudget {
    /// Layer CBR rate-control settings.
    pub config: RateControlConfig,
    /// Layer nominal frame rate (`frame_rate / N` for decimated enhancement).
    pub frame_rate: FrameRate,
    /// Layer intra period in layer frames.
    pub intra_period: u32,
}

/// Split a stream CBR `RateControlConfig` across the spatial layers'
/// controllers at `shares`
/// ([`crate::spatial::SpatialConfig::layer_rate_shares`]): each lower layer
/// gets its rounded share (at least `1` bps, leaving `1` bps for every layer
/// above it) and the top layer the exact remainder, so the targets sum to
/// `total.target_bps`.
///
/// # Errors
///
/// Returns [`RateControlError`] if `total.target_bps` is below one bit per
/// second per layer or `buffer_ms == 0`.
pub fn split_rate_control(
    total: RateControlConfig,
    shares: &[f64],
    frame_rate: FrameRate,
    intra_period: u32,
    enhancement_interval: u32,
    inter_layer: InterLayerMode,
) -> Result<Vec<LayerRateBudget>, RateControlError> {
    let num_layers = shares.len();
    if total.target_bps < num_layers as u64 {
        return Err(RateControlError(
            "spatial CBR target_bps must be at least 1 bps per spatial layer",
        ));
    }
    if total.buffer_ms == 0 {
        return Err(RateControlError("buffer_ms must be non-zero"));
    }
    let mut layer_bps = Vec::with_capacity(num_layers);
    let mut remaining = total.target_bps;
    for (s, &share) in shares.iter().enumerate() {
        let layers_above = (num_layers - 1 - s) as u64;
        let bps = if layers_above == 0 {
            remaining
        } else {
            ((total.target_bps as f64 * share).round() as u64).clamp(1, remaining - layers_above)
        };
        remaining -= bps;
        layer_bps.push(bps);
    }

    let split_peak = |bps: u64| {
        total.peak_bps.map(|peak| {
            let ratio = bps as f64 / total.target_bps as f64;
            ((peak as f64 * ratio).round() as u64).max(bps)
        })
    };
    let top = num_layers - 1;
    Ok(layer_bps
        .into_iter()
        .enumerate()
        .map(|(s, bps)| {
            let mut cfg = total;
            cfg.target_bps = bps;
            cfg.peak_bps = split_peak(bps);
            // Only `S1` of a two-layer stream is decimated (validated config).
            let interval = if s == 1 {
                enhancement_interval.max(1)
            } else {
                1
            };
            if s > 0 && inter_layer.active_on_key_unit() {
                if interval == 1 {
                    let key_boost_scale = if s == top {
                        ENHANCEMENT_KEY_BOOST_SCALE
                    } else {
                        MIDDLE_LAYER_KEY_BOOST_SCALE
                    };
                    cfg.keyframe_boost = (total.keyframe_boost * key_boost_scale).max(1.0);
                } else if inter_layer.active_on_inter_unit() {
                    cfg.keyframe_boost = 1.0;
                }
            }
            LayerRateBudget {
                config: cfg,
                frame_rate: FrameRate {
                    num: frame_rate.num,
                    den: frame_rate.den.saturating_mul(interval),
                },
                intra_period: intra_period.div_ceil(interval).max(1),
            }
        })
        .collect())
}

/// Keyframe boost scale of a middle enhancement layer (`S1` of three, `360p`;
/// the top layer takes [`ENHANCEMENT_KEY_BOOST_SCALE`], `0.5`): `S0` already
/// codes the intra `KEY_FRAME` and `S2` follows in the same TU; `0.65` spent
/// `42.4%` (`156 kb`) of `S1`'s 5 s budget on `TU 0` on `pool_wildtrack_cam1`
/// at `500 kbps` (Gemini, AV1 L3 Medium).
const MIDDLE_LAYER_KEY_BOOST_SCALE: f64 = 0.45;

/// Minimum adaptive `S0` share of the total stream bitrate on static inter
/// temporal units in two-layer mode when `spatial.base_rate_share` acts as a cap.
const MIN_ADAPTIVE_BASE_SHARE: f64 = 0.15;

/// In three-layer mode, `S0` (`180p`) static inter-frame share floor as a
/// fraction of `s0_rate_share` (`0.50`: passes unused `180p` bits upward on
/// static scenes).
const THREE_LAYER_S0_STATIC_FLOOR_RATIO: f64 = 0.50;

/// In three-layer mode, `S0` (`180p`) moving-scene inter-frame share floor as a
/// fraction of `s0_rate_share` (`0.82`: keeps `S0` P-frames matched to its key
/// budget; `0.45` starved `wildtrack` `S0` P-frames to `408` b vs `619` b
/// standalone `180p`, costing `+12%` BD-rate on `op 2`).
const THREE_LAYER_S0_MOVING_FLOOR_RATIO: f64 = 0.82;

/// In three-layer mode, `S1` (`360p`) static inter-frame share floor as a
/// fraction of `s1_rate_share` (`0.70`: passes unused `360p` bits to `S2`).
const THREE_LAYER_S1_STATIC_FLOOR_RATIO: f64 = 0.70;

/// In three-layer mode, `S1` (`360p`) moving-scene inter-frame share floor as a
/// fraction of `s1_rate_share` (`0.82`: preserves `360p` OP quality when `S2`
/// mostly uses temporal prediction; `0.45` starved `wildtrack` `S1` to `1422` b/f).
const THREE_LAYER_S1_MOVING_FLOOR_RATIO: f64 = 0.82;

/// In three-layer mode, low-bitrate guard raises a lower layer's share floor by
/// up to this fraction of its cap (`0.18`).
const THREE_LAYER_LOW_RATE_RAISE_RATIO: f64 = 0.18;

/// Moving-scene quantizer lead allowed for `180p` `S0` below `360p` `S1` in
/// three-layer mode (`32` qindex; `14` clamped `320x180` P-frames to `360p`-like
/// quantizers at `1/4` the area).
const THREE_LAYER_S0_MOVING_LEAD: f64 = 32.0;

/// Extra static-scene quantizer lead for `180p` `S0` below `360p` `S1` (`+8` qindex).
const THREE_LAYER_S0_STATIC_EXTRA_LEAD: f64 = 8.0;

/// Moving-scene quantizer lead allowed for `360p` `S1` below `720p` `S2` in
/// three-layer mode (`20` qindex).
const THREE_LAYER_S1_MOVING_LEAD: f64 = 20.0;

/// Nominal lower-layer bits/pixel/frame threshold below which the adaptive
/// share floor is raised to guard lower operating points at low rungs.
const LOW_RATE_GUARD_BPP: f64 = 0.015;

/// Initial EMA estimate of an enhancement layer's inter-layer reference area
/// fraction before its first dual-reference inter frame is observed.
const INITIAL_INTER_LAYER_HIT_RATE: f64 = 0.05;

/// EMA smoothing weight for an enhancement layer's inter-layer hit rate.
const INTER_LAYER_HIT_EMA: f64 = 0.35;

/// A temporal unit is a static scene from this static fraction on.
const STATIC_SCENE_FRACTION: f32 = 0.50;

/// Enhancement inter-layer hit rate at which reliance on the lower layer starts...
const RELIANCE_HIT_RATE_START: f64 = 0.06;

/// ...and the span over which it grows to full reliance.
const RELIANCE_HIT_RATE_SPAN: f64 = 0.10;

/// Weight of the active (non-static) area in a static scene's lower-layer share.
const STATIC_ACTIVITY_WEIGHT: f64 = 1.4;

/// Weight of the active area in a moving scene's lower-layer share...
const MOVING_ACTIVITY_WEIGHT: f64 = 0.35;

/// ...and of the upper layer's reliance on the lower layer.
const MOVING_RELIANCE_WEIGHT: f64 = 0.85;

/// Below [`LOW_RATE_GUARD_BPP`], the two-layer share floor rises by up to this...
const LOW_RATE_SHARE_RAISE: f64 = 0.08;

/// ...the active area's weight by up to this on static scenes...
const STATIC_LOW_RATE_ACTIVITY: f64 = 0.25;

/// ...and on moving ones by up to this.
const MOVING_LOW_RATE_ACTIVITY: f64 = 0.20;

/// A lower layer's budget never drops below this share of its nominal budget.
const MIN_BASE_BUDGET_SCALE: f64 = 0.1;

/// A lower layer's quantizer is floored near the upper layer's only while
/// reliance on it stays below this.
const RELIANCE_FLOOR_LIMIT: f64 = 0.50;

/// Most qindex units a lower layer may code finer than the layer above on a static scene...
const STATIC_MAX_LEAD: f64 = 16.0;

/// ...and on a moving scene.
const MOVING_BASE_LEAD: f64 = 14.0;

/// Further lead at full reliance...
const RELIANCE_LEAD: f64 = 12.0;

/// ...and at the deepest low-rate guard.
const LOW_RATE_LEAD: f64 = 6.0;

/// One frame interval of `frame_rate`, in seconds.
pub(super) fn nominal_dt(frame_rate: FrameRate) -> f64 {
    f64::from(frame_rate.den.max(1)) / f64::from(frame_rate.num.max(1))
}

/// Combined temporal-unit CBR bucket (`S0 + S1 [+ S2]` together) drained at the
/// total target bitrate, enforcing stream-level buffer compliance, tracking peak
/// temporal-unit size, and deciding the single-place upward `S0 -> S1 [-> S2]`
/// rate split ([`Self::plan_share`]).
#[derive(Debug, Clone)]
pub struct CombinedCbrBuffer {
    num_layers: u8,
    target_bps: u64,
    capacity_bits: f64,
    occupancy_bits: f64,
    nominal_dt: f64,
    layer_share_caps: [f64; MAX_SPATIAL_LAYERS],
    inter_layer_hit_rates: [f64; MAX_SPATIAL_LAYERS - 1],
    elapsed: f64,
    total_bits: u64,
    tu_count: u64,
    buffer_overflows: u64,
    peak_tu_bits: u64,
}

impl CombinedCbrBuffer {
    /// Create a combined CBR bucket for `config` at `frame_rate` over the
    /// spatial layers' nominal `shares`
    /// ([`crate::spatial::SpatialConfig::layer_rate_shares`]): each lower
    /// layer's share is its cap, and the top layer takes the rest plus the
    /// lower layers' unspent bits.
    #[must_use]
    pub fn with_share_caps(
        config: RateControlConfig,
        frame_rate: FrameRate,
        shares: &[f64],
    ) -> Self {
        let capacity_bits =
            (config.target_bps as f64 * f64::from(config.buffer_ms) / 1000.0).max(1.0);
        let mut layer_share_caps = [0.0; MAX_SPATIAL_LAYERS];
        layer_share_caps[..shares.len()].copy_from_slice(shares);
        Self {
            num_layers: shares.len() as u8,
            target_bps: config.target_bps,
            capacity_bits,
            occupancy_bits: 0.0,
            nominal_dt: nominal_dt(frame_rate),
            layer_share_caps,
            inter_layer_hit_rates: [INITIAL_INTER_LAYER_HIT_RATE; MAX_SPATIAL_LAYERS - 1],
            elapsed: 0.0,
            total_bits: 0,
            tu_count: 0,
            buffer_overflows: 0,
            peak_tu_bits: 0,
        }
    }

    /// Configure initial inter-layer hit-rate expectations for `inter_layer`
    /// (`0.0` in [`InterLayerMode::KeyOnly`] / [`InterLayerMode::Off`] where
    /// P-frames do not reference lower spatial layers).
    #[must_use]
    pub fn with_inter_layer(mut self, inter_layer: InterLayerMode) -> Self {
        if !inter_layer.active_on_inter_unit() {
            self.inter_layer_hit_rates = [0.0; MAX_SPATIAL_LAYERS - 1];
        }
        self
    }

    /// Untimed temporal units from now on are one frame of `frame_rate`
    /// apart (`Encoder::set_frame_rate`): the drain per unit follows.
    pub fn set_frame_rate(&mut self, frame_rate: FrameRate) {
        self.nominal_dt = nominal_dt(frame_rate);
    }

    /// Reconfigure target bitrate and buffer duration mid-stream.
    pub fn reconfigure(&mut self, config: RateControlConfig) {
        self.target_bps = config.target_bps;
        self.capacity_bits =
            (config.target_bps as f64 * f64::from(config.buffer_ms) / 1000.0).max(1.0);
        if self.occupancy_bits > self.capacity_bits {
            self.buffer_overflows += 1;
            self.occupancy_bits = self.capacity_bits;
        }
    }

    /// Update the smoothed inter-layer hit rate for enhancement step `step`
    /// (`0` = `S1` from `S0`, `1` = `S2` from `S1`).
    pub fn observe_step_inter_layer_hit_rate(
        &mut self,
        step: usize,
        inter_layer_area: u64,
        total_area: u64,
    ) {
        if total_area == 0 || step >= self.inter_layer_hit_rates.len() {
            return;
        }
        let hit = (inter_layer_area as f64 / total_area as f64).clamp(0.0, 1.0);
        let rate = &mut self.inter_layer_hit_rates[step];
        *rate += INTER_LAYER_HIT_EMA * (hit - *rate);
    }

    fn lower_share_floor(&self, spatial_id: u8) -> (f64, f64) {
        let cap = self.layer_share_caps[usize::from(spatial_id)];
        if self.num_layers <= 2 {
            (MIN_ADAPTIVE_BASE_SHARE.min(cap), LOW_RATE_SHARE_RAISE)
        } else {
            let ratio = if spatial_id == 0 {
                THREE_LAYER_S0_STATIC_FLOOR_RATIO
            } else {
                THREE_LAYER_S1_STATIC_FLOOR_RATIO
            };
            (
                (ratio * cap).min(cap),
                THREE_LAYER_LOW_RATE_RAISE_RATIO * cap,
            )
        }
    }

    /// Adaptive inter-frame share, budget scale factor, and optional finest
    /// quantizer floor for lower spatial layer `spatial_id` (`0` in 2-layer;
    /// `0` or `1` in 3-layer) relative to `spatial_id + 1`.
    #[must_use]
    pub fn plan_lower_layer_inter_constraints(
        &self,
        spatial_id: u8,
        static_fraction: f32,
        layer_pixels: usize,
        upper_inter_level: Option<u32>,
    ) -> (f64, f64, Option<u32>) {
        let s = usize::from(spatial_id);
        let cap = self.layer_share_caps[s];
        let static_scene = static_fraction >= STATIC_SCENE_FRACTION;
        let (static_floor, low_rate_raise) = self.lower_share_floor(spatial_id);
        let min_floor = if self.num_layers > 2 && !static_scene {
            let moving_ratio = if spatial_id == 0 {
                THREE_LAYER_S0_MOVING_FLOOR_RATIO
            } else {
                THREE_LAYER_S1_MOVING_FLOOR_RATIO
            };
            (moving_ratio * cap).min(cap)
        } else {
            static_floor
        };
        let active_fraction = (1.0 - f64::from(static_fraction)).clamp(0.0, 1.0);
        let nominal_bits_per_tu = self.target_bps as f64 * cap * self.nominal_dt;
        let bpp = nominal_bits_per_tu / (layer_pixels.max(1) as f64);
        let low_rate_guard =
            (LOW_RATE_GUARD_BPP / bpp.max(f64::MIN_POSITIVE) - 1.0).clamp(0.0, 1.0);
        let min_share = (min_floor + low_rate_raise * low_rate_guard).min(cap);

        let hit_rate = self.inter_layer_hit_rates[s.min(MAX_SPATIAL_LAYERS - 2)];
        let il_reliance =
            ((hit_rate - RELIANCE_HIT_RATE_START) / RELIANCE_HIT_RATE_SPAN).clamp(0.0, 1.0);
        let activity_weight = if static_scene {
            active_fraction * STATIC_ACTIVITY_WEIGHT
                + il_reliance
                + STATIC_LOW_RATE_ACTIVITY * low_rate_guard * active_fraction
        } else {
            active_fraction * MOVING_ACTIVITY_WEIGHT
                + il_reliance * MOVING_RELIANCE_WEIGHT
                + MOVING_LOW_RATE_ACTIVITY * low_rate_guard * active_fraction
        }
        .clamp(0.0, 1.0);
        let effective_share =
            (min_share + (cap - min_share) * activity_weight).clamp(min_share, cap);
        let budget_scale = (effective_share / cap).clamp(MIN_BASE_BUDGET_SCALE, 1.0);

        let lead = if il_reliance >= RELIANCE_FLOOR_LIMIT {
            None
        } else if static_scene {
            let motion = ((1.0 - f64::from(static_fraction))
                / (1.0 - f64::from(STATIC_SCENE_FRACTION)))
            .clamp(0.0, 1.0);
            let max_lead = if self.num_layers > 2 && spatial_id == 0 {
                STATIC_MAX_LEAD + THREE_LAYER_S0_STATIC_EXTRA_LEAD
            } else {
                STATIC_MAX_LEAD
            };
            Some(max_lead * motion)
        } else if self.num_layers > 2 {
            Some(if spatial_id == 0 {
                THREE_LAYER_S0_MOVING_LEAD
            } else {
                THREE_LAYER_S1_MOVING_LEAD
            })
        } else {
            Some(MOVING_BASE_LEAD)
        };
        let min_q = lead.zip(upper_inter_level).map(|(lead, q_up)| {
            let lead = lead + RELIANCE_LEAD * il_reliance + LOW_RATE_LEAD * low_rate_guard;
            q_up.saturating_sub(lead.round() as u32)
        });
        (effective_share, budget_scale, min_q)
    }

    /// Split unspent `S0` inter bits `u0` between `S1` (`r1`) and direct carry
    /// to `S2` (`u0 - r1`) in three-layer mode when `S2` is coded in the same TU,
    /// proportional to `S1`'s effective share vs `S2`'s share.
    #[must_use]
    pub fn split_s0_reallocation_for_s1(
        &self,
        u0: f64,
        s1_static_fraction: f32,
        s1_pixels: usize,
        s2_inter_level: Option<u32>,
    ) -> (f64, f64) {
        if u0 <= 0.0 || self.num_layers < 3 {
            return (u0.max(0.0), 0.0);
        }
        let (s1_eff, _, _) = self.plan_lower_layer_inter_constraints(
            1,
            s1_static_fraction,
            s1_pixels,
            s2_inter_level,
        );
        let s2_cap = self.layer_share_caps[2];
        let denom = (s1_eff + s2_cap).max(f64::MIN_POSITIVE);
        let r1 = (u0 * (s1_eff / denom)).clamp(0.0, u0);
        (r1, (u0 - r1).max(0.0))
    }

    /// One layer frame's share of the temporal unit: the single place the
    /// combined buffer's rate split is decided across 2 or 3 spatial layers.
    ///
    /// - Any enhancement layer (`spatial_id >= 1`) is bounded by
    ///   [`Self::remaining_tu_room`] after prior layers' spent bits; an inter
    ///   enhancement picture also receives `request.reallocated_bits` forfeited
    ///   by lower layers (`S0 -> S1 -> S2`).
    /// - An inter-layer enhancement key or repair picture (`S1` or `S2`)
    ///   anchors its quantizer to the immediately-lower layer (`S0` for `S1`,
    ///   `S1` for `S2`; [`enhancement_key_anchor`]).
    /// - Every lower layer (`S0` in 2-layer; `S0` and `S1` in 3-layer when the
    ///   layer above it is coded in this TU) gets its static-aware cap
    ///   ([`Self::plan_lower_layer_inter_constraints`]).
    #[must_use]
    pub(crate) fn plan_share(&self, request: &ShareRequest) -> LayerShare {
        let mut share = LayerShare::WHOLE;
        if request.spatial_id > 0 {
            share.room_bits =
                self.remaining_tu_room(request.interval, request.ceiling, request.prior_layer_bits);
            if request.from_lower_key {
                share.key_anchor = Some(enhancement_key_anchor(request));
                return share;
            }
            if !request.key && request.reallocated_bits > 0.0 {
                share.reallocated_bits = request.reallocated_bits;
            }
        }
        if !request.key
            && request.has_coded_upper_layer
            && request.inter_layer.active_on_key_unit()
            && request.enhancement_interval == 1
        {
            let upper_level = request.upper_inter_level.unwrap_or(
                request
                    .lower_quantizer
                    .saturating_add(ASSUMED_ENHANCEMENT_QUANTIZER_LEAD),
            );
            let (_, budget_scale, min_q) = self.plan_lower_layer_inter_constraints(
                request.spatial_id,
                request.static_fraction,
                request.layer_pixels,
                Some(upper_level),
            );
            share.budget_scale = budget_scale;
            share.min_inter_quantizer = min_q;
        }
        share
    }

    /// Unspent inter bits of lower layer `spatial_id` (`0` or `1`) to forfeit
    /// and pass upward (`S0 -> S1 -> S2`), including any `incoming_reallocated`
    /// bits `S1` received from `S0` that `S1` itself left unspent, preserving
    /// exact total drain `sum_s drain_s == total_bps * dt`.
    #[must_use]
    pub fn reallocate_unspent_lower_bits(
        &self,
        spatial_id: u8,
        nominal_budget: f64,
        incoming_reallocated: f64,
        actual_bits: u64,
    ) -> f64 {
        let s = usize::from(spatial_id);
        let cap = self.layer_share_caps[s];
        if nominal_budget <= 0.0 || cap <= 0.0 {
            return 0.0;
        }
        let (min_floor, _) = self.lower_share_floor(spatial_id);
        let max_own_forfeit = ((1.0 - min_floor / cap) * nominal_budget).max(0.0);
        let max_reallocate = max_own_forfeit + incoming_reallocated.max(0.0);
        (nominal_budget + incoming_reallocated.max(0.0) - actual_bits as f64)
            .clamp(0.0, max_reallocate)
    }

    /// Remaining bits available in the current temporal unit before the
    /// combined buffer exceeds `ceiling * capacity_bits` after draining
    /// `target_bps * dt` and accounting for `already_spent_tu_bits`.
    #[must_use]
    pub fn remaining_tu_room(
        &self,
        interval: Option<f64>,
        ceiling: f64,
        already_spent_tu_bits: u64,
    ) -> f64 {
        let eff_ceiling = if ceiling > 0.0 { ceiling } else { 1.0 };
        let room_tu = eff_ceiling * self.capacity_bits - self.drained_occupancy(interval);
        (room_tu - already_spent_tu_bits as f64).max(1.0)
    }

    /// Whether adding `tu_bits` on a TU of duration `interval` seconds would
    /// exceed `ceiling * capacity_bits` after draining `target_bps * dt`.
    #[must_use]
    pub fn would_exceed_ceiling(&self, tu_bits: u64, interval: Option<f64>, ceiling: f64) -> bool {
        if ceiling <= 0.0 {
            return false;
        }
        self.drained_occupancy(interval) + tu_bits as f64 > ceiling * self.capacity_bits
    }

    /// Whether `tu_bits` (a prediction, so fractional) on a TU of duration
    /// `interval` would overflow the strict-CBR buffer.
    #[must_use]
    pub fn would_overflow(&self, tu_bits: f64, interval: Option<f64>) -> bool {
        self.drained_occupancy(interval) + tu_bits > self.capacity_bits
    }

    /// Occupancy after a TU of duration `interval` drains at the target rate.
    fn drained_occupancy(&self, interval: Option<f64>) -> f64 {
        let dt = interval.unwrap_or(self.nominal_dt).max(0.0);
        (self.occupancy_bits - self.target_bps as f64 * dt).max(0.0)
    }

    /// Record a coded, dropped (`0` bits), or held (`0` bits) temporal unit.
    pub fn observe_tu(&mut self, tu_bits: u64, interval: Option<f64>, coded: bool) {
        let dt = interval.unwrap_or(self.nominal_dt).max(0.0);
        self.elapsed += dt;
        if coded {
            self.tu_count += 1;
            self.total_bits += tu_bits;
            self.peak_tu_bits = self.peak_tu_bits.max(tu_bits);
        }
        let next = (self.occupancy_bits + tu_bits as f64 - self.target_bps as f64 * dt).max(0.0);
        if next > self.capacity_bits {
            self.buffer_overflows += 1;
            self.occupancy_bits = self.capacity_bits;
        } else {
            self.occupancy_bits = next;
        }
    }

    /// Total target bitrate in bits/second.
    #[must_use]
    pub const fn target_bps(&self) -> u64 {
        self.target_bps
    }

    /// Fraction of the modeled receiver buffer currently occupied (`[0.0, 1.0]`).
    #[must_use]
    pub fn buffer_fullness(&self) -> f64 {
        (self.occupancy_bits / self.capacity_bits).clamp(0.0, 1.0)
    }

    /// Mean achieved bitrate across elapsed stream time.
    #[must_use]
    pub fn actual_bps(&self) -> f64 {
        if self.elapsed > 0.0 {
            self.total_bits as f64 / self.elapsed
        } else {
            0.0
        }
    }

    /// Total bits emitted across all temporal units.
    #[must_use]
    pub const fn total_bits(&self) -> u64 {
        self.total_bits
    }

    /// Number of coded temporal units observed.
    #[must_use]
    pub const fn coded_tus(&self) -> u64 {
        self.tu_count
    }

    /// Number of temporal units that overflowed `capacity_bits`.
    #[must_use]
    pub const fn buffer_overflows(&self) -> u64 {
        self.buffer_overflows
    }

    /// Largest single temporal unit (`S0 + S1 [+ S2]`) in bits observed so far.
    #[must_use]
    pub const fn peak_tu_bits(&self) -> u64 {
        self.peak_tu_bits
    }
}

/// What [`CombinedCbrBuffer::plan_share`] plans one layer frame's share from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShareRequest {
    /// Spatial layer (`0..=2`).
    pub spatial_id: u8,
    /// Planned as a key picture (`S0` key, or `S1`/`S2` key or repair picture).
    pub key: bool,
    /// True when `spatial_id >= 1` resets its temporal chain by predicting from
    /// `spatial_id - 1` (`KeyUnit` in `On`/`KeyOnly`, `LayerRepair` in `On`;
    /// false on `INTRA_ONLY_FRAME` in `Off` and `KeyOnly` `LayerRepair`).
    pub from_lower_key: bool,
    /// Whether `spatial_id + 1` is also coded in this temporal unit (so
    /// `spatial_id` acts as a capped lower layer).
    pub has_coded_upper_layer: bool,
    /// `spatial.inter_layer`.
    pub inter_layer: InterLayerMode,
    /// `spatial.enhancement_interval`.
    pub enhancement_interval: u32,
    /// This temporal unit's duration (`None`: the nominal one).
    pub interval: Option<f64>,
    /// Share of the combined buffer the unit may fill.
    pub ceiling: f64,
    /// Bits already coded by lower spatial layers `< spatial_id` in this TU.
    pub prior_layer_bits: u64,
    /// Quantizer of `spatial_id - 1` in this TU when planning an enhancement
    /// key/repair picture, or this layer's last quantizer when planning a
    /// lower layer before its upper layer has an `inter_level`.
    pub lower_quantizer: u32,
    /// Unspent bits reallocated upward to this layer on this TU.
    pub reallocated_bits: f64,
    /// Static fraction of the picture being planned.
    pub static_fraction: f32,
    /// Luma samples of this layer's picture.
    pub layer_pixels: usize,
    /// Inter quantizer level of `spatial_id + 1`, once it has coded an inter frame.
    pub upper_inter_level: Option<u32>,
}

/// An upper layer's inter quantizer assumed this far above the lower layer's
/// until the upper layer has coded an inter frame.
const ASSUMED_ENHANCEMENT_QUANTIZER_LEAD: u32 = 16;

/// A decimated `S1` key picture (`enhancement_interval > 1`) may code this
/// much finer than the same-instant `S0` key...
const DECIMATED_KEY_FINER: u32 = 12;

/// ...or this much coarser.
const DECIMATED_KEY_COARSER: u32 = 8;

/// A decimated `S1` with no inter level yet starts it this far above its key.
const DECIMATED_KEY_INTER_SEED: u32 = 8;

/// An inter-layer enhancement key of an undecimated layer codes at most this
/// much finer than the layer immediately below it.
pub(super) const KEY_MAX_FINER_THAN_BASE: u32 = 4;

fn enhancement_key_anchor(request: &ShareRequest) -> KeyAnchor {
    let lower_q = request.lower_quantizer;
    if request.enhancement_interval > 1 && request.inter_layer.active_on_key_unit() {
        KeyAnchor {
            min: lower_q.saturating_sub(DECIMATED_KEY_FINER),
            max: lower_q.saturating_add(DECIMATED_KEY_COARSER),
            seed_inter_offset: Some(DECIMATED_KEY_INTER_SEED),
        }
    } else {
        KeyAnchor {
            min: lower_q.saturating_sub(KEY_MAX_FINER_THAN_BASE),
            max: u32::MAX,
            seed_inter_offset: None,
        }
    }
}
