//! The engine's chroma policy: how finely chroma is quantised relative to
//! luma, and how chroma error is weighed against bits, for every codec.
//!
//! One policy, decided across codecs (docs/ARCHITECTURE.md, "Chroma
//! allocation"). It is expressed in a codec-independent unit, the H.26x QP
//! of a sample-domain quantiser step ("QP-equivalent": 6 per doubling of
//! the step), so each backend maps the same target to its own syntax:
//! H.264 `chroma_qp_index_offset`, HEVC/VVC chroma offsets and the VVC SPS
//! chroma QP table, AV1/AV2 `delta_q_u/v`, VP9 `delta_q_uv`.
//!
//! - **Step target** ([`chroma_q`]): chroma follows luma's step up to QP-eq
//!   [`FOLLOW_UNTIL_Q`], then gets finer by half a QP per luma QP, to
//!   [`MAX_FINER_Q`] finer from QP-eq 42 on. This is the JVET SDR common test
//!   conditions' chroma QP map (`QpInValCb 17 22 34 42`, `QpOutValCb 17 23 35
//!   39`, also `VVenC`'s and VTM's default), without its one-QP coarser bump
//!   below QP 36. It sits in the middle of the reference encoders at their
//!   real-time defaults: SVT-AV1, libaom, libvpx and AVM code chroma at the
//!   luma qindex (0 finer); `VVenC` with its default QPA about 0-2 finer;
//!   x265 (HEVC Table 8-10, offset 0) 3-6 finer and x264 (Table 8-15,
//!   offset 0) 4-8 finer at QP 37-45. The registered `chroma.offset`
//!   shifts the curve; its default -1 (1 QP finer at every rate, so 1-4
//!   finer from QP 36 on) measured better than 0 in every codec screened.
//! - **Constant step ratio** (`chroma.policy` 2): chroma's step is luma's
//!   times `2^chroma.octaves` at every rate, the same ratio in every codec
//!   (each clamps it to its syntax: VP9's `delta_q_uv` stops at ±15
//!   qindex, about −0.3..−0.4 octave on the ladder). The codecs' own offsets
//!   had drifted apart in these units on the ladder's quantisers: H.264,
//!   HEVC and VVC −3 QP on their chroma tables (−0.5 below QP 30, −0.67 at
//!   QP 35, −1.33 at QP 45), AV1 −32 qindex (−0.6..−0.9, faded to 0 by
//!   noise), AV2 −16 (−0.67, to −1.17 with its coarse extra, ±0.67 by its
//!   error gap), VP9 −14 (−0.25..−0.38).
//! - **Error gap and adaptive weight** (policy 2 only, for the codecs that
//!   measure the previous frame's luma/chroma error ratio, AV1, VP9 and
//!   AV2): the step ratio moves by `chroma.gap_slope` octaves per dB that
//!   chroma was cleaner than luma beyond `chroma.gap_pivot` (finer above,
//!   coarser below, within [`GAP_LIMIT_OCTAVES`]), and chroma error is
//!   weighed by that ratio times `chroma.weight_adapt` instead of by the
//!   step. Both were AV2's own (`av2.chroma_delta_gap_slope` 2 qindex per
//!   dB, its step doubling every 24: 0.083 octave per dB; VP9's 3 per dB is
//!   about the same in octaves), worth 1 % BD-J in AV2 (free test
//!   2026-12-01); the H.26x backends measure no ratio, so they keep the
//!   constant ratio and the step weight.
//! - **Distortion weight** ([`distortion_weight`]): chroma squared error
//!   counts (`step_Y` / `step_C`)² times luma's against bits, so a finer
//!   chroma step is not traded away again by chroma's own decisions (HM,
//!   VTM and `VVenC` weigh chroma by `2^((QP_Y − QP_C)/3)`; libaom, SVT-AV1 and
//!   AVM by 1 at their equal steps).

use crate::params::{ChromaParams, ParamOverrides};

/// The policy as a backend applies it: `None` from [`ChromaPolicy::from_params`]
/// while `chroma.policy` is 0 (the codec keeps its own chroma settings).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChromaPolicy {
    /// QP-equivalent shift of the curve (positive is coarser chroma).
    offset: f64,
    /// How chroma's step follows luma's.
    curve: ChromaCurve,
    /// The error-gap shift and adaptive weight (policy 2; zero: off).
    feedback: ErrorFeedback,
}

/// How the previous frame's luma/chroma error ratio moves the policy.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ErrorFeedback {
    /// Octaves of chroma step per dB of luma/chroma PSNR gap beyond the pivot.
    gap_slope: f64,
    /// The gap (dB) at which the step ratio is unchanged.
    gap_pivot_db: f64,
    /// Chroma error weight per unit of `MSE_Y / MSE_C` (0: the step weight).
    weight_adapt: f64,
}

impl ErrorFeedback {
    const OFF: Self = Self {
        gap_slope: 0.0,
        gap_pivot_db: 0.0,
        weight_adapt: 0.0,
    };
}

/// Largest error-gap shift of the step ratio, octaves (AV2's ±16 qindex).
pub const GAP_LIMIT_OCTAVES: f64 = 2.0 / 3.0;

/// The shape of the policy's chroma step against luma's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChromaCurve {
    /// The CTC map ([`chroma_q`]), shifted by the offset.
    CtcMap,
    /// Luma's step shifted by the offset at every rate.
    Constant,
}

/// `chroma.policy` values.
const POLICY_CTC_MAP: f32 = 1.0;
const POLICY_CONSTANT: f32 = 2.0;

impl ChromaPolicy {
    /// The CTC-map policy shifted by `offset` QP-equivalents.
    #[must_use]
    pub fn ctc_map(offset: f64) -> Self {
        Self {
            offset,
            curve: ChromaCurve::CtcMap,
            feedback: ErrorFeedback::OFF,
        }
    }

    /// Chroma's step `2^octaves` times luma's at every rate, without
    /// error feedback.
    #[must_use]
    pub fn constant(octaves: f64) -> Self {
        Self {
            offset: octaves * Q_PER_OCTAVE,
            curve: ChromaCurve::Constant,
            feedback: ErrorFeedback::OFF,
        }
    }

    /// Whether the policy reads the previous frame's luma/chroma error
    /// ratio (`nc_encoder::plane_error_ratio`).
    #[must_use]
    pub fn reads_error_ratio(&self) -> bool {
        self.feedback.gap_slope > 0.0 || self.feedback.weight_adapt > 0.0
    }

    /// The policy for a frame whose previous frame's `MSE_Y / MSE_C` is
    /// `error_ratio`: the step ratio shifted by the error gap (unchanged
    /// before a ratio is measured).
    #[must_use]
    pub fn after_error_ratio(self, error_ratio: Option<f64>) -> Self {
        let Some(ratio) = error_ratio.filter(|_| self.feedback.gap_slope > 0.0) else {
            return self;
        };
        let gap_db = 10.0 * ratio.log10();
        let octaves = (-self.feedback.gap_slope * (gap_db - self.feedback.gap_pivot_db))
            .clamp(-GAP_LIMIT_OCTAVES, GAP_LIMIT_OCTAVES);
        Self {
            offset: self.offset + octaves * Q_PER_OCTAVE,
            ..self
        }
    }

    /// Chroma squared error's weight against luma's for steps `luma_step`
    /// and `chroma_step` (any one unit): the previous frame's error ratio
    /// times `chroma.weight_adapt` once one is measured, never below
    /// [`distortion_weight`] ([`crate::floored_adaptive_error_weight`]), else
    /// [`distortion_weight`].
    #[must_use]
    pub fn chroma_weight(&self, luma_step: f64, chroma_step: f64, error_ratio: Option<f64>) -> f64 {
        match error_ratio.filter(|_| self.feedback.weight_adapt > 0.0) {
            Some(ratio) => crate::floored_adaptive_error_weight(
                self.feedback.weight_adapt as f32,
                ratio,
                distortion_weight(luma_step, chroma_step),
            ),
            None => distortion_weight(luma_step, chroma_step),
        }
    }

    /// The adaptive weight's gain (`chroma.weight_adapt`; 0: the step weight).
    #[must_use]
    pub fn weight_adapt(&self) -> f32 {
        self.feedback.weight_adapt as f32
    }

    /// The policy of an encoder's parameters, if switched on.
    #[must_use]
    pub fn from_params(params: &ParamOverrides) -> Option<Self> {
        let chroma = ChromaParams::from_overrides(params);
        let nearest = |value: f32| (chroma.policy - value).abs() < 0.5;
        if nearest(POLICY_CONSTANT) {
            Some(Self {
                feedback: ErrorFeedback {
                    gap_slope: f64::from(chroma.gap_slope),
                    gap_pivot_db: f64::from(chroma.gap_pivot),
                    weight_adapt: f64::from(chroma.weight_adapt),
                },
                ..Self::constant(f64::from(chroma.octaves))
            })
        } else if nearest(POLICY_CTC_MAP) {
            Some(Self::ctc_map(f64::from(chroma.offset)))
        } else {
            None
        }
    }

    /// The policy's chroma QP-equivalent for luma QP-equivalent `luma_q`.
    #[must_use]
    pub fn chroma_q(&self, luma_q: f64) -> f64 {
        match self.curve {
            ChromaCurve::CtcMap => chroma_q(luma_q, self.offset),
            ChromaCurve::Constant => luma_q + self.offset,
        }
    }

    /// The policy's chroma step for luma step `luma_step` (H.264 sample
    /// step units, [`q_of_step`]).
    #[must_use]
    pub fn chroma_step(&self, luma_step: f64) -> f64 {
        let luma_q = q_of_step(luma_step);
        luma_step * 2f64.powf((self.chroma_q(luma_q) - luma_q) / Q_PER_OCTAVE)
    }

    /// How a codec with a fixed chroma QP table (H.264 Table 8-15, HEVC
    /// Table 8-10) realises the policy at luma QP `luma_q`: the chroma QP
    /// offset in `range` whose table chroma QP (`table_q`) is nearest the
    /// policy's, compared as steps.
    #[must_use]
    pub fn closest_qp_offset(
        &self,
        range: std::ops::RangeInclusive<i32>,
        luma_q: f64,
        table_q: impl Fn(i32) -> f64,
    ) -> i32 {
        let target = 2f64.powf(self.chroma_q(luma_q) / Q_PER_OCTAVE);
        closest_index(
            range,
            |offset| 2f64.powf(table_q(offset) / Q_PER_OCTAVE),
            target,
        )
    }

    /// How a codec with a qindex step table (AV1, VP9, AV2) realises the
    /// policy: the chroma delta in `range` whose step (`step`, at delta 0 the
    /// luma step) is nearest the policy's. `step_scale` is the table's step
    /// over the H.264 sample step [`q_of_step`] works in (8 for AV1/VP9).
    #[must_use]
    pub fn closest_step_delta(
        &self,
        range: std::ops::RangeInclusive<i32>,
        step_scale: f64,
        step: impl Fn(i32) -> f64,
    ) -> i32 {
        let target = self.chroma_step(step(0) / step_scale) * step_scale;
        closest_index(range, step, target)
    }
}

/// Luma QP-equivalent up to which chroma uses luma's step.
pub const FOLLOW_UNTIL_Q: f64 = 36.0;
/// Chroma QP-equivalent drop per luma QP above [`FOLLOW_UNTIL_Q`].
const FINER_SLOPE: f64 = 0.5;
/// Largest drop of chroma below luma, in QP-equivalent units.
pub const MAX_FINER_Q: f64 = 3.0;
/// H.264/HEVC quantiser step at QP 0 (`Qstep` doubles every 6 QP).
const STEP_AT_Q0: f64 = 0.625;
/// QP units per doubling of the step.
const Q_PER_OCTAVE: f64 = 6.0;

/// The policy's chroma QP-equivalent for luma QP-equivalent `luma_q`, plus
/// `offset` (the registered `chroma.offset`: positive is coarser chroma).
#[must_use]
pub fn chroma_q(luma_q: f64, offset: f64) -> f64 {
    let finer = ((luma_q - FOLLOW_UNTIL_Q) * FINER_SLOPE).clamp(0.0, MAX_FINER_Q);
    luma_q - finer + offset
}

/// QP-equivalent of a quantiser step in H.264/HEVC sample-domain units
/// (`Qstep`; AV1/VP9 8-bit `ac_q` / 8, AV2 likewise).
#[must_use]
pub fn q_of_step(step: f64) -> f64 {
    Q_PER_OCTAVE * (step / STEP_AT_Q0).log2()
}

/// The policy's chroma step for luma step `luma_step` (same units).
#[must_use]
pub fn chroma_step(luma_step: f64, offset: f64) -> f64 {
    let luma_q = q_of_step(luma_step);
    luma_step * 2f64.powf((chroma_q(luma_q, offset) - luma_q) / Q_PER_OCTAVE)
}

/// Offset into a monotone step table whose step is closest (in log domain)
/// to `target`: how a backend with a qindex table (AV1, VP9, AV2) realises
/// [`chroma_step`]. `step` gives the table's step at each index of `range`.
#[must_use]
pub fn closest_index(
    range: std::ops::RangeInclusive<i32>,
    step: impl Fn(i32) -> f64,
    target: f64,
) -> i32 {
    // Ties (a clamped table repeats its end steps) go to the index nearest
    // zero: the smallest offset that reaches the step.
    let distance = |i: i32| (step(i) / target).ln().abs();
    range
        .min_by(|&a, &b| {
            distance(a)
                .total_cmp(&distance(b))
                .then(a.abs().cmp(&b.abs()))
        })
        .expect("non-empty qindex range")
}

/// Weight of chroma squared error against luma's in decisions that trade
/// distortion for bits: (`luma_step` / `chroma_step`)².
#[must_use]
pub fn distortion_weight(luma_step: f64, chroma_step: f64) -> f64 {
    (luma_step / chroma_step).powi(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chroma_follows_luma_then_gets_up_to_three_finer() {
        for (luma, chroma) in [
            (20.0, 20.0),
            (36.0, 36.0),
            (38.0, 37.0),
            (42.0, 39.0),
            (51.0, 48.0),
        ] {
            assert!((chroma_q(luma, 0.0) - chroma).abs() < 1e-9, "QP {luma}");
        }
        assert!((chroma_q(42.0, 2.0) - 41.0).abs() < 1e-9);
    }

    #[test]
    fn steps_round_trip_through_qp_equivalents() {
        assert!((q_of_step(STEP_AT_Q0 * 2.0) - 6.0).abs() < 1e-9);
        let luma = STEP_AT_Q0 * 2f64.powf(42.0 / 6.0);
        let chroma = chroma_step(luma, 0.0);
        assert!((q_of_step(chroma) - 39.0).abs() < 1e-9);
        assert!((distortion_weight(luma, chroma) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn constant_policy_keeps_one_step_ratio_at_every_rate() {
        let policy = ChromaPolicy::constant(-0.5);
        for luma in [0.5, 8.0, 80.0] {
            let ratio = policy.chroma_step(luma) / luma;
            assert!((ratio - 0.5f64.sqrt()).abs() < 1e-9, "step {luma}");
        }
        assert!((policy.chroma_q(42.0) - 39.0).abs() < 1e-9);
    }

    #[test]
    fn error_gap_moves_the_step_ratio_within_its_limit() {
        let policy = ChromaPolicy {
            feedback: ErrorFeedback {
                gap_slope: 0.1,
                gap_pivot_db: 10.0,
                weight_adapt: 0.0,
            },
            ..ChromaPolicy::constant(-0.5)
        };
        assert_eq!(policy.after_error_ratio(None), policy);
        // Chroma 15 dB cleaner than luma: 5 dB beyond the pivot, half an octave finer.
        let cleaner = policy.after_error_ratio(Some(10f64.powf(1.5)));
        assert!((cleaner.chroma_q(30.0) - (30.0 - 6.0)).abs() < 1e-9);
        // 30 dB beyond the pivot: held at the limit.
        let far = policy.after_error_ratio(Some(10f64.powf(4.0)));
        assert!((far.chroma_q(30.0) - (30.0 - 3.0 - 4.0)).abs() < 1e-9);
    }

    #[test]
    fn closest_index_picks_the_nearest_step_in_log_domain() {
        let table = |i: i32| f64::from(i + 1);
        assert_eq!(closest_index(0..=9, table, 4.2), 3);
        assert_eq!(closest_index(0..=9, table, 100.0), 9);
    }
}
