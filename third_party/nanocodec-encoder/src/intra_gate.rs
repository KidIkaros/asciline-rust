//! The shared gate on intra candidates: whether a finer intra size (H.264
//! `I_NxN`, HEVC `PART_NxN`) or intra prediction at all (DC intra in an
//! inter block) is tried, from a cheap estimate of what the candidate it
//! would replace already costs.
//!
//! Why one gate: a finer intra size or an intra trial can only pay where
//! the current choice is expensive, and what "expensive" means follows the
//! quantiser: the trial must save more than the extra signalling it brings,
//! and signalling is priced in λ. A threshold in λ per sample therefore
//! admits the same share of blocks at every rate and on every content
//! contrast, where a fixed threshold, tuned at one QP, shuts finer intra out
//! of dark or low-contrast video and over-admits it at fine quantisers
//! (docs/analysis/perceptual-feature-audit-2026-11-30.md §3.4: H.264
//! medium's fixed `I_NxN` gates lose about 0.5 against their λ-scaled form at
//! the same multiple). Speed presets then differ only in the multiple: a
//! higher multiple tries fewer candidates (faster), a lower one more.
//!
//! The estimate is always the codec's own cheapest measure of the coarser
//! choice's cost, in its own cost domain, and λ is that domain's λ:
//! - H.264 `I_NxN`: the best `Intra_16x16` prediction's SATD against the
//!   SATD-domain λ (`decision.intra_split_lambdas`);
//! - HEVC `PART_NxN`: the 2Nx2N CU's rate-distortion cost against the
//!   squared-error λ (`decision.intra_split_lambdas`);
//! - the engine's DC-intra-in-inter trial: the best inter residual's
//!   variance (plus its DC error) against the decision λ
//!   (`decision.intra_gate_lambdas`).
//!
//! The fixed form stays selectable, and is the default where a codec had
//! one (`h264.intra*_gate_satd`, `decision.intra_gate_variance`), until the
//! per-rung multiples are screened; a gate the frame's syntax or preset
//! leaves out (`h264.intra8x8` below 2 in P slices, `hevc.intra_nxn` 0) is
//! closed.

/// When an intra candidate is tried, per sample of the block it covers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IntraGate {
    /// Tried where the estimate exceeds this many λ per sample.
    Lambdas(f32),
    /// Tried where the estimate exceeds this value per sample, at every λ
    /// (the legacy form, kept until the multiples are screened).
    Fixed(f32),
    /// Never tried.
    Closed,
}

impl IntraGate {
    /// The gate of a parameter pair: `lambdas` λ per sample where positive,
    /// else the `fixed` threshold (each codec's registered parameters keep
    /// this "positive multiple replaces the fixed value" convention).
    #[must_use]
    pub fn new(lambdas: f32, fixed: f32) -> Self {
        if lambdas > 0.0 {
            Self::Lambdas(lambdas)
        } else {
            Self::Fixed(fixed)
        }
    }

    /// This gate where the candidate exists, closed where it does not.
    #[must_use]
    pub fn open_if(self, available: bool) -> Self {
        if available { self } else { Self::Closed }
    }

    /// This gate with its λ multiple times `scale`: a key frame's gate
    /// (`decision.intra_split_key_scale`). A key is one frame in many and
    /// the frames after it inherit its blocks, so it can afford to try the
    /// finer sizes on more of them. The fixed form has no multiple and
    /// stays as it is.
    #[must_use]
    pub fn scaled(self, scale: f32) -> Self {
        match self {
            Self::Lambdas(multiple) => Self::Lambdas(multiple * scale),
            other => other,
        }
    }

    /// Whether the candidate may be tried at all.
    #[must_use]
    pub fn is_open(self) -> bool {
        self != Self::Closed
    }

    /// The threshold per sample at `lambda` (infinite when closed).
    #[must_use]
    pub fn threshold(self, lambda: f32) -> f32 {
        match self {
            Self::Lambdas(multiple) => multiple * lambda,
            Self::Fixed(value) => value,
            Self::Closed => f32::INFINITY,
        }
    }

    /// Whether a block of `samples` whose estimate is `estimate` tries the
    /// candidate at `lambda`: the estimate reaches the threshold (the finer
    /// intra sizes' gates).
    #[must_use]
    pub fn admits(self, estimate: f32, samples: f32, lambda: f32) -> bool {
        estimate >= self.threshold(lambda) * samples
    }

    /// As [`IntraGate::admits`], but only strictly above the threshold: the
    /// DC-intra-in-inter gates, where a zero gate (HEVC) must still leave
    /// out blocks whose inter residual is zero, which no intra beats.
    #[must_use]
    pub fn admits_above(self, estimate: f32, samples: f32, lambda: f32) -> bool {
        estimate > self.threshold(lambda) * samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_positive_multiple_replaces_the_fixed_threshold() {
        assert_eq!(IntraGate::new(0.5, 16.0), IntraGate::Lambdas(0.5));
        assert_eq!(IntraGate::new(0.0, 16.0), IntraGate::Fixed(16.0));
    }

    #[test]
    fn scaling_moves_only_the_lambda_form() {
        assert_eq!(IntraGate::Lambdas(0.6).scaled(0.5), IntraGate::Lambdas(0.3));
        assert_eq!(IntraGate::Fixed(16.0).scaled(0.5), IntraGate::Fixed(16.0));
        assert_eq!(IntraGate::Closed.scaled(0.5), IntraGate::Closed);
    }

    #[test]
    fn the_lambda_form_follows_the_quantiser_and_the_fixed_form_does_not() {
        let scaled = IntraGate::Lambdas(2.0);
        let fixed = IntraGate::Fixed(20.0);
        for lambda in [1.0, 10.0, 100.0] {
            assert_eq!(scaled.threshold(lambda), 2.0 * lambda);
            assert_eq!(fixed.threshold(lambda), 20.0);
        }
        // 64 samples at λ 10: threshold 20 per sample, 1280 in all.
        assert!(!scaled.admits(1279.0, 64.0, 10.0));
        assert!(scaled.admits(1280.0, 64.0, 10.0));
        assert!(!scaled.admits_above(1280.0, 64.0, 10.0));
        assert!(scaled.admits_above(1281.0, 64.0, 10.0));
    }

    #[test]
    fn a_closed_gate_admits_nothing_and_a_zero_gate_above_admits_all_but_free_blocks() {
        let closed = IntraGate::Fixed(0.0).open_if(false);
        assert!(!closed.is_open());
        assert!(!closed.admits(f32::MAX, 1.0, 1.0));
        assert!(!closed.admits_above(f32::MAX, 1.0, 1.0));
        let zero = IntraGate::Fixed(0.0).open_if(true);
        assert!(zero.is_open());
        assert!(zero.admits(0.0, 64.0, 5.0));
        assert!(zero.admits_above(1.0, 64.0, 5.0));
        assert!(!zero.admits_above(0.0, 64.0, 5.0));
    }
}
