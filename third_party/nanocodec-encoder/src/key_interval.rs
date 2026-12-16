//! The key interval as a feature of key-frame settings: `ln(N / 300)`, with
//! `N` the frames the key serves until the next scheduled key.
//!
//! Why: a key's value scales with the frames that predict from it, and the
//! CPU of its searches amortises over them, so a key-frame setting tuned for
//! one interval is wrong at another (owner, 2026-11-22: at least 150- and
//! 300-frame intervals are considered in every key decision). Settings that
//! read this feature take it as one term of a linear function whose weight is
//! 0 by default (today's constant setting), so default streams are unchanged:
//! `rate.fixed_qp_key_ln_interval` (the fixed-QP key quantizer). The
//! interval terms of the key's quality requirement, its bit budget, the key
//! RD search's margin and the key effort classes were never screened nor
//! shipped and were removed 2026-12-03 (`docs/handoff/uniform-settings.md`
//! "Dormant parameters").
//!
//! `N` is the key period: every key restarts the schedule (`key_clock.rs`), so
//! each key serves the period until the next scheduled one (a later requested
//! or scene-cut key cannot be foreseen). A stream with no scheduled key
//! (intra refresh, an infinite period) counts as [`OPEN_GOP_SECONDS`].
//!
//! Sign convention: a positive weight puts more into keys of longer
//! intervals (finer, larger, more searched) and less into shorter ones. A
//! term never turns a gate or a search on or off; it only moves a setting
//! that is already on.

/// The interval the constant settings were tuned at (10 s at 30 fps, the
/// BD-rate sweeps' key period): the feature is 0 there.
const REFERENCE_FRAMES: f64 = 300.0;
/// An open-ended GOP (no scheduled key, or intra refresh) counts as this
/// many seconds of frames.
const OPEN_GOP_SECONDS: f64 = 10.0;

/// `ln(N / REFERENCE_FRAMES)` for a key period of `period` frames at `fps`
/// (0 or `u32::MAX`: open-ended, [`OPEN_GOP_SECONDS`] of frames).
pub(crate) fn ln_interval(period: u64, fps: f64) -> f64 {
    let frames = if period == 0 || period >= u64::from(u32::MAX) {
        OPEN_GOP_SECONDS * fps
    } else {
        period as f64
    };
    (frames.max(1.0) / REFERENCE_FRAMES).ln()
}

/// QP units (6 per octave of quantizer step) a key's setting moves finer:
/// `constant` plus `per_ln_interval` per unit of `ln` (exactly `constant`
/// at weight 0).
pub(crate) fn finer_qp(constant: f64, per_ln_interval: f64, ln: f64) -> f64 {
    if per_ln_interval == 0.0 {
        constant
    } else {
        constant + per_ln_interval * ln
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_at_the_reference_interval() {
        assert_eq!(ln_interval(300, 30.0), 0.0);
    }

    #[test]
    fn open_ended_gops_count_as_ten_seconds() {
        assert_eq!(ln_interval(0, 30.0), 0.0);
        assert_eq!(ln_interval(u64::MAX, 30.0), 0.0);
        assert!((ln_interval(150, 30.0) - 0.5f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn finer_qp_is_the_constant_at_weight_zero() {
        assert_eq!(finer_qp(2.0, 0.0, 5.0), 2.0);
        assert_eq!(finer_qp(2.0, 1.0, 0.5f64.ln()), 2.0 + 0.5f64.ln());
    }
}
