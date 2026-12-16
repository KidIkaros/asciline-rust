//! The rate-control misprediction watch: every coded frame's bits against the
//! controller's own prediction for it, flagging gross misses.
//!
//! A frame coded far from what its model predicted (a layered stream's first
//! base frame at 8.8x its prediction, a frame after a key at 4-5x: measured
//! 2026-12-05, H.264 medium, 500 kbps, `docs/handoff/rate-control.md`) moves
//! the buffer by a large share of its capacity and leaves tens of frames
//! coarser while the debt is repaid. Such streams must not be judged or used
//! as training data unknowingly, so the watch counts them and the CLI prints
//! a loud line for each (`nanocodec` `rate_warning.rs`) and can fail the run
//! (`rate.fail_on_misprediction`).
//!
//! Diagnostic only: nothing the controller plans reads it, so streams are
//! unchanged by it.

use crate::params::RateParams;

/// How many flagged frame indices the summary keeps (the count is exact).
pub const MISPREDICTION_FRAMES_KEPT: usize = 32;

/// One frame coded far from its prediction (the frame itself is the one
/// whose metadata carries it). Bits are u32: a frame of 4 Gbit is out of
/// any level's range, and the frame metadata stays small.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateMisprediction {
    /// Bits the controller's model predicted at the frame's quantizer.
    pub predicted_bits: u32,
    /// Bits of the frame's first coding.
    pub coded_bits: u32,
    /// Bits of the coding kept (differs after a re-code).
    pub kept_bits: u32,
}

impl RateMisprediction {
    /// Coded over predicted bits (above 1 is an overshoot).
    #[must_use]
    pub fn ratio(&self) -> f64 {
        f64::from(self.coded_bits) / f64::from(self.predicted_bits.max(1))
    }
}

/// The watch's verdict over the stream so far.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MispredictionSummary {
    /// Frames flagged.
    pub count: u64,
    /// The largest miss as a factor of at least 1 (an undershoot to a third
    /// is 3), 1 with none.
    pub worst_factor: f64,
    /// The first [`MISPREDICTION_FRAMES_KEPT`] flagged frames.
    pub frames: Vec<u64>,
    /// `rate.fail_on_misprediction`: the caller should fail a run with any.
    pub fail_requested: bool,
}

impl MispredictionSummary {
    /// Fold `other` (another spatial layer's verdict) into this one.
    pub fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.worst_factor = self.worst_factor.max(other.worst_factor);
        self.frames.extend_from_slice(&other.frames);
        self.frames.sort_unstable();
        self.frames.dedup();
        self.frames.truncate(MISPREDICTION_FRAMES_KEPT);
        self.fail_requested |= other.fail_requested;
    }
}

/// The band a frame's bits must stay in around its prediction.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Band {
    /// Factor over or under the prediction that is flagged.
    factor: f64,
    /// Smallest miss flagged, in frame intervals of the target rate: a
    /// tenfold miss on a frame of a few hundred bits moves nothing.
    min_gap_frames: f64,
}

/// The per-stream watch the controller feeds each coded frame.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MispredictionWatch {
    band: Band,
    summary: MispredictionSummary,
    latest: Option<RateMisprediction>,
}

impl MispredictionWatch {
    pub(crate) fn of(params: &RateParams) -> Self {
        Self {
            band: Band {
                factor: f64::from(params.mispredict_factor),
                min_gap_frames: f64::from(params.mispredict_min_gap),
            },
            summary: MispredictionSummary {
                worst_factor: 1.,
                fail_requested: params.fail_on_misprediction >= 0.5,
                ..MispredictionSummary::default()
            },
            latest: None,
        }
    }

    /// Judge frame `frame`, its first coding predicted at `predicted`
    /// bits and coded in `coded` (the coding kept: `kept` bits), where the
    /// target drains `frame_bits` per frame interval; the verdict is
    /// [`Self::latest`].
    pub(crate) fn observe(
        &mut self,
        frame: u64,
        (predicted, coded): (f64, u64),
        kept: u64,
        frame_bits: f64,
    ) {
        let predicted = predicted.max(1.);
        let coded_f = coded as f64;
        let factor = (coded_f / predicted).max(predicted / coded_f.max(1.));
        let gap = (coded_f - predicted).abs();
        self.latest = (factor > self.band.factor && gap > self.band.min_gap_frames * frame_bits)
            .then(|| RateMisprediction {
                predicted_bits: saturate_u32(predicted.round()),
                coded_bits: saturate_u32(coded_f),
                kept_bits: saturate_u32(kept as f64),
            });
        if self.latest.is_some() {
            let summary = &mut self.summary;
            summary.count += 1;
            summary.worst_factor = summary.worst_factor.max(factor);
            if summary.frames.len() < MISPREDICTION_FRAMES_KEPT {
                summary.frames.push(frame);
            }
        }
    }

    /// Forget the latest frame's flag: the frame now passing (held,
    /// dropped or a coded repeat) had no forecast.
    pub(crate) fn clear_latest(&mut self) {
        self.latest = None;
    }

    /// The latest frame's flag, `None` when it was within the band.
    pub(crate) const fn latest(&self) -> Option<RateMisprediction> {
        self.latest
    }

    pub(crate) fn summary(&self) -> &MispredictionSummary {
        &self.summary
    }
}

/// `bits` as u32, saturating (frames never get near the bound).
fn saturate_u32(bits: f64) -> u32 {
    bits.min(f64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn watch() -> MispredictionWatch {
        MispredictionWatch::of(&RateParams::default())
    }

    #[test]
    fn flags_gross_overshoot_and_undershoot_only() {
        let mut w = watch();
        w.observe(0, (10_000., 25_000), 0, 16_000.);
        assert_eq!(w.latest(), None, "2.5x is inside the band");
        w.observe(1, (18_375., 161_752), 0, 16_000.);
        assert_eq!(w.latest().map(|m| m.coded_bits), Some(161_752));
        w.observe(2, (60_000., 10_000), 0, 16_000.);
        assert!(w.latest().is_some(), "a sixfold undershoot is flagged");
        assert_eq!(w.summary().count, 2);
        assert_eq!(w.summary().frames, vec![1, 2]);
        assert!(w.summary().worst_factor > 8.);
    }

    #[test]
    fn ignores_small_frames() {
        let mut w = watch();
        w.observe(0, (100., 2_000), 0, 16_000.);
        assert_eq!(w.latest(), None);
        assert_eq!(w.summary().count, 0);
    }
}
