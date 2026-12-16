//! Sub-sample finalists: the best few vectors a walk passes, refined further and
//! re-ranked by their exact (codec-filter) prediction error.

use super::QuarterStage;
use super::measurer::{Measurer, n_variance};
use super::refine::{RefineCost, walk_subpel};
use crate::backend::{CodecBackend, PredictionMode};
use crate::mv::Mv;
use crate::partition::Block;
use crate::quarter_predict::QuarterPredict;
use nc_dsp::{Filter, Variance};

/// Maximum number of sub-pel finalists re-ranked on the codec's exact filter
/// (`decision.exact_finalists`).
pub(super) const MAX_EXACT_FINALISTS: usize = 4;

/// Fixed-capacity sorted list of unique motion-vector finalists from
/// [`refine_subpel_finalists`].
pub(super) struct FinalistList {
    scores: [f32; MAX_EXACT_FINALISTS],
    mvs: [Mv; MAX_EXACT_FINALISTS],
    len: usize,
    cap: usize,
}

impl FinalistList {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            scores: [f32::INFINITY; MAX_EXACT_FINALISTS],
            mvs: [Mv::ZERO; MAX_EXACT_FINALISTS],
            len: 0,
            cap: cap.clamp(1, MAX_EXACT_FINALISTS),
        }
    }

    /// Adds `mv` at `score` (or lowers its score if listed), keeping the list
    /// sorted by score and at most `cap` long.
    pub(super) fn push(&mut self, score: f32, mv: Mv) {
        let slot = if let Some(pos) = self.mvs[..self.len].iter().position(|&m| m == mv) {
            if score >= self.scores[pos] {
                return;
            }
            pos
        } else if self.len < self.cap {
            self.len += 1;
            self.len - 1
        } else if score < self.scores[self.len - 1] {
            self.len - 1
        } else {
            return;
        };
        self.scores[slot] = score;
        self.mvs[slot] = mv;
        self.sift_up(slot);
    }

    /// Moves entry `i` towards the front while it scores below its predecessor.
    fn sift_up(&mut self, mut i: usize) {
        while i > 0 && self.scores[i] < self.scores[i - 1] {
            self.scores.swap(i, i - 1);
            self.mvs.swap(i, i - 1);
            i -= 1;
        }
    }

    /// Ensure the bilinear winner `winner` is present (and at index 0 if `cap == 1`).
    pub(super) fn ensure_winner(&mut self, winner: Mv, winner_cost: f32) {
        if self.cap == 1 {
            self.scores[0] = winner_cost;
            self.mvs[0] = winner;
            self.len = 1;
            return;
        }
        if !self.mvs[..self.len].contains(&winner) {
            if self.len < self.cap {
                self.mvs[self.len] = winner;
                self.scores[self.len] = winner_cost;
                self.len += 1;
            } else {
                self.mvs[self.len - 1] = winner;
                self.scores[self.len - 1] = winner_cost;
            }
            self.sift_up(self.len - 1);
        }
    }

    pub(super) fn entries(&self) -> (&[f32], &[Mv]) {
        (&self.scores[..self.len], &self.mvs[..self.len])
    }
}

/// Bilinear sub-sample refinement that also collects the top `cap` unique
/// finalists for exact-filter re-ranking (`decision.exact_finalists`).
/// Returns `(bilinear_best, finalists, searched)` where `searched` is `false`
/// when `start_distortion < skip_below`.
#[inline(never)]
pub(super) fn refine_subpel_finalists(
    start: (f32, f32, Mv),
    skip_below: f32,
    biases: (f32, f32, f32),
    stages: (QuarterStage, QuarterPredict),
    cap: usize,
    cost: impl RefineCost,
) -> ((f32, f32, Mv), FinalistList, bool) {
    let mut finalists = FinalistList::new(cap);
    let (best, searched) = walk_subpel(start, skip_below, biases, stages, cost, &mut finalists);
    if searched {
        finalists.ensure_winner(best.2, best.0);
    }
    (best, finalists, searched)
}

/// Maximum bilinear cost ratio (`score / best_bilinear_cost`) for a fractional
/// runner-up finalist to be re-evaluated on the codec's exact luma filter.
const EXACT_FINALIST_MARGIN: f32 = 1.15;

/// Re-rank the top bilinear finalists on the codec's exact luma filter and
/// cache the winning fractional prediction via [`CodecBackend::cache_exact_luma`].
#[inline(never)]
pub(super) fn rerank_exact_finalists<B: CodecBackend>(
    backend: &mut B,
    measurer: &Measurer<'_>,
    block: &Block,
    filter: Filter,
    lambda: f32,
    bilinear_best_cost: f32,
    (scores, mvs): (&[f32], &[Mv]),
    stats_of: &impl Fn(Mv) -> Variance,
) -> ((f32, f32, Mv), Variance) {
    let cache_luma = B::CACHE_EXACT_LUMA || B::CACHE_UNWEIGHTED_LUMA;
    let margin_limit = bilinear_best_cost * EXACT_FINALIST_MARGIN;
    let mut best: Option<(f32, f32, Mv, Variance)> = None;
    for (idx, (&score, &mv)) in scores.iter().zip(mvs).enumerate() {
        // Always evaluate the first finalist and any full-pel finalist (free);
        // prune fractional runner-ups whose bilinear score is far behind the winner.
        if idx > 0 && !mv.is_full_pel() && score > margin_limit {
            continue;
        }
        let rate = lambda * backend.mode_bits(block, &PredictionMode::Inter(mv));
        if mv.is_full_pel() {
            let stats = stats_of(mv);
            let distortion = n_variance::<B>(stats, block) as f32;
            let cost = distortion + rate;
            if best.is_none_or(|(bc, ..)| cost < bc) {
                best = Some((cost, distortion, mv, stats));
            }
        } else if cache_luma && measurer.allows(mv) {
            measurer.with_exact_prediction(mv, filter, |stats, pixels, _| {
                let distortion = n_variance::<B>(stats, block) as f32;
                let cost = distortion + rate;
                if best.is_none_or(|(bc, ..)| cost < bc) {
                    backend.cache_exact_luma(block, mv, filter, pixels, stats);
                    best = Some((cost, distortion, mv, stats));
                }
            });
        } else {
            let stats = measurer.measure_exact(mv, filter);
            let distortion = n_variance::<B>(stats, block) as f32;
            let cost = distortion + rate;
            if best.is_none_or(|(bc, ..)| cost < bc) {
                best = Some((cost, distortion, mv, stats));
            }
        }
    }
    let (c, d, mv, stats) = best.expect("non-empty finalist list");
    ((c, d, mv), stats)
}
