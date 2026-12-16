//! Candidate ranking and pruning: the seed gate, rank bands, the exact-error
//! prune of cached candidates and the walk from the ranked winner.

use super::intra_choice::{Psy, ranking_distortion};
use super::measurer::{FORBIDDEN_STATS, Measurer};
use crate::backend::{CodecBackend, PredictionMode};
use crate::mv::Mv;
use crate::params::DecisionParams;
use crate::partition::Block;
use crate::rd_refine::{RdWalk, rd_refine_vector};
use crate::threshold_control::{Band, FrameEvidence, Tool};
use nc_dsp::{Filter, Variance};
use std::cell::Cell;

/// Speed heuristic (`decision.seed_refine_ratio`): which of the two
/// sub-sample seeds of the exact-filter ranking (the motion-search vector
/// and the best cheap vector) are refined. A seed whose whole-sample
/// distortion is more than `ratio` times the other's is ranked where it
/// stands: its refinement (up to eight bilinear evaluations) rarely ends
/// below the better seed's. VVC Default (chart clips, 60 f, CBR 600, P
/// pictures; docs/handoff/vvc.md "vvc-default-prune"): where the search
/// vector is at least 1.1 times the best cheap vector's distortion, its
/// refinement wins 1.2-5.6% of the leaves (unrefined 0%); below 0.9 times,
/// the refined cheap vector wins 0.5-3.5%. 0 refines both. VVC Default,
/// Jetson cycles (chart clips, 150 f, CBR 600) / L1 J (2026-11-14 draw,
/// 24 clips): 1.1 -1.6% / -0.09% [-0.19, +0.14], 2 -0.0% / -0.02%. Other
/// codecs not measured.
#[derive(Debug, Clone, Copy)]
pub(super) struct SeedGate {
    pub(super) ratio: f32,
}

impl SeedGate {
    /// Whether a seed of whole-sample `distortion` is refined against the
    /// other seed's distortion `other` (`None`: no other seed).
    pub(super) fn refines(self, distortion: f32, other: Option<f32>) -> bool {
        self.ratio <= 0.0 || other.is_none_or(|other| distortion <= self.ratio * other)
    }
}

/// Whether `list` holds `mv`. Candidate lists are a few vectors long and
/// where (or whether) a vector repeats depends on the content, so an
/// early-exit search mispredicts its exit about once per call; this scans
/// the whole list without branches.
pub(super) fn holds(list: &[Mv], mv: Mv) -> bool {
    list.iter().fold(false, |found, candidate| {
        found | (candidate.bits() == mv.bits())
    })
}

/// The cheapest of `candidates` (duplicates measured once) by `cost`, which
/// gives (cost, distortion) of a vector. Returns (cost, distortion, vector).
pub(super) fn rank(candidates: &[Mv], mut cost: impl FnMut(Mv) -> (f32, f32)) -> (f32, f32, Mv) {
    rank_with_stats(candidates, |_, mv| {
        let (c, d) = cost(mv);
        (c, d, Variance::default())
    })
    .0
}

/// [`rank`] for costs that also report the vector's residual statistics;
/// returns the winner and its statistics. `cost` also gets the index of the
/// vector's first occurrence, so callers can tell which part of the list
/// (e.g. the codec's cheap vectors at its start) the vector belongs to
/// without searching it.
pub(super) fn rank_with_stats(
    candidates: &[Mv],
    mut cost: impl FnMut(usize, Mv) -> (f32, f32, Variance),
) -> ((f32, f32, Mv), Variance) {
    let mut best: Option<((f32, f32, Mv), Variance)> = None;
    for (i, &mv) in candidates.iter().enumerate() {
        if holds(&candidates[..i], mv) {
            continue;
        }
        let (c, d, stats) = cost(i, mv);
        if best.is_none_or(|((b, _, _), _)| c < b) {
            best = Some(((c, d, mv), stats));
        }
    }
    best.expect("the zero vector is always a candidate")
}

/// Skips a sub-sample candidate's exact (codec-filter) prediction, about
/// 3K instructions for a 16x16 AV1 block, when its bilinear cost is already
/// above `margin` times the best exact cost so far
/// (`decision.exact_rank_margin`; 0, off, by default; Fast presets set it). The bilinear distortion
/// estimates the exact one closely, so a candidate far behind on it rarely
/// wins; measured effect at the parameter.
///
/// While a controller gathers evidence (`threshold_control.rs`) it also
/// notes the candidates just inside the margin in `band`.
pub(super) struct ExactPrune<'a> {
    pub(super) margin: f32,
    /// Candidates' bilinear distortions, where already measured.
    pub(super) known: &'a [(Mv, f32)],
    pub(super) band: Option<&'a RankBand>,
}

impl ExactPrune<'_> {
    fn known_distortion(&self, mv: Mv) -> Option<f32> {
        self.known
            .iter()
            .find(|(known, _)| *known == mv)
            .map(|&(_, distortion)| distortion)
    }

    fn skips(&self, mv: Mv, rate: f32, best_cost: Option<f32>) -> bool {
        self.margin > 0.0
            && best_cost.is_some_and(|best| {
                self.known_distortion(mv)
                    .is_some_and(|distortion| distortion + rate > self.margin * best)
            })
    }

    /// Notes an exact prediction of `mv` that cost `cost` against the best
    /// cost before it: a band run when its estimate's excess over that best
    /// was just inside the margin's (which must exceed 1 to prune at all).
    fn observe(&self, mv: Mv, rate: f32, best_cost: Option<f32>, cost: f32) {
        let (Some(band), Some(best)) = (self.band, best_cost) else {
            return;
        };
        let Some(distortion) = self.known_distortion(mv).filter(|_| best > 0.0) else {
            return;
        };
        let excess = (distortion + rate) / best - 1.0;
        if band.band.below(excess, self.margin - 1.0) {
            band.runs.set(band.runs.get() + 1);
            if cost < best {
                band.leader.set(Some(mv));
            }
        }
    }
}

/// One gated tool's outcome on a block (`threshold_control.rs`): its gate
/// value and threshold, and the vector only it found, if any.
#[derive(Debug, Clone, Copy)]
struct GateOutcome {
    value: f32,
    threshold: f32,
    found: Option<Mv>,
}

/// The decision's gated tools that ran on one block.
#[derive(Debug, Clone, Copy)]
pub(super) struct GateOutcomes {
    subpel: Option<GateOutcome>,
    probe: Option<GateOutcome>,
}

impl GateOutcomes {
    /// The gated tools' outcomes on a block of `area` samples at `lambda`
    /// whose search seed cost `start` (whole-sample distortion, then the
    /// refinement's): the refined seed `new` (when the seed was refined at
    /// all) and the probed vector `probed`. Kept out of line: only a
    /// controller asks for it.
    #[cold]
    #[inline(never)]
    pub(super) fn of(
        (seed_refined, new, search_mv, probed): (bool, Mv, Mv, Option<Mv>),
        (start, lambda, area): ((f32, f32), f32, f32),
        params: &DecisionParams,
    ) -> Self {
        let lambda_area = lambda * area;
        Self {
            subpel: seed_refined.then(|| GateOutcome {
                value: start.1 / lambda_area,
                threshold: params.codec_subpel_seed_lambdas,
                found: (new != search_mv).then_some(new),
            }),
            probe: (params.codec_fullpel_probe >= 0.5).then(|| GateOutcome {
                value: start.0 / lambda_area,
                threshold: params.codec_fullpel_probe_min_lambdas,
                found: probed,
            }),
        }
    }

    /// Records each tool that ran, won when its vector is `winner`.
    #[cold]
    #[inline(never)]
    pub(super) fn record(self, winner: Mv, evidence: &mut FrameEvidence) {
        for (tool, outcome) in [(Tool::Subpel, self.subpel), (Tool::Probe, self.probe)] {
            if let Some(o) = outcome {
                evidence.record_above(tool, o.value, o.threshold, o.found == Some(winner));
            }
        }
    }
}

/// The exact-rank margin's band evidence of one block: the exact
/// predictions whose estimate was just inside the margin, and the last of
/// them that took the lead, which wins if it is still the winner.
pub(super) struct RankBand {
    band: Band,
    runs: Cell<u32>,
    leader: Cell<Option<Mv>>,
}

impl RankBand {
    pub(super) fn new(band: Band) -> Self {
        Self {
            band,
            runs: Cell::new(0),
            leader: Cell::new(None),
        }
    }

    /// Adds the block's band runs to `evidence`, with a win when `winner`
    /// is the band candidate that last took the lead.
    #[cold]
    #[inline(never)]
    pub(super) fn report(&self, winner: Mv, evidence: &mut FrameEvidence) {
        let runs = self.runs.get();
        if runs > 0 {
            let won = self.leader.get() == Some(winner);
            evidence.add(Tool::Rank, u64::from(runs), u64::from(won));
        }
    }
}

/// The ranking entry of a pruned candidate: never the winner (the zero
/// vector, ranked first, is always finite).
const PRUNED: (f32, f32, Variance) = (f32::INFINITY, f32::INFINITY, FORBIDDEN_STATS);

/// [`rank_cached_exact`]'s cost of `mv` with residual `stats` (and, for an
/// exact sub-sample prediction, its `pixels` and their AC `energy` if
/// measured): distortion plus `rate`, plus the psy penalty while the
/// candidate can still win; an improving candidate becomes the cached best
/// and its pixels the backend's cached prediction.
// Always inlined: as a call it costs H.264 about 0.3% of its instructions
// (callgrind, H.264 Fast crowd 720p), more than its whole body.
#[inline(always)]
#[allow(
    clippy::inline_always,
    reason = "measured: a call costs more than the body"
)]
fn consider_exact<B: CodecBackend>(
    backend: &mut B,
    (block, mv, filter): (&Block, Mv, Filter),
    (measurer, psy, dc_weight): (&Measurer<'_>, Option<Psy>, f32),
    rate: f32,
    cached_best_cost: &mut Option<f32>,
    (stats, pixels, energy): (Variance, Option<&[u8]>, Option<u64>),
) -> (f32, f32, Variance) {
    let distortion = ranking_distortion::<B>(stats, block, dc_weight);
    let base = distortion + rate;
    // The penalty is never negative: a candidate already at or above
    // the best cost cannot win, so its prediction energy (a variance
    // pass, ~3% of P-frame instructions when always measured) is not
    // needed. The ranking is unchanged.
    let cost = match psy {
        Some(psy) if cached_best_cost.is_none_or(|best| base < best) => {
            let energy = energy.unwrap_or_else(|| measurer.prediction_energy(mv, pixels));
            base + psy.penalty(energy)
        }
        _ => base,
    };
    // Mirror rank's strict comparison, including first-candidate
    // and tie behavior; integer winners need no filtered cache.
    if cached_best_cost.is_none_or(|best| cost < best) {
        *cached_best_cost = Some(cost);
        if let Some(pixels) = pixels {
            backend.cache_exact_luma(block, mv, filter, pixels, stats);
        }
    }
    (cost, distortion, stats)
}

/// [`rank_with_stats`] by exact cost ([`consider_exact`]), caching the
/// improving candidates' exact pixels in the backend in that same order. The
/// first `cheap` candidates are the codec's cheap vectors (rate scale 1).
/// With `GATHER`, `prune` notes the margin's band evidence.
pub(super) fn rank_cached_exact<B: CodecBackend, const GATHER: bool>(
    backend: &mut B,
    block: &Block,
    (measurer, psy, dc_weight): (&Measurer<'_>, Option<Psy>, f32),
    candidates: &[Mv],
    (cheap, filter, lambda, new_rate_scale): (usize, Filter, f32, f32),
    prune: &ExactPrune<'_>,
    mut stats_and_energy: impl FnMut(Mv) -> (Variance, Option<u64>),
) -> ((f32, f32, Mv), Variance) {
    let mode_bits = backend.inter_mode_pricer(block);
    let mut cached_best_cost = None;
    rank_with_stats(candidates, |i, mv| {
        let bits = mode_bits(backend, block, mv);
        let scale = if i < cheap { 1.0 } else { new_rate_scale };
        let rate = lambda * scale * bits;
        let exact = !mv.is_full_pel() && measurer.allows(mv);
        if exact && prune.skips(mv, rate, cached_best_cost) {
            return PRUNED;
        }
        let best_before = cached_best_cost;
        let mut consider = |stats: Variance, pixels: Option<&[u8]>, energy: Option<u64>| {
            consider_exact(
                backend,
                (block, mv, filter),
                (measurer, psy, dc_weight),
                rate,
                &mut cached_best_cost,
                (stats, pixels, energy),
            )
        };
        if exact {
            let ranked = measurer.with_exact_prediction(mv, filter, |stats, pixels, energy| {
                consider(stats, Some(pixels), energy)
            });
            if GATHER {
                prune.observe(mv, rate, best_before, ranked.0);
            }
            ranked
        } else {
            let (stats, energy) = stats_and_energy(mv);
            consider(stats, None, energy)
        }
    })
}

/// The walk of `decision.winner_walk_steps` (`None` when 0).
pub(super) fn winner_walk(params: &DecisionParams) -> Option<RdWalk> {
    let steps = params.winner_walk_steps.round() as usize;
    (steps > 0).then_some(RdWalk {
        square: params.winner_walk_square >= 0.5,
        steps,
    })
}

/// The ranking's winner `start` (with its statistics) walked to the best of
/// its quarter-sample neighbours by distortion + `rate_lambda` · bits on the
/// codec's exact prediction (`decision.winner_walk_*`); the start's own rate
/// is `start_lambda` · bits, as the ranking priced it (a cheap vector's
/// unscaled).
///
/// Why: the seeds (the search vector and the best cheap vector) are refined
/// before the ranking, on bilinear distortion alone, under the seed gates and
/// move biases; the vector that wins the exact ranking, often a cheap
/// (neighbour) vector, is never refined. On VC-1K phone calls our H.264 coded
/// 59 % whole-sample vectors where x264 codes 14 %; walking the winner's
/// neighbours recovered as much as an x264-style coded-cost walk did
/// (docs/handoff/rd-depth.md). The walk leaves the psy term out, as the seed
/// refinement does: with it, the smoother sub-sample predictions lose to the
/// whole-sample copy and the walk recovers about a third of the gain (VC-1K
/// worst six, fixed QP: J -0.4 % against -1.5 %). The returned cost keeps the
/// start's psy penalty, so intra is weighed against the same scale as before.
pub(super) fn walk_winner<B: CodecBackend>(
    backend: &mut B,
    block: &Block,
    (measurer, filter, dc_weight): (&Measurer<'_>, Filter, f32),
    (start_lambda, rate_lambda, walk): (f32, f32, RdWalk),
    (start, start_stats): ((f32, f32, Mv), Variance),
) -> ((f32, f32, Mv), Variance) {
    let start_rate = start_lambda * backend.mode_bits(block, &PredictionMode::Inter(start.2));
    let start_walk_cost = start.1 + start_rate;
    // The start's psy penalty (0 without the term).
    let psy_penalty = start.0 - start_walk_cost;
    let mut best = ((start_walk_cost, start.1, start.2), start_stats);
    let mut cached_best_cost = Some(start_walk_cost);
    rd_refine_vector(start.2, start_walk_cost, walk, |mv| {
        if !measurer.allows(mv) {
            return None;
        }
        let rate = rate_lambda * backend.mode_bits(block, &PredictionMode::Inter(mv));
        let (cost, distortion, stats) = if B::CACHE_EXACT_LUMA {
            let mut consider = |stats: Variance, pixels: Option<&[u8]>| {
                consider_exact(
                    backend,
                    (block, mv, filter),
                    (measurer, None, dc_weight),
                    rate,
                    &mut cached_best_cost,
                    (stats, pixels, None),
                )
            };
            if mv.is_full_pel() {
                consider(measurer.measure(mv), None)
            } else {
                measurer.with_exact_prediction(mv, filter, |stats, pixels, _| {
                    consider(stats, Some(pixels))
                })
            }
        } else if B::CACHE_UNWEIGHTED_LUMA && !mv.is_full_pel() {
            measurer.with_exact_prediction(mv, filter, |stats, pixels, _| {
                let distortion = ranking_distortion::<B>(stats, block, dc_weight);
                let cost = distortion + rate;
                if cost < best.0.0 {
                    backend.cache_exact_luma(block, mv, filter, pixels, stats);
                }
                (cost, distortion, stats)
            })
        } else {
            let stats = measurer.measure_exact(mv, filter);
            let distortion = ranking_distortion::<B>(stats, block, dc_weight);
            (distortion + rate, distortion, stats)
        };
        if cost < best.0.0 {
            best = ((cost, distortion, mv), stats);
        }
        Some(cost)
    });
    let ((cost, distortion, mv), stats) = best;
    ((cost + psy_penalty, distortion, mv), stats)
}
