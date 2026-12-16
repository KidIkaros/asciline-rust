//! Per-block mode decision for inter frames.
//!
//! Follows SVT-AV1's real-time "light PD1" pass
//! (`docs/reference/svt-av1-m12-rtc.md` §3): the motion search vector is
//! refined to quarter-sample precision with SVT's fixed-stage search, then a
//! handful of candidates are ranked by the *variance* of their luma residual
//! (mean removed) plus λ·(signalling bits), and exactly one survivor goes on
//! to the transform. Candidates: the refined motion search result, the
//! vectors the codec can signal cheaply, the zero vector, and DC intra when
//! inter prediction is poor.
//!
//! Prediction here is luma only and approximate — whole samples copied,
//! sub-sample positions bilinear (libaom/SVT's `svf` kernels, nc-dsp) — and
//! identical for all three codecs: every one of them extends the reference
//! picture by replicating its edge samples. Codec-exact prediction (chroma,
//! the codec's interpolation filters) happens in the backend once the mode
//! is chosen.

use crate::backend::{CodecBackend, PredictionMode};
use crate::final_stage::{self, Finalists, InterFinalist};
use crate::labels::IntraTrialLabel;
use crate::mv::Mv;
use crate::params::DecisionParams;
use crate::partition::Block;
use crate::partition_plan::LeafStats;
use crate::refresh::RefreshWindow;
use crate::static_evidence::StaticEvidence;
use crate::threshold_control::{FrameEvidence, Tool};
use finalists::{MAX_EXACT_FINALISTS, refine_subpel_finalists, rerank_exact_finalists};
use intra_choice::{
    InterChoice, Psy, dc_error, final_intra_gate, intra_or_inter, ranking_distortion,
};
use measurer::FORBIDDEN_STATS;
use nc_analysis::preanalysis::PreAnalysis;
use nc_analysis::still::StillMap;
use nc_common::{Picture, Source};
use nc_dsp::{Dsp, Filter, Variance};
use ranking::{
    ExactPrune, GateOutcomes, RankBand, SeedGate, holds, rank, rank_cached_exact, rank_with_stats,
    walk_winner, winner_walk,
};
use refine::{
    BatchedCost, FrameQuarter, PresetQuarter, RateAfterDistortion, RefineCost, best_cheap_vector,
    best_integer_neighbor, effective_skip_no_refine, effective_subpel_seed_gate,
    exact_stats_and_energy, integer_probe_worth_trying, quarter_predict, refine_codec_seed,
    refine_codec_subpel, refine_subpel,
};
use std::cell::{Cell, RefCell};

mod compound;
pub(crate) use compound::{choose_compound_mode, choose_pair_merge, choose_primary_pair};
mod finalists;
mod intra_choice;
mod measurer;
mod ranking;
mod refine;
pub(crate) use measurer::{
    MeasureSetup, Measurer, is_square_leaf, leaf_area, leaf_extent, leaf_log2_min_side, n_variance,
    source_variance,
};
pub(crate) use refine::refined_vector;

// The decision's tunable thresholds are `DecisionParams` (`params.rs`); the
// notes below explain their hand-tuned defaults.
//
// `intra_gate_variance` (64): residual variance per luma sample above which
// DC intra is also tried. SVT skips intra in P frames unless motion search
// did badly (`skip_intra`, about 1.2 SAD per sample); a standard deviation
// of 8 is the equivalent per-block gate here.
// `skip_no_refine_lambdas` (0.25): residual variance, in λ per luma sample,
// below which the codec's skip vector ([`CodecBackend::skip_vector`])
// winning the candidate ranking is kept without sub-sample refinement.
// H.264 (crowd 720p, QP 36): 5.6M fewer instructions per frame and BD-rate
// -8.4% -> -8.7% vs openh264-baseline on the quick clips; 0.5 λ/sample
// breaks low-light (+24%), so 0.25.
// `subpel_move_bias`: a sub-sample step is taken only if it costs less than
// the current best divided by this. SVT's `bias_fp = 110` (moving off a
// position must win by 10%) is the legacy 1.1 that H.264, HEVC and VP9
// keep; the engine default is AV1's measured 1.0 (no margin).

/// The fixed-stage search: half-sample then quarter-sample crosses, in
/// quarter-sample units.
const SUBPEL_STEPS: [i16; 2] = [2, 1];

/// When the fixed-stage search runs its quarter-sample stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuarterStage {
    /// After every half-sample stage.
    Always,
    /// Only around a half-sample winner
    /// (`decision.subpel_quarter_needs_half_move`).
    AfterHalfMove,
    /// Never: vectors stop at half samples (`decision.subpel_half_only`).
    Never,
}

impl QuarterStage {
    fn of(params: &DecisionParams) -> Self {
        if params.subpel_half_only >= 0.5 {
            Self::Never
        } else if params.subpel_quarter_needs_half_move >= 0.5 {
            Self::AfterHalfMove
        } else {
            Self::Always
        }
    }

    /// Whether the quarter stage is skipped after a half stage that left
    /// the vector at `centre`, refined from `start`.
    fn skips(self, centre: Mv, start: Mv) -> bool {
        match self {
            Self::Always => false,
            Self::AfterHalfMove => centre == start,
            Self::Never => true,
        }
    }
}

/// Size of the pre-analysis statistics grid (8x8 luma blocks).
pub(crate) const PRE_ANALYSIS_BLOCK_LOG2: u8 = 3;
/// Whether `block` is static for coding: no cell of it changed beyond the
/// noise since the reference's source (the scene's flag). The planner's
/// static node, the static skip's offer (the early test's free gate) and
/// the RD split read it. Blocks reaching outside the analysed picture are
/// never static.
///
/// Not the refined rule ([`refined_static`]): that decides only the
/// refined fast path's own accept (`static_skip.rs` `refined_skip`). Read
/// by every reader in its place (2026-12-04), it took main's free early
/// offer from blocks the scene calls static but the coding's step does not
/// call refined, which then went through the full decision: about 0.5 M
/// instructions a T2 frame of extra coding work on a moving 1080p clip
/// (`frame_cost`, H.264 veryfast, `crowd_mot17_09`). Owner, 2026-12-04: "no
/// rules are absolute, the ultimate goal is to improve the speed/quality
/// frontier".
#[inline]
pub(crate) fn is_static<B: CodecBackend>(pre: &PreAnalysis, block: &Block) -> bool {
    let ((col, row), (columns, rows)) = analysis_cells::<B>(block);
    // Scene: did every cell of the block stay static against its
    // reference's source?
    pre.scene().all_static(col, row, columns, rows)
}

/// Whether `block` is refined background, the refined fast path's accept
/// (docs/handoff/static-detect.md "The static decision"): every 8x8 cell
/// of it refined, its reference already as good as this frame's quantizer
/// would make it (and on dark cells within a fraction of their mean luma,
/// its signed change within a fraction of its limit; `nc_analysis::
/// refined`; owner, 2026-12-03: static only on "fully refined" background,
/// "at the current QP"), the analysis' best vector zero on every 16x16
/// square it covers, and its left and top neighbours still
/// ([`neighbours_copied`]; `left_pending`: the blocks left of it are
/// zero-vector skips not written yet, a skip run's members). False where
/// the coding does not read the refined rule.
///
/// Whole-pool H.264 records (162 clips, rungs 300 and 800, medium,
/// referenced frames; truth: main's full path coded a zero-vector
/// zero-residual copy; `~/nanocodec-data/scratch/static-rule/pool-grid.txt`):
/// with the codec's skip vector zero, at 0.3 x step this rule calls 30.8 %
/// of the area static at precision 98.2 %, recall 49.7 %, J lost to its
/// mistakes 0.041 % (0.040 / 0.042 % on the two family halves). Without the
/// neighbours: 34.7 % at 0.197 %. With analysis-zero neighbours in their
/// place: 26.2 % at 0.088 %. The per-cell tests are read from flags
/// [`StaticEvidence`] computes once per coding.
#[inline]
pub(crate) fn refined_static<B: CodecBackend>(
    evidence: &StaticEvidence,
    backend: &B,
    block: &Block,
    left_pending: bool,
) -> bool {
    if !evidence.refined() {
        return false;
    }
    let (first, extent) = analysis_cells::<B>(block);
    evidence.all_static(first, extent) && neighbours_copied(backend, block, left_pending)
}

/// Whether the blocks of the codec's smallest size along `block`'s left
/// and top edges are coded as zero-vector copies of the primary reference
/// with no luma residual ([`CodecBackend::coded_zero_copy`]); those left of
/// it count as copies where `left_pending` (a skip run's members, written
/// after it); a picture edge does not count against it. In coding order
/// both edges are coded before the block (raster macroblocks, Z-order
/// quadtrees), so the codec's own record answers: the engine keeps no
/// second map of coded blocks (a per-unit map with a halo, writes per coded
/// block and a trial journal cost a 720p crowd clip about 0.2 M
/// instructions a frame, `frame_cost`, H.264 veryfast, 816c85750).
fn neighbours_copied<B: CodecBackend>(backend: &B, block: &Block, left_pending: bool) -> bool {
    let unit_log2 = backend.min_block_log2();
    let unit = 1usize << unit_log2;
    let copied = |x: usize, y: usize| backend.coded_zero_copy(&Block::square(x, y, unit_log2));
    let left = left_pending
        || block.x == 0
        || (block.y..block.y + block.height())
            .step_by(unit)
            .all(|y| copied(block.x - unit, y));
    left && (block.y == 0
        || (block.x..block.x + block.width())
            .step_by(unit)
            .all(|x| copied(x, block.y - unit)))
}

/// Whether every 4x4 luma SAD of `block`, a refined candidate
/// ([`refined_static`]), is within the 4x4 luma bound `bound`, where the
/// evidence settles it with no sample read ([`StaticEvidence::luma_verdict`]).
#[inline]
pub(crate) fn luma_verdict<B: CodecBackend>(
    evidence: &StaticEvidence,
    block: &Block,
    bound: u32,
) -> Option<bool> {
    let (first, extent) = analysis_cells::<B>(block);
    evidence.luma_verdict(first, extent, bound)
}

/// The largest 4x4 SADs (U, V) of the chroma cells of `block`, a refined
/// candidate of one unit, where the evidence measured them
/// ([`StaticEvidence::chroma_maxima`]).
#[inline]
pub(crate) fn chroma_maxima<B: CodecBackend>(
    evidence: &StaticEvidence,
    block: &Block,
) -> Option<[u16; 2]> {
    let (first, extent) = analysis_cells::<B>(block);
    evidence.chroma_maxima(first, extent)
}

/// Whether every 8x8 block covered by `block` is still (static for several
/// frames with a static neighbourhood; see `nc_analysis::still`). Blocks
/// reaching outside the analysed picture are never still.
#[inline]
pub(crate) fn is_still<B: CodecBackend>(still: &StillMap, block: &Block) -> bool {
    let ((col, row), (columns, rows)) = analysis_cells::<B>(block);
    // Whole rows of the grid at a time (a per-cell `try_get` cost ~47
    // instructions); a row clipped by the grid edge fails.
    (0..rows).all(|r| {
        let run = still.blocks.row_run(col, row + r, columns);
        run.len() == columns && run.iter().all(|&still| still)
    })
}

/// The cells of the 8x8 analysis grid that `block` covers: its first
/// cell's (column, row) and its extent in (columns, rows), at least one
/// each.
#[inline]
pub(crate) fn analysis_cells<B: CodecBackend>(block: &Block) -> ((usize, usize), (usize, usize)) {
    let (width, height) = leaf_extent::<B>(block);
    (
        (
            block.x >> PRE_ANALYSIS_BLOCK_LOG2,
            block.y >> PRE_ANALYSIS_BLOCK_LOG2,
        ),
        (
            (width >> PRE_ANALYSIS_BLOCK_LOG2).max(1),
            (height >> PRE_ANALYSIS_BLOCK_LOG2).max(1),
        ),
    )
}

/// The mode decision found for one block on an inter frame: the
/// codec-facing [`PredictionMode`] and, for intra that won only through the
/// directional estimate, the inter vector it beat
/// ([`crate::BlockDecision::intra_fallback`]). Packed as a vector and a kind
/// (6 bytes, as `PredictionMode`) so the fallback costs the hot decision
/// path nothing with the estimate off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecidedMode {
    /// The inter vector for [`ModeKind::Inter`] and
    /// [`ModeKind::IntraOverInter`], zero for [`ModeKind::Intra`].
    mv: Mv,
    kind: ModeKind,
}

/// What [`DecidedMode`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModeKind {
    Inter,
    Intra,
    /// Intra that beat inter vector `mv` only through the open-loop
    /// directional estimate.
    IntraOverInter,
}

impl DecidedMode {
    /// Inter prediction at `mv`.
    pub(crate) const fn inter(mv: Mv) -> Self {
        Self {
            mv,
            kind: ModeKind::Inter,
        }
    }

    /// Intra prediction.
    pub(crate) const INTRA: Self = Self {
        mv: Mv::ZERO,
        kind: ModeKind::Intra,
    };

    /// Intra that won over inter vector `mv` only through the directional
    /// estimate.
    const fn intra_over(mv: Mv) -> Self {
        Self {
            mv,
            kind: ModeKind::IntraOverInter,
        }
    }

    /// The mode as the backend codes it.
    pub(crate) const fn prediction(self) -> PredictionMode {
        match self.kind {
            ModeKind::Inter => PredictionMode::Inter(self.mv),
            ModeKind::Intra | ModeKind::IntraOverInter => PredictionMode::IntraDc,
        }
    }

    /// Whether the mode is inter.
    pub(crate) fn is_inter(self) -> bool {
        self.kind == ModeKind::Inter
    }

    /// The inter vector an estimate-won intra mode beat, else `None`.
    pub(crate) fn intra_fallback(self) -> Option<Mv> {
        (self.kind == ModeKind::IntraOverInter).then_some(self.mv)
    }
}

/// The ranking's margins whole-CU pricing (`cu_pricing.rs`) gates on, per
/// leaf, in the ranking's units (not yet per sample or λ).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PricingHint {
    /// How far intra's cost was below inter's where intra won; NaN
    /// otherwise.
    pub intra_margin: f32,
}

impl PricingHint {
    /// Nothing to gate on: no pricing.
    pub(crate) const NONE: Self = Self {
        intra_margin: f32::NAN,
    };
}

/// The engine's choice for one block on an inter frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Choice {
    pub mode: DecidedMode,
    /// The cost `mode` won with (distortion + λ · bits; for intra, the
    /// intra cost it beat inter with). `-inf` when a cached planner
    /// measurement was accepted without ranking: nothing need be compared.
    pub cost: f32,
    /// What whole-CU pricing (`cu_pricing.rs`) gates on.
    pub pricing: PricingHint,
}

/// Buffers mode decision reuses from block to block, owned by the encoder:
/// the candidate list, and the exact-filter prediction of one candidate
/// (before, a zero-initialised array per sub-sample candidate showed up as
/// memset in callgrind).
#[derive(Debug, Default)]
pub(crate) struct DecisionScratch {
    candidates: Vec<Mv>,
    /// Refinement-only seeds ([`CodecBackend::mv_seeds`]).
    seeds: Vec<Mv>,
    measure: MeasureScratch,
    /// Compound `InterRound1 = 7` `i16` prediction buffers reused across blocks.
    compound_a: Vec<i16>,
    compound_b: Vec<i16>,
    /// Two-hypothesis merge candidates (`CodecBackend::pair_merge_candidates`).
    pairs: Vec<(Mv, crate::backend::ReferenceChoice)>,
    /// Bilinear distortions already known for ranking candidates (NEW, the
    /// refined cheap vector, the cheap vectors), for `ExactPrune`.
    bilinear: Vec<(Mv, f32)>,
    /// What the gated tools achieved just inside their gates this frame
    /// (`threshold_control.rs`), read by the encoder after the frame.
    pub(crate) evidence: FrameEvidence,
}

/// What a leaf decision's measurers share ([`MeasureSetup::scratch`]).
#[derive(Debug, Default)]
pub(crate) struct MeasureScratch {
    /// The exact-filter prediction of one candidate.
    prediction: RefCell<Vec<u8>>,
    /// Block predictions measured by every leaf decision so far: a
    /// deterministic count of the motion search's work, which the label dump
    /// (`labels.rs`) and a learned gate read as differences between two
    /// marks. One per vector measured (whole-sample, sub-sample or a compound
    /// half), whatever its kernel.
    positions: Cell<u64>,
    /// Price every intra trial, gated or not (the label dump's
    /// `LabelConfig::intra_trials`).
    records_intra_trials: Cell<bool>,
    /// The last trial priced while that is on.
    intra_trial: Cell<Option<IntraTrialLabel>>,
}

impl MeasureScratch {
    /// Note `count` block predictions measured.
    #[inline]
    fn count_positions(&self, count: u64) {
        self.positions.set(self.positions.get() + count);
    }
}

impl DecisionScratch {
    /// The candidate list alone, for decisions that make no measurements.
    pub(crate) fn candidates_mut(&mut self) -> &mut Vec<Mv> {
        &mut self.candidates
    }

    /// Block predictions the leaf decisions have measured so far.
    #[inline]
    pub(crate) fn search_positions(&self) -> u64 {
        self.measure.positions.get()
    }

    /// Price every intra trial from now on, gated or not (the label dump).
    pub(crate) fn record_intra_trials(&mut self, on: bool) {
        self.measure.records_intra_trials.set(on);
    }

    /// The last intra trial priced, if it was of `block`'s leaf; clears it.
    pub(crate) fn take_intra_trial(&self, block: &Block) -> Option<IntraTrialLabel> {
        self.measure
            .intra_trial
            .take()
            .filter(|t| (t.x, t.y, t.log2) == (block.x as u32, block.y as u32, block.log2_width))
    }
}

/// A block's analysis SADs against the reference it predicts from (the
/// encoder's `analysis_sads`): estimates for ranking and gating only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AnalysisSads {
    /// At the zero vector.
    pub zero: u32,
    /// At the motion search's whole-sample vector for the block.
    pub search: u32,
}

/// Whether the zero vector is left out of the ranking
/// (`decision.analysis_zero_prune`): the analysis measured it at more than
/// `ratio` times the search vector's SAD against the same reference.
/// What it skips: measuring and pricing the zero candidate. Why that is
/// safe: a zero vector that far behind the search vector rarely wins even
/// with its cheaper signalling; the codec's skip vector, the cheap vectors
/// and the search vector are still ranked, so a zero that is also one of
/// those is kept. Measured effect: at the parameter (0, the default, keeps
/// every candidate).
fn zero_pruned(
    sads: Option<AnalysisSads>,
    (search_mv, skip_vector, cheap): (Mv, Option<Mv>, &[Mv]),
    ratio: f32,
) -> bool {
    ratio > 0.0
        && search_mv != Mv::ZERO
        && skip_vector != Some(Mv::ZERO)
        && !holds(cheap, Mv::ZERO)
        && sads.is_some_and(|s| s.zero as f32 > ratio * s.search as f32)
}

/// Choose the mode of an inter-frame block: rank the zero vector, the
/// vectors the codec signals cheaply and the whole-sample motion search
/// result by residual variance + λ · bits, refine only the winner to
/// quarter samples, and fall back to DC intra when even that predicts badly.
/// `candidates` is scratch space reused across blocks. `planned` holds the
/// residual statistics the partition planner already measured for this
/// block (at `search_mv` and the zero vector), if any.
/// `analysis` carries the pre-analysis where its moments cover the
/// source samples exactly, and the static verdict over the same extent.
pub(crate) fn choose_inter_mode<B: CodecBackend>(
    dsp: &Dsp,
    backend: &mut B,
    block: &Block,
    (source, reference, recon): (&Source<'_>, &Picture, Option<&Picture>),
    search_mv: Mv,
    planned: Option<&LeafStats>,
    scratch: &mut DecisionScratch,
    analysis: (Option<&PreAnalysis>, bool, Option<AnalysisSads>),
    params: &DecisionParams,
    refresh: Option<&RefreshWindow>,
) -> Choice {
    // Two instances: while no controller gathers band evidence
    // (`threshold_control.rs`) the decision compiles without it, so
    // default encodes run exactly the code they ran before it existed.
    if scratch.evidence.band().is_some() {
        choose_inter_mode_with::<B, true>(
            dsp,
            backend,
            block,
            (source, reference, recon),
            search_mv,
            planned,
            scratch,
            analysis,
            params,
            refresh,
        )
    } else {
        choose_inter_mode_with::<B, false>(
            dsp,
            backend,
            block,
            (source, reference, recon),
            search_mv,
            planned,
            scratch,
            analysis,
            params,
            refresh,
        )
    }
}

/// [`choose_inter_mode`]; with `GATHER` it also records the gated tools'
/// band evidence in `scratch`.
#[allow(clippy::too_many_lines)]
fn choose_inter_mode_with<B: CodecBackend, const GATHER: bool>(
    dsp: &Dsp,
    backend: &mut B,
    block: &Block,
    (source, reference, recon): (&Source<'_>, &Picture, Option<&Picture>),
    search_mv: Mv,
    planned: Option<&LeafStats>,
    scratch: &mut DecisionScratch,
    analysis: (Option<&PreAnalysis>, bool, Option<AnalysisSads>),
    params: &DecisionParams,
    refresh: Option<&RefreshWindow>,
) -> Choice {
    let DecisionScratch {
        candidates,
        seeds,
        measure,
        bilinear,
        evidence,
        ..
    } = scratch;
    candidates.clear();
    seeds.clear();
    bilinear.clear();
    // Unchanged since the previous source frame (noise-aware pre-analysis):
    // its true motion is zero, so a sub-sample walk only fits noise.
    let (source_moments, static_block, sads) = analysis;
    candidates.push(Mv::ZERO);
    let skip_vector = backend.ranking_vectors(block, candidates);
    backend.mv_seeds(block, seeds);
    // `decision.max_cheap_vectors` (default: all) keeps the codec's first
    // few predicted vectors: each costs a measurement, a rate estimate and,
    // at a sub-sample position, an exact prediction. A vector left out can
    // still be coded, as NEW. Measured effect at the parameter.
    candidates.truncate(1 + params.max_cheap_vectors as usize);
    // Zero and the codec's cheap (predicted) vectors; the rest are NEW.
    let cheap = candidates.len();
    candidates.push(search_mv);
    let lambda = backend.lambda() * params.lambda_scale;
    if let (Some(&mv), Some(stats)) = (candidates.get(1), planned) {
        let cached = if mv == search_mv {
            Some(stats.search)
        } else if mv == Mv::ZERO {
            Some(stats.zero)
        } else {
            None
        };
        if mv.is_full_pel()
            && refresh.is_none_or(|w| w.allows(block, mv))
            && cached.is_some_and(|stats| backend.prefer_cached_inter(block, mv, stats, lambda))
        {
            return Choice {
                mode: DecidedMode::inter(mv),
                cost: f32::NEG_INFINITY,
                pricing: PricingHint::NONE,
            };
        }
    }
    let setup = MeasureSetup {
        scratch: Some(measure),
        ..MeasureSetup::of(params, refresh, source_moments)
    };
    let measurer = Measurer::with_setup::<B>(dsp, source, reference, block, setup);
    // The planner already measured the block at the search vector and at
    // zero; every other vector is measured here. (Caching every measured
    // vector was tried: revisits are too rare to pay for the lookups.)
    let pruned = zero_pruned(
        sads,
        (search_mv, skip_vector, &candidates[1..cheap]),
        params.analysis_zero_prune,
    );
    let known_stats = |mv: Mv| match planned {
        _ if !measurer.allows(mv) => Some(FORBIDDEN_STATS),
        _ if pruned && mv == Mv::ZERO => Some(FORBIDDEN_STATS),
        Some(p) if mv == search_mv => Some(p.search),
        Some(p) if mv == Mv::ZERO => Some(p.zero),
        _ => None,
    };
    let stats_of = |mv: Mv| known_stats(mv).unwrap_or_else(|| measurer.measure(mv));
    // `stats_of` for the four vectors of one refinement stage, measured in
    // one batch.
    let stats_of_four = |mvs: [Mv; 4]| {
        let mut stats = measurer.measure_four(mvs);
        for (stats, mv) in stats.iter_mut().zip(mvs) {
            if pruned && mv == Mv::ZERO {
                *stats = FORBIDDEN_STATS;
            } else if let Some(p) = planned.filter(|_| measurer.allows(mv)) {
                if mv == search_mv {
                    *stats = p.search;
                } else if mv == Mv::ZERO {
                    *stats = p.zero;
                }
            }
        }
        stats
    };

    if let Some(filter) = backend.luma_filter() {
        // SVT light-PD1 (`docs/reference/svt-av1-m12-rtc.md` §3): NEW is the
        // search vector refined on its own (bilinear, SVT's `svf`), then
        // zero, the codec's cheap vectors and NEW are ranked with the
        // codec's own interpolation filter. Ranking every candidate by
        // bilinear variance (the path below) mis-ranks sub-sample vectors on
        // clean content. Quick clips, 10 s IP, PSNR-YUV BD vs svtav1-m12, AV1:
        // −8.9 points overall (bodycam −36, low-light −4, dashcam −3, static
        // −2); with bilinear ranking the same flow was +5.8 points worse than
        // the path below. Cost: +7.8 M instructions/frame (crowd 720p).
        // NEW is refined on distortion alone, as SVT's `svf` search is: with
        // λ·bits in the cost, moving off a search vector that equals NEAREST
        // was charged a whole motion-vector difference and rarely happened
        // (bodycam: NEW on 4% of the area against SVT's 15%). Rate enters in
        // the ranking below. Fast check vs svtav1-m12 (quick clips, 10 s IP,
        // PSNR-YUV): AV1 +35.0% → +33.6% (bodycam −4.7, dashcam −2.3 points),
        // HEVC −4.9% → −5.3%.
        // Refinement uses no rate term. Do not ask the backend to price a
        // vector here only to discard that work afterward.
        let distortion = |stats: Variance| {
            let distortion = n_variance::<B>(stats, block) as f32;
            (distortion, distortion)
        };
        let distortion_of = |mv: Mv| distortion(stats_of(mv));
        let distortion_of_four = |mvs: [Mv; 4]| stats_of_four(mvs).map(distortion);
        let refine_cost = BatchedCost {
            one: &distortion_of,
            four: &distortion_of_four,
        };
        // Kept for the ranking, which measures the search vector (a NEW
        // candidate) again otherwise: without planner statistics (H.264)
        // that was a second variance pass per block. With the psy term on,
        // the same pass also gives the reference block's AC energy.
        let (search_stats, search_energy) = match known_stats(search_mv) {
            Some(stats) => (stats, None),
            None if search_mv.is_full_pel() => measurer.measure_with_energy(search_mv),
            None => (measurer.measure(search_mv), None),
        };
        let start = distortion(search_stats);
        let area = leaf_area::<B>(block) as f32;
        let integer = integer_probe_worth_trying(start.0, lambda, area, params)
            .then(|| best_integer_neighbor::<B>(search_mv, start.0, block, stats_of))
            .flatten();
        // The best cheap vector (NEAREST/NEAR, often inherited at integer
        // positions) is measured before either seed is refined, so that
        // `decision.seed_refine_ratio` can compare the two seeds.
        let best_cheap = (params.refine_cheap_vector >= 0.5)
            .then(|| {
                best_cheap_vector(
                    &candidates[1..cheap],
                    seeds,
                    search_mv,
                    bilinear,
                    distortion_of,
                )
            })
            .flatten();
        let seed_gate = SeedGate {
            ratio: params.seed_refine_ratio,
        };
        let seed_refined = seed_gate.refines(start.0, best_cheap.map(|(d, _)| d));
        let (_, new_distortion, new) = if seed_refined {
            refine_codec_seed(
                (start.0, start.1, search_mv),
                lambda,
                area,
                params,
                refine_cost,
                FrameQuarter::<GATHER>(&mut *evidence),
            )
        } else {
            (start.0, start.1, search_mv)
        };
        bilinear.push((new, new_distortion));
        candidates.push(new);
        if let Some((mv, _)) = integer {
            candidates.push(mv);
        }
        // What the gated tools found where their gates were close
        // (`threshold_control.rs`), noted before the ranking while a
        // controller gathers it: a refinement or probe wins when the vector
        // only it found wins the ranking.
        let gathers_gates = evidence.gathers(Tool::Subpel) || evidence.gathers(Tool::Probe);
        let gates = (GATHER && gathers_gates).then(|| {
            GateOutcomes::of(
                (seed_refined, new, search_mv, integer.map(|(mv, _)| mv)),
                (start, lambda, area),
                params,
            )
        });
        // The NEW seed is the motion-search vector; the cheap vectors are
        // otherwise ranked only where they stand. Refining the best of them
        // yields a NEW candidate with a small vector difference. Work: one
        // sub-sample refinement (at most 8 more evaluations) per block, and
        // one more exact ranking candidate when it moves. Skipped (as for
        // the NEW seed) when the cheap vector already predicts within
        // `refine_cheap_min_lambdas` λ per sample: a sub-sample move cannot
        // repay its vector bits there.
        let worth = |distortion: f32| {
            distortion >= params.refine_cheap_min_lambdas * lambda * area
                && seed_gate.refines(distortion, Some(start.0))
        };
        let best = best_cheap.map(|(distortion, mv)| {
            if worth(distortion) {
                let (_, refined_distortion, refined) = refine_codec_seed(
                    (distortion, distortion, mv),
                    lambda,
                    area,
                    params,
                    refine_cost,
                    FrameQuarter::<GATHER>(&mut *evidence),
                );
                bilinear.push((refined, refined_distortion));
                refined
            } else {
                mv
            }
        });
        if let Some(best) = best.filter(|&mv| !holds(candidates, mv)) {
            candidates.push(best);
        }
        // The optional probe already measured this integer predictor exactly.
        let known_stats = |mv| match integer {
            Some((key, stats)) if mv == key => Some(stats),
            _ if mv == search_mv => Some(search_stats),
            _ => known_stats(mv),
        };
        // Whole-sample vectors the ranking measures itself also take the
        // reference block's AC energy from that pass where the psy term
        // will need it.
        let stats_and_energy = |mv| {
            if mv == search_mv {
                return (search_stats, search_energy);
            }
            known_stats(mv).map_or_else(|| measurer.measure_with_energy(mv), |stats| (stats, None))
        };
        let new_rate_scale = params.new_rate_scale;
        let rank_band = evidence
            .band()
            .filter(|_| GATHER && evidence.gathers(Tool::Rank))
            .map(RankBand::new);
        let prune = ExactPrune {
            margin: params.exact_rank_margin,
            known: bilinear,
            band: rank_band.as_ref(),
        };
        // The unweighted ranking (`CodecBackend::CACHE_UNWEIGHTED_LUMA`)
        // leaves the psy term out.
        let psy = Psy::of(params, &measurer).filter(|_| B::CACHE_EXACT_LUMA);
        let ((inter_cost, inter_distortion, inter_mv), inter_stats) = rank_cached_exact::<B, GATHER>(
            backend,
            block,
            (&measurer, psy, params.rank_dc_weight),
            candidates,
            (cheap, filter, lambda, new_rate_scale),
            &prune,
            stats_and_energy,
        );
        // Neither the codec's skip vector (`decision.winner_walk_keeps_skip`)
        // nor a static block is walked: on a still camera, moving them to a
        // sub-sample neighbour blurs the scene over the GOP (skip vector:
        // pool_chad_3_086, fixed QP, J +7.2 % walked, -0.3 % kept; fixed QP,
        // draw fixedqp-2026-11-20, walked: H.264 Default +0.2 %, HEVC Slow
        // +0.2 %; static blocks: the long windows of final-check,
        // docs/handoff/rd-depth.md). The AV1 family walks it (its codecs'
        // `DEFAULT_PARAMS`).
        let walk = winner_walk(params).filter(|_| {
            (params.winner_walk_keeps_skip < 0.5 || Some(inter_mv) != skip_vector)
                && !static_block
                && inter_distortion
                    >= params.winner_walk_min_lambdas * lambda * leaf_area::<B>(block) as f32
        });
        let ((inter_cost, inter_distortion, inter_mv), inter_stats) = match walk {
            Some(walk) => {
                // The ranking priced the start as a cheap vector or a new one.
                let start_rate_scale = if holds(&candidates[..cheap], inter_mv) {
                    1.0
                } else {
                    new_rate_scale
                };
                walk_winner(
                    backend,
                    block,
                    (&measurer, filter, params.rank_dc_weight),
                    (lambda * start_rate_scale, lambda * new_rate_scale, walk),
                    ((inter_cost, inter_distortion, inter_mv), inter_stats),
                )
            }
            None => ((inter_cost, inter_distortion, inter_mv), inter_stats),
        };
        if let Some(gates) = gates {
            gates.record(inter_mv, evidence);
        }
        if let Some(rank_band) = &rank_band {
            rank_band.report(inter_mv, evidence);
        }
        let inter = InterChoice {
            cost: inter_cost,
            distortion: inter_distortion,
            dc: dc_error::<B>(params, inter_stats, block),
            mv: inter_mv,
        };
        if !final_stage_on(backend, params) {
            return intra_or_inter(backend, (&measurer, source), block, lambda, params, inter);
        }
        let finish = Finish {
            pictures: (source, reference, recon),
            skip_vector,
            filter: Some(filter),
            winner_sse: inter_stats.sse as f32,
        };
        return finish.decide(backend, &measurer, block, lambda, params, inter);
    }

    let distortion_of = |mv: Mv| n_variance::<B>(stats_of(mv), block) as f32;
    let distortion_of_four =
        |mvs: [Mv; 4]| stats_of_four(mvs).map(|stats| n_variance::<B>(stats, block) as f32);
    let mode_bits = backend.inter_mode_pricer(block);
    let mut refine_cost = RateAfterDistortion {
        distortion: &distortion_of,
        distortion_four: &distortion_of_four,
        rate: |mv: Mv| lambda * mode_bits(backend, block, mv),
    };
    let best = rank(candidates, |mv| refine_cost.cost(mv));
    // Only the winner is refined: refining every candidate (or the search
    // vector before ranking) costs up to 8 more evaluations each.
    let area = leaf_area::<B>(block) as f32;
    // The codec's skip vector winning with a negligible residual is final:
    // refining it would cost up to 8 evaluations to move a block that is
    // about to be coded as skip anyway.
    let negligible = effective_skip_no_refine(lambda, params) * lambda * area;
    // The winner is not refined below the codec's variance gate
    // (`CodecBackend::subpel_skip_variance`) nor below the engine's seed gate
    // (`decision.codec_subpel_seed_lambdas`, the exact-filter path's gate on
    // its NEW seed), whichever is higher. What it skips: up to 8 bilinear
    // evaluations on a winner whose residual is already a small fraction of
    // λ per sample, where a sub-sample move rarely repays its vector bits.
    // VP9 Veryfast, four quick clips, 60 f, CBR 600: refinement ran on every
    // block and moved 11 % of them. At 0.05 (VP9 Veryfast): Jetson cycles
    // -3.0 %, x86 instructions -3.55 %; pool L3 J -1.30 % at k 0.6, quality
    // +0.85 %; final-check quality +0.48 %, no guard
    // (docs/handoff/fast-decision.md).
    let skip_below = backend
        .subpel_skip_variance()
        .max(effective_subpel_seed_gate(area, lambda, best.2, params) * lambda)
        * area
        * params.winner_refine_gate_scale;
    let exact_k = (params.exact_finalists.round() as usize).min(MAX_EXACT_FINALISTS);
    let exact_filter = (exact_k > 0).then(|| backend.exact_luma_filter()).flatten();
    let mut exact_winner_stats: Option<Variance> = None;
    let (inter_cost, inter_distortion, inter_mv) =
        if Some(best.2) == skip_vector && best.1 < negligible {
            best
        } else if let Some(filter) = exact_filter {
            let (refined, finalists, searched) = refine_subpel_finalists(
                best,
                skip_below,
                (
                    params.subpel_move_bias,
                    params.subpel_move_bias_nonzero,
                    params.subpel_fractional_bias,
                ),
                (QuarterStage::of(params), quarter_predict(params)),
                exact_k,
                refine_cost,
            );
            if searched {
                let (reranked, stats) = rerank_exact_finalists::<B>(
                    backend,
                    &measurer,
                    block,
                    filter,
                    lambda,
                    refined.0,
                    finalists.entries(),
                    &stats_of,
                );
                exact_winner_stats = Some(stats);
                reranked
            } else {
                refined
            }
        } else {
            refine_subpel(
                best,
                skip_below,
                (
                    params.subpel_move_bias,
                    params.subpel_move_bias_nonzero,
                    params.subpel_fractional_bias,
                ),
                (QuarterStage::of(params), quarter_predict(params)),
                refine_cost,
            )
        };

    // Only the DC-aware intra decision needs the winner's residual mean:
    // the planner's vectors are cached, others are measured once more.
    let dc = if params.intra_test_dc >= 0.5 {
        let stats = exact_winner_stats.unwrap_or_else(|| stats_of(inter_mv));
        dc_error::<B>(params, stats, block)
    } else {
        0.0
    };
    let inter = InterChoice {
        cost: inter_cost,
        distortion: inter_distortion,
        dc,
        mv: inter_mv,
    };
    if !final_stage_on(backend, params) {
        return intra_or_inter(backend, (&measurer, source), block, lambda, params, inter);
    }
    // The final stage needs the winner's prediction error (the planner's
    // vectors are cached).
    let finish = Finish {
        pictures: (source, reference, recon),
        skip_vector,
        filter: exact_filter.filter(|_| exact_winner_stats.is_some()),
        winner_sse: exact_winner_stats.unwrap_or_else(|| stats_of(inter_mv)).sse as f32,
    };
    finish.decide(backend, &measurer, block, lambda, params, inter)
}

/// Whether the final decision stage decides this leaf: asked for, and the
/// codec can price its candidates (a codec without a pricing keeps the
/// ranking's winner or DC intra, as with the stage off).
fn final_stage_on<B: CodecBackend>(backend: &B, params: &DecisionParams) -> bool {
    params.final_stage >= 0.5 && backend.prices_final_candidates()
}

/// What the end of the inter decision needs besides the ranking's winner:
/// the pictures, the codec's skip vector, the exact filter (if the codec
/// ranks with one) and the winner's prediction error.
struct Finish<'p> {
    pictures: (&'p Source<'p>, &'p Picture, Option<&'p Picture>),
    skip_vector: Option<Mv>,
    filter: Option<Filter>,
    winner_sse: f32,
}

impl Finish<'_> {
    /// The leaf's choice under `decision.final_stage`: the final stage
    /// (`final_stage.rs`), or the ranking's winner or DC intra
    /// ([`intra_or_inter`]) where the winner's error is past
    /// `decision.final_max_winner_lambdas`. Out of line, so the decision
    /// with the stage off runs the code it ran before the stage existed.
    #[inline(never)]
    fn decide<B: CodecBackend>(
        self,
        backend: &mut B,
        measurer: &Measurer<'_>,
        block: &Block,
        lambda: f32,
        params: &DecisionParams,
        inter: InterChoice,
    ) -> Choice {
        let (source, reference, recon) = self.pictures;
        let ranked = intra_or_inter(backend, (measurer, source), block, lambda, params, inter);
        // The stage settles near-ties of flat, well-predicted blocks; where
        // the winner's error is large the residual dominates whatever is
        // chosen, and pricing it (many coefficients) costs most.
        let max_winner =
            params.final_max_winner_lambdas * backend.lambda() * leaf_area::<B>(block) as f32;
        // Intra won through the directional estimate (`decision.intra_directional`),
        // which the stage's whole-block intra screen cannot price: it
        // stands, and the backend's own direction search confirms it.
        // Without the stage's intra candidate (`decision.final_intra_candidate`
        // 0) intra stays the ranking's decision.
        let ranked_intra = !ranked.mode.is_inter() && params.final_intra_candidate < 0.5;
        if (max_winner > 0.0 && self.winner_sse > max_winner)
            || ranked.mode.intra_fallback().is_some()
            || ranked_intra
        {
            return ranked;
        }
        let skip = self
            .skip_vector
            .filter(|&mv| {
                params.final_skip_candidate >= 0.5 && mv != inter.mv && measurer.allows(mv)
            })
            .map(|mv| {
                let stats = match self.filter {
                    Some(filter) if !mv.is_full_pel() => measurer.measure_exact(mv, filter),
                    _ => measurer.measure(mv),
                };
                let bits = backend.mode_bits(block, &PredictionMode::Inter(mv));
                InterFinalist {
                    mv,
                    sse: stats.sse as f32,
                    rank_cost: ranking_distortion::<B>(stats, block, params.rank_dc_weight)
                        + lambda * bits,
                }
            });
        // Below the gate the inter residual is too small for intra to
        // pay (and the screen to be worth its predictions).
        let intra_gate_open = params.final_intra_candidate >= 0.5
            && final_intra_gate(params).admits_above(
                inter.distortion + inter.dc,
                leaf_area::<B>(block) as f32,
                lambda,
            );
        // Read only by the energy test of an open intra gate.
        let energy_read = intra_gate_open && params.final_intra_energy_ratio > 0.0;
        let finalists = Finalists {
            winner: InterFinalist {
                mv: inter.mv,
                sse: self.winner_sse,
                rank_cost: inter.cost,
            },
            skip,
            source_energy: if energy_read {
                measurer.source_energy() as f32
            } else {
                0.0
            },
            intra_rank_cost: inter.cost + inter.dc,
            intra_gate_open,
        };
        let choice = final_stage::decide(
            backend,
            (source, reference, recon),
            block,
            params,
            finalists,
        );
        // Where the stage agrees with the ranking, whole-CU pricing
        // (`cu_pricing.rs`) keeps the ranking's margins to gate on.
        if choice.mode == ranked.mode {
            Choice {
                pricing: ranked.pricing,
                ..choice
            }
        } else {
            choice
        }
    }
}

/// The best inter mode of `block` predicted from a second reference
/// (`second_reference.rs`), ranked cheaply: the zero vector, the codec's
/// predicted vectors for that reference and `seed`, each measured once at
/// distortion + λ · bits (+ the psy term), with the codec's filter where it
/// has one, and no intra trial. The winner is refined to sub-sample
/// precision only when it comes within `refine_margin` of `primary_cost`
/// (the cost to beat), so refinement is spent on blocks the second
/// reference may win. The cost terms are the primary ranking's, so the two
/// costs compare directly. `source_moments` (as for the primary) give the
/// source block's energy without another pass.
///
/// The full decision against the second reference (refinement included)
/// cost +23% H.264 P-frame instructions for `J_real` −1.2% (5 TRAIN clips,
/// CBR; `docs/handoff/engine.md` "Second reference").
pub(crate) fn choose_secondary_mode<B: CodecBackend>(
    dsp: &Dsp,
    backend: &mut B,
    block: &Block,
    source: &Source<'_>,
    reference: &Picture,
    seed: Mv,
    (primary_cost, refine_margin, include_dc): (f32, f32, bool),
    scratch: &mut DecisionScratch,
    (params, source_moments): (&DecisionParams, Option<&PreAnalysis>),
    refresh: Option<&RefreshWindow>,
) -> Option<Choice> {
    let DecisionScratch {
        candidates,
        measure,
        ..
    } = scratch;
    candidates.clear();
    candidates.push(Mv::ZERO);
    backend.mv_candidates(block, candidates);
    candidates.truncate(1 + params.max_cheap_vectors as usize);
    let cheap = candidates.len();
    if !holds(candidates, seed) {
        candidates.push(seed);
    }
    let lambda = backend.lambda() * params.lambda_scale;
    let setup = MeasureSetup {
        scratch: Some(measure),
        ..MeasureSetup::of(params, refresh, source_moments)
    };
    let measurer = Measurer::with_setup::<B>(dsp, source, reference, block, setup);
    let psy = Psy::of(params, &measurer);
    let ((mut cost, _, mut mv), mut winner_stats) = match backend.luma_filter() {
        Some(filter) => {
            // No pruning, so no margin evidence either.
            let prune = ExactPrune {
                margin: 0.0,
                known: &[],
                band: None,
            };
            rank_cached_exact::<B, false>(
                backend,
                block,
                (&measurer, psy, params.rank_dc_weight),
                candidates,
                (cheap, filter, lambda, params.new_rate_scale),
                &prune,
                |mv| measurer.measure_with_energy(mv),
            )
        }
        None => rank_with_stats(candidates, |_, mv| {
            let stats = measurer.measure(mv);
            let distortion = n_variance::<B>(stats, block) as f32;
            let penalty = psy.map_or(0.0, |psy| psy.penalty(measurer.prediction_energy(mv, None)));
            let rate = lambda * backend.mode_bits(block, &PredictionMode::Inter(mv));
            (distortion + rate + penalty, distortion, stats)
        }),
    };
    if cost.is_finite() && cost < primary_cost * (1.0 + refine_margin) {
        // Refinement on distortion alone, as for the primary's NEW seed;
        // the refined vector is then costed like the candidates.
        let distortion = |stats: Variance| {
            let distortion = n_variance::<B>(stats, block) as f32;
            (distortion, distortion)
        };
        let one = |mv: Mv| distortion(measurer.measure(mv));
        let four = |mvs: [Mv; 4]| measurer.measure_four(mvs).map(distortion);
        let start = one(mv);
        let (_, _, refined) = refine_codec_subpel(
            (start.0, start.1, mv),
            params,
            BatchedCost {
                one: &one,
                four: &four,
            },
            PresetQuarter,
        );
        if refined != mv {
            // Costed as the ranking costs a new vector: with the codec's
            // filter, `consider_exact`'s terms (the DC weight, the scaled
            // rate, the exact prediction's energy); without, the bilinear
            // ranking's above.
            let bits = backend.mode_bits(block, &PredictionMode::Inter(refined));
            let (stats, refined_cost) = if let Some(filter) = backend.luma_filter() {
                let (stats, energy) = exact_stats_and_energy(&measurer, refined, filter, psy);
                let cost = ranking_distortion::<B>(stats, block, params.rank_dc_weight)
                    + lambda * params.new_rate_scale * bits
                    + psy.zip(energy).map_or(0.0, |(psy, e)| psy.penalty(e));
                (stats, cost)
            } else {
                let stats = measurer.measure(refined);
                let penalty = psy.map_or(0.0, |psy| {
                    psy.penalty(measurer.prediction_energy(refined, None))
                });
                let cost = n_variance::<B>(stats, block) as f32 + lambda * bits + penalty;
                (stats, cost)
            };
            if refined_cost < cost {
                (cost, mv, winner_stats) = (refined_cost, refined, stats);
            }
        }
    }
    if include_dc && cost.is_finite() {
        cost += dc_error::<B>(params, winner_stats, block);
    }
    cost.is_finite().then_some(Choice {
        mode: DecidedMode::inter(mv),
        cost,
        pricing: PricingHint::NONE,
    })
}

#[cfg(test)]
mod tests;
