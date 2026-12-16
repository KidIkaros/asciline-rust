//! Motion-vector refinement before ranking: the integer probe around the search
//! result, the codec's seed vectors and their gates, and the fixed-stage
//! sub-sample walk (with its adaptive quarter stage and batched stage costs).

use super::finalists::FinalistList;
use super::intra_choice::Psy;
use super::measurer::{Measurer, n_variance};
use super::ranking::holds;
use super::{QuarterStage, SUBPEL_STEPS};
use crate::backend::CodecBackend;
use crate::mv::{MV_UNITS_PER_SAMPLE, Mv};
use crate::params::DecisionParams;
use crate::partition::Block;
use crate::quarter_predict::{QuarterPredict, predicted_step};
use crate::threshold_control::{FrameEvidence, Turn};
use nc_analysis::linear_threshold::{
    LinearThreshold, block_size_feature, flag_feature, log_lambda_feature,
};
use nc_dsp::{Filter, Variance};

/// What the fixed-stage search predicts where it skips its quarter stage.
pub(super) fn quarter_predict(params: &DecisionParams) -> QuarterPredict {
    QuarterPredict::of(
        params.subpel_quarter_predict,
        params.subpel_quarter_predict_strength,
    )
}

/// The adaptive switch of the walk's quarter stage (`threshold_control.rs`,
/// `adapt.quarter`) as one refinement sees it: asked at each opportunity
/// (a half stage that did not move), and told what a measured quarter stage
/// kept of the cost before it.
pub(super) trait QuarterSwitch {
    fn turn(&mut self) -> Turn;
    fn record(&mut self, before: f32, kept: f32);
}

/// No switch: the quarter stage runs as the preset says.
pub(super) struct PresetQuarter;

impl QuarterSwitch for PresetQuarter {
    fn turn(&mut self) -> Turn {
        Turn::Preset
    }

    fn record(&mut self, _before: f32, _kept: f32) {}
}

/// The frame's switch, in the decision's gathering instance only: without
/// `GATHER` it is [`PresetQuarter`], so that instance compiles as before.
pub(super) struct FrameQuarter<'a, const GATHER: bool>(pub(super) &'a mut FrameEvidence);

impl<const GATHER: bool> QuarterSwitch for FrameQuarter<'_, GATHER> {
    fn turn(&mut self) -> Turn {
        if GATHER {
            self.0.quarter_turn()
        } else {
            Turn::Preset
        }
    }

    fn record(&mut self, before: f32, kept: f32) {
        if GATHER {
            self.0.record_quarter(before, kept);
        }
    }
}

/// Integer-probe order matches the decision-neutral omitted-candidate oracle.
const INTEGER_PROBE_CROSS: [(i16, i16); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

const CROSS: [(i16, i16); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

/// The `(cost, distortion)` of candidate vectors during sub-sample
/// refinement: one vector at a time, or the four vectors of one refinement
/// stage (a cross around a fixed centre), which a measurer can evaluate in
/// one batched kernel call.
pub(super) trait RefineCost {
    /// The cost and distortion of `mv`.
    fn cost(&mut self, mv: Mv) -> (f32, f32);

    /// [`Self::cost`] of each of `mvs`, in order.
    fn cost_four(&mut self, mvs: [Mv; 4]) -> [(f32, f32); 4] {
        mvs.map(|mv| self.cost(mv))
    }

    /// [`Self::cost_four`], except that a vector whose distortion alone
    /// cannot win (`distortion * bias >= best`) may cost `f32::INFINITY`:
    /// costs are distortion plus a rate that is never negative, so its cost
    /// times `bias` is at least `best` as well.
    fn cost_four_below(&mut self, mvs: [Mv; 4], (_best, _bias): (f32, f32)) -> [(f32, f32); 4] {
        self.cost_four(mvs)
    }

    /// [`Self::cost_four_below`] of one vector.
    fn cost_below(&mut self, mv: Mv, (_best, _bias): (f32, f32)) -> (f32, f32) {
        self.cost(mv)
    }
}

impl<F: FnMut(Mv) -> (f32, f32)> RefineCost for F {
    fn cost(&mut self, mv: Mv) -> (f32, f32) {
        self(mv)
    }
}

/// A [`RefineCost`] with a batched form for whole stages.
#[derive(Clone, Copy)]
pub(super) struct BatchedCost<'a, One, Four> {
    pub(super) one: &'a One,
    pub(super) four: &'a Four,
}

impl<One, Four> RefineCost for BatchedCost<'_, One, Four>
where
    One: Fn(Mv) -> (f32, f32),
    Four: Fn([Mv; 4]) -> [(f32, f32); 4],
{
    fn cost(&mut self, mv: Mv) -> (f32, f32) {
        (self.one)(mv)
    }

    fn cost_four(&mut self, mvs: [Mv; 4]) -> [(f32, f32); 4] {
        (self.four)(mvs)
    }
}

/// The bilinear ranking's refinement cost: distortion plus `rate`, with the
/// four vectors of a stage measured in one batch and priced only where
/// their distortion alone can still win
/// ([`RefineCost::cost_four_below`]): a vector's mode bits are a backend
/// rate estimate per vector, and most of a stage's vectors already lose on
/// distortion.
pub(super) struct RateAfterDistortion<'a, One, Four, Rate> {
    pub(super) distortion: &'a One,
    pub(super) distortion_four: &'a Four,
    pub(super) rate: Rate,
}

impl<One, Four, Rate> RefineCost for RateAfterDistortion<'_, One, Four, Rate>
where
    One: Fn(Mv) -> f32,
    Four: Fn([Mv; 4]) -> [f32; 4],
    Rate: FnMut(Mv) -> f32,
{
    fn cost(&mut self, mv: Mv) -> (f32, f32) {
        let distortion = (self.distortion)(mv);
        (distortion + (self.rate)(mv), distortion)
    }

    fn cost_four(&mut self, mvs: [Mv; 4]) -> [(f32, f32); 4] {
        let distortions = (self.distortion_four)(mvs);
        [0, 1, 2, 3].map(|i| (distortions[i] + (self.rate)(mvs[i]), distortions[i]))
    }

    fn cost_four_below(&mut self, mvs: [Mv; 4], (best, bias): (f32, f32)) -> [(f32, f32); 4] {
        let distortions = (self.distortion_four)(mvs);
        [0, 1, 2, 3].map(|i| {
            let distortion = distortions[i];
            if distortion * bias >= best {
                (f32::INFINITY, distortion)
            } else {
                (distortion + (self.rate)(mvs[i]), distortion)
            }
        })
    }

    fn cost_below(&mut self, mv: Mv, (best, bias): (f32, f32)) -> (f32, f32) {
        let distortion = (self.distortion)(mv);
        if distortion * bias >= best {
            (f32::INFINITY, distortion)
        } else {
            (distortion + (self.rate)(mv), distortion)
        }
    }
}

/// The four vectors `step` units from `centre` in `directions`.
fn cross_around(centre: Mv, step: i16, directions: [(i16, i16); 4]) -> [Mv; 4] {
    directions.map(|(dx, dy)| Mv {
        x: centre.x + dx * step,
        y: centre.y + dy * step,
    })
}

/// The residual statistics of `mv` under the codec's `filter` and, while
/// `psy` is on, its prediction's AC energy (exact for a sub-sample vector,
/// a copy's for a whole-sample one).
pub(super) fn exact_stats_and_energy(
    measurer: &Measurer<'_>,
    mv: Mv,
    filter: Filter,
    psy: Option<Psy>,
) -> (Variance, Option<u64>) {
    if mv.is_full_pel() || !measurer.allows(mv) {
        let stats = measurer.measure_exact(mv, filter);
        return (stats, psy.map(|_| measurer.prediction_energy(mv, None)));
    }
    measurer.with_exact_prediction(mv, filter, |stats, pixels, energy| {
        let energy =
            psy.map(|_| energy.unwrap_or_else(|| measurer.prediction_energy(mv, Some(pixels))));
        (stats, energy)
    })
}

/// Optional work/quality tradeoff, using already measured seed variance.
/// A saved13f TRAIN Antare oracle places the90%-retained-RD-gain quantile at
/// 0.009413; fixed0.0094 skips56.02% probe area in that diagnostic. This is
/// an empirical candidate gate, not a proof that other predictors cannot win.
pub(super) fn integer_probe_worth_trying(
    seed_variance: f32,
    lambda: f32,
    area: f32,
    params: &DecisionParams,
) -> bool {
    params.codec_fullpel_probe >= 0.5
        && (params.codec_fullpel_probe_min_lambdas <= 0.0
            || seed_variance >= lambda * area * params.codec_fullpel_probe_min_lambdas)
}

/// The source ME seed can miss an integer predictor on the coded reference.
/// A decision-neutral13f TRAIN oracle found omitted integer winners on11.53%
/// of Antare area (0.986% summed inter-RD potential, not a bitrate gain).
/// Keep the original candidate pool/refinement and try only one extra survivor.
pub(super) fn best_integer_neighbor<B: CodecBackend>(
    start: Mv,
    start_distortion: f32,
    block: &Block,
    mut stats_of: impl FnMut(Mv) -> Variance,
) -> Option<(Mv, Variance)> {
    // Variance is nonnegative. Strict ties keep the existing predictor, so
    // a zero-variance seed needs no probes (common on flat/static blocks).
    if start_distortion == 0.0 {
        return None;
    }
    let mut best = None;
    let mut distortion = start_distortion;
    for (dx, dy) in INTEGER_PROBE_CROSS {
        // Saturation could turn a full-pel coordinate into a fractional one.
        let (Some(x), Some(y)) = (
            start.x.checked_add(dx * MV_UNITS_PER_SAMPLE as i16),
            start.y.checked_add(dy * MV_UNITS_PER_SAMPLE as i16),
        ) else {
            continue;
        };
        let mv = Mv { x, y };
        let stats = stats_of(mv);
        let candidate = n_variance::<B>(stats, block) as f32;
        if candidate < distortion {
            distortion = candidate;
            best = Some((mv, stats));
            if candidate == 0.0 {
                return best;
            }
        }
    }
    best
}

/// Optional approximation, not a literal SVT threshold. Pinned SVT light-PD1
/// omits subpel for small/intra-bordered blocks (`product_coding_loop.c:2721`);
/// its VLPD0 variance model (:8241) compares residual variance/sample to lambda.
/// Here a cached ME seed below a tunable noise floor bypasses only refinement:
/// codec-filter ranking and intra/skip decisions still run normally.
/// At 0.05, five paired native runs reduced AV1 CPU 5.04%/3.86% and HEVC
/// 6.09%/2.09% (bodycam/crowd). Four-natural TRAIN full-frame VMAF v1
/// BD-rate changed +1.24% AV1/-0.09% HEVC; PSNR +1.00%/+0.92%.
/// The default stays disabled: this trades motion accuracy for speed.
/// Evidence: docs/handoff/overnight.md and its frozen seed-study paths.
pub(super) fn refine_codec_seed(
    start: (f32, f32, Mv),
    lambda: f32,
    area: f32,
    params: &DecisionParams,
    cost: impl RefineCost,
    quarter: impl QuarterSwitch,
) -> (f32, f32, Mv) {
    let gate = effective_subpel_seed_gate(area, lambda, start.2, params);
    if gate > 0.0 && start.1 < gate * lambda * area {
        start
    } else {
        refine_codec_subpel(start, params, cost, quarter)
    }
}

/// `decision.codec_subpel_seed_lambdas` plus its linear shift (`decision.subpel_seed_shift_*`,
/// `linear_threshold.rs`) at the block's λ, size and whether the seed is the
/// zero vector, clamped at 0. The frame's constant features are already in
/// the bias (`DecisionParams::with_frame_shift_features`). With every term 0
/// it is the fixed gate.
pub(super) fn effective_subpel_seed_gate(
    area: f32,
    lambda: f32,
    mv: Mv,
    params: &DecisionParams,
) -> f32 {
    let base = params.codec_subpel_seed_lambdas;
    let Some(shift) = LinearThreshold::new(
        params.subpel_seed_shift_bias,
        [
            params.subpel_seed_shift_lambda,
            params.subpel_seed_shift_size,
            params.subpel_seed_shift_zero_mv,
        ],
    ) else {
        return base;
    };
    let features = [
        log_lambda_feature(lambda),
        block_size_feature(area),
        flag_feature(mv == Mv::ZERO),
    ];
    (base + shift.at(&features)).max(0.0)
}

/// `skip_no_refine_lambdas` plus its linear shift
/// (`decision.skip_no_refine_shift_*`, `linear_threshold.rs`) at the block's
/// λ, clamped at 0; the frame's constant features are already in the bias.
/// With every term 0 it is the fixed gate.
pub(super) fn effective_skip_no_refine(lambda: f32, params: &DecisionParams) -> f32 {
    let base = params.skip_no_refine_lambdas;
    let Some(shift) = LinearThreshold::new(
        params.skip_no_refine_shift_bias,
        [params.skip_no_refine_shift_lambda],
    ) else {
        return base;
    };
    (base + shift.at(&[log_lambda_feature(lambda)])).max(0.0)
}

/// SVT's quarter-pel loop walks around the updated winner, rather than
/// evaluating one fixed cross. Its first-move bias is relative to the ME
/// starting vector, not to absolute zero, and disappears after the first
/// accepted move (`md_subpel_search_fixed_stage`, pinned SVT4.3.0).
pub(super) fn refine_codec_subpel(
    start: (f32, f32, Mv),
    params: &DecisionParams,
    mut cost: impl RefineCost,
    mut quarter: impl QuarterSwitch,
) -> (f32, f32, Mv) {
    if params.subpel_walk < 0.5 {
        return refine_subpel(
            start,
            0.0,
            (
                params.subpel_move_bias,
                params.subpel_move_bias_nonzero,
                params.subpel_fractional_bias,
            ),
            (QuarterStage::of(params), quarter_predict(params)),
            cost,
        );
    }
    let svt = params.subpel_walk >= 1.5;
    let directions = if svt {
        [(1, 0), (-1, 0), (0, 1), (0, -1)]
    } else {
        CROSS
    };
    let bias_percent = (params.subpel_move_bias * 100.0).round() as u64;
    let mut best = start;
    // A coordinate step may return to its previous centre. Reuse exact
    // distortion pairs rather than running motion compensation a second time.
    // Two legal TRAIN probes: -0.22% P instructions; exact synthetic streams.
    let mut previous_best = start;
    // The half stage's costs in `CROSS` order, and a measured quarter
    // stage's cost before it with the step its cheap alternative predicts.
    let mut half_stage = None;
    let mut measured = None;
    for step in SUBPEL_STEPS {
        let stage_origin = best.2;
        let old_bias = if stage_origin == Mv::ZERO {
            params.subpel_move_bias
        } else {
            params.subpel_move_bias_nonzero
        };
        // The half-sample cross uses the DSP's left, right, above, below
        // order. The SVT walk still visits the same costs in its own order.
        let half = (step != 1).then(|| cost.cost_four(cross_around(stage_origin, step, CROSS)));
        // A quarter stage after a half stage that did not move is the
        // adaptive switch's opportunity (`adapt.quarter`): run and
        // measured, or replaced by the step the half stage's costs predict.
        if step == 1
            && stage_origin == start.2
            && let Some(half) = half_stage
        {
            let bias = if svt {
                params.subpel_move_bias
            } else {
                old_bias
            };
            let predict = quarter_predict(params);
            match quarter.turn() {
                Turn::Preset => {}
                Turn::Cheap => return predicted_quarter(best, (half, bias), predict, &mut cost),
                Turn::Measure => measured = Some((best.0, predicted_vector(best, half, predict))),
            }
        }
        if let Some(half) = half {
            half_stage = Some(half);
        }
        for (i, (dx, dy)) in directions.into_iter().enumerate() {
            let centre = if step == 1 { best.2 } else { stage_origin };
            let mv = Mv {
                x: centre.x + dx * step,
                y: centre.y + dy * step,
            };
            let (c, d) = if mv == previous_best.2 {
                (previous_best.0, previous_best.1)
            } else if let Some(half) = half {
                half[if svt { i ^ 1 } else { i }]
            } else {
                cost.cost(mv)
            };
            let biased = if svt {
                if best.2 == start.2 {
                    ((c as u64 * bias_percent) / 100) as f32
                } else {
                    c
                }
            } else {
                c * old_bias
            };
            if biased < best.0 {
                previous_best = best;
                best = (c, d, mv);
            }
        }
    }
    // The cheap alternative keeps the whole gain where it predicts the
    // vector the quarter stage found, and none of it otherwise (it may keep
    // part: an upper bound of its loss).
    if let Some((before, predicted)) = measured {
        let kept = if predicted == Some(best.2) {
            before
        } else {
            best.0
        };
        quarter.record(before, kept);
    }
    best
}

/// The vector [`predicted_quarter`] would move the unmoved half-stage
/// winner `best` to under `predict`, before any probe of it.
fn predicted_vector(
    best: (f32, f32, Mv),
    half: [(f32, f32); 4],
    predict: QuarterPredict,
) -> Option<Mv> {
    if predict == QuarterPredict::Off {
        return None;
    }
    let (index, _) = predicted_step(best.1, half.map(|(_, d)| d))?;
    let (dx, dy) = CROSS[index];
    Some(Mv {
        x: best.2.x + dx,
        y: best.2.y + dy,
    })
}

/// The cheap vector (`cheap_vectors`, then the codec's refinement-only
/// `seeds`) of least bilinear distortion other than `search_mv`, as
/// `(distortion, vector)`; every distinct vector is measured once and noted
/// in `bilinear`. Merge lists repeat vectors (HEVC `crowd_mot17_09` QP 36:
/// 3.7% of all bilinear measurements were such repeats); the first of equal
/// minima wins either way.
pub(super) fn best_cheap_vector(
    cheap_vectors: &[Mv],
    seeds: &[Mv],
    search_mv: Mv,
    bilinear: &mut Vec<(Mv, f32)>,
    distortion_of: impl Fn(Mv) -> (f32, f32),
) -> Option<(f32, Mv)> {
    // Whether the `i`-th vector of cheap vectors then seeds repeats an
    // earlier one.
    let measured_before = |i: usize, mv: Mv| {
        let seen_seeds = i.saturating_sub(cheap_vectors.len());
        holds(&cheap_vectors[..i.min(cheap_vectors.len())], mv) || holds(&seeds[..seen_seeds], mv)
    };
    cheap_vectors
        .iter()
        .chain(seeds.iter())
        .enumerate()
        .filter(|&(i, &mv)| mv != search_mv && !measured_before(i, mv))
        .map(|(_, &mv)| {
            let distortion = distortion_of(mv).0;
            bilinear.push((mv, distortion));
            (distortion, mv)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

/// SVT-AV1's fixed-stage sub-sample search (`md_subpel_search_fixed_stage`):
/// from the starting `(cost, distortion, vector)`, try the four half-sample
/// neighbours, then the four quarter-sample neighbours of the best, each
/// move having to win by `move_bias` (`decision.subpel_move_bias`). `cost` gives (cost,
/// distortion) of a vector. Returns the best `(cost, distortion, vector)`.
///
/// Starts with distortion below `skip_below` are not refined (the backend's
/// [`CodecBackend::subpel_skip_variance`] times the block area). SVT's
/// level-8 exit (`var < 10 · area`) for every codec blocked all refinement
/// on clean, well-predicted content (`bodycam_airport` at 46–50 dB): AV1 coded
/// only whole-sample vectors where SVT uses quarter-sample ones. Removing it
/// (quick clips, PSNR-YUV BD): AV1 bodycam vs svtav1-m12 about +690% → +280%,
/// low-light −5 points; HEVC −1.1 points overall; H.264 unchanged at
/// −8.4% vs openh264 but +6 M instructions/frame on crowd, so H.264 keeps
/// the exit. AV1 +10 M instructions/frame on crowd.
pub(super) fn refine_subpel(
    start: (f32, f32, Mv),
    skip_below: f32,
    biases: (f32, f32, f32),
    stages: (QuarterStage, QuarterPredict),
    cost: impl RefineCost,
) -> (f32, f32, Mv) {
    walk_subpel(start, skip_below, biases, stages, cost, &mut ()).0
}

/// Where the sub-sample walk ([`walk_subpel`]) notes every vector it
/// measures, by its bilinear key: nowhere ([`refine_subpel`]), or the
/// finalists of the exact re-ranking ([`refine_subpel_finalists`]).
pub(super) trait WalkSink {
    fn note(&mut self, key: f32, mv: Mv);
}

impl WalkSink for () {
    #[inline]
    fn note(&mut self, _: f32, _: Mv) {}
}

impl WalkSink for FinalistList {
    #[inline]
    fn note(&mut self, key: f32, mv: Mv) {
        self.push(key, mv);
    }
}

/// [`refine_subpel`]'s walk, noting each measured vector in `sink`;
/// returns the best and whether the walk ran (the start was at or above
/// `skip_below`).
// Always inlined: each caller had its own copy of this walk before the
// two were shared (hot: every refined winner), and stays so.
#[inline(always)]
#[allow(
    clippy::inline_always,
    reason = "each caller keeps the inlined walk it had as a copy"
)]
pub(super) fn walk_subpel(
    (start_cost, start_distortion, start): (f32, f32, Mv),
    skip_below: f32,
    (zero_bias, nonzero_bias, fractional_bias): (f32, f32, f32),
    (quarter, predict): (QuarterStage, QuarterPredict),
    mut cost: impl RefineCost,
    sink: &mut impl WalkSink,
) -> ((f32, f32, Mv), bool) {
    let mut best = (start_cost, start_distortion, start);
    if start_distortion < skip_below {
        return (best, false);
    }
    sink.note(start_cost, start);
    for step in SUBPEL_STEPS {
        let centre = best.2;
        if step == 1 && quarter.skips(centre, start) {
            break;
        }
        // SVT biases only moves away from the zero vector. Leaving a
        // full-sample position adds interpolation work to the prediction;
        // moving between sub-sample positions does not, so that margin is
        // separate (`subpel_fractional_bias`).
        let move_bias = if centre == Mv::ZERO {
            zero_bias
        } else if centre.is_full_pel() {
            nonzero_bias
        } else {
            fractional_bias
        };
        // The four vectors of a stage share its centre: one batch. A vector
        // is taken only if `c * move_bias < best`, so one whose distortion
        // alone fails that against the stage's starting best need not be
        // priced.
        let mvs = cross_around(centre, step, CROSS);
        let costs = cost.cost_four_below(mvs, (best.0, move_bias));
        for (mv, (c, d)) in mvs.into_iter().zip(costs) {
            if c * move_bias < best.0 {
                best = (c, d, mv);
            }
            // Even when bilinear `c` was pruned by `move_bias`, the
            // finalists keep the best distortion candidates, so the exact
            // re-ranking can recover a sharp half/quarter-pel match that
            // bilinear blurred.
            sink.note(if c.is_finite() { c } else { d * move_bias }, mv);
        }
        // A half stage that did not move, before a quarter stage that will
        // not run: its costs predict the quarter step
        // (`decision.subpel_quarter_predict`).
        if predict != QuarterPredict::Off
            && step != 1
            && best.2 == centre
            && quarter.skips(centre, start)
        {
            best = predicted_quarter(best, (costs, move_bias), predict, &mut cost);
            sink.note(best.0, best.2);
            return (best, true);
        }
    }
    (best, true)
}

/// The half-stage winner `best` (unmoved) after the quarter step its
/// half-stage `costs` predict, under `predict` with the stage's `move_bias`.
fn predicted_quarter(
    best: (f32, f32, Mv),
    (costs, move_bias): ([(f32, f32); 4], f32),
    predict: QuarterPredict,
    cost: &mut impl RefineCost,
) -> (f32, f32, Mv) {
    let Some((index, predicted)) = predicted_step(best.1, costs.map(|(_, d)| d)) else {
        return best;
    };
    let (dx, dy) = CROSS[index];
    let mv = Mv {
        x: best.2.x + dx,
        y: best.2.y + dy,
    };
    match predict {
        QuarterPredict::Off => best,
        QuarterPredict::Probe => {
            let (c, d) = cost.cost_below(mv, (best.0, move_bias));
            if c * move_bias < best.0 {
                (c, d, mv)
            } else {
                best
            }
        }
        // Unmeasured: the cost falls by the predicted distortion gain.
        QuarterPredict::Model { strength } => {
            let gain = best.1 - predicted;
            if gain >= strength * best.1 {
                (best.0 - gain, predicted, mv)
            } else {
                best
            }
        }
    }
}

/// Whole-sample `start` (residual `start_stats`) of `block` refined to sub-sample
/// precision by residual variance alone: the half- then quarter-sample
/// cross walk of mode decision ([`refine_subpel`]) without rate, move bias
/// or early exit. Partition planning prices shapes at the vectors mode
/// decision would reach (`planner.rect_rd`).
pub(crate) fn refined_vector<B: CodecBackend>(
    measurer: &Measurer<'_>,
    block: &Block,
    (start, start_stats): (Mv, Variance),
) -> Mv {
    let distortion = |stats: Variance| {
        let distortion = n_variance::<B>(stats, block) as f32;
        (distortion, distortion)
    };
    let cost = BatchedCost {
        one: &|mv| distortion(measurer.measure(mv)),
        four: &|mvs| measurer.measure_four(mvs).map(distortion),
    };
    let (start_distortion, _) = distortion(start_stats);
    let no_bias = (1.0, 1.0, 1.0);
    refine_subpel(
        (start_distortion, start_distortion, start),
        0.0,
        no_bias,
        (QuarterStage::Always, QuarterPredict::Off),
        cost,
    )
    .2
}
