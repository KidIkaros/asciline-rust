//! The search's learned and fitted gates: the context gate and the
//! first-trial stop.

use crate::depth_context::NodeContext;
use crate::params::PlannerParams;
use crate::stop_inputs::{StopEvidence, StopInputs};
use crate::stop_value::StopNetwork;
use nc_analysis::linear_threshold::LinearThreshold;
use nc_dsp::Dsp;

/// The context gate (module docs; `planner.rd_split_deepen_context` and
/// `planner.rd_split_merge_context`).
#[derive(Debug, Clone, Copy)]
pub(super) struct ContextGate {
    /// A planned leaf tries the split where the smaller relative level is
    /// at most this.
    pub(super) deepen: i8,
    /// A planned split tries the leaf where the relative levels sum to at
    /// least this.
    pub(super) merge: i8,
}

/// The node size (log2) the post-trial stop's size feature is measured from.
const SHIFT_SIZE_ORIGIN: i8 = 4;

/// ln(planner margin) is clamped to at most this.
const SHIFT_MARGIN_MAX: f32 = 2.0;

/// Whether the post-trial stop reads the planner's margins, which it then
/// records (`encoder.rs`).
pub(in crate::encoder) fn stop_reads_margins(params: &PlannerParams) -> bool {
    params.rd_split_stop_margin != 0.0 || stop_reads_inputs(params)
}

/// Whether the stop network runs, which reads the planner's trial bytes at
/// each node (the planner then records them, `encoder.rs`).
pub(in crate::encoder) fn stop_reads_inputs(params: &PlannerParams) -> bool {
    StopNetwork::of(params).is_some()
}

/// The post-trial stop (`planner.rd_split_stop_*`): once a planned inter
/// node's planned candidate is coded, its alternatives (the ones the gates
/// admitted) are skipped where `bias + w · features > 0`, a linear score on
/// that coding's outcome ([`StopEvidence`]). What it skips: trials
/// after a planned candidate whose own coding already says the plan holds
/// (libaom's post-trial partition pruners read the same: the coded
/// candidate's rate, distortion and coefficients). Why safe: all terms 0
/// never stops (today's search exactly); it only removes trials, and a
/// tuned setting is adopted only on the held-out screens. The stop network
/// (`stop_value.rs`, `planner.rd_split_stop_net_*`) adds a learned term to
/// the score, on all the search knows at the node; its terms 0 leave the
/// linear score exactly.
#[derive(Debug, Clone, Copy)]
pub(super) struct FirstTrialStop {
    linear: Option<LinearThreshold<STOP_FEATURES>>,
    network: Option<StopNetwork>,
}

/// [`stop_features`]' count.
const STOP_FEATURES: usize = 10;

/// Samples of the 8x8 block the per-area features are counted per.
const STOP_UNIT_AREA: f32 = 64.0;

impl FirstTrialStop {
    pub(super) fn of(params: &PlannerParams) -> Option<Self> {
        let linear = LinearThreshold::new(
            params.rd_split_stop_bias,
            [
                params.rd_split_stop_cost,
                params.rd_split_stop_bits,
                params.rd_split_stop_distortion,
                params.rd_split_stop_skip,
                params.rd_split_stop_nonzero,
                params.rd_split_stop_planned_split,
                params.rd_split_stop_size,
                params.rd_split_stop_margin,
                params.rd_split_stop_neighbours,
                params.rd_split_stop_co_located,
            ],
        );
        let network = StopNetwork::of(params);
        (linear.is_some() || network.is_some()).then_some(Self { linear, network })
    }

    pub(super) fn stops(self, dsp: &Dsp, outcome: &StopEvidence) -> bool {
        let linear = self
            .linear
            .map_or(0.0, |linear| linear.at(&stop_features(outcome)));
        let network = self
            .network
            .map_or(0.0, |network| network.score(dsp, &StopInputs::new(outcome)));
        linear + network > 0.0
    }
}

/// The post-trial stop's linear features of the planned candidate's coding:
/// ln(1 + cost per sample / λ), ln(1 + bits per 8x8), ln(1 + distortion per
/// sample / λ) (0 without parts), skip, ln(1 + levels per 8x8), planned
/// split, size, ln margin, and the clamped context levels.
fn stop_features(e: &StopEvidence) -> [f32; STOP_FEATURES] {
    let per_lambda = |v: f32| (v / e.area / e.lambda.max(f32::MIN_POSITIVE)).ln_1p();
    let per_unit = |v: f32| (v * STOP_UNIT_AREA / e.area).ln_1p();
    let (bits, distortion) = e
        .parts
        .map_or((0.0, 0.0), |p| (per_unit(p.bits), per_lambda(p.distortion)));
    let nonzero_levels = e.summary.map_or(0, |s| s.nonzero_levels);
    let [neighbours, co_located] = clamped(e.context);
    [
        per_lambda(e.cost),
        bits,
        distortion,
        f32::from(u8::from(e.skip)),
        per_unit(f32::from(nonzero_levels)),
        f32::from(u8::from(e.planned_split)),
        f32::from(e.log2 as i8 - SHIFT_SIZE_ORIGIN),
        e.margin.max(1.0).ln().min(SHIFT_MARGIN_MAX),
        neighbours,
        co_located,
    ]
}

/// Relative levels beyond this count as this (the gate's thresholds were
/// fitted on levels clamped so).
const CONTEXT_LEVELS: i8 = 2;

impl ContextGate {
    /// Whether a planned leaf in `context` tries the split.
    pub(super) fn deepens(self, context: NodeContext) -> bool {
        context.neighbours.min(context.co_located) <= self.deepen
    }

    /// Whether a planned split in `context` tries the leaf.
    pub(super) fn merges(self, context: NodeContext) -> bool {
        let [neighbours, co_located] = clamped(context);
        neighbours + co_located >= f32::from(self.merge)
    }
}

/// The depth context's levels clamped to +-[`CONTEXT_LEVELS`].
fn clamped(context: NodeContext) -> [f32; 2] {
    [context.neighbours, context.co_located]
        .map(|v| f32::from(v.clamp(-CONTEXT_LEVELS, CONTEXT_LEVELS)))
}
