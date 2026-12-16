//! RD partition search (`planner.rd_split`): each node of an inter picture
//! is decided by coding its candidate partitions and keeping the cheapest
//! coded one, not by the planner's variance model alone.
//!
//! Why: the planner (`partition_plan.rs`, SVT-AV1's VLPD0) ranks partitions
//! by the variance of their whole-sample prediction: it misses the
//! transform, chroma and the real mode decision. Shapes and small blocks it
//! favours code worse (VVC multi-type tree: fixed QP J +4.6 %, +1.2 % with
//! the luma-only coded confirmation `planner.rect_rd`; small and
//! rectangular CUs code chroma 0.1-0.3 dB worse,
//! docs/analysis/tools-that-hurt-2026-11-20.md). A luma-only coded estimate
//! at planning time split more and lost (`planner.split_rd`, 2026-11-14).
//! `VVenC` decides its splits by coding them (`EncCu::xCompressCU`), as
//! SVT-AV1's PD1 refines PD0's depth by full mode decision.
//!
//! How: the plan proposes; at each node the search codes the planned
//! choice first, then the other candidates near it, each through the real
//! leaf path (mode decision and the codec's coder), and prices each over
//! the node with the codec ([`CodecBackend::node_trial_cost`]: all planes,
//! entropy-coded bits). A candidate is undone after pricing
//! ([`CodecBackend::undo_node_trial`]); the best so far is noted
//! ([`CodecBackend::keep_node_candidate`]) and put back when a later one
//! loses ([`CodecBackend::restore_node_candidate`]), so no node is coded
//! twice for its own sake.
//!
//! Candidates and pruning (the depth window as SVT's PD1 around PD0, the
//! rest as `VVenC`'s mode control):
//! - a quad split at most `rd_split_deeper` levels below a planned leaf, a
//!   leaf at most `rd_split_shallower` levels above the planned leaves;
//!   the backend's rectangular shapes where a leaf is tried
//!   (`rd_split_shapes`: everywhere, only at the plan's leaves, or only the
//!   planned shape);
//! - static nodes (pre-analysis) and nodes the planner may not change
//!   (the picture edge) keep the plan's choice;
//! - when the planned leaf codes as a skip CU, nothing smaller is tried
//!   (`rd_split_skip_exit`): smaller CUs cannot code less residual, and
//!   their extra partition and mode bits rarely buy prediction there;
//! - a split or shape stops as soon as its coded parts cost the best so far
//!   (exact: costs are nonnegative);
//! - a ternary shape only where the binary shape of its direction came
//!   within `rd_split_tt_margin` of the best (`VVenC`'s fast ternary rule);
//! - with `rd_split_margin`, a planned node tries the other way (split or
//!   leaf) only where the planner's cost of it was within that multiple of
//!   its choice's (`partition_plan::NodeMargins`): a classifier-style gate
//!   on the variance model's confidence, as Kvazaar's and Amestoy et al.'s
//!   (ICASSP 2019) learned trees search only their uncertain nodes;
//! - with `rd_split_context`, the context gate (`depth_context.rs`): a
//!   planned leaf tries the split only where a neighbour or the co-located
//!   leaf of the last frame is at least `-rd_split_deepen_context` levels
//!   smaller, a planned split tries the leaf only where the neighbours' and
//!   co-located levels relative to the node sum to at least
//!   `rd_split_merge_context`. What it skips: alternatives where the
//!   surroundings were coded at the planned size or coarser (for a split)
//!   or finer (for a leaf). Why safe: they only keep the plan. Measured
//!   (docs/handoff/rd-split-gate.md; fixed QP, quick draw, against the
//!   Default without the search): HEVC Default the full search J -5.4 % at
//!   +86 % P instructions, the gate -1 / -1 -4.2 % at +40 %; AV1 -4.7 % /
//!   +128 % and -3.5 % / +61 %; VVC +77 % and +40 % P instructions. (A
//!   refresh rotation searching one superblock in N ungated, so a size the
//!   gate keeps agreeing with is re-checked, was rejected 2026-11-21 and
//!   removed 2026-12-02: docs/analysis/param-purge-2026-12-02.md.)
//!
//! Key frames (`planner.key_rd_split`): the same search around the key
//! plan (`key_plan.rs`), whose leaf cost predicts DC from the source and
//! codes one transform, so it misses what a block's own direction, its
//! chroma and the reconstructed neighbours change. A key node has no
//! motion or pre-analysis: it tries the leaf and the quad split inside
//! the depth window (`key_rd_deeper`, `key_rd_shallower`, no smaller than
//! `intra_min_log2`), with the exact bound as its only pruning. Why a
//! key can afford it: one frame in a key interval, inherited by all the
//! others. The strong intra encoders decide partitions this way (libaom
//! `av1_rd_pick_partition`, SVT-AV1 PD1, `VVenC` `xCompressCU`); measured
//! in docs/analysis/key-frame-rdo-2026-11-21.md.
//!
//! Key shapes (`planner.key_rd_shapes`) may be gated by the
//! leaf's coded cost (`planner.key_rd_shape_min_cost`): no shape where the
//! leaf, coded first, costs less than that many λ per 8x8. What that skips:
//! shapes of leaves that already predict well, where a rectangle's extra
//! split and mode bits have little residual to win back (`VVenC` likewise
//! stops splitting a cheap CU). Measured in docs/handoff/vvc.md "Intra
//! multi-type tree".
//!
//! The key margin gate (`planner.key_rd_margin`, the margin gate above on
//! the key plan's margins): only nodes whose estimate nearly tied leaf
//! and split try the alternative. What it skips: the trials where the
//! estimate was decisive. Why that is safe: on the key RD labels (AV1,
//! HEVC, VP9 medium, 918 one-frame runs) the estimate's wrong decisions
//! sit at small margins: ratios under 1.05 hold about half the search's
//! gain, under 1.1 about three quarters, for a third to a half of the
//! extra coding (docs/analysis/intra-selection-2026-11-21.md). SVT-AV1's
//! PD1 depth refinement keeps a depth for the same reason, where PD0's
//! cost deviation to it is under a threshold (`DepthRefinementCtrls`).
//!
//! One value serves both directions: a separate merge margin
//! (`planner.key_rd_merge_margin`, removed 2026-12-03, never shipped) was
//! within 0.1 % and 0.05x of the single value on VVC, HEVC, AV1 and AV2
//! keys, VP9 -7.1 % at 1.73x against -6.9 % at 2.03x
//! (docs/analysis/intra-cheap-2026-11-21.md 4.9).
//!
//! Leaf first (`planner.key_rd_leaf_first`): where the plan split and the
//! leaf is tried, the leaf is coded first, so the split runs under the
//! leaf's cost as its bound. What it skips: the rest of a planned split
//! once its coded quadrants cost the leaf. Why safe: the bound is exact;
//! only an exact cost tie now keeps the leaf where it kept the split.
//! Measured (one key under search 2/2, hardware cycles on Zen 5): AV1
//! -2.2 % [-2.4, -2.1], VP9 -0.3 %, AV2 -0.2 %, VVC -0.1 %, HEVC +0.1 %.

use super::search_seeds::search_vector;
use super::{Encoder, FrameInputs, FramePictures};
use crate::backend::CodecBackend;
use crate::decision::{is_static, n_variance};
use crate::labels;
use crate::params::PlannerParams;
use crate::partition::Block;
use crate::partition_plan::Partition;
use crate::shape::{MAX_SHAPE_PARTS, PartitionShape};
use crate::stop_inputs::StopEvidence;
use candidates::{
    Candidate, Candidates, Gates, MAX_CANDIDATES, Planned, ShapeReach, TAIL_SATD_MIN_SPENT, pruned,
};
use gates::{ContextGate, FirstTrialStop};
use label_dump::candidate_tree;
use nc_common::{Picture, PlaneIndex, Source};
use nc_dsp::BlockSize;

// `rd_split` is loaded by `#[path]` from encoder.rs, so its children are found by path too.
#[path = "rd_split/candidates.rs"]
pub(super) mod candidates;
#[path = "rd_split/gates.rs"]
pub(super) mod gates;
#[path = "rd_split/label_dump.rs"]
mod label_dump;
pub(super) use gates::{stop_reads_inputs, stop_reads_margins};

/// The area (an 8x8 block) `planner.key_rd_shape_min_cost` is counted per.
const SHAPE_COST_UNIT_AREA: usize = 64;

/// The search's settings (`planner.rd_split*`).
#[derive(Debug, Clone, Copy)]
struct RdSplit {
    deeper: u8,
    shallower: u8,
    shapes: ShapeReach,
    /// `planner.key_rd_shape_min_cost` on key frames (0: off; inter: 0).
    shape_min_cost: f32,
    skip_exit: bool,
    tt_margin: f32,
    /// `planner.rd_split_margin` (0: no gate); on key frames
    /// `planner.key_rd_margin`, for planned leaves trying the split.
    margin: f32,
    /// The margin for planned splits trying the leaf: today `margin`
    /// (`planner.key_rd_merge_margin` was removed 2026-12-03; the label
    /// dump's ungated copy still sets it, so it goes with a later pass).
    merge_margin: f32,
    /// `planner.key_rd_leaf_first`.
    order: TrialOrder,
    /// The context gate's thresholds (`planner.rd_split_context`), `None`
    /// also on a superblock its refresh rotation searches ungated.
    context: Option<ContextGate>,
    /// Whether coded leaf sizes are recorded for the gate (it is on).
    record_depths: bool,
    /// `planner.rd_split_deepen_residual` (0: no gate).
    deepen_residual: f32,
    /// The post-trial stop (`planner.rd_split_stop_*`), `None` while off.
    stop: Option<FirstTrialStop>,
    /// `planner.rd_split_frame_period`: one inter frame in this many is
    /// searched.
    frame_period: u64,
    /// `planner.inter_min_log2` (key frames: `planner.intra_min_log2`): no
    /// split below it.
    min_log2: u8,
    /// Optional fraction of the estimated SATD tail that contributes to
    /// the prune test after a completed prefix.
    tail_satd: f32,
    /// Whether the search reports the partition it chose.
    tree: TreeReport,
    /// What a static node is offered.
    static_nodes: StaticNodes,
}

/// What the search offers a node pre-analysis finds static.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StaticNodes {
    /// The plan only, as the planner never splits one.
    KeepPlan,
    /// Its alternatives too: the label dump's ungated extras, recorded and
    /// never chosen (the planner's static rule needs their cost).
    Search,
}

/// Which candidate of a planned split is coded first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrialOrder {
    /// The planned split, then the leaf.
    PlannedFirst,
    /// The leaf where it is tried, then the split under the leaf's cost as
    /// its bound (`planner.key_rd_leaf_first`).
    LeafFirst,
}

/// Whether a search reports its chosen partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TreeReport {
    /// No: the coded state is the result.
    None,
    /// Yes: the partition transplant log files it (`transplant.rs`).
    ForRecord,
}

impl TreeReport {
    fn wanted(self) -> bool {
        self != Self::None
    }
}

/// What the search of one node reports.
struct Searched {
    /// The node's coded cost, where the caller asked for it.
    cost: f32,
    /// The partition chosen (`RdSplit::tree` only).
    tree: Option<Partition>,
}

impl RdSplit {
    /// An inter search with no candidates beyond the plan can use the
    /// ordinary walk when it has no depth map to update. A planned shape
    /// can still offer a square even with all square alternatives gated.
    fn follows_plan<B: CodecBackend>(
        self,
        plan: &Partition,
        sb_log2: u8,
        params: &PlannerParams,
    ) -> bool {
        let squares_closed =
            (self.deeper == 0 && self.shallower == 0) || (self.margin > 0.0 && self.margin <= 1.0);
        !self.record_depths
            && squares_closed
            && (!B::RECTANGULAR_LEAVES.provided()
                || (self.shapes == ShapeReach::Planned
                    && (params.rect_min_log2.round() >= f32::from(sb_log2) || !plan.has_shape())))
    }

    /// The search's settings, or `None` while `planner.rd_split` is off.
    fn of(params: &PlannerParams) -> Option<Self> {
        (params.rd_split >= 0.5).then(|| Self {
            deeper: params.rd_split_deeper.round() as u8,
            shallower: params.rd_split_shallower.round() as u8,
            shapes: match params.rd_split_shapes.round() as u8 {
                0 => ShapeReach::Planned,
                1 => ShapeReach::PlannedLeaves,
                _ => ShapeReach::Leaves,
            },
            shape_min_cost: 0.0,
            skip_exit: params.rd_split_skip_exit >= 0.5,
            tt_margin: params.rd_split_tt_margin,
            margin: params.rd_split_margin,
            merge_margin: params.rd_split_margin,
            order: TrialOrder::PlannedFirst,
            frame_period: params.rd_split_frame_period.round().max(1.0) as u64,
            deepen_residual: params.rd_split_deepen_residual,
            stop: FirstTrialStop::of(params),
            record_depths: params.rd_split_context >= 0.5,
            context: (params.rd_split_context >= 0.5).then(|| ContextGate {
                deepen: params.rd_split_deepen_context.round() as i8,
                merge: params.rd_split_merge_context.round() as i8,
            }),
            min_log2: params.inter_min_log2.round() as u8,
            tail_satd: params.rd_split_tail_satd,
            tree: TreeReport::None,
            static_nodes: StaticNodes::KeepPlan,
        })
    }

    /// The key-frame search's settings, or `None` while
    /// `planner.key_rd_split` is off: the depth window and the margin gate
    /// (on the key plan's margins), since every other gate of the inter
    /// search reads motion, residual or co-located leaves a key frame does
    /// not have.
    fn of_key(params: &PlannerParams) -> Option<Self> {
        (params.key_rd_split >= 0.5).then(|| Self {
            deeper: params.key_rd_deeper.round() as u8,
            shallower: params.key_rd_shallower.round() as u8,
            shapes: match (
                params.key_rd_shapes >= 0.5,
                params.key_rd_shape_leaves >= 0.5,
            ) {
                (false, _) => ShapeReach::Planned,
                (true, false) => ShapeReach::PlannedLeaves,
                (true, true) => ShapeReach::Leaves,
            },
            shape_min_cost: params.key_rd_shape_min_cost,
            skip_exit: false,
            tt_margin: 0.0,
            margin: params.key_rd_margin,
            merge_margin: params.key_rd_margin,
            order: if params.key_rd_leaf_first >= 0.5 {
                TrialOrder::LeafFirst
            } else {
                TrialOrder::PlannedFirst
            },
            frame_period: 1,
            deepen_residual: 0.0,
            stop: None,
            record_depths: false,
            context: None,
            min_log2: params.intra_min_log2.round() as u8,
            tail_satd: 0.0,
            tree: TreeReport::None,
            static_nodes: StaticNodes::KeepPlan,
        })
    }
}

impl<B: CodecBackend> Encoder<B> {
    /// Whether the RD partition search may run on this frame: the backend
    /// has node trials and nothing constrains the leaves (no intra
    /// refresh, random decisions or spatial layers).
    pub(super) fn rd_split_applies(&self) -> bool {
        B::NODE_TRIALS && self.window.is_none() && self.random.is_none() && self.spatial.is_none()
    }

    /// Code superblock `sb` as planned (`plan`, on inter frames), or by the
    /// RD partition search around the plan where `planner_params` turn it
    /// on and the frame allows it.
    pub(super) fn code_superblock(
        &mut self,
        sb: Block,
        plan: Option<&Partition>,
        pictures: FramePictures<'_>,
        inter: Option<&FrameInputs<'_>>,
        planner_params: &PlannerParams,
    ) {
        // A superblock a skip test settled whole (`settled_squares.rs`) is
        // coded as planned: nothing in it was measured, so the search has
        // nothing to weigh.
        if let Some(plan) = plan.filter(|_| inter.is_some() && self.settled.settled(&sb).is_some())
        {
            return self.code_node(sb, Some(plan), pictures, inter);
        }
        let rd = match inter {
            // A transplanted partition is coded as it is (`transplant.rs`).
            Some(_) if self.replays_partitions() => None,
            Some(_) => RdSplit::of(planner_params),
            None => RdSplit::of_key(planner_params),
        }
        .filter(|_| self.rd_split_applies());
        let rd = match rd {
            Some(rd) if inter.is_some() && !self.searches_this_frame(&rd) => {
                self.depths.hold();
                None
            }
            rd => rd,
        };
        match (plan, rd) {
            (Some(plan), Some(rd))
                if inter.is_some()
                    && self.labels.is_none()
                    && !self.records_partitions()
                    && rd.follows_plan::<B>(plan, sb.log2_size(), planner_params) =>
            {
                self.code_node(sb, Some(plan), pictures, inter);
            }
            (Some(plan), Some(rd)) => {
                if rd.record_depths {
                    self.depths
                        .fit(self.layer.coded_width, self.layer.coded_height);
                }
                let record = inter.is_some() && self.records_partitions();
                let rd = RdSplit {
                    tree: if record {
                        TreeReport::ForRecord
                    } else {
                        TreeReport::None
                    },
                    ..rd
                };
                let searched =
                    self.search_node(sb, Planned::Plan(plan), pictures, inter, (rd, false));
                if let Some(tree) = searched.tree.filter(|_| record) {
                    self.record_partition(&sb, &tree);
                }
            }
            (plan, _) => {
                if let Some(plan) = plan.filter(|_| inter.is_some()) {
                    self.record_partition(&sb, plan);
                }
                self.code_node(sb, plan, pictures, inter);
            }
        }
    }

    /// Whether this frame is one the search runs on
    /// (`planner.rd_split_frame_period`). What it skips: the search on the
    /// other inter frames, which code their plan. Why: the search's partitions
    /// improve the references the frames between draw on.
    fn searches_this_frame(&self, rd: &RdSplit) -> bool {
        self.next_index
            .saturating_sub(1)
            .is_multiple_of(rd.frame_period)
    }

    /// Code node `node` (`frame`: its inter inputs, `None` on a key frame)
    /// by the RD partition search around `plan`; returns the coded cost when another node needs it for a
    /// pruning bound. The backend keeps the chosen coding and each node
    /// records its own depth, so no second partition tree is needed.
    #[allow(
        clippy::too_many_lines,
        reason = "the candidate loop also owns rollback and commit"
    )]
    fn search_node(
        &mut self,
        node: Block,
        planned: Planned<'_>,
        mut pictures: FramePictures<'_>,
        frame: Option<&FrameInputs<'_>>,
        (rd, cost_needed): (RdSplit, bool),
    ) -> Searched {
        let (width, height) = (self.layer.coded_width, self.layer.coded_height);
        if node.x >= width || node.y >= height {
            // Outside: no syntax.
            return Searched {
                cost: 0.0,
                tree: rd.tree.wanted().then_some(Partition::Leaf(None)),
            };
        }
        if !node.is_inside(width, height) {
            // The picture edge forces the split (the plan splits it too).
            let split = self.code_split(
                node,
                planned,
                pictures.reborrow(),
                frame,
                rd,
                (f32::INFINITY, cost_needed),
            );
            let (cost, children) = split.expect("an unbounded split is never abandoned");
            return Searched {
                cost,
                tree: children.map(Partition::Split),
            };
        }
        let candidates = self.candidates(&node, planned, frame, rd);
        // The label dump (`labels.rs`) also codes the candidates the
        // preset's gates leave out; they are recorded, never chosen.
        let extras = self
            .labels
            .as_ref()
            .is_some_and(|l| l.records_nodes())
            .then(|| self.ungated_extras(&node, planned, frame, rd, &candidates));
        let full = extras.is_some();
        let preset_count = candidates.len;
        if preset_count == 1 && !cost_needed && !full {
            let choice = candidates.list[0];
            let (coded, children) = self.code_candidate(
                node,
                choice,
                planned,
                pictures.reborrow(),
                frame,
                (rd, f32::INFINITY),
            );
            debug_assert!(coded, "the only candidate is unbounded");
            self.record_leaves(&node, choice, rd);
            return Searched {
                cost: 0.0,
                tree: rd.tree.wanted().then(|| candidate_tree(choice, children)),
            };
        }
        let count = preset_count + extras.as_ref().map_or(0, |e| e.len);
        // Candidate `i` and whether the preset codes it (`false`: an extra).
        let at = |i: usize| match &extras {
            Some(extras) if i >= preset_count => (extras.list[i - preset_count], false),
            _ => (candidates.list[i], true),
        };
        if count == 1 {
            self.backend.begin_node_pricing(&node, pictures.recon);
        } else {
            self.backend.begin_node_trial(&node, pictures.recon);
        }
        let label = self.open_node_label(&node, planned, candidates.as_slice()[0], (rd, frame));
        let mark = self.engine_mark();
        let mut kept = self.take_kept();
        let mut best: Option<(f32, Candidate)> = None;
        // The chosen split's partitions (`RdSplit::tree`).
        let mut best_children = None;
        // Whether the coded state is the best candidate's.
        let mut best_is_coded = false;
        // The binary shapes' costs (horizontal, vertical), for the ternary
        // rule.
        let mut binary = [f32::INFINITY; 2];
        // Whether the preset stopped here (the skip exit): the dump codes
        // the rest, the preset's choice is made.
        let mut stopped = false;
        // The leaf's coded cost, for the shapes' cost gate, and the cost
        // below which a leaf tries no shape.
        let mut leaf_cost = None;
        let cheap_leaf_cost =
            rd.shape_min_cost * self.backend.lambda() * (node.area() / SHAPE_COST_UNIT_AREA) as f32;
        for i in 0..count {
            let (candidate, preset) = at(i);
            let bound = best.as_ref().map_or(f32::INFINITY, |b| b.0);
            let admitted = preset
                && !pruned(candidate, rd, bound, binary)
                && !(matches!(candidate, Candidate::Shape(_))
                    && leaf_cost.is_some_and(|cost| cost < cheap_leaf_cost));
            let eligible = admitted && !stopped;
            if admitted {
                self.record_admitted(label, candidate);
            }
            if !eligible && !full {
                continue;
            }
            // The dump codes every candidate in full.
            if i > 0 {
                self.backend.undo_node_trial(pictures.recon);
                self.undo_engine(&mark);
            }
            let started = self.label_mark();
            // The preset's own candidates are coded as the preset codes them,
            // bound and all, so every side effect the search keeps (the second
            // reference's usage, the depth map, backend state outside the node
            // trial) is the preset's. A candidate the preset abandons at its
            // bound is recorded so, its bound a lower bound of its cost: coding
            // it on in full left state behind (AV2 slow, 2026-11-22). The dump's
            // extra codings (candidates the preset leaves out) put the side
            // effects back after them.
            let side = (!eligible).then(|| self.dump_side_state(&node));
            let bound_for = |eligible: bool| if eligible { bound } else { f32::INFINITY };
            let (coded, children) = self.code_candidate(
                node,
                candidate,
                planned,
                pictures.reborrow(),
                frame,
                (rd, bound_for(eligible)),
            );
            if let Some(side) = side {
                self.restore_dump_side_state(&node, &side);
            }
            if full && eligible && !coded {
                self.record_abandoned(label, candidate, (bound, started));
            }
            best_is_coded = false;
            if !coded {
                continue;
            }
            let cost = self.node_trial_cost_of(&node, pictures.source, pictures.recon);
            let parts = label.and_then(|_| {
                self.backend
                    .node_trial_parts(pictures.source, pictures.recon)
            });
            let summary = label.and_then(|_| self.backend.node_trial_summary());
            self.record_candidate(
                label,
                candidate,
                (cost, started),
                (eligible, parts, summary),
            );
            if i == 0 {
                self.record_first_candidate(label, &mark);
            }
            if !eligible {
                continue;
            }
            if let Candidate::Shape(shape) = candidate
                && shape.part_count() == 2
            {
                binary[usize::from(!shape.is_horizontal())] = cost;
            }
            if candidate == Candidate::Leaf {
                leaf_cost = Some(cost);
            }
            if cost >= bound {
                continue;
            }
            best = Some((cost, candidate));
            best_children = children;
            best_is_coded = true;
            let skip_exit = i == 0
                && candidate == Candidate::Leaf
                && rd.skip_exit
                && self.backend.last_cu_skipped();
            let stop_point = i == 0 && frame.is_some() && !matches!(planned, Planned::Below(_));
            let evidence = (stop_point && (rd.stop.is_some() || label.is_some()))
                .then(|| self.stop_evidence(&node, planned, cost, pictures.source, pictures.recon));
            if let Some(evidence) = &evidence {
                self.record_stop_inputs(label, evidence);
            }
            let post_trial_stop = rd
                .stop
                .zip(evidence.as_ref())
                .is_some_and(|(stop, evidence)| stop.stops(&self.dsp, evidence));
            if skip_exit || post_trial_stop {
                stopped = true;
                if !full {
                    break;
                }
            }
            if i + 1 < count {
                self.backend.keep_node_candidate(pictures.recon);
                self.keep_engine(&mark, &mut kept);
            }
        }
        let (cost, candidate) = best.expect("the first candidate is unbounded");
        self.close_node_label(label, candidate);
        if !best_is_coded {
            self.backend.restore_node_candidate(pictures.recon);
            self.restore_engine(&mark, &kept);
        }
        self.return_kept(kept);
        self.backend.end_node_trial();
        self.record_leaves(&node, candidate, rd);
        let tree = rd
            .tree
            .wanted()
            .then(|| candidate_tree(candidate, best_children));
        Searched { cost, tree }
    }

    /// Code `candidate` of `node` under `bound`; returns whether it was coded
    /// in full (a split or shape stops at the bound) and a split's children.
    #[allow(clippy::type_complexity, reason = "the search's own result pair")]
    fn code_candidate(
        &mut self,
        node: Block,
        candidate: Candidate,
        planned: Planned<'_>,
        pictures: FramePictures<'_>,
        frame: Option<&FrameInputs<'_>>,
        (rd, bound): (RdSplit, f32),
    ) -> (bool, Option<Box<[Partition; 4]>>) {
        match candidate {
            Candidate::Leaf => {
                self.code_leaf_candidate(node, planned, pictures, frame);
                (true, None)
            }
            Candidate::Split => {
                match self.code_split(node, planned, pictures, frame, rd, (bound, false)) {
                    Some((_, children)) => (true, children),
                    None => (false, None),
                }
            }
            Candidate::Shape(shape) => (
                self.code_shape(node, shape, planned, pictures, frame, (rd.tail_satd, bound)),
                None,
            ),
        }
    }

    /// The candidates of `node` (inside the picture), the planned choice
    /// first.
    fn candidates(
        &self,
        node: &Block,
        planned: Planned<'_>,
        frame: Option<&FrameInputs<'_>>,
        rd: RdSplit,
    ) -> Candidates {
        let log2 = node.log2_size();
        let can_split = log2 > self.backend.min_block_log2() && log2 > rd.min_log2;
        let can_leaf = log2 <= self.backend.max_leaf_log2();
        let mut candidates = Candidates {
            list: [Candidate::Leaf; MAX_CANDIDATES],
            len: 0,
        };
        let pre = frame.and_then(|frame| frame.pre);
        let static_node = rd.static_nodes == StaticNodes::KeepPlan
            && !matches!(planned, Planned::Below(1..))
            && pre.is_some_and(|pre| is_static::<B>(pre, node));
        let (leaf, split) = match planned {
            Planned::Plan(Partition::Leaf(_)) => {
                candidates.push(Candidate::Leaf);
                let split = !static_node
                    && can_split
                    && rd.deeper > 0
                    && self.within_margin(node, rd.margin)
                    && rd
                        .context
                        .is_none_or(|gate| gate.deepens(self.depths.of(node)))
                    && self.residual_deepens(node, planned, rd);
                (true, split)
            }
            Planned::Plan(Partition::Shaped(shape, _)) => {
                candidates.push(Candidate::Shape(*shape));
                (can_leaf, can_split && rd.deeper > 0)
            }
            Planned::Plan(plan @ Partition::Split(_)) => {
                let leaf = !static_node
                    && can_leaf
                    && rd.shallower > 0
                    && self.within_margin(node, rd.merge_margin)
                    && log2 - plan.smallest_side_log2(log2) <= rd.shallower
                    && rd
                        .context
                        .is_none_or(|gate| gate.merges(self.depths.of(node)));
                if !(leaf && rd.order == TrialOrder::LeafFirst) {
                    candidates.push(Candidate::Split);
                }
                (leaf, true)
            }
            Planned::Below(levels) => (can_leaf, can_split && levels < rd.deeper),
        };
        if static_node {
            // A static node keeps the plan, as the planner never splits one.
            if candidates.len == 0 {
                candidates.push(Candidate::Leaf);
            }
            return candidates;
        }
        if leaf {
            candidates.push(Candidate::Leaf);
        }
        if split {
            candidates.push(Candidate::Split);
        }
        let planned_leaf = matches!(
            planned,
            Planned::Plan(Partition::Leaf(_) | Partition::Shaped(..))
        );
        let shapes = match rd.shapes {
            ShapeReach::Planned => false,
            ShapeReach::PlannedLeaves => planned_leaf,
            ShapeReach::Leaves => leaf,
        };
        // The backend declares its rectangles (`CodecBackend::
        // RECTANGULAR_LEAVES`).
        if shapes && B::RECTANGULAR_LEAVES.provided() {
            for shape in self.legal_shapes(node).iter() {
                candidates.push(Candidate::Shape(shape));
            }
        }
        candidates
    }

    /// The gates' verdicts at `node` under `rd`.
    fn gates(&self, node: &Block, planned: Planned<'_>, rd: RdSplit) -> Gates {
        let deepen = self.within_margin(node, rd.margin);
        let merge = self.within_margin(node, rd.merge_margin);
        // The context gate (module docs).
        let context = rd.context.map(|gate| (gate, self.depths.of(node)));
        Gates::of([
            (deepen, labels::GATE_MARGIN_DEEPEN),
            (merge, labels::GATE_MARGIN_MERGE),
            (
                context.is_none_or(|(gate, context)| gate.deepens(context)),
                labels::GATE_CONTEXT_DEEPEN,
            ),
            (
                self.residual_deepens(node, planned, rd),
                labels::GATE_RESIDUAL_DEEPEN,
            ),
            (
                context.is_none_or(|(gate, context)| gate.merges(context)),
                labels::GATE_CONTEXT_MERGE,
            ),
        ])
    }

    /// The planner's stored margin is at least 1, including unknown nodes.
    fn within_margin(&self, node: &Block, margin: f32) -> bool {
        margin <= 0.0
            || (margin > 1.0
                && self
                    .plan_margins
                    .as_ref()
                    .is_none_or(|margins| margins.get(node) < margin))
    }

    /// The planned candidate's coding of `node` at `cost`, and what the
    /// search knew of the node, for the post-trial stop and its network.
    fn stop_evidence(
        &mut self,
        node: &Block,
        planned: Planned<'_>,
        cost: f32,
        source: &Source<'_>,
        recon: &Picture,
    ) -> StopEvidence {
        let margins = self.plan_margins.as_ref();
        StopEvidence {
            log2: node.log2_size(),
            area: node.area() as f32,
            lambda: self.backend.lambda(),
            cost,
            parts: self.backend.node_trial_parts(source, recon),
            skip: self.backend.last_cu_skipped(),
            summary: self.backend.node_trial_summary(),
            planned_split: matches!(planned, Planned::Plan(Partition::Split(_))),
            margin: margins.map_or(1.0, |margins| margins.get(node)),
            context: self.depths.of(node),
            trial: margins.and_then(|margins| margins.inputs(node)),
        }
    }

    /// The residual gate (`planner.rd_split_deepen_residual`): whether a
    /// planned leaf's residual variance per sample at its search vector
    /// reaches the threshold in λ. What it skips: the split below leaves
    /// whose prediction already leaves little residual, where smaller
    /// blocks have little left to predict better. Measured:
    /// docs/handoff/rd-split-gate.md.
    fn residual_deepens(&self, node: &Block, planned: Planned<'_>, rd: RdSplit) -> bool {
        let Planned::Plan(Partition::Leaf(Some(stats))) = planned else {
            return true;
        };
        if rd.deepen_residual <= 0.0 {
            return true;
        }
        let area = (node.width() * node.height()) as f32;
        let per_sample = n_variance::<B>(stats.search, node) as f32 / area;
        per_sample >= rd.deepen_residual * self.backend.lambda()
    }

    /// Code `node` as one leaf, with the plan's statistics if it planned
    /// one.
    fn code_leaf_candidate(
        &mut self,
        node: Block,
        planned: Planned<'_>,
        pictures: FramePictures<'_>,
        frame: Option<&FrameInputs<'_>>,
    ) {
        let stats = match planned {
            Planned::Plan(Partition::Leaf(stats)) => stats.as_ref(),
            _ => None,
        };
        self.partition_syntax(node, false);
        self.code_leaf(node, stats, pictures, frame);
    }

    /// Code `node` split into quadrants, each searched; `None` once the
    /// coded quadrants cost `bound` (the rest is left uncoded), else the
    /// cost and, for the leaf pass, the quadrants' chosen partitions.
    fn code_split(
        &mut self,
        node: Block,
        planned: Planned<'_>,
        pictures: FramePictures<'_>,
        frame: Option<&FrameInputs<'_>>,
        rd: RdSplit,
        (bound, return_cost): (f32, bool),
    ) -> Option<(f32, Option<Box<[Partition; 4]>>)> {
        let FramePictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        self.partition_syntax(node, true);
        let mut spent = 0.0;
        let mut trees = rd
            .tree
            .wanted()
            .then(|| Box::new(std::array::from_fn(|_| Partition::Leaf(None))));
        let children = node.quadrants();
        for (i, child) in children.iter().copied().enumerate() {
            if self.parts_lose(
                &children,
                i,
                frame,
                (source, reference),
                (rd.tail_satd, spent, bound),
            ) {
                return None;
            }
            let child_planned = match planned {
                Planned::Plan(Partition::Split(plans)) => Planned::Plan(&plans[i]),
                Planned::Plan(_) => Planned::Below(1),
                Planned::Below(levels) => Planned::Below(levels + 1),
            };
            let pictures = FramePictures {
                source,
                reference,
                secondary,
                recon: &mut *recon,
            };
            // The caller prices a competing split as a whole. Child prices
            // are needed only for pruning the unencoded suffix or when a
            // forced edge split must return its accumulated cost.
            let cost_needed = return_cost || (bound.is_finite() && i + 1 < children.len());
            let searched =
                self.search_node(child, child_planned, pictures, frame, (rd, cost_needed));
            spent += searched.cost;
            if let (Some(trees), Some(tree)) = (trees.as_mut(), searched.tree) {
                trees[i] = tree;
            }
        }
        Some((spent, trees))
    }

    /// Code `node` as the leaves of `shape`; `false` once the coded leaves
    /// cost `bound`.
    fn code_shape(
        &mut self,
        node: Block,
        shape: PartitionShape,
        planned: Planned<'_>,
        pictures: FramePictures<'_>,
        frame: Option<&FrameInputs<'_>>,
        (tail_satd, bound): (f32, f32),
    ) -> bool {
        let FramePictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        let unplanned = [None; MAX_SHAPE_PARTS];
        let stats = match planned {
            Planned::Plan(Partition::Shaped(s, stats)) if *s == shape => stats.as_ref(),
            _ => &unplanned,
        };
        self.shape_syntax(node, shape);
        let mut spent = 0.0;
        let parts = shape.parts(&node);
        let part_count = shape.part_count();
        let parts = &parts[..part_count];
        for (i, (part, part_stats)) in parts.iter().copied().zip(stats).enumerate() {
            if self.parts_lose(
                parts,
                i,
                frame,
                (source, reference),
                (tail_satd, spent, bound),
            ) {
                return false;
            }
            let pictures = FramePictures {
                source,
                reference,
                secondary,
                recon: &mut *recon,
            };
            let price = bound.is_finite() && i + 1 < part_count;
            if price {
                self.backend.begin_node_pricing(&part, pictures.recon);
            }
            self.code_leaf(part, part_stats.as_ref(), pictures, frame);
            if price {
                spent += self.node_trial_cost_of(&part, source, recon);
                self.backend.end_node_trial();
            }
        }
        true
    }

    /// Whether a split or shape coding `parts` stops before part `next`:
    /// its first parts have `spent` the `bound` (exact: costs are
    /// nonnegative), or, past [`TAIL_SATD_MIN_SPENT`] of it with
    /// `rd_split_tail_satd` (`fraction`) on, the rest's estimate says it
    /// will ([`Self::satd_tail_loses`]).
    fn parts_lose(
        &self,
        parts: &[Block],
        next: usize,
        frame: Option<&FrameInputs<'_>>,
        pictures: (&Source<'_>, &Picture),
        (fraction, spent, bound): (f32, f32, f32),
    ) -> bool {
        spent >= bound
            || (next > 0
                && fraction > 0.0
                && spent >= TAIL_SATD_MIN_SPENT * bound
                && self.satd_tail_loses(parts, next, frame, pictures, (fraction, spent, bound)))
    }

    /// Heuristic for a split or shape whose coded prefix already spends
    /// most of the budget. Scale the remaining parts' sampled luma SATD
    /// by the actual coded cost per unit of SATD in the prefix.
    #[inline(never)]
    fn satd_tail_loses(
        &self,
        parts: &[Block],
        done: usize,
        frame: Option<&FrameInputs<'_>>,
        (source, reference): (&Source<'_>, &Picture),
        (fraction, spent, bound): (f32, f32, f32),
    ) -> bool {
        // The estimate predicts from the reference: inter frames only.
        let Some(frame) = frame else {
            return false;
        };
        let source = source.plane(PlaneIndex::Y);
        let reference = reference.plane(PlaneIndex::Y);
        let mut prefix = 0u32;
        let mut tail = 0u32;
        for (i, part) in parts.iter().enumerate() {
            // Sample the centre at the analysis vector. This is a proxy
            // for cost, including when the coder ultimately picks another
            // vector or intra.
            let side = 8.min(part.width().min(part.height()));
            let x = part.x + (part.width() - side) / 2;
            let y = part.y + (part.height() - side) / 2;
            let (dx, dy) = search_vector::<B>(frame.motion, part).full_pel();
            let Some(src) = source.region(x, y, side, side) else {
                return false;
            };
            let (x, y) = (x as isize, y as isize);
            let Some(pred) = reference.region(x + dx as isize, y + dy as isize, side, side) else {
                return false;
            };
            let size = BlockSize::new(side, side).expect("SATD block size");
            let satd = self.dsp.satd(size, &src, &pred) * (part.area() / (side * side)) as u32;
            if i < done {
                prefix += satd;
            } else {
                tail += satd;
            }
        }
        prefix != 0 && fraction * spent * tail as f32 >= (bound - spent) * prefix as f32
    }

    /// Record `node`'s coded leaves for the context gate. A split's
    /// children recorded their own when searched; a leaf or shape records
    /// the node (an earlier split candidate's children may have recorded
    /// smaller ones).
    fn record_leaves(&mut self, node: &Block, candidate: Candidate, rd: RdSplit) {
        if !rd.record_depths {
            return;
        }
        let log2 = node.log2_size();
        let smallest = match candidate {
            Candidate::Leaf => log2,
            Candidate::Shape(shape) => shape.log2_min_side(log2),
            Candidate::Split => return,
        };
        self.depths.record(node, smallest);
    }
}
