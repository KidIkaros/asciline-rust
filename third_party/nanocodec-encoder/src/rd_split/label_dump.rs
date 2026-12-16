//! The label dump's hooks into the RD partition search (`labels.rs`): the
//! search state saved around a node trial, and the records of each node's
//! candidates; each does nothing while the dump is off.

use super::super::engine_trial::EngineMark;
use super::super::{Encoder, FrameInputs};
use super::candidates::{Candidate, Candidates, MAX_CANDIDATES, Planned, ShapeReach};
use super::{RdSplit, StaticNodes};
use crate::backend::CodecBackend;
use crate::labels;
use crate::partition::Block;
use crate::partition_plan::Partition;
use crate::shape::MAX_SHAPE_PARTS;
use crate::stop_inputs::{StopEvidence, StopInputs};

/// The search's state outside the node trial (`Encoder::dump_side_state`).
pub(super) struct DumpSide {
    usage: Option<crate::second_reference::Usage>,
    depths: crate::depth_context::DepthSnapshot,
}

/// The selected tree when the caller needs to walk it again.
pub(super) fn candidate_tree(
    candidate: Candidate,
    children: Option<Box<[Partition; 4]>>,
) -> Partition {
    match (candidate, children) {
        (Candidate::Split, Some(children)) => Partition::Split(children),
        (Candidate::Shape(shape), _) => Partition::Shaped(shape, Box::new([None; MAX_SHAPE_PARTS])),
        _ => Partition::Leaf(None),
    }
}

/// The label dump's slot of `candidate` (`labels.rs`).
fn label_slot(candidate: Candidate) -> u8 {
    match candidate {
        Candidate::Leaf => labels::SLOT_LEAF,
        Candidate::Split => labels::SLOT_SPLIT,
        Candidate::Shape(shape) => labels::shape_slot(shape),
    }
}

/// The label dump's hooks into the search (`labels.rs`): each does nothing
/// while the dump is off.
impl<B: CodecBackend> Encoder<B> {
    /// The candidates of `node` the preset's gates leave out of `preset`:
    /// those of the same depth window with no margin, context, residual or
    /// motion gate, every shape where a leaf is tried, and a static node's
    /// alternatives (the planner's static rule needs their cost too).
    pub(super) fn ungated_extras(
        &self,
        node: &Block,
        planned: Planned<'_>,
        frame: Option<&FrameInputs<'_>>,
        rd: RdSplit,
        preset: &Candidates,
    ) -> Candidates {
        let ungated = RdSplit {
            margin: 0.0,
            merge_margin: 0.0,
            context: None,
            deepen_residual: 0.0,
            shape_min_cost: 0.0,
            shapes: ShapeReach::Leaves,
            static_nodes: StaticNodes::Search,
            ..rd
        };
        let mut extras = Candidates {
            list: [Candidate::Leaf; MAX_CANDIDATES],
            len: 0,
        };
        for &candidate in self.candidates(node, planned, frame, ungated).as_slice() {
            if !preset.as_slice().contains(&candidate) {
                extras.push(candidate);
            }
        }
        extras
    }

    /// What the search keeps of a coding beyond the node trial's undo (the
    /// second reference's usage, `node`'s cells of the depth map), saved
    /// before a coding the preset would not make.
    pub(super) fn dump_side_state(&self, node: &Block) -> DumpSide {
        DumpSide {
            usage: self
                .layer
                .second
                .as_ref()
                .map(crate::second_reference::SecondReference::usage),
            depths: self.depths.save(node),
        }
    }

    /// Put back what [`Self::dump_side_state`] saved.
    pub(super) fn restore_dump_side_state(&mut self, node: &Block, side: &DumpSide) {
        if let (Some(second), Some(usage)) = (self.layer.second.as_mut(), side.usage) {
            second.set_usage(usage);
        }
        self.depths.restore(node, &side.depths);
    }

    /// The dump's clock and work counters (0 while it is off).
    pub(in crate::encoder) fn label_mark(&self) -> labels::LabelMark {
        self.labels.as_ref().map_or_else(Default::default, |l| {
            l.mark(self.decision_scratch.search_positions())
        })
    }

    /// Open the record of searched `node`, whose preset tries `first` first.
    /// Its record holds the planner's margin, the depth context and the
    /// gates' verdicts under the preset's `rd`.
    pub(super) fn open_node_label(
        &mut self,
        node: &Block,
        planned: Planned<'_>,
        first: Candidate,
        (rd, frame): (RdSplit, Option<&FrameInputs<'_>>),
    ) -> Option<u32> {
        if !self.labels.as_ref().is_some_and(|l| l.records_nodes()) {
            return None;
        }
        let (slot, margin) = match planned {
            Planned::Plan(_) => (
                label_slot(first),
                self.plan_margins.as_ref().map_or(f32::NAN, |m| m.get(node)),
            ),
            Planned::Below(_) => (labels::SLOT_NONE, f32::NAN),
        };
        let gates = self.gates(node, planned, rd).0;
        let plan_costs = match planned {
            Planned::Plan(_) => self.plan_margins.as_ref().and_then(|m| m.costs(node)),
            Planned::Below(_) => None,
        };
        let search = labels::node_search(frame.and_then(|f| f.motion.zip(f.pre)), node);
        let pre = labels::node_pre(frame.and_then(|f| f.pre), frame.and_then(|f| f.still), node);
        let inputs = match planned {
            Planned::Plan(_) => self
                .plan_margins
                .as_ref()
                .and_then(|m| m.inputs(node))
                .map(|inputs| inputs.0),
            Planned::Below(_) => None,
        };
        let context = self.depths.of(node);
        let labeller = self.labels.as_mut()?;
        let final_context = labeller.depths.of(node);
        let index = labeller.open_node(node, slot);
        let record = labeller.node_mut(index);
        record.plan_costs = plan_costs.map_or([f32::NAN; 2], |(leaf, split)| [leaf, split]);
        record.search = search;
        record.pre = pre;
        record.final_context = [final_context.neighbours, final_context.co_located];
        record.plan_margin = margin;
        record.gates = gates;
        record.context = [context.neighbours, context.co_located];
        record.inputs = inputs;
        Some(index)
    }

    /// Note `candidate`'s coded `cost` and its time and work since `started`.
    pub(super) fn record_candidate(
        &mut self,
        label: Option<u32>,
        candidate: Candidate,
        (cost, started): (f32, labels::LabelMark),
        (eligible, parts, summary): (
            bool,
            Option<crate::NodeTrialParts>,
            Option<crate::NodeTrialSummary>,
        ),
    ) {
        let now = self.label_mark();
        let (Some(index), Some(labeller)) = (label, self.labels.as_mut()) else {
            return;
        };
        let (ns, work, positions) = started.until(now);
        let record = labeller.node_mut(index);
        let slot = usize::from(label_slot(candidate));
        record.cost[slot] = cost;
        record.ns[slot] = ns;
        record.work[slot] = work;
        record.positions[slot] = positions;
        record.set_summary(slot, summary);
        if let Some(parts) = parts {
            record.distortion[slot] = parts.distortion;
            record.bits[slot] = parts.bits;
        }
        if eligible {
            record.eligible |= 1 << slot;
        }
    }

    /// Note that `candidate` was abandoned at the preset's `bound`: its cost
    /// is at least that.
    pub(super) fn record_abandoned(
        &mut self,
        label: Option<u32>,
        candidate: Candidate,
        (bound, started): (f32, labels::LabelMark),
    ) {
        self.record_candidate(label, candidate, (bound, started), (true, None, None));
        if let (Some(index), Some(labeller)) = (label, self.labels.as_mut()) {
            labeller.node_mut(index).abandoned |= 1 << label_slot(candidate);
        }
    }

    /// Note what the first candidate's coded leaves (since `mark`) were.
    pub(super) fn record_first_candidate(&mut self, label: Option<u32>, mark: &EngineMark) {
        let (Some(index), Some(labeller)) = (label, self.labels.as_mut()) else {
            return;
        };
        let leaves = &labeller.current.leaves[mark.label_leaves()..];
        let count = leaves.len() as f32;
        let share = |test: fn(&labels::LeafLabel) -> bool| {
            if leaves.is_empty() {
                f32::NAN
            } else {
                leaves.iter().filter(|l| test(l)).count() as f32 / count
            }
        };
        let first = [
            count,
            share(|l| l.skip || l.mode == labels::MODE_STATIC_SKIP),
            share(|l| l.mode == labels::MODE_INTRA),
        ];
        labeller.node_mut(index).first = first;
    }

    /// Note that the preset's gates and bounds admitted `candidate` at
    /// `label`'s node (`NodeLabel::admitted`).
    pub(super) fn record_admitted(&mut self, label: Option<u32>, candidate: Candidate) {
        if let (Some(index), Some(labeller)) = (label, self.labels.as_mut()) {
            labeller.node_mut(index).admitted |= 1 << label_slot(candidate);
        }
    }

    /// Record the stop network's inputs at `label`'s node.
    pub(super) fn record_stop_inputs(&mut self, label: Option<u32>, evidence: &StopEvidence) {
        if let (Some(index), Some(labeller)) = (label, self.labels.as_mut()) {
            labeller.node_mut(index).stop_inputs = Some(StopInputs::new(evidence).0);
        }
    }

    /// Close `label`, which chose `chosen`.
    pub(super) fn close_node_label(&mut self, label: Option<u32>, chosen: Candidate) {
        if let (Some(index), Some(labeller)) = (label, self.labels.as_mut()) {
            labeller.node_mut(index).chosen = label_slot(chosen);
            labeller.close_node();
        }
    }
}
