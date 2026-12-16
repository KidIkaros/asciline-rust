//! A node's candidate shapes: how far each may reach, which are planned,
//! the gates that admit them and the bounded candidate list.

use super::RdSplit;
use crate::partition_plan::Partition;
use crate::shape::PartitionShape;

/// Which nodes try rectangular shapes besides a planned one
/// (`planner.rd_split_shapes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ShapeReach {
    /// None.
    Planned,
    /// Nodes the plan codes as a leaf or a shape.
    PlannedLeaves,
    /// Every node where a leaf is tried.
    Leaves,
}

/// Where a node stands against the plan.
#[derive(Clone, Copy)]
pub(super) enum Planned<'p> {
    /// The plan's partition of the node.
    Plan(&'p Partition),
    /// This many levels below a planned leaf (at least 1).
    Below(u8),
}

/// One way to code a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Candidate {
    Leaf,
    Split,
    Shape(PartitionShape),
}

/// What the search's gates allow at one node (`Encoder::gates`), as the
/// label dump's bits (`labels::GATE_*`).
#[derive(Debug, Clone, Copy)]
pub(super) struct Gates(pub(super) u8);

impl Gates {
    pub(super) fn of(allowed: [(bool, u8); 5]) -> Self {
        Self(
            allowed
                .iter()
                .filter(|(on, _)| *on)
                .fold(0, |bits, (_, bit)| bits | bit),
        )
    }
}

/// Most candidates of one node: leaf, split and four shapes.
pub(super) const MAX_CANDIDATES: usize = 2 + PartitionShape::ALL.len();

/// The candidates of one node, the planned choice first.
pub(super) struct Candidates {
    pub(super) list: [Candidate; MAX_CANDIDATES],
    pub(super) len: usize,
}

impl Candidates {
    pub(super) fn push(&mut self, candidate: Candidate) {
        if !self.list[..self.len].contains(&candidate) {
            self.list[self.len] = candidate;
            self.len += 1;
        }
    }

    pub(super) fn as_slice(&self) -> &[Candidate] {
        &self.list[..self.len]
    }
}

/// Share of a split's or shape's bound its first parts must have spent
/// before the tail estimate (`rd_split_tail_satd`) is asked whether the
/// rest loses: below it the estimate's sampling is not worth its cost.
pub(super) const TAIL_SATD_MIN_SPENT: f32 = 0.75;

/// Whether `candidate` is left out before it is coded: a ternary shape
/// whose binary shape of the same direction came above `bound` by more
/// than `rd_split_tt_margin`.
pub(super) fn pruned(candidate: Candidate, rd: RdSplit, bound: f32, binary: [f32; 2]) -> bool {
    match candidate {
        Candidate::Shape(shape) => {
            shape.part_count() == 3
                && rd.tt_margin < 1.0
                && binary[usize::from(!shape.is_horizontal())] > bound * (1.0 + rd.tt_margin)
        }
        Candidate::Leaf | Candidate::Split => false,
    }
}
