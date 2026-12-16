//! The planner's view of every square node of a superblock, for the label
//! dump's plan table ([`crate::labels::PlanLabel`]): the terms its leaf and
//! split costs are made of, so that its cost model can be re-fitted offline
//! against the coded cost of each node's leaf and split (the node table of
//! the label dump's node tool, `labels.rs`).
//!
//! It walks the quadtree as [`Planner::plan_node`] does, with the same
//! measurements (the parent's quadrant statistics handed down, the same
//! limits and the split selector's factor carried to the quadrants), but
//! without the early exit, the flip guide, shapes or the zero-out check: a
//! node the plan never reached because its parent's leaf won early is
//! costed too, since another bias might have split the parent. It only
//! reads; the plan and the stream are not touched. Label runs only.

use super::{Known, Limits, Planner};
use crate::backend::CodecBackend;
use crate::decision::{is_static, leaf_area, n_variance};
use crate::labels::{
    PLAN_CAN_SPLIT, PLAN_INSIDE, PLAN_MAY_BE_LEAF, PLAN_NOISE_SPLIT, PLAN_STATIC, PlanLabel,
};
use crate::partition::Block;
use nc_dsp::Variance;

impl<B: CodecBackend> Planner<'_, B> {
    /// The plan table's rows of superblock `sb`, parents before children.
    pub fn plan_terms(&self, sb: Block) -> Vec<PlanLabel> {
        let limits = self.limits(&sb);
        let (q, spread) = self.limit_inputs(&sb);
        let superblock_terms = [
            q,
            spread,
            f32::from(limits.max_log2),
            f32::from(limits.min_log2),
            limits.bias,
        ];
        let mut rows = Vec::new();
        let mut walk = Walk {
            superblock_terms,
            rows: &mut rows,
        };
        self.node_terms(sb, limits, Known::NONE, &mut walk);
        rows
    }

    fn node_terms(&self, node: Block, limits: Limits, known: Known, walk: &mut Walk<'_>) {
        let inside = node.is_inside(self.width, self.height);
        let can_split = node.log2_size() > self.backend.min_block_log2()
            && (!inside
                || node.log2_size() > limits.min_log2
                || self.motion_opens_floor(&node, limits));
        let may_be_leaf = inside && node.log2_size() <= limits.max_log2;
        let lambda = self.backend.lambda();
        let mut children_known = [Known::NONE; 4];
        let leaf = may_be_leaf.then(|| {
            let quadrants = can_split.then_some(&mut children_known);
            self.distortion_reusing(&node, known, quadrants)
        });
        let noise_split = can_split && leaf.is_some() && self.noise_quarters_disagree(&node);
        let is_static = leaf.is_some() && self.pre.is_some_and(|pre| is_static::<B>(pre, &node));
        // The selector's factor, as the plan applies it to the node and its
        // quadrants (not where the noise split or the static rule decides
        // before it).
        let selector = match &leaf {
            Some((_, stats))
                if can_split && !noise_split && !is_static && self.params.split_selector >= 0.5 =>
            {
                self.split_evidence(&node, stats, &children_known)
                    .bias_factor(
                        self.params.split_selector_scale,
                        self.selector_terms.as_ref(),
                    )
            }
            _ => 1.0,
        };
        let limits = Limits {
            bias: limits.bias * selector,
            ..limits
        };
        let flags = [
            (inside, PLAN_INSIDE),
            (may_be_leaf, PLAN_MAY_BE_LEAF),
            (can_split, PLAN_CAN_SPLIT),
            (is_static, PLAN_STATIC),
            (noise_split, PLAN_NOISE_SPLIT),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .fold(0, |flags, (_, flag)| flags | flag);
        let parts = |stats: Variance| {
            let variance = n_variance::<B>(stats, &node);
            [variance as f32, (u64::from(stats.sse) - variance) as f32]
        };
        // Price only what the plan may code: a node across the picture's edge has no leaf
        // symbol (the backend asserts its partition is a legal one there).
        let leaf_bits = if may_be_leaf {
            self.backend.partition_bits(&node, false) + self.leaf_bits()
        } else {
            f32::NAN
        };
        let split_bits = if can_split {
            self.backend.partition_bits(&node, true)
        } else {
            f32::NAN
        };
        let (search_mv, search, zero, leaf_cost) = leaf.map_or(
            ([0; 2], [f32::NAN; 2], [f32::NAN; 2], f32::NAN),
            |(distortion, stats)| {
                (
                    [stats.search_mv.x, stats.search_mv.y],
                    parts(stats.search),
                    parts(stats.zero),
                    distortion + lambda * self.params.lambda_scale * leaf_bits,
                )
            },
        );
        walk.rows.push(PlanLabel {
            x: node.x as u32,
            y: node.y as u32,
            log2: node.log2_size(),
            flags,
            area: leaf_area::<B>(&node) as f32,
            search_mv,
            search,
            zero,
            lambda,
            leaf_bits,
            split_bits,
            bias: limits.bias,
            selector,
            superblock_terms: walk.superblock_terms,
            leaf_cost,
        });
        if !can_split {
            return;
        }
        for (i, child) in node.quadrants().into_iter().enumerate() {
            if child.x < self.width && child.y < self.height {
                self.node_terms(child, limits, children_known[i], walk);
            }
        }
    }
}

/// The walk's per-superblock state.
struct Walk<'a> {
    superblock_terms: [f32; 5],
    rows: &'a mut Vec<PlanLabel>,
}
