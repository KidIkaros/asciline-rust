//! The partition walk of one superblock: a node's children (planned,
//! replayed or the codec's legal shapes), each leaf coded at its block
//! quantizer offset, and the per-leaf bookkeeping (offsets, reused statistics)
//! rate control reads afterwards.

use super::construct::{max_quantizer, min_quantizer};
use super::decision_replay::{Node, Step};
use super::{Encoder, FrameInputs, FramePictures};
use crate::aq::{BlockAq, native_offset};
use crate::backend::{BlockDecision, CodecBackend, PredictionMode, ReferenceChoice};
use crate::coded_blocks::{Carry, CarrySource, CodedBlock, LeafShare, Survival};
use crate::cu_pricing;
use crate::decision::{PricingHint, leaf_area, leaf_extent};
use crate::in_frame_rate::InFrameRate;
use crate::mv::Mv;
use crate::partition::{Block, should_split};
use crate::partition_plan::{LeafStats, Partition};
use crate::qp_cadence::QP_UNITS_PER_OCTAVE;
use crate::random_decisions::RandomDecisions;
use crate::rate_control::api::RealisedLeaf;
use crate::refresh::{RefreshRegion, RefreshWindow};
use crate::shape::{MAX_SHAPE_PARTS, PartitionShape, ShapeSet};
use nc_analysis::MotionAnalysis;
use nc_common::{Picture, Source};

/// What a coding records of its leaves ([`Encoder::leaf_recording`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct LeafRecording {
    /// Which of its coded blocks it records (`coded_blocks.rs`).
    pub blocks: RecordedBlocks,
    /// Whether each inter leaf was skipped (its share is then 1).
    pub skips: bool,
    /// Each residual-coded inter leaf's survival share
    /// ([`Encoder::measures_survival`]).
    pub survival: bool,
}

/// Which coded blocks a coding records ([`LeafRecording::blocks`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum RecordedBlocks {
    /// None: no reader on this coding.
    #[default]
    None,
    /// An inter picture's: on the reuse term's frames, on every frame
    /// while layer propagation is on, and for a plugged rate controller
    /// that asked for the kept leaves or the refreshed cells.
    Inter,
    /// A key's leaves too: only for a plugged controller's refresh mask
    /// (`KeptStats::refreshed_cells`); the reuse term and propagation read
    /// inter frames only.
    WithKeys,
}

impl LeafRecording {
    /// Whether the coding records its blocks.
    pub fn records_blocks(self) -> bool {
        self.blocks != RecordedBlocks::None
    }
}

impl<B: CodecBackend> Encoder<B> {
    /// How `node` is partitioned. A node across an edge of the intra-refresh
    /// range splits where it can, so its clean or dirty part is not coded
    /// intra as well.
    pub(super) fn children<'p>(
        &mut self,
        node: &Block,
        plan: Option<&'p Partition>,
        inter: bool,
    ) -> NodeSplit<'p> {
        let straddles = inter
            && node.log2_size() > self.backend.min_block_log2()
            && self
                .window
                .as_ref()
                .is_some_and(|w| w.straddles_intra_edge(node));
        let splittable = node.log2_size() > self.backend.min_block_log2();
        let too_large = node.log2_size() > self.backend.max_leaf_log2();
        let split = match plan {
            Some(Partition::Split(children)) => return NodeSplit::Split(Some(children)),
            Some(Partition::Shaped(shape, parts)) => return NodeSplit::Shaped(*shape, Some(parts)),
            Some(Partition::Leaf(_)) => straddles,
            // Outside the picture or across the refresh edge the split is
            // forced; elsewhere any legal size, chosen at random.
            None if self.random.is_some() => {
                splittable
                    && (straddles
                        || too_large
                        || !node.is_inside(self.layer.coded_width, self.layer.coded_height)
                        || self.random.as_mut().is_some_and(RandomDecisions::split))
            }
            None => {
                // A repeat frame's leaves are as large as the codec allows:
                // each costs a skip, whatever its size.
                let leaf_log2 = if self.repeating {
                    self.backend.max_leaf_log2()
                } else {
                    self.config.block_log2.min(self.backend.max_leaf_log2())
                };
                straddles
                    || should_split(
                        node,
                        leaf_log2,
                        self.backend.min_block_log2(),
                        self.layer.coded_width,
                        self.layer.coded_height,
                    )
            }
        };
        if split {
            return NodeSplit::Split(None);
        }
        // Key frames take the shapes a backend declares for them (VVC's
        // `vvc.intra_mtt`), coded intra.
        let random_shape = if B::RECTANGULAR_LEAVES.provided()
            && self.window.is_none()
            && node.is_inside(self.layer.coded_width, self.layer.coded_height)
        {
            let shapes = self.legal_shapes(node);
            self.random.as_mut().and_then(|random| random.shape(shapes))
        } else {
            None
        };
        random_shape.map_or(NodeSplit::Leaf, |shape| NodeSplit::Shaped(shape, None))
    }

    /// The rectangular shapes the backend declares for `node` whose leaves
    /// are no smaller than its minimum block.
    pub(super) fn legal_shapes(&self, node: &Block) -> ShapeSet {
        crate::backend::legal_shapes(&self.backend, node)
    }

    /// Depth-first partition walk of one node, following `plan` where there
    /// is one (inter frames) and the fixed configured size otherwise. `inter`
    /// is `Some` on inter frames.
    pub(super) fn code_node(
        &mut self,
        node: Block,
        plan: Option<&Partition>,
        pictures: FramePictures<'_>,
        inter: Option<&FrameInputs<'_>>,
    ) {
        let FramePictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        let (width, height) = (self.layer.coded_width, self.layer.coded_height);
        if node.x >= width || node.y >= height {
            return; // entirely outside the frame: no syntax in any codec
        }
        let children = self.children(&node, plan, inter.is_some());
        match children {
            NodeSplit::Split(child_plans) => {
                self.partition_syntax(node, true);
                for (i, child) in node.quadrants().into_iter().enumerate() {
                    let pictures = FramePictures {
                        source,
                        reference,
                        secondary,
                        recon: &mut *recon,
                    };
                    self.code_node(child, child_plans.map(|c| &c[i]), pictures, inter);
                }
            }
            NodeSplit::Shaped(shape, part_plans) => {
                self.shape_syntax(node, shape);
                let parts = shape.parts(&node);
                for (i, part) in parts.into_iter().take(shape.part_count()).enumerate() {
                    let pictures = FramePictures {
                        source,
                        reference,
                        secondary,
                        recon: &mut *recon,
                    };
                    let planned = part_plans.and_then(|p| p[i].as_ref());
                    self.code_leaf(part, planned, pictures, inter);
                }
            }
            NodeSplit::Leaf => {
                self.partition_syntax(node, false);
                let planned = match plan {
                    Some(Partition::Leaf(stats)) => stats.as_ref(),
                    _ => None,
                };
                let pictures = FramePictures {
                    source,
                    reference,
                    secondary,
                    recon,
                };
                self.code_leaf(node, planned, pictures, inter);
            }
        }
    }

    /// Decide and code leaf `node`; `planned` are the residual statistics
    /// the planner measured for it, if any.
    pub(super) fn code_leaf(
        &mut self,
        node: Block,
        planned: Option<&LeafStats>,
        pictures: FramePictures<'_>,
        inter: Option<&FrameInputs<'_>>,
    ) {
        let FramePictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        let region = self
            .window
            .as_ref()
            .map_or(RefreshRegion::Dirty, |w| w.region(&node));
        let qp_offset = self.leaf_qp_offset(&node);
        // The leaf decision's search positions count from here (`labels.rs`).
        let positions = self.decision_scratch.search_positions();
        let mut static_trial = None;
        let (mode, chosen, intra_fallback, selected_ref, pricing) = match inter {
            None => (
                PredictionMode::IntraDc,
                ReferenceChoice::Primary,
                None,
                None,
                PricingHint::NONE,
            ),
            Some(_) if region == RefreshRegion::Intra => (
                PredictionMode::IntraDc,
                ReferenceChoice::Primary,
                None,
                Some(reference),
                PricingHint::NONE,
            ),
            Some(frame) => {
                let clean = region == RefreshRegion::Clean;
                // Rank modes with the λ of the quantizer the block is coded
                // at: λ scales with the squared step (one frame λ would rank
                // a block coded 8 QP finer as if residual bits cost 6x more).
                // Only the λ scale changes, so only it is saved and restored
                // (copying the whole parameter set twice per leaf showed up
                // as memcpy calls).
                let frame_lambda_scale = self.frame_decision_params.lambda_scale;
                if qp_offset != 0 {
                    self.frame_decision_params.lambda_scale *= self.block_lambda_ratio(qp_offset);
                }
                if self.decision_params.ssim_rd_strength > 0.0 {
                    self.frame_decision_params.lambda_scale *= self.activity_map.block_scale(&node);
                }
                static_trial = self.open_static_trial(&node, frame, (source, reference, recon));
                let pictures = FramePictures {
                    source,
                    reference,
                    secondary,
                    recon: &mut *recon,
                };
                let decided =
                    self.decide_inter_leaf(&node, planned, frame, pictures, clean, qp_offset < 0);
                if self.spatial.is_some() {
                    let choice = decided.map(|(mode, chosen, _, _)| (mode, chosen));
                    self.observe_spatial_leaf_choice(leaf_area::<B>(&node), choice);
                }
                self.frame_decision_params.lambda_scale = frame_lambda_scale;
                if secondary.is_some()
                    && let Some(second) = self.layer.second.as_mut().filter(|s| s.watches_usage())
                {
                    let from_secondary = decided.as_ref().is_some_and(|(mode, chosen, ..)| {
                        matches!(mode, PredictionMode::Inter(_)) && chosen.uses_secondary()
                    });
                    second.observe_leaf(leaf_area::<B>(&node), from_secondary);
                }
                let Some((mode, chosen, intra_fallback, pricing)) = decided else {
                    // A static skip: coded at the frame quantizer.
                    self.replay.push(Step::Decide {
                        node: Node::of(node),
                    });
                    let trial = static_trial.map(|(label, _)| label);
                    return self.record_leaf_label(&node, None, Some(frame), (0, positions), trial);
                };
                let picture = match chosen {
                    ReferenceChoice::Primary
                    | ReferenceChoice::Compound { .. }
                    | ReferenceChoice::PrimaryPair { .. } => reference,
                    ReferenceChoice::Secondary => {
                        secondary.expect("only frames with a secondary reference choose it")
                    }
                };
                (mode, chosen, intra_fallback, Some(picture), pricing)
            }
        };
        self.note_leaf_offset(&node, qp_offset);
        self.reuse_planned_luma_stats(&node, planned, mode, chosen);
        let decision = BlockDecision {
            mode,
            reference: chosen,
            qp_offset,
            intra_fallback,
        };
        let decision = self.encode_leaf(
            &node,
            decision,
            (pricing, region == RefreshRegion::Dirty),
            (source, selected_ref, reference, secondary),
            recon,
        );
        let share = self.carried_share(&node, inter, planned);
        self.record_coded_leaf(node, decision, (inter.is_some(), share));
        let coded = (&decision, qp_offset, positions);
        self.label_coded_leaf(&node, coded, inter, static_trial, (source, recon));
        self.note_reused_leaf(&node, &decision, qp_offset, (inter.is_some(), share));
    }

    /// The share of its reference leaf `node`, just coded, carried (layer
    /// propagation's carry): 1 for a skip, else [`surviving_share`]. 0 on a
    /// key frame, without the planner's statistics, or with the term off.
    fn carried_share(
        &self,
        node: &Block,
        inter: Option<&FrameInputs<'_>>,
        planned: Option<&LeafStats>,
    ) -> LeafShare {
        let recording = self.leaf_recording;
        match inter.filter(|_| recording.skips) {
            Some(_) if self.backend.last_cu_skipped() => LeafShare::NO_RESIDUAL,
            Some(frame) if recording.survival => {
                surviving_share(node, frame.pre, planned).map_or(LeafShare::UNMEASURED, |share| {
                    LeafShare {
                        share,
                        survival: Survival::Measured,
                    }
                })
            }
            // Not measured: a key frame, the term off, or a coded leaf the
            // block feedback reads only as "not skipped".
            _ => LeafShare::UNMEASURED,
        }
    }

    /// Rate control's realised offset of leaf `node`, coded `qp_offset`
    /// from the frame quantizer. Only the leaves coded off the frame
    /// quantizer are needed (the others' ratio is 1; the frame's total
    /// weight covers them): on a frame where the reuse term refines a few
    /// cells, a few leaves.
    pub(super) fn note_leaf_offset(&mut self, node: &Block, qp_offset: i16) {
        self.note_steered_leaf(node, qp_offset);
        if qp_offset == 0 {
            return;
        }
        let frame_step = self.quantizer_steps[self.frame_quantizer as usize];
        let coded = (i64::from(self.frame_quantizer) + i64::from(qp_offset)) as usize;
        let step_ratio = self.quantizer_steps[coded] / frame_step;
        let offset = QP_UNITS_PER_OCTAVE * step_ratio.log2();
        if let Some(aq) = self.active_aq() {
            self.block_offsets.push(RealisedLeaf {
                weight: aq.block_weight(node),
                step_ratio,
                area: node.area() as u32,
                qp_offset: offset,
            });
        } else if self.in_frame.is_some() {
            let area = (1usize << (node.log2_width + node.log2_height)) as f64;
            self.in_frame_offsets.push((area, offset));
            if let Some(leaf) = self.plugged_steered_leaf(node, step_ratio) {
                self.block_offsets.push(leaf);
            }
        }
    }

    /// Hand the final inter coder the planner's measurement for the chosen vector.
    #[inline]
    pub(super) fn reuse_planned_luma_stats(
        &mut self,
        node: &Block,
        planned: Option<&LeafStats>,
        mode: PredictionMode,
        chosen: ReferenceChoice,
    ) {
        if B::REUSE_PLANNED_LUMA_STATS
            && chosen == ReferenceChoice::Primary
            && node.is_square()
            && let (Some(stats), PredictionMode::Inter(mv)) = (planned, mode)
            && mv.is_full_pel()
        {
            let residual = if mv == stats.search_mv {
                Some(stats.search)
            } else {
                (mv == Mv::ZERO).then_some(stats.zero)
            };
            if let Some(residual) = residual {
                self.backend.reuse_planned_luma_stats(node, mv, residual);
            }
        }
    }

    /// What a coding beginning now records of its leaves: decided once per
    /// coding, as nothing it reads changes within one, because asking per
    /// leaf (the reuse frame, the propagation term, the plugged
    /// controller's requests) cost about 20 instructions a leaf and a
    /// skip-run member, 0.13 % of an H.264 encode under a plugged
    /// controller (callgrind, 720p crowd, 30 frames).
    pub(super) fn leaf_recording(&self) -> LeafRecording {
        let propagates = self.layer.aq.as_ref().is_some_and(BlockAq::propagates);
        let plugged = self.plugged_records_leaves();
        let records =
            (self.layer.reuse.is_some() && self.reuse_frame.is_some()) || propagates || plugged;
        let blocks = match (records, self.plugged_measurements().refreshed_cells) {
            (false, _) => RecordedBlocks::None,
            (true, false) => RecordedBlocks::Inter,
            (true, true) => RecordedBlocks::WithKeys,
        };
        LeafRecording {
            blocks,
            // Only layer propagation and a plugged controller's survival
            // read the share: without them the energy sums would be work
            // no reader uses. A plugged rate controller's kept leaves
            // otherwise read only whether the leaf was skipped
            // (`plugged_blocks.rs`).
            skips: propagates || plugged,
            // On a plugged controller's picture only where it asked for
            // the picture's leaves or refreshed cells.
            survival: self.measures_survival() && (propagates || plugged),
        }
    }

    /// Record a coded block, if the coding records its blocks.
    pub(super) fn note_coded_block(&mut self, block: CodedBlock) {
        if self.leaf_recording.records_blocks() {
            self.layer.coded_blocks.push(block);
        }
    }

    /// Record inter leaf `node`, coded as `decision` at block quantizer
    /// offset `qp_offset` (`inter`: on an inter frame): whether it copied its
    /// reference at the zero vector, its step, and what it carried of its
    /// references (`share`, [`Self::carried_share`]; layer propagation).
    /// A key's leaves are recorded only for a plugged controller's refresh
    /// mask (`KeptStats::refreshed_cells`): they are intra, copy and carry
    /// nothing; the reuse term and propagation read inter frames only.
    pub(super) fn note_reused_leaf(
        &mut self,
        node: &Block,
        decision: &BlockDecision,
        qp_offset: i16,
        (inter, share): (bool, LeafShare),
    ) {
        if !inter {
            // A key's intra leaves only for the refreshed cells: the kept
            // leaves list inter pictures' (`KeptLeaves`).
            if self.leaf_recording.blocks == RecordedBlocks::WithKeys {
                let step = self.leaf_step(qp_offset);
                let extent = leaf_extent::<B>(node);
                self.layer.coded_blocks.push(CodedBlock::new(
                    (node.x, node.y),
                    extent,
                    (false, step),
                    None,
                ));
            }
            return;
        }
        // Nothing reads the copy test or the carry of a block not recorded.
        if !self.leaf_recording.records_blocks() {
            return;
        }
        let primary = decision.reference == ReferenceChoice::Primary;
        let copy = primary && self.backend.copied_reference(node);
        let carried = match decision.mode {
            PredictionMode::Inter(mv) => Some(Carry {
                mv: (mv.x, mv.y),
                from: match decision.reference {
                    ReferenceChoice::Primary => CarrySource::Primary,
                    ReferenceChoice::PrimaryPair { second_mv } => {
                        CarrySource::Pair((second_mv.x, second_mv.y))
                    }
                    ReferenceChoice::Secondary => CarrySource::Secondary,
                    ReferenceChoice::Compound { secondary_mv } => {
                        CarrySource::Compound((secondary_mv.x, secondary_mv.y))
                    }
                },
                share: share.share,
                survival: share.survival,
            }),
            PredictionMode::IntraDc => None,
        };
        let step = self.leaf_step(qp_offset);
        let extent = leaf_extent::<B>(node);
        self.layer.coded_blocks.push(CodedBlock::new(
            (node.x, node.y),
            extent,
            (copy, step),
            carried,
        ));
    }

    /// The step of a leaf at block quantizer offset `qp_offset` from the
    /// frame's quantizer, sample levels.
    fn leaf_step(&self, qp_offset: i16) -> f64 {
        self.sample_step((i64::from(self.frame_quantizer) + i64::from(qp_offset)).max(0) as u32)
    }

    /// Code leaf `node` as `decision` (compound, whole-CU priced where
    /// `pricing` allows and the leaf is outside intra refresh's constrained
    /// region, or plain);
    /// returns what was coded. The pictures are the source, the decision's
    /// reference (`None` only for a key frame's leaf), the primary and the
    /// secondary.
    pub(super) fn encode_leaf(
        &mut self,
        node: &Block,
        decision: BlockDecision,
        (pricing, unconstrained): (PricingHint, bool),
        (source, selected_ref, reference, secondary): (
            &Source<'_>,
            Option<&Picture>,
            &Picture,
            Option<&Picture>,
        ),
        recon: &mut Picture,
    ) -> BlockDecision {
        if let ReferenceChoice::Compound { .. } = decision.reference {
            self.backend.encode_compound_block(
                node,
                &decision,
                source,
                reference,
                secondary.expect("only frames with a secondary reference choose compound"),
                recon,
            );
            decision
        } else if let ReferenceChoice::PrimaryPair { .. } = decision.reference {
            self.backend
                .encode_compound_block(node, &decision, source, reference, reference, recon);
            decision
        } else if unconstrained && pricing != PricingHint::NONE {
            cu_pricing::code_leaf(
                &mut self.backend,
                node,
                decision,
                pricing,
                (
                    &self.frame_decision_params,
                    self.frame_psy_rd
                        .map(|psy| (psy, &self.dsp, &mut self.psy_source)),
                ),
                (source, selected_ref, reference),
                recon,
            )
        } else {
            self.backend
                .encode_block(node, &decision, source, selected_ref, recon);
            decision
        }
    }

    /// The coded cost of the innermost node trial over `node`
    /// ([`CodecBackend::node_trial_cost`]) with the frame's texture-energy
    /// term (`psy_rd.rs`; nothing while it is off).
    pub(crate) fn node_trial_cost_of(
        &mut self,
        node: &Block,
        source: &Source<'_>,
        recon: &Picture,
    ) -> f32 {
        let cost = self.backend.node_trial_cost(source, recon);
        self.frame_psy_rd.map_or(cost, |psy| {
            cost + psy.penalty(&self.dsp, (source, recon), node, &mut self.psy_source)
        })
    }

    pub(super) fn leaf_qp_offset(&mut self, node: &Block) -> i16 {
        let random_qp = self
            .random
            .as_mut()
            .filter(|_| B::SUPPORTS_BLOCK_QP)
            .map(|random| {
                let codec = self.config.codec;
                random.qp_offset(
                    self.frame_quantizer,
                    (min_quantizer(codec), max_quantizer(codec)),
                )
            });
        let qp_offset = random_qp.unwrap_or_else(|| {
            let aq = self.active_aq().map_or(0., |aq| aq.offset_qp(node));
            let steered = self.in_frame.as_ref().map_or(0., InFrameRate::offset_qp);
            let codec = self.config.codec;
            native_offset(
                &self.quantizer_steps,
                (min_quantizer(codec), max_quantizer(codec)),
                self.frame_quantizer,
                aq + steered,
            )
        });
        if qp_offset == 0 {
            0
        } else {
            self.backend.block_qp_offset(qp_offset)
        }
    }

    /// Tell in-frame steering whether its offset changed the quantizer leaf
    /// `node`, coded `qp_offset` from the frame quantizer, was coded at
    /// ([`steering_changed_leaf`]): what the trial reports as steered
    /// (`Attempt::steered`) is what the coding applied, never a request that
    /// rounded away.
    fn note_steered_leaf(&mut self, node: &Block, qp_offset: i16) {
        let steered = self.in_frame.as_ref().map_or(0., InFrameRate::offset_qp);
        if steered == 0. || self.random.is_some() {
            return;
        }
        let map = self.active_aq().map_or(0., |aq| aq.offset_qp(node));
        let codec = self.config.codec;
        let changed = steering_changed_leaf(
            &self.quantizer_steps,
            (min_quantizer(codec), max_quantizer(codec)),
            self.frame_quantizer,
            (map, steered),
            qp_offset,
        );
        if let Some(control) = self.in_frame.as_mut().filter(|_| changed) {
            control.note_steered_leaf();
        }
    }

    /// λ of a block coded `qp_offset` native quantizer steps from the
    /// frame's, relative to the frame λ: λ is proportional to the squared
    /// quantizer step in every codec.
    pub(super) fn block_lambda_ratio(&self, qp_offset: i16) -> f32 {
        let frame = self.quantizer_steps[self.frame_quantizer as usize];
        let coded = (i64::from(self.frame_quantizer) + i64::from(qp_offset)) as usize;
        let ratio = self.quantizer_steps[coded] / frame;
        (ratio * ratio) as f32
    }
}

/// A partition-walk node's fate.
pub(super) enum NodeSplit<'p> {
    /// Coded as one leaf block.
    Leaf,
    /// Split into four quadrants, following these plans if any.
    Split(Option<&'p [Partition; 4]>),
    /// Coded as the rectangular leaves of a shape, with their planned
    /// statistics if any.
    Shaped(
        PartitionShape,
        Option<&'p [Option<LeafStats>; MAX_SHAPE_PARTS]>,
    ),
}

/// The fine (8x8) search vectors of the sub-blocks of `block`, raster order,
/// written to the front of `out`; returns how many. Zero where no search
/// result exists.
// Out of line: inlined into `code_leaf` (once its call became conditional)
// it moved other inlining there, +0.5% H.264 Default instructions.
#[inline(never)]
pub(super) fn sub_block_vectors(
    motion: Option<&MotionAnalysis>,
    block: &Block,
    out: &mut [Mv],
) -> usize {
    let per_side = block.size() >> SUB_BLOCK_LOG2;
    let (col0, row0) = (block.x >> SUB_BLOCK_LOG2, block.y >> SUB_BLOCK_LOG2);
    let count = per_side * per_side;
    // Whole rows of the field at a time: a per-cell `try_get` cost ~47
    // instructions per sub-block (~0.6M per static 1080x720 P frame). Each
    // vector is written once (cells past the field are zero), with no
    // separate zero fill: for a macroblock's four vectors that fill was a
    // `memset` call.
    for (r, out_row) in out[..count].chunks_exact_mut(per_side).enumerate() {
        // Residual: the 8x8 field's vectors, as search seeds.
        let mut found = motion.map(|m| m.residual().block_vectors(col0, row0 + r, per_side));
        for v in out_row.iter_mut() {
            let mv = found.as_mut().and_then(Iterator::next);
            *v = mv.map_or(Mv::ZERO, |mv| {
                Mv::from_full_pel(i32::from(mv.x), i32::from(mv.y))
            });
        }
    }
    count
}

/// log2 of the sub-blocks whose search vectors
/// [`CodecBackend::sub_block_motion`] reports (the analysis's 8x8 field).
pub(super) const SUB_BLOCK_LOG2: u8 = 3;

/// Sub-blocks of the largest (64x64) block.
pub(super) const MAX_SUB_BLOCKS: usize = 64;

/// Replace the sub-block vectors of clean `block` that intra refresh
/// forbids with zero (always allowed for a clean block).
pub(super) fn forbid_sub_block_vectors(window: &RefreshWindow, block: &Block, vectors: &mut [Mv]) {
    let side = 1usize << SUB_BLOCK_LOG2;
    let per_row = block.size() >> SUB_BLOCK_LOG2;
    for (i, mv) in vectors.iter_mut().enumerate() {
        if !window.allows_area(block.x + (i % per_row) * side, side, *mv) {
            *mv = Mv::ZERO;
        }
    }
}

/// Energy floor per sample of a block's intra estimate (sensor noise: a
/// flat block costs at least this much to code from scratch).
const MIN_INTRA_ENERGY_PER_SAMPLE: f32 = 1.;

/// The share of its reference a leaf coded with a residual keeps (layer
/// propagation's carry, `coded_blocks.rs` [`Carry`]): `1 - min(residual,
/// intra) / intra`, the planner's residual energy at the search vector
/// against the block's own energy (pre-analysis moments, the intra
/// estimate). 0 without either.
fn surviving_share(
    node: &Block,
    pre: Option<&nc_analysis::preanalysis::PreAnalysis>,
    planned: Option<&LeafStats>,
) -> Option<f32> {
    let (pre, stats) = (pre?, planned?);
    let side = node.log2_width.min(node.log2_height);
    let (width, height) = (node.width(), node.height());
    let step = 1usize << side;
    let mut energy = 0u64;
    for y in (node.y..node.y + height).step_by(step) {
        for x in (node.x..node.x + width).step_by(step) {
            // Pre-analysis: the block's own luma energy, its intra estimate.
            // Without the block's energy nothing is measured.
            let e = pre.luma_energy(x, y, side)?;
            energy += e;
        }
    }
    let floor = MIN_INTRA_ENERGY_PER_SAMPLE * (width * height) as f32;
    let intra = (energy as f32).max(floor);
    Some(1. - (stats.search.sse as f32).min(intra) / intra)
}

/// Whether in-frame steering's `steered` offset changed the quantizer of a
/// leaf whose map asked `map` (both QP units) and which was coded `coded`
/// native steps from the frame's `quantizer` (after the backend's projection):
/// only where the native rounding of the map's offset with steering differs
/// from the rounding without it (a request below the quantizer's rounding
/// boundary, or one the range clamps away, acted on nothing), and the leaf was
/// not coded where the map alone asked for. Exact where the backend codes any
/// offset; VP9 and AV1, with a few segment quantizers a frame, may code
/// either request at the same nearest segment, which counts as acting.
fn steering_changed_leaf(
    steps: &[f64],
    bounds: (u32, u32),
    quantizer: u32,
    (map, steered): (f64, f64),
    coded: i16,
) -> bool {
    let mapped = native_offset(steps, bounds, quantizer, map);
    native_offset(steps, bounds, quantizer, map + steered) != mapped && coded != mapped
}

#[cfg(test)]
mod tests {
    use super::*;

    /// H.264's QP scale: the step doubles every 6 QP.
    fn h264_steps() -> Vec<f64> {
        (0..=51).map(crate::backend::qp_quantizer_step).collect()
    }

    /// A map plus a steering request below the quantizer's rounding
    /// boundary leaves the leaf where the map put it: steering did not act.
    /// One that crosses it acts; a coded quantizer the backend projected
    /// back to the map's did not.
    #[test]
    fn steering_acts_only_where_it_moved_a_leafs_coded_quantizer() {
        let steps = h264_steps();
        let (bounds, quantizer) = ((0, 51), 30);
        let map = -3.;
        assert!(!steering_changed_leaf(
            &steps,
            bounds,
            quantizer,
            (map, 0.4),
            -3
        ));
        assert!(steering_changed_leaf(
            &steps,
            bounds,
            quantizer,
            (map, 1.),
            -2
        ));
        assert!(!steering_changed_leaf(
            &steps,
            bounds,
            quantizer,
            (map, 1.),
            -3
        ));
        // At the largest quantizer no request moves a leaf.
        assert!(!steering_changed_leaf(&steps, bounds, 51, (0., 4.), 0));
    }

    /// A residual leaf without the planner's statistics (or the block
    /// energies) has no measured survival: `None`, never 0.
    #[test]
    fn a_leaf_without_planner_statistics_has_no_survival() {
        let node = Block::square(0, 0, 3);
        assert_eq!(surviving_share(&node, None, None), None);
    }
}
