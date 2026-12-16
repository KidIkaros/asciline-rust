//! The label dump's superblock hooks (`labels.rs`): each does nothing
//! while the dump is off.

use super::decision_replay::Replayed;
use super::search_seeds::{scaled_vector, search_vector};
use super::{Encoder, FrameInputs, FramePictures};
use crate::backend::{
    BlockDecision, CodecBackend, FramePlan, FrameType, PredictionMode, ReferenceChoice,
};
use crate::decision::is_static;
use crate::frame_role::FrameRole;
use crate::labels::{FeatureInputs, FrameContext, LabelTool};
use crate::params::{ParamOverrides, PlannerParams};
use crate::partition::Block;
use crate::partition_plan::Partition;
use nc_analysis::motion::SB;
use nc_common::{Picture, Source};

impl<B: CodecBackend> Encoder<B> {
    /// Start the labels of a coding at `plan`.
    pub(super) fn begin_label_coding(&mut self, plan: &FramePlan, superblock_log2: u8) {
        if self.labels.is_none() || self.spatial.is_some() {
            return;
        }
        let context = FrameContext {
            index: plan.index,
            key: plan.frame_type == FrameType::Key,
            temporal_layer: plan.references.position.layer,
            quantizer: plan.quantizer,
            step: self.sample_step(plan.quantizer) as f32,
            lambda: self.backend.lambda(),
            noise_sigma: self.labels.as_ref().map_or(0.0, |l| l.noise_sigma),
            width: self.layer.coded_width as u32,
            height: self.layer.coded_height as u32,
            superblock_log2,
            min_block_log2: self.backend.min_block_log2(),
            key_distance: u32::try_from(plan.index.saturating_sub(self.layer.last_key_index))
                .unwrap_or(u32::MAX),
            reference_distance: plan.references.reference.distance,
            rate: self
                .plugged_label_rate(plan.quantizer)
                .unwrap_or([f32::NAN; 4]),
        };
        if let Some(labeller) = self.labels.as_mut() {
            labeller.begin_coding(context);
        }
    }

    /// Code superblock `sb` as its previous coding did, where `replay`
    /// holds that coding's steps (`decision_replay.rs`), else by
    /// [`Self::code_labelled_superblock`]. Either way the dump, while on,
    /// records the superblock of the coding that is kept.
    pub(super) fn code_or_replay_superblock(
        &mut self,
        sb: Block,
        (plan, replay): (Option<&Partition>, Option<Replayed<'_, B::LeafChoices>>),
        pictures: FramePictures<'_>,
        inter: Option<&FrameInputs<'_>>,
        params: (&PlannerParams, bool),
    ) {
        let Some(replay) = replay else {
            return self.code_labelled_superblock(sb, plan, pictures, inter, params);
        };
        if self.labels.is_none() {
            return self.replay_superblock(replay, pictures, inter);
        }
        let FramePictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        // The dump records a replayed superblock's inputs, leaves and time;
        // nothing is searched or priced, so it has no nodes and no cost.
        let labelled = self.open_superblock_label(&sb, (source, reference, secondary), inter);
        let started = labelled.map(|_| self.start_superblock_label(&sb, false, recon));
        let pictures = FramePictures {
            source,
            reference,
            secondary,
            recon: &mut *recon,
        };
        self.replay_superblock(replay, pictures, inter);
        if let Some(started) = started {
            self.close_superblock_label((started, false), source, recon);
        }
    }

    /// Code superblock `sb` (`code_superblock`); while the dump is on,
    /// recording its inputs first, its tool trials, and its coded J and time.
    pub(super) fn code_labelled_superblock(
        &mut self,
        sb: Block,
        plan: Option<&Partition>,
        pictures: FramePictures<'_>,
        inter: Option<&FrameInputs<'_>>,
        (planner_params, light): (&PlannerParams, bool),
    ) {
        let FramePictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        let priced = self.open_superblock_label(&sb, (source, reference, secondary), inter);
        if priced == Some(true) {
            let pictures = FramePictures {
                source,
                reference,
                secondary,
                recon: &mut *recon,
            };
            self.label_tools(sb, plan, pictures, inter, (planner_params, light));
        }
        let started = priced.map(|priced| self.start_superblock_label(&sb, priced, recon));
        let pictures = FramePictures {
            source,
            reference,
            secondary,
            recon: &mut *recon,
        };
        self.code_superblock(sb, plan, pictures, inter, planner_params);
        if let (Some(started), Some(priced)) = (started, priced) {
            self.close_superblock_label((started, priced), source, recon);
        }
    }

    /// Record superblock `sb`'s inputs before it is coded; returns whether
    /// it is priced (inside the picture, the backend has node trials), or
    /// `None` while the dump is off.
    #[inline]
    pub(super) fn open_superblock_label(
        &mut self,
        sb: &Block,
        (source, reference, secondary): (&Source<'_>, &Picture, Option<&Picture>),
        inter: Option<&FrameInputs<'_>>,
    ) -> Option<bool> {
        if self.labels.is_none() || self.spatial.is_some() {
            return None;
        }
        let inside = sb.is_inside(self.layer.coded_width, self.layer.coded_height);
        let inputs = FeatureInputs {
            source,
            reference: inter.map(|frame| (reference, search_vector::<B>(frame.motion, sb))),
            secondary: inter.and_then(|frame| {
                let picture = secondary?;
                let ratio = frame.secondary_ratio?;
                Some((
                    picture,
                    scaled_vector(search_vector::<B>(frame.motion, sb), ratio),
                ))
            }),
            pre: inter.and_then(|frame| frame.pre),
            still: inter.and_then(|frame| frame.still),
            motion: inter.and_then(|frame| frame.motion),
        };
        // The codec's skip vector for the whole superblock, as the skip test asks it before
        // any plan (`static_skip.rs`): only for a superblock inside the picture (a codec's
        // predictor grid holds no cells past its edge: HEVC panicked on an overhanging one),
        // and not on a frame without inter inputs.
        let skip = inter
            .filter(|_| inside)
            .and_then(|_| self.backend.skip_vector(sb, 0));
        let labeller = self.labels.as_mut()?;
        let tools = labeller.config.tools.len();
        let mut record = crate::labels::superblock_record(&inputs, sb, inside, tools);
        record.features.skip_vector = skip.map_or(crate::labels::NO_SKIP_VECTOR, |mv| [mv.x, mv.y]);
        labeller.current.superblocks.push(record);
        Some(inside && self.rd_split_applies())
    }

    /// Open the pricing of the superblock's real coding (where `priced`: a
    /// superblock is priced as one node) and return the clock.
    pub(super) fn start_superblock_label(
        &mut self,
        sb: &Block,
        priced: bool,
        recon: &Picture,
    ) -> u64 {
        if priced {
            self.backend.begin_node_pricing(sb, recon);
        }
        self.labels.as_ref().map_or(0, |l| l.now())
    }

    /// Before superblock `sb` is coded, code it once as the preset does and
    /// once per labelled tool, each a trial that is undone (`labels.rs`),
    /// noting each coding's J and time.
    pub(super) fn label_tools(
        &mut self,
        sb: Block,
        plan: Option<&Partition>,
        pictures: FramePictures<'_>,
        inter: Option<&FrameInputs<'_>>,
        (planner_params, light): (&PlannerParams, bool),
    ) {
        let Some(labeller) = self.labels.as_mut() else {
            return;
        };
        let tools: Vec<(ParamOverrides, ParamOverrides)> = std::iter::once(Default::default())
            .chain(labeller.config.tools.iter().map(LabelTool::split))
            .collect();
        labeller.in_tool_trial = true;
        let FramePictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        for (slot, (engine, backend)) in tools.iter().enumerate() {
            if let Some(labeller) = self.labels.as_mut() {
                labeller.trial_slot = slot;
            }
            self.backend.begin_node_trial(&sb, recon);
            let mark = self.engine_mark();
            let depths = self.depths.clone();
            let decision = self.frame_decision_params;
            self.frame_decision_params = decision.with_overrides(engine);
            let planner = planner_params.with_overrides(engine);
            if !backend.is_empty() {
                self.switch_label_backend(Some(backend), light);
            }
            let started = self.label_mark();
            let pictures = FramePictures {
                source,
                reference,
                secondary,
                recon: &mut *recon,
            };
            self.code_superblock(sb, plan, pictures, inter, &planner);
            let cost = self.backend.node_trial_cost(source, recon);
            let (ns, work, positions) = started.until(self.label_mark());
            if !backend.is_empty() {
                self.switch_label_backend(None, light);
            }
            self.frame_decision_params = decision;
            self.backend.undo_node_trial(recon);
            self.undo_engine(&mark);
            self.depths = depths;
            self.backend.end_node_trial();
            if let Some(record) = self
                .labels
                .as_mut()
                .and_then(|l| l.current.superblocks.last_mut())
            {
                record.tool_cost[slot] = cost;
                record.tool_ns[slot] = ns;
                record.tool_work[slot] = work;
                record.tool_positions[slot] = positions;
            }
        }
        if let Some(labeller) = self.labels.as_mut() {
            labeller.in_tool_trial = false;
        }
    }

    /// Code the next blocks with the backend's settings of this superblock
    /// (`light` or regular) under `tool`'s overrides, or (`None`) put the
    /// frame's settings back. The backend's light slot carries the tool's
    /// settings meanwhile ([`CodecBackend::set_light_params`]).
    pub(super) fn switch_label_backend(&mut self, tool: Option<&ParamOverrides>, light: bool) {
        let Some(labeller) = self.labels.as_ref() else {
            return;
        };
        let frame_light = labeller.backend_light.clone();
        let base = if light {
            frame_light
                .clone()
                .unwrap_or_else(|| labeller.backend_regular.clone())
        } else {
            labeller.backend_regular.clone()
        };
        self.use_light_params(false);
        if let Some(tool) = tool {
            self.backend
                .set_light_params(Some(&base.overlaid_with(tool)));
            self.use_light_params(true);
        } else {
            self.backend.set_light_params(frame_light.as_ref());
            self.use_light_params(light);
        }
    }

    /// Keep the backend overrides the frame's superblocks are coded with,
    /// for the tool trials ([`Encoder::switch_label_backend`]).
    pub(super) fn note_label_overrides(&mut self, role: FrameRole, key: bool) {
        let Some(labeller) = self.labels.as_mut() else {
            return;
        };
        labeller.backend_regular = match &self.effort_overlay {
            Some(overlay) => overlay
                .backend_overrides(&self.config.params, role, key)
                .clone(),
            None => self.config.params.clone(),
        };
        labeller.backend_light = self
            .frame_light
            .as_ref()
            .and(self.light_overlay.as_ref())
            .map(|overlay| overlay.backend_overrides(role).clone());
    }

    /// Record leaf `node` of the coding in progress (`None`: a static skip),
    /// whose decision began at search position count `positions`; undone
    /// with the engine's trial state (`rd_split.rs` `EngineMark`).
    pub(super) fn record_leaf_label(
        &mut self,
        node: &Block,
        decision: Option<&BlockDecision>,
        inter: Option<&FrameInputs<'_>>,
        (qp_offset, positions): (i16, u64),
        static_trial: Option<crate::labels::StaticTrialLabel>,
    ) {
        if self.labels.is_none() {
            return;
        }
        let skip = decision.is_some() && self.backend.last_cu_skipped();
        let copied = decision.is_some_and(|d| d.reference == ReferenceChoice::Primary)
            && self.backend.copied_reference(node);
        let pre = inter.and_then(|frame| frame.pre);
        let static_block = pre.is_some_and(|pre| is_static::<B>(pre, node));
        let search = inter
            .and_then(|frame| frame.motion)
            .and_then(|motion| {
                // Residual: how did the search treat this superblock?
                motion
                    .residual()
                    .superblocks()?
                    .try_get((node.x / SB) as isize, (node.y / SB) as isize)
            })
            .map_or(crate::labels::SEARCH_NONE, |stats| stats.search as u8);
        let reuse_offset = self
            .layer
            .reuse
            .as_ref()
            .filter(|_| self.reuse_frame.is_some())
            .zip(inter.and_then(|frame| frame.pre))
            .map_or(0., |(term, pre)| term.finest_offset(node, pre.cols()));
        let Some(labeller) = self.labels.as_mut() else {
            return;
        };
        let measured = self.decision_scratch.search_positions() - positions;
        let intra_trial = decision.and_then(|_| self.decision_scratch.take_intra_trial(node));
        let (mode, mv) = match decision.map(|d| (d.mode, d.reference)) {
            None => (crate::labels::MODE_STATIC_SKIP, [0, 0]),
            Some((PredictionMode::IntraDc, _)) => (crate::labels::MODE_INTRA, [0, 0]),
            Some((PredictionMode::Inter(mv), reference)) => (
                match reference {
                    ReferenceChoice::Primary => crate::labels::MODE_INTER,
                    ReferenceChoice::Secondary => crate::labels::MODE_SECONDARY,
                    ReferenceChoice::Compound { .. } => crate::labels::MODE_COMPOUND,
                    ReferenceChoice::PrimaryPair { .. } => crate::labels::MODE_PRIMARY_PAIR,
                },
                [mv.x, mv.y],
            ),
        };
        // Each leaf decided and coded is a unit of the work counter.
        labeller.add_work(node.width() * node.height());
        let superblock = labeller.current.superblocks.len().saturating_sub(1) as u32;
        labeller.current.leaves.push(crate::labels::LeafLabel {
            superblock,
            x: node.x as u32,
            y: node.y as u32,
            log2: [node.log2_width, node.log2_height],
            mode,
            skip,
            mv,
            qp_offset,
            positions: u16::try_from(measured).unwrap_or(u16::MAX),
            static_block,
            search,
            copied,
            reuse_offset: reuse_offset as f32,
            intra_trial,
            static_trial,
        });
    }

    /// Note the coded cost and time of the superblock last opened.
    pub(super) fn close_superblock_label(
        &mut self,
        (started, priced): (u64, bool),
        source: &Source<'_>,
        recon: &Picture,
    ) {
        let cost = if priced {
            let cost = self.backend.node_trial_cost(source, recon);
            self.backend.end_node_trial();
            cost
        } else {
            f32::NAN
        };
        if let Some(labeller) = self.labels.as_mut() {
            let now = labeller.now();
            if let Some(record) = labeller.current.superblocks.last_mut() {
                record.ns = now.saturating_sub(started);
                record.cost = cost;
            }
            let superblock = labeller.current.superblocks.len().saturating_sub(1) as u32;
            labeller.record_final_leaves(superblock);
        }
    }
}
