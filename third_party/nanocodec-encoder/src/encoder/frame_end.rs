//! Frame-end measurements: what a coded frame's decisions and quality tell
//! the adaptive tools, rate control and receiver feedback, and the evidence
//! of threshold control.

use super::Encoder;
use super::picture_coding::bit_count;
use super::staging::Padding;
use super::staging::{visible_luma, visible_source_luma};
use super::{EncodedFrame, FrameDecision, FrameMetadata, FrameStart, FrameTools};
use crate::aq::BlockAq;
use crate::backend::CodecBackend;
use crate::backend::{FramePlan, FrameType};
use crate::decision::PRE_ANALYSIS_BLOCK_LOG2;
use crate::filter_outcome::OutcomeRole;
use crate::frame_role::FrameRole;
use crate::inheritance::Tier;
use crate::labels::CellLabel;
use crate::layer::LayerPosition;
use crate::partition::Block;
use crate::partition_plan::{Partition, Planner};
use crate::qp_cadence::QP_UNITS_PER_OCTAVE;
use crate::rate_control::RateMisprediction;

use crate::block_error::luma_mse;
use crate::rate_control::block_terms::reuse::{CodedFrame, SceneChange};
use crate::references::ReferencePool;
use crate::reuse::PictureErrors;
use crate::second_reference::SecondReference;
use crate::structure::FrameReferences;
use crate::threshold_control::{FrameEvidence, Tool};
use crate::timeline::FrameTime;
use nc_analysis::FrameAnalysis;
use nc_analysis::MotionAnalysis;
use nc_analysis::link::SlotMask;
use nc_analysis::motion::SbSearch;
use nc_common::{Picture, PlaneIndex, PlaneView, SourceFetch};

impl<B: CodecBackend> Encoder<B> {
    /// The frame just coded's gross rate misprediction, if rate control
    /// flagged one ([`FrameMetadata::rate_misprediction`]).
    pub(super) fn last_misprediction(&self) -> Option<RateMisprediction> {
        self.plugged_last_misprediction()
    }

    /// Frame-end measurements of the coded frame: the unit committed, what
    /// its decisions and quality tell the adaptive tools (a repeat frame
    /// keeps the last coded frame's), rate control and receiver feedback, and
    /// the adaptive resolution's evidence.
    pub(super) fn measure_coded_frame(
        &mut self,
        (start, decision, tools, reuse_frame): (&FrameStart, &FrameDecision, &FrameTools, bool),
        (plan, data): (&FramePlan, &[u8]),
        analysis: Option<&FrameAnalysis>,
        (stream_luma, coded_source, recon): (&PlaneView<'_>, &mut SourceFetch<'_>, &Picture),
    ) {
        let index = start.index;
        let FrameDecision {
            frame_type,
            key,
            references,
            ..
        } = *decision;
        let motion = analysis.and_then(|a| a.motion());
        self.backend.commit_frame();
        if let Some(control) = self.in_frame.as_mut() {
            control.commit();
        }
        if let Some(labeller) = self.labels.as_mut() {
            labeller.finish_frame();
        }
        if self.repeating {
            // A repeat frame decided nothing: the adaptive tools and the
            // statistics the next frames read keep the last coded frame's.
            self.depths.hold();
        } else {
            self.observe_coded_decisions((key, tools.role), motion);
            self.observe_hq_quality(index, key, &references, (&mut *coded_source, recon));
        }
        self.depths.commit();
        self.finish_coded_frame_feedback(
            index,
            key,
            references.position,
            reuse_frame,
            plan.quantizer,
            analysis,
            (&mut *coded_source, recon),
        );
        // A key replaces every slot (`structure.rs`).
        let refresh = if key {
            SlotMask::ALL
        } else {
            references.refresh
        };
        let base_inter = !key && references.position.layer == 0;
        self.note_plugged_coded_references(index, key, &references);
        // The kept errors are lent only where the reconstruction is the
        // finished picture: an unread disposable picture may be left
        // unfiltered (`PictureUse::read`), and its scratch copy is not what a
        // decoder outputs (pre-review of the 2026-12-09 stack, finding 4).
        let finished = self.frame_picture_use.read;
        self.plugged_kept(
            (bit_count(data), plan.quantizer),
            (refresh, base_inter),
            analysis,
            finished.then_some((&mut *coded_source, recon)),
        );
        if frame_type == FrameType::Inter && !self.repeating {
            self.gather_resolution_evidence(stream_luma, coded_source, recon);
        }
        self.record_label_cells(analysis);
    }

    /// The label dump's cells of the frame just finished (`labels::CellLabel`,
    /// with `LabelConfig::cells`): the reuse term's and layer propagation's
    /// state after the frame, and the still map's run.
    fn record_label_cells(&mut self, analysis: Option<&FrameAnalysis>) {
        if !self.labels.as_ref().is_some_and(|l| l.config.cells) {
            return;
        }
        let Some(analysis) = analysis else {
            return;
        };
        let pre = analysis.pre();
        let (cols, rows) = (pre.cols(), pre.rows());
        // Scene: how long each cell's source has been still.
        let still = analysis.scene().still();
        // Residual: each cell's zero-vector SAD against the reference.
        let zeros = analysis.residual();
        let reuse = self.layer.reuse.as_ref();
        let propagation = self.layer.aq.as_ref().and_then(BlockAq::propagation_state);
        let nan = f32::NAN;
        let at = |values: Option<&[f32]>, cell: usize| {
            values.and_then(|v| v.get(cell)).copied().unwrap_or(nan)
        };
        let cells = (0..cols * rows)
            .map(|cell| {
                let (col, row) = (cell % cols, cell / cols);
                let (forecast, measured, frames) = propagation.unwrap_or((None, None, 0));
                CellLabel {
                    x: (col << PRE_ANALYSIS_BLOCK_LOG2) as u32,
                    y: (row << PRE_ANALYSIS_BLOCK_LOG2) as u32,
                    reuse: reuse.and_then(|r| r.cell_state(cell)).unwrap_or([nan; 8]),
                    propagation: [
                        at(forecast, cell),
                        at(measured, cell),
                        propagation.map_or(nan, |_| frames as f32),
                    ],
                    still: [
                        still.map_or(nan, |s| f32::from(*s.static_runs.get(col, row))),
                        zeros.zero_sad(cell).map_or(nan, |sad| sad.luma() as f32),
                    ],
                }
            })
            .collect();
        if let Some(labeller) = self.labels.as_mut() {
            labeller.record_cells(cells);
        }
    }

    /// The reference update: the coded picture goes into the slots it
    /// refreshes (borders extended unless the row filter did it), the
    /// buffers return to the layer, and the coded resolution may adapt.
    pub(super) fn update_references(
        &mut self,
        mut pool: ReferencePool,
        mut padding: Option<Padding>,
        decision: &FrameDecision,
    ) {
        pool.finish(decision.references.refresh, self.backend.row_filter());
        let refresh = decision.references.refresh;
        if let Some(analyzer) = self.layer.analyzer.as_mut() {
            if self.repeating {
                analyzer.repeat_refreshed(refresh, decision.references.reference.slot);
            } else {
                analyzer.reconstruction_refreshed(refresh);
            }
        }
        if let Some(p) = padding.as_mut() {
            p.reconstructed();
        }
        self.layer.references = Some(pool);
        self.layer.padding = padding;
        if decision.frame_type == FrameType::Inter && !self.repeating {
            self.adapt_coded_resolution();
        }
        self.repeating = false;
    }

    /// What a coded frame's decisions tell the adaptive tools: the filter
    /// outcomes, the second reference's usage, the skip share the next
    /// frame's filter effort reads, and the evidence of threshold control.
    pub(super) fn observe_coded_decisions(
        &mut self,
        (key, role): (bool, FrameRole),
        motion: Option<&MotionAnalysis>,
    ) {
        let outcome_role = match (key, role) {
            (true, _) => OutcomeRole::Key,
            (false, FrameRole::Base) => OutcomeRole::Base,
            (false, FrameRole::NonBase) => OutcomeRole::NonBase,
        };
        self.filter_outcomes
            .add(outcome_role, &self.backend.filter_outcomes());
        if let Some(second) = self.layer.second.as_mut().filter(|s| s.watches_usage()) {
            second.finish_usage();
        }
        self.previous_skip_share = crate::filter_effort::reads_skip_share(&self.filter_params)
            .then(|| self.backend.coded_skip_share());
        let relative_quantizer = self.backend.relative_quantizer();
        self.last_relative_quantizer = Some(relative_quantizer);
        if !key
            && let Some(motion) = motion
            && self.decision_scratch.evidence.gathers(Tool::Motion)
        {
            record_motion_evidence(motion, &mut self.decision_scratch.evidence);
        }
        if let (Some(control), false) = (self.threshold_control.as_mut(), key) {
            control.observe(role, &self.decision_scratch.evidence);
        }
    }

    pub(crate) fn finish_coded_frame_feedback(
        &mut self,
        index: u64,
        key: bool,
        position: LayerPosition,
        reuse_frame: bool,
        quantizer: u32,
        analysis: Option<&nc_analysis::FrameAnalysis>,
        (coded_source, recon): (&mut SourceFetch<'_>, &Picture),
    ) {
        // Frames coded coarser by design (upper layers, cadence) do not
        // set the quality a hold compares with.
        let high_quality = self.is_high_quality(index, position);
        // A base-layer frame the controller codes like the ones around it.
        let base_layer = self.plugged_unboosted_base_layer();
        if (key || high_quality) && !self.repeating {
            self.layer.last_quantizer = quantizer;
        }
        // Measured during coding where the row filter settled its lines
        // (`row_filter.rs`), else here.
        let measured = self.coded_luma_mse.take();
        let mse = self.observes_frame_distortion().then(|| {
            measured.unwrap_or_else(|| {
                let (width, height) = (self.layer.coded_width, self.layer.coded_height);
                luma_mse(&self.dsp, coded_source, recon, width, height)
            })
        });
        self.note_plugged_luma_mse(mse.or(measured));
        let realised_offset = self.realised_block_offset();
        let repeating = self.repeating;
        let inheriting = self.layer.inheritance.as_mut().filter(|_| !repeating);
        if let (Some(inheritance), Some(mse)) = (inheriting, mse) {
            let tier = if key {
                Tier::Key
            } else if base_layer {
                Tier::BaseLayer
            } else if high_quality {
                Tier::HighQuality
            } else {
                Tier::Other
            };
            let step =
                self.quantizer_steps[(quantizer as usize).min(self.quantizer_steps.len() - 1)];
            // The quantizer the blocks were coded at, not the frame's alone: the
            // block offsets (layer propagation, reuse) move a frame's real
            // quantizer, and the loss per QP unit read against the frame QP alone
            // made the inherited depth follow them (AV2 slow, propagation off,
            // carried no second reference on crowd where medium did, 2026-11-24).
            let qp_units = QP_UNITS_PER_OCTAVE * step.log2() + realised_offset.unwrap_or(0.);
            inheritance.observe(tier, qp_units, mse);
        }
        if let Some(term) = self.layer.reuse.as_mut().filter(|_| reuse_frame) {
            self.layer.reuse_last_frame = Some(index);
            let coded = CodedFrame {
                key,
                sample_step: self.quantizer_steps
                    [(quantizer as usize).min(self.quantizer_steps.len() - 1)]
                    * self.backend.rate_model().sample_step_scale,
                scene: analysis.map(|a| a.pre() as &dyn SceneChange),
                // Scene: which blocks have been still for several frames?
                runs: analysis
                    .and_then(|a| a.scene().still())
                    .map(|still| (still.static_runs.cells(), still.runs.cells())),
            };
            let size = (self.layer.width, self.layer.height);
            let blocks = self.layer.coded_blocks.iter().map(crate::reuse::record);
            let mut errors = PictureErrors {
                dsp: &self.dsp,
                source: coded_source,
                recon: recon.plane(PlaneIndex::Y).view(),
            };
            term.observe(&mut errors, size, coded, blocks);
        }
        if let Some(aq) = self.layer.aq.as_mut() {
            aq.observe_layer(index, &self.layer.coded_blocks);
        }
        // A repeat frame on a base place, or a duplicate inside motion, takes
        // no QP cadence place: the next frame takes the place it fell on.
        if self.passes_cadence_place {
            self.layer.cadence_origin += 1;
        }
        let area = (self.layer.width * self.layer.height).max(1);
        let noise_skipped = self.layer.noise_skipped_area as f64 / area as f64;
        self.note_plugged_noise_skip((!self.repeating).then_some(noise_skipped));
        self.layer.noise_skipped_area = 0;
    }

    /// With `refs.second_hold_rearm`: an HQ frame's coded luma error, for
    /// the held reference to follow a still scene's refinement.
    pub(super) fn observe_hq_quality(
        &mut self,
        index: u64,
        key: bool,
        references: &FrameReferences,
        (source, recon): (&mut SourceFetch<'_>, &Picture),
    ) {
        if !self
            .layer
            .second
            .as_ref()
            .is_some_and(SecondReference::rearms)
            || !(key || self.holds_second_reference(index, references.position))
        {
            return;
        }
        let size = (self.layer.width, self.layer.height);
        let sse = self.dsp.sse(
            &visible_source_luma(source, size),
            &visible_luma(recon, size),
        );
        let error = sse as f64 / (size.0 * size.1) as f64;
        if let Some(second) = self.layer.second.as_mut() {
            second.hq_coded(references, error);
        }
    }
}

/// The coded frame's unit and metadata (`repeat`: it is a repeat frame).
pub(super) fn coded_frame(
    data: Vec<u8>,
    plan: &FramePlan,
    (decision, repeat): (&FrameDecision, bool),
    (time, rate_misprediction): (FrameTime, Option<RateMisprediction>),
) -> EncodedFrame {
    EncodedFrame {
        data,
        metadata: FrameMetadata {
            index: plan.index,
            frame_type: plan.frame_type,
            temporal_layer: decision.references.position.layer,
            timestamp_us: time.timestamp_us,
            dropped: false,
            held: false,
            repeat,
            quantizer: plan.quantizer,
            references: decision.referenced,
            context_saved: decision.references.context.save.is_some(),
            rate_misprediction,
        },
        layers: Vec::new(),
    }
}

/// The motion search's band evidence (`threshold_control.rs`, `adapt.motion`):
/// each superblock that searched past its one-position exit is a run when the
/// zero-vector level SAD per level sample the gates judged was just above that
/// exit, and a win when its best 64x64 prediction saves at least
/// [`MOTION_WIN_SHARE`] of the zero vector's SAD against the reconstruction,
/// which the exit would have kept. The exit is the one
/// the superblock was judged against ([`SbStats::one_position_gate`]): with
/// the zero-gate shifts (H.264, HEVC, VVC) it differs per superblock from the
/// configured one.
///
/// [`SbStats::one_position_gate`]: nc_analysis::motion::SbStats::one_position_gate
pub(super) fn record_motion_evidence(motion: &MotionAnalysis, evidence: &mut FrameEvidence) {
    // Residual: each superblock's search path and gate evidence.
    let Some(sb) = motion.residual().superblocks() else {
        return;
    };
    for stats in sb.cells() {
        if matches!(stats.search, SbSearch::Static | SbSearch::OnePosition) {
            continue;
        }
        // An SB whose scene change is unknown judged no gate.
        let Some(gated) = stats.gated_per_sample else {
            continue;
        };
        let zero = stats.zz_sad().luma() as f32;
        let best = stats.me_dist()[ME_DIST_64X64].luma() as f32;
        evidence.record_above(
            Tool::Motion,
            gated,
            stats.one_position_gate,
            best < zero * (1.0 - MOTION_WIN_SHARE),
        );
    }
}

/// Depth removal's band evidence (`threshold_control.rs`, `adapt.depth`):
/// a superblock just above removal's thresholds is a run, and a win when
/// `partition` still plans it below 32x32.
pub(super) fn record_depth_evidence<B: CodecBackend>(
    planner: &Planner<'_, B>,
    sb: &Block,
    partition: &Partition,
    evidence: &mut FrameEvidence,
) {
    if !evidence.gathers(Tool::Depth) {
        return;
    }
    if let Some(margin) = planner.depth_removal_margin(sb) {
        let small = partition.smallest_side_log2(sb.log2_size()) < DEPTH_REMOVAL_LOG2;
        evidence.record_above(Tool::Depth, margin, DEPTH_MARGIN_THRESHOLD, small);
    }
}

/// Depth removal keeps nothing below 32x32 (log2 5).
pub(super) const DEPTH_REMOVAL_LOG2: u8 = 5;

/// Depth removal's margin at its thresholds ([`Planner::depth_removal_margin`]
/// is the improvements over them: removal fires below 1).
pub(super) const DEPTH_MARGIN_THRESHOLD: f32 = 1.0;

/// The share of the zero vector's SAD a searched superblock's best 64x64
/// prediction must save to count as the search changing its prediction.
pub(super) const MOTION_WIN_SHARE: f32 = 0.125;

/// Index of the 64x64 sum in [`nc_analysis::motion::SbStats::me_dist`].
pub(super) const ME_DIST_64X64: usize = 3;
