//! The coding tools of a frame from its role: the motion search settings,
//! the backend's role and light-superblock settings, the loop-filter effort,
//! and the frame's decision and planner parameters.

use super::recon_analysis::slot_pictures;
use super::{Encoder, FrameLight};
use super::{FrameDecision, FrameSchedule, FrameTools};
use crate::backend::CodecBackend;
use crate::backend::FrameType;
use crate::effort_class::{Classifier, KeyClassifier, LightParams};
use crate::filter_effort::{CdefEffort, FilterEffort, FrameActivity, UsageGate};
use crate::frame_role::FrameRole;
use crate::noise_skip::camera_is_still;
use crate::params::{AnalysisParams, DecisionParams, PlannerParams};
use crate::psy_rd::PsyRd;
use crate::reference_refinement::RefineTools;
use crate::structure::FrameReferences;
use nc_analysis::NoTimer;
use nc_analysis::global::GlobalMotion;
use nc_analysis::motion::SearchConfig;
use nc_analysis::{Analyzer, FrameAnalysis, MotionAnalysis};

impl<B: CodecBackend> Encoder<B> {
    /// The tools of the picture being coded if it refines a reference
    /// (`reference_refinement.rs`): the controller's
    /// `CodingIntent::RefineReference`.
    fn refinement_tools(&self) -> Option<RefineTools> {
        self.plugged_refine_tools()
    }

    /// The frame-level pre-pass: the frame's analysis (pre-analysis and
    /// motion search against the reconstruction in its planned reference
    /// slot) at the frame role's search settings. It runs on every frame.
    pub(super) fn pre_pass(
        &self,
        analyzer: Option<&mut Analyzer>,
        source: &mut nc_common::SourceFetch<'_>,
        index: u64,
        schedule: &FrameSchedule,
    ) {
        if let Some(a) = analyzer {
            self.apply_search_role(
                a,
                index,
                &schedule.planned,
                schedule.scheduled == FrameType::Key,
            );
            let refs = slot_pictures(self.layer.references.as_ref());
            a.analyze_source_against(source, schedule.planned.link(), &refs, &mut NoTimer);
        }
    }

    /// The coding tools of the decided frame: its role's decision and planner
    /// parameters, the texture-energy term, the backend's role, light and
    /// filter settings, the noise skip's map, and the intra-refresh window.
    pub(super) fn configure_frame_tools(
        &mut self,
        index: u64,
        decision: &FrameDecision,
        analysis: Option<&FrameAnalysis>,
    ) -> FrameTools {
        let FrameDecision {
            frame_type,
            key,
            recovery,
            references,
            ..
        } = *decision;
        let motion = analysis.and_then(|a| a.motion());
        // Static detection compares with the reference's source frame, so it
        // means nothing on the first frame.
        let pre = analysis
            .filter(|a| a.motion().is_some())
            .map(FrameAnalysis::pre);
        let role = self.frame_role(index, &references, key);
        let (decision_params, planner_params) =
            self.frame_params(index, &references, (role, key), analysis);
        self.frame_decision_params = decision_params;
        self.frame_disposable = references.is_disposable();
        let unseen = self.unseen_frames() && references.is_disposable();
        self.frame_reconstruction_unread = unseen && !self.reads_frame_reconstruction(frame_type);
        self.frame_picture_use = self.picture_use(
            self.frame_disposable,
            self.reads_finished_picture(frame_type),
        );
        self.frame_psy_rd = PsyRd::for_frame(&self.psy_params, key, references.position.layer);
        self.frame_context.psy_rd = self.frame_psy_rd;
        self.psy_source.clear();
        self.apply_backend_role(role, key);
        self.apply_light_role(index, &references, (role, key), analysis);
        self.note_label_overrides(role, key);
        let inter_frame = frame_type == FrameType::Inter;
        if self.repeating {
            self.frame_context.filter_effort = FilterEffort::REPEAT;
            // A repeat frame is not the first key's refinement frame, even
            // when it follows one.
            self.frame_context.first_key_refine = false;
        } else {
            self.apply_filter_effort((role, index), inter_frame, motion.filter(|_| inter_frame));
            let refining = inter_frame && self.refinement_tools().is_some();
            self.frame_context.first_key_refine = refining;
        }
        if decision_params.noise_skip > 0.
            && let (Some(pre), Some(motion)) = (pre, motion)
        {
            // Scene: is the camera still?
            let camera = motion
                .scene(pre)
                .camera_motion()
                .unwrap_or(GlobalMotion::NONE);
            let still = camera_is_still(
                camera,
                (self.layer.width, self.layer.height),
                decision_params.noise_skip_still_translation >= 0.5,
            );
            // Residual: each block's best match against the reference, which
            // the noise map's still test compares with the zero-vector SAD
            // (its noise reading is the scene's change, `noise_skip.rs`).
            if let Some(best) = motion.residual_with(pre).block_rows() {
                self.layer.noise_map.update(pre, best, still);
            }
        }

        // Scene: the sensor noise level.
        let noise_sigma = analysis
            .and_then(|a| a.scene().noise_sigma())
            .unwrap_or(0.0);
        self.frame_context.noise_sigma = noise_sigma;
        if let Some(inheritance) = self.layer.inheritance.as_mut() {
            inheritance.set_noise_sigma(f64::from(noise_sigma));
        }
        if let Some(labeller) = self.labels.as_mut() {
            labeller.noise_sigma = noise_sigma;
        }
        // The sweep assumes each frame with a window references the
        // previous one: only base-layer frames code one. Upper-layer frames
        // (of a fixed layered structure, or of a layered mini-GOP still in
        // progress when an adaptive structure was held flat) leave the sweep
        // where it is; they predict only from frames of their own mini-GOP
        // and its T0 frame, and no base-layer frame predicts from them, so
        // they are clean once the base layer is.
        let base = references.position.layer == 0;
        self.window = match (self.refresh.as_mut(), frame_type) {
            (Some(sweep), FrameType::Inter) if base => {
                // A recovery frame predicts from the long-term reference,
                // coded earlier in the sweep or before it: a receiver that
                // never lost a frame may hold it partly dirty, so the sweep
                // starts again from the recovery frame.
                if recovery {
                    sweep.restart();
                }
                Some(sweep.next_window())
            }
            (Some(sweep), FrameType::Key) => {
                sweep.restart();
                None
            }
            _ => None,
        };
        self.frame_context.refresh.clone_from(&self.window);
        self.backend.set_frame_context(&self.frame_context);
        FrameTools {
            role,
            planner_params,
        }
    }

    /// The effort role of frame `index` (`frame_role.rs`): key frames and
    /// cadence base frames are base, and with
    /// `decision.nonbase_disposable_only` so is every referenced frame.
    pub(super) fn frame_role(
        &self,
        index: u64,
        references: &FrameReferences,
        key: bool,
    ) -> FrameRole {
        let disposable = references.is_disposable();
        let referenced_nonbase = self.decision_params.nonbase_disposable_only >= 0.5 && !disposable;
        let high_rate_base = self.decision_params.nonbase_min_quantizer > 0.0
            && self
                .last_relative_quantizer
                .is_some_and(|q| q < self.decision_params.nonbase_min_quantizer);
        if key
            || referenced_nonbase
            || high_rate_base
            || self.is_cadence_base(index, references.position)
        {
            FrameRole::Base
        } else {
            FrameRole::NonBase
        }
    }

    /// Before analysing frame `index`, the motion search settings of its
    /// role, when the effort overlay or the adaptive exits (`adapt.motion`)
    /// are on.
    pub(super) fn apply_search_role(
        &self,
        analyzer: &mut Analyzer,
        index: u64,
        planned: &FrameReferences,
        key: bool,
    ) {
        let role = self.frame_role(index, planned, key);
        if let Some(search) = self.search_config(role) {
            analyzer.set_search_config(search);
        }
        // The predictive search prices vectors in SAD units: the square
        // root of the frame's squared-error λ; it audits base frames.
        analyzer.set_mv_cost_per_bit(self.backend.lambda().max(0.0).sqrt());
        analyzer.set_audit_frame(role == FrameRole::Base && !key);
        // No structure gate samples the noisy-still evidence (the adaptive
        // rule and its noisy-still gate are gone, 2026-12-09).
        analyzer.set_motion_evidence(None);
    }

    /// The motion search settings of frames of `role` when they differ from
    /// the stream's: the effort overlay's, with the adapted exits and the
    /// exits' linear shifts on top.
    pub(super) fn search_config(&self, role: FrameRole) -> Option<SearchConfig> {
        let control = self
            .threshold_control
            .as_ref()
            .filter(|control| control.adapts_motion());
        if self.effort_overlay.is_none() && control.is_none() && self.motion_shifts.is_none() {
            return None;
        }
        let mut search = match &self.effort_overlay {
            Some(overlay) => overlay.params(role).search,
            None => AnalysisParams::from_overrides(&self.config.params).search_config(),
        };
        if let Some(control) = control {
            control.apply_search(role, &mut search);
        }
        if let Some(shifts) = &self.motion_shifts {
            shifts.with_motion_shifts(
                &mut search,
                role == FrameRole::NonBase,
                self.backend.lambda(),
            );
        }
        Some(search)
    }

    /// Before coding frame `index`, the backend's settings of its `role`
    /// (`key`: a key frame), when the effort overlay is on.
    pub(super) fn apply_backend_role(&mut self, role: FrameRole, key: bool) {
        if let Some(overlay) = &self.effort_overlay {
            self.backend.set_frame_params(overlay.backend_overrides(
                &self.config.params,
                role,
                key,
            ));
        }
    }

    /// Before coding frame `index` of `role`, the settings of its light
    /// superblocks (`effort_class.rs`): the engine's adjusted as the
    /// frame's own are, and the backend's.
    pub(super) fn apply_light_role(
        &mut self,
        index: u64,
        references: &FrameReferences,
        (role, key): (FrameRole, bool),
        analysis: Option<&FrameAnalysis>,
    ) {
        self.frame_light = None;
        let Some(overlay) = self.light_overlay.as_ref() else {
            return;
        };
        let step = self.sample_step(self.frame_quantizer) as f32;
        let (width, height) = (self.layer.coded_width, self.layer.coded_height);
        let sb_log2 = self.backend.superblock_log2();
        let map = analysis.and_then(|analysis| {
            if key {
                overlay.applies_to_key().then(|| {
                    KeyClassifier {
                        pre: analysis.pre(),
                        effort: &overlay.effort,
                        step,
                        width,
                        height,
                    }
                    .light_map(sb_log2)
                })
            } else {
                // Residual: each superblock's search statistics.
                let sb = analysis.residual().superblocks()?;
                overlay.applies_to(role).then(|| {
                    Classifier {
                        sb,
                        effort: &overlay.effort,
                        step,
                        width,
                        height,
                    }
                    .light_map(sb_log2)
                })
            }
        });
        let Some(map) = map else {
            return;
        };
        let light = overlay.params(role);
        let (decision, planner) = self.adjusted_for_frame(
            (light.decision, light.planner),
            index,
            references,
            (role, key, analysis),
        );
        self.frame_light = Some(FrameLight {
            params: LightParams { decision, planner },
            map,
        });
        self.backend
            .set_light_params(Some(overlay.backend_overrides(role)));
    }

    /// Before coding a frame of `role`, the backend's loop-filter effort
    /// (`filter_effort.rs`): decided from `motion` on inter frames, the
    /// full filters on key frames. A disposable frame (no slot keeps it)
    /// searches no filter parameters, as a repeat frame: its CDEF reuses the
    /// last search's choices ([`CdefEffort::Reuse`]) and its SAO / ALF are
    /// off in every unit without statistics ([`UsageGate::EVERY_UNIT`]);
    /// its deblocking (no search: levels from the quantizer) stays. Where
    /// nothing reads its picture no filter then runs on it at all.
    pub(super) fn apply_filter_effort(
        &mut self,
        (role, index): (FrameRole, u64),
        inter: bool,
        motion: Option<&MotionAnalysis>,
    ) {
        // Only frames with a motion search are judged (key frames keep the
        // full filters).
        // Residual: did this frame run a motion search?
        let searched = motion.is_some_and(|m| m.residual().superblocks().is_some());
        let mut effort = if searched {
            let activity = FrameActivity {
                role,
                previous_skip_share: self.previous_skip_share,
            };
            crate::filter_effort::decide(&self.filter_params, activity)
        } else {
            FilterEffort::FULL
        };
        if inter {
            effort.usage = crate::filter_effort::usage_gate(&self.filter_params, role, index);
            if self.frame_disposable {
                effort.cdef = CdefEffort::Reuse;
                effort.usage = Some(UsageGate::EVERY_UNIT);
            }
        }
        self.frame_context.filter_effort = effort;
    }

    /// The decision and planner parameters as adjusted for one frame.
    pub(super) fn frame_params(
        &self,
        index: u64,
        references: &FrameReferences,
        (role, key): (FrameRole, bool),
        analysis: Option<&FrameAnalysis>,
    ) -> (DecisionParams, PlannerParams) {
        let params = match &self.effort_overlay {
            Some(overlay) => {
                let params = overlay.params(role);
                (params.decision, params.planner)
            }
            None => (self.decision_params, self.planner_params),
        };
        self.adjusted_for_frame(params, index, references, (role, key, analysis))
    }

    /// `decision_params` and `planner_params` with frame `index`'s
    /// adjustments: the cadence base λ, the frame-level content gates, the
    /// thresholds adapted for its `role` and, on a `key` frame, its searches
    /// at the key interval (`key_interval.rs`).
    pub(super) fn adjusted_for_frame(
        &self,
        (mut decision_params, mut planner_params): (DecisionParams, PlannerParams),
        index: u64,
        references: &FrameReferences,
        (role, key, analysis): (FrameRole, bool, Option<&FrameAnalysis>),
    ) -> (DecisionParams, PlannerParams) {
        if let Some(control) = &self.threshold_control {
            control.apply(role, &mut decision_params, &mut planner_params);
        }
        // Scene: the sensor noise level.
        let noise_sigma = analysis.and_then(|a| a.scene().noise_sigma());
        decision_params = decision_params
            .with_frame_shift_features(role == FrameRole::NonBase, noise_sigma.unwrap_or(0.0));
        // A cadence base frame may get a lower decision/planner λ.
        if self.is_cadence_base(index, references.position) {
            decision_params.lambda_scale *= decision_params.base_lambda_scale;
            planner_params.lambda_scale *= decision_params.base_lambda_scale;
        }
        // Coding tools of a frame refining a reference (`reference_refinement.rs`:
        // the legacy first-key refinement frame, or a plugged controller's intent).
        if !key && let Some(tools) = self.refinement_tools() {
            if tools.inter_8x8 {
                planner_params.inter_min_log2 = 3.0;
            }
            if tools.rd_split {
                planner_params.rd_split = 1.0;
            }
            if tools.lambda_scale > 0.0 {
                decision_params.lambda_scale *= tools.lambda_scale as f32;
                planner_params.lambda_scale *= tools.lambda_scale as f32;
            }
        }
        // A changed search can fit sensor noise rather than real motion.
        // The noise estimate already exists; apply this content gate once per
        // frame, preserving the legacy search when the configured limit wins.
        if noise_sigma.is_some_and(|sigma| sigma > decision_params.subpel_walk_max_noise_sigma) {
            decision_params.subpel_walk = 0.0;
        }
        (decision_params, planner_params)
    }
}
