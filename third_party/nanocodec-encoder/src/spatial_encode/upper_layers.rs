//! Coding the enhancement layers (`S1`, `S2`): their analysis against the
//! lower layer, state and the layer coding loop with recodes, and each layer's
//! frame plan, reuse term and AQ.

use super::{LayerFrameMetadata, next_layer_hme_seed, operating_point_mask};
use crate::backend::{CodecBackend, FramePlan, FrameType, SpatialLayerFrame};
use crate::encoder::block_plan::on_reuse_chain;
use crate::encoder::picture_coding::bit_count;
use crate::encoder::recon_analysis::{measured_against, slot_pictures};
use crate::encoder::staging::{analysed_size, copy_visible};
use crate::encoder::{CodingPictures, Encoder, FrameInputs};
use crate::rate_control::block_terms::reuse::{ReuseFrame, ReuseRefine};
use crate::spatial::{BASE_SLOT_OFFSET, SpatialLayerPlan, layer_slot_offset, layer_temporal_slots};
use nc_analysis::grid::Grid;
use nc_analysis::link::FrameLink;
use nc_analysis::mv::Mv;
use nc_analysis::{Analyzer, FrameAnalysis, NoTimer};
use nc_common::{FrameSource, Picture, RawFrame, SourceFetch};

impl<B: CodecBackend> Encoder<B> {
    /// Make enhancement layer `layer_plan.spatial_id` (`1` or `2`) the active
    /// layer, inject the upscaled lower-layer proxy, run analysis, code the
    /// picture and commit its reference.
    pub(super) fn encode_upper_layer(
        &mut self,
        key_unit: bool,
        layer_plan: &mut SpatialLayerPlan,
        next_upper: Option<&SpatialLayerPlan>,
        external_hme: Option<&Grid<Mv>>,
        full_src: RawFrame<'_>,
        byte_offset: usize,
    ) -> (Vec<u8>, u32, LayerFrameMetadata, Option<Grid<Mv>>) {
        let sid = layer_plan.spatial_id;
        let layer_reset = key_unit || layer_plan.enhancement_repair;
        let mut recon_buf = self.prepare_upper_layer_state(layer_plan);
        // The layer's picture is started once for its analysis and its coding.
        let (next_hme, (layer_bytes, layer_quantizer)) =
            self.with_layer_frame(full_src, |encoder, frame| {
                let analyzer =
                    encoder.analyze_upper_layer(frame, layer_plan, layer_reset, external_hme);
                encoder.apply_planned_spatial_second(layer_reset, layer_plan, analyzer.as_ref());
                let next_hme = next_upper.and_then(|upper| {
                    let scfg = &encoder.spatial.as_ref().expect("spatial mode").config;
                    next_layer_hme_seed(
                        analyzer.as_ref().and_then(Analyzer::analysis),
                        scfg.layer_sizes[usize::from(sid)],
                        layer_plan.analysis_distance(layer_reset),
                        scfg.layer_sizes[usize::from(upper.spatial_id)],
                        key_unit,
                        upper,
                    )
                });
                encoder.count_upper_layer_references(layer_plan);
                let coded = encoder.code_spatial_layer(
                    key_unit,
                    layer_plan,
                    analyzer,
                    (frame, &mut recon_buf),
                );
                (next_hme, coded)
            });
        self.backend.commit_spatial_reference(
            sid,
            &recon_buf,
            (self.layer.width, self.layer.height),
            layer_plan.references.refresh,
            false,
        );
        self.store_visible_recon(recon_buf);
        let ((layer_w, layer_h), op_mask) = {
            let spatial = self.spatial.as_mut().expect("spatial mode");
            spatial.coding_inter_layer_step = None;
            (
                spatial.config.layer_sizes[usize::from(sid)],
                operating_point_mask(&spatial.config, sid, layer_plan.temporal_id),
            )
        };
        let meta = LayerFrameMetadata {
            spatial_id: sid,
            temporal_layer: layer_plan.temporal_id,
            picture_index: layer_plan.picture_index,
            frame_type: layer_plan.frame_type,
            enhancement_repair: layer_plan.enhancement_repair,
            width: layer_w,
            height: layer_h,
            byte_offset,
            byte_len: layer_bytes.len(),
            quantizer: layer_quantizer,
            references: layer_plan.referenced_pictures,
            inter_layer_ref: layer_plan.predicts_from_lower,
            droppable: true,
            operating_point_mask: op_mask,
        };
        (layer_bytes, layer_quantizer, meta, next_hme)
    }

    /// Analyse the active enhancement layer's picture `frame` (started for
    /// its coding too).
    fn analyze_upper_layer(
        &mut self,
        frame: &mut FrameSource<'_>,
        layer_plan: &SpatialLayerPlan,
        layer_reset: bool,
        external_hme: Option<&Grid<Mv>>,
    ) -> Option<Analyzer> {
        let sid = layer_plan.spatial_id;
        let run_motion = layer_plan.uses_temporal_motion(layer_reset);
        let mut analyzer = self.layer.analyzer.take();
        if let Some(a) = analyzer.as_mut() {
            let link = if layer_plan.intra_only {
                FrameLink {
                    reference: nc_analysis::link::ReferenceLink {
                        slot: BASE_SLOT_OFFSET,
                        distance: 1,
                    },
                    refresh: layer_temporal_slots(sid),
                }
            } else if layer_reset {
                // Key/repair enhancement frames code from the upscaled lower layer,
                // but analyse against this layer's own last temporal slot so
                // stillness runs carry across starved key TUs (`static_recovery.rs`).
                FrameLink {
                    reference: nc_analysis::link::ReferenceLink {
                        slot: layer_slot_offset(sid),
                        distance: 1,
                    },
                    refresh: layer_plan.references.link().refresh,
                }
            } else {
                layer_plan.references.link()
            };
            self.apply_search_role(
                a,
                layer_plan.layer_frame_index,
                &layer_plan.references,
                layer_reset,
            );
            // The structure reads the noisy-still evidence of the base
            // layer's analysis only (`base_layer.rs`).
            a.set_motion_evidence(None);
            let refs = slot_pictures(self.layer.references.as_ref());
            let mut fetch = frame.fetch(analysed_size(frame.frame()));
            a.analyze_source_spatial(
                &mut fetch,
                link,
                &refs,
                external_hme,
                run_motion,
                &mut NoTimer,
            );
        }
        analyzer
    }

    /// Make enhancement layer `layer_plan.spatial_id` active, injecting the
    /// upscaled `(spatial_id - 1)` proxy into its reference pool only on units
    /// where `layer_plan` actually predicts from `(spatial_id - 1)`.
    fn prepare_upper_layer_state(&mut self, layer_plan: &SpatialLayerPlan) -> Picture {
        let sid = layer_plan.spatial_id;
        let step = usize::from(sid - 1);
        let recon_buf = self.activate_spatial_layer(sid);
        if layer_plan.predicts_from_lower {
            let spatial = self.spatial.as_mut().expect("spatial mode");
            let lower_visible = spatial.visible_recon[step]
                .as_ref()
                .expect("lower layer's visible reconstruction is present");
            let lower_slot = match layer_plan.references.secondary {
                Some(sec) => sec.slot,
                None => layer_plan.references.reference.slot,
            };
            let pool = self.layer.references.as_mut().expect("enhancement pool");
            spatial.up_resamplers[step].scale(&self.dsp, lower_visible, pool.current_mut());
            pool.store_proxy(nc_analysis::link::SlotMask::only(lower_slot));
        }
        recon_buf
    }

    /// Code one picture of the active spatial layer, `frame` (its own
    /// resampled source, or the caller's frame read in place at the top
    /// layer, started for its analysis too), writing its visible
    /// reconstruction into `visible_out`.
    pub(super) fn code_spatial_layer(
        &mut self,
        key_unit: bool,
        layer_plan: &SpatialLayerPlan,
        mut analyzer: Option<Analyzer>,
        (frame_source, visible_out): (&mut FrameSource<'_>, &mut Picture),
    ) -> (Vec<u8>, u32) {
        let index = layer_plan.layer_frame_index;
        if let Some(control) = self.in_frame.as_mut() {
            control.set_layer(layer_plan.spatial_id);
        }
        let rc_key =
            layer_plan.frame_type == FrameType::Key || key_unit || layer_plan.enhancement_repair;
        if rc_key {
            self.layer.last_key_index = index;
            self.layer.cadence_origin = index;
        }
        let from_lower_key = rc_key && layer_plan.predicts_from_lower;
        let analysis = analyzer.as_ref().and_then(Analyzer::analysis);
        // On an inter-layer key/repair TU, enhancement layers (`S1`, `S2`) predict
        // from the same instant's lower layer: no motion is searched against their
        // own previous picture (`uses_temporal_motion`), only the stillness run is
        // carried, so neither coding nor AQ sees motion.
        let motion = analysis
            .filter(|_| !from_lower_key)
            .and_then(FrameAnalysis::motion);
        let searched = analysis.filter(|_| motion.is_some());
        let pre = searched.map(FrameAnalysis::pre);
        // Scene: which blocks have been still for several frames?
        let still = searched.and_then(|a| a.scene().still());

        self.plugged_compute_spatial(layer_plan, rc_key, analysis);
        let reuse_frame = self.plan_spatial_reuse_and_aq(layer_plan, rc_key, analysis);

        self.block_offsets.clear();
        self.in_frame_offsets.clear();
        let plan = self.spatial_frame_plan(
            layer_plan.picture_index,
            index,
            layer_plan.frame_type,
            layer_plan.references,
            analysis.map(FrameAnalysis::pre),
            motion,
        );
        self.frame_quantizer = plan.quantizer;

        let padding = self.layer.padding.take();
        let coded_size = (self.layer.coded_width, self.layer.coded_height);
        let mut coded_source = frame_source.fetch(coded_size);
        let inter = (layer_plan.frame_type == FrameType::Inter).then_some(FrameInputs {
            motion,
            pre,
            still,
            secondary_ratio: layer_plan.references.secondary_ratio(),
            on_reference: measured_against(analysis, layer_plan.references.reference.slot),
        });
        let role = self.frame_role(index, &layer_plan.references, rc_key);
        let (mut decision_params, planner_params) =
            self.frame_params(index, &layer_plan.references, (role, rc_key), analysis);
        self.gate_enhancement_intra(layer_plan, &mut decision_params);
        self.frame_decision_params = decision_params;
        // Spatial layers measure every layer frame's distortion, disposable
        // or not: their streams were not screened with the disposable
        // frames left out (`Encoder::observes_frame_distortion`).
        self.frame_disposable = false;
        let layer_ctx = self.prepare_spatial_backend(
            layer_plan,
            key_unit,
            role,
            // Scene: the sensor noise level.
            analysis
                .and_then(|a| a.scene().noise_sigma())
                .unwrap_or(0.0),
        );

        let areas_before = self.spatial_reference_counters();
        let mut pool = self.layer.references.take().expect("layer pool present");
        let secondary_slot = layer_plan
            .references
            .secondary
            .filter(|_| layer_plan.frame_type == FrameType::Inter)
            .map(|link| link.slot);
        let (reference, secondary, recon) =
            pool.frames(layer_plan.references.reference.slot, secondary_slot);
        let (data, final_plan) = self.code_spatial_layer_with_recode(
            plan,
            layer_ctx,
            (&mut coded_source, reference, secondary, recon),
            inter.as_ref(),
            &planner_params,
        );
        self.backend.commit_frame();
        self.finish_coded_frame_feedback(
            layer_plan.layer_frame_index,
            rc_key,
            layer_plan.references.position,
            reuse_frame,
            final_plan.quantizer,
            analysis,
            (&mut coded_source, recon),
        );
        self.plugged_kept_spatial(
            (layer_plan, rc_key),
            (&data, final_plan.quantizer, areas_before),
            analysis,
            (&mut coded_source, &*recon),
        );
        // As for a single layer (`Encoder::update_references`): the
        // layer's reconstruction fills its slots, and its source's levels
        // become theirs. A slot holding the layer below's upscaled proxy is
        // never one of them, so nothing is analysed against a proxy.
        pool.finish(layer_plan.references.refresh, self.backend.row_filter());
        if let Some(analyzer) = analyzer.as_mut() {
            analyzer.reconstruction_refreshed(layer_plan.references.refresh);
        }
        self.layer.analyzer = analyzer;
        copy_visible(&self.dsp, pool.last(), visible_out);
        self.layer.references = Some(pool);
        self.layer.padding = padding;
        (data, final_plan.quantizer)
    }

    fn prepare_spatial_backend(
        &mut self,
        layer_plan: &SpatialLayerPlan,
        key_unit: bool,
        role: crate::encoder::FrameRole,
        noise_sigma: f32,
    ) -> SpatialLayerFrame {
        self.apply_backend_role(role, key_unit);
        // Spatial layers code every superblock with the frame's settings,
        // and filter every frame fully.
        self.frame_light = None;
        self.frame_context.filter_effort = crate::filter_effort::FilterEffort::FULL;
        self.frame_context.noise_sigma = noise_sigma;
        self.window = None;
        self.frame_context.refresh = None;
        self.backend.set_frame_context(&self.frame_context);
        let max_bitrate_bps = self
            .spatial
            .as_ref()
            .and_then(|s| s.rate_config)
            .map(|rc| rc.peak_bps.unwrap_or(rc.target_bps).max(rc.target_bps));
        let layer_ctx = SpatialLayerFrame {
            spatial_id: layer_plan.spatial_id,
            temporal_id: layer_plan.temporal_id,
            key_unit,
            intra_only: layer_plan.intra_only,
            from_base_only: layer_plan.spatial_id > 0
                && (key_unit || layer_plan.enhancement_repair)
                && !layer_plan.intra_only,
            width: self.layer.width,
            height: self.layer.height,
            max_bitrate_bps,
        };
        self.backend.prepare_spatial_layer(layer_ctx);
        layer_ctx
    }

    fn code_spatial_layer_with_recode(
        &mut self,
        mut plan: FramePlan,
        layer_ctx: SpatialLayerFrame,
        (coded_source, reference, secondary, recon): (
            &mut SourceFetch<'_>,
            &Picture,
            Option<&Picture>,
            &mut Picture,
        ),
        inter: Option<&FrameInputs<'_>>,
        planner_params: &crate::PlannerParams,
    ) -> (Vec<u8>, FramePlan) {
        let pictures = CodingPictures {
            source: &mut *coded_source,
            reference,
            secondary,
            recon: &mut *recon,
        };
        // Each coding counts its blocks' reference choices: a re-code counts
        // the kept coding's alone, as the inter-layer hit rate and
        // `--spatial-stats` read them.
        let ref_stats = self.spatial.as_ref().map(|s| s.step_ref_stats);
        let first = self.identity_trial(plan).unwrap_or(plan);
        self.frame_quantizer = first.quantizer;
        let mut data = self.code_whole_picture(&first, pictures, inter, planner_params);
        let mut codings = 1;
        while let Some(recode) = self.recode_plan(plan, bit_count(&data), codings) {
            if let (Some(spatial), Some(stats)) = (self.spatial.as_mut(), ref_stats) {
                spatial.step_ref_stats = stats;
            }
            codings += 1;
            plan = recode;
            self.frame_quantizer = plan.quantizer;
            self.block_offsets.clear();
            self.in_frame_offsets.clear();
            self.backend.prepare_spatial_layer(layer_ctx);
            let pictures = CodingPictures {
                source: &mut *coded_source,
                reference,
                secondary,
                recon: &mut *recon,
            };
            data = self.code_whole_picture(&plan, pictures, inter, planner_params);
        }
        (data, plan)
    }

    fn plan_spatial_reuse_and_aq(
        &mut self,
        layer_plan: &SpatialLayerPlan,
        rc_key: bool,
        analysis: Option<&nc_analysis::FrameAnalysis>,
    ) -> bool {
        if self.plugged.is_some() {
            // One owner: the controller's map is the picture's only planned
            // block offsets, as on a single layer.
            return self.plan_plugged_blocks(analysis).reuse_frame;
        }
        let index = layer_plan.layer_frame_index;
        let reuse_frame = on_reuse_chain(rc_key, &layer_plan.references);
        self.reuse_frame = reuse_frame.then_some(index);
        // Scene: which blocks have been still for several frames?
        let Some((analysis, still)) = analysis.and_then(|a| Some((a, a.scene().still()?))) else {
            return reuse_frame;
        };
        let depth = (!rc_key).then(|| self.cadence_depth(analysis, &layer_plan.references));
        let rframe = ReuseFrame {
            still_runs: still.runs.cells(),
            cols: still.blocks.cols(),
            scene: analysis.pre(),
            key: rc_key,
            horizon: self.spatial_frames_to_next_key(layer_plan.spatial_id),
            sample_step: self.reuse_sample_step(),
            role_offset: self.reuse_role_offset(index, rc_key, &layer_plan.references, depth),
            // A fixed-QP key has no allowance to be bounded by.
            key_bound: false,
        };
        let step_dist = if layer_plan.spatial_id == 1 {
            let interval = self
                .spatial
                .as_ref()
                .expect("spatial mode")
                .config
                .enhancement_interval
                .max(1);
            layer_plan.references.reference.distance / interval
        } else {
            layer_plan.references.reference.distance
        };
        let reference_index = index.checked_sub(u64::from(step_dist.max(1)));
        let follows = step_dist <= 1
            || (reference_index.is_some() && reference_index == self.layer.reuse_last_frame);
        if let Some(term) = self.layer.reuse.as_mut().filter(|_| reuse_frame) {
            term.plan(&rframe);
            term.set_reference(!rc_key && follows);
        }
        let offsets = self
            .layer
            .reuse
            .as_ref()
            .filter(|_| reuse_frame)
            .map(ReuseRefine::offsets);
        if let Some(aq) = self.layer.aq.as_mut() {
            aq.plan(analysis.pre(), offsets);
        }
        reuse_frame
    }

    fn spatial_frame_plan(
        &mut self,
        picture_index: u64,
        layer_index: u64,
        frame_type: FrameType,
        references: crate::structure::FrameReferences,
        pre: Option<&nc_analysis::preanalysis::PreAnalysis>,
        motion: Option<&nc_analysis::MotionAnalysis>,
    ) -> FramePlan {
        let mut plan = self.frame_plan(layer_index, frame_type, references, pre, motion);
        plan.index = picture_index;
        plan
    }
}
