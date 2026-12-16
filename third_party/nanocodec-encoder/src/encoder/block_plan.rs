//! Per-block analysis for a frame: the reuse term's chain and offsets, the
//! propagation role and cadence depth AQ plans with.

use super::Encoder;
use super::frame_schedule::cadence_motion_hint;
use super::{BlockPlan, FrameDecision};
use crate::backend::CodecBackend;
use crate::key_oracle::with_key_map;
use crate::layer::LayerPosition;
use crate::qp_cadence::MotionHint;
use crate::rate_control::api::PictureIds;
use crate::rate_control::block_terms::propagation::{Period, PropagationFrame};
use crate::rate_control::block_terms::reuse::{ReuseFrame, ReuseRefine};
use crate::structure::FrameReferences;
use nc_analysis::FrameAnalysis;
use nc_analysis::preanalysis::PreAnalysis;

impl<B: CodecBackend> Encoder<B> {
    /// Per-block analysis of the decided frame: the reuse term's plan (and
    /// the prekey hold of still blocks), the activity map, and the block AQ
    /// plan from the propagation role; a key without block quantizers takes
    /// the reuse term as one frame offset instead.
    pub(super) fn plan_blocks(
        &mut self,
        index: u64,
        decision: &FrameDecision,
        analysis: Option<&FrameAnalysis>,
    ) -> BlockPlan {
        if self.plugged.is_some() {
            return self.plan_plugged_blocks(analysis);
        }
        let FrameDecision {
            key,
            references,
            depth,
            key_horizon,
            ..
        } = *decision;
        let reuse_frame = on_reuse_chain(key, &references);
        self.reuse_frame = reuse_frame.then_some(index);
        // Scene: which blocks have been still for several frames?
        if let Some(analysis) = analysis
            && let Some(still) = analysis.scene().still()
        {
            let frame = ReuseFrame {
                still_runs: still.runs.cells(),
                cols: still.blocks.cols(),
                scene: analysis.pre(),
                key,
                horizon: key_horizon,
                sample_step: self.reuse_sample_step(),
                role_offset: self.reuse_role_offset(index, key, &references, depth),
                // A fixed-QP key has no allowance to be bounded by.
                key_bound: false,
            };
            // The term's state is the frame before, or on a layered stream
            // the previous base frame (the last one it saw).
            let reference_index = index.checked_sub(u64::from(references.reference.distance));
            let follows = references.reference.distance == 1
                || (reference_index.is_some() && reference_index == self.layer.reuse_last_frame);
            if let Some(term) = self.layer.reuse.as_mut().filter(|_| reuse_frame) {
                term.plan(&frame);
                term.set_reference(!key && follows);
                let flat = references.position.is_flat() && follows;
                // At fixed QP the hold runs at full strength.
                self.still.plan(term, &frame, flat, 1.);
            }
            let offsets = self
                .layer
                .reuse
                .as_ref()
                .filter(|_| reuse_frame)
                .map(ReuseRefine::offsets);
            let cells = analysis.pre().block_count();
            let key_map = self.key_offsets.take().filter(|m| key && m.len() == cells);
            let keyed = key_map.as_deref().map(|map| with_key_map(offsets, map));
            let offsets = keyed.as_deref().or(offsets);
            let (frame, ids) = self.propagation_frame(index, decision, analysis.pre());
            if self.decision_params.ssim_rd_strength > 0.0 {
                self.activity_map
                    .plan(analysis.pre(), self.decision_params.ssim_rd_strength);
            }
            if let Some(aq) = self.layer.aq.as_mut() {
                aq.plan_layer(&frame, ids);
                aq.plan(analysis.pre(), offsets);
                if key && index > 0 && self.forced_quantizer.is_none() && self.layer.key_aq_qp > 0.
                {
                    aq.apply_periodic_key_aq(
                        analysis.pre(),
                        still,
                        self.layer.key_aq_qp,
                        self.layer.last_camera_motion,
                    );
                }
            }
        }
        BlockPlan { reuse_frame }
    }

    /// The sample-unit quantiser step the reuse term's error gate compares
    /// against (frame hold's luma probe reads it too): the controller's inter
    /// level as last kept, or the configured fixed quantizer (the frame's
    /// own is chosen after the block offsets).
    pub(super) fn reuse_sample_step(&self) -> f64 {
        let level = self.plugged_inter_level().unwrap_or(self.config.quantizer);
        self.sample_step(level)
    }

    /// QP units inter frame `index` is planned coarser than the inter level
    /// by its cadence role at strength `depth`, for the reuse term
    /// (`persist.reuse_level_price`; 0 when off, on keys, on layered frames
    /// and on frames the cadence does not coarsen).
    pub(crate) fn reuse_role_offset(
        &self,
        index: u64,
        key: bool,
        references: &FrameReferences,
        depth: Option<f64>,
    ) -> f64 {
        let level_priced = self
            .layer
            .reuse
            .as_ref()
            .is_some_and(ReuseRefine::prices_at_level);
        let (Some(strength), true) = (depth, level_priced && !key) else {
            return 0.;
        };
        let offset = if self.cadence_fixed_qp && references.position.is_flat() {
            self.layer
                .cadence
                .offset(index.saturating_sub(self.layer.cadence_origin), strength)
        } else {
            0.
        };
        offset.max(0.)
    }

    /// The QP cadence's strength (0..1) on the frame `analysis` describes:
    /// how much finer than its neighbours a high-quality frame is coded
    /// here, the depth the unified reference plan reads (`TierPlan`).
    pub(crate) fn cadence_depth(
        &self,
        analysis: &FrameAnalysis,
        references: &FrameReferences,
    ) -> f64 {
        // Scene: how does the picture move, and how much of it is static?
        let scene = analysis.scene();
        let motion = cadence_motion_hint(scene, references.reference.distance, self.layer.width);
        let own = self
            .layer
            .cadence
            .strength(f64::from(scene.static_share().unwrap_or(0.0)), motion);
        self.inherited_depth(motion)
            .map_or(own, |depth| own.max(depth))
    }

    /// The least cadence strength the measured inheritance asks for
    /// (`structure.inherited_depth`), under rate control only (the depth
    /// shapes the encoder's reference plan, whoever sets the quantizers): at
    /// a fixed quantizer the tiers never follow content.
    pub(super) fn inherited_depth(&self, motion: Option<MotionHint>) -> Option<f64> {
        self.plugged.as_ref()?;
        self.layer
            .inheritance
            .as_ref()?
            .depth_for(self.key_period(), motion.map(|m| m.camera_motion))
    }

    /// The layer propagation term's view of frame `index` as `decision`
    /// codes it (a key or not, its references, cadence strength and key
    /// horizon), analysed as `pre`, and the pictures it is coded with.
    fn propagation_frame(
        &self,
        index: u64,
        decision: &FrameDecision,
        pre: &PreAnalysis,
    ) -> (PropagationFrame, PictureIds) {
        let FrameDecision {
            key,
            ref references,
            key_horizon,
            ..
        } = *decision;
        let window = self.prekey_window();
        let before_key = window > 0. && key_horizon.is_some_and(|frames| frames as f64 <= window);
        let (layer, top_offset) = self.propagation_role(index, references);
        let back = |distance: u32| index.saturating_sub(u64::from(distance));
        let ids = PictureIds {
            picture: index,
            primary: Some(back(references.reference.distance)),
            secondary: references.secondary.map(|link| back(link.distance)),
        };
        let frame = PropagationFrame {
            picture: index,
            key,
            period: self.propagation_period(references.position),
            layer,
            top_offset,
            before_key,
            grid: (pre.cols(), pre.rows()),
            refreshes: !references.is_disposable(),
        };
        (frame, ids)
    }

    /// The period structure a frame at `position` belongs to, for the layer
    /// propagation term: a layered mini-GOP, else the QP cadence's cycle
    /// where the cadence is on.
    pub(super) fn propagation_period(&self, position: LayerPosition) -> Period {
        if !position.is_flat() {
            Period::Layered
        } else if self.layer.cadence.is_flat() {
            Period::None
        } else {
            Period::Cadence
        }
    }

    /// The layer propagation term's view of fixed-QP frame `index`
    /// (`block_terms/propagation.rs`; a controller plans its own): its layer
    /// and the room above it, the fixed-QP ladder's top-layer offset on a
    /// layered frame; on a flat one 0 for a cadence base frame (1 otherwise)
    /// and no span. At a fixed quantizer the flat form's offsets only
    /// coarsen blocks, with nothing to spend the saved bits on: fixed-QP A/B
    /// (draw fixedqp-2026-11-21, 24 clips) J +1.3 % AV2 Default, +1.0 % VP9
    /// Fast, +0.6 % HEVC Default, +0.5 % VVC Default, +0.2 % AV1 Fast,
    /// against CBR probe gains (docs/handoff/temporal-lambda.md).
    pub(super) fn propagation_role(&self, index: u64, references: &FrameReferences) -> (u8, f64) {
        let position = references.position;
        if !position.is_flat() {
            return (position.layer, self.layer.ladder.top_offset(position));
        }
        (u8::from(!self.is_high_quality(index, position)), 0.)
    }
}

pub(super) fn on_reuse_chain(key: bool, references: &FrameReferences) -> bool {
    key || references.position.layer == 0
}
