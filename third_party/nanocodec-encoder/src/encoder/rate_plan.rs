//! Frame decisions on rate: the frame plan (quantizer, λ scale and key
//! offsets, under rate control or fixed QP), the in-frame rate control's
//! weights, the identity-test and overflow re-code plans, and the realised
//! block offset rate control learns from.

use super::Encoder;
use super::FrameDecision;
use super::construct::{max_quantizer, min_quantizer};
use super::frame_schedule::cadence_motion_hint;
use crate::aq::BlockAq;
use crate::backend::{CodecBackend, FramePlan, FrameType};
use crate::in_frame_rate::{superblock_weights, watch_grid};
use crate::qp_cadence::{nearest_quantizer, step_ratio};
use crate::rate_control::api::RealisedLeaf;
use crate::rate_control::block_terms::price::effective_block_offset;
use crate::structure::FrameReferences;
use nc_analysis::FrameAnalysis;
use nc_analysis::MotionAnalysis;
use nc_analysis::preanalysis::PreAnalysis;

/// Static-block share from which a coded input counts as a duplicate of its
/// reference: almost no block changed (vlog 720p's duplicates read 1.0
/// inside a scene averaging 0.34; frame hold's luma screen refuses some of
/// them, and passes real gradual changes, whose static share stays low).
const DUPLICATE_STATIC_SHARE: f64 = 0.95;

impl<B: CodecBackend> Encoder<B> {
    /// The decided frame's quantizer and rate plan (a repeat frame's own
    /// plan), with the in-frame rate control's weights set.
    pub(super) fn plan_rate(
        &mut self,
        index: u64,
        decision: &FrameDecision,
        analysis: Option<&FrameAnalysis>,
    ) -> FramePlan {
        let FrameDecision {
            frame_type,
            key,
            references,
            ..
        } = *decision;
        let motion = analysis.and_then(|a| a.motion());
        // A duplicate inside motion (a source duplicating frames of a moving
        // scene, vlog 720p) refines nothing its successors inherit: in a still
        // scene its boost still refines what they inherit (shooting053), so
        // the recent stillness separates the two. It passes on a base place
        // only (elsewhere there is no boost to move), and a place passed on
        // once is taken by the next frame whatever it is: a real change that
        // passes the luma screen frame after frame (a gradual brightness
        // change) otherwise deferred every boost (review 2026-12-05, round
        // 9: 74 frames without one). Never on a key: the key restarts the
        // cadence itself.
        let deferred_last = std::mem::take(&mut self.deferred_last);
        self.input_repeats = !self.repeating
            && !key
            && !deferred_last
            // Scene: did almost no block change against the reference?
            && analysis
                .and_then(|a| a.pre().scene().static_share())
                .is_some_and(|share| f64::from(share) >= DUPLICATE_STATIC_SHARE)
            && references.position.is_flat()
            // The encoder's own running stillness and cadence places, which
            // `passes_cadence_place` shifts.
            && self.plugged_in_motion()
            && !self.layer.cadence.is_flat()
            && self.is_high_quality(index, references.position);
        self.deferred_last = self.input_repeats || (self.repeating && deferred_last);
        // A repeat frame passes its place on only where it falls on a base place
        // (a boost there would buy nothing); elsewhere it takes its place, so
        // the base places stay where the cadence put them (ho_vcd2_fac675, AV1
        // Faster, 177 kbit/s: one repeat on a leaf place shifted every later
        // base by a frame, off the frames the source refreshes, PSNR-YUV -0.41
        // dB at equal bytes).
        let at_base =
            references.position.is_flat() && self.is_high_quality(index, references.position);
        self.passes_cadence_place = self.input_repeats || (self.repeating && at_base);
        // After the test: the controller counts a frame when it plans it.
        if !key && !self.repeating {
            self.plugged_observe_stillness(analysis);
        }
        self.block_offsets.clear();
        self.in_frame_offsets.clear();
        let plan = if self.repeating {
            self.repeat_plan(index, references)
        } else {
            self.frame_plan(
                index,
                frame_type,
                references,
                analysis.map(FrameAnalysis::pre),
                motion,
            )
        };
        self.frame_quantizer = plan.quantizer;
        self.set_in_frame_weights(analysis.map(FrameAnalysis::pre), key, plan.quantizer);
        plan
    }

    /// The plan of frame `index`: the controller's quantizer, or the fixed
    /// quantizer with its key, ladder and cadence offsets.
    pub(super) fn frame_plan(
        &mut self,
        index: u64,
        frame_type: FrameType,
        references: FrameReferences,
        pre: Option<&PreAnalysis>,
        motion: Option<&MotionAnalysis>,
    ) -> FramePlan {
        // Scene: how does the picture move (the QP cadence's motion gate)?
        let cadence_motion = motion.zip(pre).and_then(|(motion, pre)| {
            let scene = motion.scene(pre);
            cadence_motion_hint(scene, references.reference.distance, self.layer.width)
        });
        if index == 0 {
            self.layer.last_camera_motion = 0.;
        } else if let Some(m) = cadence_motion {
            self.layer.last_camera_motion = m.camera_motion;
        }
        let quantizer = if let Some(quantizer) = self.plugged_quantizer() {
            let forced = self.forced_quantizer.take();
            self.plugged_force(forced).unwrap_or(quantizer)
        } else if self.config.quantizer < self.quantizer_bounds().0 {
            // A quantizer below the lossy range (qindex 0: lossless in VP9
            // and AV2) is never offset.
            self.config.quantizer
        } else if frame_type == FrameType::Key {
            // Keys keep the configured (T0) quantizer, coarser under camera
            // motion (`MovingCamera`) and finer by the key interval term;
            // backends apply their own key boost relative to it.
            let offset = self.moving_camera.key_offset() - self.fixed_qp_key_finer();
            if offset == 0. {
                self.config.quantizer
            } else {
                let step =
                    self.quantizer_steps[self.config.quantizer as usize] * step_ratio(offset);
                nearest_quantizer(&self.quantizer_steps, self.quantizer_bounds(), step)
            }
        } else if !references.position.is_flat() {
            let step = self.quantizer_steps[self.config.quantizer as usize]
                * step_ratio(self.layer.ladder.offset(references.position));
            nearest_quantizer(&self.quantizer_steps, self.quantizer_bounds(), step)
        } else if self.cadence_fixed_qp && !self.layer.cadence.is_flat() {
            let strength = self.layer.cadence.strength(
                // Scene: how much of the picture is static?
                pre.and_then(|p| p.scene().static_share())
                    .map_or(0., f64::from),
                cadence_motion,
            );
            let step = self.quantizer_steps[self.config.quantizer as usize]
                * step_ratio(
                    self.layer
                        .cadence
                        .offset(index.saturating_sub(self.layer.cadence_origin), strength),
                );
            nearest_quantizer(&self.quantizer_steps, self.quantizer_bounds(), step)
        } else {
            self.config.quantizer
        };
        let (quantizer, lambda_scale) = self.coded_quantizer(quantizer);
        FramePlan {
            index,
            frame_type,
            quantizer,
            references,
            lambda_scale,
            block_qp: self.random.is_some()
                || self.active_aq().is_some()
                || self.in_frame_at_risk(frame_type == FrameType::Key, quantizer),
        }
    }

    /// Whether in-frame rate control may steer a frame (`key` or inter)
    /// planned at `quantizer`: its block-QP syntax is then coded
    /// (`FramePlan::block_qp`), and only then, as AV1 pays a `delta_q`
    /// symbol per superblock for it.
    pub(super) fn in_frame_at_risk(&self, key: bool, quantizer: u32) -> bool {
        // At the codec's largest quantizer no offset can make the frame
        // smaller, and the syntax costs bits on every frame: VP9's
        // segmentation map, 48 bits a picture, overran a strict buffer
        // through a 1 s rate dip coded wholly at qindex 255 (`rc_stability`
        // `videos283` VP9 medium L1T2 124k-dip15for1s: 15,680 bits in the
        // 1 s window, 14,984 without the syntax, against 15,000).
        if quantizer >= max_quantizer(self.config.codec) {
            return false;
        }
        let step = self.quantizer_steps[quantizer as usize];
        let (Some(control), Some(bounds)) = (self.in_frame.as_ref(), self.in_frame_bounds(step))
        else {
            return false;
        };
        let sb_log2 = self.backend.superblock_log2();
        let (columns, rows) = watch_grid(self.layer.coded_width, self.layer.coded_height, sb_log2);
        control.steers_watched(key, (bounds.predicted, bounds.room), step, columns * rows)
    }

    /// The coded quantizer and [`FramePlan::lambda_scale`] of a planned
    /// quantizer: one past the codec's largest is coded at the largest,
    /// with λ grown by the squared step ratio.
    pub(super) fn coded_quantizer(&self, planned: u32) -> (u32, f32) {
        let coded = planned.min(max_quantizer(self.config.codec));
        let step_ratio = self.rate_steps[planned as usize] / self.rate_steps[coded as usize];
        (coded, (step_ratio * step_ratio) as f32)
    }

    /// The codec's lossy quantizer range.
    pub(super) fn quantizer_bounds(&self) -> (u32, u32) {
        (
            min_quantizer(self.config.codec),
            max_quantizer(self.config.codec),
        )
    }

    /// The sample-unit step of native `quantizer`.
    pub(super) fn sample_step(&self, quantizer: u32) -> f64 {
        let quantizer = (quantizer as usize).min(self.quantizer_steps.len() - 1);
        self.quantizer_steps[quantizer] * self.backend.rate_model().sample_step_scale
    }

    /// QP units finer a fixed-QP key is planned by the key interval
    /// (`rate.fixed_qp_key_ln_interval`; none with an explicit key QP
    /// offset, which holds as given).
    pub(super) fn fixed_qp_key_finer(&self) -> f64 {
        if self.config.key_qp_offset.is_some() {
            return 0.;
        }
        crate::key_interval::finer_qp(0., self.fixed_qp_key_per_ln, self.key_ln_interval())
    }

    /// Block AQ, when the frame being coded has any non-zero offset: a
    /// frame whose offsets are all zero (most frames with only the reuse
    /// term on) codes, budgets and ranks exactly as without block AQ, and
    /// skips the per-block offset work (`pan_jaad_0117` H.264: 4% of the
    /// instructions).
    pub(super) fn active_aq(&self) -> Option<&BlockAq> {
        self.layer
            .aq
            .as_ref()
            .filter(|aq| aq.active() && !self.coding_flat())
    }

    /// The run-up to a scheduled key (`rate.prekey_quiet`) in frames, when
    /// the layer propagation term reads it (0 otherwise).
    pub(super) fn prekey_window(&self) -> f64 {
        if !self.layer.aq.as_ref().is_some_and(BlockAq::propagates) {
            return 0.;
        }
        self.layer.prekey_quiet * self.nominal_fps()
    }

    /// Under `debug.recode_identity`, the plan of a throw-away first coding
    /// of the frame: at the other end of the quantizer range, so every
    /// choice it makes and state it touches differs from the real coding,
    /// and any of it leaking into the re-code (state not restored from the
    /// committed copy) changes the stream.
    pub(super) fn identity_trial(&self, plan: FramePlan) -> Option<FramePlan> {
        if !self.recode_identity || !B::RECODE || self.random.is_some() {
            return None;
        }
        let (lowest, highest) = self.quantizer_bounds();
        let quantizer = if plan.quantizer < highest {
            highest
        } else {
            lowest
        };
        Some(FramePlan { quantizer, ..plan })
    }

    /// The plan to code the current frame at once more, after `codings`
    /// codings, if any: the real `plan` after an `identity_trial`, or a
    /// coarser one when the controller finds that its `bits` (projected, for
    /// a stopped coding) would overflow the buffer (its `Retry`).
    /// Only backends that honour the recode contract are re-coded, and
    /// never under random decisions (whose generator has moved on).
    pub(super) fn recode_plan(
        &mut self,
        plan: FramePlan,
        bits: u64,
        codings: u32,
    ) -> Option<FramePlan> {
        if !B::RECODE || self.random.is_some() {
            return None;
        }
        if (self.recode_identity || self.replay_identity) && codings == 1 {
            return Some(plan);
        }
        let quantizer = self.plugged_retry(bits, codings)?;
        self.note_plugged_recode(self.quantizer_steps[self.frame_quantizer as usize], bits);
        let (quantizer, lambda_scale) = self.coded_quantizer(quantizer);
        Some(FramePlan {
            quantizer,
            lambda_scale,
            block_qp: self.retry_block_qp(plan.block_qp, quantizer),
            ..plan
        })
    }

    /// Whether the re-code at native `quantizer` of a coding planned with
    /// block-QP syntax `planned` codes that syntax: where its blocks may still
    /// take offsets. The map's offsets keep it (`active_aq`, off on the flat
    /// strict re-code, whose leaves all take the frame's step); steering's
    /// alone keep it only below the codec's largest quantizer and never on
    /// the flat re-code, as `in_frame_at_risk` decides for a first coding
    /// (AV1 codes `delta_q_present` from it and spends bits on zero deltas).
    fn retry_block_qp(&self, planned: bool, quantizer: u32) -> bool {
        let steerable =
            planned && !self.coding_flat() && quantizer < max_quantizer(self.config.codec);
        self.active_aq().is_some() || steerable
    }

    /// The block-quantizer offset the frame realised, in QP units, under rate
    /// control: block AQ's offsets weighted at the default exponent
    /// (`rate_control::RATE_EXPONENT`; the controller's size model is its own), or the
    /// in-frame steering's by area (`None` without rate control or offsets).
    /// The encoder's own reader of it (the reference inheritance,
    /// `inheritance.rs`) measures the quantizer the blocks were coded at
    /// (before, it read the frame's quantizer alone there, and the inherited
    /// depth followed the offsets: 36 AV1/AV2/VVC streams, 13 differed from
    /// the first base picture with a realised map on; with it, 36 identical).
    pub(super) fn realised_block_offset(&self) -> Option<f64> {
        if self.plugged.is_none() || self.repeating {
            return None;
        }
        if let Some(aq) = self.active_aq() {
            let offsets = self.block_offsets.iter().map(realised_qp_offset);
            Some(effective_block_offset(aq.total_weight(), offsets))
        } else if !self.in_frame_offsets.is_empty() {
            // Steered without block AQ: the offsets are weighted by area.
            let area = (self.layer.coded_width * self.layer.coded_height) as f64;
            let offsets = self.in_frame_offsets.iter().copied();
            Some(effective_block_offset(area, offsets))
        } else {
            None
        }
    }

    /// Give in-frame rate control (`in_frame_rate.rs`) the superblock
    /// complexities of the frame about to be coded at `quantizer`, from its
    /// analysis `pre` (a `key` reads its spatial detail), when it watches
    /// the frame; a frame it does not watch is spared the pass over its
    /// cells.
    pub(super) fn set_in_frame_weights(
        &mut self,
        pre: Option<&PreAnalysis>,
        key: bool,
        quantizer: u32,
    ) {
        let step = self.quantizer_steps[quantizer as usize];
        let (Some(control), Some(bounds)) = (self.in_frame.as_ref(), self.in_frame_bounds(step))
        else {
            return;
        };
        let watched = control.watches(key, (bounds.predicted, bounds.room), step);
        // Under a plugged controller the planner weighs steered leaves for
        // it even without its map (`plugged_steering.rs`).
        let plugged = self.plugged.is_some();
        let sb_log2 = self.backend.superblock_log2();
        let grid = watch_grid(self.layer.coded_width, self.layer.coded_height, sb_log2);
        if let Some(control) = self.in_frame.as_mut() {
            if watched {
                control.set_frame_weights(superblock_weights(pre, grid, sb_log2, key));
                // Steering may offset leaves outside block AQ's planned
                // squares, and their realised offsets read those cells'
                // weights (`note_leaf_offset`): only a watched frame steers.
                if let (Some(aq), Some(pre)) = (
                    self.layer.aq.as_mut().filter(|aq| aq.active() || plugged),
                    pre,
                ) {
                    aq.complete_weights(pre, true);
                }
            } else {
                control.clear_frame_weights();
            }
        }
        self.note_plugged_steering_weights(watched && pre.is_some());
    }
}

/// A realised leaf as the legacy model reads it: `(weight, offset in QP
/// units)`, the offset converted once as the block walk recorded it (by
/// the expression it has always used, so the model's arithmetic is
/// unchanged).
pub(super) fn realised_qp_offset(leaf: &RealisedLeaf) -> (f64, f64) {
    (leaf.weight, leaf.qp_offset)
}

#[cfg(test)]
mod tests {
    use super::super::engine_trial::tests::encoder;

    /// A re-code planned with block-QP syntax for steering alone (no map
    /// offsets) keeps it below the codec's largest quantizer and codes none
    /// at it, where no offset can make the picture smaller (the first
    /// coding's rule, `in_frame_at_risk`); one planned without it gains
    /// none.
    #[test]
    fn a_steering_only_retry_at_the_largest_quantizer_codes_no_block_qp_syntax() {
        let encoder = encoder();
        let (_, largest) = encoder.quantizer_bounds();
        assert!(encoder.active_aq().is_none(), "no map offsets");
        assert!(encoder.retry_block_qp(true, largest - 1));
        assert!(!encoder.retry_block_qp(true, largest));
        assert!(!encoder.retry_block_qp(false, largest - 1));
    }
}
