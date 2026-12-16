//! In-frame steering (`in_frame_rate.rs`) under any rate
//! controller: what the mechanism watches a coding against, and how the
//! leaves it steers are reported back to a plugged controller.
//!
//! Steering is the encoder's one mid-frame mechanism: it lands a picture
//! that would pass its re-code ceiling inside it without a re-code. Each
//! bound comes from the controller's `Decision::Code` and the encoder's own
//! state:
//! - the room, the bits past which the picture is coded again: the smaller
//!   of the decision's `max_bits` (a coding over it goes to the controller as
//!   a trial) and the encoder's hard room (`FrameParams::hard_room_bits`,
//!   which always re-codes); neither: nothing to steer toward;
//! - the predicted size of the first coding: the decision's
//!   `forecast_bits`, else its `target_bits` (none: not watched, as a
//!   coding predicted at zero);
//! - the predicted size of a re-code: the controller's forecast of it
//!   (`Retry::forecast_bits`; the default controller's is the size it aims
//!   the re-code at, `rate.recode_fill` of its room), else the discarded
//!   coding's bits scaled to the re-code's step under steering's own
//!   bits-versus-step slope (`rate.in_frame_exponent`);
//! - a quantizer `--qp-replay` forces is coded as given and never re-coded,
//!   so it has no room.
//!
//! Steering needs block-quantizer syntax, which a plugged controller's
//! stream has only when the controller declares
//! (`RateControl::returns_block_maps`, `Encoder::set_up_block_syntax`): for
//! one that declares no maps steering is off. A picture steering may act on
//! codes the block-quantizer syntax (`FramePlan::block_qp`, AV1's
//! `delta_q` on that frame), map or no map.
//!
//! What steering changes is in the realised offsets the kept coding reports
//! (`KeptStats::realised_offsets`, `Attempt::effective_step`): with the
//! controller's map, as part of its leaves; without one, its steered
//! leaves at the planner's cell weights (`CellView::bit_weight`), which a
//! watched picture completes for every cell. Each leaf also carries its
//! area, which `DefaultController` weighs steered leaves by on a picture
//! without block offsets. The encoder's own
//! reader (the reference inheritance, `Encoder::realised_block_offset`)
//! reads a picture steered without block offsets by area too.
//!
//! Under a strict single-layer buffer, `DefaultController` (`rate.controller`
//! 0) is steered toward the re-code room it reports, not the looser
//! `strict_room` the controller it replaced (deleted 2026-12-08) steered
//! toward: a picture-level difference of the bounds, not of the mechanism.

use super::Encoder;
use crate::aq::BlockAq;
use crate::backend::CodecBackend;
use crate::in_frame_rate::InFrameRate;
use crate::partition::Block;
use crate::qp_cadence::QP_UNITS_PER_OCTAVE;
use crate::rate_control::api::RealisedLeaf;

/// Steering's state of the picture a plugged controller is coding.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct PluggedSteering {
    /// Whether the block planner holds every cell's weight for the
    /// picture (a watched, analysed picture): steered leaves can then be
    /// reported at the planner's weights.
    leaf_weights: bool,
    /// The step and bits of the coding the next one re-codes, once the
    /// picture has been re-coded.
    recoded_from: Option<(f64, u64)>,
    /// The controller's forecast of that re-code (`Retry::forecast_bits`).
    recode_forecast: Option<f64>,
    /// The picture is being re-coded at the coarsest quantizer with every
    /// block at the frame's step: no map, no steering
    /// ([`Encoder::flat_strict_retry`]).
    pub(super) flat: bool,
}

impl PluggedSteering {
    /// The picture is coded again, as the controller asked with `forecast`
    /// (`None`: it gave none, or the encoder chose the step).
    pub(super) fn retried(&mut self, forecast: Option<f64>) {
        self.recode_forecast = forecast;
    }

    /// The forecast steering paces the next re-code against, if any.
    #[cfg(test)]
    pub(super) fn recode_forecast(&self) -> Option<f64> {
        self.recode_forecast
    }
}

/// What in-frame steering watches a coding against: its predicted bits and
/// the room before its re-code ceiling (infinite: none).
#[derive(Debug, Clone, Copy)]
pub(super) struct SteeringBounds {
    pub predicted: f64,
    pub room: f64,
}

impl<B: CodecBackend> Encoder<B> {
    /// The bounds of the coding at `step` (sample levels of the encoder's
    /// step table), or `None` where steering does not run: no rate control,
    /// or a controller without block-quantizer syntax.
    pub(super) fn in_frame_bounds(&self, step: f64) -> Option<SteeringBounds> {
        let plugged = self.plugged.as_ref()?;
        if !plugged.returns_maps || self.layer.aq.is_none() || plugged.steering.flat {
            return None;
        }
        let room = plugged.recode_room().filter(|_| plugged.forced.is_none());
        let steering = plugged.steering;
        let predicted = match (steering.recoded_from, steering.recode_forecast) {
            (Some(_), Some(forecast)) => forecast,
            (Some((from_step, bits)), None) => self.in_frame.as_ref().map_or(0., |control| {
                control.size_at_step(bits as f64, from_step, step)
            }),
            (None, _) => plugged.forecast_bits.or(plugged.target_bits).unwrap_or(0.),
        };
        Some(SteeringBounds {
            predicted,
            room: room.unwrap_or(f64::INFINITY),
        })
    }

    /// Whether in-frame steering moved any leaf of the coding just made to
    /// another quantizer (`Attempt::steered`). A coded repeat bypasses
    /// steering (`code_repeat_picture`), so it is never steered, whatever
    /// the picture before it was.
    pub(super) fn coding_steered(&self) -> bool {
        !self.repeating && self.in_frame.as_ref().is_some_and(InFrameRate::steered)
    }

    /// The picture is planned: whether its steered leaves can be weighed
    /// (`leaf_weights`, every cell's weight completed for a watched,
    /// analysed picture).
    pub(super) fn note_plugged_steering_weights(&mut self, leaf_weights: bool) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.steering.leaf_weights = leaf_weights;
        }
    }

    /// The coding at `step` that took `bits` is coded again: the re-code's
    /// predicted size is read from it.
    pub(super) fn note_plugged_recode(&mut self, step: f64, bits: u64) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.steering.recoded_from = Some((step, bits));
        }
    }

    /// The realised leaf of leaf `node`, steered to `step_ratio` of the base
    /// step on a picture without the controller's block offsets, for a
    /// plugged controller that weighs steered leaves (`None` for one that
    /// reads such leaves by area, and where the leaf cannot be weighed).
    pub(super) fn plugged_steered_leaf(
        &self,
        node: &Block,
        step_ratio: f64,
    ) -> Option<RealisedLeaf> {
        let weighed = self
            .plugged
            .as_ref()
            .is_some_and(|plugged| plugged.steering.leaf_weights);
        let aq = self.layer.aq.as_ref().filter(|_| weighed)?;
        Some(RealisedLeaf {
            weight: aq.block_weight(node),
            step_ratio,
            area: node.area() as u32,
            qp_offset: QP_UNITS_PER_OCTAVE * step_ratio.log2(),
        })
    }

    /// The block planner whose weights the kept coding's realised leaves
    /// are read against under a plugged controller: one planning the
    /// controller's map, or one whose weights the steered leaves were
    /// weighed on (`None`: every block at the base step).
    pub(super) fn plugged_realised_planner(&self) -> Option<&BlockAq> {
        let steered = self
            .plugged
            .as_ref()
            .is_some_and(|plugged| plugged.steering.leaf_weights && !self.block_offsets.is_empty());
        self.active_aq()
            .or_else(|| self.layer.aq.as_ref().filter(|_| steered))
    }
}
