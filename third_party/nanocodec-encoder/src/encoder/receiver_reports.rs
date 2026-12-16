//! Receiver feedback the caller passes on: acknowledged and lost frames
//! (per spatial layer on a scalable stream), which steer long-term
//! references and repairs (`feedback.rs`, `ltr.rs`), and reach rate
//! control as a [`ReceiverReport`] (`rate_control/api/receiver_report.rs`).

use super::Encoder;
use crate::backend::CodecBackend;
use crate::rate_control::api::{KeyRequest, RateControl, ReceiverReport};

impl<B: CodecBackend> Encoder<B> {
    /// The receiver decoded frame `index` (`FrameMetadata::index`): with a
    /// long-term reference (`ltr.interval`), a marked frame becomes the
    /// one recovery can predict from. Ignored otherwise.
    pub fn acknowledge(&mut self, index: u64) {
        // A single-layer frame's index is its picture id (`picture_ids`); a
        // spatial unit's pictures each have their own.
        self.report_unit_to_plugged(index, None, |picture| ReceiverReport::Acknowledged {
            picture,
        });
        if let Some(ltr) = self.ltr.as_mut() {
            ltr.acknowledge(index);
        }
    }

    /// The receiver decoded spatial layer `spatial_id` (`0` = base, `1` =
    /// enhancement) of temporal unit `tu_index` (`FrameMetadata::index`).
    /// On single-layer streams (`spatial_id == 0`), delegates to
    /// [`Self::acknowledge`].
    /// On a spatial stream, a plugged controller hears of that picture.
    pub fn acknowledge_layer(&mut self, tu_index: u64, spatial_id: u8) {
        if self.spatial.is_none() {
            if spatial_id == 0 {
                self.acknowledge(tu_index);
            }
            return;
        }
        self.report_unit_to_plugged(tu_index, Some(spatial_id), |picture| {
            ReceiverReport::Acknowledged { picture }
        });
    }

    /// The receiver is missing frame `index` (`FrameMetadata::index`): the
    /// next frame predicts from the acknowledged long-term reference, or is a
    /// key frame when there is none (or LTR is off). On a spatial stream,
    /// reporting a whole temporal unit lost checks both `S0` and `S1` at
    /// `tu_index = index` (use [`Self::report_layer_loss`] when only one
    /// spatial layer was lost). A lost top-layer frame, which no frame
    /// references, needs nothing, nor does a frame older than the last key
    /// or recovery frame: that frame already repairs it. Receivers repeat
    /// reports while their picture stays frozen (the report itself may be
    /// lost), so without this every repeat that arrives while the repair is
    /// in flight would cost another key frame.
    pub fn report_loss(&mut self, index: u64) {
        if let Some(num_layers) = self.spatial.as_ref().map(|s| s.config.layers) {
            for sid in 0..num_layers {
                self.report_layer_loss(index, sid);
            }
            return;
        }
        self.report_to_plugged(ReceiverReport::Lost { picture: index });
        // A lost top-layer picture of a context chain spoils the contexts
        // the chain passes on: it restarts (`context_chain.rs`).
        if let Some(chain) = self.layer.context_chain.as_mut() {
            chain.report_loss(index);
        }
        if !self.feedback.needs_repair(index) {
            return;
        }
        match self.ltr.as_mut() {
            Some(ltr) => ltr.report_loss(index),
            None => self.force_key(KeyRequest::LossRepair),
        }
    }

    /// Code the next input as a key, for `request`: the controller hears
    /// the cause.
    pub(super) fn force_key(&mut self, request: KeyRequest) {
        self.force_keyframe = true;
        self.report_to_plugged(ReceiverReport::KeyRequested(request));
    }

    /// Pass `report` to the plugged controller, if one is in force.
    pub(super) fn report_to_plugged(&mut self, report: ReceiverReport) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.control.receiver_report(report);
        }
    }

    /// The receiver is missing spatial layer `spatial_id` (`0..layers`) of
    /// temporal unit `tu_index` (`FrameMetadata::index`):
    ///
    /// - Losing a referenced `S0` picture (`spatial_id == 0`) forces a full
    ///   key temporal unit.
    /// - Losing a referenced `S1` or `S2` picture while lower layers are intact
    ///   schedules an enhancement-only repair on the next temporal unit (`S0`
    ///   and any intact lower layer code as ordinary inter frames). In full
    ///   SVC it repairs that layer and every layer above it from the layer
    ///   immediately below; in K-SVC and independent layers it repairs that
    ///   layer alone, intra-only, unless the loss was in the key unit, which
    ///   the layers above predicted from.
    /// - Losing a non-reference picture (top temporal layer) or a picture
    ///   older than the layer's last repair needs no action.
    ///
    /// A plugged controller hears of the lost picture by its own id.
    pub fn report_layer_loss(&mut self, tu_index: u64, spatial_id: u8) {
        if self.spatial.is_none() {
            if spatial_id == 0 {
                self.report_loss(tu_index);
            }
            return;
        }
        self.report_unit_to_plugged(tu_index, Some(spatial_id), |picture| ReceiverReport::Lost {
            picture,
        });
        let Some(spatial) = self.spatial.as_mut() else {
            return;
        };
        let num_layers = spatial.config.layers;
        if spatial_id >= num_layers {
            return;
        }
        let structure = &mut spatial.structure;
        let lost_layer_needs_repair = structure.needs_layer_repair(spatial_id, tu_index);
        if lost_layer_needs_repair {
            if spatial_id == 0 {
                self.force_key(KeyRequest::LossRepair);
                return;
            }
            structure.request_layer_repair(spatial_id);
        }
        // The layers above predicted from the lost picture only in a unit that
        // crosses layers: every unit in full SVC, the key unit alone in K-SVC.
        let lost_unit_is_key = tu_index == structure.last_key_tu();
        if !spatial.config.inter_layer.active_in_unit(lost_unit_is_key) {
            return;
        }
        for upper in (spatial_id + 1)..num_layers {
            if structure.needs_layer_repair(upper, tu_index) {
                structure.request_layer_repair(upper);
                // A full-SVC repair already cascades upward from `upper`.
                if !lost_layer_needs_repair || spatial.config.inter_layer.active_on_inter_unit() {
                    break;
                }
            }
        }
    }
}
