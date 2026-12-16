//! Scheduling spatial temporal units: when keys are due, and held and
//! dropped units.

use crate::backend::{CodecBackend, FrameType};
use crate::encoder::recon_analysis::slot_pictures;
use crate::encoder::staging::with_analysis_fetch;
use crate::encoder::{EncodedFrame, Encoder, FrameMetadata};
use crate::feedback::ReferencedFrames;
use crate::hold;
use crate::timeline::FrameTime;
use nc_analysis::NoTimer;
use nc_common::RawFrame;

impl<B: CodecBackend> Encoder<B> {
    /// Whether the staged temporal unit (dated `frame_time`) is a key unit:
    /// scheduled, requested, or every unit of an intra-only backend. A key
    /// unit is never held or dropped; the schedule records it when coded
    /// ([`Encoder::key_schedule_coded`]).
    pub(super) fn spatial_key_due(&self) -> bool {
        self.force_keyframe || !self.backend.supports_inter() || self.periodic_key()
    }

    pub(in crate::encoder) fn spatial_frames_to_next_key(&self, spatial_id: u8) -> Option<u64> {
        let spatial = self.spatial.as_ref()?;
        // Read once the unit is recorded (`key_schedule_coded`): no key
        // restarts the schedule after that.
        let rem_tus = self.key_horizon(false)?;
        if spatial_id == 1 && spatial.config.layers == 2 {
            let interval = u64::from(spatial.config.enhancement_interval.max(1));
            Some(rem_tus.div_ceil(interval).max(1))
        } else {
            Some(rem_tus)
        }
    }

    pub(super) fn spatial_hold_due(
        &mut self,
        tu_index: u64,
        scheduled_key: bool,
        full_src: RawFrame<'_>,
    ) -> bool {
        let enh_repair = self
            .spatial
            .as_ref()
            .is_some_and(|s| s.structure.enhancement_repair_pending());
        if self.hold.is_none() || scheduled_key || enh_repair || tu_index == 0 {
            return false;
        }
        let (top_sid, top_due, output_is_top) = {
            let spatial = self.spatial.as_ref().expect("spatial mode");
            let top = spatial.config.layers - 1;
            let due = spatial.structure.layer_due(top, false);
            (top, due, spatial.output_spatial_id == top)
        };
        if top_due && !output_is_top {
            return false;
        }
        let layer_id = if top_due { top_sid } else { 0 };
        let link = {
            let spatial = self.spatial.as_ref().expect("spatial mode");
            if top_due {
                spatial.structure.peek_layer_temporal(top_sid).link()
            } else {
                spatial.structure.peek_base(false).link()
            }
        };
        let inter_level = self
            .plugged_inter_level_of(layer_id)
            .unwrap_or(self.config.quantizer);
        let steps = {
            let layer = self
                .spatial
                .as_ref()
                .expect("spatial mode")
                .layer(&self.layer, layer_id);
            (
                self.sample_step(inter_level),
                self.sample_step(layer.last_quantizer),
            )
        };
        // The stream's buffer as a receiver of every layer sees it.
        let fullness = self.plugged_fullness_of(layer_id);
        let (Some(hold), Some(spatial)) = (self.hold.as_mut(), self.spatial.as_mut()) else {
            return false;
        };
        let layer = spatial.layer_mut(&mut self.layer, layer_id);
        let Some(analyzer) = layer.analyzer.as_mut() else {
            return false;
        };
        if analyzer.analysis().is_none() {
            return false;
        }
        // The top layer reads the caller's frame in place.
        let frame = layer
            .input
            .as_ref()
            .map_or(full_src, RawFrame::from_picture);
        let refs = slot_pictures(layer.references.as_ref());
        with_analysis_fetch(&self.dsp, &mut self.source_buffers, frame, |fetch| {
            analyzer.pre_analyze_source_against(fetch, link, &refs, &mut NoTimer);
        });
        // Only exact repeats: the unit shown is measured against no
        // reconstruction here (`hold.rs` "Near repeats").
        let mut probe = hold.luma_probe(steps, false);
        let luma = match (analyzer.next_pre(), analyzer.analysis()) {
            (Some(next), Some(last)) => probe.rows(next, Some(last.pre()), 0..next.rows()),
            _ => false,
        };
        // A held repeat may be coded as a refinement (`hold.rs`,
        // "Spare-budget refinement"), as for a single layer.
        hold::decide((hold, &self.dsp), frame, (probe, luma), None, fullness)
            == crate::rate_control::api::HoldVerdict::Held
    }

    /// Hold temporal unit `tu_index`, an input dated `time`.
    pub(super) fn hold_spatial_tu(&mut self, tu_index: u64, time: FrameTime) -> EncodedFrame {
        self.drain_plugged_queue();
        EncodedFrame {
            data: Vec::new(),
            metadata: FrameMetadata {
                index: tu_index,
                frame_type: FrameType::Inter,
                temporal_layer: 0,
                timestamp_us: time.timestamp_us,
                dropped: false,
                held: true,
                repeat: false,
                quantizer: 0,
                references: ReferencedFrames::NONE,
                rate_misprediction: None,
                context_saved: false,
            },
            layers: Vec::new(),
        }
    }

    /// Skip a whole temporal unit (all upper layers absent or dropped first).
    pub(super) fn drop_spatial_tu(&mut self, tu_index: u64, time: FrameTime) -> EncodedFrame {
        self.note_plugged_drop();
        let spatial = self.spatial.as_mut().expect("spatial mode");
        spatial.structure.clear_chosen_pattern();
        let layer = spatial.structure.drop_temporal_unit();
        self.next_index = spatial.structure.next_tu_index();
        EncodedFrame {
            data: Vec::new(),
            metadata: FrameMetadata {
                index: tu_index,
                frame_type: FrameType::Inter,
                temporal_layer: layer,
                timestamp_us: time.timestamp_us,
                dropped: true,
                held: false,
                repeat: false,
                quantizer: 0,
                references: ReferencedFrames::NONE,
                rate_misprediction: None,
                context_saved: false,
            },
            layers: Vec::new(),
        }
    }
}
