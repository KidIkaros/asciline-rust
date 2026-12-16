//! Frames not coded normally: held frames (`hold.rs`), frames rate control
//! drops, and repeat frames coded as a copy of their reference.

use super::picture_coding::{reads_in_place, superblock_source};
use super::recon_analysis::slot_pictures;
use super::staging::analysed_size;
use super::{CodingPictures, EncodedFrame, Encoder, FrameInputs, FrameMetadata, FramePictures};
use crate::backend::{CodecBackend, FramePlan, FrameType};
use crate::feedback::ReferencedFrames;
use crate::hold;
use crate::ltr::LongTermReference;
use crate::mv::Mv;
use crate::partition::Block;
use crate::rate_control::api::{HoldTrace, HoldVerdict};
use crate::row_filter::FilterPass;
use crate::still_skip::AcceptedSkip;
use crate::structure::FrameReferences;
use crate::timeline::FrameTime;
use nc_analysis::NoTimer;
use nc_common::{FrameSource, InPlace, Picture, Source};

impl<B: CodecBackend> Encoder<B> {
    /// Whether the next input, `frame` read in place, is held (`hold.rs`). Never the first frame, a requested key frame or a loss
    /// recovery, which the receiver needs.
    pub(super) fn hold_due(&mut self, source: &mut FrameSource<'_>) -> bool {
        self.hold_trace = None;
        let waiting = self.force_keyframe
            || self
                .ltr
                .as_ref()
                .is_some_and(LongTermReference::recovery_pending);
        if self.hold.is_none() || waiting || self.next_index == 0 {
            return false;
        }
        // Read before hold is borrowed below.
        let plugged_fullness = self.plugged_fullness();
        let planned = self.structure.peek(self.next_index, false);
        let link = planned.link();
        let steps = (
            self.reuse_sample_step(),
            self.sample_step(self.layer.last_quantizer),
        );
        let mut analyzer = self.layer.analyzer.take();
        if let Some(a) = analyzer.as_mut() {
            // The search settings of the frame's expected role, so its
            // pre-analysis builds the half-resolution level only when its
            // search will read it (`Analyzer::pre_analyze_source_while`); the frame's
            // own analysis applies its final role.
            self.apply_search_role(a, self.next_index, &planned, false);
        }
        self.layer.analyzer = analyzer;
        let (Some(hold), Some(analyzer)) = (self.hold.as_mut(), self.layer.analyzer.as_mut())
        else {
            return false;
        };
        if analyzer.analysis().is_none() {
            return false;
        }
        // The frame's analysis reuses this pre-analysis if it is coded,
        // measuring on (its search behind it) from where the repeat test
        // stopped: at the first changed block, nearly always in the first
        // rows of a coded frame.
        let near_measured = analyzer.slot_holds_shown_source(link.reference.slot);
        let mut probe = hold.luma_probe(steps, near_measured);
        let tests_near = probe.tests_near();
        let refs = slot_pictures(self.layer.references.as_ref());
        let frame = source.frame();
        let fetch = &mut source.fetch(analysed_size(frame));
        let luma = analyzer.pre_analyze_source_while(
            fetch,
            (link, &refs),
            &mut NoTimer,
            |next, last, rows| probe.rows(next, last, rows),
        );
        let fullness = plugged_fullness;
        // The reconstruction shown is the slot's where it holds the picture
        // shown.
        let recon = refs[link.reference.slot].filter(|_| near_measured);
        let refined = !hold.may_repeat(steps);
        let verdict = match hold::decide((hold, &self.dsp), frame, (probe, luma), recon, fullness) {
            HoldVerdict::Held => HoldVerdict::Held,
            _ if refined => HoldVerdict::Refine,
            HoldVerdict::Changed if tests_near => HoldVerdict::NearExceededLuma,
            verdict => verdict,
        };
        self.hold_trace = Some(HoldTrace {
            verdict,
            level_step: steps.0,
            last_step: steps.1,
        });
        verdict == HoldVerdict::Held
    }

    /// Hold the last picture instead of coding a frame: only time passes,
    /// which rate control accounts as an interval without bits.
    /// `time` is the held input's.
    pub(super) fn hold_frame(&mut self, time: FrameTime) -> EncodedFrame {
        self.drain_plugged_queue();
        EncodedFrame {
            data: Vec::new(),
            metadata: FrameMetadata {
                index: self.next_index,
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

    /// Whether frame `index` may be dropped: an inter frame no later frame
    /// needs (not a key, periodic or requested, nor one the long-term
    /// reference or the layer pattern protects).
    pub(super) fn droppable(&self, index: u64) -> bool {
        self.backend.supports_inter()
            && !self.force_keyframe
            && !self.periodic_key()
            && !self.ltr.as_ref().is_some_and(|l| l.protects(index))
            && self.structure.next_is_droppable()
    }

    /// Skip frame `index`: nothing is coded and no reference, analysis or
    /// backend state changes. A flat chain's next frame takes the same
    /// index (frame numbers and POCs stay contiguous); in a layered
    /// structure the dropped top-layer frame keeps its place, so the
    /// pattern continues unchanged.
    pub(super) fn drop_frame(&mut self, index: u64, time: FrameTime) -> EncodedFrame {
        // A layered mini-GOP keeps the dropped frame's place; a flat chain
        // gives its index to the next frame.
        let layer = match self.structure.drop_next() {
            Some(layer) => {
                self.next_index += 1;
                layer
            }
            None => 0,
        };
        EncodedFrame {
            data: Vec::new(),
            metadata: FrameMetadata {
                index,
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

    /// The plan of repeat frame `index` (`hold.rs` "Repeat frames"): at the
    /// last coded frame's quantizer, which only its headers carry, without
    /// asking rate control for one (the controller is told of its bits
    /// after coding).
    pub(super) fn repeat_plan(&self, index: u64, references: FrameReferences) -> FramePlan {
        FramePlan {
            index,
            frame_type: FrameType::Inter,
            quantizer: self.frame_quantizer,
            references,
            lambda_scale: 1.,
            block_qp: false,
        }
    }

    /// Code repeat frame `plan` (`hold.rs` "Repeat frames"): every leaf at
    /// the largest size the picture allows, each the backend's skip at the
    /// zero vector ([`CodecBackend::arm_skip`]); a leaf the backend declines
    /// is decided as usual. Never stopped or re-coded.
    pub(super) fn code_repeat_picture(
        &mut self,
        plan: &FramePlan,
        pictures: CodingPictures<'_, '_>,
        inter: Option<&FrameInputs<'_>>,
    ) -> Vec<u8> {
        let CodingPictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        self.replay.begin_coding((false, false), 0);
        self.begin_coding(plan, false);
        let sb_log2 = self.backend.superblock_log2();
        let sb = 1usize << sb_log2;
        // The engine measures nothing of a held frame's picture.
        let picture = self.picture_use(plan.references.is_disposable(), false);
        let mut filter = FilterPass::new(
            &mut self.backend,
            plan,
            self.layer.coded_height,
            (picture, None),
        );
        let reach = self.superblock_reach();
        // As `code_picture`: the input read in place taken once, only the
        // superblocks reaching past it fetched.
        let in_place = source.in_place();
        let every_fetch = in_place.filter(InPlace::is_every_fetch);
        for y in (0..self.layer.coded_height).step_by(sb) {
            for x in (0..self.layer.coded_width).step_by(sb) {
                self.backend.begin_superblock(x, y);
                let node = Block::square(x, y, sb_log2);
                let fetched;
                let read_in_place = every_fetch.as_ref().or_else(|| {
                    in_place
                        .as_ref()
                        .filter(|p| reads_in_place(p, &node, reach))
                });
                let superblock = if let Some(in_place) = read_in_place {
                    in_place.source()
                } else {
                    fetched = superblock_source(&mut *source, &node, reach);
                    &fetched
                };
                let pictures = FramePictures {
                    source: superblock,
                    reference,
                    secondary,
                    recon: &mut *recon,
                };
                self.code_node(node, None, pictures, inter);
            }
            filter.row_coded((&mut self.backend, &self.dsp), (source, recon), y);
        }
        self.coded_luma_mse = filter.finish((&mut self.backend, &self.dsp), source, recon);
        self.backend.end_frame()
    }

    /// Code leaf `node` of a repeat frame as the backend's skip at the zero
    /// vector, a copy of its reference, unless the backend declines
    /// ([`CodecBackend::arm_skip`]).
    pub(super) fn code_repeat_leaf(
        &mut self,
        node: &Block,
        (source, reference): (&Source<'_>, &Picture),
        recon: &mut Picture,
    ) -> bool {
        let accepted = self
            .offer_static_skip(node, reference, recon, AcceptedSkip::default())
            .is_some();
        if accepted {
            self.code_static_skip(node, Mv::ZERO, (source, reference), recon);
        }
        accepted
    }
}
