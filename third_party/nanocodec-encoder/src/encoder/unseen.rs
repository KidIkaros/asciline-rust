//! Frames nobody sees: a frame no slot keeps whose reconstruction the caller
//! does not read (`Encoder::set_reconstruction_read`). Its in-loop filters
//! are only signalled where the backend can, or run without the sample work
//! only the finished picture shows (`row_filter.rs`,
//! `CodecBackend::set_picture_use`), and skip runs defer their copies to
//! the intra readers (`skip_run.rs`).

use super::Encoder;
use crate::backend::{CodecBackend, FrameType, PictureUse};
use crate::resolution::ResolutionPolicy;

impl<B: CodecBackend> Encoder<B> {
    /// Whether anything in the engine reads the reconstruction of a
    /// `frame_type` frame no later frame references, while it is coded
    /// (partition trials measure the blocks they code) or once it is
    /// ([`Self::reads_finished_picture`]).
    pub(super) fn reads_frame_reconstruction(&self, frame_type: FrameType) -> bool {
        B::NODE_TRIALS || self.reads_finished_picture(frame_type)
    }

    /// Whether anything in the engine reads the finished (filtered) picture
    /// of a `frame_type` frame no later frame references: the adaptive
    /// resolution's evidence or the label dump. (Rate control and
    /// inheritance observe no such frame's distortion,
    /// [`Self::observes_frame_distortion`]; its reuse term, second-reference
    /// quality and analysis on the reconstruction read reference pictures
    /// only. Partition trials read blocks before any filter reaches them:
    /// filtering runs behind coding by the backend's lag, `row_filter.rs`.)
    pub(super) fn reads_finished_picture(&self, frame_type: FrameType) -> bool {
        self.repeating
            || self.labels.is_some()
            || (frame_type == FrameType::Inter
                && self
                    .resolution
                    .as_ref()
                    .is_some_and(ResolutionPolicy::wants_evidence))
    }

    /// Who reads the finished picture of a frame ([`PictureUse`]):
    /// `disposable` when no slot keeps it, `measured` when the engine reads
    /// it once coded ([`Self::reads_finished_picture`]).
    pub(super) fn picture_use(&self, disposable: bool, measured: bool) -> PictureUse {
        PictureUse {
            read: measured || !(disposable && self.unseen_frames()),
            feeds_later_frames: !disposable,
        }
    }

    /// Whether the luma distortion of the frame being coded feeds
    /// inheritance or rate control (the picture MSE its decision asks for).
    /// A disposable frame (no slot keeps it) feeds neither, whether or not
    /// the caller reads the reconstruction: the models learn from the frames
    /// later frames predict from, so a disposable frame's filters and
    /// reconstruction may be left out unread without moving the stream.
    /// Measuring it costs a whole-frame luma SSE (1 % of H.264 faster's
    /// instructions, jaad 720p, every frame).
    pub(super) fn observes_frame_distortion(&self) -> bool {
        !self.frame_disposable && (self.layer.inheritance.is_some() || self.plugged_mse_requested())
    }
}
