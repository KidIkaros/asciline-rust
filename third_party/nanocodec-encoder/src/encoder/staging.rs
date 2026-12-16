//! Input and staging: the public `encode*` entry points (the caller's
//! frame is read in place; one coded smaller than the stream is resampled
//! from where it lies into the layer's own picture), the look-ahead frame,
//! and the cropped reconstruction of a codec that codes a larger picture
//! than it shows.

use super::FrameStart;
use super::{EncodedFrame, Encoder};
use crate::backend::CodecBackend;
use crate::config::EncoderConfig;
use crate::hold::FrameHold;
use crate::startup_lookahead::startup_scene_profile;
use nc_analysis::Analyzer;
use nc_analysis::motion::SB as ANALYSIS_BLOCK;
use nc_common::{
    FrameSource, Picture, PlaneIndex, PlaneView, PlaneViewMut, RawFrame, SourceBuffers,
    SourceFetch, SourcePadding,
};
use nc_dsp::Dsp;
use std::cell::{OnceCell, RefCell};

impl<B: CodecBackend> Encoder<B> {
    /// Start the staged frame: its time, and its index unless it is not
    /// coded. A frame held (`hold.rs`, unless it is coded as a repeat) is
    /// finished here, returned as the error (boxed: a frame not coded is
    /// the rare path, and the result stays small). The input is dated first,
    /// once: the key schedule counts it whether or not it is coded, and an
    /// input at a key deadline is never held: it is coded as the key even if it
    /// repeats the picture shown, as a repeat-coding stream
    /// (`hold.code_skip`) codes it, so a key's interval is bounded however
    /// still the scene.
    pub(super) fn begin_frame(
        &mut self,
        source: &mut FrameSource<'_>,
        timestamp_us: Option<i64>,
    ) -> Result<FrameStart, Box<EncodedFrame>> {
        let time = self.timeline.next(timestamp_us);
        self.frame_time = time;
        // The controller hears of the input before its hold decision.
        self.plugged_advance(time.interval);
        let held = self.hold_due(source);
        let omitted = held && !self.hold.as_ref().is_some_and(FrameHold::emits_repeats);
        if omitted && !self.periodic_key() {
            return Err(Box::new(self.hold_frame(time)));
        }
        self.switched_recon = None;
        let index = self.next_index;
        self.drain_plugged_queue();
        self.next_index += 1;
        Ok(FrameStart { index, time, held })
    }

    /// The startup look-ahead: the first frame, which `analyzer` has just
    /// analysed, and the levels of the second frame, handed over before it,
    /// profile the opening scene for the moving-camera structure.
    pub(super) fn observe_startup_scene(&mut self, analyzer: Option<&mut Analyzer>) {
        let (Some(mut next), Some(analyzer)) = (self.lookahead.take(), analyzer) else {
            return;
        };
        if let Some((peak, still)) = startup_scene_profile(&self.config, analyzer, &mut next) {
            self.moving_camera.observe_startup(peak, f64::from(still));
        }
    }

    /// Encode one frame, timed one nominal frame after the previous one.
    /// `source` must match the configured dimensions; it is read in place,
    /// as [`Encoder::encode_raw`] reads a camera frame.
    pub fn encode(&mut self, source: &Picture) -> EncodedFrame {
        self.encode_picture(source, None)
    }

    /// [`Encoder::encode`] for a frame captured at `timestamp_us`
    /// (microseconds, any origin). Rate control budgets the frame for the
    /// time since the previous frame, so variable-rate input and dropped
    /// camera frames keep the bitrate in time.
    pub fn encode_at(&mut self, source: &Picture, timestamp_us: i64) -> EncodedFrame {
        self.encode_picture(source, Some(timestamp_us))
    }

    pub(super) fn encode_picture(
        &mut self,
        source: &Picture,
        timestamp_us: Option<i64>,
    ) -> EncodedFrame {
        assert_eq!(
            (source.width(), source.height()),
            (self.config.width, self.config.height),
            "source picture does not match the encoder configuration"
        );
        self.encode_frame(RawFrame::from_picture(source), timestamp_us)
    }

    /// Encode a borrowed camera frame (I420, YV12 or NV12, any strides; see
    /// [`RawFrame`]). It is read in place for the duration of the call and
    /// nothing of it is kept; a stream coded at another size and the lower
    /// spatial layers resample it, from where it lies, into their own
    /// smaller pictures.
    ///
    /// # Errors
    ///
    /// [`nc_common::Error::InvalidDimensions`] if the frame's planes do not
    /// have the configured size; nothing is encoded then.
    pub fn encode_raw(&mut self, frame: &RawFrame<'_>) -> Result<EncodedFrame, nc_common::Error> {
        self.encode_raw_timed(frame, None)
    }

    /// [`Encoder::encode_raw`] for a frame captured at `timestamp_us` (see
    /// [`Encoder::encode_at`]).
    ///
    /// # Errors
    ///
    /// As [`Encoder::encode_raw`].
    pub fn encode_raw_at(
        &mut self,
        frame: &RawFrame<'_>,
        timestamp_us: i64,
    ) -> Result<EncodedFrame, nc_common::Error> {
        self.encode_raw_timed(frame, Some(timestamp_us))
    }

    pub(super) fn encode_raw_timed(
        &mut self,
        frame: &RawFrame<'_>,
        timestamp_us: Option<i64>,
    ) -> Result<EncodedFrame, nc_common::Error> {
        frame.check(self.config.width, self.config.height)?;
        Ok(self.encode_frame(*frame, timestamp_us))
    }

    /// Before the first frame: hand over the second source frame, which the
    /// caller still encodes in turn. A fixed-QP stream offsets its first key
    /// for the camera motion between the two (`rate.fixed_qp_moving_key`);
    /// ignored when that is off, under rate control, or after the first
    /// frame. The caller waits one frame
    /// longer before the first. The frame is read in place during this
    /// call and only its 2x2-mean levels are kept (at the size the frames
    /// are analysed at: a stream coded smaller resamples it into the
    /// layer's own picture first, which the first frame then overwrites).
    ///
    /// # Errors
    ///
    /// [`nc_common::Error::InvalidDimensions`] if the frame's planes do not
    /// have the configured size.
    pub fn look_ahead(&mut self, next: &RawFrame<'_>) -> Result<(), nc_common::Error> {
        next.check(self.config.width, self.config.height)?;
        if !self.wants_look_ahead() {
            return Ok(());
        }
        if self.scaler.is_some() {
            self.scale_source(*next);
        }
        // The frame as the (base) layer analyses it.
        let luma = match self.layer.input.as_ref() {
            Some(resampled) => resampled.plane(PlaneIndex::Y).view(),
            None => next.luma(),
        };
        self.lookahead.hold(&self.dsp, &luma);
        Ok(())
    }

    /// Whether [`Encoder::look_ahead`] would be used: before the first
    /// frame of a single-layer fixed-QP stream with
    /// `rate.fixed_qp_moving_key`, unless `rate.startup_lookahead` is 0. A
    /// capture loop holds the first frame back only then. Rate control
    /// reads no look-ahead (owner, 2026-12-07: the reference encoders run
    /// none, and the benchmark already ran ours without it), so a
    /// rate-controlled stream's moving-camera state starts from its first
    /// inter frame, as it did under the benchmark's conditions.
    #[must_use]
    pub fn wants_look_ahead(&self) -> bool {
        self.lookahead.is_on()
            && self.next_index == 0
            && self.spatial.is_none()
            && self.plugged.is_none()
            && self.moving_camera.enabled()
    }

    /// Resample the caller's stream-size `frame`, read where it lies, into
    /// the layer's own picture at the coded size.
    pub(super) fn scale_source(&mut self, frame: RawFrame<'_>) {
        let scaler = self.scaler.as_mut().expect("only with a source scaler");
        let target = self
            .layer
            .input
            .as_mut()
            .expect("a scaled layer owns its source picture");
        let dsp = self.dsp;
        with_frame_fetch(&dsp, &mut self.source_buffers, frame, |fetch| {
            scaler.scale(&dsp, fetch, target);
        });
    }
}

/// The cropped reconstruction of a codec that codes a padded picture (its
/// source is padded by the fetch, `SourceFetch`).
#[derive(Debug)]
pub(crate) struct Padding {
    visible_recon: OnceCell<Picture>,
    spare_recon: RefCell<Option<Picture>>,
}

impl Padding {
    /// Bitstream-only callers never need the cropped copy. A caller asking
    /// for reconstruction gets the same picture until the next coded frame.
    pub(super) fn reconstruction(&self, dsp: &Dsp, coded: &Picture) -> &Picture {
        self.visible_recon.get_or_init(|| {
            let mut visible = self
                .spare_recon
                .take()
                .expect("the crop buffer is available");
            copy_visible(dsp, coded, &mut visible);
            visible
        })
    }

    /// Heap bytes of the cropped reconstruction (one picture, lent or
    /// spare).
    pub(super) fn allocated_bytes(&self) -> usize {
        let lent = self.visible_recon.get();
        let spare = self.spare_recon.borrow();
        lent.into_iter()
            .chain(spare.as_ref())
            .map(Picture::allocated_bytes)
            .sum()
    }

    pub(super) fn reconstructed(&mut self) {
        if let Some(visible) = self.visible_recon.take() {
            *self.spare_recon.get_mut() = Some(visible);
        }
    }
}

/// Run `read` on the fetch of `frame` at the analysis size (whole
/// superblocks; the overhang past the frame is padded by the fetch into
/// `buffers`): how every analysis pass reads its input, in place.
pub(crate) fn with_analysis_fetch<T>(
    dsp: &Dsp,
    buffers: &mut SourceBuffers,
    frame: RawFrame<'_>,
    read: impl FnOnce(&mut SourceFetch<'_>) -> T,
) -> T {
    with_fetch(dsp, buffers, frame, analysed_size(frame), read)
}

/// The size the analysis reads `frame` at: whole analysis blocks.
pub(crate) fn analysed_size(frame: RawFrame<'_>) -> (usize, usize) {
    (
        frame.width().next_multiple_of(ANALYSIS_BLOCK),
        frame.height().next_multiple_of(ANALYSIS_BLOCK),
    )
}

/// How a frame `backend` codes at `coded` is padded
/// (`nc_common::SourcePadding`): luma in the larger of the analysis' block
/// and the codec's superblock, chroma in the codec's superblock, the
/// largest blocks read as one piece.
pub(crate) fn source_padding(backend: &impl CodecBackend, coded: (usize, usize)) -> SourcePadding {
    let superblock = 1 << backend.superblock_log2();
    SourcePadding {
        luma: ANALYSIS_BLOCK.max(superblock),
        chroma: superblock / 2,
        coded,
    }
}

/// Run `read` on the fetch of `frame` at its own size: how a resampler
/// reads the frame it scales, in place (NV12 chroma a band at a time
/// through `buffers`).
pub(crate) fn with_frame_fetch<T>(
    dsp: &Dsp,
    buffers: &mut SourceBuffers,
    frame: RawFrame<'_>,
    read: impl FnOnce(&mut SourceFetch<'_>) -> T,
) -> T {
    with_fetch(dsp, buffers, frame, (frame.width(), frame.height()), read)
}

/// Run `read` on the fetch of `frame` at the `coded` size.
fn with_fetch<T>(
    dsp: &Dsp,
    buffers: &mut SourceBuffers,
    frame: RawFrame<'_>,
    coded: (usize, usize),
    read: impl FnOnce(&mut SourceFetch<'_>) -> T,
) -> T {
    let deinterleave = |uv: &PlaneView<'_>, u: &mut PlaneViewMut<'_>, v: &mut PlaneViewMut<'_>| {
        dsp.deinterleave_uv(uv, u, v);
    };
    let padding = SourcePadding::luma_only((frame.width(), frame.height()));
    let mut source = buffers.frame(frame, padding, &deinterleave);
    read(&mut source.fetch(coded))
}

/// The padding buffers of pictures of `config`'s size coded at
/// `(coded_width, coded_height)`; `None` when the two are equal.
pub(super) fn padding_buffers(
    config: &EncoderConfig,
    (coded_width, coded_height): (usize, usize),
) -> nc_common::Result<Option<Padding>> {
    if (coded_width, coded_height) == (config.width, config.height) {
        return Ok(None);
    }
    Ok(Some(Padding {
        visible_recon: OnceCell::new(),
        spare_recon: RefCell::new(Some(Picture::new(config.width, config.height, 0)?)),
    }))
}

/// Copy the top-left (visible) part of `src` into the smaller `dst`.
pub(super) fn copy_visible(dsp: &Dsp, src: &Picture, dst: &mut Picture) {
    for index in PlaneIndex::ALL {
        let from = src.plane(index).view();
        let mut to = dst.plane_mut(index).view_mut();
        dsp.copy_plane(&from, &mut to);
    }
}

/// The top-left `width` x `height` luma of `source` (its visible area:
/// the caller's luma, read in place).
pub(super) fn visible_source_luma<'a>(
    source: &'a mut SourceFetch<'_>,
    (width, height): (usize, usize),
) -> PlaneView<'a> {
    source
        .fetch_luma(0..width, 0..height)
        .block(0, 0, width, height)
}

/// The top-left `width` x `height` luma of `picture` (its visible area).
pub(super) fn visible_luma(picture: &Picture, (width, height): (usize, usize)) -> PlaneView<'_> {
    picture
        .plane(PlaneIndex::Y)
        .region(0, 0, width, height)
        .expect("the visible area lies inside the picture")
}
