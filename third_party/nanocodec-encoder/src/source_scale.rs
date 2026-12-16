//! The source of a stream whose pictures are coded smaller than the stream
//! (AV1 superres: [`crate::CodecBackend::frame_size`]; adaptive coded
//! resolution, `resolution.rs`; the base layer of spatial SVC,
//! `spatial_encode.rs`): the caller's frames arrive at the stream size and
//! are resampled to the coded picture size before analysis and coding. The
//! decoder (superres) or the player (render size) scales back.
//!
//! An exact halving, which adaptive resolution runs on every frame while
//! switched down, uses the 2:1 kernel of the analysis pyramid
//! (`Dsp::downscale_2x`, a 2x2 mean centred like the half-size grid; SIMD
//! on every target, checked by nc-checkasm). It codes as well as a smoother
//! [1 3 3 1] filter: 640x360 AV1 at 100 kbps scored at 720p, PSNR-Y /
//! MS-SSIM, box vs ffmpeg bilinear: Park Joy 20.03 / 0.623 vs 20.02 /
//! 0.622, Crowd Run 20.58 / 0.648 vs 20.59 / 0.640, Food Market 27.27 /
//! 0.790 vs 27.14 / 0.784 (docs/handoff/adaptive-resolution.md).
//!
//! The caller's frame is resampled where it lies, a band of rows at a time
//! ([`PictureResampler::scale`] reads a [`SourceFetch`]): planar planes in
//! place, NV12 chroma through the fetch's small band buffer. No stream-size
//! copy of the frame is made; the picture written is the layer's own, at the
//! coded size.
//!
//! Any other ratio uses centre-aligned Lanczos-3. Single-layer streams
//! (superres, adaptive resolution, reference proxies) keep nc-dsp's scalar
//! reference, so their output cannot depend on the SIMD resampler.
//! Spatial SVC resamples every frame (`1280x720 -> 640x360` or `854x480` and
//! `2:1` upscaled reference proxies) with the cached-table SIMD Lanczos-3 path
//! ([`PictureResampler`], `Dsp::resample_plane_with`), which `nc-checkasm` and
//! `nc-dsp`'s resample tests pin bit-exact to the scalar reference; using
//! Lanczos-3 instead of the `2x2` box filter for the `2:1` base layer avoids
//! +11.7% BD-rate loss on `L2T1` (`docs/handoff/spatial-svc.md` §4).

use nc_common::{Picture, PlaneIndex, PlaneView, PlaneViewMut, SourceFetch, plane_rows};
use nc_dsp::resample::resample_plane;
use nc_dsp::{Dsp, PlaneResampler};

/// How one plane is resampled between two fixed sizes.
#[derive(Debug, Clone)]
enum PlaneScale {
    /// Same size: plain copy.
    Copy,
    /// Any other ratio: cached Lanczos-3 polyphase tables and scratch.
    Lanczos(PlaneResampler),
    /// An exact 2:1 downscale by the 2x2 mean (`Dsp::downscale_2x`, the analysis
    /// pyramid's SIMD kernel).
    Box2x,
}

/// Which Lanczos-3 kernels a [`PictureResampler`] runs: the two give the
/// same samples (`nc-checkasm`), the choice is the module doc's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LanczosKernels {
    /// nc-dsp's scalar reference (single-layer streams).
    Scalar,
    /// The ISA's kernels (spatial SVC, which resamples every frame).
    Dispatched,
}

impl PlaneScale {
    /// Resample source rows `first_row..` (`band`) towards `to`, whose
    /// resampled plane is `out_width` wide.
    fn rows(
        &mut self,
        (dsp, kernels): (&Dsp, LanczosKernels),
        band: &PlaneView<'_>,
        first_row: usize,
        (to, out_width): (&mut PlaneViewMut<'_>, usize),
    ) {
        match self {
            Self::Copy => {
                for (offset, row) in band.rows().enumerate() {
                    to.row_mut(first_row + offset)[..out_width].copy_from_slice(&row[..out_width]);
                }
            }
            Self::Lanczos(plan) => match kernels {
                LanczosKernels::Scalar => plan.scalar_rows(band, first_row, to),
                LanczosKernels::Dispatched => dsp.resample_rows_with(plan, band, first_row, to),
            },
            Self::Box2x => {
                // Bands start on even rows and an exactly halved plane has an
                // even height, so each band is whole 2x2 cells.
                let mut out = to
                    .sub_view_mut(0, first_row / 2, out_width, band.height() / 2)
                    .expect("inside the plane");
                dsp.downscale_2x(band, &mut out);
            }
        }
    }

    /// After every source row went through [`Self::rows`].
    fn finish(&self, (dsp, kernels): (&Dsp, LanczosKernels), to: &mut PlaneViewMut<'_>) {
        if let Self::Lanczos(plan) = self {
            match kernels {
                LanczosKernels::Scalar => plan.scalar_finish(to),
                LanczosKernels::Dispatched => dsp.resample_finish_with(plan, to),
            }
        }
    }
}

/// Per-plane resamplers between two fixed 4:2:0 picture sizes: a frame
/// coded smaller than the stream, and spatial SVC's lower-layer sources.
#[derive(Debug, Clone)]
pub(crate) struct PictureResampler {
    dst_size: (usize, usize),
    planes: [PlaneScale; 3],
    kernels: LanczosKernels,
}

impl PictureResampler {
    /// Resampling from `src` 4:2:0 to `dst` 4:2:0 with Lanczos-3 on the
    /// ISA's kernels (spatial SVC; an unchanged plane is copied).
    pub(crate) fn new(src: (usize, usize), dst: (usize, usize)) -> Self {
        let scale = |plane: PlaneIndex| {
            let (from, to) = (plane.size_in(src), plane.size_in(dst));
            if from == to {
                PlaneScale::Copy
            } else {
                PlaneScale::Lanczos(PlaneResampler::new(from, to))
            }
        };
        Self {
            dst_size: dst,
            planes: PlaneIndex::ALL.map(scale),
            kernels: LanczosKernels::Dispatched,
        }
    }

    /// The source of a single-layer stream of `stream`-size frames coded at
    /// the `picture` size: the 2x2 mean for planes exactly twice the
    /// destination, else scalar Lanczos-3. `None` when the two sizes are
    /// equal (the frame is then coded in place).
    pub(crate) fn of_stream_source(
        stream: (usize, usize),
        picture: (usize, usize),
    ) -> Option<Self> {
        if stream == picture {
            return None;
        }
        let scale = |plane: PlaneIndex| {
            let (from, to) = (plane.size_in(stream), plane.size_in(picture));
            if from == (2 * to.0, 2 * to.1) {
                PlaneScale::Box2x
            } else {
                PlaneScale::Lanczos(PlaneResampler::new(from, to))
            }
        };
        Some(Self {
            dst_size: picture,
            planes: PlaneIndex::ALL.map(scale),
            kernels: LanczosKernels::Scalar,
        })
    }

    /// Exact 2:1 downscaling of every plane by the 2x2 mean
    /// ([`PlaneScale::Box2x`]): spatial SVC's base source under
    /// `spatial.base_box_downscale`.
    pub(crate) fn box_downscale_2x(src: (usize, usize), dst: (usize, usize)) -> Self {
        debug_assert_eq!((dst.0 * 2, dst.1 * 2), src);
        Self {
            dst_size: dst,
            planes: [PlaneScale::Box2x, PlaneScale::Box2x, PlaneScale::Box2x],
            kernels: LanczosKernels::Dispatched,
        }
    }

    /// Resample `source` (fetched at its own size, a band at a time: a
    /// caller's frame is read where it lies) into the top-left `dst_size` of
    /// `dst` with zero heap allocations, edge-extending into `dst`'s
    /// right/bottom padding when `dst` is a padded coded-resolution buffer.
    /// Heap bytes of the planes' resampling scratch (none for the 2x2 mean
    /// or a copy).
    pub(crate) fn scratch_bytes(&self) -> usize {
        let scratch = |plane: &PlaneScale| match plane {
            PlaneScale::Lanczos(resampler) => resampler.scratch_bytes(),
            PlaneScale::Copy | PlaneScale::Box2x => 0,
        };
        self.planes.iter().map(scratch).sum()
    }

    pub(crate) fn scale(&mut self, dsp: &Dsp, source: &mut SourceFetch<'_>, dst: &mut Picture) {
        let padded = (dst.width(), dst.height()) != self.dst_size;
        let (src_size, kernels) = (source.coded_size(), (dsp, self.kernels));
        for band in source.bands() {
            let fetched = source.fetch_rows(band.clone());
            for (plane, method) in PlaneIndex::ALL.into_iter().zip(&mut self.planes) {
                let (width, height) = plane.size_in(src_size);
                let rows = plane_rows(plane, &band, height);
                let from = fetched.plane(plane).block(0, rows.start, width, rows.len());
                let out_width = plane.size_in(self.dst_size).0;
                let mut to = dst.plane_mut(plane).view_mut();
                method.rows(kernels, &from, rows.start, (&mut to, out_width));
            }
        }
        for (plane, method) in PlaneIndex::ALL.into_iter().zip(&self.planes) {
            method.finish(kernels, &mut dst.plane_mut(plane).view_mut());
        }
        if padded {
            dst.replicate_beyond(self.dst_size.0, self.dst_size.1);
        }
    }
}

/// How a [`LumaUpscaler`] upscales.
#[derive(Debug, Clone)]
enum LumaUpscale {
    /// Cached Lanczos-3 polyphase tables and scratch.
    Lanczos(PlaneResampler),
    /// An exact 2:1 upscale with the centre-aligned [1 3]/4 bilinear filter in
    /// each direction (`spatial.proxy_bilinear`), with three rows of
    /// horizontally upscaled samples (x4) as scratch.
    Bilinear2x([Vec<u16>; 3]),
}

/// Spatial SVC's search proxy: a lower layer's reconstructed luma upscaled
/// to the layer above. Luma only: the proxy is read by the engine's motion
/// and mode search (`partition_plan`, `decision::Measurer`), which reads
/// only `PlaneIndex::Y`, while the backend predicts coded blocks from the
/// unscaled reference (`AV1 §7.11.3.3`).
#[derive(Debug, Clone)]
pub(crate) struct LumaUpscaler {
    dst_size: (usize, usize),
    method: LumaUpscale,
}

impl LumaUpscaler {
    /// Lanczos-3 from `src` to `dst` luma size.
    pub(crate) fn lanczos(src: (usize, usize), dst: (usize, usize)) -> Self {
        Self {
            dst_size: dst,
            method: LumaUpscale::Lanczos(PlaneResampler::new(src, dst)),
        }
    }

    /// Exact 2:1 bilinear upscaling from `src` to `dst`, twice it
    /// ([`LumaUpscale::Bilinear2x`]).
    pub(crate) fn bilinear_2x(src: (usize, usize), dst: (usize, usize)) -> Self {
        debug_assert_eq!((src.0 * 2, src.1 * 2), dst);
        Self {
            dst_size: dst,
            method: LumaUpscale::Bilinear2x(std::array::from_fn(|_| vec![0; dst.0])),
        }
    }

    /// Upscale the luma of `src` into the top-left `dst_size` of `dst`
    /// (with zero heap allocations), edge-extending into `dst`'s
    /// right/bottom padding when `dst` is a padded coded-resolution buffer.
    /// Heap bytes of the upscaling scratch.
    pub(crate) fn scratch_bytes(&self) -> usize {
        match &self.method {
            LumaUpscale::Lanczos(resampler) => resampler.scratch_bytes(),
            LumaUpscale::Bilinear2x(rows) => {
                let samples: usize = rows.iter().map(Vec::capacity).sum();
                samples * size_of::<u16>()
            }
        }
    }

    pub(crate) fn scale(&mut self, dsp: &Dsp, src: &Picture, dst: &mut Picture) {
        let (out_w, out_h) = self.dst_size;
        let padded = (dst.width(), dst.height()) != (out_w, out_h);
        let (from, mut to) = (
            src.plane(PlaneIndex::Y).view(),
            dst.plane_mut(PlaneIndex::Y).view_mut(),
        );
        match &mut self.method {
            LumaUpscale::Lanczos(resampler) => dsp.resample_plane_with(resampler, &from, &mut to),
            LumaUpscale::Bilinear2x(rows) => upscale_2x_bilinear(&from, &mut to, rows),
        }
        if padded {
            dst.replicate_beyond(out_w, out_h);
        }
    }
}

/// Weight of the nearer source sample in each direction of the 2:1 bilinear
/// upscale (the farther gets 1): output sample `2i` sits a quarter sample
/// before source sample `i`, `2i + 1` a quarter after it.
const BILINEAR_NEAR: u16 = 3;
/// log2 of the 2-D filter's total weight ((3 + 1)^2 = 16).
const BILINEAR_SHIFT: u32 = 4;

/// One source row upscaled 2:1 horizontally, x4 (edges clamped).
fn upscale_row_2x(src: &[u8], out: &mut [u16]) {
    let last = src.len() - 1;
    for (i, pair) in out[..2 * src.len()]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        let here = BILINEAR_NEAR * u16::from(src[i]);
        pair[0] = here + u16::from(src[i.saturating_sub(1)]);
        pair[1] = here + u16::from(src[(i + 1).min(last)]);
    }
}

/// `from` upscaled 2:1 into the top-left of `to` with the centre-aligned
/// [1 3]/4 filter in both directions (edges clamped); `rows` are three
/// scratch rows of at least `2 * from.width()` samples.
fn upscale_2x_bilinear(from: &PlaneView<'_>, to: &mut PlaneViewMut<'_>, rows: &mut [Vec<u16>; 3]) {
    let (w, h) = (from.width(), from.height());
    let round = 1u16 << (BILINEAR_SHIFT - 1);
    let blend = |near: &[u16], far: &[u16], out: &mut [u8]| {
        for ((o, &n), &f) in out.iter_mut().zip(near).zip(far) {
            *o = ((BILINEAR_NEAR * n + f + round) >> BILINEAR_SHIFT) as u8;
        }
    };
    // rows[0] / [1] / [2]: source rows y - 1, y and y + 1, horizontally upscaled.
    upscale_row_2x(from.row(0), &mut rows[1]);
    let (above, rest) = rows.split_at_mut(1);
    above[0].copy_from_slice(&rest[0]);
    for y in 0..h {
        upscale_row_2x(from.row((y + 1).min(h - 1)), &mut rows[2]);
        let [above, here, below] = &*rows;
        blend(
            &here[..2 * w],
            &above[..2 * w],
            &mut to.row_mut(2 * y)[..2 * w],
        );
        blend(
            &here[..2 * w],
            &below[..2 * w],
            &mut to.row_mut(2 * y + 1)[..2 * w],
        );
        rows.rotate_left(1);
    }
}

/// All of the source plane `from` resampled into all of `to`:
/// [`Dsp::downscale_2x`] for a plane exactly twice the destination, else
/// scalar Lanczos-3 (the rule of [`PictureResampler::of_stream_source`]).
pub(crate) fn scale_source_plane(dsp: &Dsp, from: &PlaneView<'_>, to: &mut PlaneViewMut<'_>) {
    if (from.width(), from.height()) == (2 * to.width(), 2 * to.height()) {
        dsp.downscale_2x(from, to);
    } else {
        resample_plane(from, to);
    }
}

/// Resample the visible planes of `src` into the visible planes of `dst`.
pub(crate) fn scale_picture(src: &Picture, dst: &mut Picture) {
    for plane in PlaneIndex::ALL {
        resample_plane(
            &src.plane(plane).view(),
            &mut dst.plane_mut(plane).view_mut(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nc_common::{RawFrame, SourceBuffers};

    /// Unused bytes after each interleaved chroma row of the NV12 test frame.
    const NV12_STRIDE_PADDING: usize = 6;

    /// Every plane of `actual` equals `expected`'s.
    fn assert_same(expected: &Picture, actual: &Picture, what: &str) {
        for plane in PlaneIndex::ALL {
            let (e, a) = (expected.plane(plane).view(), actual.plane(plane).view());
            for y in 0..e.height() {
                assert_eq!(e.row(y), a.row(y), "{what} {plane:?} row {y}");
            }
        }
    }

    /// A deterministic textured 4:2:0 picture.
    fn pattern(width: usize, height: usize) -> Picture {
        let mut picture = Picture::new(width, height, 0).expect("valid size");
        for plane in PlaneIndex::ALL {
            let mut view = picture.plane_mut(plane).view_mut();
            for y in 0..view.height() {
                for (x, sample) in view.row_mut(y).iter_mut().enumerate() {
                    *sample = ((x * 37 + y * 101 + (x * y) % 29) % 256) as u8;
                }
            }
        }
        picture
    }

    /// [`PictureResampler`], fed band by band, matches the whole-plane
    /// scalar [`scale_picture`] at every ratio spatial SVC uses (including
    /// 1.5:1, 2:1 upscaling, and odd chroma), and a stream source's
    /// resampler matches [`scale_source_plane`] plane by plane
    /// (`Dsp::downscale_2x` for exact 2:1 plane halvings).
    #[test]
    fn picture_resampler_matches_scale_picture() {
        let dsp = Dsp::new();
        let cases = [
            ((1280, 720), (640, 360)),
            ((1280, 720), (854, 480)),
            ((1280, 720), (1024, 576)),
            ((1282, 722), (642, 362)),
            ((1284, 724), (642, 362)),
            ((854, 480), (1280, 720)),
            ((640, 360), (1280, 720)),
            ((1884, 64), (942, 32)),
            ((136, 104), (90, 70)),
        ];
        for (src_size, dst_size) in cases {
            let src = pattern(src_size.0, src_size.1);
            let picture = || Picture::new(dst_size.0, dst_size.1, 0).expect("valid size");
            let (mut expected, mut actual) = (picture(), picture());
            scale_picture(&src, &mut expected);
            let mut resampler = PictureResampler::new(src_size, dst_size);
            resampler.scale(&dsp, &mut SourceFetch::whole((&src).into()), &mut actual);
            assert_same(&expected, &actual, &format!("{src_size:?} -> {dst_size:?}"));
            let (mut expected, mut actual) = (picture(), picture());
            for plane in PlaneIndex::ALL {
                let from = src.plane(plane).view();
                scale_source_plane(&dsp, &from, &mut expected.plane_mut(plane).view_mut());
            }
            let mut resampler =
                PictureResampler::of_stream_source(src_size, dst_size).expect("the sizes differ");
            resampler.scale(&dsp, &mut SourceFetch::whole((&src).into()), &mut actual);
            assert_same(
                &expected,
                &actual,
                &format!("source {src_size:?} -> {dst_size:?}"),
            );
        }
    }

    /// The same frame handed over as NV12 with padded strides resamples to
    /// the picture its planar form gives: its chroma goes through the
    /// fetch's band buffer in every method (2x2 mean, Lanczos-3, copy).
    #[test]
    fn nv12_resamples_as_i420() {
        let dsp = Dsp::new();
        let deinterleave =
            |uv: &PlaneView<'_>, u: &mut PlaneViewMut<'_>, v: &mut PlaneViewMut<'_>| {
                dsp.deinterleave_uv(uv, u, v);
            };
        // Heights of several bands, with a partial last one; the last case
        // keeps the chroma size (161x101 for both), so chroma is copied.
        let cases = [
            ((320, 200), (160, 100)),
            ((320, 200), (214, 134)),
            ((322, 202), (162, 102)),
            ((322, 202), (321, 201)),
        ];
        for (src_size, dst_size) in cases {
            let src = pattern(src_size.0, src_size.1);
            let (chroma_w, chroma_h) = PlaneIndex::U.size_in(src_size);
            let stride = 2 * chroma_w + NV12_STRIDE_PADDING;
            let mut interleaved = vec![0u8; stride * chroma_h];
            let (u, v) = (
                src.plane(PlaneIndex::U).view(),
                src.plane(PlaneIndex::V).view(),
            );
            for (y, row) in interleaved.chunks_exact_mut(stride).enumerate() {
                for (x, pair) in row[..2 * chroma_w]
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    *pair = [u.row(y)[x], v.row(y)[x]];
                }
            }
            let uv = PlaneView::new(&interleaved, stride, 2 * chroma_w, chroma_h).expect("fits");
            let frame = RawFrame::nv12(src.plane(PlaneIndex::Y).view(), uv);
            for mut resampler in [
                PictureResampler::new(src_size, dst_size),
                PictureResampler::of_stream_source(src_size, dst_size).expect("the sizes differ"),
            ] {
                let picture = || Picture::new(dst_size.0, dst_size.1, 0).expect("valid size");
                let (mut planar, mut semi_planar) = (picture(), picture());
                resampler.scale(&dsp, &mut SourceFetch::whole((&src).into()), &mut planar);
                let mut buffers = SourceBuffers::new();
                let padding = nc_common::SourcePadding::luma_only(src_size);
                let mut source = buffers.frame(frame, padding, &deinterleave);
                let mut fetch = source.fetch(src_size);
                resampler.scale(&dsp, &mut fetch, &mut semi_planar);
                assert_same(
                    &planar,
                    &semi_planar,
                    &format!("{src_size:?} -> {dst_size:?}"),
                );
            }
        }
    }

    /// The bilinear 2:1 proxy upscale equals the separable centre-aligned
    /// [1 3]/4 filter with clamped edges, computed directly.
    #[test]
    fn bilinear_upscale_matches_the_direct_filter() {
        let (width, height) = (24, 10);
        let source = pattern(width, height);
        let mut upscaled = Picture::new(2 * width, 2 * height, 0).expect("valid size");
        LumaUpscaler::bilinear_2x((width, height), (2 * width, 2 * height)).scale(
            &Dsp::new(),
            &source,
            &mut upscaled,
        );
        let luma = source.plane(PlaneIndex::Y).view();
        let at = |col: isize, row: isize| {
            let row = row.clamp(0, height as isize - 1) as usize;
            u32::from(luma.row(row)[col.clamp(0, width as isize - 1) as usize])
        };
        // An output sample's nearer source sample and the side of its farther one.
        let near = |out: usize| (out as isize / 2, if out.is_multiple_of(2) { -1 } else { 1 });
        let result = upscaled.plane(PlaneIndex::Y).view();
        for out_row in 0..2 * height {
            for out_col in 0..2 * width {
                let ((col, step_col), (row, step_row)) = (near(out_col), near(out_row));
                let sum = 9 * at(col, row)
                    + 3 * at(col + step_col, row)
                    + 3 * at(col, row + step_row)
                    + at(col + step_col, row + step_row);
                assert_eq!(
                    u32::from(result.row(out_row)[out_col]),
                    (sum + 8) >> 4,
                    "({out_col}, {out_row})"
                );
            }
        }
    }
}
