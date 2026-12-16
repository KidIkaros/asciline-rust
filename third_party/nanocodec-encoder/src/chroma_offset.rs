//! Frame-level chroma quantizer offset adjustments, shared by the codecs that
//! code a frame chroma delta (AV1 `DeltaQUAc`, AV2 `u_ac_delta_q`, VP9
//! `delta_q_uv`). Each moves the codec's own chroma offset (codec qindex
//! units); callers round and clamp to their syntax range.
//!
//! - [`noise_attenuated_chroma_offset`]: a finer chroma quantizer pays on
//!   clean content but would spend bits coding sensor noise, so the offset
//!   fades out as the analyzer's noise estimate rises.
//! - [`coarse_chroma_extra`]: a further offset ramped in by the frame
//!   quantizer. At coarse quantizers chroma is cheap to keep, while clips
//!   coding at fine quantizers (bodycam) lose MS-SSIM to finer chroma, so
//!   one offset for all rates is a compromise (docs/handoff/av2.md).
//! - [`error_gap_offset`] with [`plane_error_ratio`]: the offset follows how
//!   much cleaner chroma was than luma in the previous frame. Under PSNR-YUV
//!   (6:1:1) the marginal value of chroma SSE is about (4/6)·`MSE_Y/MSE_C`
//!   of luma's, so chroma far cleaner than luma (crowd, pan: 12-18 dB) is
//!   cheap to improve and chroma near luma's error (bodycam) is not.
//! - [`adaptive_error_weight`]: the same ratio as chroma's squared-error
//!   weight in block decisions (AV2, VP9), where a weight only reshuffles
//!   decisions at the frame's chroma step;
//!   [`floored_adaptive_error_weight`] keeps it at or above the caller's
//!   weight without feedback.

use core::ops::Range;

use nc_common::{Picture, PlaneIndex, SourceFetch, SourcePlane};
use nc_dsp::{BlockSize, Dsp};

/// Side of the blocks [`plane_error_ratio`] sums plane errors over.
const ERROR_BLOCK: usize = 16;
/// Every n-th row of error blocks is measured: the ratio needs no more.
const ERROR_ROW_PERIOD: usize = 4;
/// Largest change [`error_gap_offset`] makes, either way: the ratio of a
/// near-flat chroma plane must not drive it to the ends of a delta range.
const GAP_OFFSET_LIMIT: f32 = 16.0;
/// Bounds of [`adaptive_error_weight`]: the error ratio of a near-flat
/// chroma plane (or a lossless one) must not drive it to extremes.
const ADAPTIVE_WEIGHT_MIN: f64 = 0.25;
const ADAPTIVE_WEIGHT_MAX: f64 = 16.0;

/// `base` (a chroma qindex offset, codec units) attenuated linearly to zero
/// at noise sigma `scale`; a non-positive `scale` disables the adaptation.
/// `sigma` and `scale` are in one unit, a ratio: the analyzer's sigma is a
/// half-level sample's, so the caller's scale is too. Callers round and
/// clamp to their syntax range.
///
/// AV1 evidence (scale 2 on the luma sigma, 1 on the level's): five TRAIN
/// noise families sit above the cutoff, natural lowlight is 0.22–0.49 in
/// luma sigma; with base −24 the 15-natural-clip TRAIN
/// mean PSNR/VMAF-v1 BD-rate is −7.77%/−6.28% versus offset 0 (see
/// docs/handoff/av1.md).
#[must_use]
pub fn noise_attenuated_chroma_offset(base: f32, sigma: f32, scale: f32) -> f32 {
    let attenuation = if scale > 0.0 {
        (1.0 - sigma.max(0.0) / scale).clamp(0.0, 1.0)
    } else {
        1.0
    };
    base * attenuation
}

/// `extra` (a chroma qindex offset) ramped in linearly by the frame
/// quantizer `qindex`: none at or below `start`, all of it from `end` on
/// (a step at `start` when `end` is not above it).
#[must_use]
pub fn coarse_chroma_extra(qindex: f32, extra: f32, start: f32, end: f32) -> f32 {
    let span = (end - start).max(1.0);
    extra * ((qindex - start) / span).clamp(0.0, 1.0)
}

/// The chroma qindex change for a frame whose last measured luma/chroma
/// error ratio is `error_ratio` ([`plane_error_ratio`]): `slope` qindex per
/// dB that chroma is cleaner than luma beyond `pivot_db`, negative (finer
/// chroma) above the pivot, within [`GAP_OFFSET_LIMIT`]. Zero before a
/// ratio is measured.
#[must_use]
pub fn error_gap_offset(error_ratio: Option<f64>, slope: f32, pivot_db: f32) -> f32 {
    error_ratio.map_or(0.0, |ratio| {
        let gap_db = 10.0 * ratio.log10() as f32;
        (-slope * (gap_db - pivot_db)).clamp(-GAP_OFFSET_LIMIT, GAP_OFFSET_LIMIT)
    })
}

/// What a unit of chroma squared error is worth against luma's under
/// PSNR-YUV (6:1:1 in dB) per unit of `MSE_Y / MSE_C`, for 4:2:0: a plane's
/// PSNR moves by its SSE change over its own MSE, chroma weighs 1/6 of luma
/// per plane and has a quarter of its samples, so 4/6.
pub const PSNR_YUV_CHROMA_GAIN: f32 = 4.0 / 6.0;

/// Chroma's squared-error weight against luma's for a frame whose last
/// measured luma/chroma error ratio is `error_ratio`: the ratio times
/// `gain` (PSNR-YUV values chroma error at about 4/6 of it), within
/// [`ADAPTIVE_WEIGHT_MIN`]..[`ADAPTIVE_WEIGHT_MAX`].
#[must_use]
pub fn adaptive_error_weight(gain: f32, error_ratio: f64) -> f64 {
    (f64::from(gain) * error_ratio).clamp(ADAPTIVE_WEIGHT_MIN, ADAPTIVE_WEIGHT_MAX)
}

/// [`adaptive_error_weight`] raised to `fixed` where it is below it.
/// `fixed` is the caller's weight without feedback
/// (the squared step ratio, [`crate::chroma_policy::distortion_weight`],
/// or 1 where the caller does not weigh by step); a `fixed` above the
/// upper clamp is returned as it is.
///
/// Why the floor: the ratio is measured on the encoder's own
/// reconstruction, so chroma error the encoder left uncoded raises
/// `MSE_C` and lowers the weight, which leaves more chroma uncoded. On
/// still luma with a chroma-only change (luma error near zero) that loop
/// drove AV2's weight to the 0.25 bound within three frames and froze
/// colour changes (AV2 faster: a chroma ramp 5 levels behind, a chroma pan
/// frozen 3 inputs in 4; `nc-cli` test `static_chroma_veto`). Feedback may
/// still raise chroma's weight where chroma is cleaner than luma.
#[must_use]
pub fn floored_adaptive_error_weight(gain: f32, error_ratio: f64, fixed: f64) -> f64 {
    adaptive_error_weight(gain, error_ratio).max(fixed)
}

/// `MSE_Y / MSE_C` of `recon` against `source` on a row subsample, or `None`
/// when chroma has no error to compare with.
#[must_use]
pub fn plane_error_ratio(dsp: &Dsp, source: &mut SourceFetch<'_>, recon: &Picture) -> Option<f64> {
    let mut sums = PlaneErrorSums::default();
    let rows = source.coded_size().1.min(recon.height());
    sums.add_rows(dsp, source, recon, 0..rows);
    sums.ratio()
}

/// [`plane_error_ratio`] summed band by band: a row filter adds each band of
/// luma rows once its lines settle, and reads the ratio after the last. Integer sums: the same ratio as
/// the whole-frame measurement, from bands in any order that cover the
/// frame once.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlaneErrorSums {
    /// Per plane: squared error, samples.
    planes: [(u64, u64); 3],
}

impl PlaneErrorSums {
    /// Add the measured blocks of luma rows `rows` (the chroma rows they
    /// cover): every [`ERROR_ROW_PERIOD`]-th row of whole [`ERROR_BLOCK`]
    /// blocks, each counted in the band holding its first line. Each block
    /// row is fetched whole, so a block reaching past `rows.end` reads its
    /// own lines, not the band's. Luma is fetched alone; the two chroma
    /// planes of a block row share one fetch, so NV12 chroma is split once.
    pub fn add_rows(
        &mut self,
        dsp: &Dsp,
        source: &mut SourceFetch<'_>,
        recon: &Picture,
        rows: Range<usize>,
    ) {
        let [luma, cb, cr] = &mut self.planes;
        for y in block_rows(PlaneIndex::Y, source.coded_size(), recon, &rows) {
            let area = source.fetch_plane_rows(PlaneIndex::Y, y..y + ERROR_BLOCK);
            add_block_row(dsp, (&area, recon, PlaneIndex::Y), y, luma);
        }
        let chroma = (rows.start >> 1)..(rows.end >> 1);
        for y in block_rows(PlaneIndex::U, source.coded_size(), recon, &chroma) {
            let area = source.fetch_rows(y << 1..(y + ERROR_BLOCK) << 1);
            add_block_row(
                dsp,
                (area.plane(PlaneIndex::U), recon, PlaneIndex::U),
                y,
                cb,
            );
            add_block_row(
                dsp,
                (area.plane(PlaneIndex::V), recon, PlaneIndex::V),
                y,
                cr,
            );
        }
    }

    /// `MSE_Y / MSE_C` of the rows added, or `None` when chroma has no
    /// error to compare with.
    #[must_use]
    pub fn ratio(&self) -> Option<f64> {
        let mse = |(sse, samples): (u64, u64)| {
            if samples == 0 {
                0.0
            } else {
                sse as f64 / samples as f64
            }
        };
        let [luma, cb, cr] = self.planes.map(mse);
        let chroma = f64::midpoint(cb, cr);
        (chroma > 0.0).then(|| luma / chroma)
    }
}

/// The first lines of the measured block rows of `plane` (a picture coded
/// at `coded`, reconstructed in `recon`) that start in its rows `band`:
/// every [`ERROR_ROW_PERIOD`]-th row of whole [`ERROR_BLOCK`] blocks.
fn block_rows(
    plane: PlaneIndex,
    coded: (usize, usize),
    recon: &Picture,
    band: &Range<usize>,
) -> impl Iterator<Item = usize> + use<> {
    let height = plane
        .size_in(coded)
        .1
        .min(recon.plane(plane).view().height());
    let first = band.start.div_ceil(ERROR_BLOCK * ERROR_ROW_PERIOD) * ERROR_ROW_PERIOD;
    let end = band.end;
    (first..height / ERROR_BLOCK)
        .step_by(ERROR_ROW_PERIOD)
        .map(|row| row * ERROR_BLOCK)
        .take_while(move |&y| y < end)
}

/// Add the squared error and samples of the whole [`ERROR_BLOCK`] blocks of
/// block row `y` of `plane` (its source and `recon`) to `sums`.
fn add_block_row(
    dsp: &Dsp,
    (source, recon, plane): (&SourcePlane<'_>, &Picture, PlaneIndex),
    y: usize,
    sums: &mut (u64, u64),
) {
    let size = BlockSize::new(ERROR_BLOCK, ERROR_BLOCK).expect("square block size");
    let recon = recon.plane(plane).view();
    let columns = source.width().min(recon.width()) / ERROR_BLOCK;
    for x in (0..columns).map(|column| column * ERROR_BLOCK) {
        let recon = recon
            .sub_view(x, y, ERROR_BLOCK, ERROR_BLOCK)
            .expect("whole blocks lie inside the plane");
        let source = source.block(x, y, ERROR_BLOCK, ERROR_BLOCK);
        sums.0 += u64::from(dsp.variance(size, &source, &recon).sse);
        sums.1 += (ERROR_BLOCK * ERROR_BLOCK) as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nc_common::{PlaneView, PlaneViewMut, RawFrame, Source, SourceBuffers};

    #[test]
    fn bands_sum_to_the_whole_frame_ratio() {
        let (width, height) = (96, 200);
        let mut source = Picture::new(width, height, 0).unwrap();
        let mut recon = Picture::new(width, height, 0).unwrap();
        for (k, plane) in PlaneIndex::ALL.into_iter().enumerate() {
            let (mut s, mut r) = (
                source.plane_mut(plane).view_mut(),
                recon.plane_mut(plane).view_mut(),
            );
            for y in 0..s.height() {
                for x in 0..s.width() {
                    s.row_mut(y)[x] = ((x * 3 + y * 5 + k) % 200) as u8;
                    r.row_mut(y)[x] = ((x * 7 + y * 2 + k * 3) % 180) as u8;
                }
            }
        }
        let dsp = Dsp::new();
        let whole = || SourceFetch::whole(Source::from(&source));
        let ratio = plane_error_ratio(&dsp, &mut whole(), &recon).unwrap();
        let mut sums = PlaneErrorSums::default();
        for first in (0..height).step_by(64).rev() {
            sums.add_rows(&dsp, &mut whole(), &recon, first..(first + 64).min(height));
        }
        assert_eq!(sums.ratio(), Some(ratio));
        // Bands whose ends fall inside blocks, from a frame fetched area by
        // area (NV12 chroma copied per fetch: a read outside a fetched area
        // panics).
        let packed = nv12(&source);
        let frame = RawFrame::packed_nv12(&packed, width, height).unwrap();
        let split = |uv: &PlaneView<'_>, u: &mut PlaneViewMut<'_>, v: &mut PlaneViewMut<'_>| {
            dsp.deinterleave_uv(uv, u, v);
        };
        let mut buffers = SourceBuffers::new();
        let mut frame = buffers.frame(
            frame,
            nc_common::SourcePadding::luma_only((width, height)),
            &split,
        );
        let mut fetch = frame.fetch((width, height));
        let mut sums = PlaneErrorSums::default();
        for first in (0..height).step_by(37) {
            sums.add_rows(&dsp, &mut fetch, &recon, first..(first + 37).min(height));
        }
        assert_eq!(sums.ratio(), Some(ratio));
    }

    /// `p` as tightly packed NV12.
    fn nv12(p: &Picture) -> Vec<u8> {
        let (y, cb, cr) = (
            p.plane(PlaneIndex::Y).view(),
            p.plane(PlaneIndex::U).view(),
            p.plane(PlaneIndex::V).view(),
        );
        let luma = y.rows().flatten().copied();
        let chroma = (0..cb.height())
            .flat_map(|y| cb.row(y).iter().zip(cr.row(y)).flat_map(|(&b, &r)| [b, r]));
        luma.chain(chroma).collect()
    }

    #[test]
    fn coarse_extra_ramps_between_start_and_end() {
        assert_eq!(coarse_chroma_extra(100.0, -12.0, 120.0, 180.0), 0.0);
        assert_eq!(coarse_chroma_extra(150.0, -12.0, 120.0, 180.0), -6.0);
        assert_eq!(coarse_chroma_extra(255.0, -12.0, 120.0, 180.0), -12.0);
        assert_eq!(coarse_chroma_extra(121.0, -12.0, 120.0, 120.0), -12.0);
    }

    #[test]
    fn gap_offset_follows_the_gap_within_its_limit() {
        // MSE_Y / MSE_C = 100 is a 20 dB gap: 10 dB past a 10 dB pivot.
        assert_eq!(error_gap_offset(Some(100.0), 1.0, 10.0), -10.0);
        // A 0 dB gap is 10 dB short of the pivot: coarser chroma.
        assert_eq!(error_gap_offset(Some(1.0), 1.0, 10.0), 10.0);
        assert_eq!(error_gap_offset(Some(1e6), 2.0, 10.0), -GAP_OFFSET_LIMIT);
        assert_eq!(error_gap_offset(None, 2.0, 10.0), 0.0);
        assert_eq!(error_gap_offset(Some(100.0), 0.0, 10.0), 0.0);
    }

    #[test]
    fn offset_fades_linearly_to_zero_at_the_scale() {
        assert_eq!(noise_attenuated_chroma_offset(-24.0, 0.0, 2.0), -24.0);
        assert_eq!(noise_attenuated_chroma_offset(-24.0, 1.0, 2.0), -12.0);
        assert_eq!(noise_attenuated_chroma_offset(-24.0, 2.0, 2.0), 0.0);
        assert_eq!(noise_attenuated_chroma_offset(-24.0, 9.0, 2.0), 0.0);
        assert_eq!(noise_attenuated_chroma_offset(-24.0, 9.0, 0.0), -24.0);
    }

    #[test]
    fn the_adaptive_weight_is_floored_at_the_weight_without_feedback() {
        let gain = PSNR_YUV_CHROMA_GAIN;
        assert_eq!(adaptive_error_weight(gain, 0.01), ADAPTIVE_WEIGHT_MIN);
        assert_eq!(floored_adaptive_error_weight(gain, 0.01, 1.0), 1.0);
        assert!((floored_adaptive_error_weight(gain, 3.0, 1.0) - 2.0).abs() < 1e-6);
        assert_eq!(
            floored_adaptive_error_weight(gain, 0.01, 0.1),
            ADAPTIVE_WEIGHT_MIN
        );
        assert_eq!(floored_adaptive_error_weight(gain, 100.0, 20.0), 20.0);
    }
}
