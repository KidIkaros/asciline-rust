//! Opt-in lossy DCT profile (tag 4, pixel mode) — a faithful port of the
//! `ProfileEncoder` / `makeProfileDecoder` pair from `codec.py` / `codec.js`.
//!
//! This is the maximum-compression `.ascf` profile: frames are converted to
//! YUV 4:2:0, every 8×8 block is motion-compensated (luma, integer search,
//! optionally rate-distortion optimized),
//! transformed with a deterministic **integer** DCT basis (`round(F*64)`),
//! quantized with JPEG-style tables scaled by a quality factor, and the
//! non-zero zigzag coefficients are run-length coded with DC DPCM. Skipped
//! blocks (zero motion + low energy) cost a single bit.
//!
//! The whole chain is integer and deterministic, so a stream encoded here
//! decodes bit-identically in the shipped browser decoder (`web/codec.js`) and
//! vice-versa. Decoded frames are reconstructed lossily — this profile trades
//! exact pixels for the smallest `.ascf` files.
//!
//! Index loops over the 8×8 blocks/coefficients are the clearest expression of
//! this linear algebra; silence the iterator rewrites they'd otherwise trigger.
#![allow(clippy::needless_range_loop, clippy::explicit_counter_loop)]

//! Wire format (per frame message, after the shared `[u32 BE index][u8 tag]`):
//! ```text
//! payload = zlib( body )
//! body:
//!   [u8 ftype]                       0 = keyframe, 1 = inter
//!   keyframe only: [u8 QF][u16 BE cols][u16 BE rows]
//!     tags 5/6 only: [+ u8 aq_levels]  2 or 4 quant-scale levels
//!   then 3 planes (Y full, Cb/Cr half), each:
//!     tags 5/6/7 luma only: [ceil(nb*bits/8) bytes AQ map, MSB-first
//!                           bit-packed, bits = log2(aq_levels) per block]
//!     inter only: [ceil(nb/8) bytes skip mask, MSB-first]
//!     per coded block, raster order:
//!       luma inter: [i8 dx][i8 dy]     tag 6: half-pel units (2× pel + frac)
//!                                      tag 7: quarter-pel units (4× pel + frac)
//!       [u8 n_pairs][ (u8 run)(i16 LE value) × n_pairs ]
//! ```
//!
//! Tags 5/6/7 differ from tag 4 only in the marked places. Tag 5 (adaptive
//! quantization): the keyframe signals how many per-block quant-scale levels
//! the stream uses, and each luma plane carries the packed map selecting one
//! of them per block. Tag 6 (half-pixel motion): the tag signals that inter
//! motion vectors are half-pel units and both the encoder and decoder
//! interpolate the luma reference bilinearly (`(A+B+1)>>1` /
//! `(A+B+C+D+2)>>2`, integer math, edge-clamped — identical on both sides,
//! so no floats cross the wire). Tag 7 (quarter-pixel motion): vectors are
//! quarter-pel units and the reference is interpolated with H.264's 6-tap
//! half-pel filter (`(A-5B+20C+20D-5E+F+16)>>5`) followed by a bilinear
//! quarter-pel step — again identical integer math in Rust and web/codec.js.
//! Each motion mode is a strict superset of the previous: even half-pel
//! displacements are plain integer motion, and every half-pel displacement is
//! representable in quarter-pel units, so the encoder is never worse.

// Sibling visibility within the profile tree (mechanical split): every child
// sees its siblings; true privacy boundary stays at pub(super).
use super::encoder::*;

/// Half-pixel displacement when the best integer motion vector is (mx, my):
/// the 9 candidates (2mx+fx, 2my+fy), fx,fy ∈ {-1,0,1}, are scored by the
/// interpolated SAD and the best is returned in half-pel units.
pub(super) const HPEL_REFINE: i32 = 1;

/// Mean absolute deviation of one byte plane vs another (scene-cut signal).
pub(super) fn mad(a: &[u8], b: &[u8]) -> f64 {
    let mut sum: u64 = 0;
    for (&x, &y) in a.iter().zip(b) {
        sum += (x as i64 - y as i64).unsigned_abs();
    }
    sum as f64 / a.len() as f64
}

/// Sum of absolute differences for one 8×8 block against an edge-clamped
/// previous frame shifted by (dx, dy). Sequential i32 accumulation.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn block_sad(
    cur: &[u8],
    prev: &[u8],
    w: usize,
    h: usize,
    by: usize,
    bx: usize,
    dx: i32,
    dy: i32,
) -> i32 {
    let w32 = w as i32;
    let h32 = h as i32;
    let mut sad = 0i32;
    for y in 0..8usize {
        let sy = ((by * 8 + y) as i32 + dy).clamp(0, h32 - 1) as usize;
        let row = sy * w;
        for x in 0..8usize {
            let sx = ((bx * 8 + x) as i32 + dx).clamp(0, w32 - 1) as usize;
            let cv = cur[(by * 8 + y) * w + bx * 8 + x] as i32;
            let pv = prev[row + sx] as i32;
            sad += (cv - pv).abs();
        }
    }
    sad
}

/// Per-block encode result (phase 1): motion vector, skip flag, quantized
/// coefficients (for DC DPCM + zigzag RLE) and the reconstructed 8×8 block.
#[derive(Clone, Copy)]
pub(super) struct BlockEnc {
    pub(super) skip: bool,
    pub(super) mvx: i32,
    pub(super) mvy: i32,
    pub(super) cq: [[i64; 8]; 8],
    pub(super) rec: [[u8; 8]; 8],
}

/// Prediction block for a candidate motion vector: the reference sampled at
/// (dx, dy) with the stream's motion-compensation precision (`mc_sample`), or
/// a flat 128 predictor on keyframes / no-MV planes. Identical math to the
/// inline decoder version (and codec.js).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn build_pred(
    prev: Option<&Plane>,
    w: usize,
    h: usize,
    by: usize,
    bx: usize,
    ftype: u8,
    use_mv: bool,
    mc: McMode,
    qpel_6tap: bool,
    mvx: i32,
    mvy: i32,
) -> [[f64; 8]; 8] {
    let mut pred = [[0f64; 8]; 8];
    if ftype == 0 {
        for y in 0..8 {
            for x in 0..8 {
                pred[y][x] = 128.0;
            }
        }
    } else {
        let prev_buf = &prev.as_ref().unwrap().buf;
        for y in 0..8 {
            for x in 0..8 {
                let v = if use_mv {
                    mc_sample(
                        mc,
                        qpel_6tap,
                        prev_buf,
                        w,
                        h,
                        bx * 8 + x,
                        by * 8 + y,
                        mvx,
                        mvy,
                    )
                } else {
                    prev_buf[(by * 8 + y) * w + bx * 8 + x]
                };
                pred[y][x] = v as f64;
            }
        }
    }
    pred
}

/// H.264 6-tap half-pel filter: `clip((A-5B+20C+20D-5E+F+16)>>5, 0, 255)`,
/// where the six input taps are edge-clamped to the plane (like the bilinear
/// sampler — real grids are padded to multiples of 16, so taps are rarely at
/// the boundary). The 32-bit accumulation cannot overflow for byte inputs
/// (max |sum| ≈ 8×255). Identical integer math in Rust and web/codec.js.
#[inline]
pub(super) fn h264_6tap(prev: &[u8], w: usize, h: usize, x: usize, y: usize) -> i32 {
    let w32 = w as i32;
    let h32 = h as i32;
    let yc = (y as i32).clamp(0, h32 - 1) as usize;
    let tap = |d: i32| {
        let xc = ((x as i32) + d).clamp(0, w32 - 1) as usize;
        prev[yc * w + xc] as i32
    };
    let a = tap(-2);
    let b = tap(-1);
    let c = tap(0);
    let d = tap(1);
    let e = tap(2);
    let f = tap(3);
    ((a - 5 * b + 20 * c + 20 * d - 5 * e + f + 16) >> 5).clamp(0, 255)
}

/// Quarter-pel sample of `prev` at output pixel (px, py) shifted by the
/// quarter-pel displacement (qdx, qdy), H.264-style: the integer part is
/// `qdx>>2` (arithmetic shift = floor for negatives), the fractional bits are
/// `qdx&3`. The sample sits at fractional offset (fx/4, fy/4) from integer
/// pixel (ix, iy):
/// ```text
/// fx = 0: integer pixel A
/// fx = 2: half-pel between A and its right neighbor (6-tap or bilinear)
/// fx = 1: (A + half(A) + 1)>>1      — quarter between A and the half-pel
/// fx = 3: (half(A) + B + 1)>>1      — quarter between the half-pel and B
/// ```
/// where `half(A)` is the half-pel interpolation at A (H.264's 6-tap filter
/// when `qpel_6tap`, plain bilinear otherwise — the tag-6 filter extended to
/// quarter precision, which rings less on tiny grids) and `B` = A's right
/// neighbor, clamped at the plane edge. The vertical step is symmetric (fy),
/// using the half-pel column for fy=2 and the adjacent integer row for
/// fy=1/3. All rounding is `(a+b+1)>>1` (the same as the tag-6 bilinear);
/// identical integer math on the encoder and decoder sides (and in codec.js).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn qpel_sample(
    prev: &[u8],
    w: usize,
    h: usize,
    px: usize,
    py: usize,
    qdx: i32,
    qdy: i32,
    qpel_6tap: bool,
) -> u8 {
    let w32 = w as i32;
    let h32 = h as i32;
    let ix = ((px as i32) + (qdx >> 2)).clamp(0, w32 - 1) as usize;
    let iy = ((py as i32) + (qdy >> 2)).clamp(0, h32 - 1) as usize;
    let fx = qdx & 3;
    let fy = qdy & 3;
    // Horizontal interpolation of any row `yr` at fractional x: integer
    // (fx=0), half-pel (fx=2; H.264 6-tap when qpel_6tap, bilinear
    // otherwise), or bilinear quarter between the integer pixel (x for fx=1,
    // x+1 for fx=3) and the half-pel filter at x.
    let hx = |x: usize, yr: usize, fx: i32| -> i32 {
        match fx {
            0 => prev[yr * w + x] as i32,
            2 => {
                if qpel_6tap {
                    h264_6tap(prev, w, h, x, yr)
                } else {
                    let x1 = ((x as i32) + 1).min(w32 - 1) as usize;
                    (prev[yr * w + x] as i32 + prev[yr * w + x1] as i32 + 1) >> 1
                }
            }
            _ => {
                let half = if qpel_6tap {
                    h264_6tap(prev, w, h, x, yr)
                } else {
                    let x1 = ((x as i32) + 1).min(w32 - 1) as usize;
                    (prev[yr * w + x] as i32 + prev[yr * w + x1] as i32 + 1) >> 1
                };
                let int = if fx == 1 {
                    prev[yr * w + x] as i32
                } else {
                    let x1 = ((x as i32) + 1).min(w32 - 1) as usize;
                    prev[yr * w + x1] as i32
                };
                (int + half + 1) >> 1
            }
        }
    };
    // Half-pel interpolation of the whole column at fractional x: each of the
    // six tap rows is horizontally interpolated at fx, then the 6-tap runs
    // vertically over those values (H.264's separable filter).
    let col_half = |y: usize| -> i32 {
        let y0 = ((y as i32) - 2).clamp(0, h32 - 1) as usize;
        let y1 = ((y as i32) - 1).clamp(0, h32 - 1) as usize;
        let y3 = (y + 1).min(h - 1);
        let y4 = ((y as i32) + 2).clamp(0, h32 - 1) as usize;
        let y5 = ((y as i32) + 3).clamp(0, h32 - 1) as usize;
        let c0 = hx(ix, y0, fx);
        let c1 = hx(ix, y1, fx);
        let c2 = hx(ix, y, fx);
        let c3 = hx(ix, y3, fx);
        let c4 = hx(ix, y4, fx);
        let c5 = hx(ix, y5, fx);
        ((c0 - 5 * c1 + 20 * c2 + 20 * c3 - 5 * c4 + c5 + 16) >> 5).clamp(0, 255)
    };
    // Final vertical step at fractional y: integer/half-pel column for
    // fy=0/2, bilinear quarter between the half-pel column and the adjacent
    // integer row (iy for fy=1, iy+1 for fy=3).
    let v = match fy {
        0 => hx(ix, iy, fx),
        2 => col_half(iy),
        _ => {
            let half = col_half(iy);
            let int = if fy == 1 {
                hx(ix, iy, fx)
            } else {
                let y1 = ((iy as i32) + 1).min(h32 - 1) as usize;
                hx(ix, y1, fx)
            };
            (int + half + 1) >> 1
        }
    };
    v.clamp(0, 255) as u8
}

/// Sample the reference plane with the stream's motion-compensation precision
/// (see `McMode`). The single dispatch point shared by the encoder's motion
/// search, `build_pred` and the decoder, so all three agree by construction.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn mc_sample(
    mode: McMode,
    qpel_6tap: bool,
    prev: &[u8],
    w: usize,
    h: usize,
    px: usize,
    py: usize,
    dx: i32,
    dy: i32,
) -> u8 {
    match mode {
        McMode::Integer => {
            let w32 = w as i32;
            let h32 = h as i32;
            let sx = ((px as i32) + dx).clamp(0, w32 - 1) as usize;
            let sy = ((py as i32) + dy).clamp(0, h32 - 1) as usize;
            prev[sy * w + sx]
        }
        McMode::HalfPel => hpel_sample(prev, w, h, px, py, dx, dy),
        McMode::QuarterPel => qpel_sample(prev, w, h, px, py, dx, dy, qpel_6tap),
    }
}

/// Half-pel bilinear sample of `prev` at output pixel (px, py) shifted by the
/// half-pel displacement (hdx, hdy). Integer part is `hdx>>1` (arithmetic
/// shift = floor for negatives), fractional bit is `hdx&1`; the four integer
/// neighbors are edge-clamped to the plane. Identical integer math on the
/// encoder and decoder sides (and in codec.js), so prediction is bit-exact:
/// ```text
/// fx,fy = 0,0 -> A
///         1,0 -> (A+B+1)>>1      0,1 -> (A+C+1)>>1
///         1,1 -> (A+B+C+D+2)>>2
/// ```
/// This is plain bilinear interpolation (not H.264's 6-tap half-pel filter);
/// cheap and enough for the prototype.
#[inline]
pub(super) fn hpel_sample(
    prev: &[u8],
    w: usize,
    h: usize,
    px: usize,
    py: usize,
    hdx: i32,
    hdy: i32,
) -> u8 {
    let w32 = w as i32;
    let h32 = h as i32;
    let ix = ((px as i32) + (hdx >> 1)).clamp(0, w32 - 1) as usize;
    let iy = ((py as i32) + (hdy >> 1)).clamp(0, h32 - 1) as usize;
    let fx = hdx & 1;
    let fy = hdy & 1;
    if fx == 0 && fy == 0 {
        return prev[iy * w + ix];
    }
    let ix1 = ((ix as i32) + 1).min(w32 - 1) as usize;
    let iy1 = ((iy as i32) + 1).min(h32 - 1) as usize;
    let a = prev[iy * w + ix] as i32;
    let b = prev[iy * w + ix1] as i32;
    let c = prev[iy1 * w + ix] as i32;
    let d = prev[iy1 * w + ix1] as i32;
    let v = match (fx, fy) {
        (1, 0) => (a + b + 1) >> 1,
        (0, 1) => (a + c + 1) >> 1,
        (1, 1) => (a + b + c + d + 2) >> 2,
        _ => unreachable!(),
    };
    v.clamp(0, 255) as u8
}

/// SAD of one 8×8 block against the reference shifted by (dx, dy), sampled
/// with the stream's motion-compensation precision (integer, half-pel
/// bilinear, or quarter-pel 6-tap).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn block_sad_mc(
    cur: &[u8],
    prev: &[u8],
    w: usize,
    h: usize,
    by: usize,
    bx: usize,
    mc: McMode,
    qpel_6tap: bool,
    dx: i32,
    dy: i32,
) -> i32 {
    let mut sad = 0i32;
    for y in 0..8usize {
        for x in 0..8usize {
            let cv = cur[(by * 8 + y) * w + bx * 8 + x] as i32;
            let pv = mc_sample(mc, qpel_6tap, prev, w, h, bx * 8 + x, by * 8 + y, dx, dy) as i32;
            sad += (cv - pv).abs();
        }
    }
    sad
}

/// Refine the best integer motion vector (mx, my) to half-pel precision:
/// score the 9 half-pel displacements around it (2mx+fx, 2my+fy) by
/// interpolated SAD and return the best, in half-pel units. The integer
/// displacement itself (2mx, 2my) is included, so refinement never picks a
/// worse vector than the integer search did.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_hpel(
    cur: &[u8],
    prev: &[u8],
    w: usize,
    h: usize,
    by: usize,
    bx: usize,
    mx: i32,
    my: i32,
) -> (i32, i32) {
    let mut best = (2 * mx, 2 * my);
    let mut best_sad = block_sad_mc(
        cur,
        prev,
        w,
        h,
        by,
        bx,
        McMode::HalfPel,
        true,
        best.0,
        best.1,
    );
    for fy in -HPEL_REFINE..=HPEL_REFINE {
        for fx in -HPEL_REFINE..=HPEL_REFINE {
            if fx == 0 && fy == 0 {
                continue;
            }
            let (hdx, hdy) = (2 * mx + fx, 2 * my + fy);
            let s = block_sad_mc(cur, prev, w, h, by, bx, McMode::HalfPel, true, hdx, hdy);
            if s < best_sad {
                best_sad = s;
                best = (hdx, hdy);
            }
        }
    }
    best
}

/// Refine the best half-pel motion vector (hx, hy), in half-pel units, to
/// quarter-pel precision: scale it to quarter-pel units (2hx+fx, 2hy+fy) and
/// score the 9 surrounding quarter-pel displacements by interpolated SAD,
/// returning the best in quarter-pel units. The half-pel displacement itself
/// is included, so refinement never picks a worse vector than half-pel search
/// did — and because quarter-pel positions are denser, it is a strict
/// superset (tag 7 is never worse than tag 6).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_qpel(
    cur: &[u8],
    prev: &[u8],
    w: usize,
    h: usize,
    by: usize,
    bx: usize,
    hx: i32,
    hy: i32,
) -> (i32, i32) {
    let mut best = (2 * hx, 2 * hy);
    let mut best_sad = block_sad_mc(
        cur,
        prev,
        w,
        h,
        by,
        bx,
        McMode::QuarterPel,
        true,
        best.0,
        best.1,
    );
    for fy in -HPEL_REFINE..=HPEL_REFINE {
        for fx in -HPEL_REFINE..=HPEL_REFINE {
            if fx == 0 && fy == 0 {
                continue;
            }
            let (qdx, qdy) = (2 * hx + fx, 2 * hy + fy);
            let s = block_sad_mc(cur, prev, w, h, by, bx, McMode::QuarterPel, true, qdx, qdy);
            if s < best_sad {
                best_sad = s;
                best = (qdx, qdy);
            }
        }
    }
    best
}
