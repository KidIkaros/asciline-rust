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

/// Adaptive-quantization (tag 5) quant-step multipliers over a denominator of
/// 4, indexed by map value. Index 0 is the COARSEST (flat regions), the last
/// is the FINEST (detail) — mirroring x264 AQ's "spend bits where the eye
/// looks". num = 4 is the identity scale (the tag-4 table).
// Measured on Big Buck Bunny + drone at QF=70: these tables gave the best
// quality-per-byte (2 levels: flat stays at the base table, detail halves its
// step; 4 levels: a log-spaced ladder about the identity). Coarser-than-base
// tables (e.g. [8,2]) shrank the file but cost more PSNR/SSIM than they
// saved — without rate control, fixed-QF AQ is a quality↔size knob.
pub(super) const AQ_NUMS_2: [i64; 2] = [4, 2];
pub(super) const AQ_NUMS_4: [i64; 4] = [6, 4, 3, 2];

/// The quant-step multiplier (over 4) for an AQ map value.
#[inline]
pub(super) fn aq_num(levels: u8, idx: u8) -> i64 {
    match levels {
        2 => AQ_NUMS_2[idx as usize],
        4 => AQ_NUMS_4[idx as usize],
        _ => 4, // identity
    }
}

/// Scale a quant table by `num/4`, rounding to the nearest integer. Both sides
/// of the wire compute this with identical integer math: `floor((m*num+2)/4)`.
/// `m >= 1` and `num >= 2` keep the numerator positive, so floor division is
/// unambiguous across Rust (`div_euclid`) and JS (`Math.floor`).
#[inline]
pub(super) fn scale_qm(qm: &[i64; 64], num: i64) -> [i64; 64] {
    let mut out = [0i64; 64];
    for i in 0..64 {
        out[i] = ((qm[i] * num + 2) / 4).max(1);
    }
    out
}

/// Per-block luma variance (E[x²] − E[x]² over the 8×8 block) — the AQ
/// activity signal. Pure function of the plane, so it is deterministic.
#[inline]
pub(super) fn block_var(y: &[u8], w: usize, by: usize, bx: usize) -> f64 {
    let mut s: i64 = 0;
    let mut s2: i64 = 0;
    for r in 0..8usize {
        let row = (by * 8 + r) * w + bx * 8;
        for x in 0..8usize {
            let v = y[row + x] as i64;
            s += v;
            s2 += v * v;
        }
    }
    let n = 64.0f64;
    let mean = s as f64 / n;
    let mean_sq = s2 as f64 / n;
    (mean_sq - mean * mean).max(0.0)
}

/// Map each luma block to an AQ quant-scale index from its variance, relative
/// to the frame's median block variance `m` (adaptive, deterministic). High
/// variance = detail → finer quant; low variance = flat → coarser quant.
pub(super) fn aq_indices(y: &[u8], w: usize, h: usize, levels: u8) -> Vec<u8> {
    let nbx = w / 8;
    let nby = h / 8;
    let nb = nbx * nby;
    let vars: Vec<f64> = (0..nb)
        .map(|bi| block_var(y, w, bi / nbx, bi % nbx))
        .collect();
    let mut sorted = vars.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = sorted[nb / 2].max(1.0);
    vars.into_iter()
        .map(|v| match levels {
            2 => {
                if v < m {
                    0
                } else {
                    1
                }
            }
            _ => {
                // 4 levels: quartile-ish log-spaced thresholds about the median.
                if v < m / 8.0 {
                    0
                } else if v < m / 2.0 {
                    1
                } else if v < m * 2.0 {
                    2
                } else {
                    3
                }
            }
        })
        .collect()
}

/// Pack per-block AQ indices into `bits`-per-block bytes, MSB-first — the
/// same bit order as the skip mask (1 bit/block), extended to 2 bits for
/// 4-level maps. Identical packing on the JS side (`web/codec.js`).
pub(super) fn pack_aq_map(indices: &[u8], bits: u8) -> Vec<u8> {
    let nbytes = indices.len().div_ceil(8 / bits as usize);
    let mut out = vec![0u8; nbytes];
    for (bi, &idx) in indices.iter().enumerate() {
        let bit = bi * bits as usize;
        let byte = bit >> 3;
        // MSB-first within the byte: a `bits`-wide field ends at bit 7, so
        // shift = 8 - bits - (bit & 7) (bits=1 → 7-(bit&7), the skip-mask order).
        let shift = 8 - bits as usize - (bit & 7);
        out[byte] |= (idx & ((1 << bits) - 1)) << shift;
    }
    out
}

/// Unpack the AQ map byte-wise and return the per-block quant-scale numerator
/// (`num`, denominator 4). Mirrors `pack_aq_map` exactly.
pub(super) fn unpack_aq_map(map: &[u8], nb: usize, levels: u8) -> Vec<i64> {
    let bits = (levels as u32).ilog2() as usize;
    let mask = (1 << bits) - 1;
    (0..nb)
        .map(|bi| {
            let bit = bi * bits;
            let shift = 8 - bits - (bit & 7);
            let idx = (map[bit >> 3] >> shift) & mask as u8;
            aq_num(levels, idx)
        })
        .collect()
}
