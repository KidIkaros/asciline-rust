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

/// any real `.ascf` grid is far below 2048×2048 (the compiler pads to 16).
pub(super) const MAX_GRID_PIXELS: u64 = 1 << 22; // 4,194,304 px

// ────────────────────────────────────────────────────────────────────────────
// Deterministic constants (bit-exact with codec.py / codec.js)
// ────────────────────────────────────────────────────────────────────────────

/// Integer DCT basis `round(F*64)`, row-major 8×8.
pub(super) const MI: [[i64; 8]; 8] = [
    [23, 23, 23, 23, 23, 23, 23, 23],
    [31, 27, 18, 6, -6, -18, -27, -31],
    [30, 12, -12, -30, -30, -12, 12, 30],
    [27, -6, -31, -18, 18, 31, 6, -27],
    [23, -23, -23, 23, 23, -23, -23, 23],
    [18, -31, 6, 27, -27, -6, 31, -18],
    [12, -30, 30, -12, -12, 30, -30, 12],
    [6, -18, 27, -31, 31, -27, 18, -6],
];

/// Standard JPEG zigzag order (spatial index of zigzag position k).
pub(super) const ZZ: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Luma quantization table (JPEG style).
pub(super) const QL_BASE: [i64; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// Chroma quantization table (JPEG style).
pub(super) const QC_BASE: [i64; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// The orthonormal float DCT-II basis `F` (matches `codec.py` `_F` exactly).
pub(super) static DCT_BASIS: std::sync::OnceLock<[[f64; 8]; 8]> = std::sync::OnceLock::new();

pub(super) fn dct_basis() -> &'static [[f64; 8]; 8] {
    DCT_BASIS.get_or_init(|| {
        let mut f = [[0.0f64; 8]; 8];
        for k in 0..8usize {
            let s: f64 = if k == 0 {
                (1.0f64 / 8.0).sqrt()
            } else {
                (2.0f64 / 8.0).sqrt()
            };
            for n in 0..8usize {
                f[k][n] = s * ((2 * n + 1) as f64 * k as f64 * std::f64::consts::PI / 16.0).cos();
            }
        }
        f
    })
}

/// Quality-factor scaled quant tables: `clip(floor((m*S+50)/100), 1, 255)`.
pub(super) fn qtables(qf: i64) -> ([i64; 64], [i64; 64]) {
    let s = if qf < 50 {
        5000.0 / qf as f64
    } else {
        200.0 - 2.0 * qf as f64
    };
    let scl = |m: i64| -> i64 {
        let v = ((m as f64 * s + 50.0) / 100.0).floor() as i64;
        v.clamp(1, 255)
    };
    let mut ql = [0i64; 64];
    let mut qc = [0i64; 64];
    for i in 0..64 {
        ql[i] = scl(QL_BASE[i]);
        qc[i] = scl(QC_BASE[i]);
    }
    (ql, qc)
}

/// `numpy.round` semantics: round-half-to-even (banker's rounding).
#[inline]
pub(super) fn np_round(x: f64) -> f64 {
    if (x - x.trunc()).abs() == 0.5 {
        let f = x.floor();
        if f % 2.0 == 0.0 {
            f
        } else {
            f + 1.0
        }
    } else {
        x.round()
    }
}

/// Integer IDCT: `floor_div(MIT @ C @ MI + 2048, 4096)`.
pub(super) fn idct_int(c: &[[i64; 8]; 8]) -> [[i64; 8]; 8] {
    // tmp[u][x] = sum_v c[u][v] * MI[v][x]
    let mut tmp = [[0i64; 8]; 8];
    for u in 0..8 {
        for x in 0..8 {
            let mut s = 0i64;
            for v in 0..8 {
                s += c[u][v] * MI[v][x];
            }
            tmp[u][x] = s;
        }
    }
    // o[y][x] = sum_u MI[u][y] * tmp[u][x]
    let mut o = [[0i64; 8]; 8];
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0i64;
            for u in 0..8 {
                s += MI[u][y] * tmp[u][x];
            }
            o[y][x] = (s + 2048).div_euclid(4096);
        }
    }
    o
}

// ────────────────────────────────────────────────────────────────────────────
// Encoder
// ────────────────────────────────────────────────────────────────────────────
