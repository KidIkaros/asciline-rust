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

use crate::codec::{
    zlib_decompress, TAG_PROFILE, TAG_PROFILE_AQ, TAG_PROFILE_CAQ, TAG_PROFILE_HPEL,
    TAG_PROFILE_QPEL,
};
use anyhow::{bail, Result};

// Sibling visibility within the profile tree (mechanical split): every child
// sees its siblings; true privacy boundary stays at pub(super).
use super::aq::*;
use super::encoder::*;
use super::motion::*;
use super::quant_dct::*;

// ────────────────────────────────────────────────────────────────────────────
// Decoder (mirrors codec.js `makeProfileDecoder`)
// ────────────────────────────────────────────────────────────────────────────

/// Stateful profile decoder. Messages must arrive in stream order (deltas
/// predict from the previous frame). Returns `(frame_index, BGR bytes)`.
pub struct ProfileDecoder {
    ql: Option<[i64; 64]>,
    qc: Option<[i64; 64]>,
    cur: Option<[Plane; 3]>,
    spare: Option<[Plane; 3]>,
    /// AQ levels signaled by the last tag-5/6/7 keyframe (0 = tag-4 stream).
    aq_levels: u8,
    /// Motion-compensation precision signaled by the last keyframe's tag
    /// (tag 4 = integer, tag 6 = half-pel, tag 7 = quarter-pel).
    mc: McMode,
    /// Quarter-pel interpolation filter for tag 7 (the wire tag does not
    /// carry it — decoders implement the 6-tap filter, the tag-7 spec; the
    /// encoder-side bilinear experiment only changes the ENCODER's search).
    qpel_6tap: bool,
}

impl ProfileDecoder {
    pub fn new() -> ProfileDecoder {
        ProfileDecoder {
            ql: None,
            qc: None,
            cur: None,
            spare: None,
            aq_levels: 0,
            mc: McMode::Integer,
            qpel_6tap: true, // decoders implement the tag-7 spec (6-tap)
        }
    }

    pub fn reset(&mut self) {
        self.ql = None;
        self.qc = None;
        self.cur = None;
        self.spare = None;
        self.aq_levels = 0;
        self.mc = McMode::Integer;
        self.qpel_6tap = true;
    }

    /// Decode one wire message → `(frame_index, full BGR frame)`.
    pub fn decode(&mut self, msg: &[u8]) -> Result<(u32, Vec<u8>)> {
        if msg.len() < 5 {
            bail!("profile message too short");
        }
        let tag = msg[4];
        let idx = u32::from_be_bytes([msg[0], msg[1], msg[2], msg[3]]);
        // Forward-compat guard: refuse anything this decoder does not
        // implement, BEFORE any parsing. Pre-guard, an unknown tag fell
        // through to tag-4 handling (garbled frames or a misleading deep
        // error). When a future tag lands here, bump the range floor.
        if !(TAG_PROFILE..=TAG_PROFILE_CAQ).contains(&tag) {
            bail!("unsupported profile codec tag {tag} (supported: 4-8)");
        }
        let payload = zlib_decompress(&msg[5..])?;
        if payload.is_empty() {
            bail!("profile payload empty");
        }
        let ftype = payload[0];
        let mut off = 1usize;

        if ftype == 0 {
            if payload.len() < 6 {
                bail!("profile keyframe truncated");
            }
            let qf = payload[1] as i64;
            let w = ((payload[2] as usize) << 8) | payload[3] as usize;
            let h = ((payload[4] as usize) << 8) | payload[5] as usize;
            // Reject absurd grids BEFORE allocating planes: a crafted keyframe
            // header previously requested up to 25 GB (65535² × 3 planes × 2
            // buffers), which aborts on OOM. Also require w,h >= 2 and EVEN
            // (both found by fuzzing): the chroma planes are w/2 × h/2, so a
            // 1×N grid has EMPTY chroma planes and an odd w/h leaves the last
            // luma row/column without chroma — either way yuv_to_bgr indexes
            // out of bounds and panics. Real grids are multiples of 16 (the
            // compiler pads).
            if w < 2
                || h < 2
                || !w.is_multiple_of(2)
                || !h.is_multiple_of(2)
                || (w as u64) * (h as u64) > MAX_GRID_PIXELS
            {
                bail!("profile grid {w}x{h} out of bounds");
            }
            // Tags 5-8 keyframes carry one extra header byte: the AQ level
            // count. Tag 5 pushes it only when AQ is on (2|4); tags 6-8 always
            // carry it (0 = luma AQ off) so parsing is unambiguous. Under tag
            // 8 the byte describes LUMA; chroma maps are implied by the tag.
            self.aq_levels = if tag == TAG_PROFILE_AQ
                || tag == TAG_PROFILE_HPEL
                || tag == TAG_PROFILE_QPEL
                || tag == TAG_PROFILE_CAQ
            {
                if payload.len() < 7 {
                    bail!("profile AQ keyframe truncated");
                }
                let lv = payload[6];
                // Only the levels the encoder can emit are accepted: tag 5
                // carries 2|4, tags 6/7 additionally carry 0 (AQ off).
                // Anything else (e.g. 1, which would make log2(levels) = 0
                // and divide by zero in the map unpacker) is a clean bail,
                // not a panic.
                if tag == TAG_PROFILE_AQ {
                    if lv != 2 && lv != 4 {
                        bail!("profile AQ levels {lv} out of bounds (2 or 4)");
                    }
                } else if lv != 0 && lv != 2 && lv != 4 {
                    bail!("profile AQ levels {lv} out of bounds (0, 2 or 4)");
                }
                off = 7;
                lv
            } else {
                off = 6;
                0
            };
            self.mc = match tag {
                TAG_PROFILE_CAQ | TAG_PROFILE_QPEL => McMode::QuarterPel,
                TAG_PROFILE_HPEL => McMode::HalfPel,
                _ => McMode::Integer,
            };
            let (ql, qc) = qtables(qf);
            self.ql = Some(ql);
            self.qc = Some(qc);
            let need_alloc = match &self.cur {
                Some(p) => p[0].w != w || p[0].h != h,
                None => true,
            };
            if need_alloc {
                let cw = w / 2;
                let ch = h / 2;
                let mk = || [Plane::new(w, h), Plane::new(cw, ch), Plane::new(cw, ch)];
                self.cur = Some(mk());
                self.spare = Some(mk());
            }
        } else if self.cur.is_none() {
            bail!("profile inter frame before any keyframe");
        }

        // ping-pong: decode into a copy of the current planes
        let cur = self.cur.as_mut().unwrap();
        let spare = self.spare.as_mut().unwrap();
        for i in 0..3 {
            spare[i].buf.copy_from_slice(&cur[i].buf);
        }
        // Luma AQ via the header levels; chroma AQ (2-level, own packed map)
        // only under tag 8. Sub-pixel motion likewise applies to the luma
        // plane only (the plane that carries motion vectors).
        let frame_aq = if tag == TAG_PROFILE_AQ
            || tag == TAG_PROFILE_HPEL
            || tag == TAG_PROFILE_QPEL
            || tag == TAG_PROFILE_CAQ
        {
            self.aq_levels
        } else {
            0
        };
        for pi in 0..3usize {
            let qm = if pi == 0 {
                self.ql.as_ref().unwrap()
            } else {
                self.qc.as_ref().unwrap()
            };
            let aq = if pi == 0 {
                frame_aq
            } else if tag == TAG_PROFILE_CAQ {
                2
            } else {
                0
            };
            off = dec_plane(
                &payload,
                off,
                &cur[pi],
                &mut spare[pi],
                ftype,
                pi == 0,
                if pi == 0 { self.mc } else { McMode::Integer },
                self.qpel_6tap,
                qm,
                aq,
            )?;
        }
        std::mem::swap(&mut self.cur, &mut self.spare);

        let c = self.cur.as_ref().unwrap();
        let frame = yuv_to_bgr(&c[0].buf, &c[1].buf, &c[2].buf, c[0].w, c[0].h);
        Ok((idx, frame))
    }
}

impl Default for ProfileDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Decode one plane into `out` (predicted from `cur`). Returns the new offset.
#[allow(clippy::too_many_arguments)]
pub(super) fn dec_plane(
    data: &[u8],
    mut off: usize,
    cur: &Plane,
    out: &mut Plane,
    ftype: u8,
    use_mv: bool,
    mc: McMode,
    qpel_6tap: bool,
    qm: &[i64; 64],
    aq_levels: u8,
) -> Result<usize> {
    let w = cur.w;
    let h = cur.h;
    let nbx = w / 8;
    let nby = h / 8;
    let nb = nbx * nby;

    // Tag-5 AQ map (luma only): `log2(levels)` bits per block, MSB-first,
    // preceding the skip mask. Unpacked once into per-block quant numerators.
    // `levels` is validated at the keyframe header (2 or 4), but guard the
    // division anyway so a crafted `dec_plane` call can never panic.
    let aq_nums: Vec<i64> = if aq_levels == 2 || aq_levels == 4 {
        let bits = (aq_levels as u32).ilog2() as usize;
        let nbytes = nb.div_ceil(8 / bits);
        if off + nbytes > data.len() {
            bail!("profile plane truncated (AQ map)");
        }
        let nums = unpack_aq_map(&data[off..off + nbytes], nb, aq_levels);
        off += nbytes;
        nums
    } else {
        Vec::new()
    };

    let skip: Option<&[u8]> = if ftype == 1 {
        let mb = nb.div_ceil(8);

        if off + mb > data.len() {
            bail!("profile plane truncated (skip mask)");
        }
        let s = &data[off..off + mb];
        off += mb;
        Some(s)
    } else {
        None
    };

    let mut bi = 0usize;
    let mut dc_pred: i64 = 0;
    let mut z = [0i64; 64];
    let mut c = [0i64; 64];

    for by in 0..nby {
        for bx in 0..nbx {
            if let Some(s) = skip {
                if (s[bi >> 3] & (0x80 >> (bi & 7))) != 0 {
                    bi += 1;
                    continue;
                }
            }

            // Per-block scaled quant table (AQ) — identical integer math to the
            // encoder's and the JS decoder's.
            let num = if aq_levels > 0 { aq_nums[bi] } else { 4 };
            let qm_b: [i64; 64];
            let qm_ref: &[i64; 64] = if num == 4 {
                qm
            } else {
                qm_b = scale_qm(qm, num);
                &qm_b
            };

            let (mut dx, mut dy) = (0i32, 0i32);
            if ftype == 1 && use_mv {
                if off + 2 > data.len() {
                    bail!("profile plane truncated (motion vector)");
                }
                dx = data[off] as i8 as i32;
                dy = data[off + 1] as i8 as i32;
                off += 2;
            }

            if off >= data.len() {
                bail!("profile plane truncated (block header)");
            }
            let n_pairs = data[off] as usize;
            off += 1;

            z.fill(0);
            let mut pos = 0usize;
            let mut last_nz: i32 = -1;
            for _ in 0..n_pairs {
                if off + 3 > data.len() {
                    bail!("profile plane truncated (pair)");
                }
                let run = data[off] as usize;
                let v = i16::from_le_bytes([data[off + 1], data[off + 2]]);
                off += 3;
                pos += run;
                if pos >= 64 {
                    bail!("profile pair run out of zigzag bounds");
                }
                z[pos] = v as i64;
                last_nz = pos as i32;
                pos += 1;
            }

            // DC DPCM
            z[0] += dc_pred;
            dc_pred = z[0];

            if last_nz <= 0 {
                // DC-only block: IDCT collapses to a flat value
                let flat = (529 * (z[0] * qm_ref[0]) + 2048).div_euclid(4096);
                for y in 0..8 {
                    for x in 0..8 {
                        let pred = if ftype == 0 {
                            128
                        } else if use_mv {
                            mc_sample(
                                mc,
                                qpel_6tap,
                                &cur.buf,
                                w,
                                h,
                                bx * 8 + x,
                                by * 8 + y,
                                dx,
                                dy,
                            ) as i64
                        } else {
                            cur.buf[(by * 8 + y) * w + bx * 8 + x] as i64
                        };
                        out.buf[(by * 8 + y) * w + bx * 8 + x] = (pred + flat).clamp(0, 255) as u8;
                    }
                }
            } else {
                // de-zigzag: c[spatial] = z[zigzag] * qm[spatial]
                for k in 0..64usize {
                    c[ZZ[k]] = z[k] * qm_ref[ZZ[k]];
                }
                let mut cm = [[0i64; 8]; 8];
                for y in 0..8 {
                    for x in 0..8 {
                        cm[y][x] = c[y * 8 + x];
                    }
                }
                let idct = idct_int(&cm);
                for y in 0..8 {
                    for x in 0..8 {
                        let pred = if ftype == 0 {
                            128
                        } else if use_mv {
                            mc_sample(
                                mc,
                                qpel_6tap,
                                &cur.buf,
                                w,
                                h,
                                bx * 8 + x,
                                by * 8 + y,
                                dx,
                                dy,
                            ) as i64
                        } else {
                            cur.buf[(by * 8 + y) * w + bx * 8 + x] as i64
                        };
                        out.buf[(by * 8 + y) * w + bx * 8 + x] =
                            (pred + idct[y][x]).clamp(0, 255) as u8;
                    }
                }
            }
            bi += 1;
        }
    }
    Ok(off)
}

use super::yuv_to_bgr;
