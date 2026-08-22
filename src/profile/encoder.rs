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
    zlib_compress, TAG_PROFILE, TAG_PROFILE_AQ, TAG_PROFILE_CAQ, TAG_PROFILE_HPEL, TAG_PROFILE_QPEL,
};
use crate::quality::{psnr, ssim, QualityStats};
use rayon::prelude::*;

// Sibling visibility within the profile tree (mechanical split): every child
// sees its siblings; true privacy boundary stays at pub(super).
use super::aq::*;
use super::motion::*;
use super::quant_dct::*;

/// One planar buffer (w×h bytes).
pub(super) struct Plane {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) buf: Vec<u8>,
}

impl Plane {
    pub(super) fn new(w: usize, h: usize) -> Plane {
        Plane {
            w,
            h,
            buf: vec![0u8; w * h],
        }
    }
}

/// Motion-compensation precision, signaled by the wire tag (4 = integer,
/// 6 = half-pel, 7 = quarter-pel). Only the luma plane carries motion
/// vectors, so only its reference is interpolated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum McMode {
    /// Tag 4: integer-pixel motion vectors, no interpolation.
    Integer,
    /// Tag 6: half-pel units, bilinear reference interpolation.
    HalfPel,
    /// Tag 7: quarter-pel units, H.264 6-tap + bilinear interpolation.
    QuarterPel,
}

/// Stateful lossy DCT profile encoder. Frames are `w*h*3` BGR bytes.
pub struct ProfileEncoder {
    pub w: usize,
    pub h: usize,
    pub qf: u8,
    pub dz: f64,
    pub skip_t: f64,
    /// Adaptive quantization (tag 5): per-block quant-scale levels for the
    /// luma plane, 0 = off (tag 4, bit-exact original). `2` and `4` select
    /// two- and four-level maps derived from each block's luma variance —
    /// flat blocks quantize coarser, detail blocks finer (x264-style AQ).
    pub aq_levels: u8,
    /// Chroma adaptive quantization (tag 8): per-plane 2-level maps for U
    /// and V derived from each block's own chroma variance. Requires the
    /// quarter-pel path (tag 8 is defined as tag 7 + chroma AQ). `false`
    /// preserves byte-exact tag 4-7 output.
    pub caq: bool,
    /// Motion search radius (integer pixels, ±N). Larger radii help smooth
    /// pans/zooms (e.g. drone footage); ±3 matches codec.py.
    pub r_search: i32,
    /// Rate-distortion λ for motion-vector selection. `0.0` = pure SAD (the
    /// original behavior); `> 0` enables SAD-prefilter + RDO refinement
    /// (SATD distortion + coefficient-count rate), which trades a little
    /// encode time for fewer bits at the same distortion.
    pub rdo_lambda: f64,
    /// Half-pixel motion compensation (tag 6): the motion search refines the
    /// best integer vector to half-pel precision and the decoder interpolates
    /// the luma reference bilinearly. A strict superset of integer motion
    /// (even half-pel displacements are plain integer shifts), so it never
    /// hurts — but requires a decoder that knows tag 6.
    pub hpel: bool,
    /// Quarter-pixel motion compensation (tag 7): the motion search refines
    /// through half-pel to quarter-pel precision and the decoder interpolates
    /// the luma reference at quarter-pel positions. A strict superset of
    /// half-pel (every half-pel displacement is representable in quarter-pel
    /// units), so the search is never worse. When set, wins over `hpel` for
    /// tag selection. The interpolation filter is `qpel_6tap` (H.264's 6-tap
    /// half-pel + bilinear quarter-pel); `false` selects plain bilinear at
    /// quarter precision (the tag-6 filter extended), which rings less on
    /// low-resolution grids.
    pub qpel: bool,
    /// Interpolation filter for quarter-pel motion (tag 7): `true` = H.264's
    /// 6-tap half-pel filter (`(A-5B+20C+20D-5E+F+16)>>5`); `false` = plain
    /// bilinear at quarter precision. Both are strict supersets of half-pel
    /// (the search picks the best vector either way); measured, the 6-tap is
    /// sharper but can ring on tiny grids — see `--profile` docs.
    pub qpel_6tap: bool,
    pub level: u32,
    /// Scene-cut detection: mean absolute luma deviation vs the previous
    /// reconstruction above which an inter frame is re-encoded as a keyframe.
    /// 0.0 = disabled (the original fixed every-48-frames schedule).
    pub scene_cut_mad: f64,
    /// Collect per-frame PSNR/SSIM statistics (the quality report). This is
    /// the dominant cost of an enabled report (~60% of compile time), so
    /// `asciline-compile --no-quality` turns it off to truly skip it — the
    /// wire output is unaffected either way.
    pub collect_stats: bool,
    /// Rate control (`asciline-compile --target-size`): per-keyframe QF
    /// schedule. When set, keyframe `k` (in emission order) is encoded with
    /// `schedule[k]` instead of `qf`, and the inter frames that follow it
    /// inherit that QF until the next keyframe. Wire-compatible: keyframes
    /// already self-describe their QF (`payload[1]`), so each GOP simply
    /// carries its own quant tables and any decoder plays the stream.
    pub qf_schedule: Option<Vec<u8>>,
    /// Rate control: frame indices that MUST be keyframes, in addition to the
    /// every-48 schedule. Used to reproduce a probe pass's scene-cut grid
    /// exactly across rate-control passes (a changed QF changes the
    /// reconstruction, which would otherwise shift scene-cut positions and
    /// desync the QF schedule). When set, scene-cut detection is suppressed
    /// so the grid — and therefore the schedule alignment — is stable.
    pub force_keyframes: Option<Vec<u32>>,
    /// Rate-control probe: when true, record every keyframe's frame index and
    /// the wire size of each GOP (keyframe + its inter frames) so the CLI can
    /// build a per-GOP QF schedule from a first pass. Off for normal compiles
    /// (a couple of pushes per frame — negligible, but keep the default
    /// library behavior identical).
    pub probe: bool,
    /// Keyframes emitted so far — the index into `qf_schedule`.
    kf_count: u32,
    /// Probe results (see `probe`): frame indices of keyframes this pass.
    pub probe_keyframes: Vec<u32>,
    /// Probe results: wire bytes per GOP (4-byte length prefix + message,
    /// exactly what the container writes), aligned with `probe_keyframes`.
    pub probe_gop_sizes: Vec<u64>,
    prev: Option<[Plane; 3]>,
    n: u32,
    /// Per-frame PSNR/SSIM of the lossy reconstruction vs the source.
    stats: QualityStats,
}

impl ProfileEncoder {
    pub fn new(w: usize, h: usize, qf: u8) -> ProfileEncoder {
        ProfileEncoder::new_with(w, h, qf, DEFAULT_DZ, DEFAULT_SKIP_T, 6)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with(
        w: usize,
        h: usize,
        qf: u8,
        dz: f64,
        skip_t: f64,
        level: u32,
    ) -> ProfileEncoder {
        assert!(
            w.is_multiple_of(16) && h.is_multiple_of(16),
            "profile requires cols and rows multiples of 16 (compiler pads)"
        );
        ProfileEncoder {
            w,
            h,
            qf,
            dz,
            skip_t,
            aq_levels: 0, // off by default: tag 4, bit-exact original behavior
            caq: false,   // off by default: tags 4-7, bit-exact original behavior
            r_search: DEFAULT_R_SEARCH,
            rdo_lambda: 0.0,
            hpel: false,     // off by default: tag 4/5, bit-exact original behavior
            qpel: false,     // off by default (compile tool enables it: tag 7)
            qpel_6tap: true, // H.264 6-tap by default (the tag-7 spec)
            level,
            scene_cut_mad: 0.0, // disabled by default: bit-exact original behavior
            collect_stats: true,
            qf_schedule: None,
            force_keyframes: None,
            probe: false,
            kf_count: 0,
            probe_keyframes: Vec::new(),
            probe_gop_sizes: Vec::new(),
            prev: None,
            n: 0,
            stats: QualityStats::new(),
        }
    }

    pub fn reset(&mut self) {
        self.prev = None;
        self.n = 0;
        self.kf_count = 0;
        self.probe_keyframes.clear();
        self.probe_gop_sizes.clear();
        self.stats = QualityStats::new();
    }

    /// Running reconstruction-quality statistics (PSNR/SSIM vs the source).
    pub fn stats(&self) -> &QualityStats {
        &self.stats
    }

    /// Encode one BGR frame → `(wire message, shown BGR bytes)`.
    pub fn encode(&mut self, frame_bgr: &[u8]) -> (Vec<u8>, Vec<u8>) {
        assert_eq!(
            frame_bgr.len(),
            self.w * self.h * 3,
            "profile frame size mismatch"
        );

        // ── RGB → YUV 4:2:0 (float32 math, bit-exact with codec.py) ──
        let w = self.w;
        let h = self.h;
        let cw = w / 2;
        let ch = h / 2;

        let mut y = vec![0u8; w * h];
        let mut cb = vec![0u8; cw * ch];
        let mut cr = vec![0u8; cw * ch];

        // Luma: one f32 left-fold per pixel — parallel over pixels (each output
        // depends only on its own input, so results are bit-identical to serial).
        y.par_iter_mut().enumerate().for_each(|(i, out)| {
            let b = frame_bgr[i * 3] as f32;
            let g = frame_bgr[i * 3 + 1] as f32;
            let r = frame_bgr[i * 3 + 2] as f32;
            let v = (0.299 * r + 0.587 * g) + 0.114 * b; // left fold in f32
            *out = (v.clamp(0.0, 255.0)) as u8;
        });

        // Chroma: each 2×2 block is independent — parallel over blocks. Each
        // pixel computes its own (cb, cr) pair, collected in order (bit-exact
        // vs the serial loop).
        let chroma: Vec<(u8, u8)> = (0..ch * cw)
            .into_par_iter()
            .map(|k| {
                let cy = k / cw;
                let cx = k % cw;
                // 2×2 block (C-order: y0x0, y0x1, y1x0, y1x1). numpy's mean over
                // the 2×2 uses pairwise summation: ((a+b)+(c+d))/4 — match it
                // bit-for-bit with the same association in f32.
                let mut acc_cb = [0.0f32; 4];
                let mut acc_cr = [0.0f32; 4];
                for (i, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
                    .iter()
                    .enumerate()
                {
                    let idx = ((cy * 2 + dy) * w + (cx * 2 + dx)) * 3;
                    let b = frame_bgr[idx] as f32;
                    let g = frame_bgr[idx + 1] as f32;
                    let r = frame_bgr[idx + 2] as f32;
                    acc_cb[i] = (128.0 - 0.168736 * r) - 0.331264 * g + 0.5 * b;
                    acc_cr[i] = (128.0 + 0.5 * r) - 0.418688 * g - 0.081312 * b;
                }
                let sum_cb = (acc_cb[0] + acc_cb[1]) + (acc_cb[2] + acc_cb[3]);
                let sum_cr = (acc_cr[0] + acc_cr[1]) + (acc_cr[2] + acc_cr[3]);
                (
                    ((sum_cb / 4.0).clamp(0.0, 255.0)) as u8,
                    ((sum_cr / 4.0).clamp(0.0, 255.0)) as u8,
                )
            })
            .collect();
        for (k, (c, r)) in chroma.into_iter().enumerate() {
            cb[k] = c;
            cr[k] = r;
        }

        // ── keyframe vs inter ──
        let mut ftype: u8 = if self.prev.is_none() || self.n.is_multiple_of(KEY) {
            0
        } else {
            1
        };
        // Scene-cut detection: if the luma barely resembles the previous
        // reconstruction, motion prediction is worthless — re-encode the frame
        // as a fresh keyframe (self-describing, so every decoder handles it).
        // Suppressed when a force-keyframe grid is in effect (rate control
        // reproduces a probe pass's grid exactly, so the QF schedule stays
        // aligned — an extra scene-cut keyframe would shift every subsequent
        // schedule entry).
        if ftype == 1 && self.force_keyframes.is_none() && self.scene_cut_mad > 0.0 {
            let prev_y = &self.prev.as_ref().unwrap()[0].buf;
            if mad(&y, prev_y) > self.scene_cut_mad {
                ftype = 0;
            }
        }
        // Rate control: force the probe pass's keyframe grid.
        if ftype == 1 {
            if let Some(force) = &self.force_keyframes {
                if force.binary_search(&self.n).is_ok() {
                    ftype = 0;
                }
            }
        }
        // Rate control: keyframe `k` encodes with `qf_schedule[k]` (falling
        // back to `qf` when the schedule is shorter), and the inter frames
        // that follow keep that QF until the next keyframe.
        if ftype == 0 {
            if let Some(sched) = &self.qf_schedule {
                if let Some(&q) = sched.get(self.kf_count as usize) {
                    self.qf = q.clamp(1, 100);
                }
            }
            self.kf_count += 1;
        }

        let (ql, qc) = qtables(self.qf as i64);
        let planes = [y, cb, cr];

        // Tag 5 (AQ) prep: per-block quant-scale map for the luma plane, packed
        // MSB-first. Deterministic — a pure function of the luma plane.
        let aq: (u8, Option<Vec<u8>>) = if self.aq_levels > 0 {
            let idxs = aq_indices(&planes[0], w, h, self.aq_levels);
            let bits = (self.aq_levels as u32).ilog2() as u8;
            (self.aq_levels, Some(pack_aq_map(&idxs, bits)))
        } else {
            (0, None)
        };
        // Tag 8 (chroma AQ): one packed 2-level map per chroma plane, from
        // that plane's own variance vs its median block — the direct chroma
        // analogue of the luma classifier above.
        let caq_maps: [Option<Vec<u8>>; 2] = if self.caq {
            [
                Some(pack_aq_map(&aq_indices(&planes[1], cw, ch, 2), 1)),
                Some(pack_aq_map(&aq_indices(&planes[2], cw, ch, 2), 1)),
            ]
        } else {
            [None, None]
        };

        let mut payload: Vec<u8> = Vec::new();
        payload.push(ftype);
        if ftype == 0 {
            // keyframe self-describes: [QF][cols u16][rows u16][aq_levels?]
            // Tag 5 pushes the byte only when AQ is on; tags 6/7 ALWAYS push
            // it (0 when off) so the decoder never has to guess whether the
            // sub-pel header carries it.
            payload.push(self.qf);
            payload.extend_from_slice(&(w as u16).to_be_bytes());
            payload.extend_from_slice(&(h as u16).to_be_bytes());
            if aq.0 > 0 || self.hpel || self.qpel || self.caq {
                payload.push(aq.0);
            }
        }

        let mut recons: [Plane; 3] = [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)];
        for pi in 0..3usize {
            let (pw, ph) = if pi == 0 { (w, h) } else { (cw, ch) };
            let qm = if pi == 0 { &ql } else { &qc };
            let prev_plane = if ftype == 1 {
                Some(&self.prev.as_ref().unwrap()[pi])
            } else {
                None
            };
            // Luma uses the tag-5 AQ machinery; chroma joins only under
            // tag 8 with its own per-plane packed map.
            let (al, am) = if pi == 0 {
                (aq.0, aq.1.as_deref())
            } else if self.caq {
                (2, caq_maps[pi - 1].as_deref())
            } else {
                (0, None)
            };
            // Sub-pixel motion applies to the luma plane only (the same plane
            // that carries motion vectors) — chroma stays co-located.
            let mc = if pi == 0 && self.qpel {
                McMode::QuarterPel
            } else if pi == 0 && self.hpel {
                McMode::HalfPel
            } else {
                McMode::Integer
            };
            let (body, rec) = enc_plane(
                &planes[pi],
                prev_plane,
                pw,
                ph,
                ftype,
                pi == 0,
                mc,
                self.qpel_6tap,
                qm,
                self.dz,
                self.skip_t,
                self.r_search,
                self.rdo_lambda,
                al,
                am,
            );
            payload.extend_from_slice(&body);
            recons[pi] = rec;
        }

        let z = zlib_compress(&payload, self.level);
        let mut msg = Vec::with_capacity(5 + z.len());
        msg.extend_from_slice(&self.n.to_be_bytes());
        // Tags 6/7 (sub-pel motion) subsume tag 5 (their keyframe header
        // layout is identical, including the always-present aq_levels byte);
        // when none are on we emit tag 5 (AQ) or the plain tag 4 for full
        // compat. qpel wins over hpel when both are set (a strict superset —
        // quarter-pel units represent every half-pel vector).
        msg.push(if self.caq {
            TAG_PROFILE_CAQ
        } else if self.qpel {
            TAG_PROFILE_QPEL
        } else if self.hpel {
            TAG_PROFILE_HPEL
        } else if aq.0 > 0 {
            TAG_PROFILE_AQ
        } else {
            TAG_PROFILE
        });
        msg.extend_from_slice(&z);

        // Rate-control probe: record this GOP's wire size. The container
        // writes a 4-byte length prefix before each message, so account it
        // exactly as the file will.
        if self.probe {
            let sz = (msg.len() as u64) + 4;
            if ftype == 0 {
                self.probe_keyframes.push(self.n);
                self.probe_gop_sizes.push(sz);
            } else if let Some(g) = self.probe_gop_sizes.last_mut() {
                *g += sz;
            }
        }

        self.prev = Some(recons);

        let shown = yuv_to_bgr(
            &self.prev.as_ref().unwrap()[0].buf,
            &self.prev.as_ref().unwrap()[1].buf,
            &self.prev.as_ref().unwrap()[2].buf,
            w,
            h,
        );

        // Quality report: luma source vs luma reconstruction (the signal the
        // DCT actually transforms), plus the full displayed BGR vs the source.
        // `self.n` is still THIS frame's index here (incremented below).
        // Skipped entirely when `collect_stats` is off (`--no-quality`): the
        // SSIM is the single biggest per-frame cost, so this is what makes
        // the flag actually skip the work, not just the printed report.
        if self.collect_stats {
            let src_y = &planes[0];
            let rec_y = &self.prev.as_ref().unwrap()[0].buf;
            self.stats.push(
                self.n as u64,
                psnr(src_y, rec_y),
                ssim(src_y, rec_y, w, h),
                psnr(frame_bgr, &shown),
            );
        }
        self.n += 1;

        (msg, shown)
    }
}

/// Scene-cut keyframe threshold: when the mean absolute luma deviation between
/// the source frame and the previous reconstruction exceeds this (0-255 scale),
/// motion prediction is useless and the frame is encoded as a fresh keyframe.
/// The compiler enables this; `ProfileEncoder::new` keeps the original
/// fixed-schedule behavior (0.0 disables detection) for bit-exact parity.
pub const SCENE_CUT_MAD: f64 = 40.0;
/// Residual + forward DCT + dead-zone quantize for one block against a given
/// predictor. Returns the SSE (distortion), the quantized coefficient matrix
/// (for DC DPCM + zigzag RLE) and the count of non-zero coefficients — a
/// first-order rate estimate used by rate-distortion vector selection.
#[inline]
pub(super) fn dct_quant(
    cur_b: &[[f64; 8]; 8],
    pred: &[[f64; 8]; 8],
    qm: &[i64; 64],
    dz: f64,
    f: &[[f64; 8]; 8],
) -> (f64, [[i64; 8]; 8], u32) {
    let mut resid = [[0f64; 8]; 8];
    let mut sse = 0f64;
    for y in 0..8 {
        for x in 0..8 {
            let d = cur_b[y][x] - pred[y][x];
            resid[y][x] = d;
            sse += d * d;
        }
    }

    // forward DCT: tmp = F @ resid; t = tmp @ Fᵀ
    let mut tmp = [[0f64; 8]; 8];
    for k in 0..8 {
        for n in 0..8 {
            let mut s = 0.0;
            for m in 0..8 {
                s += f[k][m] * resid[m][n];
            }
            tmp[k][n] = s;
        }
    }
    let mut t = [[0f64; 8]; 8];
    for k in 0..8 {
        for v in 0..8 {
            let mut s = 0.0;
            for m in 0..8 {
                s += tmp[k][m] * f[v][m];
            }
            t[k][v] = s;
        }
    }

    // quantize with dead-zone
    let mut cq = [[0i64; 8]; 8];
    let mut nnz = 0u32;
    for y in 0..8 {
        for x in 0..8 {
            let tv = t[y][x] / qm[y * 8 + x] as f64;
            let q = if tv.abs() < dz { 0.0 } else { np_round(tv) };
            let qi = q as i64;
            cq[y][x] = qi;
            if qi != 0 {
                nnz += 1;
            }
        }
    }
    (sse, cq, nnz)
}

/// Sum of absolute Hadamard-transformed differences (SATD) for one 8×8 block
/// against a predictor. The 8×8 Hadamard is separable with ±1 coefficients
/// (no multiplies); SATD predicts coefficient survival under quantization
/// better than SAD/SSE, which is why codecs use it in the motion/mode-decision
/// ladder (x264: SAD → SATD → RD). The transform scale is absorbed by the
/// RDO lambda.
#[inline]
pub(super) fn satd8(cur_b: &[[f64; 8]; 8], pred: &[[f64; 8]; 8]) -> f64 {
    // Hadamard H8 (Sylvester construction), entries ±1.
    const H: [[i64; 8]; 8] = [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, -1, 1, -1, 1, -1, 1, -1],
        [1, 1, -1, -1, 1, 1, -1, -1],
        [1, -1, -1, 1, 1, -1, -1, 1],
        [1, 1, 1, 1, -1, -1, -1, -1],
        [1, -1, 1, -1, -1, 1, -1, 1],
        [1, 1, -1, -1, -1, -1, 1, 1],
        [1, -1, -1, 1, -1, 1, 1, -1],
    ];
    let mut r = [[0f64; 8]; 8];
    for y in 0..8 {
        for x in 0..8 {
            r[y][x] = cur_b[y][x] - pred[y][x];
        }
    }
    // tmp = H @ r
    let mut tmp = [[0f64; 8]; 8];
    for k in 0..8 {
        for n in 0..8 {
            let mut s = 0.0;
            for m in 0..8 {
                s += H[k][m] as f64 * r[m][n];
            }
            tmp[k][n] = s;
        }
    }
    // t = tmp @ Hᵀ; sum |t| / 64
    let mut sum = 0.0;
    for k in 0..8 {
        for v in 0..8 {
            let mut s = 0.0;
            for m in 0..8 {
                s += tmp[k][m] * H[v][m] as f64;
            }
            sum += s.abs();
        }
    }
    sum / 64.0
}

/// Compute one block's motion vector, quantized coefficients, skip decision
/// and reconstruction. A pure function of the block's inputs (current plane,
/// previous reconstruction, quant table) — every block is independent, so
/// this runs in parallel; results are bit-identical to the serial loop.
#[allow(clippy::too_many_arguments)]
pub(super) fn enc_block(
    cur: &[u8],
    prev: Option<&Plane>,
    w: usize,
    h: usize,
    by: usize,
    bx: usize,
    ftype: u8,
    use_mv: bool,
    mc: McMode,
    qpel_6tap: bool,
    qm: &[i64; 64],
    dz: f64,
    skip_t: f64,
    f: &[[f64; 8]; 8],
    r_search: i32,
    rdo_lambda: f64,
    aq_num: i64,
) -> BlockEnc {
    // AQ (tag 5): scale this block's quant table by aq_num/4. num = 4 is the
    // identity (tag-4 table), so the tag-4 path takes the zero-cost branch.
    let qm_b: [i64; 64];
    let qm_ref: &[i64; 64] = if aq_num == 4 {
        qm
    } else {
        qm_b = scale_qm(qm, aq_num);
        &qm_b
    };

    // current block as f64
    let mut cur_b = [[0f64; 8]; 8];
    for y in 0..8 {
        for x in 0..8 {
            cur_b[y][x] = cur[(by * 8 + y) * w + bx * 8 + x] as f64;
        }
    }

    // motion search (luma inter only): scan dy outer, dx inner, (0,0)
    // preferred on ties. When RDO is enabled, rank every candidate by SAD
    // first, keep the lowest K, then refine with a full DCT + quantize +
    // rate cost so the vector minimizes distortion + λ·bits, not just SAD.
    // Sub-pixel motion (tags 6/7) refines the integer winner(s) through the
    // half-pel (then quarter-pel) ladder with the interpolated SAD, so smooth
    // motion lands on the true minimum; the ladder includes the previous
    // stage's winner, so refinement never picks a worse vector.
    let mut mvx: i32 = 0;
    let mut mvy: i32 = 0;
    let subpel = matches!(mc, McMode::HalfPel | McMode::QuarterPel);
    if ftype == 1 && use_mv {
        let prev_buf = &prev.as_ref().unwrap().buf;
        if rdo_lambda > 0.0 {
            let n = (2 * r_search + 1) as usize;
            let mut cands: Vec<(i32, i32, i32)> = Vec::with_capacity(n * n);
            for dy in -r_search..=r_search {
                for dx in -r_search..=r_search {
                    let s = block_sad(cur, prev_buf, w, h, by, bx, dx, dy);
                    cands.push((dx, dy, s));
                }
            }
            cands.sort_by_key(|&(_, _, s)| s);
            cands.truncate(RDO_K);
            // Sub-pel: expand each integer candidate through the refinement
            // ladder so the RD cost sees sub-pixel vectors too.
            if subpel {
                let refined: Vec<(i32, i32)> = cands
                    .iter()
                    .map(|&(dx, dy, _)| {
                        let (hdx, hdy) = refine_hpel(cur, prev_buf, w, h, by, bx, dx, dy);
                        if mc == McMode::QuarterPel {
                            refine_qpel(cur, prev_buf, w, h, by, bx, hdx, hdy)
                        } else {
                            (hdx, hdy)
                        }
                    })
                    .collect();
                cands.extend(refined.into_iter().map(|(dx, dy)| (dx, dy, 0)));
            }
            let mut best_cost = f64::INFINITY;
            for (dx, dy, _) in cands {
                let pred = build_pred(prev, w, h, by, bx, ftype, use_mv, mc, qpel_6tap, dx, dy);
                let (_, _, nnz) = dct_quant(&cur_b, &pred, qm_ref, dz, f);
                // SATD distortion + rate: 1 (n_pairs) + 3 × nnz (run + 2-byte
                // value per pair); the MV bytes are constant across candidates.
                let satd = satd8(&cur_b, &pred);
                let cost = satd + rdo_lambda * (3 * nnz + 1) as f64;
                if cost < best_cost {
                    best_cost = cost;
                    mvx = dx;
                    mvy = dy;
                }
            }
        } else {
            let mut best = block_sad(cur, prev_buf, w, h, by, bx, 0, 0);
            for dy in -r_search..=r_search {
                for dx in -r_search..=r_search {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let s = block_sad(cur, prev_buf, w, h, by, bx, dx, dy);
                    if s < best {
                        best = s;
                        mvx = dx;
                        mvy = dy;
                    }
                }
            }
            if subpel {
                let (hdx, hdy) = refine_hpel(cur, prev_buf, w, h, by, bx, mvx, mvy);
                if mc == McMode::QuarterPel {
                    let (qdx, qdy) = refine_qpel(cur, prev_buf, w, h, by, bx, hdx, hdy);
                    mvx = qdx;
                    mvy = qdy;
                } else {
                    mvx = hdx;
                    mvy = hdy;
                }
            }
        }
    }

    // predict + residual + DCT + dead-zone quantize (shared with the RDO path)
    let pred = build_pred(prev, w, h, by, bx, ftype, use_mv, mc, qpel_6tap, mvx, mvy);
    let (sse, cq, nnz) = dct_quant(&cur_b, &pred, qm_ref, dz, f);

    // skip decision (inter only). Sub-pel MVs are scaled units, but the zero
    // vector is still exactly (0,0) — identical skip semantics.
    let is_skip =
        ftype == 1 && mvx == 0 && mvy == 0 && (nnz == 0 || (skip_t > 0.0 && sse < skip_t));

    // reconstruct
    let mut rec_b = [[0u8; 8]; 8];
    if is_skip {
        let prev_buf = &prev.as_ref().unwrap().buf;
        for y in 0..8 {
            for x in 0..8 {
                rec_b[y][x] = prev_buf[(by * 8 + y) * w + bx * 8 + x];
            }
        }
    } else {
        let mut c = [[0i64; 8]; 8];
        for y in 0..8 {
            for x in 0..8 {
                c[y][x] = cq[y][x] * qm_ref[y * 8 + x];
            }
        }
        let idct = idct_int(&c);
        for y in 0..8 {
            for x in 0..8 {
                let val = (pred[y][x] as i64 + idct[y][x]).clamp(0, 255);
                rec_b[y][x] = val as u8;
            }
        }
    }

    BlockEnc {
        skip: is_skip,
        mvx,
        mvy,
        cq,
        rec: rec_b,
    }
}

/// Encode one plane. `prev` is `None` on keyframes (prediction = 128).
///
/// Two phases: (1) every block is computed in parallel with rayon — motion
/// search, prediction, DCT, quantization, skip decision and reconstruction
/// touch only that block's own inputs, so results are order-independent;
/// (2) the serial phase assembles the wire bytes in raster order: the skip
/// mask, motion vectors, and the zigzag RLE with the DC DPCM predictor chain
/// (which is inherently serial). Because the parallel phase produces exactly
/// the same per-block results and phase 2 walks blocks in the same order,
/// the output is bit-identical to the original single-threaded loop.
#[allow(clippy::too_many_arguments)]
pub(super) fn enc_plane(
    cur: &[u8],
    prev: Option<&Plane>,
    w: usize,
    h: usize,
    ftype: u8,
    use_mv: bool,
    mc: McMode,
    qpel_6tap: bool,
    qm: &[i64; 64],
    dz: f64,
    skip_t: f64,
    r_search: i32,
    rdo_lambda: f64,
    aq_levels: u8,
    aq_map: Option<&[u8]>,
) -> (Vec<u8>, Plane) {
    let nbx = w / 8;
    let nby = h / 8;
    let nb = nbx * nby;
    let f = dct_basis();

    // Per-block quant-scale numerator (denominator 4); identity when AQ is off.
    let nums: Vec<i64> = if aq_levels > 0 {
        unpack_aq_map(aq_map.expect("aq map missing"), nb, aq_levels)
    } else {
        Vec::new()
    };

    // ── phase 1: parallel per-block compute (rayon preserves raster order) ──
    let blocks: Vec<BlockEnc> = (0..nb)
        .into_par_iter()
        .map(|bi| {
            let by = bi / nbx;
            let bx = bi % nbx;
            let aq_num = if aq_levels > 0 { nums[bi] } else { 4 };
            enc_block(
                cur, prev, w, h, by, bx, ftype, use_mv, mc, qpel_6tap, qm, dz, skip_t, f, r_search,
                rdo_lambda, aq_num,
            )
        })
        .collect();

    // ── phase 2: serial assembly (recon plane, skip mask, DC-DPCM'd body) ──
    let mut recon = vec![0u8; w * h];
    let mut body: Vec<u8> = Vec::new();
    let mut dc_pred: i64 = 0;

    for (bi, blk) in blocks.iter().enumerate() {
        let by = bi / nbx;
        let bx = bi % nbx;

        // reconstruction (disjoint 8×8 regions, any order)
        for y in 0..8 {
            for x in 0..8 {
                recon[(by * 8 + y) * w + bx * 8 + x] = blk.rec[y][x];
            }
        }

        if blk.skip {
            continue;
        }
        // emit coded blocks
        if ftype == 1 && use_mv {
            body.push(blk.mvx as i8 as u8);
            body.push(blk.mvy as i8 as u8);
        }
        // zigzag + DC DPCM (over coded blocks, raster order)
        let dc_old = blk.cq[0][0];
        let dc_diff = dc_old - dc_pred;
        dc_pred = dc_old;
        let mut pairs: Vec<(u8, i16)> = Vec::new();
        let mut pos: i32 = 0;
        let mut prev_pos: i32 = -1;
        for k in 0..64usize {
            let id = ZZ[k];
            let v = if k == 0 {
                dc_diff
            } else {
                blk.cq[id / 8][id % 8]
            };
            if v != 0 {
                assert!(
                    (-32767..=32767).contains(&v),
                    "profile: coefficient out of int16 range"
                );
                let run = (pos - prev_pos - 1) as u8;
                pairs.push((run, v as i16));
                prev_pos = pos;
            }
            pos += 1;
        }
        body.push(pairs.len() as u8);
        for (run, val) in pairs {
            body.push(run);
            body.extend_from_slice(&val.to_le_bytes());
        }
    }

    // AQ map (tag 5, luma only) precedes the skip mask: same MSB-first order
    // the decoder reads it in.
    let mut head: Vec<u8> = Vec::new();
    if let Some(map) = aq_map {
        head.extend_from_slice(map);
    }
    if ftype == 1 {
        let mut mask = vec![0u8; nb.div_ceil(8)];
        for (bi, blk) in blocks.iter().enumerate() {
            if blk.skip {
                mask[bi >> 3] |= 0x80 >> (bi & 7);
            }
        }
        head.extend_from_slice(&mask);
    }
    head.extend_from_slice(&body);

    (head, Plane { w, h, buf: recon })
}

/// Forced keyframe interval (same as the adaptive codec's).
const KEY: u32 = 48;
/// Default motion search radius (integer pixels) — codec.py uses ±3.
pub const DEFAULT_R_SEARCH: i32 = 3;
/// Rate-distortion motion refinement: how many lowest-SAD candidates receive a
/// full DCT + quantize + rate evaluation before the vector is chosen.
const RDO_K: usize = 8;
/// Default dead-zone: coefficients with |t| below this round to zero.
const DEFAULT_DZ: f64 = 0.75;
/// Default skip threshold: inter blocks with SSE below this and zero motion
/// are skipped even if they have non-zero coefficients.
const DEFAULT_SKIP_T: f64 = 256.0;

use super::yuv_to_bgr;
