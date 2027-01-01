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

use rayon::prelude::*;

mod aq;
mod decoder;
mod encoder;
mod motion;
mod quant_dct;

pub use decoder::ProfileDecoder;
pub use encoder::{ProfileEncoder, DEFAULT_R_SEARCH, SCENE_CUT_MAD};

// Shared codec plumbing: YUV->BGR conversion used by both directions, and
// test-scope access to sibling internals (pub(super)-visible only).

/// Integer YUV 4:2:0 → BGR bytes (BT.601 full range, arithmetic shifts).
pub(super) fn yuv_to_bgr(y: &[u8], cb: &[u8], cr: &[u8], w: usize, h: usize) -> Vec<u8> {
    let cw = w / 2;
    let mut out = vec![0u8; w * h * 3];
    // Each output pixel depends only on its own luma/chroma samples and writes
    // a disjoint 3-byte run — parallel over pixels, bit-identical to serial.
    out.par_chunks_exact_mut(3).enumerate().for_each(|(i, px)| {
        let yy = i / w;
        let x = i % w;
        let cy = yy >> 1;
        let cx = x >> 1;
        let yv = y[yy * w + x] as i32;
        let cbv = cb[cy * cw + cx] as i32 - 128;
        let crv = cr[cy * cw + cx] as i32 - 128;
        let r = yv + ((359 * crv + 128) >> 8);
        let g = yv - ((88 * cbv + 183 * crv + 128) >> 8);
        let b = yv + ((454 * cbv + 128) >> 8);
        px[0] = b.clamp(0, 255) as u8;
        px[1] = g.clamp(0, 255) as u8;
        px[2] = r.clamp(0, 255) as u8;
    });
    out
}

#[cfg(test)]
use crate::codec::{
    zlib_compress, zlib_decompress, TAG_PROFILE, TAG_PROFILE_AQ, TAG_PROFILE_CAQ, TAG_PROFILE_HPEL,
    TAG_PROFILE_QPEL,
};
#[cfg(test)]
use aq::*;
#[cfg(test)]
use quant_dct::*;

// ────────────────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_bgr(w: usize, h: usize, i: u32, seed: u64) -> Vec<u8> {
        // deterministic LCG noise + moving blob
        let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(i as u64);
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let mut f = vec![0u8; w * h * 3];
        for px in f.iter_mut() {
            *px = next();
        }
        let cx = (w / 2 + (i as usize * 4) % (w / 2).max(1)) as i32;
        let cy = (h / 2) as i32;
        let r = (h / 8).max(2) as i32;
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r {
                    let o = ((y as usize) * w + x as usize) * 3;
                    f[o] = 0;
                    f[o + 1] = 128;
                    f[o + 2] = 255;
                }
            }
        }
        f
    }

    #[test]
    fn qtables_match_python() {
        // QF=70: S = 200-2*70 = 60 → QL[0]=floor((16*60+50)/100)=10, QC[0]=10,
        // QL[1]=floor((11*60+50)/100)=7, QL[2]=floor((10*60+50)/100)=6
        let (ql, qc) = qtables(70);
        assert_eq!(ql[0], 10);
        assert_eq!(ql[1], 7);
        assert_eq!(ql[2], 6);
        assert_eq!(qc[0], 10);
        assert!(ql.iter().all(|&v| (1..=255).contains(&v)));
        assert!(qc.iter().all(|&v| (1..=255).contains(&v)));
    }

    #[test]
    fn np_round_is_bankers() {
        assert_eq!(np_round(2.5), 2.0);
        assert_eq!(np_round(3.5), 4.0);
        assert_eq!(np_round(-2.5), -2.0);
        assert_eq!(np_round(-3.5), -4.0);
        assert_eq!(np_round(2.4), 2.0);
        assert_eq!(np_round(-2.4), -2.0);
        assert_eq!(np_round(0.5), 0.0);
    }

    #[test]
    fn roundtrip_small() {
        let (w, h) = (48usize, 32usize);
        let mut enc = ProfileEncoder::new(w, h, 70);
        let mut dec = ProfileDecoder::new();
        for i in 0..10u32 {
            let f = synth_bgr(w, h, i, 42);
            let (msg, shown) = enc.encode(&f);
            let (idx, out) = dec.decode(&msg).unwrap();
            assert_eq!(idx, i);
            assert_eq!(out, shown, "decoder must reproduce encoder's shown frame");
        }
    }

    #[test]
    fn keyframe_resync_at_48() {
        let (w, h) = (32usize, 16usize);
        let mut enc = ProfileEncoder::new(w, h, 60);
        let mut dec = ProfileDecoder::new();
        for i in 0..100u32 {
            let f = synth_bgr(w, h, i, 7);
            let (msg, shown) = enc.encode(&f);
            let (_, out) = dec.decode(&msg).unwrap();
            assert_eq!(out, shown, "frame {i} mismatch (covers keyframe resync)");
        }
    }

    #[test]
    fn aq_roundtrip_2_and_4_levels() {
        // Tag-5 AQ streams must round-trip through OUR decoder for both level
        // counts, across keyframes, inter frames, skips and forced scene cuts.
        for levels in [2u8, 4u8] {
            let (w, h) = (48usize, 32usize);
            let mut enc = ProfileEncoder::new(w, h, 70);
            enc.aq_levels = levels;
            enc.scene_cut_mad = 20.0;
            let mut dec = ProfileDecoder::new();
            let mut frames: Vec<Vec<u8>> = (0..10u32).map(|i| synth_bgr(w, h, i, 42)).collect();
            frames.push(ramp_bgr(w, h, 9)); // hard scene change → forced keyframe
            for (i, f) in frames.iter().enumerate() {
                let (msg, shown) = enc.encode(f);
                assert_eq!(
                    msg[4], TAG_PROFILE_AQ,
                    "AQ encoder must emit tag 5 (levels={levels}, frame {i})"
                );
                let (idx, out) = dec
                    .decode(&msg)
                    .unwrap_or_else(|e| panic!("levels={levels} frame {i}: {e}"));
                assert_eq!(idx, i as u32);
                assert_eq!(
                    out, shown,
                    "AQ levels={levels} frame {i}: decoder must reproduce shown frame"
                );
            }
        }
    }

    #[test]
    fn hpel_roundtrip_with_and_without_aq() {
        // Tag-6 half-pel streams must round-trip through OUR decoder for both
        // plain and AQ-combined modes, across keyframes, inter frames, skips
        // and forced scene cuts — the encoder and decoder must interpolate the
        // half-pel reference with identical integer math.
        for hpel_aq in [(true, 0u8), (true, 2u8), (true, 4u8)] {
            let (hpel, aq) = hpel_aq;
            let (w, h) = (48usize, 32usize);
            let mut enc = ProfileEncoder::new(w, h, 70);
            enc.hpel = hpel;
            enc.aq_levels = aq;
            enc.scene_cut_mad = 20.0;
            let mut dec = ProfileDecoder::new();
            let mut frames: Vec<Vec<u8>> = (0..10u32).map(|i| synth_bgr(w, h, i, 42)).collect();
            frames.push(ramp_bgr(w, h, 9)); // hard scene change → forced keyframe
            for (i, f) in frames.iter().enumerate() {
                let (msg, shown) = enc.encode(f);
                assert_eq!(
                    msg[4], TAG_PROFILE_HPEL,
                    "hpel encoder must emit tag 6 (aq={aq}, frame {i})"
                );
                let (idx, out) = dec
                    .decode(&msg)
                    .unwrap_or_else(|e| panic!("hpel aq={aq} frame {i}: {e}"));
                assert_eq!(idx, i as u32);
                assert_eq!(
                    out, shown,
                    "hpel aq={aq} frame {i}: decoder must reproduce shown frame"
                );
            }
        }
    }

    #[test]
    fn qpel_roundtrip_with_and_without_aq() {
        // Tag-7 quarter-pel streams must round-trip through OUR decoder for
        // both plain and AQ-combined modes, across keyframes, inter frames,
        // skips and forced scene cuts — the encoder and decoder must run the
        // H.264 6-tap + bilinear quarter-pel interpolation with identical
        // integer math.
        for qpel_aq in [(true, 0u8), (true, 2u8), (true, 4u8)] {
            let (qpel, aq) = qpel_aq;
            let (w, h) = (48usize, 32usize);
            let mut enc = ProfileEncoder::new(w, h, 70);
            enc.qpel = qpel;
            enc.aq_levels = aq;
            enc.scene_cut_mad = 20.0;
            let mut dec = ProfileDecoder::new();
            let mut frames: Vec<Vec<u8>> = (0..10u32).map(|i| synth_bgr(w, h, i, 42)).collect();
            frames.push(ramp_bgr(w, h, 9)); // hard scene change → forced keyframe
            for (i, f) in frames.iter().enumerate() {
                let (msg, shown) = enc.encode(f);
                assert_eq!(
                    msg[4], TAG_PROFILE_QPEL,
                    "qpel encoder must emit tag 7 (aq={aq}, frame {i})"
                );
                let (idx, out) = dec
                    .decode(&msg)
                    .unwrap_or_else(|e| panic!("qpel aq={aq} frame {i}: {e}"));
                assert_eq!(idx, i as u32);
                assert_eq!(
                    out, shown,
                    "qpel aq={aq} frame {i}: decoder must reproduce shown frame"
                );
            }
        }
    }

    #[test]
    fn qpel_emits_tag7_and_keeps_keyframe_layout() {
        // `qpel = false` keeps tags 4/5/6 byte-identical (the compat contract;
        // also pinned by the fuzz corpus and the aq_off/hpel_off tests). With
        // `qpel = true` the tag is 7, and the KEYFRAME wire layout is
        // identical to tag 6 (header + always-present AQ byte) — only
        // inter-frame payloads differ (that is the point of quarter-pel:
        // different MVs and residuals).
        let (w, h) = (48usize, 32usize);
        let frames: Vec<Vec<u8>> = (0..50u32).map(|i| synth_bgr(w, h, i, 42)).collect();

        let mut enc_hp = ProfileEncoder::new(w, h, 70);
        enc_hp.hpel = true;
        let mut enc_qp = ProfileEncoder::new(w, h, 70);
        enc_qp.qpel = true;
        for (i, f) in frames.iter().enumerate() {
            let m_hp = enc_hp.encode(f).0;
            let m_qp = enc_qp.encode(f).0;
            assert_eq!(
                m_qp[4], TAG_PROFILE_QPEL,
                "qpel must emit tag 7 (frame {i})"
            );
            if i % 48 == 0 {
                // keyframes: the tag-7 body is byte-identical to the tag-6
                // body (same header layout, same AQ byte, same planes) — the
                // tag alone signals the sub-pel precision.
                let qp_body = zlib_decompress(&m_qp[5..]).unwrap();
                let hp_body = zlib_decompress(&m_hp[5..]).unwrap();
                assert_eq!(
                    qp_body, hp_body,
                    "tag-7 keyframe must be byte-identical to tag-6 (frame {i})"
                );
            }
        }
    }

    #[test]
    fn hpel_emits_tag6_and_keeps_keyframe_layout() {
        // `hpel = false` keeps tags 4/5 byte-identical (the compat contract;
        // also pinned by the fuzz corpus and the aq_off test). With `hpel =
        // true` the tag is 6, and the KEYFRAME wire layout is unchanged from
        // tags 4/5 except that the AQ byte is always present (0 when AQ is
        // off) — only inter-frame payloads differ (that is the point of
        // half-pel: different MVs and residuals).
        let (w, h) = (48usize, 32usize);
        let frames: Vec<Vec<u8>> = (0..50u32).map(|i| synth_bgr(w, h, i, 42)).collect();

        let mut enc_ref = ProfileEncoder::new(w, h, 70);
        let mut enc_hp = ProfileEncoder::new(w, h, 70);
        enc_hp.hpel = true;
        for (i, f) in frames.iter().enumerate() {
            let m_ref = enc_ref.encode(f).0;
            let m_hp = enc_hp.encode(f).0;
            assert_eq!(
                m_hp[4], TAG_PROFILE_HPEL,
                "hpel must emit tag 6 (frame {i})"
            );
            if i % 48 == 0 {
                // keyframes: the uncompressed tag-6 body is the tag-4 body
                // with the always-present AQ byte (0) INSERTED into the
                // header — nothing else drifts.
                let hp_body = zlib_decompress(&m_hp[5..]).unwrap();
                let ref_body = zlib_decompress(&m_ref[5..]).unwrap();
                assert_eq!(
                    hp_body.len(),
                    ref_body.len() + 1,
                    "tag-6 keyframe = tag-4 keyframe + 1 AQ byte (frame {i})"
                );
                assert_eq!(
                    &hp_body[..6],
                    &ref_body[..6],
                    "header prefix drifted (frame {i})"
                );
                assert_eq!(hp_body[6], 0, "AQ off must signal 0 (frame {i})");
                assert_eq!(
                    &hp_body[7..],
                    &ref_body[6..],
                    "plane data drifted (frame {i})"
                );
            } else {
                assert_ne!(
                    &m_ref[5..],
                    &m_hp[5..],
                    "inter payloads should differ under half-pel (frame {i})"
                );
            }
        }
    }

    #[test]
    fn aq_off_is_bit_exact_tag4() {
        // `aq_levels = 0` must leave the tag-4 stream byte-identical, and the
        // AQ bit-packing must be stable under round-trips.
        let (w, h) = (48usize, 32usize);
        let mut enc = ProfileEncoder::new(w, h, 70);
        assert_eq!(enc.aq_levels, 0, "AQ must default off");
        let mut dec = ProfileDecoder::new();
        for i in 0..8u32 {
            let f = synth_bgr(w, h, i, 99);
            let (msg, shown) = enc.encode(&f);
            assert_eq!(msg[4], TAG_PROFILE, "AQ off must emit tag 4");
            let (_, out) = dec.decode(&msg).unwrap();
            assert_eq!(out, shown);
        }
    }

    #[test]
    fn malformed_aq_level_bails_not_panics() {
        // Fuzz-found: a tag-6 keyframe with aq_levels = 1 (or 3) must bail
        // cleanly — 1 would make log2(levels) = 0 and divide by zero in the
        // map unpacker. The decoder must never panic on a crafted stream.
        for (tag, bad_lv) in [
            (TAG_PROFILE_HPEL, 1u8),
            (TAG_PROFILE_HPEL, 3u8),
            (TAG_PROFILE_AQ, 0u8),
        ] {
            let (w, h) = (48usize, 32usize);
            let mut body = vec![0u8]; // ftype = keyframe
            body.push(70);
            body.extend_from_slice(&(w as u16).to_be_bytes());
            body.extend_from_slice(&(h as u16).to_be_bytes());
            body.push(bad_lv);
            let z = zlib_compress(&body, 6);
            let mut msg = Vec::new();
            msg.extend_from_slice(&0u32.to_be_bytes());
            msg.push(tag);
            msg.extend_from_slice(&z);

            let mut dec = ProfileDecoder::new();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dec.decode(&msg)));
            match r {
                Ok(Err(e)) => {
                    assert!(
                        e.to_string().contains("out of bounds"),
                        "expected a clean levels bail, got: {e}"
                    );
                }
                Ok(Ok(_)) => panic!("tag {tag} with aq level {bad_lv} must not decode"),
                Err(_) => panic!("tag {tag} with aq level {bad_lv} must not panic"),
            }
        }
    }

    #[test]
    fn aq_map_pack_unpack_roundtrip() {
        // Packing must be lossless for both widths so Rust and JS decode the
        // same per-block scales (MSB-first, `ilog2(levels)` bits per block).
        for (levels, indices) in [
            (2u8, vec![0u8, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1]),
            (4u8, vec![3u8, 0, 1, 2, 3, 3, 0, 2, 1, 1, 0, 3, 2, 2, 1, 0]),
        ] {
            let bits = (levels as u32).ilog2() as u8;
            let packed = pack_aq_map(&indices, bits);
            let nums = unpack_aq_map(&packed, indices.len(), levels);
            let want: Vec<i64> = indices.iter().map(|&i| aq_num(levels, i)).collect();
            assert_eq!(nums, want, "AQ map round-trip (levels={levels})");
        }
    }

    #[test]
    fn scale_qm_identity_and_halving() {
        // num=4 must be the identity table; num=2 must halve each step.
        let (ql, _) = qtables(70);
        let id = scale_qm(&ql, 4);
        assert_eq!(id, ql, "num=4 is the identity scale");
        let half = scale_qm(&ql, 2);
        for i in 0..64 {
            assert_eq!(half[i], ((ql[i] * 2 + 2) / 4).max(1));
        }
    }

    /// Smooth diagonal ramp — encodes cleanly so the recon error is tiny
    /// (the scene-cut signal then cleanly separates "same scene" from "cut").
    fn ramp_bgr(w: usize, h: usize, phase: u32) -> Vec<u8> {
        let mut f = vec![0u8; w * h * 3];
        for (i, px) in f.chunks_exact_mut(3).enumerate() {
            let v = ((i as u32 * 3 + phase * 40) & 0xff) as u8;
            px[0] = v;
            px[1] = v.wrapping_add(40);
            px[2] = v.wrapping_add(80);
        }
        f
    }

    /// Frame type from a wire message: `[u32 index][tag 4][zlib(payload)]`,
    /// `payload[0]` is the ftype byte.
    fn payload_ftype(msg: &[u8]) -> u8 {
        let payload = zlib_decompress(&msg[5..]).expect("zlib payload");
        payload[0]
    }

    #[test]
    fn scene_cut_forces_keyframe() {
        let (w, h) = (48usize, 32usize);
        let mut enc = ProfileEncoder::new(w, h, 70);
        enc.scene_cut_mad = 20.0;
        let mut dec = ProfileDecoder::new();
        let a = ramp_bgr(w, h, 0);
        let b = ramp_bgr(w, h, 3); // clearly a different scene

        let (m0, s0) = enc.encode(&a);
        assert_eq!(dec.decode(&m0).unwrap().1, s0);
        assert_eq!(payload_ftype(&m0), 0, "first frame must be a keyframe");

        // identical next frame: tiny deviation from the recon → inter
        let (m1, s1) = enc.encode(&a);
        assert_eq!(dec.decode(&m1).unwrap().1, s1);
        assert_eq!(payload_ftype(&m1), 1, "static frame must stay inter");

        // scene change: luma deviates massively → forced keyframe
        let (m2, s2) = enc.encode(&b);
        assert_eq!(
            dec.decode(&m2).unwrap().1,
            s2,
            "decoder must reproduce the forced keyframe"
        );
        assert_eq!(payload_ftype(&m2), 0, "scene change must force a keyframe");
    }

    #[test]
    fn scene_cut_disabled_by_default() {
        let (w, h) = (48usize, 32usize);
        let mut enc = ProfileEncoder::new(w, h, 70);
        assert_eq!(
            enc.scene_cut_mad, 0.0,
            "detection must default off so the codec stays bit-exact with the original"
        );
        let a = ramp_bgr(w, h, 0);
        let b = ramp_bgr(w, h, 3);
        enc.encode(&a);
        enc.encode(&a);
        let (m2, _) = enc.encode(&b);
        assert_eq!(
            payload_ftype(&m2),
            1,
            "without detection the cut frame stays inter"
        );
    }

    #[test]
    fn parallel_output_is_bit_identical_across_thread_counts() {
        let (w, h) = (64usize, 48usize); // 8×6 = 48 blocks, real threading
        let run = |threads: usize, frames: Vec<Vec<u8>>| -> Vec<(Vec<u8>, Vec<u8>)> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut enc = ProfileEncoder::new(w, h, 70);
                enc.scene_cut_mad = 20.0;
                frames.iter().map(|f| enc.encode(f)).collect()
            })
        };
        // inter-heavy noise sequence + a forced keyframe via a hard scene change
        let mut frames: Vec<Vec<u8>> = (0..10u32).map(|i| synth_bgr(w, h, i, 42)).collect();
        frames.push(ramp_bgr(w, h, 9)); // clearly a different scene → forced keyframe
        let single = run(1, frames.clone());
        let multi = run(8, frames);
        assert_eq!(single.len(), multi.len());
        for (i, (a, b)) in single.iter().zip(&multi).enumerate() {
            assert_eq!(
                a.0, b.0,
                "frame {i}: wire bytes differ across thread counts"
            );
            assert_eq!(
                a.1, b.1,
                "frame {i}: shown frame differs across thread counts"
            );
        }
    }

    #[test]
    fn encoder_tracks_quality_stats() {
        let (w, h) = (48usize, 32usize);
        let mut enc = ProfileEncoder::new(w, h, 70);
        for i in 0..5u32 {
            let f = synth_bgr(w, h, i, 42);
            enc.encode(&f);
        }
        let s = enc.stats();
        assert_eq!(s.frames(), 5);
        // Lossy DCT on noisy synthetic content must deviate measurably but
        // plausibly: finite PSNR below 60 dB, SSIM in (0, 1).
        assert!(s.psnr_y_mean() > 0.0 && s.psnr_y_mean() < 60.0);
        assert!(s.psnr_rgb_mean() > 0.0 && s.psnr_rgb_mean() < 60.0);
        assert!(s.ssim_y_mean() > 0.0 && s.ssim_y_mean() < 1.0);
        // reset() clears the accumulated statistics too
        enc.reset();
        assert_eq!(enc.stats().frames(), 0);
    }

    #[test]
    #[should_panic(expected = "multiples of 16")]
    fn rejects_non_16_grid() {
        let _ = ProfileEncoder::new(40, 32, 70);
    }

    #[test]
    fn rejects_tiny_keyframe_grids() {
        // A crafted keyframe declaring a 1×1 grid has EMPTY chroma planes
        // (w/2 × h/2 = 0); yuv_to_bgr used to index cb[0] and panic. Must bail.
        let mut dec = ProfileDecoder::new();
        let mut msg = vec![0u8, 0, 0, 0, TAG_PROFILE];
        // payload: ftype=0 (keyframe), QF=70, w=1, h=1, then three empty planes
        msg.extend_from_slice(&zlib_compress(&[0, 70, 0, 1, 0, 1], 6));
        assert!(
            dec.decode(&msg).is_err(),
            "1x1 keyframe grid must be rejected, not panic"
        );
        // 1×N and N×1 are just as invalid (chroma is empty either way)
        let mut msg2 = vec![0u8, 0, 0, 0, TAG_PROFILE];
        msg2.extend_from_slice(&zlib_compress(&[0, 70, 0, 1, 1, 0], 6));
        assert!(dec.decode(&msg2).is_err(), "1xN grid must be rejected");
        let mut msg3 = vec![0u8, 0, 0, 0, TAG_PROFILE];
        msg3.extend_from_slice(&zlib_compress(&[0, 70, 1, 0, 0, 1], 6));
        assert!(dec.decode(&msg3).is_err(), "Nx1 grid must be rejected");
        // odd w or h: the last luma row/column has no chroma (w/2 × h/2),
        // so yuv_to_bgr would index one past the chroma plane — must bail
        for (w, h) in [(3u8, 2u8), (2, 3), (5, 5), (3, 7)] {
            let mut m = vec![0u8, 0, 0, 0, TAG_PROFILE];
            m.extend_from_slice(&zlib_compress(&[0, 70, 0, w, 0, h], 6));
            assert!(
                dec.decode(&m).is_err(),
                "odd grid {w}x{h} must be rejected, not panic"
            );
        }
        // a legal tiny grid (2×2) still decodes without panicking
        let mut msg4 = vec![0u8, 0, 0, 0, TAG_PROFILE];
        msg4.extend_from_slice(&zlib_compress(&[0, 70, 0, 2, 0, 2], 6));
        assert!(dec.decode(&msg4).is_ok(), "2x2 grid must decode");
    }

    #[test]
    fn decoder_needs_keyframe_first() {
        let mut dec = ProfileDecoder::new();
        // fake an inter message: index 0, tag 4, zlib("[1]")
        let mut msg = vec![0u8, 0, 0, 0, TAG_PROFILE];
        msg.extend_from_slice(&zlib_compress(&[1], 6));
        assert!(dec.decode(&msg).is_err());
    }

    #[test]
    fn caq_roundtrip_and_tag_dispatch() {
        let (w, h) = (48usize, 32usize);
        // caq OFF: dispatch unchanged (tag 7 under the default qpel path)
        let mut enc = ProfileEncoder::new(w, h, 70);
        enc.qpel = true;
        let (msg_off, _) = enc.encode(&synth_bgr(w, h, 0, 42));
        assert_eq!(msg_off[4], TAG_PROFILE_QPEL, "caq off must stay tag 7");

        // caq ON: tag 8 keyframe + inter, full roundtrip pixel-exact
        // (fresh encoder so frame 0 is a genuine keyframe)
        let mut enc = ProfileEncoder::new(w, h, 70);
        enc.qpel = true;
        enc.caq = true;
        let mut dec = ProfileDecoder::new();
        for i in 0..10u32 {
            let f = synth_bgr(w, h, i, 42);
            let (msg, shown) = enc.encode(&f);
            assert_eq!(msg[4], TAG_PROFILE_CAQ, "frame {i}");
            let (_, out) = dec.decode(&msg).unwrap();
            assert_eq!(out, shown, "tag-8 roundtrip frame {i}");
        }
    }

    #[test]
    fn caq_changes_bytes_but_not_luma_semantics() {
        let (w, h) = (48usize, 32usize);
        let frames: Vec<Vec<u8>> = (0..6u32).map(|i| synth_bgr(w, h, i, 99)).collect();
        let mut plain = ProfileEncoder::new(w, h, 70);
        plain.qpel = true;
        let mut chroma = ProfileEncoder::new(w, h, 70);
        chroma.qpel = true;
        chroma.caq = true;
        for f in &frames {
            let (m_plain, _) = plain.encode(f);
            let (m_caq, _) = chroma.encode(f);
            assert_eq!(m_plain[4], TAG_PROFILE_QPEL);
            assert_eq!(m_caq[4], TAG_PROFILE_CAQ);
            assert_ne!(m_plain.len(), m_caq.len(), "chroma maps must change size");
        }
    }

    #[test]
    fn caq_malformed_chroma_map_is_clean_err() {
        // tag-8 keyframe claiming a 16x16 grid: luma map ok, then TRUNCATED
        // chroma map -> clean Err, never a panic.
        let mut dec = ProfileDecoder::new();
        let payload = [0u8, 70, 0, 16, 0, 16, 2]; // ftype,qf,w hi/lo,h hi/lo,aq_levels
        let mut msg = vec![0u8, 0, 0, 0, TAG_PROFILE_CAQ];
        msg.extend_from_slice(&zlib_compress(&payload, 6));
        assert!(dec.decode(&msg).is_err());
    }

    #[test]
    fn unknown_profile_tag_is_rejected_loudly() {
        // A future tag-9 message must be refused with a nameable error —
        // pre-guard, unknown tags fell through to tag-4 parsing (garbled
        // frames or misleading deep errors). Tag 8 (chroma AQ) is legal now;
        // the pin moves with the frontier.
        let mut dec = ProfileDecoder::new();
        let mut msg = vec![0u8, 0, 0, 0, TAG_PROFILE_CAQ + 1];
        msg.extend_from_slice(&zlib_compress(b"junk", 6));
        let err = dec.decode(&msg).expect_err("unknown tag must bail");
        assert!(
            format!("{err:#}").contains("unsupported profile codec tag"),
            "wrong error: {err:#}"
        );
    }

    #[test]
    fn unknown_tag_on_inter_frame_rejected_before_keyframe_check() {
        // The whitelist fires before any state checks, so an unknown tag on a
        // delta-frame shape gives the unsupported-tag reason, not
        // "inter frame before any keyframe".
        let mut dec = ProfileDecoder::new();
        let mut msg = vec![0u8, 0, 0, 7, TAG_PROFILE_QPEL + 2];
        msg.extend_from_slice(&zlib_compress(&[1], 6));
        let err = dec.decode(&msg).expect_err("tag 9 must bail");
        assert!(
            format!("{err:#}").contains("unsupported profile codec tag 9"),
            "wrong error: {err:#}"
        );
    }

    #[test]
    fn profile_decoder_rejects_adaptive_tags() {
        // Tags 0-3 belong to the adaptive decoder; routing one to the profile
        // decoder is protocol misuse and must not be parsed as anything.
        for tag in [0u8, 1, 2, 3] {
            let mut dec = ProfileDecoder::new();
            let mut msg = vec![0u8, 0, 0, 42, tag];
            msg.extend_from_slice(&zlib_compress(b"raw-ish", 6));
            assert!(
                dec.decode(&msg).is_err(),
                "adaptive tag {tag} must be rejected by the profile decoder"
            );
        }
    }
}

#[cfg(test)]
mod parity_dump;
#[cfg(test)]
mod parity_dump_p2;
