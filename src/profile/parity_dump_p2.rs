//! symbolon P2 parity dump — wire-v2 full intra frame on a real frame.
//!
//! Runs only when env SYMBOLON_P2_DUMP + SYMBOLON_FRAME are set:
//!   SYMBOLON_FRAME=/path/frame0.raw \
//!   SYMBOLON_P2_DUMP=/path/p2_reference.bin \
//!   cargo test -p asciline dump_symbolon_p2 -- --nocapture
//!
//! Wire-v2 conversion spec (f64, BT.601 full range — documented order):
//!   Y  = np_round(clamp((0.299*R + 0.587*G) + 0.114*B, 0, 255))
//!   Cb = np_round(clamp(((128 - 0.168736*R) - 0.331264*G) + 0.5*B, 0, 255))
//!   Cr = np_round(clamp(((128 + 0.5*R) - 0.418688*G) - 0.081312*B, 0, 255))
//! chroma subsample: per 2x2, mean of the four UNROUNDED chroma values with
//! pairwise association ((a+b)+(c+d))/4, rounded once at the end.
//!
//! Layout (little-endian): "SYM2" | w:i64 | h:i64 | qf:i64 | dz:f64 |
//! F:64xf64 | ql:64xi64 | qc:64xi64 | Y:(w*h)u8 | Cb:(w/2*h/2)u8 |
//! Cr:(w/2*h/2)u8 | per plane in {Y, Cb, Cr}: nblk:i64 |
//! nblk*64 quantized f64-bits | nblk*64 reconstructed f64-bits

#[test]
fn dump_symbolon_p2() {
    let (Ok(frame_path), Ok(path)) = (std::env::var("SYMBOLON_FRAME"), std::env::var("SYMBOLON_P2_DUMP")) else {
        return; // no-op without env vars
    };
    let w: i64 = 64;
    let h: i64 = 48;
    let qf: i64 = 85;
    let dz: f64 = 1.0;

    let raw = std::fs::read(&frame_path).expect("frame raw read");
    assert_eq!(raw.len(), (w * h * 3) as usize, "frame size mismatch");

    let f = *dct_basis();
    let (ql, qc) = qtables(qf);

    // wire-v2 planes (f64 spec)
    let (y, cb, cr) = planes_v2(&raw, w as usize, h as usize);

    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"SYM2");
    buf.extend_from_slice(&w.to_le_bytes());
    buf.extend_from_slice(&h.to_le_bytes());
    buf.extend_from_slice(&qf.to_le_bytes());
    buf.extend_from_slice(&dz.to_bits().to_le_bytes());
    for k in 0..8 {
        for m in 0..8 {
            buf.extend_from_slice(&f[k][m].to_bits().to_le_bytes());
        }
    }
    for i in 0..64 {
        buf.extend_from_slice(&ql[i].to_le_bytes());
    }
    for i in 0..64 {
        buf.extend_from_slice(&qc[i].to_le_bytes());
    }
    buf.extend_from_slice(&(y.len() as i64).to_le_bytes());
    buf.extend_from_slice(&y);
    buf.extend_from_slice(&(cb.len() as i64).to_le_bytes());
    buf.extend_from_slice(&cb);
    buf.extend_from_slice(&(cr.len() as i64).to_le_bytes());
    buf.extend_from_slice(&cr);

    for plane in [&y, &cb, &cr] {
        let is_luma = plane.len() == y.len();
        let pw = if is_luma { w as usize } else { w as usize / 2 };
        let ph = if is_luma { h as usize } else { h as usize / 2 };
        let qm: &[i64; 64] = if is_luma { &ql } else { &qc };
        let nbx = pw / 8;
        let nby = ph / 8;
        let mut quants: Vec<f64> = Vec::new();
        let mut recs: Vec<f64> = Vec::new();
        for by in 0..nby {
            for bx in 0..nbx {
                let mut blk = [[0f64; 8]; 8];
                for yy in 0..8 {
                    for xx in 0..8 {
                        blk[yy][xx] = plane[(by * 8 + yy) * pw + bx * 8 + xx] as f64;
                    }
                }
                let pred = [[0f64; 8]; 8];
                let (_sse, cq, _nnz) = dct_quant(&blk, &pred, qm, dz, &f);
                let rec = idct_int(&cq);
                for yv in 0..8 {
                    for xv in 0..8 {
                        quants.push(cq[yv][xv] as f64);
                        recs.push(rec[yv][xv] as f64);
                    }
                }
            }
        }
        let nblk = (nbx * nby) as i64;
        buf.extend_from_slice(&nblk.to_le_bytes());
        for v in &quants {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for v in &recs {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    let n = buf.len();
    std::fs::write(&path, buf).unwrap();
    println!("symbolon P2 dump written: {n} bytes -> {path}");
    println!("layout: w={w} h={h} qf={qf} ylen={} cblen={} crlen={} nblkY={} nblkCb={} nblkCr={}", y.len(), cb.len(), cr.len(), (w as usize / 8) * (h as usize / 8), (w as usize / 16) * (h as usize / 16), (w as usize / 16) * (h as usize / 16));
}

/// wire-v2 RGB(BGR24) -> YUV 4:2:0 planes, f64 spec (see module docs).
fn planes_v2(bgr: &[u8], w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let cw = w / 2;
    let ch = h / 2;
    let mut y = vec![0u8; w * h];
    let mut cb = vec![0u8; cw * ch];
    let mut cr = vec![0u8; cw * ch];
    for i in 0..w * h {
        let b = bgr[i * 3] as f64;
        let g = bgr[i * 3 + 1] as f64;
        let r = bgr[i * 3 + 2] as f64;
        let v = (0.299 * r + 0.587 * g) + 0.114 * b;
        y[i] = np_round(v.clamp(0.0, 255.0)) as u8;
    }
    for cy in 0..ch {
        for cx in 0..cw {
            let mut acc_cb = [0.0f64; 4];
            let mut acc_cr = [0.0f64; 4];
            for (i, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)].iter().enumerate() {
                let idx = ((cy * 2 + dy) * w + (cx * 2 + dx)) * 3;
                let b = bgr[idx] as f64;
                let g = bgr[idx + 1] as f64;
                let r = bgr[idx + 2] as f64;
                acc_cb[i] = (128.0 - 0.168736 * r) - 0.331264 * g + 0.5 * b;
                acc_cr[i] = (128.0 + 0.5 * r) - 0.418688 * g - 0.081312 * b;
            }
            let sum_cb = (acc_cb[0] + acc_cb[1]) + (acc_cb[2] + acc_cb[3]);
            let sum_cr = (acc_cr[0] + acc_cr[1]) + (acc_cr[2] + acc_cr[3]);
            cb[cy * cw + cx] = np_round((sum_cb / 4.0).clamp(0.0, 255.0)) as u8;
            cr[cy * cw + cx] = np_round((sum_cr / 4.0).clamp(0.0, 255.0)) as u8;
        }
    }
    (y, cb, cr)
}

use super::encoder::dct_quant;
use super::quant_dct::*;
