//! symbolon P1 parity dump — writes fixed-layout reference bytes for the
//! Blood port's byte-exact DCT/quant gate (G1).
//!
//! Runs only when env SYMBOLON_DUMP is set:
//!   SYMBOLON_DUMP=/path/p1_reference.bin cargo test -p asciline dump_symbolon_p1
//!
//! Layout (little-endian): "SYM1" | qf:i64 | dz:f64 | F:64xf64 |
//! 8 x { CUR:64xf64 | QUANT:64xi64 | REC:64xi64 | SSE:f64 | NNZ:u64 }
//! All f64 as raw to_bits. CUR blocks are integer-valued (exact in f64).

#[test]
fn dump_symbolon_p1() {
    let Ok(path) = std::env::var("SYMBOLON_DUMP") else {
        return; // no-op without the env var
    };
    use super::quant_dct::*;
    use super::encoder::dct_quant;

    let f = *dct_basis();
    let qf: i64 = 85;
    let dz: f64 = 1.0;
    let (ql, _qc) = qtables(qf);

    let mut cq0_probe: i64 = 0;
    let mut cq1_probe: i64 = 0;
    let mut cq2_probe: i64 = 0;
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"SYM1");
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

    for b in 0..8u64 {
        let mut cur = [[0f64; 8]; 8];
        for y in 0..8usize {
            for x in 0..8usize {
                cur[y][x] = ((x as u64 * 37 + y as u64 * 17 + b * 11) % 256) as f64;
            }
        }
        let pred = [[0f64; 8]; 8];
        let (sse, cq, nnz) = dct_quant(&cur, &pred, &ql, dz, &f);
        let rec = idct_int(&cq);
        if b == 0 {
            cq0_probe = cq[0][0];
            cq1_probe = cq[0][1];
            cq2_probe = cq[1][0];
        }

        for y in 0..8 {
            for x in 0..8 {
                buf.extend_from_slice(&cur[y][x].to_bits().to_le_bytes());
            }
        }
        // quantized/reconstructed values ride as f64 bits (exact for these
        // magnitudes) so the Blood reader never touches i64 LE
        for y in 0..8 {
            for x in 0..8 {
                buf.extend_from_slice(&(cq[y][x] as f64).to_bits().to_le_bytes());
            }
        }
        for y in 0..8 {
            for x in 0..8 {
                buf.extend_from_slice(&(rec[y][x] as f64).to_bits().to_le_bytes());
            }
        }
        buf.extend_from_slice(&sse.to_bits().to_le_bytes());
        buf.extend_from_slice(&(nnz as u64).to_le_bytes());
    }

    let n = buf.len();
    // probe tail: three known coefficients of block 0 (diagnostic for the
    // Blood i64 reader)
    buf.extend_from_slice(&cq0_probe.to_le_bytes());
    buf.extend_from_slice(&cq1_probe.to_le_bytes());
    buf.extend_from_slice(&cq2_probe.to_le_bytes());

    std::fs::write(&path, buf).unwrap();
    println!("symbolon P1 dump written: {n} bytes -> {path}; probes = [{cq0_probe}, {cq1_probe}, {cq2_probe}]");
}
