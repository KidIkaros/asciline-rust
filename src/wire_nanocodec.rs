//! Wire profile, server side: rasterize the mapper's cell framebuffer and
//! H.264-encode it with nanocodec, producing Annex-B access units.
//!
//! This is the encoder half of the tandem's second seam. The default wire
//! (cell codec) stays byte-identical and remains the default; this module
//! only exists behind the `nanocodec-decoder` feature (which also carries
//! the nanocodec encoder — same published crates) for the rich-motion
//! profile where per-frame cell payloads explode (drone/foliage-class
//! content: 240-337 KB/frame vs ~10-30 KB/frame H.264).
//!
//! Raster shape: 8x16 px cells (font8x8 8x8 glyph vertically centred on a
//! black background for text mode, solid color blocks for pixel mode) —
//! matches the browser player's char aspect (CHAR_RATIO 0.45).
//!
//! Encoding is fixed-QP on purpose: nanocodec's CBR controller currently
//! overshoots targets ~10x on grid-like content (upstream issue #2), and a
//! fixed-QP ladder is exactly the control model asciline's own wire codec
//! uses (`--qf`).

use anyhow::{bail, Context, Result};
use font8x8::UnicodeFonts;

use nc_common::RawFrame;
use nc_encoder::{
    Codec, Encoder, EncoderConfig, FrameRate, ParamOverrides, StreamSignal,
};
use nc_h264::H264Backend;

/// Cell raster geometry + framebuffer -> packed I420.
pub(crate) struct GridRaster {
    cols: usize,
    rows: usize,
    cw: usize,
    ch: usize,
    pixel_mode: bool,
    /// glyph bit rows offset inside the cell (8x8 glyph in an 8x16 cell).
    glyph_y0: usize,
}

impl GridRaster {
    pub fn new(cols: usize, rows: usize, pixel_mode: bool) -> Self {
        Self { cols, rows, cw: 8, ch: 16, pixel_mode, glyph_y0: 4 }
    }

    pub fn width(&self) -> usize {
        self.cols * self.cw
    }

    pub fn height(&self) -> usize {
        self.rows * self.ch
    }

    /// Rasterize a mapper framebuffer to packed I420 (w*h*3/2 bytes).
    ///
    /// `fb` is the mapper's wire framebuffer: `[char,R,G,B]` per cell for
    /// text mode, `[B,G,R]` per cell for pixel mode.
    pub(crate) fn rasterize_i420(&self, fb: &[u8]) -> Result<Vec<u8>> {
        let (w, h) = (self.width(), self.height());
        let cell_len = if self.pixel_mode { 3 } else { 4 };
        if fb.len() != self.cols * self.rows * cell_len {
            bail!(
                "framebuffer {} B does not match {}x{} {}-mode cells",
                fb.len(),
                self.cols,
                self.rows,
                if self.pixel_mode { "pixel" } else { "text" }
            );
        }
        let y_len = w * h;
        let mut i420 = vec![0u8; y_len + y_len / 2];

        let luma = |r: u8, g: u8, b: u8| -> u8 {
            // Limited range (studio swing): the H.264 stream's VUI declares
            // limited, so WebCodecs' YUV->RGB conversion expects 16-235.
            // Writing full-range samples here made every stream render dark.
            let y_full = (77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b)) >> 8;
            (16 + (219 * y_full + 127) / 255) as u8
        };
        let chroma = |r: u8, g: u8, b: u8| -> (u8, u8) {
            let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
            let u_full = ((-43 * r - 85 * g + 128 * b) >> 8) + 128;
            let v_full = ((128 * r - 107 * g - 21 * b) >> 8) + 128;
            let lim = |c: i32| (128 + (224 * (c - 128) + 127) / 255).clamp(0, 255) as u8;
            (lim(u_full), lim(v_full))
        };

        let (y_plane, chroma_planes) = i420.split_at_mut(y_len);
        let (u_plane, v_plane) = chroma_planes.split_at_mut(y_len / 4);
        let uv_w = w / 2;

        for cy in 0..self.rows {
            for cx in 0..self.cols {
                let cell = (cy * self.cols + cx) * cell_len;
                let (fg, glyph): ([u8; 3], [u8; 8]) = if self.pixel_mode {
                    // BGR framebuffer
                    ([fb[cell + 2], fb[cell + 1], fb[cell]], [0u8; 8])
                } else {
                    let glyph = font8x8::BASIC_FONTS
                        .get(fb[cell] as char)
                        .unwrap_or([0u8; 8]);
                    ([fb[cell + 1], fb[cell + 2], fb[cell + 3]], glyph)
                };
                let y_fg = luma(fg[0], fg[1], fg[2]);
                let (u_c, v_c) = chroma(fg[0], fg[1], fg[2]);

                for py in 0..self.ch {
                    let in_glyph_row = !self.pixel_mode
                        && py >= self.glyph_y0
                        && py < self.glyph_y0 + 8;
                    let grow = if in_glyph_row { glyph[py - self.glyph_y0] } else { 0u8 };
                    for px in 0..self.cw {
                        let on = !self.pixel_mode && (grow >> (7 - px)) & 1 == 1;
                        let x = cx * self.cw + px;
                        let y = cy * self.ch + py;
                        y_plane[y * w + x] = if on { y_fg } else { 16 };
                    }
                }
                // Chroma: cell-aligned (8x16 px -> 4x8 chroma), constant per cell.
                for py in 0..self.ch / 2 {
                    let y = cy * (self.ch / 2) + py;
                    for px in 0..self.cw / 2 {
                        let x = cx * (self.cw / 2) + px;
                        u_plane[y * uv_w + x] = u_c;
                        v_plane[y * uv_w + x] = v_c;
                    }
                }
            }
        }
        let _ = (y_plane, u_plane, v_plane);
        Ok(i420)
    }
}

/// Cell framebuffer -> H.264 Annex-B access units.
pub struct WireEncoder {
    raster: GridRaster,
    enc: Encoder<H264Backend>,
    qp: u8,
    fps: u32,
    intra_period: u32,
}

/// One coded access unit plus the keyframe flag transports need for
/// WebCodecs chunk typing.
pub struct EncodedAu {
    pub data: Vec<u8>,
    pub key: bool,
}

// SAFETY: WireEncoder wraps nanocodec's Encoder, whose internal
// `dyn RateControl` is not `Send` — the engine holds no thread-locals or
// shared state, only the marker is missing. In asciline the encoder is
// touched exclusively under the pipeline's `Arc<Mutex<EncoderState>>` (or
// inside a single reader thread), so access is serialized and `Send` here
// introduces no cross-thread sharing.
unsafe impl Send for WireEncoder {}

impl WireEncoder {
    pub fn new(
        cols: usize,
        rows: usize,
        pixel_mode: bool,
        quantizer: u8,
        fps: u32,
        intra_period: u32,
    ) -> Result<WireEncoder> {
        let raster = GridRaster::new(cols, rows, pixel_mode);
        let enc = Self::build_encoder(raster.width(), raster.height(), quantizer, fps, intra_period)?;
        Ok(WireEncoder { raster, enc, qp: quantizer, fps, intra_period })
    }

    fn build_encoder(
        width: usize,
        height: usize,
        quantizer: u8,
        fps: u32,
        intra_period: u32,
    ) -> Result<Encoder<H264Backend>> {
        let config = EncoderConfig {
            codec: Codec::H264,
            width,
            height,
            frame_rate: FrameRate { num: fps as u32, den: 1 },
            quantizer: quantizer as _,
            intra_period: intra_period as _,
            block_log2: 4,
            key_qp_offset: None,
            temporal_layers: 1,
            signal: StreamSignal::default(),
            params: ParamOverrides::default(),
        };
        Encoder::<H264Backend>::new(config).context("nanocodec encoder init failed")
    }

    /// Rebuild the encoder for a fresh stream state (filter/palette changes):
    /// the next encode starts with a keyframe.
    pub fn rebuild(&mut self) -> Result<()> {
        self.enc = Self::build_encoder(
            self.raster.width(),
            self.raster.height(),
            self.qp,
            self.fps,
            self.intra_period,
        )?;
        Ok(())
    }

    pub fn width(&self) -> usize {
        self.raster.width()
    }

    pub fn height(&self) -> usize {
        self.raster.height()
    }

    /// Encode one cell framebuffer; returns Annex-B AU bytes (empty when the
    /// encoder holds the frame — never the case for fixed-QP).
    pub fn encode(&mut self, fb: &[u8]) -> Result<EncodedAu> {
        let i420 = self.raster.rasterize_i420(fb)?;
        let ef = self
            .enc
            .encode_raw(&RawFrame::packed_i420(&i420, self.raster.width(), self.raster.height())?)
            .context("nanocodec encode failed")?;
        Ok(EncodedAu {
            key: ef.metadata.frame_type == nc_encoder::FrameType::Key,
            data: ef.data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 40x24 text grid, 45 frames of drifting cells: full round-trip
    /// rasterize -> encode -> decode, with wire-size accounting.
    #[test]
    fn wire_roundtrip_smoke() {
        let (cols, rows) = (40usize, 24usize);
        let mut enc = WireEncoder::new(cols, rows, false, 30, 30, 45)
            .expect("encoder constructs");
        let mut decoder = nc_h264::Decoder::new();
        let mut total = 0usize;
        let mut shown = 0usize;
        for t in 0..45u32 {
            let mut fb = vec![0u8; cols * rows * 4];
            for cy in 0..rows {
                for cx in 0..cols {
                    let i = (cy * cols + cx) * 4;
                    let t = t as usize;
                    fb[i] = b'`' + ((cx * 7 + t) % 60) as u8;
                    fb[i + 1] = ((cx * 6) % 256) as u8;
                    fb[i + 2] = ((cy * 9 + t * 3) % 256) as u8;
                    fb[i + 3] = ((cx + cy + t) % 256) as u8;
                }
            }
            let au = enc.encode(&fb).expect("encode");
            total += au.data.len();
            if !au.data.is_empty() {
                decoder.decode(&au.data).expect("decoder accepts our stream");
                shown += 1;
            }
        }
        assert_eq!(shown, 45, "fixed-QP: every frame is sent");
        let bpf = total / 45;
        println!(
            "wire smoke: 45 frames, {total} B total, {bpf} B/frame AU, raster {}x{}",
            enc.width(),
            enc.height()
        );
        assert!(bpf > 100, "bitstream suspiciously empty");
        assert!(bpf < 500_000, "fixed-QP 30 grid raster should stay bounded");
    }

    #[test]
    fn raster_dimensions_and_buffer_check() {
        let r = GridRaster::new(40, 24, true);
        let fb = vec![0u8; 40 * 24 * 3];
        let i420 = r.rasterize_i420(&fb).expect("rasterize");
        assert_eq!(i420.len(), r.width() * r.height() * 3 / 2);
        assert_eq!(r.width(), 320);
        assert_eq!(r.height(), 384);
        let fb_text = vec![0u8; 40 * 24 * 4];
        let rt = GridRaster::new(40, 24, false);
        assert!(rt.rasterize_i420(&fb_text).is_ok());
        assert!(r.rasterize_i420(&fb_text).is_err(), "text fb must not fit pixel raster");
    }
}
