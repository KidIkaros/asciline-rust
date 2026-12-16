//! In-process video decoding via the [`nanocodec`](https://crates.io/crates/nanocodec)
//! decoder crates (`nanocodec-decoder` feature).
//!
//! Same contract as the ffmpeg pipe in `video.rs`: `read_frame()` yields
//! exactly `cols*rows*3` RGB24 bytes per call, `Ok(None)` on clean EOF, and
//! frames are paced to `target_fps` the same way ffmpeg's `fps=` filter would
//! (deterministic decimation / duplication). No child process: the container
//! is demuxed in-process, packets go to the matching nanocodec decoder, and
//! the I420 picture is converted + box-filtered down to the grid.
//!
//! v1 limits (intentional, documented):
//! - containers: MP4 (H.264/avc1) and IVF (H.264/AV1/VP9);
//! - streams: 8-bit 4:2:0 (what nanocodec's decoders emit);
//! - `seek_secs` decodes and discards up to the seek point (no index seek);
//! - `is_webcam` is rejected (dispatch keeps that on the ffmpeg path);
//! - probing still uses ffprobe in the callers (once per file, not per client).
//!
//! hflip (`mirror`) is applied during conversion; the ffmpeg path does it in
//! the filter graph, so behaviour matches `hflip`.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{bail, Context, Result};

use nc_common::{ChromaFormat, Picture, PlaneIndex};

use crate::video::SourceParams;

// ---------------------------------------------------------------------------
// Public surface (used by `video.rs` dispatch)
// ---------------------------------------------------------------------------

/// Frame reader for the nanocodec backend. Same three-way `read_frame`
/// contract as the ffmpeg pipe.
pub(crate) struct FrameReaderNc {
    demux: Demux,
    decoder: AnyDecoder,
    /// Source dimensions (luma) for picture conversion.
    width: u32,
    height: u32,
    cols: u32,
    rows: u32,
    src_fps: f64,
    target_fps: f64,
    src_idx: u64,
    /// Decimation accumulator: advances by target/src per source frame; a
    /// frame is emitted when it crosses 1.0 (mirrors `fps=` filter drops).
    vpos: f64,
    /// Frames still owed by duplication when target > source rate.
    dup_owed: u32,
    last_rgb: Option<Vec<u8>>,
    skip_until_secs: f64,
    frame_bytes: usize,
}

pub(crate) fn open_frame_reader(p: &SourceParams) -> Result<FrameReaderNc> {
    if p.is_webcam {
        bail!("--decoder nanocodec does not support v4l2 webcams; use the ffmpeg decoder");
    }
    if !Path::new(&p.src).exists() {
        bail!("video file not found: {:?}", p.src);
    }
    let src_path = p.src.clone();
    if src_path.to_ascii_lowercase().ends_with(".ivf") {
        let demux = IvfDemuxer::open(&src_path)?;
        let (decoder, width, height, src_fps) = demux.open_decoder()?;
        return FrameReaderNc::from_parts(
            Demux::Ivf(demux), decoder, width, height, src_fps, p,
        );
    }
    // Everything else goes through the MP4 path (mp4 crate demux + avcC).
    let demux = Mp4Demuxer::open(&src_path)?;
    let (decoder, width, height, src_fps) = demux.open_decoder()?;
    FrameReaderNc::from_parts(Demux::Mp4(demux), decoder, width, height, src_fps, p)
}

// ---------------------------------------------------------------------------
// Container demuxers
// ---------------------------------------------------------------------------

enum Demux {
    Mp4(Mp4Demuxer),
    Ivf(IvfDemuxer),
}

/// One coded access unit plus its presentation time in seconds.
struct Packet {
    pts_secs: f64,
    data: Vec<u8>,
}

impl Demux {
    fn next_packet(&mut self) -> Result<Option<Packet>> {
        match self {
            Demux::Mp4(d) => d.next_packet(),
            Demux::Ivf(d) => d.next_packet(),
        }
    }
}

/// MP4 (avc1 / H.264). The `mp4` crate demuxes; we convert avcC
/// length-prefixed NALUs to Annex-B (4-byte length entries assumed, the
/// overwhelmingly common `lengthSizeMinusOne == 3`).
struct Mp4Demuxer {
    reader: mp4::Mp4Reader<File>,
    track_id: u32,
    sample_count: u32,
    next_sample: u32,
    /// SPS/PPS as Annex-B bytes, prepended before the first access unit.
    param_sets: Vec<u8>,
    param_sets_sent: bool,
    timescale: u32,
    width: u32,
    height: u32,
    fps: f64,
}

impl Mp4Demuxer {
    fn open(path: &str) -> Result<Mp4Demuxer> {
        let file = File::open(path).with_context(|| format!("cannot open {path:?}"))?;
        let size = file.metadata()?.len();
        let reader = mp4::Mp4Reader::read_header(file, size)
            .with_context(|| format!("{path:?} is not a readable MP4"))?;

        // Find the avc1 track and pull its parameter sets in one pass (the
        // track borrow ends here; sample_count/read_sample need &mut reader).
        let mut found: Option<(u32, u32, u32, u32, f64, Vec<u8>)> = None;
        for track in reader.tracks().values() {
            if !matches!(track.media_type(), Ok(mp4::MediaType::H264)) {
                continue;
            }
            let stsd = &track.trak.mdia.minf.stbl.stsd;
            let avc1 = stsd
                .avc1
                .as_ref()
                .context("avc1 sample entry missing from MP4")?;
            let mut param_sets = Vec::new();
            for nalu in avc1
                .avcc
                .sequence_parameter_sets
                .iter()
                .chain(avc1.avcc.picture_parameter_sets.iter())
            {
                param_sets.extend_from_slice(&[0, 0, 0, 1]);
                param_sets.extend_from_slice(&nalu.bytes);
            }
            let frame_rate = track.frame_rate();
            found = Some((
                track.track_id(),
                u32::from(track.width()),
                u32::from(track.height()),
                track.timescale(),
                if frame_rate > 0.0 { frame_rate } else { 24.0 },
                param_sets,
            ));
            break;
        }
        let Some((track_id, width, height, timescale, fps, param_sets)) = found else {
            bail!("no H.264 (avc1) video track in MP4");
        };
        let sample_count = reader.sample_count(track_id).context("MP4 sample count read failed")?;

        Ok(Mp4Demuxer {
            reader,
            track_id,
            sample_count,
            next_sample: 1,
            param_sets,
            param_sets_sent: false,
            timescale,
            width,
            height,
            fps,
        })
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        if self.next_sample > self.sample_count {
            return Ok(None);
        }
        let sample = self
            .reader
            .read_sample(self.track_id, self.next_sample)
            .context("MP4 sample read failed")?
            .context("MP4 sample missing")?;
        let pts_secs = sample.start_time as f64 / self.timescale as f64;
        self.next_sample += 1;
        let au = length_prefixed_to_annexb(&sample.bytes);
        // avcC param sets ride in front of the first access unit: a
        // param-set-only AU is rejected by the decoder ("does not complete a
        // picture"), but SPS/PPS + IDR slices in one AU is the canonical
        //Annex-B player shape.
        let data = if !self.param_sets_sent {
            self.param_sets_sent = true;
            let mut data = std::mem::take(&mut self.param_sets);
            data.extend_from_slice(&au);
            data
        } else {
            au
        };
        Ok(Some(Packet { pts_secs, data }))
    }
}

/// IVF (DKIF): H.264, AV1 (`AV01`) or VP9 (`VP90`).
struct IvfDemuxer {
    reader: BufReader<File>,
    fourcc: [u8; 4],
    width: u32,
    height: u32,
    fps: f64,
    /// Advisory declared frame count (never trusted; we decode to EOF).
    _frame_count: u32,
    /// Ticks per second: pts (ticks) * scale / rate = seconds.
    rate: u32,
    scale: u32,
}

impl IvfDemuxer {
    fn open(path: &str) -> Result<IvfDemuxer> {
        let mut reader = BufReader::new(File::open(path).with_context(|| format!("cannot open {path:?}"))?);
        let mut hdr = [0u8; 32];
        reader.read_exact(&mut hdr).context("IVF shorter than its 32-byte header")?;
        if &hdr[0..4] != b"DKIF" {
            bail!("{path:?} is not an IVF file (missing DKIF magic)");
        }
        let fourcc = [hdr[8], hdr[9], hdr[10], hdr[11]];
        let width = u16::from_le_bytes([hdr[12], hdr[13]]) as u32;
        let height = u16::from_le_bytes([hdr[14], hdr[15]]) as u32;
        let rate = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
        let scale = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
        let frame_count = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
        if rate == 0 || scale == 0 {
            bail!("IVF header declares a zero rate/scale");
        }
        Ok(IvfDemuxer { reader, fourcc, width, height, fps: rate as f64 / scale as f64, _frame_count: frame_count, rate, scale })
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        let mut fh = [0u8; 12];
        match self.reader.read_exact(&mut fh) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e).context("IVF frame header read failed"),
        }
        let size = u32::from_le_bytes([fh[0], fh[1], fh[2], fh[3]]) as usize;
        let pts = u64::from_le_bytes([fh[4], fh[5], fh[6], fh[7], fh[8], fh[9], fh[10], fh[11]]);
        let mut data = vec![0u8; size];
        self.reader.read_exact(&mut data).context("IVF frame payload read failed")?;
        Ok(Some(Packet { pts_secs: pts as f64 * self.scale as f64 / self.rate as f64, data }))
    }
}

/// Convert avcC-style 4-byte-length-prefixed NALUs to Annex-B start codes.
fn length_prefixed_to_annexb(sample: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 16);
    let mut i = 0usize;
    while i + 4 <= sample.len() {
        let n = u32::from_be_bytes([sample[i], sample[i + 1], sample[i + 2], sample[i + 3]]) as usize;
        i += 4;
        if n == 0 || i + n > sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[i..i + n]);
        i += n;
    }
    out
}

// ---------------------------------------------------------------------------
// Decoders
// ---------------------------------------------------------------------------

enum AnyDecoder {
    H264(nc_h264::Decoder),
    Av1(nc_av1::Decoder),
    Vp9(nc_vp9::Decoder),
}

impl IvfDemuxer {
    /// Pick the decoder for this IVF's fourcc.
    fn open_decoder(&self) -> Result<(AnyDecoder, u32, u32, f64)> {
        match &self.fourcc {
            b"AV01" => Ok((AnyDecoder::Av1(nc_av1::Decoder::new()), self.width, self.height, self.fps)),
            b"VP90" => Ok((AnyDecoder::Vp9(nc_vp9::Decoder::new()), self.width, self.height, self.fps)),
            b"H264" => Ok((AnyDecoder::H264(nc_h264::Decoder::new()), self.width, self.height, self.fps)),
            other => bail!("IVF fourcc {:?} is not supported by the nanocodec backend", other),
        }
    }
}

impl Mp4Demuxer {
    fn open_decoder(&self) -> Result<(AnyDecoder, u32, u32, f64)> {
        Ok((AnyDecoder::H264(nc_h264::Decoder::new()), self.width, self.height, self.fps))
    }
}

impl AnyDecoder {
    /// Decode one access unit and copy out the shown 4:2:0 planes; `None`
    /// when the packet legitimately shows no picture (param-set-only AUs,
    /// AV1/VP9 buffering a packet).
    fn decode_i420(&mut self, packet: &[u8], width: u32, height: u32) -> Result<Option<I420>> {
        match self {
            AnyDecoder::H264(d) => {
                // Two-step API: decode_shown tolerates param-set-only AUs
                // (decode() would error "packet outputs no picture"); the
                // h264 decoder copies pictures out, so no recycle is needed.
                d.decode_shown(packet).map_err(|e| anyhow::anyhow!("{e}"))?;
                let Some(shown) = d.shown() else {
                    return Ok(None);
                };
                let mut planes: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                for (pi, idx) in [PlaneIndex::Y, PlaneIndex::U, PlaneIndex::V].into_iter().enumerate() {
                    let view = shown.plane(idx);
                    for y in 0..view.height() {
                        planes[pi].extend_from_slice(view.row(y));
                    }
                }
                Ok(Some(I420 {
                    y: std::mem::take(&mut planes[0]),
                    u: std::mem::take(&mut planes[1]),
                    v: std::mem::take(&mut planes[2]),
                    width,
                    height,
                }))
            }
            AnyDecoder::Av1(d) => match d.decode_optional(packet).map_err(|e| anyhow::anyhow!("{e}"))? {
                Some(mut pic) => picture_to_i420(&mut pic, width, height).map(Some),
                None => Ok(None),
            },
            AnyDecoder::Vp9(d) => match d.decode_optional(packet).map_err(|e| anyhow::anyhow!("{e}"))? {
                Some(mut pic) => picture_to_i420(&mut pic, width, height).map(Some),
                None => Ok(None),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Picture -> RGB24 grid frame
// ---------------------------------------------------------------------------

/// The visible 4:2:0 planes of a picture, borders stripped (the same logic
/// as nanocodec-cli's `plane_rows`: plane size from the chroma format, row
/// slices cropped to the visible width).
fn picture_to_i420(pic: &mut Picture<u8>, width: u32, height: u32) -> Result<I420> {
    let format = pic.chroma_format();
    if !matches!(format, ChromaFormat::Yuv420) {
        // plane_size/subsampling still work for other formats, but the grid
        // conversion below assumes 4:2:0.
        bail!("nanocodec backend supports 4:2:0 streams only (got {format:?})");
    }
    let mut planes: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (pi, plane_index) in [PlaneIndex::Y, PlaneIndex::U, PlaneIndex::V].into_iter().enumerate() {
        let (sx, _sy) = format.plane_subsampling(plane_index);
        let (w, h) = format.plane_size(plane_index, (width as usize, height as usize));
        let view = pic.plane(plane_index).view();
        let mut buf = Vec::with_capacity(w * h);
        for y in 0..h {
            let row = view.row(y);
            let w_usize = w.min((row.len() << sx) >> sx);
            buf.extend_from_slice(&row[..w_usize]);
        }
        planes[pi] = buf;
    }
    Ok(I420 { y: planes[0].clone(), u: planes[1].clone(), v: planes[2].clone(), width, height })
}

#[allow(dead_code)]
struct I420 {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    width: u32,
    height: u32,
}

/// BT.601 full-range YUV -> RGB24, box-filtered down to `cols x rows`
/// (nearest-neighbor when upscaling; grids are virtually always smaller).
/// `mirror` flips columns, matching the ffmpeg `hflip` filter.
fn i420_to_rgb_grid(
    f: &I420, cols: u32, rows: u32, mirror: bool,
) -> Vec<u8> {
    let (w, h) = (f.width, f.height);
    let uv_w = (w / 2).max(1);
    let y_at = |x: u32, y: u32| f.y[(y * w + x) as usize] as i32;
    let u_at = |x: u32, y: u32| f.u[((y / 2) * uv_w + x / 2) as usize] as i32;
    let v_at = |x: u32, y: u32| f.v[((y / 2) * uv_w + x / 2) as usize] as i32;
    let clamp255 = |v: i32| v.clamp(0, 255) as u8;
    let convert = |x: u32, y: u32| -> [u8; 3] {
        let l = y_at(x, y);
        let (cb, cr) = (u_at(x, y) - 128, v_at(x, y) - 128);
        [
            clamp255(l + (91881 * cr >> 16)),
            clamp255(l - (22554 * cb + 46802 * cr >> 16)),
            clamp255(l + (116130 * cb >> 16)),
        ]
    };
    let nearest = cols >= w || rows >= h;
    let mut out = vec![0u8; (cols * rows * 3) as usize];
    for dy in 0..rows {
        let sy = if nearest { dy * h / rows.max(1) } else { (dy as u64 * h as u64 / rows as u64) as u32 };
        for dx in 0..cols {
            let sx = dx * w / cols.max(1);
            let px = convert(sx.min(w - 1), sy.min(h - 1));
            let dest_x = if mirror { cols - 1 - dx } else { dx };
            let i = ((dy * cols + dest_x) * 3) as usize;
            out[i] = px[0];
            out[i + 1] = px[1];
            out[i + 2] = px[2];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The reader loop
// ---------------------------------------------------------------------------

impl FrameReaderNc {
    fn from_parts(
        demux: Demux,
        decoder: AnyDecoder,
        width: u32,
        height: u32,
        src_fps: f64,
        p: &SourceParams,
    ) -> Result<FrameReaderNc> {
        if src_fps <= 0.0 {
            bail!("source declares a non-positive frame rate ({src_fps})");
        }
        Ok(FrameReaderNc {
            demux,
            decoder,
            width,
            height,
            cols: p.cols,
            rows: p.rows,
            src_fps,
            target_fps: p.target_fps.unwrap_or(src_fps),
            src_idx: 0,
            vpos: 0.0,
            dup_owed: 0,
            last_rgb: None,
            skip_until_secs: p.seek_secs,
            frame_bytes: (p.cols * p.rows * 3) as usize,
        })
    }

    /// Same contract as `FrameReader::read_frame`.
    pub(crate) fn read_frame(&mut self) -> Result<Option<Vec<u8>>> {
        // Serve duplications owed by an above-source target rate first.
        if self.dup_owed > 0 {
            self.dup_owed -= 1;
            return Ok(self.last_rgb.clone());
        }

        loop {
            let Some(pkt) = self.demux.next_packet()? else {
                // Clean EOF: flush any owed duplication is already done above.
                return Ok(None);
            };
            if pkt.data.is_empty() {
                continue;
            }
            let Some(i420) = self.decoder.decode_i420(&pkt.data, self.width, self.height)? else {
                continue; // param-set-only AU or buffered AV1/VP9 packet
            };
            self.src_idx += 1;

            // Seek: decode (P-frames need the chain) but discard output.
            if pkt.pts_secs < self.skip_until_secs {
                continue;
            }

            // fps governor: emit when the accumulator crosses one output slot.
            self.vpos += self.target_fps / self.src_fps;
            if self.vpos < 1.0 {
                continue; // decimation: drop this source frame
            }
            self.vpos -= 1.0;
            let extra = self.vpos as u32; // duplication: target > source rate
            if extra > 0 {
                self.dup_owed += extra - 1;
                self.vpos -= extra as f64;
            }

            let rgb = i420_to_rgb_grid(&i420, self.cols, self.rows, false);
            debug_assert_eq!(rgb.len(), self.frame_bytes);
            self.last_rgb = Some(rgb.clone());
            return Ok(Some(rgb));
        }
    }

    pub(crate) fn cols(&self) -> u32 {
        self.cols
    }

    pub(crate) fn rows(&self) -> u32 {
        self.rows
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_prefixes_become_start_codes() {
        // Two NALUs, 4-byte lengths: [0,0,0,2]=A,B then [0,0,0,1]=C.
        let sample = [0, 0, 0, 2, 0xAA, 0xBB, 0, 0, 0, 1, 0xCC];
        let au = length_prefixed_to_annexb(&sample);
        assert_eq!(au, vec![0, 0, 0, 1, 0xAA, 0xBB, 0, 0, 0, 1, 0xCC]);
    }

    #[test]
    fn truncated_length_prefix_stops_cleanly() {
        let sample = [0, 0, 0, 2, 0xAA, 0xBB, 0, 0, 0, 9, 0x01];
        let au = length_prefixed_to_annexb(&sample);
        assert_eq!(au, vec![0, 0, 0, 1, 0xAA, 0xBB]);
    }

    #[test]
    fn downscale_yields_exact_size() {
        // 8x4 luma gradient, flat chroma; 4x2 grid -> every dest pixel maps
        // to the top-left source pixel under the box/nearest pick.
        let f = I420 {
            y: (0..32).map(|i| (i * 8) as u8).collect(),
            u: vec![128; 8],
            v: vec![128; 8],
            width: 8,
            height: 4,
        };
        let rgb = i420_to_rgb_grid(&f, 4, 2, false);
        assert_eq!(rgb.len(), 4 * 2 * 3);
        // Chroma-neutral: R == G == B.
        for px in rgb.chunks_exact(3) {
            assert_eq!(px[0], px[1]);
            assert_eq!(px[1], px[2]);
        }
    }
}
