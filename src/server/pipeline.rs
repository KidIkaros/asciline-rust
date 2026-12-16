//! pacing + WebSocket sends. No per-frame Python/NumPy overhead, no GIL.

use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use crate::codec::CodecEncoder;
use crate::filters;
use crate::mapper::{Mapper, Palette};
use crate::video::{DecoderBackend, FrameReader, SourceParams};

/// Measurement-only per-frame latency logger (`--latency-log <path>`).
///
/// Each record is `frame_index t_read t_encode t_send` in nanoseconds. The
/// timestamps are the monotonic clock converted to wall-clock nanos once at
/// construction, so logs from the server and a client on the *same host*
/// (localhost) are directly comparable and robust to NTP jumps. See
/// `experiments/analyze_latency.py` for the join + percentile report.
pub struct LatencyLog {
    w: std::io::BufWriter<std::fs::File>,
    mono0: std::time::Instant,
    wall0_ns: u128,
    lines: usize,
}

impl LatencyLog {
    pub fn open(path: &str) -> std::io::Result<LatencyLog> {
        Ok(LatencyLog {
            w: std::io::BufWriter::new(std::fs::File::create(path)?),
            mono0: std::time::Instant::now(),
            wall0_ns: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
            lines: 0,
        })
    }

    /// Record one sent frame; `t_*` are `Instant`s taken around read/encode/send.
    pub fn record(
        &mut self,
        index: u32,
        t_read: std::time::Instant,
        t_encode: std::time::Instant,
        t_send: std::time::Instant,
    ) {
        use std::io::Write;
        let ns = |t: std::time::Instant| self.wall0_ns + t.duration_since(self.mono0).as_nanos();
        let _ = writeln!(
            self.w,
            "{index} {} {} {}",
            ns(t_read),
            ns(t_encode),
            ns(t_send)
        );
        self.lines += 1;
        // Flush every record: this is a measurement log, so a record that sits
        // in the BufWriter when the process is killed (e.g. the measurement
        // script SIGTERMs the server after the client finishes) is silently
        // lost and skews the join against the client's complete log. ~120
        // writes/sec is negligible; correctness of the log matters more.
        let _ = self.w.flush();
    }

    pub fn flush(&mut self) {
        use std::io::Write;
        let _ = self.w.flush();
    }
}

impl std::fmt::Debug for LatencyLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LatencyLog")
            .field("lines", &self.lines)
            .finish()
    }
}

#[derive(Debug, Clone)]

// Stream pipeline
// ────────────────────────────────────────────────────────────────────────────

pub(super) enum FrameMsg {
    Frame(Vec<u8>),
    Eof,
    Error(String),
}

/// Client-backpressure state machine, extracted verbatim from `run_stream`.
///
/// Invariants (unit-tested below):
/// - skipping arms only after `BACKLOG_HIGH` was exceeded on TWO consecutive
///   buffer reports; any low report disarms;
/// - the drop budget scales with fps (30% of a second's worth, min 1) so slow
///   clips don't drop forever and fast ones can shed bursts;
/// - skipped frames still advance `frame_index` in the caller — the encoder's
///   delta chain stays coherent; only the counters live here.
pub(super) struct Backpressure {
    pub(super) backlog: i32,
    pub(super) consec_high: i32,
    pub(super) consec_drops: i32,
    pub(super) max_consec_drops: i32,
}

pub(super) const BACKLOG_HIGH: i32 = 15;

impl Backpressure {
    pub(super) fn new(target_fps: f64) -> Self {
        Backpressure {
            backlog: 0,
            consec_high: 0,
            consec_drops: 0,
            max_consec_drops: ((target_fps * 0.3).round().max(1.0)) as i32,
        }
    }

    /// Client reported its queue depth.
    pub(super) fn note_buffer(&mut self, depth: i64) {
        self.backlog = depth.max(0) as i32;
        if self.backlog > BACKLOG_HIGH {
            self.consec_high += 1;
        } else {
            self.consec_high = 0;
        }
    }

    /// Decide whether this frame slot should be skipped. Carries the same side
    /// effects the inline code had (backlog drain + drop count).
    pub(super) fn should_skip(&mut self) -> bool {
        if self.consec_high >= 2 && self.consec_drops < self.max_consec_drops {
            self.backlog -= 1;
            self.consec_drops += 1;
            true
        } else {
            false
        }
    }

    /// A frame was actually sent — the drop streak resets.
    pub(super) fn note_frame_sent(&mut self) {
        self.consec_drops = 0;
    }

    /// Seek/reinit: fresh start for all counters.
    pub(super) fn reset(&mut self) {
        self.backlog = 0;
        self.consec_high = 0;
        self.consec_drops = 0;
    }

    pub(super) fn backlog(&self) -> i32 {
        self.backlog
    }

    pub(super) fn drops(&self) -> i32 {
        self.consec_drops
    }
}

pub(super) enum SendKind {
    Text(String),
    Bytes(Vec<u8>),
}

pub(super) enum EncodedMsg {
    Frame {
        index: u32,
        kind: SendKind,
        raw_size: usize,
    },
}

/// Mapper + codec state owned by the encode side (shared across spawn_blocking calls).
pub(super) struct EncoderState {
    pub(super) enc: CodecEncoder,
    pub(super) mapper: Mapper,
    pub(super) lut: Option<[u8; 256]>,
    pub(super) sharpen_alpha: Option<f32>,
    pub(super) palette: Palette,
    pub(super) mode: u8,
    pub(super) pixel: bool,
    pub(super) adaptive: bool,
    pub(super) cols: usize,
    pub(super) rows: usize,
    /// Wire profile encoder for this stream (`--wire h264` + client opt-in).
    #[cfg(feature = "nanocodec-decoder")]
    wire: Option<crate::wire_nanocodec::WireEncoder>,
}

impl EncoderState {
    pub(super) fn new(cfg: &PipelineConfig) -> EncoderState {
        let qb = match cfg.mode {
            6 => 0,
            5 => 2,
            4 => 3,
            3 => 5,
            2 => 6,
            _ => 0,
        };
        let cell_bytes = if cfg.pixel { 3 } else { 4 };
        EncoderState {
            enc: CodecEncoder::new(cell_bytes, 3, cfg.tolerance),
            mapper: Mapper::default(qb),
            lut: None,
            sharpen_alpha: None,
            palette: Palette::Default,
            mode: cfg.mode,
            pixel: cfg.pixel,
            adaptive: cfg.adaptive,
            cols: cfg.cols as usize,
            rows: cfg.rows as usize,
            #[cfg(feature = "nanocodec-decoder")]
            wire: if cfg.wire {
                // Fixed QP: nanocodec's CBR overshoots ~10x on grid-like
                // content (upstream nanocodec#2).
                const WIRE_QP: u8 = 30;
                let fps = cfg.target_fps.unwrap_or(30.0).round().max(1.0) as u32;
                match crate::wire_nanocodec::WireEncoder::new(
                    cfg.cols as usize,
                    cfg.rows as usize,
                    cfg.pixel,
                    WIRE_QP,
                    fps,
                    300,
                ) {
                    Ok(w) => Some(w),
                    Err(e) => {
                        tracing::warn!("wire encoder init failed, falling back to cell wire: {e:#}");
                        None
                    }
                }
            } else {
                None
            },
        }
    }

    pub(super) fn has_prev(&self) -> bool {
        self.enc.prev().is_some()
    }

    /// Decode + filter + map + encode one frame. Pure CPU work (runs off the async path).
    pub(super) fn produce(&mut self, rgb: Vec<u8>, index: u32) -> EncodedMsg {
        let (cols, rows) = (self.cols, self.rows);
        // Wire profile: rasterize the mapped grid and H.264-encode it. Binary
        // layout: [index BE u32][flags u8][Annex-B AU]; flags bit0 = keyframe.
        #[cfg(feature = "nanocodec-decoder")]
        if let Some(wire) = self.wire.as_mut() {
            let cell_bytes = if self.pixel { 3 } else { 4 };
            let mut fb = vec![0u8; cols * rows * cell_bytes];
            if self.pixel {
                self.mapper.map_pixel(&rgb, cols, rows, &mut fb);
            } else {
                self.mapper.map_ascii(&rgb, cols, rows, &mut fb);
            }
            let au = match wire.encode(&fb) {
                Ok(au) => au,
                Err(e) => {
                    tracing::warn!("wire encode failed at frame {index}: {e:#}");
                    return EncodedMsg::Frame {
                        index,
                        kind: SendKind::Bytes(Vec::new()),
                        raw_size: 0,
                    };
                }
            };
            let mut msg = Vec::with_capacity(5 + au.data.len());
            msg.extend_from_slice(&index.to_be_bytes());
            msg.push(if au.key { 1 } else { 0 });
            msg.extend_from_slice(&au.data);
            return EncodedMsg::Frame {
                index,
                kind: SendKind::Bytes(msg),
                raw_size: 5 + au.data.len(),
            };
        }
        if self.pixel {
            // Live pixel mode ships raw BGR (like the original): no adaptive codec.
            let mut fb = vec![0u8; cols * rows * 3];
            self.mapper.map_pixel(&rgb, cols, rows, &mut fb);
            let mut msg = Vec::with_capacity(4 + fb.len());
            msg.extend_from_slice(&index.to_be_bytes());
            msg.extend_from_slice(&fb);
            return EncodedMsg::Frame {
                index,
                kind: SendKind::Bytes(msg),
                raw_size: 4 + fb.len(),
            };
        }

        let mut gray = Mapper::gray_plane(&rgb, cols, rows);
        if let Some(a) = self.sharpen_alpha {
            filters::sharpen_gray(&mut gray, cols, rows, a);
        }
        if let Some(lut) = &self.lut {
            filters::apply_lut(&mut gray, lut);
        }

        if self.mode == 1 {
            let text = self.mapper.text_frame_with_gray(&gray, cols, rows, index);
            let raw_size = text.len();
            return EncodedMsg::Frame {
                index,
                kind: SendKind::Text(text),
                raw_size,
            };
        }

        let mut fb = vec![0u8; cols * rows * 4];
        self.mapper
            .map_ascii_with_gray(&rgb, &gray, cols, rows, &mut fb);
        let raw_size = 4 + fb.len();
        if self.adaptive {
            let msg = self.enc.encode(&fb, index);
            EncodedMsg::Frame {
                index,
                kind: SendKind::Bytes(msg),
                raw_size,
            }
        } else {
            let mut msg = Vec::with_capacity(4 + fb.len());
            msg.extend_from_slice(&index.to_be_bytes());
            msg.extend_from_slice(&fb);
            EncodedMsg::Frame {
                index,
                kind: SendKind::Bytes(msg),
                raw_size,
            }
        }
    }

    /// Apply runtime filter updates; returns true when a keyframe must be forced.
    pub(super) fn set_filters(
        &mut self,
        lut: Option<[u8; 256]>,
        sharpen_alpha: Option<f32>,
        palette: Option<Palette>,
    ) -> bool {
        let mut keyframe = false;
        if let Some(p) = palette {
            if p != self.palette {
                self.palette = p;
                let qb = match self.mode {
                    6 => 0,
                    5 => 2,
                    4 => 3,
                    3 => 5,
                    2 => 6,
                    _ => 0,
                };
                self.mapper = Mapper::new(&p.chars(), qb);
                keyframe = true;
            }
        }
        if lut != self.lut {
            self.lut = lut;
            keyframe = true;
        }
        if sharpen_alpha != self.sharpen_alpha {
            self.sharpen_alpha = sharpen_alpha;
        }
        if keyframe {
            self.enc.reset();
        }
        // Wire profile: filter/palette changes reshape the raster; rebuild the
        // encoder so the next frame is a fresh keyframe.
        #[cfg(feature = "nanocodec-decoder")]
        if keyframe {
            if let Some(w) = self.wire.as_mut() {
                if let Err(e) = w.rebuild() {
                    tracing::warn!("wire encoder rebuild failed: {e:#}");
                }
            }
        }
        keyframe
    }
}

/// Parameters for one pipeline incarnation (video → frames).
pub(super) struct PipelineConfig {
    pub(super) src: String,
    pub(super) is_webcam: bool,
    pub(super) mirror: bool,
    pub(super) target_fps: Option<f64>,
    pub(super) seek_secs: f64,
    pub(super) cols: u32,
    pub(super) rows: u32,
    pub(super) mode: u8,
    pub(super) pixel: bool,
    pub(super) adaptive: bool,
    pub(super) tolerance: u32,
    /// Decode backend for this stream's frame source (`--decoder`).
    pub(super) backend: DecoderBackend,
    /// Wire profile active for this stream (`--wire h264` + client opt-in).
    /// Read only by the nanocodec encoder path (feature-gated).
    #[cfg_attr(not(feature = "nanocodec-decoder"), allow(dead_code))]
    pub(super) wire: bool,
}

/// Decode thread + encoder state, owned by the async stream task.
pub(super) struct Pipeline {
    pub(super) frame_rx: tokio::sync::mpsc::Receiver<FrameMsg>,
    pub(super) reader: Option<std::thread::JoinHandle<()>>,
    pub(super) reader_pid: Arc<AtomicU32>,
    pub(super) state: Arc<Mutex<EncoderState>>,
    /// Set by the async task to make the next frame get skipped (backpressure).
    pub(super) skip: Arc<AtomicBool>,
}

impl Pipeline {
    pub(super) fn spawn(cfg: PipelineConfig) -> Pipeline {
        let (tx, frame_rx) = tokio::sync::mpsc::channel::<FrameMsg>(4);
        let reader_pid = Arc::new(AtomicU32::new(0));
        let pid = reader_pid.clone();
        let params = SourceParams {
            src: cfg.src.clone(),
            is_webcam: cfg.is_webcam,
            cols: cfg.cols,
            rows: cfg.rows,
            target_fps: cfg.target_fps,
            seek_secs: cfg.seek_secs,
            mirror: cfg.mirror,
            backend: cfg.backend,
        };
        let reader = std::thread::spawn(move || {
            // FrameReader::new publishes the ffmpeg PID before any blocking read,
            // so shutdown() can always SIGKILL it to unblock the pipe.
            let mut reader = match FrameReader::new(&params, &pid) {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.blocking_send(FrameMsg::Error(e.to_string()));
                    return;
                }
            };
            // Shutdown may have raced our ffmpeg spawn (pid was still 0 when it
            // checked); the channel close tells us to exit before reading.
            if tx.is_closed() {
                return;
            }
            loop {
                match reader.read_frame() {
                    Ok(Some(f)) => {
                        if tx.blocking_send(FrameMsg::Frame(f)).is_err() {
                            break;
                        }
                    }
                    Ok(None) => {
                        let _ = tx.blocking_send(FrameMsg::Eof);
                        break;
                    }
                    // ffmpeg died mid-stream: surface it as an error frame (the
                    // stream loop tells the client and stops) instead of the
                    // old silent "EOF → playlist advance". On seek/shutdown the
                    // SIGKILLed child's error lands in a closing channel and is
                    // discarded by `let _` — no behavior change there.
                    Err(e) => {
                        let _ = tx.blocking_send(FrameMsg::Error(format!("{e:#}")));
                        break;
                    }
                }
            }
        });
        let state = Arc::new(Mutex::new(EncoderState::new(&cfg)));
        Pipeline {
            frame_rx,
            reader: Some(reader),
            reader_pid,
            state,
            skip: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Stop decode + encode threads (used for seek/reinit and at stream end).
    ///
    /// Invariant that makes this deadlock-free: `FrameReader::new` publishes the
    /// ffmpeg PID *before* any blocking read. So either
    ///   - pid != 0 → SIGKILL unblocks the pipe read, the thread exits, join returns; or
    ///   - pid == 0 → the thread hasn't reached a blocking read yet; closing the
    ///     channel makes its first blocking_send fail and it exits at once.
    pub(super) fn shutdown(&mut self) {
        let pid = self.reader_pid.load(Ordering::SeqCst);
        if pid != 0 {
            let _ = std::process::Command::new("kill")
                .args(["-9", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        self.frame_rx.close();
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ────────────────────────────────────────────────────────────────────────────
