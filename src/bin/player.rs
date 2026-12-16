//! asciline-player — zero-flicker true-color ASCII video player for the terminal.
//!
//! Port of `ascii_video_player2.py`: ffmpeg decodes the video to a tiny grid,
//! pixels are mapped to palette characters + 24-bit ANSI colors (run-length
//! compressed escape codes), and frames are paced at the source FPS.
//!
//! ```text
//! asciline-player video.mp4 --cols 100
//! asciline-player --webcam --cols 100
//! asciline-player movie.ascf            # compiled static clip
//! ```
//!
//! Playback runs at the source frame rate — 60fps sources play at 60fps.

use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use asciline::codec::{
    CodecDecoder, MAX_DECOMPRESSED, TAG_PROFILE, TAG_PROFILE_AQ, TAG_PROFILE_CAQ, TAG_PROFILE_HPEL,
    TAG_PROFILE_QPEL,
};
use asciline::mapper::Mapper;
use asciline::profile::ProfileDecoder;
use asciline::protocol::{parse_ascf_header, AscfSeekIndex, ASCF_MAGIC_V2};
use asciline::video::{probe_video, DecoderBackend, FrameReader, SourceParams};
use clap::Parser;

const CHAR_RATIO: f64 = 0.45;

// terminal control sequences (same as the Python original)
const CURSOR_HOME: &str = "\x1b[H";
const HIDE_CURSOR: &str = "\x1b[?25l";
const SHOW_CURSOR: &str = "\x1b[?25h";
const DISABLE_WRAP: &str = "\x1b[?7l";
const ENABLE_WRAP: &str = "\x1b[?7h";
const BLACK_BG: &str = "\x1b[40m";
const RESET: &str = "\x1b[0m";
const CLEAR_SCREEN: &str = "\x1b[2J";

#[derive(Parser, Debug)]
#[command(
    name = "asciline-player",
    version,
    about = "True-color ANSI ASCII video player (Rust port of ASCILINE)"
)]
struct Args {
    /// Path to a video file or .ascf clip.
    #[arg(default_value = "")]
    video: String,

    /// Decode backend: ffmpeg pipe (default) or in-process nanocodec
    /// (MP4-H.264 / IVF; requires the nanocodec-decoder cargo feature).
    #[arg(long, default_value = "ffmpeg")]
    decoder: String,

    /// Custom character palette, space-separated.
    #[arg(long)]
    palette: Option<String>,

    /// Color quality: 0=max, 3=max speed (bit-shift quantization).
    #[arg(short = 'q', long, default_value_t = 0)]
    quality: u8,

    /// Fixed grid width (0 = auto-fit to terminal).
    #[arg(short = 'c', long, default_value_t = 0)]
    cols: u32,

    /// Use a webcam instead of a video file.
    #[arg(long)]
    webcam: bool,
    #[arg(long, default_value_t = 0)]
    webcam_device: u32,
    #[arg(long, default_value_t = 30)]
    webcam_fps: u32,
    #[arg(long)]
    no_mirror: bool,

    /// Target playback FPS (default: source FPS — no 30fps cap).
    #[arg(long)]
    fps: Option<f64>,

    /// Jump to this time (seconds) before playing — uses the .ascf seek index
    /// (nearest keyframe + forward decode), so any clip can seek instantly.
    #[arg(long, default_value_t = 0.0)]
    seek: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let quantize_bits = args.quality.min(3);
    let palette: Vec<char> = args
        .palette
        .clone()
        .map(|p| {
            p.split_whitespace()
                .filter_map(|c| c.chars().next())
                .collect()
        })
        .unwrap_or_else(|| asciline::DEFAULT_PALETTE.chars().collect());

    if !args.webcam && args.video.is_empty() {
        bail!("a video file is required (or use --webcam)");
    }
    let src = if args.webcam {
        format!("/dev/video{}", args.webcam_device)
    } else {
        args.video.clone()
    };

    // Graceful Ctrl+C: set a flag, exit the loop, restore the terminal.
    let stop = Arc::new(AtomicBool::new(false));
    let s2 = stop.clone();
    let _ = ctrlc::set_handler(move || s2.store(true, Ordering::SeqCst));

    let mapper = Mapper::new(&palette, quantize_bits);

    if is_ascf_file(&src) {
        play_ascf(&src, &stop, args.seek)?;
    } else {
        play_video(&src, &args, &mapper, quantize_bits, &stop)?;
    }
    Ok(())
}

fn is_ascf_file(path: &str) -> bool {
    Path::new(path)
        .extension()
        .map(|e| e.to_string_lossy().eq_ignore_ascii_case("ascf"))
        .unwrap_or(false)
}

/// Grid sizing mirroring the original: fixed --cols, or auto-fit (capped at 160).
fn compute_grid(t_cols: u32, t_lines: u32, vid_w: u32, vid_h: u32, fixed_cols: u32) -> (u32, u32) {
    let aspect = vid_h as f64 / vid_w.max(1) as f64;
    if fixed_cols > 0 {
        return (
            fixed_cols,
            ((fixed_cols as f64 * aspect * CHAR_RATIO).round()).max(1.0) as u32,
        );
    }
    let safe_cols = t_cols.clamp(1, 160);
    if vid_h > vid_w {
        // portrait: fit height first
        let rows = t_lines.max(1);
        let cols = ((rows as f64) / (aspect * CHAR_RATIO)).round().max(1.0) as u32;
        if cols > safe_cols {
            (
                safe_cols,
                ((safe_cols as f64 * aspect * CHAR_RATIO).round()).max(1.0) as u32,
            )
        } else {
            (cols, rows)
        }
    } else {
        // landscape: fit width first
        let cols = safe_cols;
        let rows = ((cols as f64 * aspect * CHAR_RATIO).round()).max(1.0) as u32;
        if rows > t_lines {
            let rows = t_lines.max(1);
            let cols = ((rows as f64) / (aspect * CHAR_RATIO)).round().max(1.0) as u32;
            (cols.max(1), rows)
        } else {
            (cols, rows)
        }
    }
}

fn play_video(
    src: &str,
    args: &Args,
    mapper: &Mapper,
    quantize_bits: u8,
    stop: &Arc<AtomicBool>,
) -> Result<()> {
    let info = probe_video(src, args.webcam).with_context(|| format!("cannot open {src:?}"))?;
    let source_fps = if args.webcam {
        args.webcam_fps as f64
    } else if let Some(f) = args.fps {
        f
    } else {
        info.fps.max(1.0)
    };

    let (t_cols, t_lines) = crossterm::terminal::size()
        .map(|(c, l)| (c as u32, l as u32))
        .unwrap_or((220, 50));
    let (cols, rows) = compute_grid(
        t_cols,
        t_lines.saturating_sub(2),
        info.width,
        info.height,
        args.cols,
    );
    let pad_y = (t_lines.saturating_sub(2).saturating_sub(rows)) / 2;
    let pad_x = " ".repeat((t_cols.saturating_sub(cols) / 2) as usize);

    let orientation = if info.height > info.width {
        "PORTRAIT"
    } else {
        "LANDSCAPE"
    };
    print!(
        "{CLEAR_SCREEN}\x1b[1m[ASCII Player — Rust]\x1b[0m\n  Orientation : {orientation}\n  Video       : {}x{}\n  ASCII       : {cols}x{rows}\n  FPS         : {:.1}\n  Quantization: {} levels/channel\n  Exit        : Ctrl+C\n\n",
        info.width, info.height, source_fps, 2u32.pow(8 - quantize_bits.min(7) as u32)
    );
    let _ = std::io::stdout().flush();

    let target_fps = if args.webcam {
        args.webcam_fps as f64
    } else {
        args.fps.unwrap_or(source_fps)
    };
    let backend = DecoderBackend::parse(&args.decoder)?;
    let params = SourceParams {
        src: src.to_string(),
        is_webcam: args.webcam,
        cols,
        rows,
        target_fps: Some(target_fps),
        seek_secs: 0.0,
        mirror: args.webcam && !args.no_mirror,
        backend,
    };
    let pid = std::sync::atomic::AtomicU32::new(0);
    let mut reader = FrameReader::new(&params, &pid)?;

    let frame_t = Duration::from_secs_f64(1.0 / target_fps);
    let mut stdout = BufWriter::new(std::io::stdout());
    write!(stdout, "{DISABLE_WRAP}{HIDE_CURSOR}{BLACK_BG}")?;
    stdout.flush()?;

    loop {
        let rgb = match reader.read_frame() {
            Ok(Some(rgb)) => rgb,
            Ok(None) => break, // clean EOF
            // A dead decoder is a real error in the terminal player too —
            // report it instead of quietly exiting like a finished video.
            Err(e) => return Err(e.context("video decode failed")),
        };
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let t0 = Instant::now();
        let mut cells = vec![0u8; (cols * rows * 4) as usize];
        mapper.map_ascii(&rgb, cols as usize, rows as usize, &mut cells);
        let frame = render_ansi(&cells, cols as usize, rows as usize, &pad_x, pad_y as usize);
        write!(stdout, "{CURSOR_HOME}{frame}")?;
        stdout.flush()?;
        // pace: wait out the remainder of the frame slot
        let wait = frame_t.saturating_sub(t0.elapsed());
        if wait > Duration::ZERO {
            std::thread::sleep(wait);
        }
    }

    restore_terminal(&mut stdout)?;
    Ok(())
}

/// Jump the reader to the nearest keyframe at/before `target` and arm the
/// skip-until logic so playback resumes at exactly that frame.
fn jump_to(
    reader: &mut std::io::BufReader<std::fs::File>,
    index: &AscfSeekIndex,
    seek_target: &mut Option<u32>,
    target: u32,
) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    match index.floor(target) {
        Some((kf, off)) => {
            reader.seek(SeekFrom::Start(off))?;
            *seek_target = Some(target);
            println!("\x1b[2K\r[Seek] frame {target} (keyframe {kf})");
            let _ = std::io::stdout().flush();
        }
        None => println!(
            "\x1b[2K\r[Seek] frame {target} past end ({})",
            index.total_frames
        ),
    }
    Ok(())
}

/// Restore raw mode on any exit path (including `?` errors and panics).
struct RawModeGuard;
impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let _ = crossterm::terminal::disable_raw_mode();
    }
}

/// Play a compiled `.ascf` clip (v2 `ASC2` headers; legacy `ASCF` tolerated).
fn play_ascf(path: &str, stop: &Arc<AtomicBool>, seek_secs: f64) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    let file = std::fs::File::open(path).with_context(|| format!("cannot open {path:?}"))?;
    let mut reader = std::io::BufReader::new(file);

    let mut header_bytes = [0u8; 18];
    reader.read_exact(&mut header_bytes[..14])?;
    let is_v2 = &header_bytes[..4] == ASCF_MAGIC_V2;
    if is_v2 {
        reader.read_exact(&mut header_bytes[14..])?;
    }
    let header = parse_ascf_header(&header_bytes)?;
    let fps = header.fps as f64;
    let (cols, rows) = (header.cols as u32, header.rows as u32);
    let cell_bytes = if header.pixel { 3 } else { 4 };
    let header_len: u64 = if is_v2 { 18 } else { 14 };

    // ── seek index: built once on open so both `--seek` and the interactive
    //    ←/→ keys can jump instantly. One cheap sequential pass over the
    //    record lengths + 4-byte frame indices (no decompression); rewinds
    //    the reader to the first record afterwards.
    let index = AscfSeekIndex::scan(&mut reader, header_len)
        .with_context(|| format!("seek: cannot index {path:?}"))?;
    reader.seek(SeekFrom::Start(header_len))?;

    // ── initial seek: jump to the nearest keyframe at/before the target
    //    frame and decode forward from there (decoders resync at keyframes). ──
    let mut seek_target: Option<u32> = None;
    if seek_secs > 0.0 {
        let target = (seek_secs * fps).round().max(0.0) as u32;
        match index.floor(target) {
            Some((kf, off)) => {
                reader.seek(SeekFrom::Start(off))?;
                seek_target = Some(target);
                println!(
                    "[Seek] {seek_secs}s → frame {target} ({} keyframes indexed, jump to keyframe {kf} @ {off}B)",
                    index.keyframes.len()
                );
            }
            None => println!(
                "[Seek] target {target} past end ({} frames) — playing from start",
                index.total_frames
            ),
        }
        let _ = std::io::stdout().flush();
    }

    let (t_cols, t_lines) = crossterm::terminal::size()
        .map(|(c, l)| (c as u32, l as u32))
        .unwrap_or((220, 50));
    let pad_y = (t_lines.saturating_sub(2).saturating_sub(rows)) / 2;
    let pad_x = " ".repeat((t_cols.saturating_sub(cols) / 2) as usize);

    print!(
        "{CLEAR_SCREEN}\x1b[1m[ASCII Player — Rust (.ascf)]\x1b[0m\n  File        : {path}\n  ASCII       : {cols}x{rows}\n  Mode        : {}{}\n  FPS         : {fps:.1}\n  Exit        : Ctrl+C / q\n  Seek        : ← / → (±5 s)\n\n",
        header.mode,
        if header.pixel { " [PIXEL]" } else { "" }
    );
    let _ = std::io::stdout().flush();

    // Raw mode delivers key events without Enter (cooked mode is
    // line-buffered); it also disables ONLCR, so every newline this render
    // path emits must be CRLF (see render_ansi / pad_x_per_line).
    crossterm::terminal::enable_raw_mode()?;
    let _guard = RawModeGuard;

    let mut decoder = CodecDecoder::new(cell_bytes);
    let mut pdec = ProfileDecoder::new(); // tag-4 lossy DCT frames (--profile clips)
    let frame_t = Duration::from_secs_f64(1.0 / fps);
    let mut stdout = BufWriter::new(std::io::stdout());
    write!(stdout, "{DISABLE_WRAP}{HIDE_CURSOR}{BLACK_BG}")?;
    stdout.flush()?;

    use crossterm::event::{self, Event, KeyCode, KeyModifiers};
    let seek_step = 5.0; // seconds per ←/→ press
    let mut cur_idx: u32 = 0;
    let mut len_buf = [0u8; 4];
    'play: loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        if reader.read_exact(&mut len_buf).is_err() {
            break; // EOF
        }
        let len = u32::from_be_bytes(len_buf) as usize;
        // Cap before allocating: a malformed file must not be able to claim a
        // multi-GB record. Same cap as a single decompressed frame.
        if len > MAX_DECOMPRESSED {
            bail!("ascf record too large ({len} bytes)");
        }
        let mut msg = vec![0u8; len];
        reader.read_exact(&mut msg)?;

        let t0 = Instant::now();
        if header.mode == 1 {
            let text = String::from_utf8_lossy(&msg);
            if let Some((_, body)) = text.split_once('\n') {
                write!(stdout, "{CURSOR_HOME}{}", pad_x_per_line(body, &pad_x))?;
                stdout.flush()?;
            }
        } else {
            let is_profile = msg.len() > 4
                && matches!(
                    msg[4],
                    TAG_PROFILE
                        | TAG_PROFILE_AQ
                        | TAG_PROFILE_CAQ
                        | TAG_PROFILE_HPEL
                        | TAG_PROFILE_QPEL
                );
            // Profile frames decode to BGR pixels; adaptive frames to cells.
            let (idx, frame) = if is_profile {
                pdec.decode(&msg)?
            } else {
                decoder.decode(&msg)?
            };
            // Decode (stateful!) but don't render frames before the seek target.
            if let Some(t) = seek_target {
                if idx < t {
                    continue;
                }
                seek_target = None;
            }
            cur_idx = idx;
            if header.pixel || is_profile {
                let expect = (cols as usize) * (rows as usize) * 3;
                if frame.len() != expect {
                    bail!(
                        "decoded frame size {} != {}x{}x3 (corrupt or mismatched .ascf)",
                        frame.len(),
                        cols,
                        rows
                    );
                }
                let cells = pixel_to_ansi_cells(&frame);
                let out = render_ansi(&cells, cols as usize, rows as usize, &pad_x, pad_y as usize);
                write!(stdout, "{CURSOR_HOME}{out}")?;
                stdout.flush()?;
            } else {
                let out = render_ansi(&frame, cols as usize, rows as usize, &pad_x, pad_y as usize);
                write!(stdout, "{CURSOR_HOME}{out}")?;
                stdout.flush()?;
            }
        }
        // Frame pacing, polled in ≤50 ms slices so seek/quit keys stay
        // responsive without breaking the playback rate.
        let mut wait = frame_t.saturating_sub(t0.elapsed());
        while wait > Duration::ZERO {
            let step = wait.min(Duration::from_millis(50));
            if event::poll(step).unwrap_or(false) {
                if let Ok(Event::Key(k)) = event::read() {
                    match k.code {
                        KeyCode::Left => {
                            let target = (cur_idx as f64 - seek_step * fps).max(0.0) as u32;
                            jump_to(&mut reader, &index, &mut seek_target, target)?;
                        }
                        KeyCode::Right => {
                            let target = cur_idx + (seek_step * fps).round() as u32;
                            jump_to(&mut reader, &index, &mut seek_target, target)?;
                        }
                        KeyCode::Char('q') | KeyCode::Esc => break 'play,
                        KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                            break 'play;
                        }
                        _ => {}
                    }
                }
                break; // a key was handled — re-check pacing on the next frame
            }
            wait = wait.saturating_sub(step);
        }
        if stop.load(Ordering::SeqCst) {
            break;
        }
    }

    restore_terminal(&mut stdout)?;
    Ok(())
}

/// Pixel-mode BGR frames → `[block_char, r, g, b]` cells so the ANSI renderer works.
fn pixel_to_ansi_cells(frame: &[u8]) -> Vec<u8> {
    frame
        .chunks_exact(3)
        .flat_map(|px| [b' ', px[2], px[1], px[0]])
        .collect()
}

/// Center `body` with `pad_x` before each line (matches the Python padding).
/// Uses CRLF: the player runs in raw mode, which disables ONLCR (LF alone
/// would not return the cursor to column 0).
fn pad_x_per_line(body: &str, pad_x: &str) -> String {
    let body = body.replace('\n', "\r\n");
    if pad_x.is_empty() {
        body
    } else {
        format!("{pad_x}{}", body.replace("\r\n", &format!("\r\n{pad_x}")))
    }
}

/// Build one ANSI frame: RLE escape codes (a new `38;2;r;g;b` only when the
/// color changes), global color tracking across rows like the original.
fn render_ansi(cells: &[u8], cols: usize, rows: usize, pad_x: &str, pad_y: usize) -> String {
    let mut s = String::with_capacity(cols * rows * 8 + pad_y);
    let mut prev = (-1i16, -1i16, -1i16);
    for y in 0..rows {
        if y == 0 {
            for _ in 0..pad_y {
                s.push_str("\r\n");
            }
        } else {
            s.push_str("\r\n");
        }
        for x in 0..cols {
            let cell = &cells[(y * cols + x) * 4..(y * cols + x) * 4 + 4];
            let (r, g, b) = (cell[1] as i16, cell[2] as i16, cell[3] as i16);
            if (r, g, b) != prev {
                s.push_str(&format!("\x1b[38;2;{};{};{}m", cell[1], cell[2], cell[3]));
                prev = (r, g, b);
            }
            // cell[0] is the ASCII byte of the palette character (wire format)
            s.push(cell[0] as char);
        }
    }
    if !pad_x.is_empty() {
        // pad_x applies at the start of every line (after each CRLF).
        s = format!("{pad_x}{}", s.replace("\r\n", &format!("\r\n{pad_x}")));
    }
    s
}

fn restore_terminal(out: &mut BufWriter<std::io::Stdout>) -> Result<()> {
    writeln!(out, "{ENABLE_WRAP}{SHOW_CURSOR}{RESET}")?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(ch: u8, r: u8, g: u8, b: u8) -> [u8; 4] {
        [ch, r, g, b]
    }

    #[test]
    fn grid_fixed_cols_uses_char_ratio() {
        // aspect 1080/1920 = 0.5625 → 240 * 0.5625 * 0.45 = 60.75 → 61
        assert_eq!(compute_grid(120, 40, 1920, 1080, 240), (240, 61));
        // extreme wide aspect clamps rows to >= 1
        assert_eq!(compute_grid(120, 40, 2000, 2, 80).1, 1);
    }

    #[test]
    fn grid_auto_landscape_fits_width_then_height() {
        // 120 cols fits: rows = round(120*0.5625*0.45)=round(30.375)=30 <= 40 lines
        assert_eq!(compute_grid(120, 40, 1920, 1080, 0), (120, 30));
        // height-limited: rows would be 30 > 20 lines → fit rows instead,
        // cols = round(20 / (0.5625*0.45)) = round(79.01) = 79
        assert_eq!(compute_grid(120, 20, 1920, 1080, 0), (79, 20));
        // terminal width caps at 160
        assert_eq!(compute_grid(500, 200, 640, 360, 0).0, 160);
    }

    #[test]
    fn grid_auto_portrait_fits_height_then_width() {
        // aspect 1920/1080 = 1.778; rows=50 → cols = round(50/(1.778*0.45))
        // = round(62.5) = 63 (f64::round: half away from zero)
        let (c, r) = compute_grid(100, 50, 1080, 1920, 0);
        assert_eq!(r, 50);
        assert_eq!(c, 63);
        // narrow terminal triggers the clamp branch: cols 63 > safe 40
        let (c, r) = compute_grid(40, 50, 1080, 1920, 0);
        assert_eq!((c, r), (40, 32)); // rows = round(40*1.778*0.45) = 32
    }

    #[test]
    fn pixel_cells_swap_bgr_into_wire_layout() {
        assert_eq!(pixel_to_ansi_cells(&[10, 20, 30]), vec![b' ', 30, 20, 10]);
        assert!(pixel_to_ansi_cells(&[]).is_empty());
        // chunks_exact ignores a trailing partial pixel
        assert_eq!(pixel_to_ansi_cells(&[1, 2, 3, 99]).len(), 4);
    }

    #[test]
    fn pad_normalizes_lf_and_prefixes_every_line() {
        assert_eq!(pad_x_per_line("a\nb", ""), "a\r\nb");
        assert_eq!(pad_x_per_line("a\nb", ">>"), ">>a\r\n>>b");
        // Quirk (pinned): pre-existing CR survives, so CRLF input gains a
        // doubled CR ("\r" + normalized "\r\n"). Callers pass LF-only text.
        assert_eq!(pad_x_per_line("a\r\nb", ""), "a\r\r\nb");
    }

    #[test]
    fn render_minimal_exact_string() {
        let cells = cell(b'#', 255, 0, 0);
        assert_eq!(render_ansi(&cells, 1, 1, "", 0), "\x1b[38;2;255;0;0m#");
    }

    #[test]
    fn render_rle_suppresses_repeat_colors_globally() {
        // same color in both cells of one row: exactly one escape
        let mut cells = Vec::new();
        cells.extend_from_slice(&cell(b'A', 1, 2, 3));
        cells.extend_from_slice(&cell(b'B', 1, 2, 3));
        let s = render_ansi(&cells, 2, 1, "", 0);
        assert_eq!(s.matches("38;2;").count(), 1);
        assert!(s.ends_with("AB"));

        // color change mid-row emits a second escape
        let mut cells = Vec::new();
        cells.extend_from_slice(&cell(b'A', 1, 2, 3));
        cells.extend_from_slice(&cell(b'B', 9, 9, 9));
        assert_eq!(render_ansi(&cells, 2, 1, "", 0).matches("38;2;").count(), 2);

        // global tracking ACROSS rows: returning to row 0's color after a
        // different row still needs a fresh escape...
        let mut cells = Vec::new();
        cells.extend_from_slice(&cell(b'A', 1, 2, 3));
        cells.extend_from_slice(&cell(b'B', 9, 9, 9));
        cells.extend_from_slice(&cell(b'C', 1, 2, 3));
        let s = render_ansi(&cells, 1, 3, "", 0);
        assert_eq!(s.matches("38;2;").count(), 3);
        // ...and consecutive same-color rows share none
        let mut cells = Vec::new();
        for _ in 0..2 {
            cells.extend_from_slice(&cell(b'X', 4, 5, 6));
            cells.extend_from_slice(&cell(b'Y', 4, 5, 6));
        }
        let s = render_ansi(&cells, 2, 2, "", 0);
        assert_eq!(s.matches("38;2;").count(), 1);
        assert_eq!(s.matches("\r\n").count(), 1); // one row separator
    }

    #[test]
    fn render_padding_shapes_output() {
        // pad_y: two blank lines before row 0
        let cells = cell(b'#', 0, 0, 0);
        let s = render_ansi(&cells, 1, 1, "", 2);
        assert!(s.starts_with("\r\n\r\n"));
        // pad_x: prefix on first line and after each CRLF
        let mut two_rows = Vec::new();
        two_rows.extend_from_slice(&cell(b'A', 1, 1, 1));
        two_rows.extend_from_slice(&cell(b'B', 2, 2, 2));
        let s = render_ansi(&two_rows, 1, 2, "|", 0);
        assert!(s.starts_with("|"));
        assert!(s.contains("\r\n|"));
        // total glyphs preserved regardless of padding/escapes
        let glyphs: String = s.chars().filter(|c| *c == 'A' || *c == 'B').collect();
        assert_eq!(glyphs, "AB");
    }
}
