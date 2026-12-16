//! Video decoding via the ffmpeg CLI.
//!
//! The original Python project decodes with OpenCV. We decode by spawning the
//! `ffmpeg` binary with `-vf scale=WxH,fps=N` so the resize + decimation happen
//! inside ffmpeg's SIMD-optimized filter graph and only a tiny raw RGB24 frame
//! (`cols*rows*3` bytes) crosses the pipe — no C bindings, no system dev
//! libraries required.
//!
//! Decoding runs on a dedicated OS thread so it overlaps with mapping/encoding
//! and network sends (this is one of the key >30fps wins over the serial
//! Python loop).

use std::io::Read;
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::AtomicU32;

use anyhow::{bail, Context, Result};

/// Metadata probed via `ffprobe`.
#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: f64,
    pub frame_count: u64,
}

/// Parse an ffprobe `r_frame_rate`-style "num/den" string.
fn parse_frac(s: &str) -> Option<f64> {
    let (n, d) = s.split_once('/')?;
    let n: f64 = n.parse().ok()?;
    let d: f64 = d.parse().ok()?;
    if d == 0.0 {
        None
    } else {
        Some(n / d)
    }
}

/// Probe a media file (or v4l2 device) for width/height/fps/duration.
pub fn probe_video(src: &str, is_webcam: bool) -> Result<VideoInfo> {
    let mut cmd = Command::new("ffprobe");
    cmd.arg("-v").arg("error");
    cmd.arg("-select_streams").arg("v:0");
    cmd.arg("-show_entries")
        .arg("stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration");
    cmd.arg("-of").arg("json");
    if is_webcam {
        // v4l2 input: force a frame rate so ffprobe doesn't hang waiting for input.
        cmd.args(["-f", "v4l2", "-framerate", "30"]);
    }
    cmd.arg(src);

    let out = cmd
        .output()
        .with_context(|| format!("failed to run ffprobe on {src:?}"))?;
    if !out.status.success() {
        bail!(
            "ffprobe failed on {:?}: {}",
            src,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).context("ffprobe returned invalid JSON")?;
    let stream = json["streams"]
        .as_array()
        .and_then(|a| a.first())
        .context("no video stream found")?;

    let width = stream["width"].as_u64().unwrap_or(0) as u32;
    let height = stream["height"].as_u64().unwrap_or(0) as u32;
    let fps = stream["avg_frame_rate"]
        .as_str()
        .and_then(parse_frac)
        .or_else(|| stream["r_frame_rate"].as_str().and_then(parse_frac))
        .unwrap_or(24.0);
    let duration = stream["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| stream["duration"].as_f64())
        .unwrap_or(0.0);
    let frame_count = stream["nb_frames"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    Ok(VideoInfo {
        width,
        height,
        fps,
        duration,
        frame_count,
    })
}

/// Decode backend for the video path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DecoderBackend {
    /// ffmpeg CLI pipe (default; supports every source incl. v4l2 webcams).
    #[default]
    Ffmpeg,
    /// In-process nanocodec decoders (MP4-H.264 / IVF-H.264,AV1,VP9).
    /// Requires the `nanocodec-decoder` cargo feature.
    Nanocodec,
}

impl DecoderBackend {
    /// Parse a `--decoder` CLI value.
    pub fn parse(s: &str) -> Result<DecoderBackend> {
        match s {
            "ffmpeg" => Ok(DecoderBackend::Ffmpeg),
            "nanocodec" if cfg!(feature = "nanocodec-decoder") => Ok(DecoderBackend::Nanocodec),
            "nanocodec" => bail!(
                "--decoder nanocodec requires building with --features nanocodec-decoder"
            ),
            other => bail!("unknown --decoder {other:?} (ffmpeg | nanocodec)"),
        }
    }
}

/// Parameters for spawning the ffmpeg decode pipe.
#[derive(Debug, Clone)]
pub struct SourceParams {
    /// Path to the video file, or e.g. `/dev/video0` for webcam mode.
    pub src: String,
    pub is_webcam: bool,
    pub cols: u32,
    pub rows: u32,
    /// Target output fps (`fps=` filter). `None` = native source rate.
    pub target_fps: Option<f64>,
    /// Seek to this second before decoding.
    pub seek_secs: f64,
    /// Horizontal mirror (webcam selfie view).
    pub mirror: bool,
    /// Decode backend (default: ffmpeg pipe).
    pub backend: DecoderBackend,
}

fn build_ffmpeg_cmd(p: &SourceParams) -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.arg("-nostdin").arg("-v").arg("error");
    cmd.arg("-fflags").arg("+genpts");

    if p.is_webcam {
        // v4l2 input options must precede `-i`.
        cmd.args(["-f", "v4l2", "-framerate", "30"]);
    } else if p.seek_secs > 0.0 {
        cmd.args(["-ss", &format!("{:.3}", p.seek_secs)]);
    }

    cmd.arg("-i").arg(&p.src);

    let mut vf = format!("scale={}:{}:flags=bilinear", p.cols, p.rows);
    if let Some(fps) = p.target_fps {
        vf.push_str(&format!(",fps={}", format_fps(fps)));
    }
    if p.mirror {
        vf.push_str(",hflip");
    }
    cmd.args(["-vf", &vf])
        .args(["-pix_fmt", "rgb24", "-f", "rawvideo"])
        .arg("pipe:1");

    cmd
}

/// Format an fps value the way ffmpeg's `fps=` filter accepts it.
fn format_fps(fps: f64) -> String {
    if fps.fract() == 0.0 {
        format!("{:.0}", fps)
    } else {
        format!("{:.6}", fps)
    }
}

/// Reads raw RGB24 frames (`cols*rows*3` bytes each) from an ffmpeg child.
struct FfmpegReader {
    child: Child,
    stdout: ChildStdout,
    cols: u32,
    rows: u32,
    frame_bytes: usize,
}

impl FfmpegReader {
    /// Spawn the ffmpeg decode pipe. The child PID is published into `pid` the
    /// instant the process spawns (before any blocking read) so a concurrent
    /// shutdown can always interrupt a blocked pipe read.
    fn new(p: &SourceParams, pid: &AtomicU32) -> Result<FfmpegReader> {
        if !Path::new(&p.src).exists() && !p.is_webcam {
            bail!("video file not found: {:?}", p.src);
        }
        let mut child = build_ffmpeg_cmd(p)
            .stdin(Stdio::null())
            // stderr is drained to null: `-v error` output is diagnostic only, and
            // leaving the pipe unread would let ffmpeg block forever once the
            // 64KB pipe buffer fills (pathological error-heavy input).
            .stderr(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .context("failed to spawn ffmpeg")?;
        pid.store(child.id(), std::sync::atomic::Ordering::SeqCst);

        let stdout = child.stdout.take().context("no stdout on ffmpeg")?;
        let frame_bytes = (p.cols * p.rows * 3) as usize;
        Ok(FfmpegReader {
            child,
            stdout,
            cols: p.cols,
            rows: p.rows,
            frame_bytes,
        })
    }

    /// Read one frame.
    ///
    /// Returns `Ok(Some(bytes))` for a frame, `Ok(None)` for a CLEAN
    /// end-of-file (ffmpeg exited 0 after producing its output), and `Err`
    /// when ffmpeg died mid-stream or the pipe failed. The three-way
    /// distinction matters: mapping decode death to "EOF" made the server
    /// silently advance the playlist on every crash.
    fn read_frame(&mut self) -> Result<Option<Vec<u8>>> {
        let mut buf = vec![0u8; self.frame_bytes];
        let mut filled = 0usize;
        while filled < self.frame_bytes {
            match self.stdout.read(&mut buf[filled..]) {
                Ok(0) => {
                    // stdout closed: ffmpeg is done or dead — ask it which.
                    // wait() returns promptly here (the child's stdout only
                    // closes at exit for rawvideo pipes).
                    let status = self.child.wait().context("ffmpeg wait failed")?;
                    if status.success() {
                        return Ok(None);
                    }
                    bail!("ffmpeg exited with {status}");
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e).context("ffmpeg pipe read failed"),
            }
        }
        Ok(Some(buf))
    }
}

impl Drop for FfmpegReader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Frame source for a pipeline: the ffmpeg pipe by default, or the in-process
/// nanocodec decoder when built with the `nanocodec-decoder` feature and
/// `SourceParams::backend` says so. Exposes the exact ffmpeg-pipe contract
/// (three-way `read_frame`, `cols*rows*3` RGB24 frames).
pub struct FrameReader {
    pub cols: u32,
    pub rows: u32,
    inner: FrameReaderInner,
}

enum FrameReaderInner {
    Ffmpeg(FfmpegReader),
    #[cfg(feature = "nanocodec-decoder")]
    Nanocodec(crate::video_nanocodec::FrameReaderNc),
}

impl FrameReader {
    /// Open the frame source. The child PID is published into `pid` for the
    /// ffmpeg backend; the nanocodec backend has no child process and leaves
    /// it at 0.
    pub fn new(p: &SourceParams, pid: &AtomicU32) -> Result<FrameReader> {
        match p.backend {
            DecoderBackend::Ffmpeg => {
                let r = FfmpegReader::new(p, pid)?;
                Ok(FrameReader {
                    cols: r.cols,
                    rows: r.rows,
                    inner: FrameReaderInner::Ffmpeg(r),
                })
            }
            DecoderBackend::Nanocodec => {
                #[cfg(feature = "nanocodec-decoder")]
                {
                    let r = crate::video_nanocodec::open_frame_reader(p)?;
                    Ok(FrameReader {
                        cols: r.cols(),
                        rows: r.rows(),
                        inner: FrameReaderInner::Nanocodec(r),
                    })
                }
                #[cfg(not(feature = "nanocodec-decoder"))]
                {
                    let _ = pid;
                    bail!(
                        "--decoder nanocodec requires building with --features nanocodec-decoder"
                    );
                }
            }
        }
    }

    /// Read one frame; see `FfmpegReader::read_frame` for the three-way
    /// contract. The nanocodec backend implements identical semantics.
    pub fn read_frame(&mut self) -> Result<Option<Vec<u8>>> {
        match &mut self.inner {
            FrameReaderInner::Ffmpeg(r) => r.read_frame(),
            #[cfg(feature = "nanocodec-decoder")]
            FrameReaderInner::Nanocodec(r) => r.read_frame(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ffmpeg_ok() -> bool {
        std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    #[test]
    fn parse_frac_edges() {
        assert_eq!(parse_frac("30/1"), Some(30.0));
        assert_eq!(parse_frac("0/0"), None);
        assert_eq!(parse_frac("30000/1001"), Some(30000.0 / 1001.0));
        assert_eq!(parse_frac("24"), None); // no slash → not a fraction
        assert_eq!(parse_frac("x/y"), None);
    }

    #[test]
    fn format_fps_styles() {
        assert_eq!(format_fps(30.0), "30");
        assert_eq!(format_fps(29.97), "29.970000");
    }

    /// An existing-but-empty file makes ffmpeg exit non-zero immediately.
    /// Pre-fix read_frame mapped this to `None` — indistinguishable from a
    /// clean end-of-file, so the playlist advanced silently. It must be an Err.
    #[test]
    fn read_frame_ffmpeg_death_is_err_not_silent_eof() {
        let path = std::env::temp_dir().join(format!("asciline_empty_{}.mp4", std::process::id()));
        std::fs::write(&path, b"").unwrap();
        let pid = AtomicU32::new(0);
        let params = SourceParams {
            src: path.to_str().unwrap().to_string(),
            is_webcam: false,
            cols: 32,
            rows: 18,
            target_fps: None,
            seek_secs: 0.0,
            mirror: false,
            backend: DecoderBackend::Ffmpeg,
        };
        let mut reader = FrameReader::new(&params, &pid).expect("spawn succeeds");
        let err = reader
            .read_frame()
            .expect_err("empty input must surface as Err (ffmpeg died), not Ok(None)");
        assert!(
            format!("{err:#}").contains("ffmpeg exited"),
            "error should name ffmpeg's exit status, got: {err:#}"
        );
        let _ = std::fs::remove_file(path);
    }

    /// A real clip streams frames, then ends with exactly one clean EOF —
    /// and clean EOF is `Ok(None)` (child exited 0), not an error.
    #[test]
    fn read_frame_clean_eof_after_frames() {
        if !ffmpeg_ok() {
            eprintln!("ffmpeg not available — skipping");
            return;
        }
        let dir = std::env::temp_dir().join(format!("asciline_vt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("clip.mp4");
        let st = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x36:rate=10:duration=1",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(st.success(), "lavfi clip generation failed");

        let pid = AtomicU32::new(0);
        let params = SourceParams {
            src: path.to_str().unwrap().to_string(),
            is_webcam: false,
            cols: 32,
            rows: 18,
            target_fps: None,
            seek_secs: 0.0,
            mirror: false,
            backend: DecoderBackend::Ffmpeg,
        };
        let mut reader = FrameReader::new(&params, &pid).expect("spawn succeeds");
        let frame_bytes = (32 * 18 * 3) as usize;
        let mut frames = 0usize;
        while let Some(f) = reader.read_frame().expect("no errors on a healthy clip") {
            assert_eq!(f.len(), frame_bytes);
            frames += 1;
            assert!(frames < 1000, "runaway frame stream");
        }
        assert!(
            (5..=20).contains(&frames),
            "expected roughly ~10 frames from a 1s 10fps clip, got {frames}"
        );
        // EOF must be final: subsequent reads keep returning clean EOF.
        assert_eq!(reader.read_frame().unwrap(), None);
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod ffmpeg_cmd_tests {
    use super::*;

    fn params(seek: f64, fps: Option<f64>, mirror: bool, webcam: bool) -> SourceParams {
        SourceParams {
            src: "clip.mp4".into(),
            is_webcam: webcam,
            cols: 64,
            rows: 36,
            target_fps: fps,
            seek_secs: seek,
            mirror,
            backend: DecoderBackend::Ffmpeg,
        }
    }

    fn argv(cmd: &Command) -> Vec<String> {
        std::iter::once(cmd.get_program())
            .chain(cmd.get_args())
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn base_invocation() {
        let a = argv(&build_ffmpeg_cmd(&params(0.0, None, false, false)));
        let find = |s: &str| a.iter().position(|x| x == s);
        assert_eq!(a[0], "ffmpeg");
        assert!(a.contains(&"-nostdin".to_string()));
        // -v error pair
        let v = find("-v").unwrap();
        assert_eq!(a[v + 1], "error");
        assert!(a.contains(&"-fflags".to_string()) && a.contains(&"+genpts".to_string()));
        assert!(a.windows(2).any(|w| w[0] == "-i" && w[1] == "clip.mp4"));
        let vf = find("-vf").unwrap();
        assert_eq!(a[vf + 1], "scale=64:36:flags=bilinear");
        assert!(a.windows(2).any(|w| w[0] == "-pix_fmt" && w[1] == "rgb24"));
        assert!(a.windows(2).any(|w| w[0] == "-f" && w[1] == "rawvideo"));
        assert_eq!(a.last().unwrap(), "pipe:1");
    }

    #[test]
    fn seek_adds_ss_before_input_only_when_positive() {
        let with = argv(&build_ffmpeg_cmd(&params(2.5, None, false, false)));
        let ss = with.iter().position(|x| x == "-ss").expect("-ss present");
        assert_eq!(with[ss + 1], "2.500");
        assert!(
            with.iter().take(ss).all(|x| x != "-i"),
            "-ss must precede -i"
        );

        let without = argv(&build_ffmpeg_cmd(&params(0.0, None, false, false)));
        assert!(!without.contains(&"-ss".to_string()));
    }

    #[test]
    fn fps_filter_styling_matches_format_fps() {
        let int_fps = argv(&build_ffmpeg_cmd(&params(0.0, Some(30.0), false, false)));
        assert!(int_fps.iter().any(|x| x.ends_with(",fps=30")));
        let frac_fps = argv(&build_ffmpeg_cmd(&params(0.0, Some(29.97), false, false)));
        assert!(frac_fps.iter().any(|x| x.ends_with(",fps=29.970000")));
    }

    #[test]
    fn mirror_appends_hflip() {
        let a = argv(&build_ffmpeg_cmd(&params(0.0, None, true, false)));
        let vf = a.iter().position(|x| x == "-vf").unwrap();
        assert!(a[vf + 1].ends_with(",hflip"));
    }

    #[test]
    fn webcam_uses_v4l2_prefix_and_never_seeks() {
        let a = argv(&build_ffmpeg_cmd(&params(5.0, None, false, true)));
        // v4l2 options come as a contiguous group (after the base flags) and
        // precede -i; seek is ignored entirely in webcam mode.
        assert!(a
            .windows(4)
            .any(|w| w[0] == "-f" && w[1] == "v4l2" && w[2] == "-framerate" && w[3] == "30"));
        assert!(!a.contains(&"-ss".to_string()), "webcam ignores seek");
        let f = a.iter().position(|x| x == "-f").unwrap();
        let i = a.iter().position(|x| x == "-i").unwrap();
        assert!(f < i);
    }
}
