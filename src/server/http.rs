//! pacing + WebSocket sends. No per-frame Python/NumPy overhead, no GIL.

use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use anyhow::Result;
use axum::body::Body;
use axum::extract::{Query, State};
use axum::http::header;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use serde::Deserialize;
use tokio::io::AsyncReadExt;

use crate::audio;
use crate::video::probe_video;

// HTTP endpoints
// ────────────────────────────────────────────────────────────────────────────

pub(super) async fn root(State(state): State<Arc<AppState>>) -> Result<Html<String>, StatusCode> {
    let html = tokio::fs::read_to_string(state.web_dir.join("index.html"))
        .await
        .map_err(|_| StatusCode::NOT_FOUND)?;
    Ok(Html(html))
}

pub(super) const STATIC_WHITELIST: &[&str] = &["app.js", "style.css", "codec.js", "wiretest.html"];

pub(super) async fn static_file(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(filename): axum::extract::Path<String>,
) -> Response {
    if !STATIC_WHITELIST.contains(&filename.as_str()) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let mime = match filename.as_str() {
        "app.js" | "codec.js" => "text/javascript",
        "style.css" => "text/css",
        "wiretest.html" => "text/html",
        _ => "application/octet-stream",
    };
    match tokio::fs::read(state.web_dir.join(&filename)).await {
        Ok(bytes) => Response::builder()
            .header(header::CONTENT_TYPE, mime)
            .body(Body::from(bytes))
            .unwrap(),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

#[derive(Deserialize, Default)]
pub(super) struct AudioQuery {
    v: Option<u32>,
    start: Option<f64>,
    token: Option<String>,
}

pub(super) async fn audio_stream(
    State(state): State<Arc<AppState>>,
    Query(q): Query<AudioQuery>,
) -> Response {
    if !token_ok(&state, q.token.as_deref()) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let idx =
        q.v.unwrap_or_else(|| state.current_index.load(Ordering::SeqCst) as u32) as usize;
    let Some(entry) = state.queue.get(idx) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    // Webcam has no audio file; vol 0 → no ffmpeg run (CPU/bandwidth saving).
    if entry.is_webcam || entry.vol == 0 {
        return StatusCode::NO_CONTENT.into_response();
    }
    if !Path::new(&entry.video).exists() {
        return StatusCode::NOT_FOUND.into_response();
    }

    let start = q.start.unwrap_or(0.0);
    let vol = entry.vol;
    let video_path = entry.video.clone();

    let mut args: Vec<String> = vec!["-nostdin".to_string()];
    if start > 0.0 {
        args.push("-ss".to_string());
        args.push(format!("{:.3}", start));
    }
    args.push("-i".to_string());
    args.push(video_path.clone());
    args.extend([
        "-vn".to_string(),
        "-filter:a".to_string(),
        format!("volume={:.3}", audio::ffmpeg_volume(vol)),
        "-acodec".to_string(),
        "libmp3lame".to_string(),
        "-ab".to_string(),
        "128k".to_string(),
        "-ar".to_string(),
        "44100".to_string(),
        "-f".to_string(),
        "mp3".to_string(),
        "-loglevel".to_string(),
        "quiet".to_string(),
        "pipe:1".to_string(),
    ]);
    let mut child = match tokio::process::Command::new("ffmpeg")
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    };
    // Hold an ffmpeg permit for the whole transcode: a flood of `/audio`
    // requests spawns one ffmpeg each, so the semaphore bounds them globally.
    let permit = match state.ffmpeg_permits.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
    };

    let stdout = child.stdout.take().expect("piped stdout");
    let stream = futures_util::stream::unfold(
        (stdout, KillOnDrop::new(child), Some(permit)),
        |(mut s, mut c, permit)| async move {
            let mut buf = vec![0u8; 8192];
            match s.read(&mut buf).await {
                Ok(0) | Err(_) => {
                    c.stop().await; // kill + reap at natural stream end
                    drop(permit); // release the ffmpeg slot
                    None
                }
                Ok(n) => {
                    buf.truncate(n);
                    Some((Ok::<_, std::io::Error>(buf), (s, c, permit)))
                }
            }
        },
    );

    Response::builder()
        .header(header::CONTENT_TYPE, "audio/mpeg")
        .header("Accept-Ranges", "bytes")
        .body(Body::from_stream(stream))
        .unwrap()
}

pub(super) async fn scrub_meta(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ScrubQuery>,
) -> Response {
    if !token_ok(&state, q.token.as_deref()) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !state.thumbnails {
        return json_response(&serde_json::json!({"available": false}));
    }
    let idx =
        q.v.unwrap_or_else(|| state.current_index.load(Ordering::SeqCst) as u32) as usize;
    let Some(entry) = state.queue.get(idx) else {
        return json_response(&serde_json::json!({"available": false}));
    };
    if entry.is_webcam || !Path::new(&entry.video).exists() {
        return json_response(&serde_json::json!({"available": false}));
    }
    let path = entry.video.clone();
    let cache = state.scrub_cache.clone();
    let sprite = {
        let guard = cache.lock().await;
        guard.get(&path).cloned()
    };
    let sprite = match sprite {
        Some(s) => s,
        None => {
            // Build once per video on first request (off the async path).
            // Hold an ffmpeg permit while the sprite is built so thumbnail
            // floods can't spawn unbounded ffmpeg processes.
            let permit = match state.ffmpeg_permits.clone().try_acquire_owned() {
                Ok(p) => p,
                Err(_) => return json_response(&serde_json::json!({"available": false})),
            };
            let path_for_build = path.clone();
            let built = tokio::task::spawn_blocking(move || {
                let r = build_scrub_sprite(&path_for_build, 64, 160);
                drop(permit);
                r
            })
            .await
            .ok()
            .flatten();
            if let Some(s) = built {
                let mut guard = cache.lock().await;
                guard.insert(path.clone(), s.clone());
                s
            } else {
                return json_response(&serde_json::json!({"available": false}));
            }
        }
    };
    let mut meta = sprite.meta.as_object().cloned().unwrap_or_default();
    let vid_id = Path::new(&path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    meta.insert(
        "sprite".into(),
        serde_json::Value::String(format!("/scrub_sprite?v={}&id={}", idx, vid_id)),
    );
    json_response(&serde_json::Value::Object(meta))
}

pub(super) async fn scrub_sprite(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ScrubQuery>,
) -> Response {
    if !token_ok(&state, q.token.as_deref()) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let idx =
        q.v.unwrap_or_else(|| state.current_index.load(Ordering::SeqCst) as u32) as usize;
    let Some(entry) = state.queue.get(idx) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let cache = state.scrub_cache.lock().await;
    match cache.get(&entry.video) {
        Some(s) => Response::builder()
            .header(header::CONTENT_TYPE, "image/jpeg")
            .body(Body::from(s.jpeg.clone()))
            .unwrap(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

#[derive(Deserialize, Default)]
pub(super) struct ScrubQuery {
    v: Option<u32>,
    token: Option<String>,
}

pub(super) fn json_response(v: &serde_json::Value) -> Response {
    Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(v.to_string()))
        .unwrap()
}

/// Owns a spawned child and guarantees it is killed even when the response
/// stream is dropped early (client disconnect): `stop()` reaps it cleanly at
/// natural end-of-stream, `Drop` fires `start_kill` on any other exit path so
/// no ffmpeg orphan outlives the request (the pipe-EPIPE exit is then merely
/// a backstop).
pub(super) struct KillOnDrop {
    child: Option<tokio::process::Child>,
}

impl KillOnDrop {
    fn new(child: tokio::process::Child) -> KillOnDrop {
        KillOnDrop { child: Some(child) }
    }

    async fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill().await;
            let _ = c.wait().await;
        }
    }
}

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.start_kill();
        }
    }
}

/// Build a tiled JPEG hover-preview sprite with a single ffmpeg pass.
pub(super) fn build_scrub_sprite(
    video_path: &str,
    max_count: usize,
    cell_w: u32,
) -> Option<ScrubSprite> {
    let info = probe_video(video_path, false).ok()?;
    let (w0, h0) = (info.width, info.height);
    let fps = if info.fps > 0.0 { info.fps } else { 25.0 };
    let total = if info.frame_count > 0 {
        info.frame_count
    } else {
        (info.duration * fps).round() as u64
    };
    let duration = if total > 0 {
        total as f64 / fps
    } else {
        info.duration
    };
    if duration <= 0.0 || w0 == 0 || h0 == 0 {
        return None;
    }
    let cell_h = (cell_w as f64 * h0 as f64 / w0 as f64).round().max(1.0) as u32;
    let n = (duration as usize).clamp(1, max_count);
    let cols = (n as f64).sqrt().ceil().max(1.0) as u32;
    let rows = (n as f64 / cols as f64).ceil().max(1.0) as u32;
    let interval = duration / n as f64;

    let vf = format!(
        "fps={}/{:0.3},scale={}:{},tile={}x{}",
        n, duration, cell_w, cell_h, cols, rows
    );
    let out = std::process::Command::new("ffmpeg")
        .arg("-nostdin")
        .arg("-i")
        .arg(video_path)
        .args([
            "-vf",
            &vf,
            "-frames:v",
            "1",
            "-q:v",
            "4",
            "-f",
            "image2",
            "-c:v",
            "mjpeg",
        ])
        .arg("-loglevel")
        .arg("error")
        .arg("pipe:1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() || out.stdout.is_empty() {
        return None;
    }
    let meta = serde_json::json!({
        "available": true, "count": n, "gridCols": cols, "gridRows": rows,
        "cellW": cell_w, "cellH": cell_h, "interval": interval, "duration": duration,
    });
    Some(ScrubSprite {
        meta,
        jpeg: out.stdout,
    })
}

// ────────────────────────────────────────────────────────────────────────────
// WebSocket origin check (port of `_origin_allowed`)
// ────────────────────────────────────────────────────────────────────────────

pub(super) fn origin_hostname(origin: &str) -> Option<&str> {
    let after = origin.split_once("//").map(|(_, h)| h).unwrap_or(origin);
    let host = after.split(['/', '?']).next()?;
    let host = host
        .strip_prefix('[')
        .and_then(|h| h.split(']').next())
        .unwrap_or(host);
    Some(host.split(':').next().unwrap_or(host).trim())
}

pub(super) fn origin_allowed(origin: Option<&str>, host_header: Option<&str>) -> bool {
    let Some(origin) = origin else {
        return true; // non-browser clients / tests send no Origin
    };
    let Some(oh) = origin_hostname(origin) else {
        return false;
    };
    if oh.is_empty() || oh == "localhost" || oh == "127.0.0.1" {
        return true;
    }
    // Same-origin over LAN: the Origin hostname equals our Host header hostname.
    if let Some(hh) = host_header {
        if let Some(hhn) = hh.split(':').next() {
            if oh == hhn {
                return true;
            }
        }
    }
    false
}

// ────────────────────────────────────────────────────────────────────────────
use super::{token_ok, AppState, ScrubSprite};
