//! Shared helpers for integration tests that boot the real `asciline-server`
//! binary. Import with `mod common;` from any `tests/*.rs` file.

use std::io::{Read, Write};
use std::process::Stdio;
use std::time::Duration;

pub fn ffmpeg_available() -> bool {
    std::process::Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Create a test video. `tag` distinguishes concurrent tests: they share a
/// process but each needs its own temp file (one test's cleanup must not
/// delete the other's while its server is still probing it).
pub fn make_test_video(tag: &str) -> Option<std::path::PathBuf> {
    if !ffmpeg_available() {
        return None;
    }
    let path =
        std::env::temp_dir().join(format!("asciline_e2e_{}_{}.mp4", std::process::id(), tag));
    // 3 s (not 1 s): the load/e2e suites do multi-step client dances, and under
    // parallel CI load those steps can outrun a 1 s clip — streams then hit
    // natural EOF mid-test and release their slots, flaking healthz assertions.
    // A longer clip keeps every stream alive for the whole test; frame-count
    // expectations in these tests are lower bounds, so more frames are safe.
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30:duration=3",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()?;
    status.success().then_some(path)
}

pub fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// Minimal HTTP GET over a raw TCP socket (no extra deps).
pub fn http_get(port: u16, path: &str) -> String {
    let mut sock = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    write!(
        sock,
        "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut resp = String::new();
    let _ = sock.read_to_string(&mut resp);
    resp
}

/// Spawn `asciline-server` for `video` on `port` with the given extra args.
pub fn spawn_server(video: &str, port: u16, extra: &[&str]) -> tokio::process::Child {
    let bin = env!("CARGO_BIN_EXE_asciline-server");
    let mut cmd = tokio::process::Command::new(bin);
    cmd.arg(video)
        .args(["--mode", "6", "--fps", "30", "--no-thumbnails"])
        .arg("--port")
        .arg(port.to_string());
    for a in extra {
        cmd.arg(a);
    }
    cmd.stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn asciline-server")
}

/// Spawn the server on a free port, retrying on bind-collision death.
/// Returns (port, child) once TCP readiness is reached. The free_port()
/// probe-then-bind window is inherently racy (observed ~1/7 runs under
/// load); an early child exit means we lost that race — try a new port.
pub async fn start_server(video: &str, extra: &[&str]) -> (u16, tokio::process::Child) {
    for attempt in 0..5 {
        let port = free_port();
        let mut child = spawn_server(video, port, extra);
        if wait_ready(&mut child, port).await {
            return (port, child);
        }
        let _ = child.kill().await;
        let _ = child.wait().await;
        eprintln!(
            "port {port} lost the race (attempt {}), retrying",
            attempt + 1
        );
    }
    panic!("server failed to bind after 5 attempts");
}

/// True when the port accepts connections; false if the child died first
/// (bind collision / bad args), so the caller retries instead of waiting
/// out the full readiness timeout against a corpse.
async fn wait_ready(child: &mut tokio::process::Child, port: u16) -> bool {
    for _ in 0..100 {
        if tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .is_ok()
        {
            return true;
        }
        if let Ok(Some(status)) = child.try_wait() {
            eprintln!("server exited early: {status}");
            return false;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}
