# External Integrations

**Analysis Date:** 2026-08-22

## APIs & External Services

**ffmpeg CLI (external process — the only external dependency):**

The engine deliberately uses the `ffmpeg`/`ffprobe` *binaries* instead of C bindings. Both must be on PATH; all invocation is via `std::process::Command` (sync, decode thread / blocking pool) or `tokio::process::Command` (async `/audio`).

- **Video probe** (`ffprobe`) — `src/video.rs`, `probe_video()`
  - Args: `-v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration -of json <src>`
  - Webcam mode prepends `-f v4l2 -framerate 30` so probing doesn't hang
  - Output parsed as `serde_json::Value`; fps falls back to 24.0 when unparseable
- **Decode pipe** (`ffmpeg`) — `src/video.rs`, `build_ffmpeg_cmd()` + `FrameReader::new()`
  - Args: `-nostdin -v error -fflags +genpts [-ss <seek>] -i <src> -vf scale=<cols>:<rows>:flags=bilinear[,fps=<n>][,hflip] -pix_fmt rgb24 -f rawvideo pipe:1`
  - Webcam input: `-f v4l2 -framerate 30` before `-i`
  - Reads exactly `cols*rows*3` raw RGB24 bytes per frame off child stdout on a dedicated OS thread; stderr is drained to null to avoid a full-pipe deadlock
  - Child PID published into an `AtomicU32` before any blocking read so shutdown can SIGKILL it; `Drop for FrameReader` kills + reaps (`src/video.rs`)
- **Audio transcode** (`ffmpeg`, async) — `src/server.rs`, `audio_stream()` handler for `GET /audio`
  - Args: `-nostdin [-ss <start>] -i <video> -vn -filter:a volume=<mult> -acodec libmp3lame -ab 128k -ar 44100 -f mp3 -loglevel quiet pipe:1`
  - Streamed chunk-by-chunk as an `audio/mpeg` response body via `stream::unfold` over child stdout; `KillOnDrop` guarantees no ffmpeg orphan on client disconnect (`src/server.rs`)
  - Volume multiplier derived from the 0–5 knob in `src/audio.rs` (`ffmpeg_volume()`); `vol == 0` or webcam returns 204 without spawning ffmpeg
  - Requires an ffmpeg build with libmp3lame
- **Scrub thumbnail sprite** (`ffmpeg`) — `src/server.rs`, `build_scrub_sprite()`
  - Single pass: `-vf fps=<n>/<duration>,scale=<w>:<h>,tile=<cols>x<rows> -frames:v 1 -q:v 4 -f image2 -c:v mjpeg pipe:1` → one tiled JPEG held in memory
- **Compile-time audio sidecar** (`ffmpeg`) — `src/bin/compile.rs`, `extract_audio()`
  - `-y -i <video> -vn -acodec libmp3lame -ab 128k -ar 44100 <out>.mp3`; on failure the sidecar is deleted and compilation continues silently ("compiling silent clip")
- **Render output muxing** (documented workflow) — `src/bin/render.rs` header: writes P6 PPM frames for later conversion, e.g. `ffmpeg -framerate 30 -i frames/frame_%06d.ppm -vf scale=640:-2 out.mp4`
- **Cache warm-up** (`ffmpeg`) — `src/bin/server.rs` decodes 1 frame of the first queue entry at startup to warm the page cache
- **Process signaling** — pipeline shutdown shells out to `kill -9 <pid>` (`src/server.rs`, `Pipeline::shutdown`); Linux-specific

**Missing-binary behavior:** spawn failure surfaces as `anyhow` context errors ("failed to run ffprobe on …", "failed to spawn ffmpeg", `src/video.rs`). WebSocket clients receive a text `Error:` message; `/audio` returns 500; `/scrub` reports `{"available": false}`.

**Upstream project reference:** README links the original Python ASCILINE at `https://github.com/YusufB5/ASCILINE` (reference only; its codec is vendored at `experiments/vendor/codec.py` for differential testing).

## Network Surface

Axum router defined in `src/server.rs`, `app()` (single source of truth, also used by the e2e test):

| Route | Purpose |
|---|---|
| `GET /` | Serves `web/index.html` from the discovered web dir |
| `GET /static/{filename}` | Whitelist only: `app.js`, `style.css`, `codec.js` (`STATIC_WHITELIST`) |
| `GET /audio?v=&start=&token=` | MP3 transcode stream (`audio/mpeg`, `Accept-Ranges: bytes`); 204 if webcam/muted; 503 when the ffmpeg semaphore is exhausted |
| `GET /scrub?v=&token=` | JSON sprite metadata `{available,count,gridCols,gridRows,cellW,cellH,interval,duration,sprite}` |
| `GET /scrub_sprite?v=&id=&token=` | Tiled JPEG (`image/jpeg`) from in-memory cache |
| `GET /healthz` | JSON liveness `{status:"ok",clients:{in_use,max}}` (Docker healthcheck target) |
| `WS /ws?codec=adaptive&token=` | Live frame stream |

**WebSocket protocol (`/ws`)** — implemented in `run_stream()` (`src/server.rs`), handshake builder `init_message()` (`src/protocol.rs`):
1. Server sends text `INIT:{fps}:{mode}:{cols}:{rows}:{pixel}:{queue_idx}:{duration:.3f}:{seek}:{webcam}` (Python-float formatting via `py_float`)
2. Server sends binary frames framed `[4B frame_index big-endian][1B tag][payload]` where payload is zlib-compressed per the tag semantics (`write_message`, `src/codec.rs`)
3. Client sends JSON text commands consumed between frames: `{"type":"pause"|"seek"|"buffer"|"reinit", ...}` plus filter updates (palette/LUT/sharpen changes force a keyframe) — bounded command queue of 256
4. Origin check (`origin_allowed`, `src/server.rs`): localhost/127.0.0.1 and same-host LAN origins allowed; missing Origin (non-browser) allowed; otherwise 403

**Codec tags** — identical constants on both sides of the wire:
- Rust: `TAG_RAW=0`, `TAG_ZLIB=1`, `TAG_DELTA=2`, `TAG_RLE_FULL=3`, `TAG_PROFILE=4`, `TAG_PROFILE_AQ=5`, `TAG_PROFILE_HPEL=6`, `TAG_PROFILE_QPEL=7` (`src/codec.rs`)
- Browser: same constants at the top of `web/codec.js` (line 24)
- Byte-compatibility is enforced in CI by the Node differential checkers (`experiments/check_*.js`) running against committed vectors (`experiments/vectors_python.bin`, `experiments/vectors_profile_py.bin`, regenerated Rust-side bins)

**Browser client ↔ server contract:** `web/app.js` opens `${location.host}/ws?codec=adaptive` (line ~223), parses `INIT:` messages in `ws.onmessage`, fetches `/audio?...&t=<cache-buster>` (lines ~317, ~651) and `/scrub?v=&t=` (line ~705). Any wire change must update `web/app.js` + `web/codec.js` and pass the differential jobs.

## Data Storage

**Databases:** None. No ORM, no embedded DB.

**File Storage:** Local filesystem only.
- Inputs: video files referenced by the play queue (`--video` / `--folder` / `--playlist` JSON resolved in `src/queue.rs`; webcam device path like `/dev/video0`)
- Outputs: `.ascf` compiled clips + sibling `.mp3` audio written by `asciline-compile` (`src/bin/compile.rs`); PPM frames written by `asciline-render`
- `.ascf` container format (`src/protocol.rs`): v2 header magic `ASC2`, 18 bytes — fps f32 BE, mode u8, pixel u8, cols u16 BE, rows u16 BE, total_frames u32 BE (`write_ascf_header`); legacy magic `ASCF` (14-byte header, no total_frames) still parsed. Records follow: `[4B BE record length][4B BE frame index][zlib payload]`
- Seek index: scan-on-open keyframe table built by `AscfSeekIndex::scan` (`src/protocol.rs`) — records every record whose index hits `KEYFRAME_INTERVAL = 48` (`src/codec.rs`); no decompression needed since framing exposes the index. `floor(target)` gives the nearest preceding keyframe offset
- Decompression-bomb guard: `MAX_DECOMPRESSED = 64 MiB` enforced in encoder and decoder paths (`src/codec.rs`)

**Caching:** In-memory only — scrub-sprite JPEG cache keyed by video path (`AppState.scrub_cache`, `src/server.rs`); startup page-cache warm-up of the first video (`src/bin/server.rs`).

## Authentication & Identity

**Auth Provider:** None (no external identity service). Custom optional shared-secret gate:
- Token set via `--token` CLI flag or `ASCILINE_TOKEN` env (`src/bin/server.rs`, clap `env` fallback with `hide_env_values`); empty string treated as unset
- When set, `/ws`, `/audio`, `/scrub*` require `?token=<secret>` (`token_ok()`, plain string comparison by design, `src/server.rs`)
- Additional WS origin allow-list described above
- Default posture: bind `127.0.0.1:8000`; public exposure expects the Caddy proxy (`deploy/Caddyfile`) plus token auth

## Monitoring & Observability

**Error Tracking:** None (no Sentry/crash reporting).

**Logs:**
- Human status/banners on stdout via `println!` (queue listing, PLAYING/AUTO/REINIT events)
- Structured lifecycle/error logs via `tracing` + `tracing-subscriber` fmt with `EnvFilter` from `RUST_LOG` (`src/bin/server.rs`)
- Optional per-frame latency log: `--latency-log <path>` writes `frame_index t_read t_encode t_send` wall-clock nanoseconds (`LatencyLog`, `src/server.rs`); analyzed by `experiments/analyze_latency.py`

**Health checks:** `GET /healthz` returning connection-capacity JSON; wired into the Docker `HEALTHCHECK` (`Dockerfile`).

## CI/CD & Deployment

**Hosting:** Self-hosted only. Three provided deployment paths (all documented in `DEPLOYMENT.md`):
- Bare metal via systemd unit `deploy/asciline.service` (hardened: `ProtectSystem=strict`, `PrivateTmp`, `NoNewPrivileges`, reads optional `EnvironmentFile=-/etc/asciline/env`)
- Docker Compose `deploy/docker-compose.yml` (builds from repo `Dockerfile`; binds host `127.0.0.1:8765` → container 8000; `mem_limit: 1g`, `pids_limit: 512`; mounts media volume)
- TLS termination via Caddy `deploy/Caddyfile` (`reverse_proxy 127.0.0.1:8765`, `flush_interval -1` so long audio streams aren't buffered)
- No container registry push; no cloud hosting integration

**CI Pipeline:** GitHub Actions, `.github/workflows/ci.yml` (push/PR to main). Jobs:
1. `check` — rustfmt check, clippy `-D warnings`, `cargo check --workspace`
2. `test` — apt installs ffmpeg; `cargo test`; bit-exact differential harnesses (`cargo test --test decode_profile_vectors/--ignored`, then `node experiments/check_profile_vectors.js` etc.); browser-decoder playback of committed samples via `experiments/play_ascf.js`; e2e server test (`cargo test --test e2e_server`, real binary over WebSocket); compile quality-gate smoke test (PSNR threshold must fail above threshold)
3. `fuzz` — nightly cargo-fuzz build + 45s smoke per target ×4; fails if crash artifacts appear in `fuzz/artifacts`
4. `corpus-check` — regenerates `fuzz/corpus` via `experiments/make_fuzz_corpus.sh` and fails on byte drift
5. `vectors-check` — regenerates Python differential vectors (numpy) and compares against committed bins
6. `samples-check` — sha256-verifies pinned source videos under `samples/source/`, ffprobe-validates evidence MP4s (frame-rate assertions), guards against stale synthetic evidence references
7. `security-audit` — `cargo audit`

**Release Pipeline:** `.github/workflows/release.yml` on `v*` tags — builds all four release binaries, packages `asciline-<tag>-linux-x86_64.tar.gz` (bins + `web/` + `deploy/` + docs + `install.sh`) and a separate evidence tarball from `samples/`, writes `checksums.txt` + `BUILD_INFO.txt`, publishes a GitHub Release via `softprops/action-gh-release@v2` with `RELEASE-NOTES.md` body (`permissions: contents: write`).
Actions used: `actions/checkout@v7`, `dtolnay/rust-toolchain@stable`, `Swatinem/rust-cache@v2`.

**Installer:** `install.sh` — builds release binaries with cargo, installs the four bins to `$PREFIX/bin` (default `~/.local`), warns if ffmpeg/ffprobe are absent.

**Sample distribution:** Sample `.ascf` files, evidence GIFs/MP4s, and pinned sources live inside the repository under `samples/` and are referenced from `README.md` via relative paths; they ship in the release evidence tarball rather than being hosted externally.

## Environment Configuration

**Required env vars:** None strictly required.

**Recognized env vars:**
- `RUST_LOG` — tracing filter (compose default `info`; systemd unit sets `RUST_LOG=info`)
- `ASCILINE_TOKEN` — optional auth token (clap env fallback for `--token`)
- `PREFIX` — install destination override for `install.sh` only

**Secrets location:** Operator-managed outside git — systemd `EnvironmentFile=/etc/asciline/env` (chmod 600, documented in `deploy/asciline.service` comments) or compose `environment:` passthrough. No `.env`, `.env.example`, or credential files exist in the repository tree (note: `DEPLOYMENT.md` mentions creating a compose `.env`, but no template file is committed — values come from `deploy/docker-compose.yml`'s `${...:-}` substitutions).

## Webhooks & Callbacks

**Incoming:** None.

**Outgoing:** None.

---

*Integration audit: 2026-08-22*
