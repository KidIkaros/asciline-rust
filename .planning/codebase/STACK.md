# Technology Stack

**Analysis Date:** 2026-08-22

## Languages

**Primary:**
- Rust (edition 2021) — all engine code: library crate `asciline` (`src/lib.rs`) plus four binaries `asciline-server`, `asciline-player`, `asciline-compile`, `asciline-render` (declared in `Cargo.toml` `[[bin]]` entries, sources in `src/bin/`)
- JavaScript (ES6+, no build step) — browser client served by the server: `web/app.js` (UI + WebSocket/audio/scrub logic), `web/codec.js` (decoder). Must stay byte-compatible with the Rust wire format; enforced by differential checkers in CI

**Secondary:**
- Python 3 (+ numpy) — experiment tooling only: vector generators `experiments/gen_python_vectors.py`, `experiments/gen_profile_vectors.py` against the vendored original codec `experiments/vendor/codec.py`; latency analysis `experiments/analyze_latency.py`
- Node.js — experiment tooling only: differential checkers (`experiments/check_rust_vectors.js`, `experiments/check_profile_vectors.js`, `experiments/check_profile_aq_vectors.js`, `experiments/check_profile_hpel_vectors.js`, `experiments/check_profile_qpel_vectors.js`) and sample playback harness `experiments/play_ascf.js`. Not required at runtime
- POSIX sh — installer `install.sh`; shell experiment scripts (`experiments/make_fuzz_corpus.sh`, `experiments/compare_zlib_backends.sh`, etc.)

## Runtime

**Environment:**
- Native compiled binaries; no VM/runtime needed. Server builds a tokio multi-thread runtime with 4 worker threads (`src/bin/server.rs`, `rt.block_on` block)
- External process dependency at runtime: `ffmpeg` and `ffprobe` must be on PATH (see INTEGRATIONS.md)

**Package Manager:**
- Cargo (stable channel in CI via `dtolnay/rust-toolchain@stable`)
- Lockfile: present — `Cargo.lock` (lockfile format v4), committed

**Toolchain versions:**
- MSRV: Rust 1.87 (pinned builder image comment in `Dockerfile`: "1.87 = the crate's MSRV, is_multiple_of"; `install.sh` states "Rust 1.87+")
- Local dev toolchain observed: rustc/cargo 1.97.1

## Frameworks

**Core:**
- axum 0.8 (features: `ws`, `tokio`) — HTTP + WebSocket server, router built in `src/server.rs` (`app()`)
- tokio 1 (features: `full`) — async runtime, channels, semaphores, fs, process (`tokio::process::Command` for `/audio`)

**Testing:**
- proptest 1 (dev-dependency) — property-based malformed-input harnesses for decoders (stable-channel alternative to the fuzz crate)
- libfuzzer-sys 0.4 via cargo-fuzz — separate crate `fuzz/` with 4 targets: `fuzz_parse_ascf`, `fuzz_adaptive_decode`, `fuzz_profile_decode`, `fuzz_ascf_stream` (`fuzz/Cargo.toml`); runs on nightly only

**Build/Dev:**
- cargo + release profile tuning (`Cargo.toml` `[profile.release]`: opt-level 3, `lto = "thin"`, codegen-units 4)
- rustfmt + clippy enforced in CI (`cargo fmt --all --check`, `cargo clippy --all-targets -- -D warnings` in `.github/workflows/ci.yml`)
- Docker multi-stage build (`Dockerfile`: `rust:1.87-bookworm` builder → `debian:bookworm-slim` runtime)

## Key Dependencies

**Critical:**
- flate2 1 (`default-features = false`, features `["rust_backend"]`) — zlib framing for every codec tag payload and the `.ascf` container. Pure-Rust miniz_oxide backend chosen deliberately after measurement: ~23% smaller `.ascf` files than zlib-rs on the adaptive pixel path at the same level (rationale documented in the `Cargo.toml` dependency comment; swap script `experiments/compare_zlib_backends.sh`). Used in `src/codec.rs` (`ZlibEncoder`/`ZlibDecoder`, `MAX_DECOMPRESSED = 64 MiB` decompression-bomb guard)
- ffmpeg / ffprobe (external binaries, NOT crates) — all video decode, probe, audio transcode, thumbnail generation. See INTEGRATIONS.md for exact call sites
- axum 0.8 — the entire network surface (`src/server.rs`)
- clap 4 (features: `derive`, `env`) — CLI parsing for all four bins; note `#[arg(env = "ASCILINE_TOKEN", hide_env_values = true)]` on the server token flag (`src/bin/server.rs`)

**Infrastructure:**
- tokio-tungstenite 0.26 — WebSocket *client* for `asciline-render --live ws://...` (`src/bin/render.rs`, `connect_async`) and reusable by load tests (`tests/load_server.rs`)
- futures-util 0.3 — `SinkExt`/`StreamExt` for WS split; `stream::unfold` drives the streaming `/audio` body from ffmpeg stdout (`src/server.rs`)
- rayon 1 — data parallelism inside the frame mapper (`src/mapper.rs`)
- serde 1 + serde_json 1 — ffprobe JSON output parsing (`src/video.rs`), client→server WS command deserialization into `serde_json::Value` (`src/server.rs`), scrub-sprite metadata JSON
- anyhow 1 — error handling with `.context(...)` throughout (`src/video.rs`, `src/server.rs`, all bins)
- tracing 0.1 + tracing-subscriber 0.3 (feature `env-filter`) — server lifecycle/error logging, configured from `RUST_LOG` via `EnvFilter::from_default_env()` (`src/bin/server.rs`)
- crossterm 0.28 — terminal size probing for the TUI player (`src/bin/player.rs`)
- font8x8 0.2 — public-domain 8×8 bitmap glyphs for `asciline-render` ASCII rasterization
- ctrlc 3 — graceful Ctrl+C flag for `src/bin/player.rs`

**Dev/fuzz-only:**
- proptest 1 — see Testing above
- libfuzzer-sys 0.4 (`fuzz/Cargo.toml`; fuzz profile keeps `debug = 1` per cargo-fuzz requirement)

## Configuration

**Environment:**
- `RUST_LOG` — controls tracing-subscriber filtering for the server (`src/bin/server.rs`); compose default `info` (`deploy/docker-compose.yml`), systemd unit sets `RUST_LOG=info` (`deploy/asciline.service`)
- `ASCILINE_TOKEN` — optional shared-secret auth, read by clap as fallback for `--token` (`src/bin/server.rs`); empty string is filtered to "unset"
- No `.env` file exists in the repo tree (nothing to read); compose passes `${ASCILINE_TOKEN:-}` through `deploy/docker-compose.yml`
- All other configuration is CLI flags via clap derive structs (`src/bin/server.rs` `Args`, plus arg structs in `src/bin/compile.rs`, `src/bin/player.rs`, `src/bin/render.rs`)

**Build:**
- `Cargo.toml` (workspace root, single crate) and `fuzz/Cargo.toml` (separate crate referencing parent by path)
- `Dockerfile` + `.dockerignore` — container build
- No `rust-toolchain.toml`, no `rustfmt.toml`, no `clippy.toml` (defaults apply)

## Platform Requirements

**Development:**
- Rust toolchain ≥ 1.87 (MSRV), cargo
- ffmpeg + ffprobe on PATH for integration/e2e tests and any local server run (CI installs apt `ffmpeg` in test jobs, `.github/workflows/ci.yml`)
- Optional: nightly toolchain + cargo-fuzz for `fuzz/`; Python3+numpy and Node for experiment regeneration

**Production:**
- Linux x86_64 is the supported target: webcam capture uses v4l2 (`src/video.rs` `-f v4l2`), pipeline shutdown shells out to `kill -9 <pid>` (`src/server.rs`), release tarball is `linux-x86_64` only (`.github/workflows/release.yml`)
- Docker image based on `debian:bookworm-slim` with `ffmpeg`, `ca-certificates`, `curl` installed; runs as non-root user `asciline`; healthcheck curls `/healthz` (`Dockerfile`)
- ffmpeg build must include `libmp3lame` for `/audio` streaming and `asciline-compile` audio sidecars (both pass `-acodec libmp3lame`)

---

*Stack analysis: 2026-08-22*
