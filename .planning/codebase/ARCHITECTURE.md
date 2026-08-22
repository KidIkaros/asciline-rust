# Architecture

**Analysis Date:** 2026-08-22

## Pattern Overview

**Overall:** Single-crate Rust workspace organized as a **library + four thin binaries**, built around a **pipeline architecture** with a **byte-exact dual-codec wire protocol** (lossless adaptive codec, tags 0–3; lossy DCT profile codec, tags 4–7). The library is the product: binaries are CLI wrappers over `asciline` library modules, and `web/codec.js` is a bit-exact JavaScript mirror of the same decoders.

**Key Characteristics:**
- **Port-faithfulness as an invariant**: Rust code mirrors a Python original (`experiments/vendor/codec.py`) and a JS decoder (`web/codec.js`) bit-for-bit — integer-only math on the wire path, deterministic float folds documented in comments (`src/profile.rs`, `src/quality.rs`).
- **Pipeline concurrency**: dedicated OS decode thread → bounded mpsc channel → tokio blocking-pool encode → async pacing/send task (`src/server.rs`, `src/video.rs`).
- **Self-describing keyframes for versioning**: new codec features ship as new tags (4→5→6→7); every keyframe carries its own quant tables/grid/AQ level count so old decoders resync or cleanly bail (`src/codec.rs`, `src/profile.rs`).
- **ffmpeg-as-a-library**: no C bindings; all media I/O is the `ffmpeg`/`ffprobe` CLI over pipes (`src/video.rs`, `src/server.rs`).
- **Hardened decoders**: all untrusted-input paths enforce size caps before allocation and return `Result`, never panic (`MAX_DECOMPRESSED`, `MAX_GRID_PIXELS`; verified by proptest in `tests/fuzz_malformed.rs` and cargo-fuzz targets in `fuzz/fuzz_targets/`).

## Layers

**Library core (`asciline` crate):**
- Purpose: all reusable logic — codecs, mapping, protocol, server, quality metrics.
- Location: `src/lib.rs` re-exports 10 public modules: `audio`, `codec`, `filters`, `mapper`, `profile`, `protocol`, `quality`, `queue`, `server`, `video`.
- Contains: codecs (`src/codec.rs`, `src/profile.rs`), pixel→ASCII mapping (`src/mapper.rs`), filters (`src/filters.rs`), ffmpeg plumbing (`src/video.rs`), wire/container format (`src/protocol.rs`), playback queue (`src/queue.rs`), HTTP/WS server (`src/server.rs`), PSNR/SSIM metrics (`src/quality.rs`), audio volume helper (`src/audio.rs`).
- Depends on: external crates only (tokio, axum, flate2, rayon, clap, anyhow, tracing, crossterm).
- Used by: all four binaries in `src/bin/`, integration tests in `tests/`, fuzz targets in `fuzz/fuzz_targets/`, example `examples/decode_bench.rs`.

**Codec layer (two parallel codecs):**
- Purpose: turn framebuffers into wire messages and back.
- Location: `src/codec.rs` (adaptive lossless, tags 0–3) and `src/profile.rs` (lossy DCT profile, tags 4–7; 2491 lines, the largest module).
- Contains: `CodecEncoder`/`CodecDecoder` (`src/codec.rs`), `ProfileEncoder`/`ProfileDecoder` (`src/profile.rs`), tag constants `TAG_RAW=0 … TAG_PROFILE_QPEL=7`, zlib helpers with decompression caps.
- Depends on: `flate2` (zlib), `rayon` (row/block parallelism), `crate::quality` (profile encoder collects per-frame stats via `QualityStats`), `crate::mapper` only in tests.
- Used by: `src/server.rs` (live adaptive path), `src/bin/compile.rs` (offline encode), `src/bin/player.rs` / `src/bin/render.rs` / `examples/decode_bench.rs` (decode).

**Presentation layer (mapping/rasterization):**
- Purpose: RGB pixels ↔ ASCII/pixel-block cell buffers.
- Location: `src/mapper.rs` (server/compiler side), ANSI rasterization duplicated in `src/bin/player.rs` (`render_ansi`, `pixel_to_ansi_cells`), PPM rasterization in `src/bin/render.rs` (`rasterize` with `font8x8` glyphs), canvas rendering in `web/app.js`.
- Depends on: `rayon`; framebuffer layouts are fixed by the wire format (`[char,R,G,B]` ×4 bytes ASCII, `[B,G,R]` ×3 bytes pixel).
- Used by: `src/server.rs` (`EncoderState::produce`), `src/bin/compile.rs`, both player binaries.

**Transport layer:**
- Purpose: HTTP + WebSocket serving of the live stream, static assets, audio transcode, scrub sprites.
- Location: `src/server.rs` (axum router built by `pub fn app(state)`), thin bootstrap in `src/bin/server.rs`.
- Contains: routes `/`, `/static/{file}`, `/audio`, `/scrub`, `/scrub_sprite`, `/healthz`, `/ws`; `AppState`, `LatencyLog`, `Pipeline`, `EncoderState`, origin check, token gate, semaphores.
- Depends on: `axum`, `futures-util`, `crate::codec`, `crate::mapper`, `crate::filters`, `crate::video`, `crate::queue`, `crate::protocol`, `crate::audio`.
- Used by: `src/bin/server.rs`; also booted directly by tests `tests/e2e_server.rs`, `tests/load_server.rs`.

**CLI layer (binaries):**
- Purpose: user-facing commands; each owns its own loop/threading, delegating all domain work to the library.
- Location: `src/bin/server.rs` (345 lines), `src/bin/player.rs` (513), `src/bin/render.rs` (422), `src/bin/compile.rs` (1022 — rate control lives here, not in the library).
- Depends on: `asciline::*` public API + clap.
- Used by: end users, CI (`.github/workflows/ci.yml` runs e2e against the real binary), `experiments/*.sh`.

**Browser client (unchanged from Python original):**
- Purpose: reference decoder + player UI; the compatibility target for the wire protocol.
- Location: `web/index.html`, `web/app.js` (984 lines, state machine + canvas), `web/codec.js` (321 lines, `makeDecoder` + `makeProfileDecoder` mirroring `src/codec.rs`/`src/profile.rs`), `web/style.css`.
- Served by: `src/server.rs` `root`/`static_file` handlers (whitelist: `app.js`, `style.css`, `codec.js`).
- Note: `web/PROFILE.md` referenced in a doc comment at `src/codec.rs` line 33 does not exist in `web/`.

## Data Flow

**Flow 1 — Live streaming (server):**

1. `asciline-server` (`src/bin/server.rs`) builds the queue (`asciline::queue::{load_playlist, load_folder, resolve_video_path}` → `Vec<QueueEntry>`) and starts axum via `asciline::server::app(state)`.
2. Client opens `WS /ws?codec=adaptive`; `ws_handler` (`src/server.rs`) checks Origin + optional token, try-acquires a client permit from `AppState.client_permits` semaphore (503 when full).
3. Per queue entry: `probe_video()` (`src/video.rs`, ffprobe JSON) → grid resolution (`QueueEntry::resolve_cols_rows` clamped by `MAX_GRID_COLS/ROWS`, auto-sizing via `calc_auto_dimensions` in `src/protocol.rs`) → `INIT:` text message (`protocol::init_message`).
4. `Pipeline::spawn` (`src/server.rs`): dedicated OS thread reads RGB24 frames from `FrameReader` (ffmpeg child pipe, `src/video.rs`) into a bounded `tokio::sync::mpsc::channel::<FrameMsg>(4)`. The ffmpeg PID is published to an `Arc<AtomicU32>` *before* any blocking read so shutdown can always SIGKILL it (deadlock-free shutdown invariant documented at `Pipeline::shutdown`).
5. Async frame loop drains client commands (`pause`/`seek`/`buffer`/`reinit`/`filter` from a bounded command channel of 256), applies backpressure (client backlog high → set `pipeline.skip` flag, drop the frame, keep delta coherence), then hands each frame to `spawn_blocking` running `EncoderState::produce`: gray plane (`Mapper::gray_plane`, rayon row-parallel) → optional `filters::sharpen_gray`/`apply_lut` → `map_ascii_with_gray`/`map_pixel` → `CodecEncoder::encode` (tag race: DELTA vs ZLIB/RLE_FULL vs RAW; keyframe every 48 frames).
6. Encoded message paced at `frame_index * frame_t - elapsed` and sent as WS Binary (or Text for mode 1). Latency optionally recorded via `LatencyLog::record` (`--latency-log`). Queue advances on EOF; loop restarts if `--loop`.

**Flow 2 — Offline compile (.ascf production):**

1. `asciline-compile` (`src/bin/compile.rs`) probes the source (`probe_video`), pads grid to multiples of 16 when `--profile` (8×8 blocks need 16-alignment for 4:2:0), picks the motion tag ladder: qpel (tag 7) > hpel (tag 6) > AQ (tag 5) > base (tag 4), controlled by `--no-hpel`/`--no-qpel`/`--aq`.
2. Single pass (`write_pass` closure): `FrameReader` → mapper (compiler floor-divide LUT via `Mapper::compiler_lut`/`new_with_lut`) → either `ProfileEncoder::encode(&bgr)` or `CodecEncoder::encode(&fb)` or text frame → length-prefixed records into `BufWriter` after the 18-byte `ASC2` header (`protocol::write_ascf_header`). Total frame count patched into header bytes 14–18 afterwards.
3. Rate control (`--target-size`, profile only): probe pass at base QF records per-GOP sizes into `ProfileEncoder.probe_gop_sizes` → per-GOP `GopCurve`s → `allocate_qfs` proposes a QF schedule → up to 3 damped schedule passes (halfway step on error-sign flip) → final pass writes the file with `qf_schedule` + `force_keyframes` pinned to the probe's scene-cut grid.
4. Quality report: profile encoder accumulates `quality::QualityStats` internally (PSNR-Y/SSIM-Y/PSNR-RGB vs source, rayon-parallel SSIM with serial fallback); adaptive pixel path computes it externally via `quality::rgb_vs_bgr`. `--quality-threshold <dB>` exits non-zero when mean PSNR-Y falls below the floor (CI gate used in `.github/workflows/ci.yml`).
5. Audio extracted best-effort to sibling `.mp3` via ffmpeg (`extract_audio`).

**Flow 3 — Terminal player / headless render (.ascf consumption):**

1. `asciline-player` (`src/bin/player.rs`): open file → parse header (`parse_ascf_header`, accepts legacy `ASCF` 14-byte and v2 `ASC2` 18-byte) → build `AscfSeekIndex::scan` once on open (sequential scan of record lengths + frame indices, no decompression) → record loop dispatches on `msg[4]`: tags 4–7 → `ProfileDecoder`, else `CodecDecoder` → seek semantics = jump to `AscfSeekIndex::floor(target)` keyframe, decode forward, skip rendering until target → ANSI RLE-color output via `render_ansi`, crossterm raw mode with `RawModeGuard`, ←/→ keys seek ±5 s during ≤50 ms pacing slices.
2. `asciline-render` (`src/bin/render.rs`): identical container/tag dispatch, but rasterizes each decoded frame to P6 PPM (pixel cells = solid blocks; ASCII cells draw `font8x8` glyphs). `--live ws://…` mode connects over `tokio-tungstenite`, parses the INIT handshake, and captures live frames (used by `experiments/make_samples.sh` and latency measurement).

**State Management:**
- Server global state: `AppState` (`src/server.rs`) — immutable `Vec<QueueEntry>` plus atomics/locks: `current_index: Arc<AtomicUsize>` (published *before* INIT so `/audio` serves the right video), `scrub_cache: Arc<tokio::sync::Mutex<HashMap>>`, `client_permits`/`ffmpeg_permits` semaphores, optional `token`.
- Pipeline state: `EncoderState` (codec prev-frame, mapper, LUT, palette) behind `Arc<Mutex<…>>`, mutated only inside `spawn_blocking`; `Pipeline.skip: Arc<AtomicBool>` for backpressure drops.
- Codec state: both encoders/decoders are stateful (`prev` framebuffer / YUV planes ping-pong); `reset()` restores virgin state at keyframe-forcing events (palette/filter change, seek, rate-control passes).
- Browser state (`web/app.js`): flat module-level `let` variables — `state` string (`IDLE|PLAYING|PAUSED`), `frameBuffer` array (BUFFER_SIZE 4), `streamEpoch` counter invalidating stale seeks/audio loads, `gridCols/gridRows`, filter state.

## Key Abstractions

**Tag-dispatched wire messages:**
- Purpose: one binary framing for everything: `[u32 BE frame_index][u8 tag][payload]`.
- Examples: `src/codec.rs` (`TAG_RAW…TAG_PROFILE_QPEL`, `write_message`), `src/profile.rs` (payload grammar in module docs), `src/bin/player.rs` lines 383–393 (runtime dispatch), `web/codec.js` (`makeDecoder`).
- Pattern: constant-per-tag + exhaustive `match` that bails on unknown tags ("unknown codec tag {other}").

**Stateful encoder/decoder pairs:**
- Purpose: inter-frame compression with explicit lifecycle.
- Examples: `CodecEncoder::encode`/`CodecDecoder::decode` (`src/codec.rs`), `ProfileEncoder::encode`/`ProfileDecoder::decode` (`src/profile.rs`).
- Pattern: `new()`, `reset()`, per-message method returning `(index, framebuffer)`; decoders validate sizes *before* allocating (`MAX_DECOMPRESSED`, `MAX_GRID_PIXELS = 1 << 22` in `src/profile.rs`).

**Framebuffers (fixed layouts, no structs):**
- Purpose: interchange format between layers; plain `Vec<u8>` with layout enforced by `debug_assert_eq!`.
- Examples: `src/mapper.rs` (`map_ascii` → `cols*rows*4` `[char,R,G,B]`; `map_pixel` → `cols*rows*3` BGR; `text_frame` → mode-1 string).
- Pattern: byte-slicing with `chunks_exact(cell_bytes)`; cell width is 4 (ASCII) or 3 (pixel).

**Seek index (scan-on-open):**
- Purpose: random access without a wire-format change.
- Examples: `AscfSeekIndex::scan`/`floor` (`src/protocol.rs`); consumers `src/bin/player.rs` (`jump_to`, `play_ascf`), `src/bin/render.rs` (lines 146–171), test `tests/ascf_seek.rs`.
- Pattern: exploit the invariant "keyframes occur exactly at `frame_index % KEYFRAME_INTERVAL == 0`" — record `(frame_index, byte offset)` while skipping payloads via `std::io::copy` to a sink.

**Guarded process spawning:**
- Purpose: never leak/block on ffmpeg children.
- Examples: `FrameReader` publishes PID before first read + kills in `Drop` (`src/video.rs`); `KillOnDrop` for async children (`src/server.rs`); `Pipeline::shutdown` SIGKILL-by-pid + channel close + join (`src/server.rs`).
- Pattern: Drop guards everywhere a child exists; stderr drained/null'd so a full pipe buffer can't deadlock the child.

**Result-based fallibility with `assert!` only for programmer errors:**
- Purpose: untrusted input → `Err`; internal invariants → panic.
- Examples: `bail!("DELTA index out of range")` (`src/codec.rs`), `assert!(w.is_multiple_of(16))` in `ProfileEncoder::new_with` (`src/profile.rs`).

## Entry Points

**`asciline-server`** (`src/bin/server.rs`):
- Triggers: CLI (`video | --playlist | --folder | --webcam`), ~20 flags including `--cols/--rows/--mode/--pixel/--fps/--max-clients/--max-ffmpeg/--token(env ASCILINE_TOKEN)/--latency-log`.
- Responsibilities: argument validation (pixel+quality conflict, mode range, tolerance mapping lossless/high/balanced/low → 0/4/8/16), queue construction priority webcam > playlist > folder > file, page-cache warm-up of the first video, web dir discovery (`find_web_dir` checks exe-relative then CARGO_MANIFEST_DIR), 4-worker tokio runtime, graceful SIGINT shutdown.

**`asciline-player`** (`src/bin/player.rs`):
- Triggers: `asciline-player <video|.ascf> [--webcam] [--seek s]`.
- Responsibilities: branch `.ascf` vs raw video (`is_ascf_file`); raw video path is synchronous read→map→ANSI loop; `.ascf` path adds seek index + interactive keys + raw-mode terminal management.

**`asciline-compile`** (`src/bin/compile.rs`):
- Triggers: `asciline-compile <video> [--profile --qf N --target-size 450K --quality-threshold dB …]`.
- Responsibilities: the entire offline pipeline including multi-pass rate control (all in this file: `write_pass` closure, `GopCurve`, `allocate_qfs`, `parse_size`), quality reporting, quality-gate exit codes, audio extraction.

**`asciline-render`** (`src/bin/render.rs`):
- Triggers: `asciline-render clip.ascf [--frame N --seek s --scale k --out dir]` or `--live ws://url [--max-frames n]`.
- Responsibilities: container decoding, PPM rasterization, live WS capture with client-side `ClientLatencyLog` (mirror of server `LatencyLog`).

**Library surface** (`src/lib.rs`): `pub mod` ×10; curated `pub use`: `CodecDecoder`/`CodecEncoder`, `Mapper`/`Palette`, `ProfileDecoder`/`ProfileEncoder`, `probe_video`/`FrameReader`/`VideoInfo`; palettes `DEFAULT_PALETTE` (93 chars)/`FLAT_PALETTE`/`BLOCK_PALETTE`.

## Error Handling

**Strategy:** `anyhow::Result` end-to-end for operational errors; panics reserved for internal invariant violations; decoders guarantee no panic on arbitrary input (the contract stated in `tests/fuzz_malformed.rs` module docs: "**no input may panic a decoder** (unwinds are a crash; `Err` is fine)").

**Patterns:**
- `anyhow::bail!(...)` for validation failures in decoders/parsers: `src/codec.rs` (short message, unknown tag, RLE truncation, decompression bomb), `src/protocol.rs` (bad magic, bad record length), `src/profile.rs` (truncated keyframe, grid out of bounds, AQ levels out of bounds).
- `.with_context(|| format!(...))` at process boundaries: `src/video.rs` (`failed to run ffprobe on {src:?}`), `src/bin/compile.rs`, `src/bin/player.rs`.
- Size caps *before* allocation: `zlib_decompress` stops at `MAX_DECOMPRESSED = 64 MiB` (`src/codec.rs`); RLE expansion capped identically; profile keyframe grids rejected above `MAX_GRID_PIXELS` and must be even ≥2 (`src/profile.rs` decode, comment documents the OOM-abort history found by fuzzing); `.ascf` record length checked before `read_exact` allocates (`src/bin/player.rs`, `src/bin/render.rs`).
- HTTP handlers map failures to status codes directly (404/401/403/503), no error middleware: `src/server.rs`.
- Poisoned-lock tolerance on hot paths: `.unwrap_or_else(|e| e.into_inner())` (`src/server.rs` frame loop) — encode continues even if a thread panicked earlier.
- Panic boundaries kept out of the async runtime: heavy CPU runs in `spawn_blocking`; a JoinError there breaks the stream loop cleanly (`src/server.rs` line ~1197).
- `expect()` only where the invariant is locally provable (e.g., `zlib write` after `Vec::new`, `piped stdout` right after `Stdio::piped()`).

## Cross-Cutting Concerns

**Logging:** split personality by design — user-facing progress on plain `println!`/`eprintln!` with bracketed tags (`[Compiler]`, `[PLAYING]`, `[Backpressure]`, `[BW]`); lifecycle/diagnostics via `tracing` gated by `RUST_LOG` (`tracing_subscriber::EnvFilter`, initialized in `src/bin/server.rs`; used sparingly in `src/server.rs` for connection-limit warnings and shutdown). Measurement logs are structured files written by `LatencyLog` (`src/server.rs`) / `ClientLatencyLog` (`src/bin/render.rs`), joined offline by `experiments/analyze_latency.py`.

**Validation:** at every trust boundary — CLI args validated in each binary's `main` (`src/bin/server.rs` mode/tolerance checks, `src/bin/compile.rs` aq/target-size checks); playlist entries and grid dims clamped (`QueueEntry::resolve_cols_rows`, `MAX_GRID_COLS/ROWS` in `src/protocol.rs`); wire input validated in decoders (above). Static asset whitelist `STATIC_WHITELIST` in `src/server.rs` prevents path traversal.

**Authentication:** opt-in shared-secret token on `/ws`, `/audio`, `/scrub*` via `?token=` (`token_ok` in `src/server.rs`), sourced from `--token` or env `ASCILINE_TOKEN` (clap `env`, empty-string treated as unset in `src/bin/server.rs`); plus WS Origin allow-list (`origin_allowed`: localhost/LAN same-host). Deliberately plain string compare — documented tradeoff for LAN deployment.

**Resource limiting:** semaphores bound concurrent WS clients (`client_permits`, default 8) and concurrent ffmpeg spawns for audio/scrub (`ffmpeg_permits`, default 4); bounded channels everywhere (frame channel 4, command channel 256); `/healthz` reports capacity for orchestrators/Docker healthcheck.

**Determinism/bit-exactness:** comments at every float boundary specify fold order to match numpy/JS (`src/profile.rs` luma/chroma conversion, `src/quality.rs` f64 arithmetic); differential harnesses pin this: `tests/decode_python_vectors.rs` + committed vectors in `experiments/vectors_*.bin` regenerated reproducibly by `experiments/gen_python_vectors.py`/`gen_profile_vectors.py`, verified in CI (`.github/workflows/ci.yml` jobs `test`, `vectors-check`, `corpus-check`).

---

*Architecture analysis: 2026-08-22*
