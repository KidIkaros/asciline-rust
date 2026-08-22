# Codebase Structure

**Analysis Date:** 2026-08-22

## Directory Layout

```
asciline-rust/
├── Cargo.toml              # Package manifest: 1 [lib] + 4 [[bin]] targets
├── Cargo.lock              # Locked deps
├── src/
│   ├── lib.rs              # Crate root: 10 pub mods + curated re-exports (38 lines)
│   ├── audio.rs            # ffmpeg volume mapping helper (12 lines)
│   ├── codec.rs            # Adaptive lossless codec, tags 0–3 (608 lines)
│   ├── filters.rs          # Gray LUT + sharpen filters (130 lines)
│   ├── mapper.rs           # Pixel → ASCII/pixel-block mapping (253 lines)
│   ├── profile/            # Lossy DCT codec, tags 4–7 (directory module)
│   │   ├── mod.rs          #   shared plumbing (yuv_to_bgr), re-exports, tests
│   │   ├── aq.rs           #   adaptive-quantization maps (tag 5)
│   │   ├── quant_dct.rs    #   DCT basis, zigzag, quant tables
│   │   ├── motion.rs       #   integer/half-pel/quarter-pel ME + refinement
│   │   ├── encoder.rs      #   ProfileEncoder + block coding (908 lines)
│   │   └── decoder.rs      #   ProfileDecoder + dec_plane
│   ├── protocol.rs         # INIT message, .ascf container, seek index (312 lines)
│   ├── quality.rs          # PSNR / SSIM metrics + QualityStats (638 lines)
│   ├── queue.rs            # Playback queue: file/folder/playlist (192 lines)
│   ├── server/             # axum HTTP+WS server (directory module)
│   │   ├── mod.rs          #   AppState, router, ws_handler + run_stream, tests
│   │   ├── http.rs         #   static/audio/scrub handlers + origin checks
│   │   └── pipeline.rs     #   FrameMsg/Backpressure/EncoderState/Pipeline
│   ├── video.rs            # ffmpeg/ffprobe CLI plumbing (212 lines)
│   └── bin/
│       ├── server.rs       # asciline-server bootstrap (345 lines)
│       ├── player.rs       # asciline-player terminal player (513 lines)
│       ├── compile.rs      # asciline-compile offline compiler (1022 lines)
│       └── render.rs       # asciline-render PPM/live renderer (422 lines)
├── tests/
│   ├── common/mod.rs       # Shared test helpers (spawn_server, make_test_video…)
│   ├── ascf_seek.rs        # Seek index over real tag-7 streams
│   ├── bench_encode.rs     # Adaptive encoder throughput harness
│   ├── bench_profile.rs    # Profile encoder throughput harness
│   ├── decode_profile_vectors.rs  # Rust-vs-Rust vector differential
│   ├── decode_python_vectors.rs   # Rust-vs-Python(codec.py) differential
│   ├── e2e_server.rs       # Real binary over WebSocket (INIT + frames + hardening)
│   ├── fuzz_malformed.rs   # proptest: no decoder panics on arbitrary input
│   ├── load_server.rs      # --max-clients contention test
│   └── roundtrip_profile.rs # Tag 4/5/6/7 round-trip + writes PRFV vectors
├── examples/
│   └── decode_bench.rs     # Decode-only throughput benchmark (cargo example)
├── web/
│   ├── index.html          # Player page (canvas + controls)
│   ├── app.js              # Client state machine + canvas renderer (984 lines)
│   ├── codec.js            # Reference JS decoders (makeDecoder/makeProfileDecoder, 321 lines)
│   └── style.css           # Styling
├── experiments/
│   ├── vendor/codec.py     # Vendored Python reference codec (bit-exactness oracle)
│   ├── gen_python_vectors.py / gen_profile_vectors.py   # Vector generators
│   ├── check_rust_vectors.js … check_profile_qpel_vectors.js  # Node differentials
│   ├── measure_*.sh / compare_zlib_backends.sh / make_samples.sh  # Bash harnesses
│   ├── analyze_latency.py / count_keyframes.py / bench_python.py    # Python tools
│   ├── play_ascf.js / fps_count.js                       # Node playback probes
│   ├── make_fuzz_corpus.sh / make_qpel_ab.sh             # Corpus + A/B builders
│   └── vectors_*.bin                                     # Committed differential vectors
├── fuzz/
│   ├── Cargo.toml          # Separate cargo-fuzz crate
│   ├── fuzz_targets/       # fuzz_parse_ascf, fuzz_ascf_stream,
│   │                       # fuzz_adaptive_decode, fuzz_profile_decode (.rs each)
│   ├── corpus/<target>/    # Committed seed corpora (reproducible)
│   └── target/             # Fuzz build artifacts (generated, untracked)
├── samples/
│   ├── source/             # Pinned input videos (*.mp4) + provenance docs
│   ├── evidence/           # README stills/GIFs/logs/benchmark markdown
│   ├── images/             # Documentation images
│   ├── *.ascf              # Compiled demo clips (adaptive/pixel/profile)
│   └── *_quality.txt / *_quality_matrix.md               # Quality reports
├── deploy/
│   ├── asciline.service    # systemd unit
│   ├── Caddyfile           # Reverse proxy config
│   ├── docker-compose.yml  # Compose deployment
│   └── .env.example        # Env template (existence noted only — never read)
├── .github/workflows/
│   ├── ci.yml              # fmt/clippy/check/test/e2e/fuzz/vectors/samples jobs
│   └── release.yml         # Release pipeline
├── .planning/codebase/     # GSD analysis documents (this directory)
├── target/                 # Cargo build artifacts (generated)
└── *.md                    # README, ROADMAP, QUALITY_PLAN, PERF_ANALYSIS,
                            # DEPLOYMENT, SECURITY, CHANGELOG, RELEASE-NOTES (+NOTICE, LICENSE, install.sh, Dockerfile)
```

## Directory Purposes

**`src/`:**
- Purpose: the `asciline` library — all domain logic lives here; binaries must stay thin.
- Contains: flat single-word modules for most concerns; `src/profile/` and `src/server/` are directory modules with re-exports preserving the old public APIs. Size signals importance: profile/encoder.rs (908) > server/mod.rs (790) > quality.rs.
- Key files: `src/lib.rs` (registration + re-export point), `src/codec.rs` + `src/profile/` (codecs), `src/server/` (streaming server; run_stream stays in mod.rs by design — highest-risk async loop).

**`src/bin/`:**
- Purpose: CLI entry points declared as `[[bin]]` in `Cargo.toml` (`asciline-server`, `asciline-player`, `asciline-compile`, `asciline-render`).
- Contains: clap `Args` structs, `main()`, presentation/output loops (ANSI, PPM), and — only for compile — rate-control orchestration (`GopCurve`, `allocate_qfs`).
- Rule observed: binaries call `use asciline::…`; no domain logic is private to a bin unless it orchestrates multiple library pieces (rate control in `src/bin/compile.rs` is the sole exception).

**`tests/`:**
- Purpose: cargo integration tests (each file a separate crate linking the public API) plus `common/mod.rs` helpers.
- Contains: codec differentials, malformed-input property tests, real-binary e2e/load tests.
- Key files: `tests/common/mod.rs` provides `ffmpeg_available`, `make_test_video(tag)`, `free_port`, `wait_for_server`, `http_get`, `spawn_server` (uses `env!("CARGO_BIN_EXE_asciline-server")`).

**`web/`:**
- Purpose: browser client — the unchanged compatibility target of the wire protocol; served by `src/server.rs` (`STATIC_WHITELIST = ["app.js", "style.css", "codec.js"]`).
- Contains: no build system, plain ES scripts loaded directly by `index.html`.

**`experiments/`:**
- Purpose: measurement/differential tooling that must NOT become crate code or dependencies.
- Contains: Python/Node/Bash harnesses, the vendored Python oracle (`experiments/vendor/codec.py`), and committed binary vectors (`experiments/vectors_*.bin`) consumed by both tests and CI.

**`fuzz/`:**
- Purpose: cargo-fuzz crate mirroring the `.ascf` record loop; contract: any byte string must parse without panic.
- Contains: 4 targets in `fuzz/fuzz_targets/`, deterministic seeds in `fuzz/corpus/` (CI job `corpus-check` regenerates and fails on drift via `experiments/make_fuzz_corpus.sh`).

**`samples/`:**
- Purpose: pinned evidence assets backing README claims and CI checks.
- Contains: source MP4s (`samples/source/`), compiled `.ascf` demos, quality reports, rendered GIFs/stills (`samples/evidence/`).

**`deploy/`:**
- Purpose: production deployment kit (systemd, Caddy, docker-compose). `deploy/.env.example` exists as an env template — note existence only.

## Key File Locations

**Entry Points:**
- `src/bin/server.rs`: live web streaming server (queue build → `asciline::server::app`).
- `src/bin/player.rs`: terminal playback of video or `.ascf`.
- `src/bin/compile.rs`: offline `.ascf` compiler (tags, rate control, quality gate).
- `src/bin/render.rs`: headless PPM renderer + `--live` WS capture.
- `examples/decode_bench.rs`: decode-ceiling benchmark run via `cargo run --release --example decode_bench`.

**Configuration:**
- `Cargo.toml`: crate metadata, dependency features (e.g. `flate2` rust_backend choice documented in-place), `[profile.release]` (opt-level 3, thin LTO, 4 codegen units).
- `src/lib.rs`: module registry + public API surface.
- `.github/workflows/ci.yml`: the authoritative list of verification steps (fmt, clippy `-D warnings`, test, differentials, e2e, fuzz smoke, vector/corpus/sample reproducibility).
- Runtime config is CLI flags + optional `ASCILINE_TOKEN` env (clap `env` attribute in `src/bin/server.rs`).

**Core Logic:**
- Wire format & tags: `src/codec.rs` (constants `TAG_RAW…TAG_PROFILE_QPEL`, `KEYFRAME_INTERVAL = 48`, `MAX_DECOMPRESSED`).
- Lossy codec internals live in `src/profile/` submodules: quant_dct.rs (`qtables`, DCT basis), motion.rs (`refine_hpel/refine_qpel`, sampling), aq.rs (AQ maps), encoder.rs (`dct_quant`, `enc_block/enc_plane`), decoder.rs (`dec_plane`). Shared helpers stay in mod.rs (`yuv_to_bgr`); cross-sibling access is pub(super).
- Container/protocol: `src/protocol.rs` (`write_ascf_header`, `parse_ascf_header`, `AscfSeekIndex`, `init_message`, `calc_auto_dimensions`, `MAX_GRID_COLS/ROWS`).
- Streaming pipeline: `src/server.rs` (`AppState`, `Pipeline`, `EncoderState`, `ws_handler`, `run_stream`).
- Metrics: `src/quality.rs` (`psnr`, `ssim`, `rgb_vs_bgr`, `QualityStats`).

**Testing:**
- Unit tests: inline `#[cfg(test)] mod tests` at the bottom of most modules (`src/codec.rs`, `src/mapper.rs`, `src/protocol.rs`, `src/quality.rs`, `src/filters.rs`, `src/queue.rs`).
- Integration: `tests/*.rs` as listed above; shared bootstrapping in `tests/common/mod.rs`.
- Fuzzing: `fuzz/fuzz_targets/*.rs`; stable-toolchain equivalent in `tests/fuzz_malformed.rs` (proptest).

## Naming Conventions

**Files:**
- Rust modules: single lowercase words, snake_case only when unavoidable — observed set is strictly single-word: `audio.rs`, `codec.rs`, `filters.rs`, `mapper.rs`, `profile.rs`, `protocol.rs`, `quality.rs`, `queue.rs`, `server.rs`, `video.rs`. Prefer one word; compound concepts get a new module, not a hyphenated name.
- Binaries: `asciline-<verb|noun>.rs` in `src/bin/` matching the `[[bin]]` name (`server.rs`, `player.rs`, `compile.rs`, `render.rs`).
- Tests: `<feature>_<aspect>.rs` snake_case describing scenario (`roundtrip_profile.rs`, `decode_python_vectors.rs`, `e2e_server.rs`, `load_server.rs`).
- Web: lowercase minimal names (`app.js`, `codec.js`, `index.html`, `style.css`).
- Experiments: verb-prefixed by kind — `check_*_vectors.js` (differentials), `gen_*_vectors.py` (generators), `measure_*.sh` (measurements), `make_*.sh` (artifact builders).

**Directories:**
- All lowercase single words (`src`, `tests`, `web`, `fuzz`, `samples`, `deploy`, `experiments`); plural for collections (`experiments`, `samples`).

**Code identifiers (observed):**
- Types: PascalCase structs/enums (`CodecEncoder`, `AscfSeekIndex`, `QueueEntry`, `McMode`).
- Constants: SCREAMING_SNAKE (`TAG_PROFILE_QPEL`, `MAX_DECOMPRESSED`, `DEFAULT_PALETTE`, `BACKLOG_HIGH`).
- Functions/methods: snake_case verbs (`encode`, `probe_video`, `resolve_cols_rows`, `set_filters`).
- Wire tags documented with `///` doc comments carrying full format specs (see tags 5–7 in `src/codec.rs`).

## Where to Add New Code

**New codec feature (encoder-side, extends the DCT profile):**
- If it changes no wire bytes (search heuristics, RDO tuning): add fields as `pub` knobs on `ProfileEncoder` (`src/profile.rs` around lines 366–448), wire defaults so `new_with` keeps legacy behavior bit-exact, expose flags in `src/bin/compile.rs` `Args`. Keep helper math as free functions in `src/profile.rs` following the existing pattern (`refine_hpel`, `refine_qpel`).
- If it needs its own algorithmic home or would push `src/profile.rs` past coherence: create a new single-word module (e.g. `ratelimit.rs`) in `src/`, register with `pub mod …;` in `src/lib.rs`, re-export curated types, and import it from `src/profile.rs` — do NOT create submodule directories; this crate is flat.
- Rate-control logic belongs in `src/bin/compile.rs` (see `GopCurve`/`allocate_qfs`), not the library.

**New wire tag / decoder path (wire-format change checklist — all of these change together):**
1. Tag constant + payload grammar doc comment: `src/codec.rs` (follow `TAG_PROFILE_AQ/HPEL/QPEL` doc style).
2. Encoder support: `src/profile.rs` (and/or `src/codec.rs`), keeping keyframes self-describing (QF/grid/AQ header bytes) so old decoders resync — this is the project's versioning strategy.
3. Rust decoder: same module's `ProfileDecoder::decode`/`CodecDecoder::decode` dispatch.
4. Browser decoder: `web/codec.js` (`makeDecoder` / `makeProfileDecoder`) — bit-exact integer math only; document fold order like existing comments.
5. Differential vectors: extend `tests/roundtrip_profile.rs` (it writes `experiments/vectors_profile_*.bin` `PRFV` containers) and add a Node checker `experiments/check_profile_<feature>_vectors.js` modeled on `experiments/check_profile_qpel_vectors.js`; regenerate vectors and confirm CI job `vectors-check`.
6. Fuzz coverage: extend `fuzz/fuzz_targets/fuzz_profile_decode.rs` (and the stable twin in `tests/fuzz_malformed.rs`); refresh seeds via `experiments/make_fuzz_corpus.sh` (CI `corpus-check` fails on drift).
7. Consumers that dispatch on tags: `src/bin/player.rs` (~lines 383–393), `src/bin/render.rs`, `examples/decode_bench.rs` — update every `matches!(msg[4], TAG_…)` site.
8. CLI selection flag: `src/bin/compile.rs` (pattern: `--no-hpel`/`--no-qpel` ladder choosing the highest superset tag).

**New server endpoint/route:**
- Add the route in `pub fn app(state)` (`src/server.rs`, the single `Router` builder ~lines 154–164) and the handler function in the HTTP-endpoints section of the same file.
- Gate it if it touches media/processes: call `token_ok(&state, q.token.as_deref())` first, then acquire from `state.ffmpeg_permits` before spawning any ffmpeg (pattern in `audio_stream`/`scrub_meta`).
- Per-request caches go in `AppState.scrub_cache`-style `Arc<tokio::sync::Mutex<HashMap>>`; capacity reporting belongs in `/healthz`.
- Serve static files only via `STATIC_WHITELIST` — never raw path joins.

**New CLI flag:**
- Live-server flags → `Args` in `src/bin/server.rs`; validation in its `main()` (mirror the mode/tolerance guards); state flows through `AppState` fields in `src/server.rs`.
- Compile flags → `src/bin/compile.rs` `Args`; encoder knobs assigned onto `ProfileEncoder` right after construction (pattern around line 287).
- Player/render flags → respective `Args` structs. Shared behavior across bins moves DOWN into a library module (`src/protocol.rs` for anything wire-related), never sideways between bins.

**New integration test:**
- Create `tests/<scenario>.rs`; start with `mod common;` and reuse `tests/common/mod.rs` helpers. Boot-the-real-binary tests follow `tests/e2e_server.rs`: `make_test_video(tag)` (returns `None` when ffmpeg is missing — print-and-skip, do not fail), `free_port()`, `spawn_server(...)`, `wait_for_server(port)`, cleanup kills child and removes temp video.
- Codec-only tests need no server: link `asciline::{codec,profile,protocol}` directly (see `tests/roundtrip_profile.rs`).
- Malformed-input cases go in `tests/fuzz_malformed.rs` strategies, not ad-hoc files.
- Unit tests stay inline: append to the `#[cfg(test)] mod tests` block of the owning module.

**New experiment/benchmark script:**
- Place in `experiments/` following the verb prefixes above; bash harnesses should be executable and self-contained (see `experiments/measure_throughput.sh`). Anything producing committed artifacts (vectors, corpus, sample GIFs) must be reproducible end-to-end because CI verifies regeneration (`ci.yml` jobs `vectors-check`, `corpus-check`, `samples-check`).
- Never import experiment code from the crate; conversely, don't add Python/Node deps to `Cargo.toml`.

**Utilities (shared helpers):**
- Rust-wide helpers → new single-word module in `src/` registered in `src/lib.rs` (precedent: `filters.rs`, `quality.rs` were extracted this way).
- Test-only helpers → `tests/common/mod.rs` (imported via `mod common;`).
- One-off decode-side tooling that isn't product code → `examples/` (precedent: `examples/decode_bench.rs`).

## Special Directories

**`target/`:**
- Purpose: cargo build artifacts. Generated: yes. Committed: no.

**`fuzz/target/`:**
- Purpose: cargo-fuzz build artifacts. Generated: yes. Committed: no.

**`fuzz/corpus/`:**
- Purpose: committed fuzz seeds, deterministically regenerable via `experiments/make_fuzz_corpus.sh` from `samples/source/` inputs. Generated: yes (by script). Committed: yes (CI fails on drift).

**`experiments/vendor/`:**
- Purpose: the vendored Python original (`codec.py`) used as the bit-exactness oracle for differential vectors. Generated: no. Committed: yes. Treat as read-only reference — do not modify or depend on it from Rust.

**`experiments/*.bin` (`vectors_*.bin`):**
- Purpose: committed cross-implementation test vectors (Python-generated `vectors_python.bin`, Rust-generated `vectors_rust.bin`, `vectors_profile{,_aq,_hpel,_qpel}_rust.bin`). Generated: yes. Committed: yes; CI regenerates and compares.

**`samples/source/`:**
- Purpose: pinned input media for reproducible benchmarks/corpora/samples. Generated: no (curated). Committed: yes.

**`web/`:**
- Purpose: runtime-served client assets; `src/bin/server.rs::find_web_dir` locates it exe-relative or via `CARGO_MANIFEST_DIR`, so builds without the directory refuse to start. Generated: no. Committed: yes.

**`deploy/.env.example` / environment secrets:**
- Present as deployment templates; contents intentionally not inspected here. The only runtime secret knob in code is the `ASCILINE_TOKEN` env var read via clap in `src/bin/server.rs`.

**`.planning/codebase/`:**
- Purpose: GSD analysis documents (`ARCHITECTURE.md`, `STRUCTURE.md`). Generated: yes (by mapping agents). Committed: per team policy.

---

*Structure analysis: 2026-08-22*
