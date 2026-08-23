# Changelog

All notable changes to the ASCILINE Rust port are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/); versioning follows
[SemVer](https://semver.org/).

## [0.2.0] - 2026-08-22

Release of everything below plus the engineering-hygiene arc: server
correctness fixes (loop wedge, silent-EOF, multi-viewer caveat), unknown-tag
forward-compat guards in both decoders, backpressure extraction + 25 new
unit tests, profile/server module splits (bit-exact proven), MSRV 1.87
enforced in CI, single tungstenite stack, ffprobe off async workers, and a
retrying test-infra server start.

## [Unreleased]

### Added

- **Chroma adaptive quantization (tag 8, `--caq 2`)** — the colour analogue
  of `--aq`: one packed 2-level map per chroma plane from its own block
  variance. PSNR-RGB +0.63 dB (BBB) / +0.36 dB (drone) at QF=70; at equal
  PSNR-RGB the plain tag-7 encoder needs ~+10% size to match, so tag 8 is
  ~4-6% more bit-efficient per unit of colour fidelity. Opt-in; luma output
  byte-identical to tag 7 without the flag; decoded bit-exactly by the
  shipped browser decoder (95-frame differential in CI).

### Fixed

- **Terminal player/renderer can play tag-8 (chroma AQ) files** — the
  `.ascf` record router in both binaries only recognised profile tags 4-7,
  so `asciline-player clip.ascf` / `asciline-render` failed with
  "unknown codec tag 8" on chroma-AQ compiles. Caught by the new A/B
  evidence script exercising the real binaries.

- **Server no longer wedges when looped media disappears** — with `--loop`,
  a queue whose every entry fails to open (files deleted / mount dropped
  after startup) used to spin the probe loop forever at full speed, even
  after the client disconnected, permanently leaking one `--max-clients`
  slot. Now: a lap where nothing opened sends one error per entry, logs
  `[LOOP] all videos failed to open`, and stops; laps that played something
  keep looping as before; a gone client breaks immediately and releases its
  slot. Regression-tested (`missing_video_loop_terminates`).
- **ffmpeg death is an error, not silent EOF** — `FrameReader::read_frame`
  mapped pipe errors and EOF to the same `None`, so ffmpeg crashing
  mid-video looked like a normal end-of-file: the server advanced the
  playlist without a word. It now returns a three-way result (frame /
  clean EOF after exit 0 / `Err` naming the exit status); the server
  forwards it as an `Error:` message to the client, `asciline-player`
  reports it, and `asciline-compile` aborts instead of silently truncating
  the `.ascf`.
- **Multi-viewer `/audio`//`scrub` caveat documented and warned** — an
  omitted `?v=` resolves against the most recently started stream (a
  leftover single-viewer assumption). The bundled browser client always
  sends `?v=`; third-party clients now get a runtime `[WARN]` when several
  clients are connected, and the README documents the assumption.

### Added

- **Rate control (`asciline-compile --target-size`, wire-compatible)** —
  pick the `.ascf` size, get the per-keyframe QF allocation: the compiler
  probes once at `--qf`, then re-encodes with a per-keyframe QF schedule
  (each GOP gets its own QF from a marginal-allocation pass — complex scenes
  more bits, flat ones fewer — over piecewise-linear per-GOP size curves
  refit from each measured pass, with sign-flip damping so overshoots
  converge geometrically). No wire change: keyframes already self-describe
  their QF (`payload[1]`), so the shipped `codec.js` and `asciline-player`
  play rate-controlled streams bit-exactly. Measured at base QF=70,
  cols=240 on the pinned clips: targets from 0.5× to 3.7× the natural size
  landed within ±5% (BBB: 90 KB → 93.4, 380 KB → 371.6, 500 KB → 483.8,
  650 KB → 623.2; drone 60 fps: 300 KB → 313.1, 400 KB → 418.5, 520 KB →
  540.1), typically in two to three encode passes. Suffixes accepted
  (`450K`, `1.2M`). Compile time scales with the passes (probe + schedule),
  the documented price of hitting a target. Unit tests cover the allocator
  and size-curve interpolation.
- **Decode throughput benchmark** (`examples/decode_bench.rs`): decodes an
  `.ascf` through the exact player codec path with zero display I/O. At
  cols=240 the tag-7 (quarter-pel, worst case) drone 60 fps sample decodes
  at ~950 fps — 15× the 60 fps display rate — so the 6-tap interpolation is
  nowhere near a decode bottleneck. The evidence tool for the "decode stays
  real-time on 60 fps footage" claim.
- **Quarter-pel visual A/B** (`experiments/make_qpel_ab.sh` →
  `samples/evidence/drone_qpel_ab.gif`/`.mp4`): side-by-side tag 6 vs tag 7
  on the drone pan, so the +0.08 dB PSNR-Y difference can be judged with
  the eye (it is imperceptible at GIF scale; tag 7 stays the default per
  the strict-superset reasoning).
- **Half-pixel motion compensation (tag 6)** for the lossy DCT profile —
  superseded as the default by tag 7 (quarter-pel) in the same release, still
  selectable with `--no-qpel`: the motion search refines the best integer
  vector(s) to half-pel precision with the interpolated SAD, and both
  decoders interpolate the luma reference bilinearly with identical integer
  math (`(A+B+1)>>1` / `(A+B+C+D+2)>>2`, edge-clamped). Measured at
  QF=70/cols=240: Big Buck Bunny **451 KB @ 39.54 dB** (vs tag-4's 466 KB @
  38.82 dB — −3.1% size AND +0.72 dB); drone 417 KB @ 40.29 dB (+0.57 dB at
  +3.5% size). A strict superset of integer motion.
- **Quarter-pixel motion compensation (tag 7, H.264-style)** — now the
  **default** for `asciline-compile --profile` (`--no-qpel` restores tag 6,
  `--no-hpel` tags 5/4): the motion search refines through the half-pel
  ladder to quarter-pel precision, and both decoders interpolate the luma
  reference with H.264's 6-tap half-pel filter
  (`(A-5B+20C+20D-5E+F+16)>>5`) + bilinear quarter-pel step (`(A+B+1)>>1`),
  identical integer math in Rust and `web/codec.js` (bit-exact: new
  differential check `node experiments/check_profile_qpel_vectors.js`, wired
  into CI, reproduces the Rust encoder's tag-7 reconstruction byte-for-byte
  — 95 frames). Tag-7 keyframes always carry the `aq_levels` byte (0 = AQ
  off), so AQ and scene-cut keyframes compose. Honest measured trade-off at
  QF=70/cols=240 vs tag 6: BBB 451 KB @ 39.54 dB → 472 KB @ **39.52 dB**
  (≈neutral, +4.6% size); drone 417 KB @ 40.29 → 467 KB @ **40.37 dB**
  (+0.08 dB at +12% size) — a small quality win on camera motion at a real
  size cost, unlike AQ/half-pel which were unambiguous wins. `--qpel-bilinear`
  swaps the 6-tap for plain bilinear at quarter precision (encoder-side
  only; decoders always implement the 6-tap spec — measured marginally
  better, ≈0.05 dB, at ≈1% size). The fuzz corpus generator pins
  `--no-hpel --aq 0` (drift 0).
- **Seek index for `.ascf` files** (no wire change): `asciline-player
  --seek SECS` and `asciline-render --seek SECS` (and `--frame N` now jumps
  straight to the frame's keyframe) build a scan-on-open keyframe index —
  every frame whose index lands on the 48-frame keyframe interval, from the
  4-byte frame index in each record's prefix, so it needs no decompression
  and works on every existing `.ascf` (legacy `ASCF` or v2 `ASC2`, both
  codecs). Seeking jumps to the nearest keyframe and decodes forward —
  verified byte-identical to sequential playback (`tests/ascf_seek.rs`).
- **Browser-decoder playback check**: `node experiments/play_ascf.js` decodes
  the committed sample `.ascf` files end-to-end with the shipped `web/codec.js`
  `makeDecoder` (the exact path the web player uses) — tag dispatch, keyframe
  resync, frame sizes, index monotonicity; wired into CI.
- **Adaptive quantization (tag 5)** for the lossy DCT profile — now the
  **default** for `asciline-compile --profile` (`--aq 2`; `--aq 0` restores
  the tag-4 bit-exact stream, `--aq 4` selects the 4-level map): x264-style
  per-block quant-scale map on the luma plane (blocks classified by variance
  vs the frame median — detail finer, flat at base), a new self-describing
  wire tag decoded bit-exactly by `web/codec.js` and `asciline-player` (fuzz
  corpus + Python vectors unaffected — the corpus generator pins `--aq 0`).
  Measured at QF=70/cols=240: Big Buck Bunny 337 KB @ 36.57 dB → 466 KB @
  38.82 dB (+2.25 dB PSNR-Y, +0.008 SSIM-Y); drone 240 KB @ 37.89 → 403 KB
  @ 39.72. At equal quality tag-4 needs QF≈84-85 (~500-516 KB), so AQ is
  ~10% smaller at the same PSNR-Y. The published sample evidence was
  regenerated with the new default (BBB matrix and drone reports in
  `samples/`). New differential check `node
  experiments/check_profile_aq_vectors.js` (wired into CI) proves the
  browser decoder reproduces the Rust encoder's tag-5 reconstruction
  bit-for-bit.
- Per-frame latency measurement: `asciline-server --latency-log` records
  `t_read/t_encode/t_send` per sent frame, `asciline-render --live
  --latency-log` records `t_recv/t_decode/t_render`, and
  `experiments/analyze_latency.py` joins the two logs and reports a stage
  breakdown with p50/p95/p99/max (`experiments/measure_latency.sh` runs the
  whole measurement). Measured at 120 fps (240-col pixel, 720 frames, 720/720
  joined): **p95 end-to-end latency 5.74 ms** — under the 8.33 ms per-frame
  budget at 120 fps. Both loggers flush per record so a killed process can't
  silently drop its tail (fixed a 640-vs-720 log mismatch this caught).
- `asciline-render --live`: a WebSocket capture mode that records the real
  wire frames `asciline-server` sends (INIT + every frame) and rasterizes
  them, turning a live stream into video — the basis for the 120 fps proof.
- Replaced the synthetic Mandelbrot evidence with a recognizable, pinned
  **Big Buck Bunny** cartoon excerpt (official Blender Foundation source,
  CC BY 3.0, attribution/checksums in `samples/SOURCE.md`). New evidence in
  `samples/evidence/` includes GitHub-inline GIFs for SOURCE | PIXEL |
  PROFILE, a profile-only playback, an explicitly amplified difference view,
  full-resolution MP4 versions, a QF 40/70/90 quality matrix, large/detail
  comparisons, and a live cartoon wire capture. The wire capture contains 480
  frames at a measured 115.6 fps with a 120 fps target from a real 60 fps source;
  its log is the authoritative **transport throughput** evidence, not a claim
  of 120 unique source frames. `make_samples.sh` verifies the committed source
  hashes before regenerating all artifacts.
- Unique-frame throughput proof: `experiments/measure_throughput.sh` generates
  deterministic 60/120/240/480 fps sources, verifies every source frame has a
  distinct `framemd5`, counts every server-sent frame, and records the
  timestamp-derived wire rate. The measured run delivered 480/960/1920 unique
  frames at 124.9/249.3/494.7 fps respectively; `throughput_120fps.mp4` and
  `.gif` capture the actual 120 fps wire frames for visual inspection. This is
  a benchmark result, not an unlimited-machine guarantee.
- Display-rate evidence: `experiments/measure_player_display.sh` proves the
  terminal player (not display-refresh-bound like a browser) renders the
  source at its native rate — a deterministic 4 s clip plays in real time at
  30/60/120 fps (4.40/4.35/4.30 s). This separates *display* FPS from server
  wire throughput and from offline compile FPS.
- Real 60 fps footage evidence: a pinned 720p60 **drone flight** excerpt
  (Family Christmas Drone Flight 4k 60FPS, CC BY 3.0, Joseph Challender;
  ~482 unique `framemd5` hashes across 480 decoded frames — genuine motion,
  not duplicated frames) compiled and rendered at native 60 fps
  (`--fps 60`). Adds SOURCE | PIXEL | PROFILE and profile-only comparisons
  (`drone_compare.*`, `drone_profile.*`), stills, playable `.ascf` samples,
  and a `drone_profile_quality.txt` report (PSNR-Y 37.89 dB / SSIM-Y 0.9470,
  10.1 MB lossless → 240 KB, ~44×). This is the visible proof that content
  above 30 fps displays at its native rate.
- Profile motion-search knobs: `--r-search N` (search radius, default **7**,
  up from codec.py's ±3) and `--rdo-lambda L` (rate-distortion vector
  selection, 0 = off). The wider default makes the Big Buck Bunny profile
  ~2.7% smaller at +0.10 dB PSNR-Y (9.78 MB → 337 KB, 36.57 dB) for ~2.7× the
  profile encode cost — offline only, display FPS is unchanged; pass
  `--r-search 3` for codec.py parity. RDO is an opt-in size↔quality knob
  (A/B'd by `experiments/measure_profile_ab.sh`); its `nnz` rate estimate is
  deliberately crude so it stays off by default. The library keeps radius 3
  for bit-exact parity — only the CLI default changed.
- Profile RDO switched to SATD (Hadamard) distortion + a pair-count rate
  estimate (`cost = SATD + λ·(3·nnz + 1)`), the standard SAD → SATD → RD
  ladder from real codecs. Measured ~2.4% smaller at −0.06 dB on the cartoon
  QF=70 — a size↔quality knob, off by default. Per-QF skip-threshold scaling
  was prototyped and rejected on measurement (QF=90 +9% size for +0.04 dB).
- `QUALITY_PLAN.md` — a source-backed roadmap of the remaining quality
  levers, ranked: per-block adaptive quantization, subpixel motion, in-loop
  deblocking (all tag-5 / format changes), and why encoder-only RDO cannot be
  a pure quality win.
- `tests/load_server.rs` — a real-binary concurrent load test proving
  `--max-clients` under contention (both in-cap clients stream, `/healthz`
  reports the exact in-use count, the overflow connection is rejected, and a
  freed slot is reusable). Shared server-test helpers now live in
  `tests/common/mod.rs`.
- A `fuzz/` crate with four libFuzzer targets (`parse_ascf`, `adaptive_decode`,
  `profile_decode`, `ascf_stream`) mirroring the proptest harness's
  no-panic-on-any-input guarantee with a mutation engine, plus a committed
  seed corpus (`fuzz/corpus`, regenerable via `experiments/make_fuzz_corpus.sh`)
  carrying real tag-4 / adaptive wire records so the deep decoder paths are
  reachable. A nightly `cargo-fuzz` smoke job (build + 45 s per target) runs
  in CI, and a `corpus-check` job regenerates `fuzz/corpus` and fails on any
  drift — the generator is deterministic (the source clip is encoded
  losslessly with FFV1 so the seeds don't depend on the ffmpeg build's x264
  rate control), keeping CI fuzzing on the exact committed seeds.
- A `vectors-check` job does the same for the committed Python differential
  vectors (`vectors_python.bin`, `vectors_profile_py.bin`): the original
  `codec.py` is now vendored unmodified at `experiments/vendor/` (pinned
  commit, see NOTICE), so the generators run hermetically with only numpy and
  CI regenerates + compares the vectors byte-for-byte, failing on drift.
- `asciline-render` — a headless `.ascf` → PPM frame renderer (pixel mode =
  coloured blocks, ASCII mode = palette characters in a public-domain 8×8
  bitmap font) that turns compiled clips into images/video via ffmpeg.
- `samples/` — committed format evidence using an 8 s Big Buck Bunny cartoon
  excerpt compiled in ASCII, lossless pixel, and `--profile` modes, with
  decoded comparison images, GitHub-native GIFs, full MP4/difference views,
  pinned source excerpts, playable `.ascf` files, and the profile quality
  report. Regenerate with `experiments/make_samples.sh`.
- `DEPLOYMENT.md` and `deploy/` — production deployment kit: a systemd unit
  (`asciline.service`), Docker Compose (`.env.example`, healthcheck, looped
  folder mode), and a Caddy TLS reverse-proxy config. The `deploy/` tree and
  `DEPLOYMENT.md` are shipped inside every release tarball.
- `--token` now also reads `ASCILINE_TOKEN` from the environment (clap `env`),
  so systemd `EnvironmentFile=` and compose `environment:` can inject the
  secret without shell expansion.
- `experiments/compare_zlib_backends.sh` — reproducible zlib-backend
  measurement.

### Changed

- Default zlib backend is now flate2's `miniz_oxide` instead of `zlib-rs`.
  Measured on real clips at the same compression level: miniz_oxide produces
  ~23% smaller `.ascf` files on the adaptive pixel path (2,875,260 B vs
  3,536,211 B on an 8 s 640x360 clip at 240 cols), the profile path is a
  wash, and zlib-rs's speed edge was marginal/reversed — size wins for a
  codec container. Both remain pure Rust; `experiments/compare_zlib_backends.sh`
  can re-measure either backend.

### Added

- GitHub Actions CI (`fmt`/`clippy -D warnings`/`cargo test`, the committed
  bit-exact differential harnesses, the e2e server test, the
  `--quality-threshold` gate smoke test, `cargo-audit`) and a tag-driven
  release workflow that packages the three binaries + `web/` + checksums into
  a GitHub release.
- Dockerfile (multi-stage, non-root runtime user, `/healthz` health check) and
  `install.sh` (cargo build + install to `~/.local/bin`).
- `RELEASE-NOTES.md` for the v0.1.0 release.

### Security

- Server hardening: `--max-clients N` bounds concurrent WebSocket streams
  (each spawns an ffmpeg child + decode thread), a global ffmpeg-process
  semaphore bounds `/audio` transcodes and scrub-sprite builds, optional
  `--token` auth guard on `/ws`, `/audio` and `/scrub*`, a `/healthz`
  endpoint, and graceful shutdown on SIGINT.
- Decoder hardening: zlib decompression is capped (64 MiB) against
  decompression bombs; the RLE_FULL path bounds-checks every run (a truncated
  run used to panic with an out-of-bounds slice); the tag-4 profile decoder
  rejects keyframes declaring grids over 4 M pixels (a crafted header
  previously requested a multi-GB allocation); `asciline-player` caps
  per-record lengths before allocating.
- Grid clamps: `--cols`/`--rows` are clamped (playlist overrides included) so
  a malformed entry can't ask ffmpeg for a gigantic grid.

### Fixed

- `TAG_RLE_FULL` decode could panic on a truncated run (`body[off+2..off+2+cell]`
  without a bounds check).
- Profile decoder panicked on crafted keyframe grids (found by the new
  libFuzzer harness, `fuzz/artifacts` in the nightly CI job): a 1×N grid has
  empty chroma planes and an odd width/height leaves the last luma row/column
  without chroma — both made `yuv_to_bgr` index out of bounds. The keyframe
  validation now requires even w,h >= 2 (real grids are multiples of 16), and
  a regression test covers every rejected shape plus a legal 2×2 grid.

## [0.1.0] — 2026-08-12

Initial release: a from-scratch Rust re-implementation of the ASCILINE backend
(<https://github.com/YusufB5/ASCILINE>). The wire protocol is byte-compatible
with the original, so the unchanged browser client in `web/` works as-is. See
[README.md](README.md) and [NOTICE](NOTICE) for details and attribution.

### Added

- `asciline-server` — drop-in replacement for `stream_server.py` (axum +
  WebSocket) speaking the exact original wire protocol: INIT handshake,
  adaptive codec frames (RAW/ZLIB/DELTA/RLE_FULL), `/audio` MP3 streaming,
  `/scrub` hover thumbnails, pause/seek/filter/reinit commands, backpressure
  frame-dropping, webcam mode, folders/playlists/looping.
- `asciline-player` — true-color terminal player (run-length-compressed
  `38;2;r;g;b` escapes, aspect-correct auto-fit, `.ascf` playback, webcam).
- `asciline-compile` — `.ascf` compiler (v2 `ASC2` container, audio
  extraction, fps decimation), matching `compiler.py`.
- Tag-4 lossy DCT compression profile (`--profile`, `--qf 1-100`): a faithful,
  bit-exact port of `codec.py`'s `ProfileEncoder` / `codec.js`
  `makeProfileDecoder` — YUV 4:2:0, luma motion search (±3 px), integer DCT,
  JPEG-style quant tables scaled by quality factor, zigzag RLE + DC DPCM,
  keyframes every 48 frames. Measured ~8× smaller than the lossless adaptive
  pixel profile.
- PSNR/SSIM quality reports at the end of every lossy compile (mean/min/max,
  plus the weakest frame index — typically a scene cut or motion burst):
  - `--profile`: luma + full-colour deviation of the DCT reconstruction.
  - adaptive `--pixel` with `--tolerance`/`--quantize`: deviation of the shown
    framebuffer vs the source video frame.
  - `--no-quality` disables them (and now skips the SSIM *computation*
    entirely, not just the printed lines — the blur was ~60% of compile
    instructions when enabled); lossless frames render as `∞`.
- Scene-cut keyframes for `--profile` (on by default in the compiler): when a
  frame's luma stops resembling the previous reconstruction (mean absolute
  difference > `SCENE_CUT_MAD`, a hard-cut threshold), the encoder re-encodes
  it as a fresh keyframe instead of a stale motion-predicted inter frame.
  Fixes the worst-frame quality collapse at cuts and usually shrinks the file
  (measured: 172 KB → 164 KB on a 4 s clip with a mid-stream cut, worst
  frame 35.4 → 36.7 dB). `--no-scene-cut` restores the original fixed cadence;
  the detector defaults off in the library so the encoder stays bit-exact
  with `codec.py` unless enabled.
- Bit-exact differential harnesses against both originals — the Python
  `codec.py` encoder and the shipped browser `codec.js` decoder — for the
  adaptive codec and the tag-4 profile, plus an end-to-end server test and
  map+encode benchmarks.
- Parallel profile encoder (rayon): block-independent motion search, DCT,
  quantization and reconstruction run in a parallel phase; the serial phase
  (skip mask, motion vectors, DC-DPCM'd zigzag stream) assembles the exact
  same bytes as before — verified bit-identical across thread counts (1 vs 8
  in a test, 1 vs 12 empirically) and against the original vectors. ~31 s →
  ~16 s on a 450-frame 720p clip at 480 cols.
- Rayon-parallel SSIM blur (the report's dominant cost): each output pixel is
  an independent dot product, so the blur parallelizes over rows with
  bit-identical results; mirror-index LUTs replace the per-pixel `rem_euclid`
  in the hot loop (~4x faster single-threaded too). All five windowed moments
  are batched into a single parallel pass (LUTs built once per SSIM).
- Parallel RGB↔YUV conversions (per-pixel independent) and a `zlib-rs`
  backend for `flate2` (Cloudflare's memory-safe pure-Rust zlib, no C deps) —
  the remaining serial tail. `--no-quality` compiles dropped 7.1 s → 4.4 s on
  a 450-frame 720p clip at 480 cols; report-on compiles ~31 s → ~17 s.
- `--quality-threshold N`: CI quality gate — `asciline-compile` exits non-zero
  when the mean PSNR-Y of the lossy reconstruction falls below N dB (requires
  the quality report and a lossy compile).

### Performance

- No 30 fps cap (the Python server hard-caps sources at 30 fps): `--fps 60`
  streams at 59.3 fps on a 60 fps source, with decode on a dedicated thread,
  map/encode in a tokio blocking pool, and resize/decimation inside ffmpeg's
  SIMD filters.
- Map+encode is 2.7–4.3× faster than the equivalent numpy+codec.py stage
  (~3,600 fps encode ceiling at 240×67). Details in [PERF_ANALYSIS.md](PERF_ANALYSIS.md).

### Fixed

- DELTA wire format: the encoder wrote interleaved `(index, cell)` entries
  while `codec.py`/`codec.js` decode a block layout (all indices, then all
  values) — every delta frame decoded as garbage and could panic the
  shown-frame tracking. Now emits the canonical block layout; the differential
  vectors include mostly-static cases so the delta path is exercised in both
  directions.
- Pixel-mode `--tolerance` semantics: tolerance now applies to every colour
  channel, matching `codec.py`'s C==3 branch (channel 0 was previously treated
  as exact, diverging from the original's lossy behavior).
- The ffmpeg stderr pipe is drained on every decode run (stall risk on long
  runs), and the decode-thread shutdown no longer has a join-hang window.
