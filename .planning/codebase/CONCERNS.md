# Codebase Concerns

**Analysis Date:** 2026-08-22

Severity is stated honestly per item. Items the maintainers already measured and
documented in `ROADMAP.md` / `QUALITY_PLAN.md` are marked **known/deliberate**
and are listed only where future work still needs to respect the decision.

## Tech Debt

**Monolith: `src/profile.rs` (2491 lines) — ProfileEncoder + ProfileDecoder + motion estimation + DCT/quant + AQ + entropy coding + interpolation + tests**
- Issue: The entire lossy profile codec lives in one file. Section banners divide it (AQ helpers ~L91-210, DCT/quant ~L212-330, encoder ~L332-1600, decoder ~L1602-1965, tests ~L1968+), but everything shares one module namespace: `ProfileEncoder`, `ProfileDecoder`, ~25 free functions (`dct_basis`, `qtables`, `mad`, `block_sad`, `h264_6tap`, `qpel_sample`, `refine_hpel`, `refine_qpel`, `enc_block`, `enc_plane`, `dec_plane`, ...).
- Files: `src/profile.rs`
- Impact: Most roadmap work (AQ model upgrades, RDO tuning, any future tag) lands here. Navigation is slow; encoder and decoder concerns are entangled; the risk of accidentally changing decoder behavior (which must stay byte-compatible with `web/codec.js`) is highest in this file.
- Fix approach: Split into submodules without changing public API — e.g. `src/profile/mod.rs` re-exporting, with `encoder.rs`, `decoder.rs`, `motion.rs`, `quant_dct.rs`, `aq.rs`. Pure mechanical moves; CI differentials (`experiments/check_profile_*_vectors.js`) prove nothing changed.

**Monolith: `src/server.rs` (1284 lines) — routes + app state + pipeline + backpressure + playlist + scrub sprites + audio transcode + latency log**
- Issue: One file holds HTTP handlers (`root`, `static_file`, `audio_stream`, `scrub_meta`, `scrub_sprite`, `health`, `ws_handler`), the stream pipeline (`PipelineConfig`, `Pipeline`, `EncoderState`, `run_stream`), the backpressure state machine, playlist advance logic, `KillOnDrop`, `build_scrub_sprite`, `LatencyLog`, and origin checking.
- Files: `src/server.rs`
- Impact: Every server feature touches this file; the 300-line `run_stream` frame loop mixes command parsing, pacing, backpressure, encoding dispatch, and bandwidth stats, making changes hard to verify.
- Fix approach: Extract into `server/pipeline.rs` (encoder state + pipeline), `server/http.rs` (routes/handlers), keep `run_stream`'s command handling as a testable function over a small `StreamCmd` enum.

**No MSRV enforcement — README claims "Rust 1.87+" but nothing checks it**
- Issue: `README.md:40` and `install.sh:9` claim Rust 1.87+; `Cargo.toml` has no `rust-version` field; `.github/workflows/ci.yml` installs only `dtolnay/rust-toolchain@stable`. The code genuinely requires 1.87 (`u32::is_multiple_of` at `src/profile.rs:465`, `src/profile.rs:1678-1679`, `src/bin/compile.rs:411`). Only the Dockerfile builder (`rust:1.87-bookworm`) incidentally compiles on 1.87.
- Files: `Cargo.toml`, `README.md`, `install.sh`, `.github/workflows/ci.yml`, `Dockerfile`
- Impact: A contributor on an older toolchain gets an obscure "feature stabilized in 1.87" error instead of a clear MSRV failure; a new std API usage could silently raise the real MSRV above the advertised one with no CI signal.
- Fix approach: Add `rust-version = "1.87"` to `[package]` in `Cargo.toml` (cargo then errors on older toolchains and `cargo-msrv`/deps can check it); optionally add an MSRV job pinning 1.87 to ci.yml.

**Duplicate WebSocket stacks: tokio-tungstenite 0.26 (direct) vs 0.29 (via axum's ws feature)**
- Issue: `Cargo.toml` declares `tokio-tungstenite = "0.26"` for `asciline-render --live` and the WS integration tests, while axum 0.8.9's `ws` feature pulls tokio-tungstenite 0.29. `cargo tree -i tokio-tungstenite@0.29.0` shows it under axum; `@0.26.2` under asciline directly. Two full tungstenite versions compile into every build.
- Files: `Cargo.toml`, `Cargo.lock`, `src/bin/render.rs`, `tests/e2e_server.rs`, `tests/load_server.rs`
- Impact: Larger binaries/compile times; two websocket implementations to audit; version confusion when reading tungstenite docs/APIs (the direct dep is the *older* of the two).
- Fix approach: Bump the direct dependency to `"0.29"` (or whatever matches axum 0.8's current requirement), fix any API drift in `src/bin/render.rs` and the test helpers, confirm `Cargo.lock` collapses to one version.

**Published-evidence sync burden (hardcoded numbers across docs and CI) — known/deliberate but structurally fragile**
- Issue: `ROADMAP.md` §"Cross-cutting: keep the published evidence honest" documents that every default change forces same-commit updates to hardcoded numbers in `README.md`, `CHANGELOG.md`, `QUALITY_PLAN.md`, plus regeneration of samples/vectors/corpus — and states "this has cost us twice". Additionally, the `samples-check` job in `.github/workflows/ci.yml` (lines ~244-261) greps for exact benchmark strings (e.g. `'| 120 fps | 480 | 4 s |'`, `'unique source hashes: 480'`) and exact ffprobe fps values, so legitimate evidence regeneration breaks CI until those literals are hand-updated too.
- Files: `ROADMAP.md`, `README.md`, `CHANGELOG.md`, `QUALITY_PLAN.md`, `.github/workflows/ci.yml`, `experiments/make_samples.sh`, `experiments/measure_sample_speed.sh`
- Impact: High chance of doc/repo disagreement on the next default change; CI failures that look like bugs but are stale expectations.
- Fix approach (respecting the deliberate process): At minimum, add a single checklist file (or make the ROADMAP section executable as a script) enumerating every literal to update; longer term, generate the README matrix from `samples/*.txt` artifacts instead of hand-copying numbers.

## Known Bugs

**WS task infinite-loops (and leaks its max-clients permit) when `--loop` is set and videos become unreadable**
- Symptoms: Under `--loop`, if `probe_video` fails for every queue entry (files deleted/mount dropped after startup), the per-connection loop in `run_stream` sends an error message, advances `queue_index`, wraps to 0, and repeats forever with no sleep — spawning ffprobe processes as fast as it can. Because the send result is discarded (`let _ = sink.send(...)` at `src/server.rs:893-897`), this continues even after the client disconnects, holding the connection semaphore permit indefinitely (a slot of `--max-clients` is lost).
- Files: `src/server.rs` (probe-error branch of `run_stream`, lines ~891-909)
- Trigger: Start server with `--loop` over a playlist/folder; remove/unmount the media (or make ffprobe fail); connect once; disconnect.
- Workaround: Restart the server. No runtime recovery.
- Fix approach: In the error-advance path, break the loop when `sink.send` fails; count consecutive all-failed passes and exit after one full failed lap even under `--loop`; ensure `_permit` drops on any loop exit.

**ffmpeg mid-stream death is indistinguishable from EOF — silent playlist advance**
- Symptoms: `FrameReader::read_frame` maps *any* read error to `None` (`Err(_) => return None`, `src/video.rs:192-204`), so an ffmpeg crash or pipe failure mid-video looks like a normal end-of-file; the server just advances the playlist with no error surfaced to the client or logs.
- Files: `src/video.rs` (`read_frame`), `src/server.rs` (`FrameMsg::Eof` handling)
- Trigger: Kill ffmpeg externally during streaming; corrupt media that decodes partially.
- Workaround: None (silent by construction). Note stderr is deliberately drained to null (`src/video.rs:171-174`, documented deadlock-avoidance reason), so diagnostics are unavailable by design.
- Fix approach: Return `Result<Option<Vec<u8>>>` (or check child exit status after EOF via `child.try_wait()`) and emit `FrameMsg::Error` when the exit status is non-zero before EOF was expected.

**Multi-client `current_index` race — `/audio` follows whichever client last advanced**
- Symptoms: All connections share `AppState.current_index` (`Arc<AtomicUsize>`, written by each client's playback loop, read by `/audio` and `/scrub`). Two concurrent clients watching different entries cause `/audio?v=` default lookups to serve the wrong video's audio for one of them.
- Files: `src/server.rs` (`state.current_index.store` at line ~912, reads in `audio_stream`/`scrub_meta`/`scrub_sprite`), `src/server.rs:123-151` (AppState)
- Trigger: Two simultaneous WS clients positioned on different queue entries.
- Workaround: Clients can pass explicit `?v=<index>` (the browser client does not).
- Fix approach: This mirrors the original Python server's single-viewer assumption; either document it explicitly as a known limitation or move index resolution into per-connection state and have `/audio` require `?v=`.

## Security Considerations

**Token comparison is non-constant-time — deliberate tradeoff**
- Risk: Timing side channel against the optional `--token` shared secret.
- Files: `src/server.rs` (`token_ok`, lines ~178-183)
- Current mitigation: Code comment documents the choice ("Deliberately a plain string compare") based on the LAN/loopback deployment posture; auth is opt-in.
- Recommendations: Keep as-is for the documented threat model; if tokens are ever used on hostile networks, switch to the `subtle` crate's `ConstantTimeEq`.

**Auth token travels in the query string (`?token=...`)**
- Risk: Tokens leak into access logs, browser history, and proxies.
- Files: `src/server.rs` (`AudioQuery.token`, `ScrubQuery.token`, ws query param), `src/bin/server.rs:101-107` (docs), `web/app.js` (client side)
- Current mitigation: Documented limitation — the unchanged original browser client cannot send headers; bind defaults to `127.0.0.1`.
- Recommendations: Acceptable for LAN use; note in SECURITY.md that reverse-proxy deployments should strip/rewrite the query.

**Origin check trusts the Host header for LAN same-origin matching**
- Risk: On `--host 0.0.0.0` deployments, an attacker-controlled DNS name resolving to the server IP can present an Origin hostname equal to a forged Host header and pass `origin_allowed` (DNS-rebinding-shaped bypass of the WS origin gate).
- Files: `src/server.rs` (`origin_allowed`/`origin_hostname`, lines ~509-538)
- Current mitigation: Missing Origin always allowed (non-browser clients); localhost always allowed; token auth is the real gate and is opt-in; default bind is loopback only.
- Recommendations: If hardening: validate Host against configured advertise-host, or require the token whenever bound non-loopback.

**No TLS anywhere — known/deliberate**
- Risk: Plaintext video/audio/token on untrusted networks.
- Files: deployment posture in `README.md` security section, `DEPLOYMENT.md`, `SECURITY.md`
- Current mitigation: Documented LAN/loopback scope; Dockerfile runs as non-root `asciline` user with healthcheck (`Dockerfile:15,25`).
- Recommendations: Terminate TLS at a reverse proxy (documented pattern); no change needed in-repo.

Positive notes (verified, not concerns): static-file serving uses a strict whitelist (`STATIC_WHITELIST`, `src/server.rs:196`); grid sizes are clamped (`MAX_GRID_COLS/ROWS`, `src/protocol.rs:120-124`, tested in `src/queue.rs:157-191`); profile keyframe headers reject absurd grids pre-allocation with a comment citing a fuzz-found 25 GB OOM (`src/profile.rs:1668-1683`); record lengths capped by `MAX_DECOMPRESSED`; four fuzz targets run in CI with crash-artifact gating (`.github/workflows/ci.yml:107-146`).

## Performance Bottlenecks

**Blocking `ffprobe` on a tokio worker thread inside the WS stream loop**
- Problem: `run_stream` calls `probe_video` synchronously (std `Command::output()`), blocking one of exactly 4 worker threads (`src/bin/server.rs:302-305` hardcodes `worker_threads(4)`) while ffprobe runs. With up to 8 default clients probing simultaneously (playlist advance storms), all workers can stall, freezing unrelated connections' pacing loops.
- Files: `src/video.rs` (`probe_video` uses `cmd.output()`), `src/server.rs:891`, `src/bin/server.rs:302-305`
- Cause: Async fn calling blocking subprocess wait; contrast with encode work correctly routed through `spawn_blocking` (`src/server.rs:1191`) and sprite builds likewise (`src/server.rs:349`).
- Improvement path: Wrap the call in `tokio::task::spawn_blocking` (one-line change), or convert `probe_video` to `tokio::process::Command`; consider making worker count configurable.

**Per-seek external `kill -9` process spawn**
- Problem: `Pipeline::shutdown` shells out to `/usr/bin/kill` (`std::process::Command::new("kill").args(["-9", pid])`) instead of signaling the stored child handle directly. Every seek/reinit spawns a process; correctness depends on `kill(1)` existing in PATH (it does on Debian slim via procps, and the PID-publish invariant makes it deadlock-free — both documented at `src/server.rs:781-785`).
- Files: `src/server.rs:786-799`, `src/video.rs:165-189`
- Cause: `FrameReader` owns the `Child` privately, so shutdown reaches it only via PID.
- Improvement path: Expose the child handle from `FrameReader` and call `child.kill()` / `libc::kill(pid, SIGKILL)` directly; removes PATH dependence and one spawn per seek.

**Rate-control multi-pass compile cost — documented, deliberate**
- Problem: `--target-size` runs a probe pass plus up to 3 schedule passes plus a final stats pass (`for pass in 0..3u32` at `src/bin/compile.rs:507`): several full decode+encode sweeps.
- Files: `src/bin/compile.rs:315-330,456-590`, `README.md:211-230` ("Expect a 2-3× compile-time cost"), `ROADMAP.md:31-43` ("two-pass is the price of the ±5% guarantee")
- Cause/decision: Deliberate — deterministic ±5% target accuracy requires measurement passes. A single-pass variant is noted as a possible future idea in ROADMAP. Not a defect.

**Serial zlib encode pass — known/parked**
- Problem: Compression is a measurable share of encode time; PERF_ANALYSIS lists SIMD/multithreaded zlib as future work.
- Files: `PERF_ANALYSIS.md` (§ future work), `src/codec.rs`, `src/profile.rs`
- Decision context: Backend choice itself was measured and settled (miniz_oxide, ~23% smaller than zlib-rs on adaptive; see `Cargo.toml:39-45`). Known, parked.

## Fragile Areas

**Wire-format lockstep: Rust decoder ↔ `web/codec.js` ↔ differential vectors ↔ fuzz corpus**
- Files: `src/profile.rs` (decoder), `web/codec.js` (`makeProfileDecoder`), `experiments/check_profile_{,_aq,_hpel,_qpel}_vectors.js`, `fuzz/corpus` (pinned to tag 4 via `experiments/make_fuzz_corpus.sh`), `.github/workflows/ci.yml`
- Why fragile: Any wire change must move five things in lockstep; ROADMAP documents the required checklist (§"How to work items"). Mitigated strongly by CI differentials proving bit-exactness, which is why this stays a fragility note, not debt.
- Safe modification: Follow the documented checklist exactly; never touch decoder integer math without regenerating vectors; keep corpus pinned to tag 4.

**Unknown-tag forward-compat: old decoders mishandle new-tag files silently**
- Files: `src/profile.rs` (`ProfileDecoder::decode`, lines 1648-1774 — no bail for unknown tag values; any tag ∉ {5,6,7} keyframes fall through to tag-4 parsing: `off = 6`, `McMode::Integer`, AQ off), `web/codec.js:309-312` (unknown tags silently repeat the previous frame if one exists, else throw `'Unknown ASCILINE codec tag'`), `src/codec.rs:395` (adaptive decoder *does* bail cleanly: `unknown codec tag`)
- Why fragile: When a future tag-8 `.ascf` (or live tag-8 stream) hits today's decoders, the Rust `ProfileDecoder` attempts to parse it as garbled tag-4 (corrupt frames or a confusing deep error like "profile payload truncated"), and the browser freezes on repeated last frames with no user-visible "unsupported format" signal.
- Safe modification: Add an explicit `bail!("unsupported profile tag {tag}")` whitelist check in `ProfileDecoder::decode`, and surface unknown profile tags in `codec.js` as a visible error instead of silent repeat. Do this *before* shipping any tag 8.
- Test coverage: No test pins the unknown-tag behavior on either side.

**Backpressure/skip state machine lives inline in `run_stream`**
- Files: `src/server.rs:977-982,1134-1182` (`BACKLOG_HIGH`, `consec_high`, `consec_drops`, `max_consec_drops`, skip-flag protocol with `EncoderState.has_prev()`)
- Why fragile: Subtle invariants — skipped frames must still advance `frame_index` and keep encoder `prev` aligned for deltas; drop budget scales with fps; seek resets counters. A refactor that reorders the skip check vs. encode breaks delta coherence in ways only visible as visual corruption on slow clients.
- Safe modification: Extract to a pure struct (e.g. `Backpressure { decide(&mut self, backlog, now) -> Action }`) with unit tests before touching anything else.
- Test coverage: Zero unit tests; only indirectly exercised by live streams (e2e/load tests never trigger it).

**Pipeline shutdown invariant (PID published before first blocking read)**
- Files: `src/video.rs:162-178` (comment documents publishing the ffmpeg PID into `AtomicU32` before any read), `src/server.rs:781-799` (shutdown relies on it)
- Why fragile: The deadlock-freedom argument depends on store-before-read ordering inside `FrameReader::new`; a refactor that moves the spawn/read ordering hangs seeks/shutdowns intermittently.
- Safe modification: Keep the invariant comment attached to the code; add a regression test that seeks immediately after INIT in a loop.

**CI `samples-check` hardcodes evidence literals**
- Files: `.github/workflows/ci.yml:207-266` (exact fps strings, benchmark-table substrings, forbidden-name grep)
- Why fragile: Every legitimate sample regeneration requires editing CI YAML in the same commit; part of the sync burden described under Tech Debt.
- Safe modification: Move expectations to a checked-in manifest file consumed by a script, so YAML stops being the spec.

## Scaling Limits

**Single-viewer assumption baked into shared `current_index`**
- Current capacity: Up to `--max-clients` (default 8) independent video streams work correctly; audio/scrub endpoints do not.
- Limit: `/audio` and `/scrub*` resolve the default entry via the global atomic — multi-viewer deployments get cross-talk (see Known Bugs).
- Scaling path: Per-session index or mandatory explicit `?v=`; no architectural blocker.

**Fixed 4-worker async runtime**
- Current capacity: `worker_threads(4)` hardcoded in `src/bin/server.rs:302-305`.
- Limit: Blocking calls that leak onto workers (see `probe_video` bottleneck) degrade proportionally; more clients don't help since each stream's CPU work is on the blocking pool anyway.
- Scaling path: Make it configurable; fix blocking-call leaks; the per-client cost model (1 ffmpeg child + 1 OS thread + blocking-pool encode) is already documented and bounded by semaphores.

**Seek index built by scan-on-open**
- Current capacity: One sequential pass over record lengths per open (`AscfSeekIndex::scan`, `src/protocol.rs:70-106`); fine for clips.
- Limit: O(file size) open latency for long recordings.
- Scaling path: Roadmap item #7 (container v2 with on-disk seek index) — known/planned.

**`scrub_cache` growth**
- Current capacity: Unbounded `HashMap<String, ScrubSprite>` (`src/server.rs:134`), but keys come from the fixed startup queue only, so it is bounded by playlist size in practice (~JPEG sprites, MBs at most).
- Limit: Would matter only if queues became dynamic at runtime.
- Scaling path: LRU eviction if playlists ever grow dynamic; not needed today.

## Dependencies at Risk

**tokio-tungstenite (direct "0.26", transitive 0.29 via axum)**
- Risk: Version duplication (see Tech Debt) and the direct dep lagging the ecosystem; tungstenite has had past advisory churn.
- Impact: Compile bloat; API drift between the copy render/tests use and the copy axum embeds.
- Migration plan: Bump direct dep to match axum's 0.29; CI compiles `asciline-render --live` paths and WS tests, so breakage surfaces immediately.

**ctrlc 3.5.2**
- Risk: Low-maintenance crate; used solely for graceful Ctrl+C flag-setting in the terminal player (`src/bin/player.rs:108-111`).
- Impact: Minimal — handler just sets an `AtomicBool`; worst case Ctrl+C falls back to default termination.
- Migration plan: None urgent; could be replaced by crossterm event handling or tokio::signal if it ever stalls.

**flate2/miniz_oxide backend pinning — known/deliberate**
- Risk: None acute; backend chosen by measurement and documented inline (`Cargo.toml:39-45`).
- Impact: Container v2 (zstd via ruzstd) would replace this role eventually — roadmap item #7.
- Migration plan: Deferred to container v2 decision.

**General**: `cargo audit` runs in CI (`.github/workflows/ci.yml:268-278`); core deps (tokio 1.53, axum 0.8.9) are current.

## Missing Critical Features

**No coverage measurement anywhere**
- Problem: No cargo-llvm-cov/tarpaulin/kcov config in repo or CI (verified by search across `.github/workflows/*.yml` and repo root). Nobody knows the actual coverage number; the gaps listed below are inferred from structure, not measured.
- Blocks: Data-driven decisions about where to spend testing effort; regression detection in untested modules.
- Fix approach: Add a `coverage` CI job running `cargo llvm-cov --workspace --lcov` with artifact upload; no threshold gate initially — measure first.

**No MSRV verification job** (paired with the missing `rust-version` field — see Tech Debt)
- Problem: Claimed support (1.87) is enforced nowhere except incidentally by the Docker builder stage.
- Blocks: Honest compatibility claims; early detection of accidental MSRV bumps.
- Fix approach: `rust-version = "1.87"` in `Cargo.toml` + optional pinned-toolchain CI job.

**Perceptual quality metrics absent — known/planned**
- Problem: PSNR/SSIM gate cannot see banding/smearing; psychovisual tuning is unmeasurable in CI.
- Files: `src/quality.rs`, `ROADMAP.md` medium-horizon item #6
- Status: Explicitly acknowledged in ROADMAP; plan exists (VMAF/SSIM-window side channel).

**Container v2 (zstd + on-disk seek index) absent — known/parked**
- Problem: Long-clip open cost is O(file) scan; zlib leaves ~size on the table vs zstd.
- Files: `src/protocol.rs` (header v2 machinery ready for evolution: magic-based dispatch at `parse_ascf_header`), `ROADMAP.md` item #7
- Status: Parked deliberately; note the forward-compat hazard under Fragile Areas should be fixed before any new container/tag ships.

## Test Coverage Gaps

**`src/server.rs` internals — zero inline unit tests**
- What's not tested: Command handling (`pause`/`seek`/`buffer`/`reinit`/`filter` branches in `run_stream`), backpressure drop math and counter resets, playlist advance/loop/error-advance logic (including the infinite-loop bug above), `EncoderState::set_filters`/`produce` mode matrix, `origin_allowed`/`origin_hostname` edge cases, `token_ok`, `build_scrub_sprite` math, `KillOnDrop` semantics.
- Files: `src/server.rs` (1284 lines, no `#[cfg(test)]`)
- Existing coverage: Black-box only — `tests/e2e_server.rs` (INIT handshake, static whitelist, token 401s, max-clients 503, healthz) and `tests/load_server.rs` (cap contention, slot reuse). Neither triggers seek/reinit/filter commands, backpressure, playlist errors, or loop mode.
- Risk: The most-changed server behaviors regress unnoticed; refactoring `run_stream` is high-risk.
- Priority: High.

**Binaries: `src/bin/player.rs` (513L), `src/bin/render.rs` (422L), `src/bin/server.rs` (345L) — untested**
- What's not tested: Pure, easily-testable functions — `compute_grid`, `render_ansi` (RLE color tracking + padding), `pad_x_per_line`, `pixel_to_ansi_cells` in player.rs; arg validation/queue-building precedence (webcam > playlist > folder > file) and `find_web_dir` fallback chain in bin/server.rs.
- Files: `src/bin/player.rs`, `src/bin/render.rs`, `src/bin/server.rs` (none contain `#[cfg(test)]`)
- Risk: Terminal rendering regressions (CRLF/padding rules are subtle under raw mode — documented at `src/bin/player.rs:466-476`) and CLI-config regressions ship silently.
- Priority: Medium (extract-and-test the pure functions; binaries otherwise thin shells over tested lib code).

**`src/video.rs` — no tests**
- What's not tested: `parse_frac`, `format_fps`, `build_ffmpeg_cmd` argument assembly (seek/mirror/fps filter composition), `read_frame` error-vs-EOF conflation (the Known Bug above), `Drop` kill semantics.
- Files: `src/video.rs` (212 lines)
- Risk: ffmpeg invocation changes (the project's single external-process dependency) break undetected until manual runs.
- Priority: Medium.

**Rate-control convergence (`src/bin/compile.rs`)**
- What's not tested: `GopCurve` interpolation/extrapolation, marginal QF allocation, sign-flip damping convergence, `parse_size` bounds — some inline tests exist in the file, but coverage is unmeasured (no coverage tooling) and the ±5% acceptance currently rests on manual runs against the two pinned clips.
- Files: `src/bin/compile.rs:743-1022`
- Risk: Regressions in the allocation math produce silently wrong target sizes on content outside the pinned pair.
- Priority: Medium.

**Error-path coverage for `/audio` and scrub endpoints**
- What's not tested: ffmpeg spawn failure → 500 path, permit exhaustion → 503 path, `KillOnDrop` cleanup on client abort mid-transcode.
- Files: `src/server.rs:226-315,441-503`
- Risk: Orphaned ffmpeg processes or stuck permits under fault conditions.
- Priority: Low-Medium.

---

*Concerns audit: 2026-08-22*
