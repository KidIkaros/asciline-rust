---
phase: 03-refactor
verified: 2026-08-22T17:40:00Z
status: passed
score: 6/6 must-haves verified
re_verification: null
gaps: null
---

# Phase 03: Refactor Verification Report

**Phase Goal:** The two monoliths become directory modules with bounded file sizes and stable public APIs — proven byte-exact / behavior-identical by the differentials, pinning tests, and coverage guard from phases 01–02.
**Verified:** 2026-08-22T17:40:00Z
**Status:** passed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | profile.rs split into `{mod,aq,quant_dct,motion,encoder,decoder}.rs` | ✓ VERIFIED | All 6 files exist (`src/profile/`); `src/profile.rs` gone; commits dea7e97/e876249 present at HEAD~2..HEAD |
| 2 | Public paths unchanged (`asciline::profile::*`) | ✓ VERIFIED | Old pub set was exactly {ProfileDecoder, ProfileEncoder, DEFAULT_R_SEARCH, SCENE_CUT_MAD} (`git show a2de990:src/profile.rs`); mod.rs:61–62 re-exports all four |
| 3 | server.rs split into `{mod,http,pipeline}.rs`; run_stream untouched in mod.rs | ✓ VERIFIED | 3 files exist; `async fn run_stream` at mod.rs:154; **0 diff lines** vs `git show 8320941:src/server.rs` run_stream region |
| 4 | Consumers compile unmodified | ✓ VERIFIED | `git diff a2de990..HEAD -- src/bin/* tests/* src/lib.rs` empty; bin/server.rs:20 uses `asciline::server::{app, AppState}`, :272 `asciline::server::LatencyLog` |
| 5 | All four node differential checkers bit-exact | ✓ VERIFIED | vectors/aq/hpel/qpel each exit 0 with "all bit-exact" (102+70+95+95 frames); decode_profile_vectors + roundtrip_profile (--ignored) green |
| 6 | Bounded file sizes; coverage ≥ 58%; suite/clippy/fmt green | ✓ VERIFIED | Max file 908L (encoder.rs), no file > 1000; llvm-cov TOTAL lines **60.42%** ≥ 58; 106 passed/0 failed; clippy -D warnings exit 0; fmt --check clean |

**Score:** 6/6 truths verified

### Required Artifacts

| Artifact | Expected | Status | Details |
| -------- | -------- | ------ | ------- |
| `src/profile/mod.rs` | decls + re-exports + shared helpers | ✓ VERIFIED | 672L; pub use L61–62 covers full old public set |
| `src/profile/aq.rs` | AQ helpers | ✓ VERIFIED | 179L |
| `src/profile/quant_dct.rs` | quant/DCT | ✓ VERIFIED | 180L |
| `src/profile/motion.rs` | motion estimation/sampling | ✓ VERIFIED | 487L |
| `src/profile/encoder.rs` | Plane + ProfileEncoder + dct_quant | ✓ VERIFIED | 908L (< 1000 bound); dct_quant at :491 |
| `src/profile/decoder.rs` | ProfileDecoder + dec_plane | ✓ VERIFIED | 434L; decode() body 0-diff vs pre-split |
| `src/server/mod.rs` | AppState, token_ok, app(), ws_handler + run_stream | ✓ VERIFIED | 790L; AppState :49, app() :80, run_stream :154 verbatim |
| `src/server/http.rs` | static/audio/scrub handlers + build_scrub_sprite | ✓ VERIFIED | 388L; routed from app() via `http::` |
| `src/server/pipeline.rs` | FrameMsg/Backpressure/Pipeline/LatencyLog | ✓ VERIFIED | 428L; LatencyLog re-exported pub (mod.rs:612) |

### Key Link Verification

| From | To | Via | Status | Details |
| ---- | -- | --- | ------ | ------- |
| bin/server.rs | server::app / server::AppState / server::LatencyLog | `use asciline::server::...` | WIRED | bin/server.rs:20,272; compiles unmodified |
| server/mod.rs app() | http handlers | route(get(http::audio_stream)) etc. | WIRED | Same routes/order; e2e_server exercises `/`, `/static/*`, `/ws` green |
| decoder/encoder | shared quant/DCT/AQ/motion helpers | `use super::` / sibling globs | WIRED | dct_quant now `pub(super)` (encoder.rs:491); only visibility diff found |
| Rust encoder output | JS reference decoder | node differential checkers | WIRED | All 4 checkers exit 0, "bit-exact" on every frame |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
| ----------- | ----------- | ----------- | ------ | -------- |
| REFACTOR-01 | 03-01 | profile.rs → directory module; public paths unchanged; 4 checkers bit-exact; coverage ≥ 58% | ✓ SATISFIED | Split done; API set identical; checkers exit 0; coverage 60.42% |
| REFACTOR-02 | 03-02 | server.rs → {mod,http,pipeline}; run_stream untouched; consumers unmodified; e2e/load green | ✓ SATISFIED | run_stream 0-diff; consumers untouched in git; e2e 3/3 + load 1/1 green |

No orphaned requirements: ROADMAP Phase 03 lists exactly REFACTOR-01/02, both claimed by plans.

### Commands & Outcomes

| # | Command | Outcome |
|---|---------|---------|
| 1 | `cargo test` | **106 passed / 0 failed** (75 lib + integration suites) — matches claim |
| 2 | `cargo clippy --all-targets -- -D warnings` | exit 0, zero warnings |
| 3 | `cargo fmt --all --check` | clean |
| 4 | `cargo test --test decode_profile_vectors --test roundtrip_profile -- --ignored` | 1 + 1 passed |
| 5 | four `node experiments/check_profile_*.js` | all exit 0; 102/70/95/95 frames bit-exact |
| 6 | `node experiments/play_ascf.js big_buck_bunny_profile.ascf drone_profile.ascf` | both OK, browser decoder clean, exit 0 |
| 7 | `wc -l src/profile/*.rs src/server/*.rs` | max 908 (encoder.rs); none > 1000 |
| C1 | public API greps + consumer diff | old pub set exactly preserved; consumers unmodified |
| C2 | run_stream diff vs 8320941 | **0 changed lines** |
| C3 | decode whitelist + dct_quant spot-check | decode: 0 diff; dct_quant: `fn` → `pub(super) fn` only |
| C4 | `cargo llvm-cov --workspace --summary-only` | TOTAL lines **60.42%** ≥ 58 |

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
| ---- | ---- | ------- | -------- | ------ |
| (none) | — | No TODO/FIXME/placeholder/stub patterns in any of the 9 new files | — | — |
| tests/e2e_server.rs:22 | 22 | `free_port()` probe-then-bind TOCTOU (pre-existing infra, not phase code) | ℹ️ Info | One transient failure observed once across ~7 runs (port taken between probe and bind); 4 consecutive green runs after, including under llvm-cov instrumentation. Pre-existing; out of scope for this mechanical-split phase. |

### Human Verification Required

None required. The phase's claims are fully machine-provable (bit-exact differentials + compile-level API checks), and all were executed successfully. Browser playback was additionally validated by `play_ascf.js` ("browser decoder clean") without needing an interactive session.

### Gaps Summary

None. Both monoliths are directory modules with bounded sizes (max 908L vs 1000 limit), stable public APIs (exact old export sets preserved via re-exports), and provably unchanged behavior: run_stream is byte-identical to its pre-split form, the decoder whitelist region has zero diffs, and all six differential/pin gates pass. Coverage improved to 60.42% lines against the 58% floor. STRUCTURE.md reflects both new layouts. Note: summary claims of "58.99%/58.83%" differ slightly from today's 60.42% measurement — drift in the expected direction (upward), consistent with noise/instrumentation differences, not a concern.

---

_Verified: 2026-08-22T17:40:00Z_
_Verifier: Claude (gsd-verifier)_
