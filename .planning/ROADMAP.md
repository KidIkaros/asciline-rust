# ASCILINE-Rust — GSD planning roadmap

Derived from the codebase mapping (`.planning/codebase/`) and the maintainer's
root-level `ROADMAP.md` / `QUALITY_PLAN.md`. This file tracks GSD-managed
phases; the root docs remain the source of truth for codec decisions.

## Phase 01: Correctness fixes

**Goal:** The streaming server never wedges or leaks client slots on media
failures, never misreports decode death as EOF, and both decoders reject
unknown wire tags loudly instead of garbling or freezing.

**Requirements:**
- `[CORR-01]` Under `--loop` with unreadable media, a WS client gets one error
  message and a clean close; the slot is released; no spin.
- `[CORR-02]` ffmpeg dying mid-stream surfaces as an `Error:` frame to the
  client (distinct from clean EOF); clean EOF behavior unchanged.
- `[CORR-03]` Multi-client `/audio`//`scrub` default-lookup limitation is
  documented and warned at runtime (browser client already sends `?v=`).
- `[CORR-04]` Unknown profile/adaptive tags produce loud errors in both the
  Rust decoder and `web/codec.js`; CI proves it.

**Plans:**
- [ ] 01-01-PLAN.md — Server stream-loop robustness (CORR-01..03)
- [ ] 01-02-PLAN.md — Decoder unknown-tag forward-compat guards (CORR-04)

## Phase 02: Test foundation

**Goal:** The fragile inline state machine and the pure helper surface are
pinned by unit tests, and CI measures coverage on every run — so Phase 03's
refactors are provably safe.

**Requirements:**
- `[TEST-01]` Backpressure/skip decisions live in a named, unit-tested struct;
  `run_stream` behavior unchanged (e2e/load prove it).
- `[TEST-02]` Pure helpers covered: server origin/token checks; player grid,
  padding, ANSI rendering, pixel cells; web-dir fallback chain; ffmpeg
  command assembly.
- `[TEST-03]` Coverage job in CI (cargo-llvm-cov, artifact upload,
  measure-first — no threshold gate).

**Plans:**
- [x] 02-01-PLAN.md — Backpressure extraction + server helper tests (TEST-01, TEST-02)
- [x] 02-02-PLAN.md — Player/bin-server/video pure-function tests (TEST-02)
- [x] 02-03-PLAN.md — CI coverage job (TEST-03)

## Phase 03: Refactor

**Goal:** The two monoliths become directory modules with bounded file sizes
and stable public APIs — proven byte-exact / behavior-identical by the
differentials, pinning tests, and coverage guard from phases 01–02.

**Requirements:**
- `[REFACTOR-01]` `src/profile.rs` → `src/profile/{mod,aq,quant_dct,motion,encoder,decoder}.rs`;
  public paths unchanged; all four node differential checkers bit-exact;
  coverage ≥ 58%.
- `[REFACTOR-02]` `src/server.rs` → `src/server/{mod,http,pipeline}.rs`;
  `run_stream` untouched; consumers compile unmodified; e2e/load green.

**Plans:**
- [x] 03-01-PLAN.md — profile split (REFACTOR-01)
- [x] 03-02-PLAN.md — server split (REFACTOR-02)

## Phase 04: Hygiene

**Goal:** The project's outward claims are enforced (MSRV), the dependency
tree carries one websocket stack, no blocking subprocess runs on async
workers, and the test-infra port race is dead at the source.

**Requirements:**
- `[HYG-01]` `rust-version = "1.87"` declared + CI msrv job on pinned toolchain.
- `[HYG-02]` Single tungstenite version in Cargo.lock.
- `[HYG-03]` `probe_video` off the async workers (spawn_blocking).
- `[HYG-04]` Retrying server-start helper kills the free_port TOCTOU flake.

**Plans:**
- [x] 04-01-PLAN.md — spawn_blocking probe (HYG-03) · wave 1
- [x] 04-02-PLAN.md — test-infra port race (HYG-04) · wave 1
- [x] 04-03-PLAN.md — MSRV + tungstenite dedup (HYG-01/02) · wave 2

## Future phases (candidates, unplanned)
- **Refactor** — split `profile.rs` (2491L) and `server.rs` (1284L) into
  submodules, provably safe behind the differentials.
- **Hygiene** — MSRV field + CI job, tokio-tungstenite dedup (0.26 vs 0.29),
  `spawn_blocking` around `probe_video`.
- **Codec quality** (root QUALITY_PLAN.md) — chroma AQ, perceptual metrics,
  container v2 (zstd + on-disk seek index).
