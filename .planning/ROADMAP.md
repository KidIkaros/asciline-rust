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

## Future phases (candidates, unplanned)

- **Test foundation** — extract backpressure state machine; unit tests for
  `server.rs` command handling; coverage job in CI.
- **Refactor** — split `profile.rs` (2491L) and `server.rs` (1284L) into
  submodules, provably safe behind the differentials.
- **Hygiene** — MSRV field + CI job, tokio-tungstenite dedup (0.26 vs 0.29),
  `spawn_blocking` around `probe_video`.
- **Codec quality** (root QUALITY_PLAN.md) — chroma AQ, perceptual metrics,
  container v2 (zstd + on-disk seek index).
