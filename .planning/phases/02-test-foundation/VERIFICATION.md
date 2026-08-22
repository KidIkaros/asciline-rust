---
phase: 02-test-foundation
verified: 2026-08-22T17:05:00Z
status: passed
score: 3/3 must-haves verified
---

# Phase 02: Test foundation — Verification Report

**Phase Goal:** The fragile inline state machine and pure helper surface are
pinned by unit tests, and CI measures coverage on every run.
**Verified:** 2026-08-22T17:05:00Z (by orchestrator after two verifier-agent
stalls; all checks re-run locally)
**Status:** passed

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | Backpressure decisions live in a named struct, unit-tested, behavior unchanged | ✓ VERIFIED | `struct Backpressure` src/server.rs:559; wiring at :1131/:1135/:1173/:1230/:1246 (`bp.reset` ×2 seek+reinit, `note_buffer`, `should_skip`, `note_frame_sent`); 8 machine tests incl. side-effect deltas; e2e 3/3 + load 1/1 green unchanged |
| 2 | Pure helpers pinned across server/player/bin-server/video | ✓ VERIFIED | server lib tests 11 ok (origin/token matrices w/ exact-value asserts + quirk docs); player 8 ok (exact minimal ANSI frame string, escape-count RLE checks, concrete grid numbers); video 9 ok total incl. 5 `ffmpeg_cmd_tests` via stable `get_args()`; bin/server 1 ok |
| 3 | CI measures coverage every run, artifacts uploaded, no gate | ✓ VERIFIED | ci.yml coverage job :292-330; `llvm-cov --workspace --lcov` :318; summary tee :319; `actions/upload-artifact@v4` :322; zero `fail-under` anywhere (only unrelated quality-gate PSNR thresholds) |

**Score:** 3/3 requirements verified

### Commands run (outcomes)

| Command | Outcome |
|---|---|
| `cargo test` | 106 passed / 0 failed |
| `cargo clippy --all-targets -- -D warnings` | clean |
| `cargo fmt --all --check` | clean |
| pyYAML parse of ci.yml | yaml-ok |
| `cargo llvm-cov --workspace --summary-only` | baseline produced (below) |

### Non-vacuity spot-check

`skips_drain_backlog_and_respect_budget` (src/server.rs tests) asserts
**deltas**, not booleans: after budget(10 fps → 3) skips it requires
`drops()==3` AND `backlog()==47` AND `should_skip()==false` at exhaustion;
`sentry_frame_restores_drop_budget_mid_streak` pins budget renewal. Flipping
any counter arithmetic in `Backpressure` fails these. The e2e/load suites
exercise the wired path end-to-end with real video.

### Coverage Baseline (measured)

```
TOTAL      58.93% lines / 60.44% regions
strongest: protocol 94.0% · quality 94.2% · profile 92.0% · codec 92.4%
mid:       filters 82% · video.rs 79.9% · mapper 70%
weakest:   bin/render.rs 0% · server.rs ~18% · queue.rs ~29% · bin/server.rs 12%
```

Matches CONCERNS.md predictions; server internals need an async harness
(future work), which is exactly what the spawned-binary caveat documents.

## Gaps Summary

None blocking. Two documented quirks were pinned rather than changed
(IPv6-origin hostname collapse; empty-hostname allow branch) — deliberate
scope discipline for a pinning phase; flagged for a future hardening pass.

---

_Verified: 2026-08-22T17:05:00Z_
_Verifier: orchestrator direct verification (verifier agent stalled twice)_
