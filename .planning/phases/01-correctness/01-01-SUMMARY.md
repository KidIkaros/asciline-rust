---
phase: 01-correctness
plan: 01
subsystem: server-streaming
requirements: [CORR-01, CORR-02, CORR-03]
---

# Plan 01-01 Summary: Server stream-loop robustness

**Status:** COMPLETE · Commits `19482cb`, `4a7cc0c`, `fad2c7d`, `686639b`

## What was built

Three correctness fixes to the live-streaming core, each regression-tested:

1. **Probe-error infinite loop + permit leak (CORR-01)** — `run_stream` now
   tracks `had_success_this_lap`; a `--loop` lap where *nothing* opened stops
   after one error per entry (`[LOOP] all videos failed to open`), laps that
   played keep looping, and a failed socket send breaks immediately. The
   leaked `--max-clients` permit is gone because every new exit path returns.
2. **ffmpeg death ≠ EOF (CORR-02)** — `FrameReader::read_frame` returns
   `Result<Option<Vec<u8>>>`: `Ok(None)` only after a zero child exit status;
   non-zero exits / pipe errors become `Err`. Server maps `Err → FrameMsg::Error`
   (existing client-facing path), player returns the error, compile aborts
   instead of truncating the `.ascf`.
3. **Multi-viewer caveat (CORR-03)** — `[WARN]` in `ws_handler` when >1 client
   connects; README multi-viewer note; CHANGELOG entries for all three fixes.

## Tasks completed

- [x] Task 1: Fix probe-error infinite loop + permit leak (TDD — RED test hung pre-fix)
- [x] Task 2: Distinguish ffmpeg death from clean EOF (4 unit tests pin the contract)
- [x] Task 3: Multi-client warning + docs

## Deviations from the plan

- **Retry-once → stop-on-first-dead-lap**: the plan's task action said retry a
  dead lap once; its own behavior spec ("exactly ONE error message") and the
  TDD test contradicted that. Implemented stop-on-first-dead-lap (spec wins).
  Mixed queues ([good, bad]) still loop correctly via the success flag.
- **Clippy fixup commit (`fad2c7d`)**: my first compile.rs rewrite treated clean
  end-of-clip as an error and left `out.flush()` unreachable — caught by
  `-D warnings` after the commit slipped through a pipe-masked gate (tail ate
  clippy's exit code). Fixed forward; subsequent gates run with `pipefail`.
- **Test clip duration 1s → 3s** (`tests/common/mod.rs`): full-suite parallel
  load made original clients' 1 s clips expire mid-test, releasing slots and
  flaking `concurrent_clients_respect_the_cap`'s healthz assertion. Root-caused
  via stash-differential + instrumented replica; not a logic regression.

## Verification

- Full suite: 81 passed / 0 failed (under parallel load)
- `cargo clippy --all-targets -- -D warnings` clean, `cargo fmt --check` clean
- New e2e `missing_video_loop_terminates`: one error → Close → `in_use:0`
