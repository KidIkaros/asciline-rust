---
phase: 02-test-foundation
plan: 01
subsystem: server
requirements: [TEST-01, TEST-02]
---

# Plan 02-01 Summary: Backpressure extraction + server helper tests

**Status:** COMPLETE · Commit `8320941`

## What was built
- `Backpressure` struct (src/server.rs): decision + counter arithmetic moved
  verbatim out of `run_stream` (arming on two consecutive high buffers,
  fps-scaled drop budget `(fps*0.3).round().max(1)`, seek/reinit reset).
  Frame advancement / skip-flag store / pacing stay in run_stream.
- 8 machine tests + 3 helper test fns (origin_hostname, origin_allowed
  matrix, token_ok matrix) via a new `test_state()` AppState constructor.
  Server lib tests: 11.

## Deviations / discoveries
- Two behavior quirks found BY the tests and pinned with comments rather
  than "fixed": IPv6 origins collapse to empty hostname (port split runs
  after bracket strip), and empty hostnames are allowed — together these
  are why [::1]-loopback browsers work. Changing either = behavior change,
  out of scope; flagged for a future hardening pass.
- My initial expectations assumed deny-on-empty and Some("::1"); the RED
  failures were wrong expectations, not code bugs.

## Verification
cargo test --lib server (11 ok); e2e (3) + load (1) green unchanged;
clippy -D warnings + fmt clean.
