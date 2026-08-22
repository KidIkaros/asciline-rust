---
phase: 04-hygiene
plan: 01
subsystem: server
requirements: [HYG-03]
---

# Plan 04-01 Summary: probe_video off async workers

**Status:** COMPLETE · Commit `00abdb1`

## Result
run_stream's ffprobe call now runs via tokio::task::spawn_blocking. A
panicking probe task degrades to Err(anyhow) so the existing failure arm
(phase-01 loop-fix semantics) stays the single handler — body verbatim.

## Execution note
First edit attempt produced a mangled match (tried to share the Err-arm
inline); caught immediately by cargo fmt parse failure and rewritten as
normalize-then-match. No bad state reached git.

## Verification
106/0 full suite (e2e/load exercise the path on every connection);
clippy -D warnings + fmt clean; grep confirms no bare probe_video( call
remains in run_stream.
