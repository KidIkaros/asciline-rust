---
phase: 04-hygiene
plan: 02
subsystem: test-infra
requirements: [HYG-04]
---

# Plan 04-02 Summary: retrying server start

**Status:** COMPLETE · Commit `55bee0d`

## Result
tests/common::start_server(video, extra) -> (port, child): fresh free_port
per attempt, wait_ready() polls TCP while try_wait()-ing the child — early
exit = lost bind race = immediate retry instead of a 10s timeout against a
corpse. Four call sites migrated (e2e x3, load x1); assertions untouched;
5x consecutive soak green.

## Deviation
wait_for_server deleted rather than kept: zero remaining callers after
migration and clippy -D warnings forbids dead code in test crates.
free_port/spawn_server retained (used by start_server internally).
