---
phase: 02-test-foundation
plan: 03
subsystem: ci
requirements: [TEST-03]
---

# Plan 02-03 Summary: CI coverage job

**Status:** COMPLETE · Commit `3711b9b`

## What was built
`coverage` job in ci.yml: llvm-tools-preview component, cargo-llvm-cov
(--locked with fallback), lcov.info + summary uploaded as artifacts,
terminal table printed to the log. Measure-first: no fail-under gate.
Spawned-binary undercount documented honestly in-job; local repro commands
included as comments.

## Baseline (measured locally, llvm-cov already present)
TOTAL 58.92% lines / 60.42% regions across 14 files.
Weakest: server.rs 17.9% (async fn bodies need a harness — Phase 03
candidate), queue.rs 28.7%, bin/render.rs 0%.
Strongest: protocol 94%, quality 94.3%, codec 92.4%, profile 92%.

## Verification
yaml parses (pyYAML check); full suite under it: 106 passed / 0 failed.
