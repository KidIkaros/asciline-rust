---
phase: 05-chroma-aq
plan: 01
subsystem: codec
requirements: [CAQ-01]
---

# Plan 05-01 Summary: Rust tag-8 chroma AQ

**Status:** COMPLETE · Commit `2f05444`

## Result
TAG_PROFILE_CAQ=8 in codec.rs (documented wire contract); encoder emits
per-chroma-plane 2-level maps under `--caq 2` (classifier = plane's own
variance vs median, reusing aq_indices verbatim); decoder needed only
whitelist/header/mc/per-plane-levels edits — dec_plane's generic aq machinery
was already symmetric. compile.rs validates: level must be 2, requires qpel.

## Proof
- ESCAPE-EXACT: cmp-identical .ascf vs pre-change worktree build on BBB AND
  drone at QF=70 cols=240
- 109/0 tests incl. 3 new: tag-8 roundtrip pixel-exact + dispatch off/on,
  size-changing maps, truncated-chroma-map clean Err
- unknown-tag pin moved 8->9 in the Rust suite

## Deviations
- Reused aq_indices() directly instead of adding chroma_aq_indices() — the
  luma classifier is already per-plane generic (takes plane+w+h).
- Validation-order bug found by first live run (--caq rejected although qpel
  default): check ran before pe.qpel assignment; reordered.
