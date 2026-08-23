---
phase: 05-chroma-aq
plan: 02
subsystem: browser/lockstep
requirements: [CAQ-02]
---

# Plan 05-02 Summary: browser tag-8 decode + differential proof

**Status:** COMPLETE · Commit `c1c01b0`

## Result
codec.js accepts tag 8 (whitelist, header byte, mc=2, chroma planes at
levels=2 through the already-generic _pDecodePlane). 95-frame tag-8 vector
bin decodes BIT-EXACT in the shipped browser decoder via the new
check_profile_chroma_vectors.js (CI-wired). Unknown-tag pin moved to 9 with
a positive whitelist case (13 checks). Fuzz corpus gained 90 deterministic
caq_* seeds; regeneration idempotent.

## Deviations / catches
- Forgot to export TAG_PROFILE_CAQ from the UMD — checker caught it.
- Corpus filename collision clobbered tag-4 seeds on first regen — fixed
  with caq_ prefix; idempotency re-verified.
