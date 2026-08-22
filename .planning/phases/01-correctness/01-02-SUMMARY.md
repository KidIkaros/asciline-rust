---
phase: 01-correctness
plan: 02
subsystem: decoders
requirements: [CORR-04]
---

# Plan 01-02 Summary: Decoder unknown-tag forward-compat guards

**Status:** COMPLETE · Commits `7198120`, `5a6239d`, `b6a2617`

## What was built

Both decoders now refuse unknown wire tags loudly — the guard rail that must
exist before any tag-8 wire work (per ROADMAP's "every wire change = new tag"
loop):

1. **Rust** (`src/profile.rs`): whitelist `TAG_PROFILE..=TAG_PROFILE_QPEL`
   checked immediately after reading `msg[4]`, before decompression or any
   state checks. Error names the tag: `unsupported profile codec tag N
   (supported: 4-7)`. Covers keyframes, inter frames, and adaptive tags 0-3
   misrouted to this decoder.
2. **Browser** (`web/codec.js`): adaptive decoder always throws
   `Unknown ASCILINE codec tag` (the "graceful repeat last frame" fallback is
   gone); profile decoder throws `Unsupported ASCILINE profile codec tag`
   outside 4-7, checked before inflate.
3. **CI** (`experiments/check_unknown_tag.js` + ci.yml): 12-check node harness
   driving the shipped codec.js through both decoders' rejection behavior plus
   a RAW sanity decode; wired into the differential step after
   `check_rust_vectors.js`.

## Tasks completed

- [x] Task 1: Rust decoder whitelist + 3 unit tests (TDD — RED showed tag-8
      garbling into "inter frame before any keyframe")
- [x] Task 2: Browser loud failures (all 4 committed `.ascf` samples still decode clean)
- [x] Task 3: Node checker + CI wiring (exit 0, 12 checks)

## Verification

- Full suite green; proptest/fuzz harnesses unaffected (never-panic contract
  accepts `Err`) — verified via `cargo test --test fuzz_malformed`
- Encoder paths untouched: zero behavioral change for currently-produced
  wire content (tags 0-7)
- clippy `-D warnings` + fmt clean

## Notes

- The checker needed async-aware assertions (`makeProfileDecoder.decode` is
  async — sync try/catch can never see its rejections). Written with an
  expectThrow helper awaiting promises against error patterns.
