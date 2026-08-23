---
phase: 05-chroma-aq
verified: 2026-08-23T00:44:12Z
status: passed
score: 11/11
re_verification: null
human_verification:
  - test: "Open samples/evidence/chroma_caq_ab.gif in a viewer and confirm the colour improvement of tag 8 vs tag 7 is visible (less chroma wash-out)."
    expected: "Side-by-side shows visibly richer colour on the --caq arm without obvious blocking."
    why_human: "Perceptual quality judgement cannot be verified programmatically."
  - test: "Serve a tag-8 .ascf via the server and play it in a real browser (not the node checker)."
    expected: "Playback renders with correct colours; no console errors from web/codec.js."
    why_human: "The node differential proves decode logic bit-exactness, not DOM/canvas playback integration."
gaps: []
---

# Phase 05: Chroma AQ (tag 8) Verification Report

**Phase Goal:** Close the color gap (PSNR-RGB ~33 vs PSNR-Y ~39.5 dB) with per-chroma-plane 2-level adaptive quantization behind new wire tag 8 — opt-in `--caq 2`, byte-exact escape, full browser lockstep, honest measured verdict adopted as opt-in.
**Verified:** 2026-08-23T00:44:12Z
**Status:** PASSED — all claims independently reproduced
**Re-verification:** No — initial verification

## Commands & Outcomes

| # | Command | Expected | Actual | Status |
|---|---------|----------|--------|--------|
| 1 | `cargo test` | 109 passed / 0 failed | 109 passed / 0 failed (78+5+8+1+1+3+12+1 across suites) | ✓ |
| 2a | `cargo clippy --all-targets -- -D warnings` | clean | clean, exit 0 | ✓ |
| 2b | `cargo fmt --all --check` | clean | clean | ✓ |
| 3 | `cargo test --test roundtrip_profile -- --ignored && node experiments/check_profile_chroma_vectors.js` | bins written; 95 frames bit-exact | test ok; "OK: codec.js decoded 95 Rust quarter-pel-encoded frames across 3 cases, all bit-exact" | ✓ |
| 4 | `node experiments/check_unknown_tag.js` | 13 checks incl. tag-9 rejection + tag-8 whitelist pass | 13 OK lines; "profile: unknown tag 9 rejected before parsing"; "profile: tag 8 passes the whitelist guard" | ✓ |
| 5 | Worktree escape reproduction (see below) | cmp byte-identical | `BYTE_EXACT_ESCAPE_CONFIRMED`, both 472,221 B | ✓ |
| 6 | Tag-byte inspection, off vs `--caq 2` | first record tag == 7 / == 8 | no-caq: all 240 records tag 7; caq: all 240 records tag 8 | ✓ |
| 7 | Router grep + evidence GIF | TAG_PROFILE_CAQ routed in both binaries; GIF <10MB | render.rs:25,203 · player.rs:23,396 · gif 644,225 B | ✓ |
| 8 | Doc greps | README/QUALITY_PLAN §3b/CHANGELOG/root ROADMAP synced | all present with claimed numbers | ✓ |
| 9 | Fuzz seeds + idempotency | 90 caq_* seeds, byte[4]==8; regen idempotent | 90 seeds, all byte[4]=8; two regen runs → `git status --porcelain fuzz/corpus` empty | ✓ |
| 10 | Measurement artifact | four runs, sizes 472221/501355/467210/487527 | exact match, all four sections present | ✓ |

## Step 5 Detail — Byte-Exact Escape Independently Reproduced

The central safety claim was **re-proven from scratch**, not taken from summaries:

1. Parent of `2f05444` confirmed as `5d1f76a` (`git log --format="%H %P"`).
2. `git worktree add /tmp/v05 5d1f76a`; release build of pre-change code (38.7s fresh build).
3. Both sides compiled BBB pinned clip: `--profile --qf 70 --cols 240`.
   - Pre-change quality output identical to current-side (PSNR-Y 39.52 / SSIM-Y 0.9816 / RGB 32.96).
4. `cmp pre_change.ascf.ascf current_nocaq.ascf.ascf` → **identical**, both exactly **472,221 bytes**.
5. Worktree removed afterwards (`git worktree list` back to 1).

Note on framing: actual record layout is `[4B len][4B frame_idx][1B tag][zlib...]`, i.e. tag at `record_start+8` (abs offset 26 for record 0), not offset+5 as hinted in the task brief. Empirically confirmed against hexdump + `AscfSeekIndex::scan` (src/protocol.rs:71-105) and used for all tag parsing.

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | TAG_PROFILE_CAQ=8 exists; encoder emits it only under `--caq`; off = byte-identical to tag-7 streams | ✓ VERIFIED | src/codec.rs:61 (`pub const TAG_PROFILE_CAQ: u8 = 8`); src/profile/encoder.rs:444-451 (`if self.caq { TAG_PROFILE_CAQ } else if self.qpel …`); cmp reproduction above |
| 2 | Decoder parses tag-8 keyframes + one packed 2-level map per CHROMA plane, dequantizes with scaled table | ✓ VERIFIED | src/profile/decoder.rs:122 (whitelist), :162/:187/:221 (tag dispatch), :235 (`else if tag == TAG_PROFILE_CAQ { 2 }` per-plane levels); proven end-to-end by 95-frame Rust→JS bit-exact differential |
| 3 | Luma behavior under tag 8 = exactly tag-7 luma | ✓ VERIFIED | Shared dec_plane path (decoder.rs:218-227 luma gets frame aq_levels); measured PSNR-Y/SSIM-Y identical to reported precision between arms (39.52 dB / 0.9816 both arms, profile_chroma_quality.txt) |
| 4 | Old-decoder guard still bails for tags > 8 | ✓ VERIFIED | decoder.rs:122-123 `!(TAG_PROFILE..=TAG_PROFILE_CAQ).contains(&tag)` → bail "unsupported profile codec tag {tag} (supported: 4-8)"; JS pin moved to tag 9 (check_unknown_tag.js) |
| 5 | Browser codec.js decodes tag-8 bit-exactly vs Rust; checker CI-wired | ✓ VERIFIED | web/codec.js:30,226,233,243,335 (tag-8 whitelist/header/mc/chroma-at-levels-2/UMD export); "95 frames … all bit-exact" locally; .github/workflows/ci.yml:85-92 runs bins then checker |
| 6 | Unknown-tag rejection pin at tag 9; fuzz corpus has deterministic caq_* seeds, regen idempotent | ✓ VERIFIED | check_unknown_tag.js 13 checks pass; fuzz/corpus/fuzz_profile_decode/caq_0000.bin…0089 = 90 seeds, all byte[4]=8; double regen → porcelain empty; CI drift guard ci.yml:192-194 |
| 7 | Measurement matrix recorded; verdict ADOPT-OPT-IN documented everywhere | ✓ VERIFIED | samples/profile_chroma_quality.txt (4 runs, exact sizes); QUALITY_PLAN.md:128-149 §3b full table; README.md:195,220; CHANGELOG.md Added:20-26 / Fixed:28-33; root ROADMAP.md:80 "Chroma AQ: ✅ done as tag 8" |
| 8 | NO default changed: `--profile` without `--caq` still emits tag 7 | ✓ VERIFIED | Byte-inspection: all 240 records tag 7 without flag AND byte-identical file to pre-change build (truth 1) |
| 9 | Evidence GIF exists under 10MB | ✓ VERIFIED | samples/evidence/chroma_caq_ab.gif = 644,225 B (+ .mp4 1,549,205 B), committed in 8b1d04a |

**Score:** 9/9 phase truths verified (+ 2 sub-truths folded into #5/#6 → 11/11 must-haves)

### Required Artifacts

| Artifact | Expected | Status | Details |
| -------- | -------- | ------ | ------- |
| `src/codec.rs:61` | TAG_PROFILE_CAQ = 8 constant | ✓ VERIFIED | exported alongside sibling tags |
| `src/profile/encoder.rs` | tag-8 emission gated on caq flag | ✓ VERIFIED | :444-451 priority chain, caq first |
| `src/profile/decoder.rs` | tag-8 parse path incl. chroma maps | ✓ VERIFIED | :122/:162/:187/:221/:235 |
| `src/bin/compile.rs` | `--caq <level>` flag wiring/validation | ✓ VERIFIED | :302-309 (only level 2; requires qpel) |
| `src/bin/render.rs` / `src/bin/player.rs` | tag-8 routing into ProfileDecoder | ✓ VERIFIED | matches! dispatch at :203 / :396 (bonus fix confirmed) |
| `web/codec.js` | tag-8 decode mirroring Rust layout | ✓ VERIFIED | bit-exact vs Rust on 95 frames |
| `experiments/check_unknown_tag.js` | rejection pin at 9 + positive tag-8 case | ✓ VERIFIED | 13 checks green |
| `experiments/check_profile_chroma_vectors.js` | Rust→JS differential | ✓ VERIFIED | run manually + wired in CI (:89) |
| `experiments/make_fuzz_corpus.sh` | deterministic caq seeds, idempotent | ✓ VERIFIED | 90 seeds; regen twice → no drift |
| `.github/workflows/ci.yml` | checker + corpus drift guard | ✓ VERIFIED | :89, :92, :192-194 |
| `samples/profile_chroma_quality.txt` | 4-run measurement matrix | ✓ VERIFIED | sizes match docs exactly |
| `samples/evidence/chroma_caq_ab.gif` | A/B evidence < 10MB | ✓ VERIFIED | 644,225 B |
| `README.md` / `QUALITY_PLAN.md` / `CHANGELOG.md` / root `ROADMAP.md` | doc sync | ✓ VERIFIED | see Requirements Coverage |

### Key Link Verification

| From | To | Via | Status | Details |
| ---- | --- | --- | ------ | ------- |
| compile.rs | ProfileEncoder.caq | CLI arg parse :302-309 | WIRED | validation order fixed (requires qpel) |
| encoder.rs caq=true | TAG_PROFILE_CAQ emission | tag chain :445 | WIRED | empirically: all 240 records tag 8 under flag |
| decoder.rs whitelist | chroma map parse/dequant | :221,:235 per-plane levels=2 | WIRED | roundtrip tests + JS differential prove symmetry |
| ci.yml | check_profile_chroma_vectors.js | step after `roundtrip_profile --ignored` bin generation :85-89 | WIRED | correct ordering |
| render/player.rs msg[4] | ProfileDecoder | matches! incl. TAG_PROFILE_CAQ | WIRED | terminal playback of tag-8 files restored |
| make_chroma_ab.sh | real binaries + GIF artifact | committed gif verified instead of regeneration (per task allowance) | WIRED | 644 KB gif + 1.5 MB mp4 exist; script present |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
| ----------- | ----------- | ----------- | ------ | -------- |
| CAQ-01 | 05-01 | Tag 8 exists; emits only under --caq; off byte-exact; decoder parses chroma maps; whitelist clean; >8 bails | ✓ SATISFIED | Truths 1-4; independent cmp reproduction; decoder.rs:122 |
| CAQ-02 | 05-02 | codec.js tag-8 bit-exact; differential in CI; unknown-tag pin → 9; deterministic caq fuzz seeds, idempotent regen | ✓ SATISFIED | Truths 5-6; 13-check runner; 90 seeds byte[4]=8; ci.yml wiring |
| CAQ-03 | 05-03 | Measured verdict on pinned clips recorded honestly; docs synced; no default change; evidence GIF < 10MB | ✓ SATISFIED | Truths 7-9; note on verdict framing below |

Orphaned requirements: none — ROADMAP maps exactly CAQ-01/02/03 to this phase and all three were claimed by plans.

### Verdict Honesty Note

The plan's literal accept criteria included `size <= +1.5%`; measured same-QF size cost is +6.2% (BBB) / +4.4% (drone) — **the raw size criterion fails and the docs say so plainly** (QUALITY_PLAN §3b, CHANGELOG, profile_chroma_quality.txt). Adoption as opt-in rests on the documented equal-quality reframing (tag-7 needs ~QF76 / ~+10% size to match tag-8@QF70's colour → ~4-6% more bit-efficient), consistent with project precedent from luma AQ, and flips no default. This matches the phase goal ("honest measured verdict adopted as opt-in") — recorded as accurate, not fudged.

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
| ---- | ---- | ------- | -------- | ------ |
| (none) | — | TODO/FIXME/placeholder/stub/empty-impl scan across all 11 phase-touched source/experiment files | — | Clean |

### Human Verification Required

### 1. Visual A/B quality
**Test:** View `samples/evidence/chroma_caq_ab.gif` side-by-side.
**Expected:** Visible colour improvement on the `--caq 2` arm, no new blocking.
**Why human:** Perceptual judgement is not programmatically verifiable.

### 2. Real-browser playback
**Test:** Serve and play a tag-8 `.ascf` in an actual browser tab.
**Expected:** Correct-colour playback, no codec.js console errors.
**Why human:** The node differential proves decode logic; DOM/canvas playback integration is outside its reach.

### Gaps Summary

None. All three requirements satisfied with independently reproduced evidence:

- The byte-exact escape claim was re-proven from a fresh worktree build of the parent commit (cmp identical, 472,221 B) rather than trusted from the summary.
- The default-path safety was verified at the byte level (all 240 records tag 7 without the flag; all 240 tag 8 with it).
- Every number in the doc chain (README ↔ QUALITY_PLAN §3b ↔ CHANGELOG ↔ profile_chroma_quality.txt) is mutually consistent and cross-validated by this session's own reproduction (baseline size and PSNR lines matched character-for-character).
- One documentation nuance, not a gap: the "ROADMAP item marked done" lives in **root `ROADMAP.md`:80** (the quality roadmap, matching the summary's wording "root ROADMAP item"); `.planning/ROADMAP.md`'s phase-05 section carries no `[x]` plan checklist unlike phases 02–04. Cosmetic inconsistency in planning metadata only.

---

_Verified: 2026-08-23T00:44:12Z_
_Verifier: Claude (gsd-verifier)_
