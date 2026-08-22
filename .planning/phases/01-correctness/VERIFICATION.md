---
phase: 01-correctness
verified: 2026-08-22T15:40:00Z
status: passed
score: 8/8 must-haves verified (4/4 requirements)
re_verification: null
gaps: []
human_verification:
  - test: "Kill ffmpeg mid-stream under a live browser session (find the child PID via /healthz or ps, kill -9 it while frames are flowing)"
    expected: "Client receives one 'Error:' text frame naming the ffmpeg exit status, then the socket closes; playlist does NOT silently advance"
    why_human: "Unit tests pin the read_frame contract and the reader-thread mapping, but a real SIGKILL racing an in-flight pipe read over a live WS is timing-dependent"
  - test: "Connect two WS clients simultaneously and watch the server console"
    expected: "Second connection prints '[WARN] multiple clients connected: /audio & /scrub without ?v= ...'"
    why_human: "println output ordering/content under real concurrent connections is best confirmed visually"
---

# Phase 01-correctness Verification Report

**Phase Goal:** The streaming server never wedges or leaks client slots on media failures, never misreports decode death as EOF, and both decoders reject unknown wire tags loudly.
**Verified:** 2026-08-22T15:40:00Z
**Status:** passed
**Re-verification:** No — initial verification

## Command Evidence (all run from repo root)

| # | Command | Outcome |
|---|---------|---------|
| 1 | `cargo test` | **81 passed, 0 failed** (lib 59, compile bin 5, ascf_seek 1, e2e_server 3, fuzz_malformed 12, load_server 1); 6 ignored (artifact-gated benches/vector suites) — matches claimed ~81 |
| 2 | `cargo clippy --all-targets -- -D warnings` | Clean, exit 0 |
| 3 | `cargo fmt --all --check` | Clean, exit 0 |
| 4 | `node experiments/check_unknown_tag.js` | Exit 0 — "unknown-tag forward-compat contract holds (12 checks)" |
| 5 | `node experiments/play_ascf.js` × 4 committed samples | Exit 0 — profile/pixel/ascii/drone all decode "browser decoder clean" |

All 7 claimed commits exist in git log: `19482cb`, `4a7cc0c`, `fad2c7d`, `686639b` (plan 01) and `7198120`, `5a6239d`, `b6a2617` (plan 02). Working tree clean at `5db5745`.

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | With `--loop` and every queue entry unreadable: exactly one error message, clean close, no spin | ✓ VERIFIED | e2e `missing_video_loop_terminates` (tests/e2e_server.rs:102-146) asserts ONE Text starting `"Error: could not open"` then `Message::Close`, both inside 5 s timeouts (pre-fix: infinite repeat → timeout), passed green in full run |
| 2 | Client slot released after the failed lap | ✓ VERIFIED | Same test asserts `/healthz` returns `"in_use":0` (line 142); `_permit` is an owned `OwnedSemaphorePermit` moved into `run_stream` (src/server.rs:864), dropped on every return/break path |
| 3 | ffmpeg death mid-video → `Error:` message, never silent EOF | ✓ VERIFIED | src/video.rs:198 contract `Result<Option<Vec<u8>>>`; :203-212 `Ok(0)` → `child.wait()` → non-zero status ⇒ `bail!("ffmpeg exited with {status}")`; server reader thread maps `Err → FrameMsg::Error` (src/server.rs:771-773); `run_stream` sends `"Error: {e}"` and breaks (src/server.rs:1196-1199) |
| 4 | Clean EOF behavior unchanged | ✓ VERIFIED | `Ok(None)` returned only when `status.success()` (video.rs:208-210); reader thread `Ok(None) → FrameMsg::Eof` (server.rs:762-763); Eof arm still just breaks `'stream` for normal advance/loop restart (server.rs:1200); `read_frame_clean_eof_after_frames` pins frames→exactly-one-None on a healthy clip (video.rs:289,337) |
| 5 | Rust ProfileDecoder rejects tags outside {4,5,6,7}, naming the tag, before any parsing | ✓ VERIFIED | Whitelist at src/profile.rs:1658-1660 — after reading `msg[4]` (:1652), BEFORE `zlib_decompress` (:1661); bail text `"unsupported profile codec tag {tag} (supported: 4-7)"` |
| 6 | Browser adaptive decoder throws on ANY unknown tag (no prev-frame repeat) | ✓ VERIFIED | web/codec.js:319-325 else branch throws unconditionally; the old `if (prev) return prev` graceful-repeat is gone; comment documents the rationale |
| 7 | Browser profile decoder rejects tags outside 4-7 before inflate | ✓ VERIFIED | web/codec.js:224-225 guard immediately after `const tag=b[4]` (:220), inflate happens at :226 — after the throw |
| 8 | CI runs a checker proving both decoders reject unknown tags AND still decode known ones | ✓ VERIFIED | `.github/workflows/ci.yml:72` invokes `node experiments/check_unknown_tag.js` directly after `check_rust_vectors.js` (:71); checker includes a RAW sanity decode (check_unknown_tag.js:59-65). **Non-vacuity proven**: ran the checker unmodified against a stub codec.js reintroducing the old graceful-repeat/silent-fallback behavior in /tmp/opencode/vaccheck — exit 1 with 6 failures ("resolved instead of throwing") |

**Score:** 8/8 truths verified

### Required Artifacts

| Artifact | Expected | Status | Details |
| -------- | -------- | ------ | ------- |
| `src/server.rs` | Probe-error branch: send-result break + `had_success_this_lap`; reader-thread Error mapping; multi-client warning | ✓ VERIFIED | `had_success_this_lap` declared :893, set on success :915, checked at wrap :934-938; send failure breaks :927-929; `[LOOP] all videos failed to open — stopping.` :935; warning :843-845 |
| `src/video.rs` | `read_frame` → `Result<Option<Vec<u8>>>` distinguishing clean EOF from death | ✓ VERIFIED | Signature :198; wait-then-classify :203-212; pipe-error context :215; Drop still kills+waits :222-227 |
| `web/codec.js` | Loud unknown-tag failures in both decoders | ✓ VERIFIED | :224-225 profile guard pre-inflate; :324 unconditional adaptive throw |
| `experiments/check_unknown_tag.js` | Node differential checker for rejection behavior | ✓ VERIFIED | 116 lines; async-aware `expectThrow`; 12 checks across both decoders + sanity; exit-nonzero convention; proven to fail against old-behavior stub |
| `.github/workflows/ci.yml` | Checker wired after existing differential checkers | ✓ VERIFIED | Line 72, immediately after line 71's `check_rust_vectors.js`, same step |
| `tests/e2e_server.rs` | Regression test for missing-file `--loop` termination | ✓ VERIFIED | Lines 102-146; meaningful (would time out pre-fix per its own assertion messages) |
| `README.md` | Multi-viewer limitation note | ✓ VERIFIED | Lines 106-112 "**Multi-viewer note:**" naming `/audio`//`scrub*`, omitted-`?v=` resolution, and that the bundled client always sends `?v=` |
| `CHANGELOG.md` | Fixed entries for the three bugs | ✓ VERIFIED | [Unreleased] → Fixed: loop wedge+slot leak, ffmpeg-death-as-error, multi-viewer caveat (lines 8-33) |

### Key Link Verification

| From | To | Via | Status | Details |
| ---- | --- | --- | ------ | ------- |
| `read_frame` Ok(None)/Err | server reader thread | three-arm match | ✓ WIRED | server.rs:756-775 — `Ok(Some)→FrameMsg::Frame`, `Ok(None)→FrameMsg::Eof`, `Err→FrameMsg::Error(format!("{e:#}"))` |
| reader thread Error | client-visible message | run_stream match | ✓ WIRED | server.rs:1196-1199 sends `Message::Text("Error: …")` then `break 'stream` |
| run_stream probe-error branch | outer queue-loop stop | send-result + success flag | ✓ WIRED | server.rs:922-944 — send err ⇒ break; dead-lap wrap ⇒ println+break; success resets flag |
| ws_handler permit acquisition | runtime warning | available_permits delta | ✓ WIRED | server.rs:838-852 — warning fires when `max_clients - available_permits() > 1`, i.e. on the 2nd+ concurrent client |
| `ProfileDecoder::decode` | tag constants whitelist | range check pre-decompress | ✓ WIRED | profile.rs:1658 uses named constants `TAG_PROFILE..=TAG_PROFILE_QPEL` |
| ci.yml test job | check_unknown_tag.js | node invocation step | ✓ WIRED | ci.yml:72; runs locally exit 0 (verified above) |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
| ----------- | ----------- | ----------- | ------ | -------- |
| CORR-01 | 01-01 | One error + clean close under `--loop` w/ unreadable media; slot released; no spin | ✓ SATISFIED | Truths 1-2; e2e test green; server.rs:887-944 |
| CORR-02 | 01-01 | ffmpeg death = Error frame ≠ clean EOF; clean EOF unchanged | ✓ SATISFIED | Truths 3-4; video.rs:198-218; server.rs:756-775, 1196-1200 |
| CORR-03 | 01-01 | Limitation documented + runtime warning | ✓ SATISFIED | server.rs:843-845; README.md:106-112; CHANGELOG.md Fixed #3 |
| CORR-04 | 01-02 | Both decoders reject unknown tags loudly; CI proves it | ✓ SATISFIED | Truths 5-8; profile.rs:1658-1660; codec.js:224,324; ci.yml:72 |

No orphaned requirements: ROADMAP.md lists exactly CORR-01..04, fully claimed by the two plans' frontmatter (`requirements: [CORR-01..03]` / `[CORR-04]`).

### Test Meaningfulness Audit (not vacuous)

- **`missing_video_loop_terminates`** (tests/e2e_server.rs:102): boots the REAL server binary over a deliberately absent file with `--loop`; asserts message-count exactness (one Text, next must be Close — a second Text panics), bounds each step with 5 s timeouts whose panic messages describe the pre-fix spin, and closes the loop by asserting permit release via healthz. Pre-fix this hangs at line 126.
- **Video unit tests** pin the Ok(None)-vs-Err distinction both ways: empty file ⇒ `Err` containing "ffmpeg exited" (video.rs:262-284); real lavfi clip ⇒ frames then exactly one `Ok(None)` (video.rs:289-339).
- **Profile unit tests** assert the SPECIFIC error strings, not just `is_err`: tag 8 ⇒ contains "unsupported profile codec tag" (profile.rs:2500-2512); tag 9 on inter-frame shape ⇒ contains "unsupported profile codec tag 9", proving the whitelist precedes the keyframe-state check rather than producing the misleading deep error (profile.rs:2515-2527); adaptive tags 0-3 misrouted ⇒ rejected (profile.rs:2530-2541).
- **Checker non-vacuity experimentally demonstrated**: unmodified checker run against an old-behavior codec.js stub (graceful prev-frame repeat + silent profile fallback) exits 1 with 6 failures; against the shipped codec.js it passes 12/12.

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
| ---- | ---- | ------- | -------- | ------ |
| (none) | — | — | — | No TODO/FIXME/HACK/placeholder/unimplemented markers in any phase-touched file; no empty handlers; no ignored send results on new paths |

### Human Verification Required

1. **Mid-stream ffmpeg kill over live WS** — Test: start server on a real clip, connect a client, `kill -9` the ffmpeg child mid-playback. Expected: one `Error:` text frame naming the exit status, then close; NO silent playlist advance. Why human: races an actual SIGKILL against an in-flight pipe read; unit tests pin the contract but not live timing.
2. **Runtime [WARN] visibility** — Test: two simultaneous clients; watch server stdout. Expected: the multi-client warning prints once per qualifying connection. Why human: console output under real concurrency.

### Gaps Summary

None. All four requirements are satisfied with concrete wired implementations, regression tests that demonstrably bind to the fixed behaviors, and CI enforcement for the decoder contract. The one plan deviation recorded in 01-01-SUMMARY.md (stop-on-first-dead-lap instead of retry-once) matches the requirement text ("ONE error message… no spin") and is what the e2e test enforces.

---

_Verified: 2026-08-22T15:40:00Z_
_Verifier: Claude (gsd-verifier)_
