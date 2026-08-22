---
phase: 04-hygiene
verified: 2026-08-22T22:25:36Z
status: passed
score: 4/4 requirements verified
gaps: []
---

# Phase 04: Hygiene Verification Report

**Phase Goal:** The project's outward claims are enforced (MSRV), the dependency tree carries one websocket stack, no blocking subprocess runs on async workers, and the test-infra port race is dead at the source.
**Verified:** 2026-08-22T22:25:36Z
**Status:** passed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | MSRV claim is enforced, not aspirational (field + CI pin) | ✓ VERIFIED | `Cargo.toml:5` `rust-version = "1.87"` beside edition (L4); `.github/workflows/ci.yml:37-55` `msrv` job with `dtolnay/rust-toolchain@1.87.0` + `cargo check --workspace --all-targets`; ci.yml yaml-parses |
| 2 | Exactly one tungstenite version in the tree (0.29.x) | ✓ VERIFIED | `cargo tree -i tungstenite` → single `tungstenite v0.29.0` under both `asciline` (direct tokio-tungstenite) and `axum v0.8.9`; `Cargo.toml:38` `tokio-tungstenite = "0.29"` |
| 3 | ffprobe never runs synchronously on a tokio worker during playlist advance; probe-failure semantics byte-identical | ✓ VERIFIED | `src/server/mod.rs:212-216` spawn_blocking wrapper (only `probe_video(` in file is inside the closure — L214; import L38). `git diff bc892a6..HEAD -- src/server/mod.rs` shows ONLY the call-site replacement; Ok arm (`had_success_this_lap = true`) and entire Err arm are unchanged context lines → verbatim phase-01 loop fix preserved as single handler; join-error degrades to `Err(anyhow)` feeding that same arm |
| 4 | Port collision retries with a fresh port; early child death detected during readiness; all call sites migrated; assertions untouched | ✓ VERIFIED | `tests/common/mod.rs:93-108` `start_server` loops 5 attempts, fresh `free_port()` per attempt, kill+wait on lost race; `wait_ready` (L113-128) polls TCP connect AND `child.try_wait()`. All 4 call sites migrated (`tests/e2e_server.rs:22,104,151`, `tests/load_server.rs:62`); zero bare `let port = free_port()` setups remain; full tests diff shows only imports + setup lines changed, zero assertion edits |

**Score:** 4/4 truths verified

### Required Artifacts

| Artifact | Expected | Status | Details |
| -------- | -------- | ------ | ------- |
| `Cargo.toml` | rust-version = "1.87" + tokio-tungstenite = "0.29" | ✓ VERIFIED | L5 and L38 respectively |
| `.github/workflows/ci.yml` | msrv job pinned to 1.87 running workspace check | ✓ VERIFIED | L37-55: job `msrv`, action ref `@1.87.0`, Swatinem/rust-cache@v2, `cargo check --workspace --all-targets` |
| `src/server/mod.rs` | spawn_blocking around probe_video | ✓ VERIFIED | L212-216; wired into run_stream's match at L217 |
| `tests/common/mod.rs` | retrying start_server with child-exit detection | ✓ VERIFIED | L93-108 + wait_ready L113-128; free_port (L50) / spawn_server (L73) retained; wait_for_server deleted (documented deviation, see below) |
| `tests/e2e_server.rs`, `tests/load_server.rs` | migrated to start_server | ✓ VERIFIED | 4/4 call sites on retrying helper |

### Key Link Verification

| From | To | Via | Status | Details |
| ---- | --- | --- | ------ | ------- |
| `run_stream` probe | blocking pool | `tokio::task::spawn_blocking(move \|\| probe_video(...)).await` | WIRED | mod.rs:214; result normalized then matched — single Err handler |
| CI msrv job | toolchain + workspace check | `dtolnay/rust-toolchain@1.87.0` → `cargo check --workspace --all-targets` | WIRED | ci.yml:47-55; valid YAML confirmed by parse |
| test binaries | start_server | `use common::{... start_server}` + destructured `(port, mut child)` | WIRED | e2e:11/22/104/151, load:16/62; old triplet fully gone |
| asciline direct dep | axum's transitive dep | tokio-tungstenite 0.29 unifies both edges | WIRED | cargo tree shows one tungstenite node feeding both parents |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
| ----------- | ----------- | ----------- | ------ | -------- |
| HYG-01 | 04-03 | rust-version = "1.87" declared + CI msrv job on pinned toolchain | ✓ SATISFIED | Cargo.toml:5; ci.yml:37-55 |
| HYG-02 | 04-03 | Single tungstenite version in Cargo.lock | ✓ SATISFIED | cargo tree -i → 0.29.0 only; Cargo.lock slimmed (-41 lines net vs pre-phase per diffstat) |
| HYG-03 | 04-01 | probe_video off async workers via spawn_blocking | ✓ SATISFIED | mod.rs:212-216; Err-arm verbatim vs bc892a6 |
| HYG-04 | 04-02 | Retrying server-start kills free_port TOCTOU flake | ✓ SATISFIED | common/mod.rs:93-128; 4/4 sites migrated; 3× stability soak green |

No orphaned requirements: ROADMAP.md lists exactly HYG-01..04 for this phase; all four claimed across plans.

### Commands + Outcomes

| Command | Expected | Outcome |
| ------- | -------- | ------- |
| `cargo test` | 106 passed / 0 failed | ✓ 106 passed, 0 failed (16 suites) |
| `cargo clippy --all-targets -- -D warnings` | clean | ✓ exit 0, no warnings |
| `cargo fmt --all --check` | clean | ✓ OK |
| `cargo tree -i tungstenite` | single 0.29.x under asciline + axum | ✓ exactly `tungstenite v0.29.0`, both parents |
| `grep rust-version Cargo.toml` | field present | ✓ line 5 |
| ci.yml YAML parse | parses | ✓ yaml-ok |
| 3× `cargo test --test e2e_server --test load_server` | no FAILED | ✓ RUN-1 ok, RUN-2 ok, RUN-3 ok |
| `git diff 00abdb1..HEAD -- src/bin/` | empty | ✓ 0 lines — bins untouched this phase |

### Anti-Patterns Found

None. TODO/FIXME/HACK/placeholder scan across all five modified files clean (single ci.yml hit is prose in a comment: "documented rather than hacked around" — not a marker). No stub returns, no console-only handlers introduced.

### Documented Deviations (accepted)

- **wait_for_server deleted instead of retained** (plan 04-02 said keep it): zero remaining callers post-migration and `clippy -D warnings` forbids dead code in test crates. Matches the verifier spec ("wait_for_server removed"). Not a gap.
- **Plan 04-01 shape**: summary notes first edit attempt mangled the match; final code uses normalize-then-match (`unwrap_or_else` before the single `match`), which satisfies "single Err handler, verbatim body" exactly.

## Human Verification Recommended

### 1. First GitHub Actions run of the msrv job

**Test:** Push and watch the `msrv` job complete on ubuntu-latest.
**Expected:** dtolnay/rust-toolchain installs 1.87.0 and `cargo check --workspace --all-targets` exits 0.
**Why human:** Local toolchain is rustc 1.97.1, so actual compilation *on* 1.87 cannot be proven locally — only the enforcement wiring was verifiable here.

### 2. Retry path under an induced bind collision

**Test:** Occupy a port between `free_port()` and server bind (or force repeated collisions) and observe `start_server`.
**Expected:** eprintln "port N lost the race", fresh port next attempt, test still passes.
**Why human:** The race is rare (~1/7 historically); the 3× soak exercised the happy path but not deterministically the retry branch.

---

_Verified: 2026-08-22T22:25:36Z_
_Verifier: Claude (gsd-verifier)_
