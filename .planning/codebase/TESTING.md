# Testing Patterns

**Analysis Date:** 2026-08-22

## Test Framework

**Runner:**
- Built-in `cargo test` on stable toolchain; no custom test config file
- Property-based testing: `proptest = "1"` (the **only** dev-dependency, `Cargo.toml:72-74`)
- Fuzzing: `cargo-fuzz`/libFuzzer on nightly (separate `fuzz/Cargo.toml` workspace), smoke-run in CI
- Benchmarks are plain `#[test] #[ignore]` functions timed with `std::time::Instant` — no criterion

**Assertion Library:** `assert_eq!` / `assert!` / `assert_ne!` / `#[should_panic(expected = ...)]` from std. No extra assertion crates.

**Run Commands** (exact CI invocations from `.github/workflows/ci.yml`):

```bash
cargo fmt --all --check                              # job "check": formatting gate
cargo clippy --all-targets -- -D warnings            # job "check": lints as errors
cargo test                                           # unit + non-ignored integration tests
cargo test --test decode_profile_vectors -- --ignored   # Python profile codec differential
cargo test --test roundtrip_profile -- --ignored        # Rust profile round-trip + vector emission
node experiments/check_profile_vectors.js            # browser codec.js vs Rust encoder
node experiments/check_profile_aq_vectors.js
node experiments/check_profile_hpel_vectors.js
node experiments/check_profile_qpel_vectors.js
cargo test --test decode_python_vectors -- --ignored    # Python adaptive codec differential
node experiments/check_rust_vectors.js               # browser codec.js vs Rust adaptive encoder
cargo test --test e2e_server                         # real server binary over WebSocket
# benches (manual):
cargo test --release --test bench_encode -- --ignored --nocapture
cargo test --release --test bench_profile -- --ignored --nocapture
```

CI also runs `experiments/make_fuzz_corpus.sh` + `git status` drift check (`corpus-check` job), regenerates the Python vectors and byte-compares them (`vectors-check` job), validates sample evidence artifacts with sha256/ffprobe (`samples-check` job), nightly 45 s libFuzzer runs per target (`fuzz` job), and `cargo audit`.

## Test File Organization

**Location:** both co-located unit tests and a separate `tests/` integration directory.

- Inline unit tests at the bottom of each module: `#[cfg(test)] mod tests { use super::*; ... }` in `src/codec.rs`, `src/mapper.rs`, `src/profile.rs`, `src/protocol.rs`, `src/quality.rs`, `src/queue.rs`, `src/filters.rs`, `src/bin/compile.rs`
- No inline tests in `src/server.rs`, `src/video.rs`, `src/audio.rs`, `src/bin/player.rs`, `src/bin/render.rs` (covered by integration/e2e instead)

**Naming:** one harness per concern, snake_case files mirroring what they prove:
| File | Purpose |
|---|---|
| `tests/common/mod.rs` | shared server-boot helpers |
| `tests/e2e_server.rs` | real binary, WebSocket protocol + hardening guards |
| `tests/load_server.rs` | concurrent-client cap behavior |
| `tests/fuzz_malformed.rs` | proptest robustness harnesses + deterministic regressions |
| `tests/roundtrip_profile.rs` | Rust profile encode→decode + emits JS-checkable vectors (**`#[ignore]`**) |
| `tests/decode_profile_vectors.rs` | Rust decoder vs Python-encoded tag-4 vectors (**`#[ignore]`**) |
| `tests/decode_python_vectors.rs` | Rust decoder+encoder vs Python adaptive vectors (**`#[ignore]`**) |
| `tests/ascf_seek.rs` | seek-index determinism (jump == sequential decode) |
| `tests/bench_encode.rs`, `tests/bench_profile.rs` | benchmarks-as-tests (**`#[ignore]`**, release-only) |

**Ignored-test gating convention:** any test that needs generated inputs, writes files into `experiments/`, or needs release-mode speed is marked `#[test] #[ignore]` and invoked explicitly with `-- --ignored` by CI. Plain `cargo test` must stay green without ffmpeg, vectors, or long runtimes.

## Test Structure

**Suite organization:** flat `#[test]` functions inside `mod tests`; no nested modules, no setup/teardown fixtures — each test constructs its own state. Helper fns live at the top of the test module.

```rust
// src/codec.rs:403-462
#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapper::Mapper;

    fn fake_frame(seed: u8, cols: usize, rows: usize, cell: usize) -> Vec<u8> {
        let mut f = vec![0u8; cols * rows * cell];
        for (i, b) in f.iter_mut().enumerate() {
            *b = seed.wrapping_mul(31).wrapping_add(i as u8);
        }
        f
    }

    #[test]
    fn roundtrip_static_frame() {
        let cols = 40;
        let rows = 12;
        let mut enc = CodecEncoder::new(4, DEFAULT_LEVEL, 0);
        let mut dec = CodecDecoder::new(4);
        let frame = fake_frame(3, cols, rows, 4);
        for i in 0..3 {
            let msg = enc.encode(&frame, i);
            let (idx, out) = dec.decode(&msg).unwrap();
            assert_eq!(idx, i);
            assert_eq!(out, frame);
        }
    }
}
```

**Assertion patterns:**
- Frame equality is **bit-exact** `Vec<u8>` comparison (`assert_eq!(out, shown, "...")`) — never approximate for pixel data
- Float metrics use tight tolerances with a stated rationale: `.abs() < 1e-9` for exact math results, `1e-12` for thread-count-invariance (`src/quality.rs:481-521`)
- Every assertion carries a message explaining the invariant: `assert!(delta_seen, "static+blob content must actually emit DELTA frames");` (`src/codec.rs:499-502`)
- Behavioral bounds instead of magic numbers: `assert!(high > low, "more distortion must lower SSIM")`, `assert!(p > 40.0 && p.is_finite(), ...)` (`src/quality.rs`)

**Table-driven tests:** loop over literal case tuples rather than macro-generated cases:
```rust
// src/profile.rs tests — tags × AQ levels matrix
for hpel_aq in [(true, 0u8), (true, 2u8), (true, 4u8)] { ... }
// src/bin/compile.rs:986
for target in [350.0, 700.0, 1400.0] { ... }
```

## Mocking

**Framework:** none. This codebase deliberately uses **real processes, real sockets, and real files** — no mock crate exists in dependencies.

**What stands in for mocks:**
- The real `asciline-server` binary is spawned via cargo's test-binary hook: `env!("CARGO_BIN_EXE_asciline-server")` (`tests/common/mod.rs:82`)
- Test videos are produced by real ffmpeg `lavfi` sources (`tests/common/mod.rs::make_test_video`)
- WebSocket clients are real `tokio-tungstenite` connections speaking the actual wire protocol (`tests/e2e_server.rs`)
- Deterministic synthetic frames (LCG noise generators) replace recorded media fixtures so every run is reproducible

**Guideline:** when you need a dependency boundary, prefer (a) an injectable pure function or (b) spawning the real thing — do not introduce a mocking framework.

## Fixtures and Factories

**Test clips (integration/e2e):**
```rust
// tests/common/mod.rs:21-43 — generates via ffmpeg lavfi, None if ffmpeg missing
pub fn make_test_video(tag: &str) -> Option<std::path::PathBuf> {
    if !ffmpeg_available() { return None; }
    // ffmpeg -f lavfi -i testsrc2=size=320x180:rate=30:duration=1 -pix_fmt yuv420p <tmp path>
}
```
The `tag` distinguishes concurrent tests sharing `/tmp` (`asciline_e2e_{pid}_{tag}.mp4`). Tests skip gracefully when ffmpeg is absent:
```rust
let Some(video) = make_test_video("ws") else {
    eprintln!("ffmpeg not available — skipping e2e server test");
    return;
};
```
(`tests/e2e_server.rs:18-21`; same pattern in `tests/load_server.rs:58-61`)

**Synthetic frames (codec tests):** deterministic LCG-noise + moving-blob generator duplicated per harness:
- `synth_bgr(w, h, i, seed)` in `tests/ascf_seek.rs:18-46`, `tests/roundtrip_profile.rs:24-52`, and `src/profile.rs` test module
- `gradient(w, h)` and `lcg_noise(seed)` closures in `src/quality.rs:431-449`
- Scene-cut forcing uses a smooth ramp: `ramp_bgr(w, h, phase)` (`src/profile.rs:2324`)

**Committed binary fixtures (regenerated + drift-checked by CI):**
- Differential input vectors: `experiments/vectors_python.bin`, `experiments/vectors_profile_py.bin` (produced by `python3 experiments/gen_python_vectors.py` / `gen_profile_vectors.py`; byte-compared by the CI `vectors-check` job)
- Rust-emitted output vectors consumed by node checkers: `experiments/vectors_rust.bin`, `experiments/vectors_profile_*_rust.bin`
- libFuzzer seeds: `fuzz/corpus/<target>/*.bin`, regenerated by `experiments/make_fuzz_corpus.sh` (CI fails on drift)
- Sample `.ascf` evidence: `samples/*.ascf` played back through the real browser decoder via `node experiments/play_ascf.js` in CI

**Location rule:** new committed fixtures go under `experiments/` (vectors) or `fuzz/corpus/` (seeds) and must have a regeneration script + CI drift check.

## Coverage

**Requirements:** none measured or enforced. There is no tarpaulin/llvm-cov/kcov configuration and no coverage step in `.github/workflows/ci.yml`. Quality is enforced through bit-exact differentials, property/fuzz testing, and e2e checks instead of coverage numbers.

## Test Types

**Unit Tests:** inline per module; cover LUTs, rounding semantics, quant tables, RLE/delta mechanics, quality metrics, rate-control allocation. E.g. `qtables_match_python` pins exact JPEG-style table values with the arithmetic written out in comments (`src/profile.rs:2001-2012`).

**Integration Tests:** cross-module protocol behavior in `tests/` — container parsing, seek-index scanning against synthetic containers built with `write_ascf_header` + length-prefixed records (`tests/ascf_seek.rs:54-89`).

**E2E Tests:** boot the compiled server binary and speak the real protocol:
- Port selection: OS-assigned via `TcpListener::bind("127.0.0.1:0")` then reuse (`tests/common/mod.rs::free_port`)
- Readiness polling: up to 100 × 100 ms TCP connect attempts, panic with context after ~10 s (`wait_for_server`, `tests/common/mod.rs:53-64`)
- Assertions cover INIT handshake field-by-field, sequential frame indices, decoded grid sizes, static-file whitelist (404 for unknown paths), token auth 401s, connection-cap 503s, `/healthz` counters (`tests/e2e_server.rs`, `tests/load_server.rs`)
- Cleanup always runs: `child.kill().await; child.wait().await; fs::remove_file(video)` (best-effort `let _ =`)

**Load Tests:** `--max-clients` contention with N real clients; slot-freeing verified by poll-reconnect (no sleeps): retry connect 50 × 100 ms until the freed permit is reusable (`tests/load_server.rs:108-116`).

**Property Tests:** proptest strategies shaped to hit deep parser paths, not uniform randomness — `zlib_of(max_len)` wraps arbitrary bytes in valid zlib because that's what decoders inflate; the tag is constrained to `0..4` so the historically panicking RLE path is hit ~25% of the time (`tests/fuzz_malformed.rs:24-26, 82-94`). Contract: `let _ = dec.decode(&msg);` — return value ignored, only panics fail. Each proptest is paired with deterministic regression tests pinning the exact historical bugs (truncated RLE run, expansion bombs, huge-grid OOM, zlib bomb).

**Fuzz Tests:** four libFuzzer targets in `fuzz/fuzz_targets/` named `fuzz_<entrypoint>.rs`: `fuzz_parse_ascf.rs`, `fuzz_adaptive_decode.rs`, `fuzz_profile_decode.rs`, `fuzz_ascf_stream.rs`. Structure: `#![no_main]`, a comment stating which production code path it mirrors and why panics matter, then `fuzz_target!(|data: &[u8]| { ... });` with decode results discarded. `fuzz_ascf_stream.rs` duplicates the player's record loop (`play_stream`) exactly — keep it in sync with `tests/fuzz_malformed.rs`'s copy.

**Differential Tests (bit-exactness across implementations):** the signature technique here. Chain: Python `codec.py` → committed `.bin` vectors → Rust decoder must reproduce Python's plaintext byte-for-byte → Rust re-encode → node scripts verify the unchanged browser decoder `web/codec.js` reads Rust bytes. Containers are self-describing little formats documented in the test header (`RSTV`/`PRFV` layouts, `tests/decode_python_vectors.rs:1-11`, `tests/decode_profile_vectors.rs:8-9`).

**Benchmarks-as-tests:** `#[ignore]`d timing loops that print tables via `println!("{:>7.1} µs/frame ...")` and assert nothing; warmup iterations before measurement; rayon thread pools constructed explicitly to compare 1 vs N threads via `pool.install(|| ...)` (`tests/bench_encode.rs`, `tests/bench_profile.rs`).

## Common Patterns

**Async Testing:**
```rust
#[tokio::test]
async fn ws_stream_protocol() { /* free_port(); spawn_server(); wait_for_server(port).await; */ }

// every socket read is timeout-wrapped so hangs fail fast:
let first = tokio::time::timeout(Duration::from_secs(5), ws.next())
    .await
    .expect("INIT timeout")
    .unwrap()
    .unwrap();
```
Shared stream helpers take generic `impl StreamExt<Item = Result<Message, _>> + Unpin` params (`expect_init` / `expect_frame`, `tests/load_server.rs:24-54`). Reuse these for new WS assertions instead of hand-rolling matches.

**Error Testing:**
```rust
// simple: Err expected, message states the invariant
assert!(dec.decode(&msg).is_err(), "a truncated RLE run must be error, never a panic");

// strict no-panic contract: catch the unwind explicitly and distinguish outcomes
let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dec.decode(&msg)));
match r {
    Ok(Err(e)) => assert!(e.to_string().contains("out of bounds"), "..."),
    Ok(Ok(_)) => panic!("tag {tag} with aq level {bad_lv} must not decode"),
    Err(_) => panic!("tag {tag} with aq level {bad_lv} must not panic"),
}
```
(`tests/fuzz_malformed.rs:159-168`, `src/profile.rs:2280-2290`)

Constructor rejection uses the attribute form with a message fragment:
```rust
#[test]
#[should_panic(expected = "multiples of 16")]
fn rejects_non_16_grid() { let _ = ProfileEncoder::new(40, 32, 70); }
```
(`src/profile.rs:2442-2446`)

**Determinism-across-threads Testing:** run the same computation in 1-thread and N-thread rayon pools and require identical bytes — apply this pattern to any new parallelized stage:
```rust
let single = pool1.install(|| ssim(&a, &b, w, h));
let multi  = pool8.install(|| ssim(&a, &b, w, h));
assert!((single - multi).abs() < 1e-12, "parallel blur must be bit-identical to serial");
```
(`src/quality.rs:500-522`, `tests/... parallel_output_is_bit_identical_across_thread_counts` in `src/profile.rs:2390-2420`)

**Where to add new tests (prescriptive):**
- Pure logic for module X → inline `#[cfg(test)] mod tests` at the bottom of `src/X.rs`, helpers as private fns above the tests
- New server endpoint/flag behavior → new `#[tokio::test]` in `tests/e2e_server.rs` using `spawn_server(video, port, &["--your-flag"])` from `tests/common/mod.rs`
- New wire format/tag → round-trip test in the owning module + extend `tests/roundtrip_profile.rs` vector emission + a node checker under `experiments/` + a proptest strategy in `tests/fuzz_malformed.rs` + a corpus seed via `experiments/make_fuzz_corpus.sh`
- Anything needing ffmpeg/release mode/generated inputs → mark `#[ignore]` and wire the explicit command into `.github/workflows/ci.yml`

---

*Testing analysis: 2026-08-22*
