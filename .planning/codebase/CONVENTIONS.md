# Coding Conventions

**Analysis Date:** 2026-08-22

## Naming Patterns

**Files:**
- snake_case module files, one concern per module: `src/mapper.rs`, `src/codec.rs`, `src/profile.rs`, `src/protocol.rs`, `src/quality.rs`, `src/queue.rs`, `src/filters.rs`, `src/video.rs`, `src/audio.rs`, `src/server.rs`
- Binaries named `asciline-<role>` mapping to `src/bin/<role>.rs`: `src/bin/server.rs`, `src/bin/player.rs`, `src/bin/render.rs`, `src/bin/compile.rs` (declared in `Cargo.toml` `[[bin]]` sections)

**Types:**
- PascalCase nouns that name the domain concept: `Mapper`, `Palette`, `CodecEncoder`, `CodecDecoder`, `ProfileEncoder`, `ProfileDecoder`, `AscfSeekIndex`, `AscfHeader`, `QueueEntry`, `QualityStats` (`src/lib.rs` re-exports)
- Wire-format structs drop the "message"/"record" suffix noise: `AscfHeader` not `AscfHeaderStruct`

**Functions:**
- snake_case, verb-first for actions: `map_ascii`, `gray_plane`, `zlib_compress`, `zlib_decompress`, `calc_auto_dimensions`, `load_playlist`, `resolve_cols_rows`, `parse_ascf_header`, `write_ascf_header`
- Noun-named pure lookups/builders: `compiler_lut`, `qtables`, `build_gray_lut`, `py_float`
- Test functions read as behavior sentences in snake_case: `rle_truncated_run_is_error_not_panic`, `malformed_aq_level_bails_not_panics`, `parallel_output_is_bit_identical_across_thread_counts`, `tolerance_keeps_char_plane_exact` (`src/codec.rs`, `src/profile.rs` tests)

**Constants:**
- SCREAMING_SNAKE_CASE, public ones live next to their consumers: `MAX_DECOMPRESSED`, `KEYFRAME_INTERVAL`, `TAG_RAW..TAG_PROFILE_QPEL`, `DEFAULT_LEVEL` (`src/codec.rs`), `MAX_GRID_COLS`/`MAX_GRID_ROWS` (`src/protocol.rs`), `SCENE_CUT_MAD`, `DEFAULT_R_SEARCH` (`src/profile.rs`), `ASCF_MAGIC_V2`/`ASCF_MAGIC_LEGACY` (`src/protocol.rs`)
- Private tunables get short names plus a `///` doc explaining the value's provenance: `const KEY: u32 = 48;`, `const RDO_K: usize = 8;`, `const HPEL_REFINE: i32 = 1;` (`src/profile.rs`)

**Variables:**
- Short single letters acceptable inside tight numeric kernels (`s`, `s2`, `v`, `qb`, `qm`) — see `src/profile.rs` `block_var`/`scale_qm`
- Descriptive names elsewhere; closures capturing generators named after what they produce (`let mut next = move || ...` in `tests/ascf_seek.rs`)

## Code Style

**Formatting:**
- Tool: rustfmt, **default configuration** (no `rustfmt.toml` / `.rustfmt.toml` exists)
- Enforced by CI: `cargo fmt --all --check` (`.github/workflows/ci.yml`, job `check`)
- Write new code so this passes without flags; do not add rustfmt config

**Linting:**
- Tool: clippy with warnings as errors, all targets: `cargo clippy --all-targets -- -D warnings` (`.github/workflows/ci.yml`)
- Targeted `allow`s only, each with a justifying comment directly above:
  - Crate-level in `src/profile.rs`: `#![allow(clippy::needless_range_loop, clippy::explicit_counter_loop)]` preceded by "Index loops over the 8×8 blocks/coefficients are the clearest expression of this linear algebra; silence the iterator rewrites they'd otherwise trigger."
  - Item-level in `src/protocol.rs`: `#[allow(clippy::too_many_arguments)]` on `init_message` (the 9 fields mirror the Python wire format exactly)
- Never blanket-disable lints; scope allows to the smallest item possible

**Integer math conventions (critical for this codec):**
- Fixed-point everywhere on the wire path; floats never cross the wire:
  - Rec.601 luma: `((77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8) as u8` (`src/mapper.rs::gray`)
  - Quant scaling: `((qm[i] * num + 2) / 4).max(1)` with a doc proving `div_euclid` vs JS `Math.floor` agree given the input ranges (`src/profile.rs::scale_qm`)
  - Half/quarter-pel interpolation: bilinear `(A+B+1)>>1`, `(A+B+C+D+2)>>2`, H.264 6-tap `(A-5B+20C+20D-5E+F+16)>>5` (`src/profile.rs` module docs)
- Where Python semantics matter, port them explicitly and test them: `np_round` implements numpy's banker's rounding (`src/profile.rs`, pinned by test `np_round_is_bankers`)
- Bit packing is MSB-first with the shift formula spelled out in a comment (`src/profile.rs::pack_aq_map`: `let shift = 8 - bits as usize - (bit & 7);`)
- Byte order: big-endian on the wire (`to_be_bytes`/`from_be_bytes` throughout `src/protocol.rs`); little-endian only where the original codec used it (u16 RLE counts, i16 coefficients — `src/codec.rs`)
- Size contracts on hot paths asserted with `debug_assert_eq!` (`src/mapper.rs::map_ascii_with_gray`)

## Import Organization

**Order:**
1. `std` imports (`use std::io::{Read, Write};`)
2. Blank line
3. External crates, roughly dependency-importance order (`anyhow`, `serde`, `rayon`, ...)
4. Blank line
5. Crate-local (`use crate::protocol::{...};`) — in tests: `use super::*;` first

Real example (`src/queue.rs:3-9`):
```rust
use std::fs;
use std::path::Path;

use anyhow::{bail, Result};
use serde::Deserialize;

use crate::protocol::{calc_auto_dimensions, MAX_GRID_COLS, MAX_GRID_ROWS};
```

Test-module example (`src/mapper.rs:208-210`):
```rust
#[cfg(test)]
mod tests {
    use super::*;
```

**Path Aliases:**
- No aliases configured; absolute crate paths (`crate::codec::KEYFRAME_INTERVAL`) used inline when needed inside functions (`src/protocol.rs:259`)
- `lib.rs` re-exports the primary API so binaries/tests import from the crate root: `pub use codec::{CodecDecoder, CodecEncoder};`, `pub use video::{probe_video, FrameReader, VideoInfo};` (`src/lib.rs:26-29`)

## Error Handling

**Framework:** `anyhow` exclusively. There are **no custom error enums** anywhere — library functions return `anyhow::Result<T>`.

**Patterns:**
- Validate-and-bail with context-rich messages, prefixed by subsystem and including the offending values:
```rust
// src/protocol.rs:83
bail!("ascf seek scan: bad record length {len} at offset {offset}");
```
```rust
// src/queue.rs:92
fs::read_to_string(path)
    .map_err(|e| anyhow::anyhow!("cannot read playlist {path:?}: {e}"))?;
```
- Wrap fallible subprocess calls with `.context()` / `.with_context()`:
```rust
// src/video.rs:56-58
let out = cmd
    .output()
    .with_context(|| format!("failed to run ffprobe on {src:?}"))?;
```
- **Decoder contract: no input may panic.** Untrusted bytes produce `Err`, never unwinds — stated verbatim in `tests/fuzz_malformed.rs` ("no input may panic a decoder (unwinds are a crash; `Err` is fine)") and enforced by proptest + libFuzzer targets
- Cap-before-allocate on every untrusted length: `MAX_DECOMPRESSED` (`src/codec.rs:75`), `MAX_GRID_PIXELS` (`src/profile.rs:210`), `MAX_GRID_COLS/ROWS` (`src/protocol.rs:123-124`)

**unwrap/expect policy:**
- Allowed when an invariant is locally guaranteed or the operation is infallible: `.expect("zlib write")` writing into a `Vec` (`src/codec.rs:67`), `self.prev.as_ref().expect("prev set")` after a forced keyframe (`src/codec.rs:159`)
- Forbidden on any path that parses untrusted data — those return `Result` (see `CodecDecoder::decode`, `ProfileDecoder::decode`)
- `unwrap_or(default)` for tolerant ffprobe JSON extraction (`src/video.rs:73-79`)

## Logging

**Framework:** `tracing` + `tracing-subscriber` with env-filter, initialized once in `src/bin/server.rs:118-120`:
```rust
tracing_subscriber::fmt()
    .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
    .init();
```
Filter comes from `RUST_LOG`. Use `tracing` only for lifecycle/error events; there are currently four call sites total:
- `tracing::info!(addr = %listener.local_addr()?, "asciline-server listening");` (`src/bin/server.rs:309`)
- `tracing::info!("shutdown signal received — draining connections");` (`src/bin/server.rs:323`)
- `tracing::error!(%e, "failed to install SIGINT handler");` (`src/bin/server.rs:321`)
- `tracing::warn!("ws connection limit reached (--max-clients)");` (`src/server.rs:832`)

**Human-facing console output:** plain `println!`/`eprintln!` with bracketed uppercase tags, not tracing: `[PLAYLIST]`, `[FOLDER]`, `[LOOP]`, `[DONE]` (`src/server.rs:1268`, `src/bin/server.rs:165`), `[Compiler]`, `[Audio]`, `[Quality]`, `[Rate control]` (`src/bin/compile.rs`), `[Seek]` (`src/bin/player.rs:262`). Follow this split: structured events → tracing; user-visible progress → tagged println.

## Comments

**When to Comment:**
- Module header (`//!`) explains purpose, provenance (which Python/JS artifact it mirrors), and design rationale — every module does this. Example header style (`src/codec.rs:1-18`):
```rust
//! Adaptive per-frame codec — a faithful Rust port of `codec.py` / `codec.js`.
//!
//! Wire format per frame message:
//! ```text
//! [4 bytes: frame_index, big-endian u32][1 byte: tag][payload]
//! tag 0 RAW      payload = framebuffer bytes
//! ...
//! ```
```
- Doc comments cite **measurements and trade-offs**, not just what the code does:
  - `Cargo.toml:39-44` (flate2 backend choice justified by a ~23% size measurement from `experiments/compare_zlib_backends.sh`)
  - `src/profile.rs:81-85` ("Measured on Big Buck Bunny + drone at QF=70: these tables gave the best quality-per-byte...")
- Security/correctness constraints get explicit rationale: why `MAX_DECOMPRESSED` stops decompression bombs (`src/codec.rs:71-75`), why grid dims are clamped (`src/queue.rs:58-60`)
- Bug history recorded at fix sites: "Fuzz-found: a tag-6 keyframe with aq_levels = 1 ... must bail cleanly" (`src/profile.rs` test `malformed_aq_level_bails_not_panics`)
- Section dividers organize long files: `// ────...────` lines around subsections (`src/protocol.rs:146-148`, `src/codec.rs:61-63`)

**Doc-comment equivalents (TSDoc analog):**
- `///` on every public item; includes wire-layout snippets in ```` ```text ```` blocks (`src/codec.rs` TAG docs, `src/profile.rs` payload spec)
- Cross-references by path, not vague names: "see `web/PROFILE.md`", "identical integer math in Rust and web/codec.js"

## Function Design

**Size:** small, single-purpose; the largest functions are codec kernels whose complexity is bounded by section comments. Prefer extracting a `_with_gray` variant over adding parameters to an existing entry point (`Mapper::map_ascii` → `map_ascii_with_gray`, `text_frame` → `text_frame_with_gray` in `src/mapper.rs:127-141,180-186`).

**Parameters:**
- Plain scalar/borrow params; builders avoided for simple construction
- Out-buffers passed as `&mut [u8]` with capacity contracts in `debug_assert_eq!` rather than allocating per frame (`src/mapper.rs`)
- Many-parameter wire formatters keep the raw signature (with a scoped clippy allow) to stay diffable against the Python original (`src/protocol.rs::init_message`)
- Hot leaf functions marked `#[inline]`: `Mapper::gray`, `reflect101` (`src/filters.rs:60`), `aq_num`, `scale_qm`, `block_var` (`src/profile.rs`)

**Return Values:**
- `Result<T>` (anyhow) for anything touching untrusted data or the filesystem/subprocesses
- `Option` for legitimately absent results (`build_gray_lut(...) -> Option<[u8; 256]>` returning `None` for identity — `src/filters.rs:9-18`; `AscfSeekIndex::floor` returning `None` on empty streams — `src/protocol.rs:110`)
- Tuples for small fixed products: `(msg, shown)` from encoders, `(idx, frame)` from decoders, `(cols, rows)` from dimension resolution

## Module Design

**Exports:**
- Every module is `pub mod` in `src/lib.rs`; within a module, `pub` marks the deliberate API surface, everything else private (e.g. `rle_encode` is a private `fn` in `src/codec.rs`; `char_lut`/`char_codes` are private fields of `Mapper` while `quantize_bits` is `pub`)
- Encoder/decoder knobs that tests and the compiler toggle are plain `pub` fields: `enc.aq_levels`, `enc.hpel`, `enc.qpel`, `enc.scene_cut_mad` (`src/profile.rs`, exercised in `tests/roundtrip_profile.rs`)
- Cross-module constants re-exported where they're most natural for callers: `pub use crate::{BLOCK_PALETTE, DEFAULT_PALETTE, FLAT_PALETTE};` (`src/mapper.rs:13`)

**Barrel Files:** none beyond the root `src/lib.rs` re-export block — don't add nested `mod.rs` barrels.

**Binaries:** thin CLIs over the library. `src/bin/server.rs` only parses args (clap derive with `///` doc-comments becoming help text), sets up tracing, and calls `asciline::server::{app, AppState}`. Put logic in `src/`, keep `src/bin/*` orchestration-only (exception: `src/bin/compile.rs` holds its own rate-control algorithm + inline tests since it's compiler-specific).

---

*Convention analysis: 2026-08-22*
