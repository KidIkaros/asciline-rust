# Upstream issue draft: nanocodec-encoder 0.13.0 fails to build on rustc 1.9x

**Title:** nanocodec-encoder 0.13.0: `&Box<[Partition; 4]>` is not an iterator on rustc 1.9x

**Where:** `crates/nc-encoder/src/transplant.rs:178` (crates.io package
`nanocodec-encoder` 0.13.0)

**Repro:** `cargo build` with rustc 1.97.1 (2026-07-14), any crate that
depends on nanocodec-encoder 0.13.0 — including decoder-only consumers, since
the codec crates (nanocodec-h264/av1/vp9) depend on the encoder crate for
their `CodecBackend` plumbing.

```
error[E0277]: `&Box<[Partition; 4]>` is not an iterator
   --> nanocodec-encoder-0.13.0/src/transplant.rs:178:26
    |
178 |             for child in children {
    |                          ^^^^^^^^ `&Box<[Partition; 4]>` is not an iterator
```

**Cause:** iterating a `&Box<[T; N]>` relied on the removed autoderef
`IntoIterator` fallback (edition-2024 boxed-array iteration change).

**Fix:** one line — `for child in children.iter() {`.

**Context:** found while integrating nanocodec-h264 as an in-process decoder
backend in asciline-rust (`feat/nanocodec-decoder` branch). We vendor the
one-line fix via `[patch.crates-io]` in `third_party/nanocodec-encoder/`
until a patched release lands; drop the patch on upgrade.
