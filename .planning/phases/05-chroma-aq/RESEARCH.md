# Phase 05: Chroma AQ — Research

**Researched:** 2026-08-22
**Domain:** lossy-profile wire format (tags 4–7) + per-block chroma adaptive quantization
**Confidence:** HIGH (all claims verified against local source; x264 claims MEDIUM, cited)

## 1. Current Chroma Path

**Quantization tables.** Chroma uses `QC_BASE` (`src/profile/quant_dct.rs:90`) scaled JPEG-style
by QF: `clip(floor((m*S+50)/100), 1, 255)` in `qtables()` (`quant_dct.rs:117–133`). Both planes
pi=1,2 get the same `qc`; there is no per-block variation anywhere in chroma today.

**Dead-zone + skip.** Every block (luma and chroma alike) quantizes with dead-zone
`DEFAULT_DZ = 0.75` (`src/profile/encoder.rs:903`) applied in `dct_quant`
(`encoder.rs:531–543`: `|t/qm| < dz → 0`, else banker's-round `np_round`). Inter chroma blocks
participate in skip (mask bit, `encoder.rs:728–729`: zero MV — chroma has no MVs, `use_mv=false`
— and `nnz==0 || sse < DEFAULT_SKIP_T=256.0`, `encoder.rs:906`). Skip semantics are unchanged by AQ;
only the effective table changes.

**Where chroma AQ is forced off.** Three places hard-code luma-only:
- Encoder: `encoder.rs:381–385` — `(al, am) = if pi == 0 { (aq.0, …) } else { (0, None) }`.
- Rust decoder: `decoder.rs:225` — `let aq = if pi == 0 { frame_aq } else { 0 };`
- JS decoder: `web/codec.js:241` — passes `pi===0?aqL:0` into `_pDecodePlane`.

Critically, `enc_plane`/`dec_plane` are **already generic**: they unpack and apply an AQ map for
any plane whenever their `aq_levels` argument > 0 (`decoder.rs:277–288`, `encoder.rs:799–803`,
block application `decoder.rs:319–326` / `encoder.rs:623–629`). The luma-only behavior lives
entirely in the callers. Implementation surface is small plumbing, not new machinery.

**Wire layout (per frame message)** — `[u32 BE index][u8 tag][zlib(payload)]`, documented
`decoder.rs:21–36`:

```
body: [u8 ftype]
  keyframe: [u8 QF][u16 BE cols][u16 BE rows][u8 aq_levels?]   ← payload[6], off becomes 7
then 3 planes (Y full, Cb, Cr half-res), each:
  [ceil(nb·log2(aq_levels)/8) B AQ map]   ← luma only, EVERY frame (not just keyframes)
  [inter: ceil(nb/8) B skip mask]
  per coded block: ([i8 dx][i8 dy] luma-inter only) [u8 n_pairs][ (u8 run)(i16 LE val) × n ]
```

- `aq_levels` signaling: pushed on keyframes when `aq>0 || hpel || qpel` (`encoder.rs:366–368`);
  validated `decoder.rs:157–180` — tag 5 accepts **{2,4}**, tags 6/7 accept **{0,2,4}** (0=AQ off);
  anything else bails cleanly.
- Map packing: `pack_aq_map`/`unpack_aq_map` (`src/profile/aq.rs:152–178`), MSB-first,
  `bits = log2(levels)` per block; values map to numerators via `aq_num`
  (`AQ_NUMS_2=[4,2]` aq.rs:65, `AQ_NUMS_4=[6,4,3,2]` aq.rs:66); table scaling `scale_qm`
  (aq.rs:83–89, `floor((qm*num+2)/4)`, min 1 — identical integer math both languages).
- Block grid: luma `nb = (W/8)·(H/8)`; chroma planes are W/2 × H/2 so **`nb_c = (W/16)·(H/16)`**
  (grid dims are multiples of 16, asserted `encoder.rs:194–197`).
- Tag selection ladder: `encoder.rs:424–432` — qpel > hpel > aq > plain tag 4.

## 2. Wire-Format Design Options

Cost basis at the pinned clips' grid (cols=240, 16-padded rows≈144): luma map 1-bit = ⌈540/8⌉=68 B;
**chroma map 1-bit = ⌈135/8⌉ = 17 B/plane**. Maps ride on every frame (like luma today). Average
wire frame ≈ 984 B (BBB 472 KB/480) — raw map bytes ≈ 3.5%, far less post-zlib (maps are
low-entropy runs).

**(a) New tag 8 = tag 7 + per-chroma-plane 2-level maps.**
Keyframe header gains one byte: `payload[7]` = chroma levels, allowed **{0,2}** (keep luma
semantics of payload[6] untouched). Each chroma plane carries its own map immediately before its
skip mask — placement falls out of `dec_plane` given `aq_levels>0`. Cost: +34 B/frame raw
(two planes), +1 B/keyframe. Decoder complexity: minimal (generic `dec_plane` does the work;
guard range and header parse grow by a few lines). Old decoders reject cleanly: the whitelist
guard exists on both sides — `decoder.rs:121–123` (`!(4..=7).contains(&tag)` → bail before any
parsing) and `web/codec.js:224–225`, pinned by `experiments/check_unknown_tag.js:86–93`.
**Fits ROADMAP:137 "any wire change = new tag" exactly. This is the winner.**

**(b) Extend the existing `aq_levels` byte (flag bit / high nibble) in place on tags 5/6/7.**
Rejected: old decoders *strictly validate* payload[6] ∈ {0,2,4} (`decoder.rs:168–174`,
`codec.js:230–231`), so any new bit pattern turns previously-playable streams into hard errors —
this is **worse** than an unknown tag (breaks tag 5–7 compat) and violates the project rule.
Side-note: ROADMAP:76–77 floats `aq_levels=3` as wire-compatible; it is not under the current
packing — `unpack_aq_map` uses `ilog2(3)=1` bit (aq.rs:169), which cannot represent index 2.
Any multi-level extension beyond powers of two needs a redesigned packer anyway.

**(c) Two chroma planes share ONE map under tag 8 (combined level signaling).**
Variant of (a): one 17 B map for U+V (+17 B/frame saved). Cost: couples classification — U and V
variance distributions differ (color casts bias one plane), and a shared median misclassifies
both. Defer as a measurement follow-up; v1 keeps independent per-plane maps.

## 3. Encoder Classification Design

Recommendation: **mirror the luma classifier verbatim, per plane.** For pi∈{1,2}: per-block
`block_var` (aq.rs:94–109) of that chroma plane, thresholded at that **plane's own median**
(`max(1.0)`, exactly aq.rs:114–147), 2 levels, reusing `AQ_NUMS_2=[4,2]` — coarse = base table
(identity), detail = half step. Pure function of the plane ⇒ deterministic, trivially testable,
and `enc_block`/`dec_block` math is already proven by the luma path.

Note the consequence (same as luma AQ, documented aq.rs:60–64): with `[4,2]` the "coarse" level IS
the base table, so chroma AQ can only spend more bits for PSNR-RGB — fixed-QF size grows. Coarser
pairs (e.g. `[8,4]`) were measured net-negative on luma; assume the same until measured otherwise.

**x264 comparison (qualitative; MEDIUM confidence — Debian x264 man page, VAQ literature,
x264/x265 docs):** x264's AQ modes (1 variance / 2 auto-variance / 3 +dark-bias / 4 +edge)
compute a per-macroblock QP offset from block AC energy normalized to the frame average, scaled
by `--aq-strength`; **chroma inherits that offset through H.264's chroma QP table plus a global
`--chroma-qp-offset` (default −2 for 4:2:0)** — x264 has no separate per-chroma-block activity
map. Mode 3's dark-scene bias exists largely to prevent chroma banding, corroborating that
adaptive chroma quantization pays off. Our scheme (chroma's own variance driving chroma's own
map) is a deliberate, simpler deviation. Zero-byte alternative — reuse the luma map downsampled
4:1 (each chroma block spans 4 luma blocks) — was considered and rejected: it misclassifies
saturated-but-flat-luma regions, which is exactly where the PSNR-RGB gap lives.

## 4. Measurement Protocol

**Pinned inputs:** SHA30/SHA60/DRONE_SHA enforced at `experiments/make_samples.sh:22–28` and
re-verified in CI (`ci.yml:241–249`). Compile at `--cols 240 --profile --qf 70` (BBB native 30 fps,
drone forced 60 fps).

**Baselines to beat (tag 7, QF=70, cols=240):**

| Clip | Size | PSNR-Y | SSIM-Y | **PSNR-RGB** | Source |
|---|---:|---:|---:|---:|---|
| BBB 30fps (480 f) | 472,221 B | 39.52 | 0.9816 | **32.96 dB** | `samples/big_buck_bunny_profile_quality.txt` |
| Drone 60fps (480 f) | 467,210 B | 40.37 | 0.9640 | **37.54 dB** | `samples/drone_profile_quality.txt` |

⚠️ Drift hazard found: `README.md:409–413` QF matrix and the README headline (~:403) still carry
**tag-6-era** numbers (451,574 B @ 39.54 / 32.95 dB, "tag 6 … the default profile mode") while
QUALITY_PLAN.md:117–118 and ROADMAP.md:22 carry tag-7 numbers. Sync this during the doc pass.

**Accept (both clips):** PSNR-RGB **≥ +0.30 dB** at total size **≤ +1.5%**, with PSNR-Y within
−0.10 dB (the CI gate keys on PSNR-Y; a chroma win must not tax it) — **OR** smaller file at
equal-or-better PSNR-RGB. **Reject:** either clip regresses on any axis, or size grows > 3%.
Encoder is fully deterministic ⇒ zero run-to-run noise; thresholds are about effect size, not
statistics. Sweep QF ∈ {40,70,90} on BBB for the matrix; A/B harness pattern =
`experiments/measure_profile_ab.sh`.

## 5. Lockstep Checklist

Every artifact this change touches (ROADMAP §Cross-cutting :115–131 + §How-to-work :133–141):

1. `src/codec.rs` — `pub const TAG_PROFILE_CAQ: u8 = 8` beside :51.
2. `src/profile/decoder.rs` — guard range :121–123 (→ 4–8, error text); keyframe parse :154–180
   (+payload[7]); per-plane aq plumbing :213–238 (pass chroma levels for pi 1/2); module doc :21–51.
3. `src/profile/encoder.rs` — `caq_levels` field near :106 (default 0); header push :356–369;
   per-plane `(al, am)` :380–385; tag ladder :424–432; module doc :21–51.
4. `src/profile/aq.rs` — no new primitives required (reuse `block_var`/`aq_indices`/
   `pack_aq_map`/`scale_qm`); update luma-only comments (:29–30, :111–113).
5. `web/codec.js` — tag consts :28; guard :224–225; keyframe parse :228–235; `_pDecodePlane`
   call :240–241; profile dispatch :264.
6. `tests/roundtrip_profile.rs` — new `#[ignore]` case writing `vectors_profile_caq_rust.bin`
   (clone pattern :105–130, incl. mid-stream scene-cut keyframe).
7. `experiments/check_profile_chroma_vectors.js` — NEW; clone `check_profile_qpel_vectors.js:1–73`,
   assert `msg[4] === 8`.
8. `experiments/check_unknown_tag.js:86–93` — currently **pins rejection of tag 8**; move pin to
   tag 9 when tag 8 ships (this test WILL fail otherwise).
9. Fuzz: `fuzz/fuzz_targets/fuzz_profile_decode.rs` feeds arbitrary bytes (auto-fuzzes tag 8 once
   accepted), **but** corpus seeds are tag-4-pinned (`make_fuzz_corpus.sh`; ROADMAP:128) — libFuzzer
   won't reach deep tag-8 parses by mutating tag+zlib blind. Add a deterministic tag-8 seed to
   `make_fuzz_corpus.sh` (corpus-check job `ci.yml:168–197` enforces reproducibility).
10. CI `ci.yml:83–91` — add `node experiments/check_profile_chroma_vectors.js` after :88.
11. `src/bin/compile.rs` — `--caq {0,2}` flag (validation pattern :198–199, note string :214–228,
    assignment near :290); document interplay with `--aq`/`--no-qpel`.
12. If/when default flips: regenerate `make_samples.sh` outputs + `measure_sample_speed.sh`;
    sync hardcoded numbers in `README.md` (headline ~:403, matrix :409–413, drone :209–212),
    `CHANGELOG.md` [Unreleased], `QUALITY_PLAN.md` (:100–118), eventually `RELEASE-NOTES.md`.
13. Quality gate mechanics unchanged (`ci.yml:107–122`) — but it gates PSNR-Y only, so the chroma
    win lives in the printed PSNR-RGB report lines; capture them in the measurement commit message.

## 6. Risks / Open Questions

- **Rate control (`--target-size`):** probe and schedule passes build the encoder with identical
  flags (`compile.rs` ~:330–337), so per-GOP size curves already include chroma-AQ effects — the
  ROADMAP:39–40 "AQ composes unchanged" argument transfers. Still re-run the pinned ±5% targets;
  open question: do shifted curves need extra sign-flip iterations? Unknowable until measured.
- **Bit-exactness escape hatch:** `caq=0` (default) must leave tag choice, header, and all plane
  bytes identical to current tag-7 output. Verify with `cmp` against a pre-change binary on both
  pinned clips before merging.
- **Decoder CPU:** two extra 135-entry map unpacks ≈ 270 lookups/frame — noise against ~950 fps
  decode headroom (ROADMAP:55–62). Confirm with `examples/decode_bench.rs` after landing.
- **Shared-UV map** (option c) saves 17 B/frame; revisit only if per-plane maps miss the size budget.
- **Open: does tag 8 imply quarter-pel?** Simplest consistent stance: tag 8 = superset of tag 7
  (stacked-feature precedent, `encoder.rs:424–432`); "half-pel + chroma AQ" would need yet another
  tag — accept as documented limitation unless measurements say otherwise.
- **Open: 4-level chroma?** ROADMAP:82–83 predicts 2 levels suffice; start there, keep the
  `{0,2}` domain narrow so validation stays strict.

## Recommendation

- **Wire:** Option (a) — `TAG_PROFILE_CAQ = 8`, semantically "tag 7 + per-plane 2-level chroma AQ".
  Keyframe header appends `payload[7]` = chroma levels ∈ {0,2}; every frame's Cb/Cr planes lead
  with their own MSB-first 1-bit map before the skip mask. Old decoders reject cleanly via the
  existing whitelist guards (verified both languages).
- **Classification:** per-plane chroma variance vs that plane's median, reusing
  `block_var`/`aq_indices`/`AQ_NUMS_2` unmodified — deterministic, zero new numeric tuning.
- **Rollout order:** (1) one commit: wire+encoder+decoder+codec.js+`--caq` flag (default 0,
  byte-exact tag-7 verified) + PRFV vector case + `check_profile_chroma_vectors.js` +
  unknown-tag pin moved to 9 + CI line + fuzz seed. (2) Measure both pinned clips per §4.
  (3) Only if accept criteria hold, a separate commit flips the compiler default and performs the
  full ROADMAP §Cross-cutting doc/evidence sync (which also fixes the stale tag-6 numbers found
  in README's QF matrix).
