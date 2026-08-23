# ASCILINE-Rust quality plan

A source-backed roadmap for improving the lossy `--profile` codec's
reconstruction quality and rate-distortion efficiency. Every item is mapped to
whether it is **encoder-only** (wire-compatible: the unchanged `web/codec.js`
decoder keeps working) or needs a **new tag / profile** (decoder changes on
both sides, plus differential-vector updates).

Current profile encoder: YUV 4:2:0 → 8×8 integer DCT → JPEG-style quant tables
scaled by a **global** QF → zigzag RLE + DC DPCM → zlib. Motion: luma-only,
±7 integer search (default) with optional half-pel refinement (tag 6), single
reference, skip = zero motion + small SSE. Baseline (cols=240, tag-4): Big
Buck Bunny QF=70 → 337,023 B at PSNR-Y 36.57 / SSIM-Y 0.9686; drone QF=70 →
240,238 B at 37.89 / 0.9470.

## Ranked levers

### 1. Adaptive quantization (AQ) — per-block quantizer — *tag-5, done*

- *"Adaptive Quant is claimed as the biggest performance improvement of x264
  optimization history"* — [x264 AQ analysis](https://huyunf.github.io/blogs/2017/12/06/x264_adaptive_quant/).
  x265's AQ mode *"dramatically reduces bitrate while having a minimal effect
  on perceived quality"* — [r/AV1](https://www.reddit.com/r/AV1/comments/dfelo5/bitrate_comparison_with_x265_aqmode/).
  AWS describes AQ as allowing the encoder to *"vary compression within a
  frame to improve subjective visual quality"* and reduce smear in high-detail
  areas — [AWS Elemental](https://docs.aws.amazon.com/elemental-server/latest/ug/vq-quantization.html).
- Our QF is global: flat sky is quantized as hard as the tree line. x264's AQ
  mode 1 (variance-based) and mode 2 (edge-aware) shift bits toward textured
  blocks; `aq-strength` sets how much.
- **Signal cost:** each block needs a small per-block QP delta (a few bits).
  Decoder must apply it → new tag.
- **Why first:** the highest measured lever in the industry; our content mix
  (drone foliage, cartoon fur) is exactly the "complex vs flat" case AQ fixes.

**Implemented (tag 5, `--aq 2|4`, opt-in; `--aq 0` = tag 4 bit-exact):** the
keyframe header signals `aq_levels` and each luma plane leads with a packed
per-block map (`log2(levels)` bits/block, MSB-first) selecting a quant-step
multiplier: 2 levels `[1.0, 0.5]`, 4 levels `[1.5, 1.0, 0.75, 0.5]`. Blocks
are classified from the luma variance vs the frame's median block variance
(deterministic, encoder-only): flat blocks stay at (or above) the base table,
detail blocks quantize finer. The decoder scales its table with identical
integer math `floor((m·num+2)/4)`, so no floats cross the wire; chroma keeps
the base tables. Both the Rust decoder and `web/codec.js` handle tag 5, and
`node experiments/check_profile_aq_vectors.js` proves bit-exact cross-
implementation decoding.

**Measured (QF=70, cols=240, `--fps` kept):**

| source | tag-4 size/PSNR-Y/SSIM-Y | `--aq 2` | Δ |
|---|---:|---:|---:|
| Big Buck Bunny | 337,023 B / 36.57 / 0.9686 | 466,221 B / 38.82 / 0.9766 | +2.25 dB, +0.008 SSIM at +38% size |
| Drone 60fps | 240,238 B / 37.89 / 0.9470 | 402,566 B / 39.72 / 0.9575 | +1.83 dB, +0.011 SSIM at +68% size |

At **equal quality** the story matches x264's claim: tag-4 needs QF≈84-85
(~500-516 KB on BBB) to reach AQ's ~38.8 dB, so AQ is ~10% smaller at the
same PSNR-Y. Without rate control, fixed-QF AQ is a quality↔size knob (the
fine half spends more; detail-dense footage like the drone spends more still);
a future tag-6 could add real rate control to make it rate-neutral.
`aq=2` beat `aq=4` on both size and quality in our measurements, so it is the
recommended setting.

### 2. Subpixel motion estimation (half-pel, then quarter-pel) — *tags 6/7, done*

- *"PSNR improvements … up to 1.5 dB"* from half- and quarter-pixel estimation
  vs integer — [ScienceDirect](https://www.sciencedirect.com/topics/engineering/subpixels);
  each finer level costs ~1.5× encode time — [Fora Soft](https://www.forasoft.com/learn/video-encoding/articles/inter-frame-coding-motion-estimation).
- Our search was integer-pel only. Real motion rarely lands on an integer
  grid, so the residual (and therefore the coefficient count) is larger than
  necessary.
- **Signal cost:** fractional MV components + interpolation on the decode side
  → new tag (6).

**Implemented (tag 6, superseded as the default by tag 7 — quarter-pel — in
the same release; `--no-qpel` restores tag 6, `--no-hpel` tags 5/4):** the
motion search runs its integer pass (±7) and then refines the best vector(s)
to half-pel precision with the interpolated SAD (the standard two-stage H.264
approach, ~9 extra candidates per block). The wire MVs are half-pel units
(`i8`, 2× displacement + fractional bit) and the decoder interpolates the
luma reference bilinearly — `(A+B+1)>>1` / `(A+B+C+D+2)>>2`, integer,
edge-clamped — with identical math in Rust and `web/codec.js` (proven by
`node experiments/check_profile_hpel_vectors.js`, wired into CI). Because
even half-pel displacements are plain integer motion, tag 6 is a strict
superset of tag 5: the encoder can always fall back to an integer vector, so
it is never worse. AQ composes with half-pel (tag-6 keyframes always carry
the `aq_levels` byte, 0 = off). The fuzz corpus generator pins
`--no-hpel --aq 0` so the committed seeds stay byte-stable.

**Measured (QF=70, cols=240, native fps):**

| source | tag-5 (`--aq 2`) | tag-6 | Δ |
|---|---:|---:|---:|
| Big Buck Bunny 30fps | 466,221 B / 38.82 / 0.9766 | 451,574 B / 39.54 / 0.9827 | **−3.1% size** AND +0.72 dB, +0.006 SSIM |
| Drone 60fps | 402,566 B / 39.72 / 0.9575 | 416,711 B / 40.29 / 0.9632 | +3.5% size, **+0.57 dB**, +0.006 SSIM |

The honest read: on 30 fps content (large per-frame motion) half-pel is a
strict win — smaller *and* sharper. On 60 fps content (small motion already
near an integer grid) it is ~quality for free: the file barely moves while
PSNR-Y climbs ~0.6 dB. This matches the research's +0.3–1.5 dB claim.

### 3. Quarter-pixel motion — *done (tag 7, now the compiler default)*

**Implemented (tag 7; `--no-qpel` restores tag 6):** the motion search
refines through the half-pel ladder to quarter-pel precision, and both
decoders interpolate the luma reference with H.264's 6-tap half-pel filter
(`(A-5B+20C+20D-5E+F+16)>>5`) + bilinear quarter-pel step (`(A+B+1)>>1`),
identical integer math in Rust and `web/codec.js` (proven by `node
experiments/check_profile_qpel_vectors.js`, wired into CI — 95 frames
bit-exact). Tag-7 keyframes always carry the `aq_levels` byte (0 = off), so
AQ and scene cuts compose. `--qpel-bilinear` swaps the 6-tap for plain
bilinear at quarter precision (encoder-side only; decoders always implement
the 6-tap spec).

**Measured (QF=70, cols=240, native fps):**

| source | tag-6 (`--no-qpel`) | tag-7 (default) | Δ |
|---|---:|---:|---:|
| Big Buck Bunny 30fps | 451,574 B / 39.54 / 0.9827 | 472,221 B / 39.52 / 0.9816 | ≈neutral (−0.02 dB) at +4.6% size |
| Drone 60fps | 416,711 B / 40.29 / 0.9632 | 467,210 B / 40.37 / 0.9640 | **+0.08 dB** at +12% size |

The honest read: quarter-pel is a *small* quality win on camera motion (the
drone's smooth pans land on true sub-pixel motion) at a real size cost —
unlike AQ and half-pel, which were unambiguous wins. It stays the default
because it is a strict superset (the search can always fall back to a
half-pel/integer vector); the fixed-QF size growth is the rate-control-less
trade-off, same as AQ. (The earlier 240-frame A/B at default fps measured
the same shape: drone +0.09 dB at +8.4%.)

### 3b. Chroma adaptive quantization — *done (tag 8, opt-in `--caq 2`)*

**Implemented (tag 8 = quarter-pel profile + per-chroma-plane AQ):** the
colour analogue of item 1. Each chroma plane (U, V) leads its payload with
its own packed 2-level map, classified from that plane's block variance vs
its median — the same deterministic scheme as the luma classifier, applied
per-plane. Keyframe header is identical to tags 6/7 (the `aq_levels` byte
describes luma; chroma maps are implied by the tag). Luma bitstream behavior
is exactly tag 7; without `--caq` the compiler output is byte-identical
(verified via `cmp` against a pre-change build on both pinned clips).
Decoded bit-exactly by `web/codec.js` (95-frame differential,
`check_profile_chroma_vectors.js`, wired into CI) and covered by 90
deterministic fuzz seeds.

**Measured (QF=70, cols=240, release build — `samples/profile_chroma_quality.txt`):**

| source | tag-7 baseline | tag-8 (`--caq 2`) | Δ |
|---|---:|---:|---:|
| Big Buck Bunny 30fps | 472,221 B / RGB 32.96 dB | 501,355 B / RGB 33.59 dB | **+0.63 dB RGB** at +6.2% size |
| Drone 60fps | 467,210 B / RGB 37.54 dB | 487,527 B / RGB 37.90 dB | **+0.36 dB RGB** at +4.4% size |

PSNR-Y and SSIM-Y are unchanged to the reported precision — the feature
spends entirely on colour. At the SAME QF that is a real size cost, but the
equal-quality comparison is the fair one (same methodology as item 1): the
plain tag-7 encoder needs ~QF≈76 (~520+ KB on BBB, i.e. ~+10%) to reach what
tag 8 delivers at QF=70, so **tag 8 buys colour fidelity ~4-6% cheaper per
byte**. Adopted as opt-in (like `--aq`, no default change); compose it with
`--target-size` when a hard size cap matters more than the colour gain.

### 4. In-loop deblocking filter — *measured, rejected*

- H.264's in-loop deblocker *"significantly reduce[s] the blocking artifacts
  and improve[s] visual quality and prediction"* — [IJECCE](https://ijecce.org/administrator/components/com_jresearch/files/publications/IJECCE_2902_Final.pdf);
  AV1's filter stack (deblock + CDEF) is why it *"gets soft, not blocky"* when
  squeezed — [Mozilla](https://hacks.mozilla.org/2018/06/av1-next-generation-video-the-constrained-directional-enhancement-filter/).
- We see 8×8 blocking exactly in the low-QF regime (QF≤40). A cheap
  boundary-strength deblock on the reconstructed reference costs no bits and
  improves both the displayed frame and every subsequent prediction.
- **Signal cost:** none (it is decoder-defined), but it changes the decoded
  output → new tag and updated differential vectors.

**Measured and REJECTED:** a boundary-strength deblock on the reconstructed
reference (strength from QF + coded/skipped neighbors, three strength
settings tried) was implemented on both decoders and A/B'd on the pinned
clips. Every setting *lost* 2–6 dB PSNR-Y and grew the file 2–3× — this
codec's DC-DPCM + dead-zone quantization does not produce H.264-style
boundary steps for the filter to fix; the loop filter only adds smoothing
error that the encoder then spends bits fighting. The code was reverted; if
this is revisited, it needs a much stronger edge-detection guard (filter only
edges that are actual quantizer steps, not texture) and an H.264-style
strength ladder.

### 5. Better RDO (SATD) — *encoder-only, done*

- x264's motion/mode-decision ladder is SAD → **SATD** → RD, where SATD (sum
  of absolute Hadamard-transformed differences) is the cheap distortion proxy
  that predicts coefficient survival better than SAD/SSE — [x264 manpage](https://manpages.debian.org/testing/x264/x264.1).
- Implemented: the opt-in `--rdo-lambda` refinement now costs
  `SATD + λ·(3·nnz + 1)` (Hadamard distortion + pair-count rate). Measured on
  Big Buck Bunny QF=70: ~2.4% smaller at −0.06 dB PSNR-Y vs pure SAD — a
  size↔quality knob, not a pure quality win, so it stays off by default
  (reproduce with `experiments/measure_profile_ab.sh`).
- Per-QF skip-threshold scaling was prototyped and **rejected** on
  measurement: QF=90 grew the file +9% for +0.04 dB, QF=40 was neutral — the
  fixed SSE threshold was already reasonable.
- **Signal cost:** none. This only changes which bits the encoder emits; the
  stream format is untouched (verified by the differential harnesses).

### 6. Psychovisual tuning — *encoder-only, metric caveat*

- x264's `psy-rd` deliberately trades PSNR for perceived quality (keeps
  texture/grain); x265 *"always tunes for highest perceived visual quality"* by
  default — [x265 docs](https://x265.readthedocs.io/en/latest/presets.html).
- Our quality gate is PSNR/SSIM based, so perceptual tweaks (banding
  prevention, texture retention, sharper edges at low QF) will not show on the
  current metrics. Plan a visual A/B (or a perceptual metric like VMAF/SSIM
  window) before tuning these.

### 7. Entropy backend (zstd) — *new container*

- zlib→miniz_oxide already saved ~23% on adaptive. zstd (pure-Rust `ruzstd`)
  would likely add more on top, but it changes the wire format, so it belongs
  to a container v2 decision rather than a codec tag.

## Roadmap

| Phase | Work | Format impact | Expected |
|---|---|---|---|
| 0 (done) | Wider integer motion search (default ±7), opt-in RDO | none | BBB −2.7% size, +0.10 dB |
| 1 (done) | SATD-based RDO (skip-threshold scaling measured, rejected) | none | better RDO Pareto |
| 2 (done) | AQ: per-block QP, luma variance map (tag 5, `--aq 2` default, `--aq 4` / `--aq 0` opt) | tag-5 | +2.25 dB / +0.008 SSIM on BBB at +38% size; ~10% smaller at equal quality |
| 3 (done) | Half-pel motion: integer search + bilinear subpel refine (tag 6; `--no-qpel` restores it) | tag-6 | BBB −3.1% size AND +0.72 dB; drone +0.57 dB at +3.5% size |
| 3b (done) | Quarter-pel + 6-tap half-pel filter (tag 7, now the default; `--no-qpel` opt-out) | tag-7 | drone +0.08 dB at +12% size; BBB ≈neutral — small win on camera motion, honest size cost |
| 4 | In-loop deblock (measured, rejected — see §3 note) | tag-8 | n/a |
| 5 | Rate control: per-keyframe QF adaptation (e.g. `--target-size`) | none (QF is per-keyframe already) | hit a target size instead of fixed-QF roulette |

## Measuring

- `experiments/measure_profile_ab.sh` — sweeps `--r-search`/`--rdo-lambda`,
  `--aq`, `--hpel`/`--qpel` and reports size + PSNR-Y/SSIM-Y + wall time.
- `experiments/make_samples.sh` — regenerates the committed quality matrix
  (QF 40/70/90) and the cartoon/drone evidence; source hashes are pinned.
- Every tag change must update `web/codec.js`, the differential checkers
  (`check_profile_vectors.js` / `check_profile_aq_vectors.js` /
  `check_profile_hpel_vectors.js` / `check_profile_qpel_vectors.js`), and
  the fuzz corpus (pinned to tag 4).
