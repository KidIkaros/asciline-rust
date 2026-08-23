# ASCILINE · Rust

A Rust port of [ASCILINE](https://github.com/YusufB5/ASCILINE) — a real-time ASCII
video rendering engine. It decodes video, maps pixels to ASCII characters (or
colored blocks), compresses every frame with an adaptive codec
(RAW/ZLIB/DELTA/RLE_FULL), and streams it over WebSocket — or renders it
directly in a true-color terminal.

The wire protocol is **byte-compatible with the original**, so the unchanged
browser client (`web/`) works as-is against the Rust server. The codec is
verified bit-exact against both the original Python encoder (`codec.py`) and the
original JS decoder (`codec.js`) — see [Validation](#validation).

## Why Rust?

Beyond the port itself, this answers the question *"can ASCILINE run faster than
30 fps?"* — **yes**:

- the Python server hard-caps every source to ≤30 fps (`MAX_FPS = 30` + frame
  skipping) and runs decode → map → encode → send serially under the GIL;
- the Rust server has **no hard-coded 30 fps cap** (sources play at native
  rate, `--fps N` accepts any target), pipelines decode (dedicated thread)
  against map/encode (tokio blocking pool) and the WebSocket send, does the
  resize/decimation inside ffmpeg's SIMD filters, and parallelizes mapping over
  rows with rayon. There is no universal infinite-FPS guarantee: the practical
  ceiling depends on source decode, grid size, codec mode, CPU, and network.
  The published unique-frame benchmark reaches approximately 125/249/495 fps
  at 120/240/480 fps targets on this machine.

Measured on a 60 fps source, `asciline-server --fps 60` streams **59.3 fps**,
and the map+encode stage alone runs at a **~3,600 fps ceiling** at 240×67
(2.7× faster than the equivalent numpy+codec.py work). The high-rate unique-
frame throughput evidence is in the [sample benchmark](#unique-frame-throughput-proof);
details and tables are in **[PERF_ANALYSIS.md](PERF_ANALYSIS.md)**. The
source-backed roadmap for further quality work (per-block adaptive quant,
subpixel motion, in-loop deblocking) is in **[QUALITY_PLAN.md](QUALITY_PLAN.md)**.

## Requirements

- Rust 1.87+ (`cargo build --release`)
- `ffmpeg` + `ffprobe` on `PATH` (used for decode, audio, and thumbnails — no C
  libraries, no OpenCV)

## Build

```bash
cargo build --release
# binaries: target/release/asciline-server  asciline-player  asciline-compile  asciline-render
```

## 1. Streaming server (drop-in for `stream_server.py`)

```bash
asciline-server video.mp4 --cols 240
asciline-server --folder videos --cols 200 --loop
asciline-server --playlist playlist.json --mode 4
asciline-server --webcam --cols 240
```

Open http://localhost:8000 — the original player UI, served from `web/`, works
unchanged (`INIT:` handshake, binary frames, `/audio` MP3, `/scrub` hover
thumbnails, pause/seek/filter/reinit commands, backpressure frame-dropping).

```
--mode 1-6     color quality (1=B&W … 6=16M colors)      default 1
--pixel        colored-block mode
--cols N       grid columns (default 200 text / 450 pixel)
--rows N       grid rows (0 = auto from aspect ratio)
--fps N        target streaming FPS (default: source rate — no 30 fps cap)
--quality {lossless,high,balanced,low}   lossy temporal delta for the codec
--vol 0-5      audio volume (0 = no ffmpeg audio run at all)
--loop         loop the queue
--playlist/--folder/--webcam   sources
--host/--port  bind address (default 127.0.0.1:8000)
--max-clients  concurrent WebSocket clients (default 8; each owns an ffmpeg +
               decode thread — overflow gets 503)
--max-ffmpeg   concurrent ffmpeg spawns for /audio + scrub builds (default 4)
--token SECRET optional auth: /ws, /audio, /scrub* require ?token=SECRET
--debug        RAW vs WIRE bandwidth logging
```

`RUST_LOG=info asciline-server ...` enables tracing lifecycle output; `GET
/healthz` reports liveness + client count for orchestrators.

### Production deployment

```bash
# Docker (binary + ffmpeg, non-root user, healthcheck)
docker build -t asciline-server .
docker run -p 8000:8000 -v /path/to/videos:/srv/asciline/videos \
  asciline-server --folder videos --cols 240 --loop

# note: with a bind mount, the host directory must be readable by the
# container's non-root `asciline` user (chmod o+rX /path/to/videos)

# install.sh (cargo build + copy to ~/.local/bin)
./install.sh
```

See [SECURITY.md](SECURITY.md) for the trust model: the server binds
`127.0.0.1` by default, checks WS `Origin` (anti-CSWSH), and enforces
connection/ffmpeg caps. Use `--token` (or the `ASCILINE_TOKEN` env var) and a
TLS-terminating reverse proxy when exposing it beyond localhost — there is no
built-in TLS.

**Multi-viewer note:** `/ws` streams are fully independent (each client gets
its own pipeline, up to `--max-clients`), but `/audio` and `/scrub*` resolve
an *omitted* `?v=<index>` from the most recently started stream — a leftover
single-viewer assumption from the original Python server. Two people watching
different queue entries at once must therefore pass `?v=` explicitly; the
bundled browser client (`web/app.js`) always does. The server logs a warning
when it sees multiple simultaneous clients.

For production: **[DEPLOYMENT.md](DEPLOYMENT.md)** covers systemd
(`deploy/asciline.service`), Docker Compose (`deploy/docker-compose.yml`,
with `.env.example`), a Caddy TLS proxy (`deploy/Caddyfile`), and capacity
tuning — all three are also shipped inside every release tarball.

## 2. Terminal player (`ascii_video_player2.py`)

```bash
asciline-player video.mp4 --cols 100          # true-color ANSI, source FPS
asciline-player --webcam --cols 100
asciline-player movie.ascf                    # plays compiled .ascf clips too
asciline-player movie.ascf --seek 30          # jump straight to 30 s (seek index)
asciline-player video.mp4 -c 240 --fps 60     # 60 fps in the terminal
```

Zero-flicker rendering (hide cursor, disable wrap, `\x1b[H` + full-frame
rewrite), run-length-compressed `38;2;r;g;b` escapes, aspect-correct auto-fit
(`CHAR_RATIO 0.45`), palette + quantize options.

## 3. Compiler (`compiler.py`)

Also shipped: **`asciline-render`** — headless `.ascf` → PPM frame renderer
(pixel blocks / ASCII glyphs) for turning compiled clips into images and video:
`asciline-render clip.ascf --out frames && ffmpeg -framerate 30 -i frames/frame_%06d.ppm out.mp4`.
Both tools seek instantly: `--seek SECS` (player and render) uses a scan-on-open
keyframe index (every 48-frame keyframe, from the record prefixes — no
wire-format change, works on every existing `.ascf`), and `--frame N` in
render jumps straight to that frame's keyframe.

```bash
asciline-compile your_video.mp4 --cols 250 --pixel --quantize 2
asciline-compile your_video.mp4 --mode 6 --hard
asciline-compile your_video.mp4 --profile --qf 70   # smallest files (lossy DCT)
asciline-compile 120fps.mp4 --fps 120 --pixel      # keep high rate (no 30 cap)
```

Writes the v2 `ASC2` container: 18-byte header + length-prefixed codec frames,
plus the extracted `*.mp3` audio track. Playable by `asciline-player`, the
original `static_player/`, and the Studio IDE. Options mirror the original:
`--cols/--rows/--mode/--pixel/--tolerance/--quantize/--hard/--out/--out-dir/--fps/--r-search/--rdo-lambda/--aq/--no-hpel`.

Rate semantics: the **compiler** defaults to the original's >30 fps decimation
(compile offline, so it preserves the original's default output rate) unless
`--fps N` is given; the **server** and **terminal player** have no cap and
display the source at its native rate. See
[Speed versus playback rate](#speed-versus-playback-rate) and the display
benchmark below.

### `--profile` — lossy DCT compression (tag 4)

The opt-in maximum-compression profile (a faithful port of `codec.py`'s
`ProfileEncoder`): frames become YUV 4:2:0, every 8×8 block is motion-compensated
(luma, ±3 integer search) and transformed with a deterministic **integer** DCT,
quantized with JPEG-style tables, and the non-zero zigzag coefficients are
run-length coded with DC DPCM — skipped blocks cost a single bit. It implies
`--pixel` and pads the grid up to multiples of 16.

```bash
asciline-compile clip.mp4 --profile --qf 40   # aggressive (smallest)
asciline-compile clip.mp4 --profile --qf 90   # near-lossless (largest)
```

`--qf` is the JPEG-style quality factor 1-100 (default 70). The decoded frames
are reconstructions — lossy, but decoded **bit-exactly by the original browser
decoder** (`codec.js` `makeProfileDecoder`) and by `asciline-player`. On the
pinned Big Buck Bunny excerpt the QF=70 profile is **9.78 MB lossless pixel →
451 KB (~22× smaller)** at PSNR-Y 39.54 dB / SSIM-Y 0.9827 (the committed QF
matrix is in
[`samples/big_buck_bunny_quality_matrix.md`](samples/big_buck_bunny_quality_matrix.md)).

**Adaptive quantization (tag 5, `--aq 2|4`):** the profile's quant tables are
global — flat sky is quantized as hard as the tree line. With `--aq`, the
luma plane carries a per-block quant-scale map (x264-style AQ: blocks are
classified by their variance vs the frame's median, so **detail blocks
quantize finer and flat blocks stay at the base table**). It is a new wire
tag (5), decoded bit-exactly by `codec.js` and `asciline-player` — verify
with `node experiments/check_profile_aq_vectors.js`.

```bash
asciline-compile clip.mp4 --profile           # tag 7: --aq 2 + quarter-pel by default
asciline-compile clip.mp4 --profile --aq 4    # 4-level AQ map (2 bits/block)
asciline-compile clip.mp4 --profile --caq 2   # tag 8: + chroma AQ maps (U,V)
asciline-compile clip.mp4 --profile --aq 0    # AQ off (still tag 7, quarter-pel)
asciline-compile clip.mp4 --profile --no-qpel # tag 6, half-pel motion
asciline-compile clip.mp4 --profile --no-hpel # tag 5, integer motion only
asciline-compile clip.mp4 --profile --no-hpel --aq 0   # tag 4, bit-exact with codec.py
```

The default profile mode is **tag 7 — adaptive quantization AND quarter-pixel
motion**. Measured at QF=70 (cols=240), the chain is:

| stage | Big Buck Bunny size / PSNR-Y / SSIM-Y |
|---|---:|
| tag-4 (bit-exact `codec.py`) | 337 KB @ 36.57 dB / 0.9686 |
| + AQ (tag 5, `--aq 2`) | 466 KB @ 38.82 dB / 0.9766 |
| + half-pel (tag 6) | 451 KB @ 39.54 dB / 0.9827 |
| **+ quarter-pel (tag 7, default)** | **472 KB @ 39.52 dB / 0.9816** |

The 60 fps drone excerpt goes 240 KB @ 37.89 → 403 KB @ 39.72 → 417 KB @
40.29 → **467 KB @ 40.37 / 0.9640**. At **equal quality** the AQ story matches
x264's claim: plain tag-4 needs QF≈84-85 (~500-516 KB on BBB) to reach ~38.8
dB, so AQ is roughly **10% smaller at the same PSNR-Y** — it spends bits
where the eye looks instead of uniformly. Without rate control the fixed-QF
size grows (detail-dense footage more so); that is the honest trade-off, and
`--aq 2` beat `--aq 4` on both size and quality in our measurements.

**Chroma adaptive quantization (tag 8, `--caq 2`):** the colour analogue of
`--aq` — each chroma plane (U, V) carries its own packed 2-level map derived
from that plane's block variance, so colour-rich regions quantize finer while
flat colour stays cheap. Luma output is bit-identical to tag 7. Measured at
QF=70 (cols=240): PSNR-RGB +0.63 dB (BBB) and +0.36 dB (drone) at +6.2% /
+4.4% size — and at **equal PSNR-RGB** the plain tag-7 encoder needs ~QF≈76
(~+10% size on BBB) to match what tag 8 delivers, making tag 8 ~4-6% more
bit-efficient per unit of colour fidelity. Requires quarter-pel (tag 8 is
defined as tag 7 + chroma AQ); decoded bit-exactly by `codec.js` — verify
with `node experiments/check_profile_chroma_vectors.js`. Full matrix:
`samples/profile_chroma_quality.txt`.

**Rate control (`--target-size`, wire-compatible):** fixed-QF compiles are
size roulette — the same QF lands at different sizes per clip. `--target-size`
inverts the question: pick the file size, get the per-keyframe QF allocation.
The compiler probes once at `--qf`, then re-encodes with a **per-keyframe QF
schedule** — a marginal-allocation pass gives each GOP its own QF (complex
scenes get more bits, flat ones fewer) and re-fits each GOP's measured size
curve until the total lands within ±5% of the target.

```bash
asciline-compile clip.mp4 --profile --target-size 450K  # "make it 450 KB"
asciline-compile clip.mp4 --profile --target-size 1.2M  # suffixes K/M accepted
```

No wire change: keyframes already self-describe their QF (`payload[1]`), so
every decoder — the shipped `codec.js` and `asciline-player` — plays a
rate-controlled stream bit-exactly. Measured on the pinned clips (base QF=70,
cols=240): targets from 0.5× to 3.7× the natural size all landed within ±5%
(BBB: 90 KB → 93.4, 380 KB → 371.6, 500 KB → 483.8, 650 KB → 623.2; drone
60 fps: 300 KB → 313.1, 400 KB → 418.5, 520 KB → 540.1), typically in two to
three encode passes. Expect a 2-3× compile-time cost — the price of hitting a
target instead of gambling on a QF.

**Half-pixel motion (tag 6):** the motion search refines the best integer
vector to half-pel precision (two-stage integer → subpel refine, the standard
approach) and the decoder interpolates the luma reference bilinearly —
`(A+B+1)>>1` / `(A+B+C+D+2)>>2`, integer, edge-clamped, identical in Rust and
`web/codec.js` (proven by `node experiments/check_profile_hpel_vectors.js`,
wired into CI). Tag 6 is a strict superset of tag 5 (even half-pel vectors
are plain integer motion), so it is never worse: on Big Buck Bunny it is
**smaller AND sharper** (−3.1% size, +0.72 dB); on the drone the file barely
moves (+3.5%) while PSNR-Y climbs +0.57 dB. `--no-hpel` restores integer
motion (tag 5); the library default stays off, so `codec.py` bit-exactness
holds unless a tool opts in. `--no-qpel` restores tag 6.

**Quarter-pixel motion (tag 7, the default):** the motion search refines
through the half-pel ladder to quarter-pel precision, and the decoder
interpolates the luma reference with H.264's 6-tap half-pel filter
(`(A-5B+20C+20D-5E+F+16)>>5`) followed by a bilinear quarter-pel step
(`(A+B+1)>>1`) — identical integer math in Rust and `web/codec.js` (proven by
`node experiments/check_profile_qpel_vectors.js`, wired into CI). Tag 7 is a
strict superset of tag 6 (every half-pel vector is representable in
quarter-pel units), so the search is never worse — but the honest measured
trade-off at QF=70 is a small win on camera motion at a real size cost: BBB
stays ≈neutral (−0.02 dB) at +4.6% size, while the drone gains +0.09 dB at
+8.4% size (smooth pans/zooms land on true sub-pixel motion). `--no-qpel`
restores tag 6; `--qpel-bilinear` swaps the 6-tap for plain bilinear at
quarter precision (encoder-side experiment, measured ≈+0.05 dB at ≈1% size;
decoders always implement the 6-tap spec, so streams stay interoperable).

Every `--profile` compile ends with a **quality report** — how far the lossy
reconstruction drifts from the source, averaged over all frames (mean, min,
max): **PSNR-Y** and **SSIM-Y** on the luma planes the DCT actually transforms
(standard codec metrics), plus **PSNR-RGB** on the full displayed pixels (which
also captures the 4:2:0 chroma subsampling and quant-table error):

```
[Quality] Lossy DCT reconstruction vs source (300 frames, QF=70):
[Quality]   PSNR-Y   39.47 dB   (min  37.57 / max  40.36)
[Quality]   SSIM-Y   0.9827      (min 0.9752 / max 0.9858)
[Quality]   PSNR-RGB 26.58 dB   (min  25.50 / max  28.82)
[Quality]   worst frame #60    PSNR-Y  35.37 dB  (SSIM 0.9105 / RGB 31.05 dB)
```

SSIM is the standard Wang et al. metric (11×11 Gaussian window, σ=1.5) in
`src/quality.rs`. Unsurprisingly, PSNR-RGB runs well below PSNR-Y — the chroma
planes are subsampled 2:2 and quantized with the much coarser JPEG chroma
tables, so color fidelity is the binding constraint, exactly as in the original.
Lossless frames (e.g. a fully static segment) show as `∞`. The `worst frame`
line names the weakest frame (lowest PSNR-Y, with its own SSIM/RGB) — in
practice this is a scene cut or a motion burst that lands between keyframes
(cuts exactly on a keyframe boundary re-encode cleanly and won't show up). The
report is computed with a rayon-parallel Gaussian blur that scales with cores
(it is the single biggest per-frame cost when enabled — measured ~60% of
compile instructions — so parallelizing it matters); `--no-quality` now
skips the SSIM computation entirely, not just the printed lines, which makes
scripted batch compiles ~2x faster still.

**Scene-cut keyframes (on by default):** `--profile` compares each frame's
luma against the previous reconstruction and, when the mean absolute
difference exceeds a hard cut threshold (`SCENE_CUT_MAD`, a threshold that
normal in-clip motion never reaches), re-encodes the frame as a fresh
keyframe instead of a stale motion-predicted inter frame. Keyframes are
self-describing, so every ASCILINE decoder handles them at any point in the
stream. This both **fixes the worst-frame quality collapse at cuts** and
usually **shrinks the file** — the frames after the cut no longer chase a
stale prediction (measured: worst frame at a cut goes 35.4 → 36.7 dB while
the 4s clip drops from 172 KB to 164 KB, including the extra keyframe).
`--no-scene-cut` restores the original fixed-cadence behavior; the detector
is off by default inside the library so the encoder stays bit-exact with
`codec.py` unless the compiler enables it.

The encoder itself is **parallelized with rayon**: every 8×8 block (motion
search, prediction, DCT, quantization, skip decision, reconstruction) is
computed independently in a parallel phase, then a serial phase assembles the
skip mask, motion vectors and the DC-DPCM'd zigzag stream in raster order
(the DPCM predictor chain is inherently serial). The RGB↔YUV conversions and
the report's SSIM blur are parallel too (the blur batches all five windowed
moments into one pass and uses mirror-index LUTs instead of per-pixel
`rem_euclid`). zlib uses flate2's pure-Rust `miniz_oxide` backend — measured
(`experiments/compare_zlib_backends.sh`) to produce ~23% smaller `.ascf` files
than `zlib-rs` on the adaptive pixel path at the same level, with the profile
path a wash and no meaningful speed difference either way.
Output is bit-identical regardless of thread count — verified by a
determinism test (1 vs 8 threads) and by the cross-implementation vectors.
Measured on a 15 s 720p clip at 480 cols (450 frames, 12 cores): **~31 s →
~17 s** with the quality report, and **~4.4 s** with `--no-quality` (which
now skips the SSIM computation, not just its printed lines).

`--quality-threshold N` turns the report into a **CI quality gate**: the
compile exits non-zero when the mean PSNR-Y of the lossy reconstruction falls
below N dB (requires a lossy compile and the quality report).
Note: combining `--profile` with `--quantize` measures against the
pre-quantized source, so the color numbers then look better than they would
against the original video.

The **adaptive pixel** path prints the same report whenever `--tolerance`
(temporal colour drift) or `--quantize` (colour depth) makes it lossy —
compared against the **original video frame** (not the quantized input), so
both loss sources show up (the comparison is the codec's *shown* framebuffer,
what players actually display after delta skipping). In pixel mode `--tolerance`
applies to every colour channel, exactly like `codec.py`; the ASCII mode's
character plane stays exact but that path doesn't print a report:

```
[Quality] Adaptive pixel reconstruction vs source (120 frames, tolerance=8, quantize=2):
[Quality]   PSNR-Y   41.24 dB   (min  39.15 / max  43.36)
[Quality]   SSIM-Y   0.9821      (min 0.9704 / max 0.9921)
[Quality]   PSNR-RGB 40.43 dB   (min  38.32 / max  42.66)
[Quality]   worst frame #63    PSNR-Y  39.15 dB  (SSIM 0.9704 / RGB 38.32 dB)
```

A `∞` result is honest, not a bug: when every cell exceeds the tolerance (fast
motion) or full-frame encoding wins the race, the codec genuinely loses
nothing. Lossless compiles (`--pixel` with tolerance 0 / quantize 0) skip the
report entirely.

One nuance: the encoder's forward DCT uses plain f64 loops where `codec.py`
runs numpy/BLAS, so on rare rounding or tie boundaries it may select slightly
different coefficients or motion vectors than the Python encoder. Both streams
are valid and decode identically on every ASCILINE decoder — compatibility is
in the bit-exact decode direction, which is what the tests verify.

## Sample clips — format evidence

The original project demonstrates its output with stills; here is the same
comparison for this port, rendered **by our own decoders**: `asciline-render`
headlessly rasterizes the compiled `.ascf` (pixel mode = coloured blocks, ASCII
mode = the palette characters in an 8×8 bitmap font) straight from the codec
frames a player would decode. Source: an 8 s, 640×360 excerpt of the
Creative-Commons-licensed **Big Buck Bunny** cartoon — © Blender Foundation /
peach.blender.org, CC BY 3.0. Full attribution and checksums are in
[`samples/SOURCE.md`](samples/SOURCE.md).

| Output | What it is | File |
| :--- | :--- | :--- |
| <img src="samples/images/cartoon_source.png" width="400" alt="Big Buck Bunny source frame"/> | original cartoon source | — |
| <img src="samples/images/cartoon_ascii.png" width="400" alt="Big Buck Bunny ASCII mode"/> | ASCII mode (mode 4) | `samples/big_buck_bunny_ascii.ascf` |
| <img src="samples/images/cartoon_pixel.png" width="400" alt="Big Buck Bunny PIXEL mode"/> | PIXEL mode (lossless adaptive) | `samples/big_buck_bunny_pixel.ascf` |
| <img src="samples/images/cartoon_profile.png" width="400" alt="Big Buck Bunny profile mode"/> | `--profile` lossy DCT, QF=70 | `samples/big_buck_bunny_profile.ascf` |

The GitHub-native animated comparison is below. It uses the same cartoon
frames in all three panels:

<img src="samples/evidence/cartoon_compare.gif" width="960" alt="Big Buck Bunny source, lossless pixel, and lossy profile comparison"/>

For a less compressed view, use the larger two-panel comparison and center-detail
inspection:

<img src="samples/evidence/cartoon_source_profile_large.gif" width="960" alt="Large Big Buck Bunny source and profile comparison"/>

<img src="samples/evidence/cartoon_detail_compare.gif" width="960" alt="Big Buck Bunny center detail source and profile comparison"/>

Play the samples yourself:

```sh
asciline-player samples/big_buck_bunny_profile.ascf   # terminal player
asciline-render samples/big_buck_bunny_profile.ascf --out frames \
  && ffmpeg -framerate 30 -i frames/frame_%06d.ppm out.mp4
# the original static_player/ and Studio IDE also open .ascf files
```

The `--profile` file is the headline: it retains recognizable cartoon detail
while using substantially fewer bytes — **9.78 MB lossless pixel → 451 KB
profile (~22× smaller)** on this 8-second excerpt (tag 6 AQ + half-pel, the
default profile mode; the reported PSNR/SSIM measures how close the lossy
reconstruction is to the source). The exact PSNR/SSIM report, including
the worst frame, is in
[`samples/big_buck_bunny_profile_quality.txt`](samples/big_buck_bunny_profile_quality.txt).
The QF=40/70/90 size-quality trade-off is:

| QF | Profile size | Pixel/profile | PSNR-Y | SSIM-Y | PSNR-RGB |
|---:|---:|---:|---:|---:|---:|
| 40 | 304,267 B | 32.1× | 36.73 dB | 0.9706 | 31.17 dB |
| 70 | 451,574 B | 21.7× | 39.54 dB | 0.9827 | 32.95 dB |
| 90 | 794,558 B | 12.3× | 44.57 dB | 0.9928 | 35.09 dB |

The generated matrix is also available at
[`samples/big_buck_bunny_quality_matrix.md`](samples/big_buck_bunny_quality_matrix.md).

### Speed versus playback rate

The comparison video is synchronized: every panel has its own **30 fps display
label** because all three outputs preserve the source clip's playback rate.
Offline compile speed is a separate measurement:

| Format | Display FPS | Compile FPS | Output |
|---|---:|---:|---:|
| ASCII mode | 30 | 216.2 | 2,620,569 B |
| PIXEL lossless | 30 | 115.4 | 9,779,783 B |
| PROFILE QF=70 (tag 6 AQ + half-pel) | 30 | 140.4 | 451,574 B |
| PROFILE QF=70, no quality report | 30 | 187.5 | 451,574 B |

These are representative measurements on the pinned 240-frame excerpt; compile
FPS means frames processed per wall-second, not playback FPS. The profile's
±7 motion search (the default) is ~4.6× the SAD work of codec.py's ±3, plus
the half-pel refine and the per-block AQ variance map, so profile compile is
slower than a ±3 tag-4 baseline (`--r-search 3 --aq 0 --no-hpel` trades back
the size/quality gain for original speed); display FPS is unaffected. The full
report and rerun script are
[`samples/big_buck_bunny_speed_analysis.md`](samples/big_buck_bunny_speed_analysis.md)
and `experiments/measure_sample_speed.sh`. GIFs are intentionally downsampled
previews and must not be used to compare playback speed; use the synchronized
MP4s and this table.

### Real video artifacts

The full-resolution MP4 artifacts prove the claims that stills cannot, while
these GIFs are the versions GitHub can display inline:

- <img src="samples/evidence/cartoon_profile.gif" width="560" alt="Big Buck Bunny profile-only playback"/>
- <img src="samples/evidence/cartoon_difference.gif" width="960" alt="Big Buck Bunny amplified difference"/>

See [`samples/README.md`](samples/README.md) for an evidence guide,
quality-metric definitions, and reproduction methodology.

| Video | What it shows |
| :--- | :--- |
| [`samples/evidence/cartoon_compare.mp4`](samples/evidence/cartoon_compare.mp4) | SOURCE \| PIXEL \| PROFILE side-by-side at **240 columns** (3× the still resolution), 30 fps, labels + measured PSNR burned into each frame |
| [`samples/evidence/cartoon_profile.mp4`](samples/evidence/cartoon_profile.mp4) | profile-only reconstruction at 30 fps |
| [`samples/evidence/cartoon_difference.mp4`](samples/evidence/cartoon_difference.mp4) | source, profile, and explicitly 4× amplified difference panels |
| [`samples/evidence/cartoon_wire_120fps.mp4`](samples/evidence/cartoon_wire_120fps.mp4) | actual WebSocket wire frames from 60 fps cartoon content, useful as a transport illustration |

### Real 60 fps footage (drone flight)

The cartoon is 30 fps, so it cannot *show* faster-than-30 playback. For that,
the evidence uses a genuine **720p60 drone flight** — *Family Christmas Drone
Flight 4k 60FPS, Nashville, Michigan* by Joseph Challender, CC BY 3.0
(~482 unique hashes across 480 decoded frames — real aerial motion, not
duplicated frames). It is compiled and rendered at its native **60 fps**
(`--fps 60`, because the offline compiler otherwise keeps the original's >30
fps decimation default):

<img src="samples/evidence/drone_compare.gif" width="960" alt="60 fps drone flight source, lossless pixel, and lossy profile comparison"/>

Every panel is labeled **clip 60 fps**, and the full-resolution MP4 is
[`samples/evidence/drone_compare.mp4`](samples/evidence/drone_compare.mp4)
(1440×288, 60 fps, 480 frames). Profile-only playback at 60 fps:

<img src="samples/evidence/drone_profile.gif" width="560" alt="60 fps drone flight profile-only playback"/>

On this 8-second, 480-frame clip the lossy profile is **10.1 MB lossless pixel
→ 417 KB (~24× smaller)** at **PSNR-Y 40.29 dB / SSIM-Y 0.9632** (worst frame
#192, PSNR-Y 36.14 dB). Full report:
[`samples/drone_profile_quality.txt`](samples/drone_profile_quality.txt).
Attribution and checksums are in [`samples/SOURCE.md`](samples/SOURCE.md).

### Unique-frame throughput proof

The visual and numerical proof for the substantial FPS claim is separate from
cartoon quality. The inline GIF shows actual wire frames from a genuine 120 fps
source with a live wire-frame counter:

<img src="samples/evidence/throughput_120fps.gif" width="800" alt="Unique 120 fps source captured from the ASCILINE wire"/>

The full MP4 is [`throughput_120fps.mp4`](samples/evidence/throughput_120fps.mp4).

Every source frame is checked with `framemd5`, and the benchmark records source
frames, unique hashes, server-sent frames, and timestamp-derived wire rate:

| Target | Unique source frames | Server sent | Measured wire rate |
|---:|---:|---:|---:|
| 60 | 240 | 240 | 61.9 fps |
| 120 | 480 | 480 | 124.9 fps |
| 240 | 960 | 960 | 249.3 fps |
| 480 | 1,920 | 1,920 | 494.7 fps |

This proves the current machine delivered **unique frames above 60 fps**,
including 120/240/480 fps targets. It is a measured benchmark, not an
unlimited guarantee on every machine; the practical ceiling depends on source
decode, grid size, codec mode, CPU, and network. Full methodology and logs:
[`samples/README.md`](samples/README.md),
[`samples/evidence/throughput_matrix.md`](samples/evidence/throughput_matrix.md),
and [`samples/evidence/throughput_benchmark.log`](samples/evidence/throughput_benchmark.log).

### Display runs at the source's native rate (terminal player)

The throughput numbers above measure the server/wire side. The question a
viewer actually cares about — *will it display faster than 30 fps?* — is a
separate measurement, and the answer is yes: the terminal player (which is not
display-refresh-bound like a browser) renders the source at its native rate.
Repeated wall-time runs on a deterministic 4 s source:

| Source | Frames | Player wall | Real-time? |
|---|---:|---:|---|
| 30 fps | 120 | 4.40 s | yes |
| 60 fps | 240 | 4.35 s | yes |
| 120 fps | 480 | 4.30 s | yes |

A 4 s clip that completes in ~4 s is playing in real time at that frame rate.
The source, not the software, sets the ceiling: a 30 fps cartoon displays at
30 fps, a 120 fps source at 120 fps. Browsers are capped by the display refresh
rate, so the terminal is the honest proof. Full report:
[`samples/evidence/player_display_benchmark.md`](samples/evidence/player_display_benchmark.md),
rerun with `experiments/measure_player_display.sh`.

The samples are committed; regenerate visual quality artifacts with
`experiments/make_samples.sh`, throughput artifacts with
`experiments/measure_throughput.sh`, and the display benchmark with
`experiments/measure_player_display.sh`.

## Architecture

```
┌─────────────┐  pipe: raw RGB24   ┌──────────────┐  bounded    ┌──────────────────────┐
│ ffmpeg child│  (cols×rows×3/frame)│ decode thread│  channel   │ async task:          │
│ scale+fps   │──────────────────▶│ (FrameReader)│───────────▶│ map (rayon) + adaptive│
│ filters     │                    │              │            │ encode (blocking pool)│
└─────────────┘                    └──────────────┘            │ + pacing + WS send    │
                                                               └──────────────────────┘
```

- `src/video.rs` — ffprobe probing + ffmpeg `rawvideo` pipe decoding
- `src/mapper.rs` — pixel → `[char,R,G,B]` / `[B,G,R]` framebuffers (row-parallel)
- `src/codec.rs` — adaptive encoder + decoder (RAW/ZLIB/DELTA/RLE_FULL, keyframes)
- `src/profile.rs` — tag-4 lossy DCT profile encoder + decoder (motion search,
  integer DCT, zigzag RLE, DC DPCM) — used by `--profile` and `.ascf` playback
- `src/quality.rs` — PSNR / SSIM (Gaussian-window) metrics for the `--profile`
  quality report
- `src/filters.rs` — gray LUT (brightness/contrast/gamma/invert) + unsharp mask
- `src/protocol.rs` — INIT handshake, `.ascf` container
- `src/server.rs` — axum HTTP + WebSocket streaming pipeline
- `web/` — the original frontend, served as-is

## Validation

```bash
cargo test                    # 53 tests: 41 unit + 12 malformed-input fuzz/proptests
                              # (codec + profile round-trips incl. DELTA wire format,
                              #  tolerance semantics, scene-cut keyframes, thread-count
                              #  determinism, decoder hardening regressions, …)

`asciline-compile --profile --quality-threshold 35 clip.mp4` # fail CI if mean PSNR-Y < 35 dB

# Cross-implementation, bit-exact codec checks (adaptive):
python3 experiments/gen_python_vectors.py > experiments/vectors_python.bin
cargo test --test decode_python_vectors -- --ignored    # Rust decoder ↔ Python codec.py
node experiments/check_rust_vectors.js                  # Rust encoder ↔ shipped codec.js
# (the vector generator includes mostly-static cases so the DELTA wire path is
#  exercised in both directions — the original harness never emitted deltas)

# Cross-implementation, bit-exact codec checks (tag-4 lossy DCT profile):
python3 experiments/gen_profile_vectors.py > experiments/vectors_profile_py.bin
cargo test --test decode_profile_vectors -- --ignored  # Rust ProfileDecoder ↔ Python ProfileEncoder
cargo test --test roundtrip_profile -- --ignored       # Rust ProfileEncoder round-trip + vectors
node experiments/check_profile_vectors.js              # Rust ProfileEncoder ↔ shipped codec.js

cargo test --test e2e_server -- --nocapture             # boots the real server, WS INIT + frames,
                                                         # plus the hardening guards (healthz, token 401s,
                                                         # --max-clients 503)
cargo test --test load_server                           # --max-clients under real contention
                                                         # (overflow rejected, slot reuse after disconnect)
cargo test --test fuzz_malformed                        # proptest: no input may panic a decoder

# libFuzzer harnesses (nightly + clang): the same guarantee with a mutation
# engine, seeded from real compiled frames (fuzz/corpus, regenerated by
# experiments/make_fuzz_corpus.sh)
cargo +nightly fuzz build
cargo +nightly fuzz run fuzz_ascf_stream -- -max_total_time=30

cargo test --release --test bench_encode -- --ignored --nocapture   # map+encode benchmark
python3 experiments/bench_python.py                     # same benchmark for the Python stage
node experiments/fps_count.js <port> 3                  # measure live streamed fps
```

## Not ported / differences

- `yt-dlp` / YouTube URL playback (local files, folders, playlists, webcams only)
- the Python server's interactive `/help` command loop

See [NOTICE](NOTICE) for frontend attribution and the license.
