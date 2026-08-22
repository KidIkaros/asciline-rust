# ASCILINE Rust — v0.2.0

A from-scratch Rust re-implementation of [ASCILINE](https://github.com/YusufB5/ASCILINE):
real-time ASCII video rendering with no 30 fps cap. The wire protocol stays
byte-compatible with the original browser client, and the lossy profile codec
now rivals purpose-built encoders.

## Binaries

- **asciline-server** — drop-in replacement for `stream_server.py` (axum +
  WebSocket): INIT handshake, adaptive codec frames, `/audio` MP3, `/scrub`
  thumbnails, pause/seek/filter/reinit, backpressure, webcam/folders/playlists.
- **asciline-player** — true-color terminal player with **interactive seek**
  (also plays `.ascf` clips directly).
- **asciline-compile** — `.ascf` compiler: lossless adaptive codec or the
  lossy DCT `--profile` (tags 4–7), PSNR/SSIM quality reports,
  `--quality-threshold` CI gate, and **`--target-size` rate control**.
- **asciline-render** — live terminal renderer; also a WebSocket client
  (`--live`) for streaming straight into any terminal.

## Highlights since v0.1.0

### Codec (lossy DCT profile)
- **Adaptive quantization (tag 5, `--aq 2|4`)** — x264-style per-block quant:
  +2.25 dB PSNR-Y on Big Buck Bunny at +38% size; ~10% smaller at equal quality.
- **Half-pel (tag 6) and quarter-pel (tag 7, default) motion** −3.1% size AND
  +0.72 dB simultaneously vs integer-pel.
- **Rate control (`--target-size`, wire-compatible)** — pick the size, get the
  file: per-keyframe QF allocation lands targets from 0.5× to 3.7× natural size
  within ±5% in typically 2–3 encode passes.
- Decode throughput proven non-binding: tag-7 decodes at ~950 fps at cols=240
  (~15× a 60 fps display).

### Robustness & correctness
- Server no longer wedges when looped media disappears (no more ffprobe spin,
  no more leaked client slots); ffmpeg dying mid-stream is surfaced as an error
  instead of silently looking like end-of-file.
- Unknown codec tags fail loudly in BOTH decoders (Rust + browser) instead of
  garbling or freezing — forward-compat contract pinned by CI.
- ffprobe moved off async workers; MSRV enforced (`rust-version = "1.87"` +
  dedicated CI job); single websocket stack in the dependency tree.
- Nightly cargo-fuzz smoke across four decoder targets with a committed,
  byte-reproducible corpus; property-based malformed-input harnesses.

### Engineering
- Library feature gates: `cargo check --no-default-features` builds a lean
  decoder-only library (367 crates instead of 1200+).
- `src/profile/` and `src/server/` split into focused modules behind unchanged
  public APIs — proven bit-exact by differential harnesses and 106 tests.
- Coverage measurement in CI; flaky test-infra port race eliminated.

## Requirements

- Linux x86_64 · Rust 1.87+ (only when building from source)
- `ffmpeg` + `ffprobe` on PATH (decode, audio, thumbnails)

## Install

```sh
./install.sh            # builds with cargo, installs to ~/.local/bin
```

## Quick start

```sh
asciline-server video.mp4 --cols 240             # open http://localhost:8000
asciline-server --folder videos --loop            # kiosk mode
asciline-compile video.mp4 --profile --qf 70 --out clip
asciline-compile video.mp4 --profile --target-size 400K --out clip.400k
asciline-player clip.ascf
```

Docker: `docker build -t asciline-server . && docker run -p 8000:8000 -v $PWD/videos:/srv/asciline/videos asciline-server`

See `README.md` for the full flag reference, validation instructions, and the
quality/size evidence tables.
