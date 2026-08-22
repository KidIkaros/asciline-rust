---
phase: 02-test-foundation
plan: 02
subsystem: player/bin-server/video
requirements: [TEST-02]
---

# Plan 02-02 Summary: Pure-function tests across binaries + video

**Status:** COMPLETE · Commit `970d0a8`

## What was built
- src/bin/player.rs cfg(test) mod (8 tests): compute_grid fixed/auto
  landscape/portrait incl. clamp branches and 160-col cap; pad_x_per_line
  LF→CRLF normalization (+ doubled-CR quirk pinned); pixel_to_ansi_cells
  BGR wire layout + partial-pixel tail; render_ansi exact minimal frame,
  RLE single-escape repeats, GLOBAL across-row color tracking, pad_y/pad_x
  shaping, glyph preservation.
- src/bin/server.rs: find_web_dir structural pin (resolves a real dir in
  cargo-test cwd; never panics/empty).
- src/video.rs ffmpeg_cmd_tests (5): build_ffmpeg_cmd argument assembly via
  stable Command::get_args — base invocation, -ss placement/omission,
  format_fps styling in -vf, hflip append, v4l2 webcam prefix ordering +
  no-seek rule.

## Notes
Three RED cycles came from my mis-transcriptions (scale=W:H colon form not
WxH; base flags preceding the v4l2 group; round-half-away arithmetic) —
tests now assert verified actual behavior. No source changes needed
anywhere in this plan: pure pinning.
