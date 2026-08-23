---
phase: 05-chroma-aq
plan: 03
subsystem: evidence/docs
requirements: [CAQ-03]
---

# Plan 05-03 Summary: measurement, verdict, doc sync

**Status:** COMPLETE · Commit `8b1d04a` · Verdict: ADOPT OPT-IN (user decision at checkpoint)

## Measurement (release build, QF=70 cols=240, samples/profile_chroma_quality.txt)
| clip | tag7 | tag8 | ΔRGB | Δsize |
|---|---|---|---|---|
| BBB | 472,221 B / RGB 32.96 | 501,355 B / RGB 33.59 | +0.63 dB | +6.2% |
| drone | 467,210 B / RGB 37.54 | 487,527 B / RGB 37.90 | +0.36 dB | +4.4% |

Quality criteria passed; same-QF size failed; equal-quality framing
(baseline needs ~QF76/+10% to match) => adopted opt-in per user decision.

## Deliverables
- README: --caq row + measured section + quickstart line
- QUALITY_PLAN §3b with full table + methodology note
- CHANGELOG Added + Fixed entries; root ROADMAP item marked done
- samples/evidence/chroma_caq_ab.gif (+.mp4) side-by-side

## Bonus bug caught by evidence tooling
render.rs/player.rs routed only tags 4-7 to ProfileDecoder — terminal
playback of tag-8 files failed. Both routers fixed; the failure was found
precisely because the A/B script drives the real binaries, not the library.
