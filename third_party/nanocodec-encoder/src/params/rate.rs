//! Rate control's parameters (`rate.*`).

param_group! {
    /// Frame-level quantizer policy shared by fixed QP and rate control
    /// (`qp_cadence.rs`, `rate_control.rs`).
    pub struct RateParams ("rate") {
        cadence_period: 4.0, [1.0, 16.0],
            "pseudo-layer period on the four-frame chunk grid: 4 boosts every chunk's first frame (SVT flat IPP), 8 every even chunk's; 1 codes every P frame at the same quantizer; rounded first, other values are refused",
        // One cadence for every codec and rung since 2026-12-09: AV1 medium's own (the engine's
        // 3 at its old 1.4x scale; start-up 4 x 1.4, leaf 2 x 1.4), with the inherited depth's
        // deep extension (`structure.depth_max`). Applied to the other codecs at medium
        // (main's binary, 16-clip fast loop): H.264 -1.46, HEVC -2.89, VP9 -1.80, AV2 -0.23.
        cadence_base_boost: 4.2, [0.0, 12.0],
            "QP units finer on every period-th P frame: higher refines inherited background more but spends more there",
        cadence_startup_period: 8.0, [0.0, 16.0],
            "pseudo-layer period of the first `rate.cadence_startup_frames` after a key (0 = `rate.cadence_period` throughout; 1, 4 or 8 as `rate.cadence_period`, other values are refused): a deeper start-up cadence refines what the frames after a key inherit, the ordinary period keeps long static scenes from spending most bits on rare base frames",
        cadence_startup_base_boost: 5.6, [0.0, 12.0],
            "with `rate.cadence_startup_period`, QP units finer on its base frames (0 = `rate.cadence_base_boost`)",
        cadence_startup_frames: 100.0, [0.0, 3600.0],
            "with `rate.cadence_startup_period`, frames after a key it covers (rounded up to its next base frame)",
        cadence_motion_gate: 1.0, [0.0, 1.0],
            "1 also gives the full cadence to frames with little camera motion and a low compensable share (clean low-motion scenes whose still-block share is low, e.g. conference); 0 scales it by the still share alone",
        cadence_max_camera_motion: 2.0, [0.0, 16.0],
            "motion gate: camera motion (luma samples per frame) at which it stops adding strength (full below 75% of it): higher keeps the cadence under more camera motion",
        // 0.40: the former layer gate's limit in the unit of
        // `Scene::compensable_share`.
        cadence_max_compensable: 0.40, [0.0, 1.0],
            "motion gate: compensable share of the frame difference at which it stops adding strength (full below 75% of it): higher keeps the cadence on more compensable motion",
        // 2.8, AV1 medium's (its 2.0 at the old 1.4x scale), one value for every codec and rung
        // (2026-12-09): the uniform cadence is AV1 medium's own. Leaf sweep (local fast loop, 16
        // clips, six codecs at medium): 2.8 against 2.0 not separated on any codec (pooled
        // per-clip -0.32 against -0.47, intervals overlapping), and 2.8 keeps AV1 medium's
        // streams; 1.4 the only value clearly worse than shipped (+0.39 [+0.09, +0.70]).
        cadence_leaf_penalty: 2.8, [0.0, 6.0],
            "QP units coarser on odd-position P frames: higher saves bits on frames nothing at base level refers back to",
        first_key_boost_scale: 2.5, [1.0, 8.0],
            "rate control: first key budget multiple of the normal key budget: higher codes the picture every later frame inherits finer, at more start-up debt",
        // Retired 2026-12-07 (owner): the look-ahead no longer feeds rate
        // control. The name stays accepted, doing nothing, so the benchmark
        // record's stored commands (`docs/benchmark-fairness.toml`) and the
        // cached points keyed on them stay valid.
        first_key_lookahead_off: 0.0, [0.0, 1.0],
            "retired, accepted and ignored: the start-up look-ahead no longer feeds rate control (kept so stored benchmark commands stay valid)",
        controller: 0.0, [0.0, 5.0],
            "the rate controller (`rate_control/api.rs` `ControllerKind`): 0 = the default level controller driven through the `RateControl` trait (`rate_control/default_controller.rs`); 1 = fixed-share, the reference implementation (single-layer streams); 2 = one-pass RTC; 3 is reserved; 4 = an alias of 0; 5 = default planner with experimental RTC packet forecasting and retries",
        startup_lookahead: 1.0, [0.0, 1.0],
            "1 lets the encoder ask for the second source frame before coding the first (`Encoder::wants_look_ahead`: the fixed-QP moving-camera offset reads it; rate control reads none); 0 asks for none in any codec or rate mode, so the first frame is coded as soon as it arrives (benchmarks against encoders run without lookahead)",
        // 0.8, chosen under the 1.0 re-code ceiling (`rate.recode_overflow`,
        // now 1.15; 1.0 is `RateControlConfig::strict_buffer`): the key's
        // share of the buffer is ours. rc_oracle, medium, draw 2026-11-21 quick (24 clips
        // x 4 rungs, 150 f), J against 0.6.0 (cap off, ceiling 1.4) for cap
        // 0.30 / 0.60 / 0.80 / 1.0 / off: AV1 +4.35 / +1.74 / +1.53 / +1.52
        // / +1.61 %, HEVC +5.03 / +1.75 / +1.39 / +1.36 / +1.45, H.264 +4.71
        // / +2.17 / +1.90 / +1.92 / +1.93. Past 0.8 nothing gains and AV1
        // passes one buffer (peak 1.02; 0.8: 1.00, 0 of 94 points over;
        // H.264's peak 1.04 is one 10 fps 720p clip at 66-132 kbps whose
        // frames sit at QP 51). docs/handoff/rate-control.md "Buffer as a
        // hard bound (0.6.1)".
        // 1.0 since 2026-11-22 (under the 1.15 ceiling; docs/handoff/
        // rate-control.md "Key distance"): with periodic keys the static,
        // crowd and drone keys sat at the 0.8 cap. nceval.train at both key
        // shares (base df1506a5, each rung's front k), L3 150 f / final check
        // 600-900 f at 1/150 and 1/300: H.264 medium -0.14 / -0.77 %, fast
        // -0.37 / -0.87, faster -0.25 / -0.93; HEVC medium -0.53 / -1.14;
        // VVC medium -0.43 / -0.78, fast -0.07 / -0.97, faster -0.12 / -0.73;
        // AV1 medium -0.15 / -0.72, fast -0.13 / -0.65; VP9 fast -0.25 /
        // -1.14. Ejected on L3 (the first key's cost at 150 f with one key;
        // the final check BETTER on every one, -0.58..-0.79 %) and pinned
        // 0.8 there: HEVC fast and faster, AV1 faster, VP9 medium and
        // faster, AV2 medium, fast and faster; unscreened rungs pinned 0.8;
        // H.264 medium held at 0.8 for `static_recovery` (nc-h264
        // DEFAULT_PARAMS).
        // Long single-key runs (1200 f, 3 clips x 4 rungs): AV1 J -1.10 %,
        // H.264 -1.44 %, peak <= 1.15 buffers, no drift.
        // 0.85 for every codec and rung since 2026-12-09 (uniform settings, owner order; the
        // codecs had 0.7, 0.85 and AV2 0.4..1.0). The engine's previous 1.0 fails
        // `static_recovery` on layered H.264 (frame 20: 39.92 dB against 43.54), as H.264 at
        // 0.8 had been held for; 0.85, H.264's and VP9's value, passes it.
        key_cap_buffer: 0.85, [0.0, 4.0],
            "rate control: most bits any periodic key may take, as a multiple of the buffer (0 = none): lower keeps mid-stream keys from filling the receiver's buffer",
        /// The first key apart (1.0 by default; 0 falls back to `key_cap_buffer`).
        /// Why the first key and not a key-distance term: the first key has no
        /// inter level to plan against, takes the start-up boost
        /// (`rate.first_key_boost_scale`) and `rate.key_cap_frames_first` plus
        /// causal R2 refinement; keeping `key_cap_buffer_first = 1.0` leaves
        /// single-key 150-frame streams unchanged while periodic keys use the
        /// tighter `key_cap_buffer` -> `key_cap_buffer_still` schedule.
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        key_cap_buffer_first: 0.8, [0.0, 4.0],
            "rate control: most bits the stream's first key may take, as a multiple of the buffer (0 = `rate.key_cap_buffer`): lower starts coarser and quicker, apart from the periodic keys' cap",
        // Stillness-adaptive periodic-key cap (600f 1/150+1/300, n=24, --strict-buffer, 2026-11-27):
        // 0.40 -> 1.00 via fixed_camera(still_share) vs flat 1.0: AV1 J -0.29% [-0.76, +0.13],
        // AV2 -0.12% [-0.32, +0.09], HEVC +0.02% [-0.40, +0.43], H.264 +0.15% [-0.25, +0.64],
        // VVC +0.35% [-0.09, +0.78], VP9 +0.42% [+0.12, +0.75] (0 guards on all 6 codecs).
        // The 11-23 baseline value (2026-11-28): its later adoption is replayed through the front gate.
        key_cap_buffer_still: 1.0, [0.0, 4.0],
            "rate control: periodic-key buffer cap lifted linearly toward this multiple on fixed-camera scenes (`still_share > 0.8`, via `fixed_camera(still_share)`) so static GOPs avoid the two-stage re-quantization tax while moving/talking-head scenes keep the tighter `rate.key_cap_buffer` (0 = off)",
        // Causal R2 first-key refinement (L3 n=98, 150f, --strict-buffer, 2026-11-26):
        // H.264 J -1.15% [-1.40, -0.33], VVC -0.83% [-1.15, -0.27], AV1 -0.50% [-0.84, -0.10]
        // (0 guards); HEVC -0.97% [-1.37, -0.28] (1-clip 10s pulse f=450 1-QP boundary flip).
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        key_cap_frames_first: 12.0, [0.0, 60.0],
            "rate control: most bits the stream's first key may take, in mean frames (0 = off)",
        // The layer ladder anchors the inter level at T0, so a layered
        // stream's key was planned against its finest frame. 1 plans it
        // against the mini-GOP's mean step instead (`level_mean_offset`).
        // AV1 Veryfast + fixed L1T3, final-check vs shipped Veryfast (2026-11-16,
        // 27 clips, keys every 10 s): J +0.67% [+0.26, +1.11], periodic-key
        // pulse -0.86 dB; `pool_crowd_mot_mot17_04` 97k pulse 2.83 -> 0.64 dB.
        // As an engine default it cost Faster (adaptive layers) AV1 J +1.13%
        // [+0.59, +1.72] (worst-1% VMAF +2.64%), H.264 +0.36% [+0.12, +0.64]:
        // over 10 s GOPs their finer keys pay back, so 0 stays the default.
        key_level_mean: 0.0, [0.0, 1.0],
            "rate control: share of the layer ladder's mean offset a layered stream's key is planned against (0: T0's level, its finest frame; 1: the mini-GOP's mean step): higher codes layered keys coarser, closer to their P frames",
        // A key planned at the inter level's quantizer is only as good as
        // the inter frames where both code alike. Where the inter frames
        // reach more at that quantizer (finer-coded base frames, a still
        // scene refining past the last key), the key lands below them. AV1
        // Faster base-only, `pool_static_london_bus_540p` 389k: level 153
        // against Faster's 146, key 0.73 dB below Faster's; with 1, q141 and
        // 0.59 dB above Faster's. Default 1, final-check against 0 (draw
        // 2026-11-16, 600 f, keys every 10 s): AV1 Faster J -0.00% [-0.01,
        // +0.00], london_bus pulse -0.40 dB; H.264 Default +0.00% [+0.00,
        // +0.00]; no guard in either.
        key_quality_match: 1.0, [0.0, 1.0],
            "rate control: share of the way a key's quality requirement moves from the inter level's step toward the step that would bring the last key to the inter frames' running PSNR-Y (6.02 dB per octave of step; in the running unchanged-block share in full, in the rest only finer and bounded by that gain; never coarser than the level) (0 = off); measures the keys' and the last 16 inter frames' distortion where nothing else does; the buffers still bound it",
        // Off by default. Screened with the key RD search's gate
        // (docs/analysis/intra-selection-2026-11-21.md "Rate control"):
        // periodic keys sit at the inter level, so a cheaper-coding key
        // keeps its quantizer and banks nothing.
        key_level_finer: 0.0, [0.0, 6.0],
            "rate control: QP units finer than the quality requirement (the inter level) a key with an inter level is planned at; the buffers still bound it (0 = off): higher invests more in the periodic keys later frames inherit",
        // The key's room is the physical buffer's, so the run-up keeps it
        // rather than the key borrowing: AV1 Fast base-only on
        // `pool_external_meva_admin_720p_536p` (194k, keys every 300) lost
        // its second key to a 125 kbit inter burst four frames before it
        // (allowance 131 kbit against Fast's 207). Engine default since
        // 2026-11-16 (shared first): final-checks (draw 2026-11-16, 600 f,
        // keys every 10 s) AV1 Default J -0.01% [-0.03, -0.00], H.264
        // Default -0.06% [-0.11, -0.02], no guard; AV1 Fast base-only
        // -2.44% (pulse guard +1.86 dB) -> -2.90% [-3.43, -2.41], no guard.
        key_reserve: 1.0, [0.0, 1.0],
            "rate control: share of a periodic key's room with empty buffers (peak and strict buckets, `key_allowance`) that the inter frames before it keep free: an inter frame may take at most what leaves that room once the frames up to the key have drained, and is re-coded coarser past it (0 = off): higher keeps a burst just before a key from starving it",
        key_repay_seconds: 5.0, [0.1, 60.0],
            "rate control: longest time over which a key's extra bits are repaid by the following P frames (the key period if shorter), and the debit term's horizon: lower recovers sooner after a key in long or single-key streams",
        key_repay_still_from: 0.5, [0.0, 1.0],
            "rate control: running share of unchanged 8x8 blocks from which a scene counts as still for `rate.key_hold_still`",
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        first_key_keep_loan: 1.0, [0.0, 1.0],
            "rate control: share of the uncapped first key's loan kept scheduled when a first-key cap (`rate.key_cap_frames_first` or `rate.key_cap_buffer_first`) binds, so the bits the cap saves flow to the early inter frames (the refinement frame) instead of being repaid",
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        first_key_refine_qp: 9.0, [0.0, 18.0],
            "rate control: QP units finer than the first key that the refinement frame (`rate.first_key_refine_frame`) codes its well-predicted blocks at, per block by motion-compensation goodness (0 = off): higher re-sends more of the first key's lost detail",
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        first_key_refine_frame: 2.0, [1.0, 4.0],
            "rate control, with `rate.first_key_refine_qp`: which inter frame refines the first key (1 = frame 1; 2 = frame 2, after an ordinary frame 1; 3 = split: the surest blocks on frame 1, the remaining consistent ones on frame 2); a layered stream refines on the first base-layer (T0) frames from there, the frames later frames predict from",
        first_key_refine_from: 0.5, [0.0, 1.0],
            "rate control, with `rate.first_key_refine_qp`: per-block MC goodness below which refinement weight is 0",
        first_key_refine_full: 0.85, [0.0, 1.0],
            "rate control, with `rate.first_key_refine_qp`: per-block MC goodness at which refinement weight reaches 1",
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        first_key_refine_mv_shoulder: 1.0, [0.0, 16.0],
            "rate control, with `rate.first_key_refine_qp`: per-block `|mv|` (px) below which no displacement decay is applied",
        first_key_refine_mv_scale: 3.0, [0.0, 32.0],
            "rate control, with `rate.first_key_refine_qp`: exponential decay scale (px) for `|mv|` above shoulder (0 = off)",
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        first_key_refine_cam_shoulder: 1.0, [0.0, 16.0],
            "rate control, with `rate.first_key_refine_qp`: `camera_motion` (px/frame) below which no global decay is applied",
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        first_key_refine_cam_scale: 2.0, [0.0, 32.0],
            "rate control, with `rate.first_key_refine_qp`: exponential decay scale (px/frame) for `camera_motion` above shoulder (0 = off)",
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        first_key_error_damp: 0.7, [0.0, 1.0],
            "rate control: the share of the stream's first key's forecast error the learned key model's correction leaves out of later keys' forecasts (at most 0.95): higher trusts the first key's miss less, as it is coded unlike its successors (refinement, loan)",
        // 1, one uniform rule for every codec and preset (owner, 2026-12-10;
        // docs/handoff/key-frame-size.md item 22): the stream's first key is
        // planned at the coarser of the learned size model's cap-fitting level
        // and the bits-per-pixel prior's level for the same budget. Why: the
        // first key's size is critical and was tuned over days with the prior
        // forecast, which gave dark and low-detail pictures a small key; the
        // accurate learned forecast alone made every clip's first key the full
        // cap, and video-call content scored 4-13 points worse than main. No
        // look-ahead is allowed (benchmark fairness), so frame 0 alone decides.
        // 0 reproduces the previous streams (dd26fb3ff byte for byte: two
        // 150-frame streams and 144 first keys).
        // Fast loop (draw 2026-12-09, 16 clips, ranking only), 1 vs 0, score
        // [95 % interval], class means: H.264 veryfast -1.07 [-3.05, +0.03],
        // video call -7.90, static 0.00; AV1 medium -0.44 [-1.36, +0.13], video
        // call -3.80, static +0.34; H.264 medium -0.35 [-0.94, +0.02]; HEVC
        // medium -0.27 [-0.94, +0.28]. Darklight's first key, AV1 medium: 12.0
        // -> 3.9 frames of budget (main 2.7); never larger than at 0 on any clip.
        first_key_prior: 1.0, [0.0, 1.0],
            "rate control: when 1, the stream's first key is planned no finer than the step its codec's bits-per-pixel prior gives for the same budget (`RateModel::first_key_bits_per_pixel` x spatial activity at the seed quantizer: the sizing before the learned size model), so a key that prior forecast dear codes coarser",
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        first_key_refine_inter_8x8: 1.0, [0.0, 1.0],
            "rate control, with `rate.first_key_refine_qp`: when 1, the refinement frame allows 8x8 inter partitions (`planner.inter_min_log2=3`)",
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        first_key_refine_rd_split: 1.0, [0.0, 1.0],
            "rate control, with `rate.first_key_refine_qp`: when 1, the refinement frame runs the RD partition search (`planner.rd_split=1`)",
        // The uniform first-key setup (owner, 2026-11-30; docs/handoff/key-frame-size.md).
        first_key_refine_lambda_scale: 0.7, [0.0, 1.0],
            "rate control, with `rate.first_key_refine_qp`: the refinement frame's decision and planner `lambda_scale` are multiplied by this (0 = off)",
        // Zero-centered MC-confidence concentration on cadence base frames (L3 n=98,
        // 150f, --strict-buffer, 2026-11-26): HEVC -0.82%, VP9 -0.69%, AV1 -0.45%,
        // AV2 -0.30%, H.264 -0.27%, VVC -0.09% (0 guards on 5/6; HEVC 1-clip 10s pulse).
        // The 11-23 baseline value (2026-11-28): its later adoption is replayed through the front gate.
        base_mc_aq_qp: 0.0, [0.0, 12.0],
            "rate control: zero-centered per-block MC-confidence QP concentration on cadence base frames (f > 2, 0 = off)",
        // Zero-centered temporal-persistence QP concentration on non-initial keys
        // (2s periodic keys, 180f, --strict-buffer, 2026-11-26): improves quality
        // (+0.004..+0.020 dB) and cuts periodic-key pulse (-0.03..-0.08 dB) across
        // all 6 codecs at ~0% CPU and zero extra key bits.
        // The 11-23 baseline value (2026-11-28): its later adoption is replayed through the front gate.
        key_aq_qp: 0.0, [0.0, 12.0],
            "rate control: zero-centered per-block temporal-persistence QP concentration on non-initial key frames (key && f > 0, 0 = off)",
        loss_aware: 0.0, [0.0, 1.0],
            "rate control: 1 enables loss-aware CBR — tracks packet loss from receiver feedback (or `rate.loss_rate` / `set_packet_loss_rate`), caps key and inter frame sizes for high whole-frame arrival probability, backs off exponentially on consecutive lost keys, and reinvests saved key bits into following inter frames (0 = off)",
        loss_rate: 0.0, [0.0, 0.5],
            "rate control, with `rate.loss_aware`: explicit/initial packet loss fraction (0..0.5; 0 = estimate solely from feedback)",
        loss_key_prob: 0.20, [0.05, 0.95],
            "rate control, with `rate.loss_aware`: target whole-key-frame arrival probability `(1 - p)^N` used to derive the key-frame packet cap",
        loss_inter_prob: 0.10, [0.05, 0.95],
            "rate control, with `rate.loss_aware`: target whole-inter-frame arrival probability `(1 - p)^N` used to derive the inter/recovery frame packet cap",
        loss_min_key_packets: 4.0, [1.0, 16.0],
            "rate control, with `rate.loss_aware`: minimum key-frame packet cap under backoff (1200-byte RTP payloads)",
        loss_refine_frames: 6.0, [0.0, 30.0],
            "rate control, with `rate.loss_aware`: inter frames over which bits saved by loss-capping a key frame are reinvested (0 = off)",
        // 0.25 broke the H.264 layered static_recovery check: a starved
        // key's static half recovers on the undershoot it banks.
        debit_credit: 1.0, [0.0, 2.0],
            "rate control: most buffers of undershoot the debt keeps as credit for later frames: lower holds the rate further under the target after cheap stretches",
        // 0.5 (owner decision 2026-12-10). Why a line rather than less credit: streams keep
        // spending to their target (owner 2026-12-09: an accidental under-aim is a bug, and
        // rate.debit_credit=0 under-aims by 5-6 %), while the frame after a disturbance
        // keeps its room (standing owner rule: the target is a ceiling, and a strict buffer
        // needs headroom). What it does NOT do: lower a steady stream's occupancy that comes
        // from frames coding over their plans; the bank absorbs that overshoot (fixed L1T2
        // steady mean stays ~0.84 buffers, main's is 0.51). 1 = the pre-rule streams
        // (dd26fb3ff, identical on 2 clips x H.264/AV1 medium).
        // static_recovery, H.264 Default,
        // starved half at the next base frame vs steady, dB (steady strict occupancy mean):
        //   H     L1T2            L1T3            flat (forced)
        //   1.0   36.80/42.79 RED 45.94/45.74     45.13/38.66 (L1T2 0.84)
        //   0.7   = 1.0           = 1.0           = 1.0
        //   0.5   41.56/42.79     45.94/45.74     45.13/38.66 (L1T2 0.84)
        //   0.3   43.26/41.83     45.94/45.74     44.38/38.66 (L1T2 0.71)
        //   debit_credit=0: 47.24/40.67, 43.35/43.40, 39.59/35.22 (L1T2 0.17)
        // Four clips (darklight, antare, hospital, crowd_mot20_04), fast-loop argv, rung 500,
        // PSNR-Y / bits against 1.0, mean: H.264 medium 0.7 0.00/0.0 %, 0.5 0.00/+0.0 %,
        // 0.3 -0.02/+0.1 %, debit_credit=0 -0.28/-6.4 %; AV1 medium 0.5 0.00/-0.0 %,
        // 0.3 0.00/-0.2 %, debit_credit=0 -0.20/-4.7 %.
        // Fast loop (draw 2026-12-09, 16 clips, ranking only; score [95 % interval], 0.5 vs 1):
        // H.264 medium +0.06 [-0.07, +0.18], AV1 medium -0.14 [-0.45, +0.20], H.264 veryfast
        // -0.03 [-0.09, +0.03], AV1 slower +0.19 [-0.11, +0.54] (static class +1.12): neutral.
        credit_headroom: 0.5, [0.0, 1.0],
            "rate control, with a re-code ceiling: strict-buffer occupancy, in buffers, past which an inter frame plans no undershoot credit (the credit tapers to nothing as the planned occupancy after the frame reaches it; banked credit waits for room): lower keeps more of the buffer free for bursts and starved keys (1 = off)",
        // x264's rate control does the same: its QP may reach 69 for
        // analysis while the coded QP stops at 51, which is how it reaches
        // targets our H.264 overshoots by 70% with every P frame at QP 51.
        // On by default (coordinator, 2026-11-08: a CBR target is a
        // ceiling, landing at 2x it is a rate-control failure whatever BD
        // says); it changes nothing until rate control hits the cap.
        // J_real proxy-4 (H.264, off vs 2): full -0.2%, low +2.4%. 3 octaves:
        // at 2, fast pans still saturated (pan_bdd_00cef86b at 150 kbps:
        // HEVC 191, H.264 172 kbps with every frame at the headroom's end;
        // at 3: 148 and 147).
        lambda_headroom_octaves: 3.0, [0.0, 4.0],
            "rate control may plan this many octaves of step past the codec's largest quantizer: frames stay coded at the largest, the decision lambda grows with the squared step (0 = off): higher reaches lower targets",
        // 1.0: the cadence and layer ladder as planned. Depth has one owner:
        // under rate control the learned structure choice sets it per
        // section from its option (absolute, as trained); this value holds
        // only where nothing chooses (fixed structures, no rate control).
        cadence_depth_scale: 1.0, [0.25, 3.0],
            "rate control: scale on every QP offset between the pictures of a cadence cycle or layered mini-GOP (the flat cadence's base boost and leaf penalty, the layer ladder's offsets and its base-layer cadence share), as both the cycle solve and each picture's plan read them (1 = as planned; higher codes base pictures finer and the others coarser); under rate control the learned structure choice sets it per section, so this is the value where nothing chooses",
        // Measurement only (docs/handoff/structure-model.md): the fixed
        // options and twin switch pairs a learned structure choice is
        // labelled from. 0 leaves the choice to the encoder.
        structure_force: 0.0, [0.0, 3.0],
            "rate control (measurement): the temporal pattern the default controller chooses at each decision point in the forced span (0 = the encoder's choice; 1 flat, 2 L1T2, 3 L1T3; a pattern the stream does not offer is a configuration error)",
        structure_force_from: 4.0, [0.0, 1.0e9],
            "with `rate.structure_force`, the first frame of the forced span (4: the key's own mini-GOP keeps the encoder's choice)",
        structure_force_frames: 0.0, [0.0, 1.0e9],
            "with `rate.structure_force`, frames in the forced span (0 = to the end of the stream)",
        structure_model_options: 0.0, [0.0, 65535.0],
            "learned structure choice, measurement: the options it may choose, a bit per option of its table (0 = every option)",
        // H.264 veryfast's front slope (eval/configs/front_k.json), the labels'
        // rung: what an encode without a preset takes. Every rung's own slope,
        // medium included, comes from `presets/front_slopes.txt`
        // (`nc_encoder::preset_params`, generated by tools/dev/front_slopes.py).
        compute_weight: 0.3486, [0.0, 100.0],
            "rate control: the quality-for-compute exchange rate of the per-section choices (the learned structure choice; the per-section tool selection reads the same rate): per cent of quality one per cent of instructions is worth, the rung's front slope by default; higher asks for cheaper sections. A live encoder takes `RateControlConfig::compute_weight` over it",
        // Inputs of the learned structure choice (structure_features.rs):
        // which codec and which rung of the shared speed ladder the stream is
        // coded with, written by every built-in preset (`presets.rs`), so one
        // table learns where an option pays (owner, 2026-12-09: codec and
        // preset in the training, no per-preset gating). Read by nothing else.
        preset_speed: -1.0, [-1.0, 6.0],
            "rate control (a learned input): the preset's rung on the shared speed ladder, written by every built-in preset (0 veryfast .. 6 veryslow; -1 = not from a preset)",
        preset_codec: -1.0, [-1.0, 5.0],
            "rate control (a learned input): the codec the preset was resolved for, written by every built-in preset (0 H.264, 1 HEVC, 2 AV1, 3 VP9, 4 AV2, 5 VVC; -1 = not from a preset)",
        structure_model_dwell: 1.0, [1.0, 16.0],
            "learned structure choice: decision points an option is held for once chosen (1 = choose at every one)",
        structure_model_fold: 0.0, [0.0, 5.0],
            "learned structure choice, measurement: the tree set fitted without source-family fold k, in a table built with them (`structure_train.py --with-folds`); 0 = the shipped set; a set the build's table lacks is a configuration error, never set 0",
        structure_force_rest: 0.0, [0.0, 3.0],
            "rate control (measurement): the temporal pattern outside the forced span, from the first section after the key's (frame 4) on (0 = the encoder's choice; 1 flat, 2 L1T2, 3 L1T3; a pattern the stream does not offer is a configuration error): A -> B -> A switch-cost twins",
        structure_force_cadence: 0.0, [0.0, 8.0],
            "with `rate.structure_force` 1, the flat cadence period chosen in the span where a cadence is open (0 = the encoder's; 1, 4 or 8): the encoder's cadence roles only, the level engine's cadence offsets and cycle solve keep the configured cadence",
        structure_force_base_cadence: -1.0, [-1.0, 2.0],
            "rate control (measurement): `layers.base_cadence` in force over the forced span, the base layer's share of the flat cadence's offsets in layered mini-GOPs (-1 = not forced; 0 forces a share of 0); on a fixed layered structure, where nothing chooses, a configuration error",
        structure_force_leaf: -1.0, [-1.0, 6.0],
            "rate control (measurement): `rate.cadence_leaf_penalty` in force over the span `rate.structure_force_from` and `rate.structure_force_frames` set, as `rate.structure_force_depth` is (-1 = not forced; 0 is a leaf penalty of 0)",
        structure_force_depth: 0.0, [0.0, 3.0],
            "rate control (measurement): `rate.cadence_depth_scale` in force over the span `rate.structure_force_from` and `rate.structure_force_frames` set, from its first picture's plan (cycle solve included) to its last (0 = not forced); on a fixed layered structure, where nothing chooses, a configuration error",
        // 1.15 (owner, 2026-11-22): about the tighter references' worst
        // points (x265 medium 1.16, SVT-AV1 M12 1.17 buffers at 150 f,
        // docs/analysis/frame-allocation-2026-11-21.md section 5);
        // `RateControlConfig::strict_buffer` (`--strict-buffer`) holds one
        // buffer instead. rc_oracle, medium, draw 2026-11-22 (150 f, 24
        // clips x 4 rungs), J against strict 1.0 at 1.1 / 1.15 / 1.2: AV1
        // -0.92 / -1.08 / -1.36 %, HEVC -0.95 / -1.03 / -0.74, VVC -0.76 /
        // -0.49 / -0.89, VP9 -0.76 / -0.96 / -1.09, AV2 -1.31 / -1.39 /
        // -1.56, H.264 -0.33 / -0.70 / -0.62; 600 f (keys every 10 s, 6
        // clips) at 1.15: -0.26..-1.64. Peak buffer at 1.15: max 1.15,
        // p95 1.11-1.14 (0.6.0's 1.4: p95 1.27-1.39).
        recode_overflow: 1.15, [0.0, 2.0],
            "rate control: codes a frame again, coarser, when it would fill a buffer drained at the target rate (a strict-CBR receiver, 1 s by default) past this multiple of its capacity, for backends that support re-coding (0 = never): 1 keeps the buffer, higher tolerates short overflows and re-codes less",
        // The first exponent: static refinement bursts, which cause most
        // overflows, are steep (VP9 `static_chirla_s000c3_360p` qindex 177 ->
        // 92 took 74 -> 12075 bytes, an exponent near 4); with the model's 1.1
        // the re-code came out 26x smaller than its room (H.264 `static_cam22`
        // frame 4: 52.8 kbit, room 14.9 kbit, QP 44 -> 54, 2.0 kbit).
        recode_fill: 0.9, [0.5, 1.0],
            "rate control: share of the buffer room a re-code aims at, a margin for the slope's error: higher keeps more of a re-coded refinement burst, at more frames re-coded twice",
        recode_first_exponent: 3.0, [1.0, 6.0],
            "rate control: bits-versus-step slope the first re-code of a frame assumes (later ones measure it between the last two codings): higher re-codes less coarse, landing nearer its room on steep static bursts",
        recode_max: 2.0, [1.0, 4.0],
            "rate control: re-codes one frame may spend (rounded): more lands a burst nearer its room, at more codings of it",
        in_frame_aim: 0.9, [0.5, 1.0],
            "in-frame rate control: share of the re-code room the projected frame must stay under: lower steers earlier, re-codes less, at more frames coded coarser",
        in_frame_max_qp: 12.0, [1.0, 24.0],
            "in-frame rate control: largest block offset it adds, in QP units: higher absorbs larger bursts without a re-code",
        in_frame_step_qp: 1.0, [0.25, 12.0],
            "in-frame rate control: largest change of its offset after one superblock, in QP units: higher reacts faster, at less even quality across the frame",
        in_frame_exponent: 2.0, [1.0, 4.0],
            "in-frame rate control: bits-versus-step slope that turns a projected overshoot into QP units: higher steers more gently",
        in_frame_history: 0.5, [0.0, 1.0],
            "in-frame rate control: weight of the last frame's actual bits per superblock against the analysis' complexity per superblock in the prediction",
        in_frame_correct_qp: 2.0, [0.0, 12.0],
            "proactive in-frame rate control: how far superblocks may move the frame's starting offset either way, in QP units",
        // On in every codec (2026-11-30, `decision_replay.rs`), with a record room of 32 and an
        // octave limit of 0.5: `--unify` stage 1 at medium (draw 2026-11-30, 15 clips, both
        // chips), mean score [upper bound]: H.264 -0.02 [+0.07], HEVC -0.09 [+0.09], VVC -0.02
        // [+0.14], AV1 +0.05 [+0.20], VP9 -0.09 [+0.04], AV2 -0.14 [+0.01]. VP9 first took it
        // with its uniform first key (IMPROVES, mean -0.41, upper bound +0.17).
        recode_replay: 1.0, [0.0, 1.0],
            "rate control: an overflow re-code keeps the partitions, modes, vectors and references of the frame's previous coding and redoes only the quantizer-dependent coding (1 = on): a re-code for a fraction of a full coding's time",
        // 32: the 164 re-coded frames of 16800 (7 configurations x 16 points, medium) all had
        // room below 21.2 predicted sizes; half the frames record (H.264 log cost +0.57 -> +0.34 %
        // instructions), with the savings and streams of recording every frame.
        recode_replay_record_room: 32.0, [0.0, 1000.0],
            "replayed re-code (`rate.recode_replay`): a frame's first coding records its decisions only when its re-code room is below this many predicted frame sizes (0 = always): lower records fewer frames, and a frame re-coded unrecorded is re-coded in full",
        // 0.5: decisions made for a much finer quantizer cost more at the coarse one (VVC
        // static refinement bursts 7-26 % larger at the same quantizer); static_chirla PSNR BD
        // +1.85 -> -1.06 %, at about half the re-code saving.
        recode_replay_max_octaves: 0.5, [0.0, 4.0],
            "replayed re-code (`rate.recode_replay`): the largest quantizer step jump, in octaves, a re-code replays across; a larger one decides again (0 = any): lower re-decides more re-codes, at their full cost",
        aq_max_offset: 8.0, [1.0, 12.0],
            "variance AQ: largest block offset either way, in QP units: higher allows stronger per-block redistribution",
        aq_strength: 0.0, [0.0, 3.0],
            "variance AQ: QP units per octave of block variance away from the frame mean (0 = off): higher moves more bits from detailed to flat blocks",
        // One codec-independent form: the H.264 QP of the pixel-domain step
        // (0.625 * 2^(QP/6)), mapped per codec by `quality_cap.rs`, so one
        // value is one step in every codec. Equivalents (AV1 and VP9 by
        // their AC quantizer tables): QP 10 = step 2.0 = AV1/VP9 qindex 9;
        // QP 14 = 3.2 = qindex 19; QP 18 = 5.0 = qindex 33; QP 20 = 6.3 =
        // qindex 44; QP 22 = 7.9 = qindex 57; HEVC and VVC QP equal H.264
        // QP. Census of the 2026-11-14 L1 draw (every Default, every rung,
        // 150 f, plus the 600 f long list): no stream reaches QP 10 (42/42
        // sampled points byte-identical with it on); QP 14 binds on one
        // static long-window H.264 point (docs/analysis/static-noise-2026-11-14.md).
        // `rate.max_quality_qp`'s default 10 is only a backstop against
        // coding noise (owner-approved, 2026-11-14): no benchmark stream
        // reaches it (static-noise census, 588 encodes; every preset of every
        // codec byte-identical on the 2026-11-14 sample).
        max_quality_qp: 10.0, [0.0, 51.0],
            "rate control quality ceiling: finest quantizer step of any frame, as the H.264 QP of the same pixel-domain step (0 = none): higher stops spending bits sooner on easy content",
        skip_budget: 0.0, [0.0, 1.0],
            "rate control: an inter frame's budget shrinks by this times the share of the picture the noise skip (`decision.noise_skip`) took in the frame before (on a generous stream, see `skip_budget_starved`), and the unspent part is forgiven (0 = off): higher lets still scenes undershoot further",
        skip_budget_starved: 0.3, [0.0, 1.0],
            "the skip-aware budget's strength on a starved stream (0.02 bits per pixel and below; `rate.skip_budget` applies from 0.15 up, log-interpolated between): lower keeps more of a low target",
        skip_budget_floor: 0.1, [0.02, 1.0],
            "the skip-aware budget's smallest scale of an inter frame's budget: higher keeps more bits for the changing part of a mostly still picture",
        level_step_scale: 0.5, [0.05, 2.0],
            "rate control: the per-frame limit on inter-level changes is the codec's step limit times this: lower smooths frame-to-frame quality, higher reacts faster",
        // Still-picture perturbation test (8 still / still-ish clips x 3
        // rates, 150 f, single key; 5 near-no-op perturbations each): H.264
        // byte spread 6.0 -> 3.1 % on the still clips, PSNR-Y BD-rate -2.3 %;
        // AV1 byte spread 2.0 -> 1.4 %, PSNR spread 0.047 -> 0.010 dB, BD-rate
        // -2.6 %; the two VC-1K clips (moving people) unchanged. H.264
        // Default final-check (600 f, keys every 10 s, n 33): J -0.24 %
        // [-0.37, +0.08], no guard. After the key fix of 612fda158
        // (final-checks, 600 f, keys every 10 s, n 36, 2026-11-19): VVC
        // Default J -0.65 % [-0.88, -0.43] (drone -4.4 %, static +0.6 %), AV2
        // Default -0.10 % [-0.39, +0.20], AV1 Default +0.00 % [-0.14, +0.15],
        // no guard in any: the shared value there. HEVC Default -0.36 %
        // [-0.59, -0.14] but a real key loss on meva_hospital (key -0.93 dB,
        // whole clip -0.19 dB at 75 kbps): pinned 0, as is every other preset
        // until screened (docs/handoff/rate-control.md "Still-picture chaos").
        still_level_damping: 0.5, [0.0, 1.0],
            "rate control: the per-frame inter-level limit is scaled by 1 - this x the running unchanged-block share: on a still picture frame bits respond to the level only by refining past the quality the picture holds, a cliff the level otherwise crosses at full speed, so the refinement's size (and the stream's trajectory) jumps with tiny perturbations (0 = off)",
        cadence_static_scaling: 1.0, [0.0, 1.0],
            "1 scales cadence offsets by the frame's static-block share: higher removes the cadence under camera motion",
        // Fixed-QP TRAIN, staged proxy-6 (150 f) vs 0, PSNR-YUV / VMAF v1 BD:
        // H.264 -2.9% / -2.4%, HEVC -3.7% / -3.7%, AV1 -2.5% / -2.8%; full
        // length single key (4 clips, 240-300 f): H.264 -4.3% / -3.9%, HEVC
        // -5.2% / -5.7%, AV1 -3.4% / -3.7%; every clip gains in every codec.
        // The base frames' finer step raises the rate of a given --qp by
        // 2-12% at matched QP.
        cadence_fixed_qp: 1.0, [0.0, 1.0],
            "1 also applies the cadence at fixed QP; 0 keeps fixed-QP frames flat (the cadence then only shapes rate control)",
        fixed_qp_profile: 0.0, [0.0, 1.0],
            "1 applies the codec's fixed-QP profile (`CodecBackend::FIXED_QP_PARAMS`: its static frame-level pattern for coding without rate control) beneath the caller's settings; the CLI sets it for --qp without --bitrate, a preset may pin 0",
        constant_qp: 0.0, [0.0, 1.0],
            "fixed QP: 1 codes every picture and block at the configured quantizer, as libaom and libvpx are pinned for quantizer-point comparisons (min-q = max-q, AQ off) (`constant_qp.rs`: no cadence, layer ladder, key-frame offset or block offsets, whatever else is set); 0 keeps the codec's fixed-QP pattern",
        // 6 in every codec's Default (the VC-1K phone-call diagnosis,
        // docs/handoff/hevc.md "VC-1K phone video calls"). Fixed QP, matched
        // QP, pool adopt level, J: HEVC -0.8 [-1.4, -0.4] (draw
        // fixedqp-2026-11-18; final level -0.8 [-1.0, -0.5]); draw
        // fixedqp-2026-11-19: AV1 -1.5 [-2.3, -0.9], VP9 -1.9 [-3.5, -0.8],
        // AV2 -1.5 [-2.1, -0.9], VVC -0.8 [-1.2, -0.5], H.264 -0.9
        // [-1.8, -0.3]. CBR streams are unchanged. Every other preset pins 0
        // (not screened).
        fixed_qp_moving_key: 6.0, [0.0, 18.0],
            "fixed QP: QP units coarser a key frame is coded under camera motion (growing from 1 luma sample per frame to `rate.cadence_max_camera_motion`, less as the still-block share passes 0.8: the start-up lookahead's for the first key, the running values of the inter frames for later ones; 0 = off): a moving camera replaces the picture before later frames inherit a fine key",
        /// The fixed-QP key quantizer as a function of the key interval
        /// (`key_interval.rs`), on top of each backend's key offset (HEVC
        /// and VVC derive theirs from the intra period already,
        /// `key_qp.rs`; H.264, AV1, VP9 and AV2 use a constant). 0 is that.
        fixed_qp_key_ln_interval: 0.0, [-6.0, 6.0],
            "fixed QP: QP units finer a key frame is coded per unit of ln(key period / 300 frames) (open-ended GOPs count as 10 s; not with an explicit key QP offset): positive codes keys that more frames predict from finer (0: constant)",
        // 6 since 2026-12-03 (uniform settings: five codecs set it; HEVC sets 4 with its
        // measured reason in `DEFAULT_PARAMS`).
        key_still_boost: 6.0, [0.0, 18.0],
            "QP units finer a key frame is coded on a fixed camera (scaled by how still the scene is: the running unchanged-block share, or the start-up lookahead's for the first key, from 0.8 to 1), its loan repaid on schedule by the frames after it (0 = off): higher invests more in the picture a still scene's later frames inherit",
        key_hold_still: 0.0, [0.0, 4.0],
            "buffers a periodic key of a still scene (running unchanged-block share at least `rate.key_repay_still_from`) may take whatever the debt, planned at the quality the inter frames hold rather than by its repay phase or the debt correction (0 = off): the frames after it repay it",
        period_ceiling: 1.0, [0.0, 1.0],
            "1 holds the target as a ceiling over every key period: an inter frame may take at most what the rest of the period can repay of the stream's spend above the target line (`period_ledger.rs`), and is re-coded coarser past it; 0 corrects debt through budgets only",
        // 0 since 2026-11-20 (docs/handoff/rate-control.md "The still boost on
        // short key periods"): 2 s keys, 600 f, 12 pool clips, BD PSNR-YUV
        // -0.28 (HEVC) .. -0.97 % (AV1) in every Default, worst-1 % frames
        // -1.0 .. -3.3 %, pulse within +-0.07 dB; keys every 10 s unchanged.
        period_key_saving: 0.0, [0.0, 1.0],
            "with `rate.period_ceiling`, 1 also saves in each key period for the key that starts the next one (the last key's size times how still the scene is) when the next period repays that key's whole loan (a key period no longer than the repay horizon); 0 leaves such a key to its loan alone (longer periods always save)",
        // The quiet second before a scheduled key, scaled by how the inter
        // frames stand against the last key (`KeyQuality::quiet_strength`).
        // Was H.264 and HEVC Default (600 f, keys every 10 s: J -0.89% and
        // -1.26%, static -3.0% / -4.4%) and AV1 Fast (86d268d54: J -0.67%,
        // pulse -0.24 dB; the f-c3 starved key 25.0 -> 30.4 dB); the engine
        // default since 2026-11-16 (shared first). Final-checks against
        // 86d268d54 (600 f, keys every 10 s, draw 2026-11-16), no guard in
        // any: AV1 Default J -0.13% [-0.42, +0.16], VP9 -0.14% [-0.38,
        // +0.07], VVC -0.24% [-0.49, -0.02], AV2 -0.32% [-0.57, -0.10],
        // HEVC Fast -0.47% [-0.84, -0.08]; periodic-key pulse -0.16 to
        // -0.35 dB. The fast rungs of VP9, VVC and AV2 and AV1's layered
        // fast rungs pin it off.
        prekey_quiet: 1.0, [0.0, 10.0],
            "seconds before a scheduled periodic key in which inter frames get no cadence base boost and hold still blocks at the quality they have (`ReuseTerm::hold_still`; 0 = off): whatever they refined there the key codes again",
        // Diagnostics (`rate_control/misprediction.rs`): no decision reads
        // these, so streams do not depend on them.
        mispredict_factor: 3.0, [1.5, 100.0],
            "diagnostic: a frame coded at more than this factor over or under its rate-control prediction is reported as a misprediction (stderr warning, rate log, `RateControlStats::mispredicted_frames`); streams are unchanged",
        mispredict_min_gap: 1.0, [0.0, 100.0],
            "diagnostic: a misprediction is reported only when coded and predicted bits differ by more than this many frame intervals of the target rate (small frames' large factors move nothing)",
        fail_on_misprediction: 0.0, [0.0, 1.0],
            "diagnostic: 1 makes `nanocodec encode` exit non-zero (after writing the stream) when any frame was reported as a rate-control misprediction or a packet overran a strict buffer: for tests and label generators",
    }
}
