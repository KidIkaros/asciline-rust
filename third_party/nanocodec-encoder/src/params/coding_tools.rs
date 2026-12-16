//! Coding-tool parameters: loop filters (`filter.*`), adaptive switches
//! (`adapt.*`), effort (`effort.*`), quantization (`quant.*`) and chroma
//! (`chroma.*`).

param_group! {
    /// Frame-level loop-filter effort (`filter_effort.rs`): which inter
    /// frames are deblocked, and which units skip their SAO / ALF
    /// statistics by usage. Every default leaves the codec's own filter
    /// settings in charge.
    pub struct FilterParams ("filter") {
        deblock_skip_share: 1.0, [0.0, 1.0],
            "a non-base inter frame is not deblocked when the previous frame coded at least this share of its area without residual (SVT: 0.75; 1: never): lower skips the deblocking pass on more static frames",
        usage_quiet_share: 0.0, [0.0, 1.0],
            "filter-search effort by usage (`filter_effort.rs` `UsageGate`; HEVC SAO, VVC SAO and ALF): an inter-frame CTB coded without residual over at least this share of its area keeps the filter off without statistics (0: never): lower skips more searches",
        usage_refresh: 8.0, [1.0, 64.0],
            "with `filter.usage_quiet_share`: every this many frames each CTB is searched regardless (staggered across CTBs): lower recovers sooner, skips less",
        usage_base: 0.0, [0.0, 1.0],
            "with `filter.usage_quiet_share`: 1 also gates base frames (0: non-base frames only; key frames always search)",
    }
}

param_group! {
    /// Adaptive tool thresholds (`threshold_control.rs`): per tool and frame
    /// role, a multiplier on the preset's gate threshold, moved each cycle
    /// by how often the blocks just inside the gate changed the decision.
    /// Every tool defaults off, which leaves streams unchanged.
    pub struct AdaptParams ("adapt") {
        subpel: 0.0, [0.0, 1.0],
            "1 adapts the sub-sample refinement seed gate (`decision.codec_subpel_seed_lambdas` and `_large`) per clip and frame role",
        subpel_target: 0.15, [0.0, 1.0],
            "share of refinements just above the seed gate whose moved vector must win the ranking for the gate to stay where it is: higher refines fewer blocks (faster)",
        rank: 0.0, [0.0, 1.0],
            "1 adapts the exact-filter ranking margin (`decision.exact_rank_margin`, when above 1) per clip and frame role",
        rank_target: 0.1, [0.0, 1.0],
            "share of exact predictions just inside the ranking margin that must win the ranking for the margin to stay where it is: higher prunes more (faster)",
        probe: 0.0, [0.0, 1.0],
            "1 adapts the integer-neighbour probe gate (`decision.codec_fullpel_probe_min_lambdas`, when above 0) per clip and frame role",
        probe_target: 0.1, [0.0, 1.0],
            "share of probes just above their gate whose vector must win the ranking for the gate to stay where it is: higher probes fewer blocks (faster)",
        depth: 0.0, [0.0, 1.0],
            "1 adapts the planner's depth removal (`planner.depth_removal_qp_scale`, where removal is on) per clip and frame role",
        depth_target: 0.15, [0.0, 1.0],
            "share of superblocks just above depth removal's thresholds that must still be planned below 32x32 for removal to stay where it is: higher removes small blocks more (faster)",
        motion: 0.0, [0.0, 1.0],
            "1 adapts the motion search's zero-vector exits (`analysis.static_sad_per_pixel`, `one_position_sad_per_pixel`, `skip_hme_sad_per_pixel`, scaled together) per clip and frame role",
        motion_target: 0.2, [0.0, 1.0],
            "share of superblocks just above the one-position exit whose search must find a 64x64 prediction clearly better than the zero vector for the exits to stay where they are: higher searches fewer superblocks (faster)",
        // The quarter target is the value every rung that ran it was screened at (AV1
        // veryfast, faster), so it is the engine's
        // (docs/analysis/adaptive-thresholds-2026-12-01.md).
        quarter: 0.0, [0.0, 1.0],
            "1 switches the sub-sample walk's quarter stage after a half stage that did not move (`decision.subpel_walk` above 0) per clip and frame role between running it and the step the half stage's costs predict (`decision.subpel_quarter_predict`; 0: no step)",
        quarter_target: 0.02, [0.0, 1.0],
            "share of the cost of the refinements whose half stage did not move that the quarter stage must save over its cheap alternative to keep running: higher runs it on fewer clips (faster)",
        probe_period: 8.0, [1.0, 256.0],
            "while a switched tool's cheap alternative runs, one opportunity in this many runs the tool itself as a probe: lower notices sooner that the tool pays again, saves less",
        aggression: 1.0, [0.25, 8.0],
            "multiplies every adapted tool's target (the rung's one effort knob for its adaptive tools): higher lets every tool skip more (faster), lower spends more where tools pay",
        band: 2.0, [1.1, 16.0],
            "the margin band: a block informs its tool's threshold when its gate value lies between the threshold and this multiple of it, on the side where the tool runs",
        step: 1.25, [1.0, 4.0],
            "factor a threshold multiplier moves by per cycle: higher adapts faster, in coarser steps",
        hysteresis: 1.5, [1.0, 4.0],
            "the multiplier holds while the band's win rate is within this factor of the tool's target: higher moves less often",
        min_runs: 64.0, [1.0, 65_536.0],
            "band runs a tool and frame role need before a cycle may move its multiplier (fewer carry over to the next cycle): higher waits for steadier evidence",
        period: 4.0, [1.0, 64.0],
            "coded inter frames per cycle (the controller updates at each cycle's end; 4 is the cadence's mini-GOP): lower reacts sooner",
        min_scale: 0.5, [0.0625, 1.0],
            "smallest multiplier (the most effort): below 1 lets a tool run on more blocks than the preset where it often wins",
        max_scale: 4.0, [1.0, 64.0],
            "largest multiplier on base and key frames (the least effort): higher lets a rarely winning tool skip more",
        nonbase_max_scale: 4.0, [1.0, 64.0],
            "largest multiplier on non-base frames: higher lets weak tools nearly switch off on the frames nothing long-lived depends on",
    }
}

param_group! {
    /// Per-superblock effort class (`effort_class.rs`): which inter
    /// superblocks are coded with the `light.*` settings.
    pub struct EffortParams ("effort") {
        regular_fraction: 1.0, [0.0, 1.0],
            "share of each inter frame's superblocks, those with the highest benefit proxy (best 16x16 motion-search SAD plus weighted 8x8 SAD spread, per sample, in quantizer steps), coded with the regular settings; the rest take the light.* settings (1: every superblock regular, the overlay off): lower bounds the expensive tools to fewer superblocks",
        spread_weight: 1.0, [0.0, 4.0],
            "weight of the 8x8 motion-search SAD spread (standard deviation per sample) in the benefit proxy: higher keeps superblocks that mix well- and badly-predicted areas regular",
        key_regular_fraction: 1.0, [0.0, 1.0],
            "share of each key frame's superblocks, those with the most source texture (8x8 luma standard deviation per sample, in quantizer steps), coded with the regular settings; the rest take the light.* settings (1: every key superblock regular): lower spends the key frame's intra search on fewer superblocks",
        key_regular_proxy: 0.0, [0.0, 16.0],
            "a key superblock whose texture proxy (steps) is at least this is regular whatever its rank (0: rank only)",
        light_nonbase_only: 0.0, [0.0, 1.0],
            "1 keeps every superblock of base frames (key, cadence base) regular, as SVT runs regular PD1 on its base frames",
    }
}

param_group! {
    /// Trellis quantisation of the coded block (`trellis.rs`), in backends
    /// that provide a coefficient rate model.
    pub struct QuantParams ("quant") {
        // On with one survivor in every codec's Default: each had adopted
        // exactly this in its own `DEFAULT_PARAMS` (evidence there and in
        // docs/handoff/trellis.md), so it is the shared default (CLAUDE.md
        // "Shared first"); every Fast preset pins `quant.trellis` 0.
        trellis: 1.0, [0.0, 1.0],
            "trellis quantisation (0 off, 1 the winning block's coefficients after mode decision): 1 spends a rate-distortion search per coded transform block to round levels down or to zero where the bits are worth more",
        trellis_lambda_scale: 1.0, [0.25, 4.0],
            "multiple of the mode-decision λ the trellis trades bits at: higher drops more levels",
        // 0 (chroma left to the plain quantiser) in every codec: H.264,
        // HEVC, VVC and VP9 had adopted it; AV1 at 0.25 measured worse
        // (pool levels of draw 2026-11-15, L3 J -0.46% [-0.90, -0.03] for 0,
        // no guard) and AV2 is screened in the audit doc
        // (docs/analysis/shared-vs-specific-audit-2026-11-15.md).
        trellis_chroma: 0.0, [0.0, 4.0],
            "multiple of the trellis λ for chroma (0 leaves chroma to the plain quantiser): lower keeps more chroma levels",
        trellis_key: 1.0, [0.0, 1.0],
            "1 also trellises key frames (0: P frames only): 0 keeps the key frame every later frame predicts from at the plain quantiser's quality",
        trellis_key_lambda_scale: 1.0, [0.1, 2.0],
            "with `quant.trellis` and `quant.trellis_key`, further multiple of trellis λ on key frames (1 = same as inter; lower keeps more key levels for subsequent frames to inherit)",
        trellis_states: 1.0, [1.0, 16.0],
            "entropy-context states kept per scan position: higher searches more level combinations",
        trellis_csf: 0.0, [0.0, 2.0],
            "psychovisual frequency weighting (CSF tilt) in trellis quantisation (0 = off): weights low-frequency AC distortion higher and high-frequency diagonal distortion lower, preserving structure (MS-SSIM, VMAF) at equal bitrate with zero syntax overhead",
        // Off: the cheap trellis substitute for rungs without the trellis
        // (`rate_trim.rs`, docs/handoff/cheap-rdoq.md), adopted per preset.
        rd_trim: 0.0, [0.0, 1.0],
            "rate-aware trimming of the plain quantiser's levels where the trellis is off (0 off, 1 on): ±1 levels whose static bit estimate is worth more than the error they remove go to zero; a walk over the nonzero levels, no entropy contexts",
        rd_trim_lambda_scale: 1.0, [0.25, 4.0],
            "with `quant.rd_trim`, multiple of the mode-decision λ it trades bits at: higher drops more levels",
        rd_trim_trailing: 1.0, [0.0, 1.0],
            "with `quant.rd_trim`, 1 drops trailing ±1 levels (last first) while their bits, the zeros before them and the shorter end of block are worth more than their error",
        rd_trim_interior_bits: 0.0, [0.0, 8.0],
            "with `quant.rd_trim`, bits charged to a ±1 before the end of block at the first scan position (0 with `quant.rd_trim_interior_hf_bits` 0: interior levels untouched): higher drops more low-frequency ones",
        rd_trim_interior_hf_bits: 0.0, [0.0, 8.0],
            "with `quant.rd_trim`, bits charged to a ±1 before the end of block at the last scan position (linear in between): higher drops more high-frequency ones",
        rd_trim_block: 0.0, [0.0, 1.0],
            "with `quant.rd_trim`, 1 empties a transform block whose levels' static bit estimate (end of block included) is worth more than the error they remove",
        rd_trim_key: 0.0, [0.0, 1.0],
            "with `quant.rd_trim`, 1 also trims key frames (0: P frames only)",
    }
}

param_group! {
    /// The engine's chroma policy (`chroma_policy.rs`): one luma/chroma
    /// balance for every codec, mapped by each backend to its own syntax.
    pub struct ChromaParams ("chroma") {
        policy: 0.0, [0.0, 2.0],
            "1 quantises chroma at the engine policy's step (luma's up to QP-eq 36, then up to 3 QP finer, the JVET CTC map), 2 at luma's step times 2^`chroma.octaves` at every rate, each weighing chroma error by the squared step ratio; 0 keeps the codec's own chroma offsets and weights",
        /// -1 (chroma 1 QP finer than the CTC map at every rate): better
        /// than 0 in every codec screened at both (staged TRAIN `J_real`,
        /// k 0.1: AV1 -0.3% -> -0.4%, H.264 +0.1% -> -0.2%, VVC +0.3% ->
        /// +0.1%, VP9 +0.2% -> +0.1%; docs/handoff/chroma-policy.md).
        offset: -1.0, [-6.0, 6.0],
            "QP-equivalent shift of the policy's chroma step (6 doubles it): higher codes chroma more coarsely",
        /// -0.67 (free test 2026-12-01, 150-frame CBR ladder windows, policy 2
        /// against each codec's own settings, BD-J of PSNR-YUV / VMAF v1 /
        /// MS-SSIM; medium 20 clips, end rungs 12): H.264 -0.55 / -0.37 /
        /// -0.44 %, HEVC -0.07 / +0.39 / -0.23, VVC -0.16 / +0.51 / -0.17,
        /// AV1 -0.12 / +0.33 / +1.06 (medium / fast end / slow end); -0.5 is
        /// +0.1 to +1.7 worse everywhere. With the shared error gap and
        /// adaptive weight below: AV1 -1.03 / -0.35 / +0.07, VP9 -0.10 / -0.01
        /// / -1.04, AV2 -0.06 / +1.03 / -0.25 (without them VP9 +0.7..+1.5,
        /// AV2 +4..+5; `docs/analysis/chroma-octaves-2026-12-01.md`).
        octaves: -0.67, [-2.0, 1.0],
            "`chroma.policy` 2: chroma's quantiser step over luma's, in octaves (log2), at every rate: negative codes chroma finer",
        /// AV2's `chroma_delta_gap_slope` 2 qindex per dB in octaves (its
        /// step doubles every 24 qindex); pivot and limit as AV2's.
        gap_slope: 0.083, [0.0, 0.25],
            "`chroma.policy` 2, codecs that measure plane errors (AV1, VP9, AV2): octaves of chroma step per dB that the previous frame's chroma was cleaner than its luma beyond `chroma.gap_pivot` (finer above, coarser below, at most 2/3 octave; 0 off)",
        gap_pivot: 10.0, [0.0, 30.0],
            "`chroma.policy` 2: luma-chroma PSNR gap (dB) at which `chroma.gap_slope` leaves the step ratio unchanged",
        /// AV2's `chroma_weight_adapt` (PSNR-YUV's marginal value of chroma
        /// error per unit of `MSE_Y / MSE_C`, `nc_encoder::PSNR_YUV_CHROMA_GAIN`).
        weight_adapt: 0.67, [0.0, 4.0],
            "`chroma.policy` 2, codecs that measure plane errors (VP9, AV2): chroma error weight from the previous frame's `MSE_Y / MSE_C` times this gain in place of the squared step ratio (0: the step weight)",
    }
}
