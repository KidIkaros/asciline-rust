//! The inter mode decision's parameters (`decision.*`) and their derived
//! thresholds.

use nc_analysis::linear_threshold::{LinearThreshold, flag_feature, noise_feature};

param_group! {
    /// Inter-frame mode decision (`decision.rs`, SVT's light PD1).
    pub struct DecisionParams ("decision") {
        /// A per-superblock switch for frames that have a second reference
        /// (`refs.*`): 0 on light superblocks (`light.decision.second_reference`,
        /// `effort_class.rs`) codes them from the primary reference alone.
        second_reference: 1.0, [0.0, 1.0],
            "1 tries the frame's second reference (and compound) for each inter leaf; 0 predicts from the primary reference only: 0 saves a mode decision per leaf",
        /// Low-delay bi-prediction from the primary reference at two
        /// vectors (`ReferenceChoice::PrimaryPair`, `decision/compound.rs`),
        /// for backends that code it (generalised B slices).
        bi_pair: 0.0, [0.0, 1.0],
            "1 tries, for each inter leaf whose primary choice is inter, the average of the primary reference at that vector and at a searched second vector (low-delay bi-prediction, backends that code it); 0 never: 1 costs about 13 block predictions per tried leaf plus 4 per refinement step",
        bi_pair_rd: 0.0, [0.0, 1.0],
            "with `decision.bi_pair`: 1 confirms a two-hypothesis winner on coded luma cost (transform, quantisation, residual bits) against the single-reference choice, as the reference encoders decide; 0 keeps the prediction-variance ranking",
        bi_pair_psy: 0.0, [0.0, 4.0],
            "with `decision.bi_pair`: blur term of two-hypothesis candidates, in squared error per unit of the AC energy the averaged prediction loses against the single-reference one (0 off): higher keeps more texture (VMAF, MS-SSIM) at a little PSNR",
        bi_pair_steps: 2.0, [0.0, 8.0],
            "with `decision.bi_pair`: quarter-sample refinement crosses of the second vector after its candidates are ranked (each 4 block predictions; stops early when a cross finds nothing cheaper): higher is slower",
        intra_gate_variance: 64.0, [0.0, 1024.0],
            "residual variance/sample above which DC intra is tried: lower tries intra more (slower)",
        /// A fixed variance gate admits the same blocks at every QP and
        /// every contrast: on dark or low-contrast video (VC-1K phone calls)
        /// no inter residual reaches 16/sample even where the coding noise
        /// at the clip's QP is a fifth of that, so intra never competes
        /// (docs/handoff/rd-depth.md). Positive values replace
        /// `intra_gate_variance` with this multiple of λ per sample: the
        /// gate follows the quantiser, not the content's brightness.
        /// The analysis' SADs are reused only where it measured the
        /// block's own reference (`FrameInputs::on_reference`): see
        /// `decision::zero_pruned`.
        analysis_zero_prune: 0.0, [0.0, 16.0],
            "if > 0, the zero vector is not ranked where the analysis measured it above this multiple of the search vector's SAD against the same reconstruction: lower prunes more (faster)",
        intra_gate_lambdas: 0.0, [0.0, 4.0],
            "if > 0, DC intra is tried above this many lambda of inter residual variance/sample (replaces the fixed variance gate): lower tries intra more (slower)",
        /// The shared gate on finer intra sizes (`intra_gate.rs`): H.264
        /// `I_NxN` against the best `Intra_16x16` SATD and the SATD-domain λ
        /// (`Intra_4x4` at `INTRA_4X4_LAMBDA_RATIO` times it), HEVC
        /// `PART_NxN` against the 2Nx2N CU's rate-distortion cost and λ. 0
        /// keeps a codec's fixed gate (H.264 `h264.intra*_gate_satd`; none
        /// in HEVC, which then tries `PART_NxN` on every 8x8 CU that costs
        /// anything).
        intra_split_lambdas: 0.0, [0.0, 64.0],
            "if > 0, a finer intra size (H.264 `I_NxN`, HEVC `PART_NxN`) is tried only where the coarser intra choice costs more than this many lambda per sample, in the codec's cost domain (replaces H.264's fixed SATD gates): higher is faster, tries finer intra on less detail",
        /// The key frames' multiple of `intra_split_lambdas`
        /// (`IntraGate::scaled`). 1 gates a key like any frame. Measured on
        /// H.264 medium keys alone (30 clips, bits at equal J,
        /// docs/analysis/cheaper-keys-2026-12-01.md): the gate at 0.3 λ on
        /// the key (scale 0.46 of medium's 0.651) is -2.5 % key bits for
        /// 1.14x the key's time.
        intra_split_key_scale: 1.0, [0.0, 4.0],
            "multiple of `decision.intra_split_lambdas` on key frames (1: as other frames): lower tries the finer intra sizes on more of a key frame's blocks (slower keys, cheaper per bit)",
        // Default 1: 6 TRAIN clips x 4 QPs, 150f, PSNR-YUV/VMAF v1 BD vs 0:
        // H.264 -5.96%/-3.07% (+4.6% instructions), HEVC Fast -3.94%/-3.19%
        // (+0.7%), AV1 Fast -1.99%/-0.50% (-0.5%); antare -14% PSNR on HEVC.
        // Holds over whole single-key clips. See docs/handoff/hevc.md.
        intra_test_dc: 1.0, [0.0, 1.0],
            "1 adds the best inter residual's DC error to the intra gate and the intra-vs-inter cost (brightness changes, flashes, fades): more intra",
        /// Weight of the residual's DC error (`sse - n_variance`) in the
        /// ranking of inter vectors (`decision::ranking_distortion`); 0 ranks
        /// by mean-removed variance alone, which cannot tell a zero vector on
        /// a moving gradient (a mostly-DC residual) from the true motion.
        /// A6 (synthetic global motion, 720p, QP 51): H.264 -14% bits at equal
        /// PSNR with 1; HEVC unchanged there, and quick-screened worse on the
        /// pool (Medium J +1.23%), so the engine default stays 0.
        rank_dc_weight: 0.0, [0.0, 1.0],
            "weight of the residual DC error in the exact ranking of inter vectors (0: mean-removed variance only): higher prefers vectors that match brightness, not only texture",
        intra_directional: 0.0, [0.0, 1.0],
            "1 also prices intra by a cheap directional estimate (best of DC, vertical, horizontal and the two diagonals per sub-block, from source neighbours; `intra_estimate.rs`), not DC alone: textured blocks with a direction reach the codec's intra search (slower where the intra gate opens)",
        intra_directional_dc_ratio: 4.0, [1.0, 16.0],
            "the directional intra estimate runs only where DC intra costs less than this multiple of the best inter candidate: higher estimates more blocks (slower)",
        intra_direction_bits: 3.0, [0.0, 64.0],
            "bits charged per sub-block direction in the directional intra estimate: higher sends fewer blocks to intra",
        skip_no_refine_lambdas: 0.25, [0.0, 1.0],
            "skip-vector residual (λ/sample) below which sub-pel refinement is skipped: higher is faster",
        skip_no_refine_shift_bias: 0.0, [-0.5, 0.5],
            "linear shift added to `skip_no_refine_lambdas` (all 0 is the fixed gate)",
        skip_no_refine_shift_nonbase: 0.0, [-0.5, 0.5],
            "linear shift on `skip_no_refine_lambdas` for non-base frames (frame role)",
        skip_no_refine_shift_lambda: 0.0, [-0.5, 0.5],
            "linear shift on `skip_no_refine_lambdas` per (ln(λ) - 3.5) / 4",
        skip_no_refine_shift_noise: 0.0, [-0.5, 0.5],
            "linear shift on `skip_no_refine_lambdas` per luma noise sigma / 5 (the luma sigma is twice `noise_sigma`)",
        /// The ranking's winner walked over its quarter-sample neighbours
        /// by exact distortion + λ · bits (`decision::walk_winner`, which
        /// explains why it pays); only winners whose residual is at least
        /// `winner_walk_min_lambdas` λ per sample, where a better position
        /// can repay its vector bits.
        winner_walk_steps: 0.0, [0.0, 3.0],
            "exact-filter codecs: quarter-sample moves (rounded; 0 off) walking the ranking's winner by exact distortion + lambda bits: higher is slower, better vectors",
        winner_walk_square: 0.0, [0.0, 1.0],
            "with the winner walk on, 1 tries all eight quarter-sample neighbours per move, 0 the four in its row and column: 0 is faster",
        winner_walk_min_lambdas: 0.0, [0.0, 4.0],
            "with the winner walk on, only winners whose residual variance/sample is at least this many lambda are walked: higher is faster",
        winner_walk_keeps_skip: 1.0, [0.0, 1.0],
            "with the winner walk on, 1 leaves a winner at the codec's skip vector (the backend's `skip_vector`) unwalked, 0 walks it like any other",
        /// The final decision stage (`final_stage.rs`): the ranking's winner,
        /// the codec's skip vector and the codec's best intra prediction are
        /// screened by uncoded luma error + λ · mode bits, and those within
        /// `final_margin_lambdas` λ per sample of the best are priced by the
        /// codec's coded luma cost (`CodecBackend::final_coded_cost`).
        final_stage: 0.0, [0.0, 1.0],
            "1 decides between the ranking's winner, the skip vector and intra by screened then coded luma cost (replaces the DC intra test): slower, better modes on flat video",
        final_margin_lambdas: 0.1, [0.0, 4.0],
            "with the final stage on, candidates whose screen cost is within this many lambda per sample of the best are priced by coded cost: higher is slower",
        final_intra_energy_ratio: 4.0, [0.0, 64.0],
            "with the final stage on, intra is screened only where the source block's AC energy is below this multiple of the winner's screen cost (0: always): higher is slower",
        final_max_winner_lambdas: 0.0, [0.0, 64.0],
            "with the final stage on, blocks whose winner's prediction error exceeds this many lambda per sample keep the ranking's own decision (0: no limit): lower is faster",
        /// The final stage's own intra gate, λ-relative for the reason
        /// `intra_gate_lambdas` gives (a fixed variance gate shuts intra out
        /// of dark, low-contrast video), independent of the ranking's gate.
        final_intra_gate_lambdas: 0.03, [0.0, 4.0],
            "with the final stage on, intra is screened only where the winner's residual (with its DC error) exceeds this many lambda per sample (0: the ranking's intra gate): lower screens intra more (slower)",
        final_skip_candidate: 1.0, [0.0, 1.0],
            "with the final stage on, 1 lets the codec's skip vector compete with the ranking's winner, 0 leaves it out: 0 is faster",
        final_intra_candidate: 1.0, [0.0, 1.0],
            "with the final stage on, 1 lets intra compete with the ranking's winner, 0 leaves intra to the ranking's own test (DC and the directional estimate): 0 is faster",
        /// Whole-CU pricing after the ranking (`cu_pricing.rs`): the
        /// codec codes the leaf both ways in all planes and keeps the
        /// cheaper by coded cost.
        cu_price_intra_lambdas: 0.0, [0.0, 4.0],
            "intra leaves that beat inter by less than this many lambda per sample are also coded at the skip vector, and the cheaper coded CU (all planes) is kept (0: off): higher prices more, slower",
        // Engine motion defaults (2026-11-09): the measured quality point
        // AV1 and AV2 had each copied into their own `DEFAULT_PARAMS`
        // (measurements in `nc_av1`'s `DEFAULT_PARAMS`). A codec overrides
        // only what it has measured or not yet screened (H.264, VP9 and
        // HEVC's margins keep the legacy values), so a new codec no longer
        // silently runs the legacy search.
        codec_fullpel_probe: 1.0, [0.0, 1.0],
            "exact-filter codecs: test four neighboring integer predictors on reconstruction and retain the best as an extra NEW candidate; 0 disables",
        codec_fullpel_probe_min_lambdas: 0.0, [0.0, 64.0],
            "skip integer-neighbor probes below this seed residual variance/sample lambda multiple: 0 preserves unrestricted probes; higher saves work and can lose prediction quality",
        codec_subpel_seed_lambdas: 0.03, [0.0, 64.0],
            "skip sub-pel refinement (exact-filter ranking: of the NEW seed; bilinear ranking: of the winner) when its residual variance/sample is below this lambda multiple (0 disables)",
        winner_refine_gate_scale: 1.0, [0.0625, 64.0],
            "multiplies the gate below which the bilinear ranking does not refine its winner to sub-sample precision (the larger of the codec's variance gate and `decision.codec_subpel_seed_lambdas`): higher refines fewer winners (faster)",
        exact_finalists: 0.0, [0.0, 4.0],
            "bilinear-ranking codecs: re-rank the top N (1..4) sub-pel finalists on the codec's exact luma filter where sub-pel search runs and cache the winner's prediction for reuse; 0 disables",
        subpel_seed_shift_bias: 0.0, [-0.5, 0.5],
            "linear shift added to `codec_subpel_seed_lambdas` (all 0 is the fixed gate)",
        subpel_seed_shift_nonbase: 0.0, [-0.5, 0.5],
            "linear shift on `codec_subpel_seed_lambdas` for non-base frames (frame role)",
        subpel_seed_shift_lambda: 0.0, [-0.5, 0.5],
            "linear shift on `codec_subpel_seed_lambdas` per (ln(λ) - 3.5) / 4",
        subpel_seed_shift_noise: 0.0, [-0.5, 0.5],
            "linear shift on `codec_subpel_seed_lambdas` per luma noise sigma / 5 (the luma sigma is twice `noise_sigma`)",
        subpel_seed_shift_size: 0.0, [-0.5, 0.5],
            "linear shift on `codec_subpel_seed_lambdas` per (log2(area) - 8) / 4",
        subpel_seed_shift_zero_mv: 0.0, [-0.5, 0.5],
            "linear shift on `codec_subpel_seed_lambdas` when the seed vector is (0, 0)",
        subpel_quarter_needs_half_move: 0.0, [0.0, 1.0],
            "1 skips the quarter-sample stage when no half-sample move won (four of the eight refinement evaluations): faster, fewer quarter-sample vectors",
        // A disposable-frame lever (h264-faster3): stopping after the
        // half-sample cross saves the quarter stage's four evaluations per
        // refined block; the coded predictions stay at whole or half
        // samples. Measured in docs/handoff/h264-faster.md.
        subpel_half_only: 0.0, [0.0, 1.0],
            "1 ends the fixed-stage sub-sample search after its half-sample stage (the `decision.subpel_walk` search is unaffected): faster, coarser vectors",
        // Where the quarter stage is skipped after an unmoved half stage, the
        // half stage's costs predict the quarter step (`quarter_predict.rs`).
        subpel_quarter_predict: 0.0, [0.0, 2.0],
            "where the fixed-stage search skips its quarter stage after a half stage that did not move: 0 nothing, 1 probe the quarter neighbour the half-stage costs predict best and keep it if cheaper, 2 take it unmeasured where its predicted gain reaches `decision.subpel_quarter_predict_strength`",
        subpel_quarter_predict_strength: 0.05, [0.0, 1.0],
            "with `decision.subpel_quarter_predict` 2, the predicted distortion gain, as a share of the half-stage vector's, from which the predicted quarter step is taken unmeasured: lower moves more",
        subpel_walk_max_noise_sigma: 127.5, [0.0, 127.5],
            "retain the legacy sub-pel search above this estimated sensor-noise sigma (of a half-level sample: half the luma sigma): lower limits coordinate-walk refinement to cleaner input",
        subpel_walk: 0.0, [0.0, 2.0],
            "exact-filter motion search: 0 fixed crosses, 1 quarter-pel coordinate walk, 2 SVT initial-offset bias and walk",
        subpel_move_bias: 1.0, [1.0, 1.5],
            "initial-move margin: legacy search biases absolute-zero moves; SVT walk biases the first move from the ME seed",
        subpel_move_bias_nonzero: 1.0, [1.0, 1.5],
            "legacy search factor for moves from a non-zero vector; source-correct SVT walk does not use this field",
        subpel_fractional_bias: 1.0, [1.0, 1.5],
            "legacy search factor for moves from a sub-sample position (no added interpolation work); lower accepts more quarter-sample refinements",
        lambda_scale: 1.0, [0.5, 2.0],
            "mode-decision λ multiple: higher favours cheap (predicted) vectors and DC intra less",
        base_period: 4.0, [1.0, 16.0],
            "every Nth frame is a 'base' frame (SVT flat-IPP pseudo-layers): `base_lambda_scale` applies there",
        base_lambda_scale: 1.0, [0.5, 1.0],
            "decision and planner λ multiple on base frames: lower spends more bits on them (finer references for the next frames)",
        // The cheap non-base settings (`nonbase.*`, and light superblocks
        // with `effort.light_nonbase_only`) apply only to frames no later
        // frame reads (the top temporal layer). Skipped work: the overlays'
        // search, sub-sample and intra-trial cuts on every other non-base
        // frame of the cadence. Why: a referenced frame's damage propagates
        // into every frame predicted from it; a disposable frame's does not.
        // On every referenced cadence frame, H.264 veryfast's intra gate (variance
        // 1024) alone coded bodycam `antare_intruder_bwc` frames 1-3 at
        // 26.3-26.8 dB against 32.1-31.4 at the same QP (fixed QP 42; whole
        // clip 29.28 against 31.42 dB). Measured 1 against 0 (2026-12-10,
        // 16-clip local fast loop against the stack's own defaults; score =
        // dJ + k dCPU, 95 % interval): H.264 veryfast -3.53 [-6.42, -1.25],
        // VP9 veryfast -1.43 [-2.71, -0.41], AV2 faster -4.80 [-7.84,
        // -2.80], VVC faster -7.46 [-11.06, -5.03], HEVC faster -1.56
        // [-3.66, +0.05], AV1 veryfast -0.69 [-3.51, +1.32], H.264 medium
        // -0.92 [-2.23, +0.24]; HEVC, AV2 and VVC medium level (+0.04 to
        // +0.12); AV1 and VP9 medium byte-identical; instructions +2 to +13 %;
        // no cell worse.
        nonbase_disposable_only: 1.0, [0.0, 1.0],
            "frames the nonbase.* settings apply to: 0 every non-base frame of the cadence, 1 only frames no later frame references (the top temporal layer)",
        nonbase_min_quantizer: 0.0, [0.0, 1.0],
            "minimum relative quantizer for nonbase.* cheap settings (0 = always allow): below this (high bitrates), non-base frames use base settings",
        refine_cheap_vector: 1.0, [0.0, 1.0],
            "exact-filter codecs: 1 also refines the best cheap (NEAREST/NEAR) vector to sub-sample precision and ranks it as a NEW candidate; 0 refines only the search seed",
        refine_cheap_min_lambdas: 0.05, [0.0, 64.0],
            "with the cheap-vector refinement on, refine the cheap vector only when its residual variance/sample is at least this lambda multiple: higher is faster",
        seed_refine_ratio: 0.0, [0.0, 4.0],
            "with the cheap-vector refinement on, each of the two sub-sample seeds (search vector, best cheap vector) is refined only when its whole-sample distortion is at most this multiple of the other's; 0 refines both: lower is faster",
        // Speed levers for the Fast preset search (engine-cpu, 2026-11-09;
        // defaults unchanged). P-frame instructions, crowd_mot17_09 720p,
        // AV1 q180 / HEVC QP 36: max_cheap_vectors 2 -5.0% / -1.7%, 1
        // -10.5% / -7.6%; exact_rank_margin 1.3 -4.8% / -2.8%, 1.1 -6.5% /
        // -3.8% (AV2 -2.0%), 1.0 -8.3% / -5.2%. Quality:
        // docs/handoff/engine-cpu.md.
        max_cheap_vectors: 16.0, [1.0, 16.0],
            "most codec-predicted (NEAREST/NEAR, merge) vectors ranked per block, in the codec's order (16 = all): lower is faster, misses cheap predictors",
        // Default 0 (off, 2026-11-16): it was 1.1 for its -6.5% AV1 P
        // instructions, but H.264 and HEVC already pinned 0 (proxy screens
        // at 1.1: J +0.2% / +0.4%), AV1 Default moved to 0 (79d53ba8b:
        // final-check J -0.30%). VVC: L3 -0.43%, final-check -0.28% (one
        // clip's key pulse +0.68 dB); AV2: L3 +0.12% (ambiguous),
        // final-check -0.19%, no guards. VP9 never reaches the exact ranking
        // (no `luma_filter`). Fast presets and VVC/AV2 Slow pin a margin.
        exact_rank_margin: 0.0, [0.0, 4.0],
            "exact-filter ranking: skip a sub-sample candidate's exact prediction when its bilinear cost exceeds this multiple of the best exact cost so far (0 = never): lower is faster",
        new_rate_scale: 1.0, [0.0, 1.0],
            "multiple of a NEW vector's mode+MV bits in the ranking (SVT `approx_inter_rate` prices NEW cheaply): lower picks NEW more",
        // A Fast lever (default off): static content should cost almost
        // nothing to decide. Since 2026-11-09 it reads the stillness
        // detector (`still.*`: static for several frames, away from
        // motion), not the one-frame pre-analysis test, which also fired on
        // crowd backgrounds next to moving people (AV1 Fast train6 crowd
        // +7.3 J points). The residual is still coded, so the backend's own
        // skip tests decide whether anything is sent.
        // The noise skip (`noise_skip.rs`): off by default; calibration in
        // docs/analysis/static-noise-2026-11-14.md.
        noise_skip: 0.0, [0.0, 8.0],
            "codes a still block as a zero-vector skip when its zero-vector residual's mean squared error is at most this multiple of the cell's temporal noise variance, in every 8x8 cell (0 = off): higher stops coding sensor noise sooner, at a reconstruction further from the scene",
        noise_skip_still_translation: 0.0, [0.0, 1.0],
            "the noise skip's still-camera test (`noise_skip::camera_is_still`): 0 the camera model's peak displacement at the picture's corners, 1 its translation alone (the fitted zoom of a still camera is vector noise that the corners magnify)",
        noise_skip_chroma_ratio: 1.0, [0.25, 4.0],
            "the noise skip's chroma bound: the luma noise sigma times this (pre-analysis measures no chroma noise): higher lets chroma noise pass",
        // The shared static test (`static_test.rs`, `encoder/static_skip.rs`):
        // one switch and one bound scale for every codec. The codec supplies
        // its bounds (`CodecBackend::static_sad_limits`) and skip syntax.
        static_skip: 0.0, [0.0, 8.0],
            "the shared static test of a block pre-analysis marks static: 0 = off, else the multiple of the codec's zero-residual SAD bounds within which the block is coded as a zero-vector skip before any search: higher skips more (faster, coarser)",
        // The skip test before the plan (`encoder/static_skip.rs`, "The
        // early test"): one threshold, in dead zones.
        early_skip: 0.0, [0.0, 4.0],
            "the skip test at the codec's skip vector, offered to a whole superblock before its partition plan and mode decision: 0 = off, else the multiple of the frame quantizer's dead zone within which the low frequencies of the candidate's residual must lie for the block to be coded as skips: higher skips more (faster, coarser)",
        // The refined background's fast path (`encoder/static_skip.rs`,
        // "The refined background"): the analysis' refined test is the
        // whole test. Off by default, on at H.264 veryfast (its preset
        // file). c8i 2026-12-04 vs main 106ad7de7: H.264 fast -0.28 [-1.10,
        // +0.47]; medium futile at stage 1 (dJ +0.48 %, dCPU +0.97 %, score
        // +0.70), where `decision.early_skip` takes static blocks before the
        // plan and the fast path only adds its evaluation.
        refined_skip: 0.0, [0.0, 1.0],
            "1 codes a block whose every 8x8 cell is refined at the coding's step (`nc_analysis::refined`: its zero-vector SAD against the reconstruction within what the frame's quantizer leaves) as the codec's zero-vector skip on that test alone, before any search, sample test or mode decision; a whole superblock of them is coded as skips before its plan: faster on still background",
        static_skip_chroma_scale: 1.0, [0.25, 4.0],
            "the shared static test's chroma bounds, as a multiple of its luma scale (`decision.static_skip`): higher skips more",
        static_zero_vector: 0.0, [0.0, 1.0],
            "1 codes inter blocks the stillness detector (`still.*`) marks still with the zero vector, skipping candidate search, sub-sample refinement and the intra trial: faster on static content",
        // Encoder-side approximation (a Fast lever; default exact): the
        // ranking only needs relative distortions, and image rows are
        // strongly correlated. Sub-sample bilinear measurements keep every
        // row (their vertical filter needs adjacent rows).
        distortion_row_step: 1.0, [1.0, 2.0],
            "mode decision measures whole-sample and exact-filter candidate distortion on every Nth luma row (1 or 2, rounded): 2 halves that work, coarser ranking",
        psy_strength: 0.0, [0.0, 2.0],
            "psychovisual term: inter candidates pay this multiple of the AC energy their prediction loses (or adds) against the source, DC intra its whole energy (x264/x265 psy-rd; exact-filter codecs; 0 = off): higher keeps texture",
        ssim_rd_strength: 0.0, [0.0, 2.0],
            "psychovisual spatial-activity λ modulation (libaom `--tune=ssim` / rav1e activity masking, 0 = off): scales per-block λ by minimum 8x8 cell variance relative to frame geometric mean with zero bitstream overhead; lower λ on flat/edge blocks preserves structure (MS-SSIM, VMAF)",
    }
}

impl DecisionParams {
    /// The sub-pel exits' linear shifts (`decision.subpel_seed_shift_*`,
    /// `decision.skip_no_refine_shift_*`) with a frame's constant features
    /// (whether it is a `nonbase` frame, its source `noise_sigma`) folded
    /// into their biases, so the block decision computes only the per-block
    /// features (`decision.rs` `effective_subpel_seed_gate`).
    #[must_use]
    pub fn with_frame_shift_features(mut self, nonbase: bool, noise_sigma: f32) -> Self {
        let frame = [flag_feature(nonbase), noise_feature(noise_sigma)];
        let fold = |bias: f32, weights: [f32; 2]| {
            LinearThreshold::new(bias, weights).map_or(bias, |shift| shift.at(&frame))
        };
        self.subpel_seed_shift_bias = fold(
            self.subpel_seed_shift_bias,
            [self.subpel_seed_shift_nonbase, self.subpel_seed_shift_noise],
        );
        self.skip_no_refine_shift_bias = fold(
            self.skip_no_refine_shift_bias,
            [
                self.skip_no_refine_shift_nonbase,
                self.skip_no_refine_shift_noise,
            ],
        );
        self
    }
}
