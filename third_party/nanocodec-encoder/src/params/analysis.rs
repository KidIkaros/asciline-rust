//! Pre-analysis parameters: motion analysis (`analysis.*`), stillness
//! (`still.*`) and persistence (`persist.*`).

use nc_analysis::linear_threshold::{LinearThreshold, flag_feature, log_lambda_feature};

param_group! {
    /// Source motion search (`nc_analysis::motion`, SVT M12's HME + full-pel
    /// window). The defaults are SVT's search; codecs that only use small
    /// block vectors may run a lighter one (`CodecBackend::DEFAULT_PARAMS`).
    pub struct AnalysisParams ("analysis") {
        window_half_width: 4.0, [1.0, 4.0],
            "full-pel window half-width (x in -w..=w-1 around the HME result): lower is faster, worse vectors",
        window_half_height: 1.0, [0.0, 1.0],
            "full-pel window half-height (y in -h..=h): lower is faster, worse vectors",
        hme_level1: 1.0, [0.0, 1.0],
            "1 refines the quarter-resolution HME vector at half resolution before the full-pel window; 0 is faster",
        mixed_motion: 1.0, [0.0, 1.0],
            "1 adds full-pel positions for superblocks with mixed motion (crowds); 0 is faster",
        // On from each codec's medium to its slow end; the fast rungs pin 0
        // (docs/handoff/hierarchical-p.md "Quadrant search"). Local screens
        // (draw 2026-12-02, 62 clips, PC timed; HEVC, VP9 and AV2 with the
        // analysis on the reconstruction on both sides), score = dJ + k dCPU:
        // H.264 medium -0.48 [-0.72, -0.24] (dJ -0.83 %, CPU +1.60 %), slower
        // -0.47; AV1 medium -0.46, slower -0.41; VP9 medium -0.23, slower
        // -0.42; AV2 medium -0.37, slower -0.41; HEVC medium -0.31 [-0.50,
        // -0.13], veryslow -0.32 [-0.46, -0.18]: all IMPROVE. H.264 fast does
        // not (+0.06 [-0.38, +0.48]: dJ -0.83 % for CPU +3.22 %), nor
        // veryfast (-0.24 [-0.79, +0.36]). VVC keeps 0 (its DEFAULT_PARAMS).
        //
        // The value is a level SAD per level sample since 2026-12-03
        // (`nc_analysis::scene_change`: the level is the unit; the key keeps
        // its name so presets and tools keep working): the screened 4 per
        // luma pixel re-expressed at the noise floor, 4 - 0.5.
        quadrant_min_sad_per_pixel: 3.5, [0.0, 63.5],
            "each 32x32 quadrant of a searched superblock whose best match after the full-pel window, as the scene has it (level SAD per level sample), is not below this searches its own vector at half resolution (±16 x ±8 luma), tried as an extra full-pel position (0 = off; needs `hme_level1`): finds movers over part of a superblock, at more motion search",
        // Speed levers for the Fast preset search (engine-cpu, 2026-11-09);
        // defaults are the unchanged search. Measured P-frame instructions
        // (callgrind, crowd_mot17_09 720p, AV1 q180, analysis 8.76M of 104.3M):
        // HME range 8x2 -0.98% (analysis -0.82M); window exit 3 -0.36%;
        // zz gates 2/3/4 -1.11%; level-1 variance gate 1000: no change on
        // crowd (its mean variance is below 1000). For comparison, the
        // existing levers (HEVC QP 36): window 8x3 -> 2x1 -2.3%, level 1 off
        // -0.13%, mixed motion off -0.23%. Quality: docs/handoff/engine-cpu.md.
        //
        // The exit and its shifts are level SADs per level sample since
        // 2026-12-03 (the keys keep their names): half the luma values.
        window_exit_sad_per_pixel: 0.0, [0.0, 4.0],
            "full-pel window stops after its centre when the superblock's match there, as the scene has it (level SAD per level sample), is below this (0 = never): higher is faster, worse vectors",
        window_exit_shift_bias: 0.0, [-2.0, 2.0],
            "linear shift added to `window_exit_sad_per_pixel` (all 0 is the fixed exit)",
        window_exit_shift_nonbase: 0.0, [-2.0, 2.0],
            "linear shift on `window_exit_sad_per_pixel` for non-base frames (frame role)",
        window_exit_shift_lambda: 0.0, [-2.0, 2.0],
            "linear shift on `window_exit_sad_per_pixel` per (ln(λ) - 3.5) / 4",
        window_exit_shift_noise: 0.0, [-2.0, 2.0],
            "linear shift on `window_exit_sad_per_pixel` per luma noise sigma / 5 (the luma sigma is twice `noise_sigma`)",
        hme_range_x: 16.0, [1.0, 16.0],
            "HME window half-width in quarter-resolution samples (x4 luma): lower is faster, misses fast motion until it is seeded",
        hme_range_y: 4.0, [0.0, 4.0],
            "HME window half-height in quarter-resolution samples (x4 luma): lower is faster, misses vertical motion until it is seeded",
        // Off until judged with the layer structure (Astra's review
        // 2026-12-05, finding 2); on, it changes distance-1 streams on the
        // HME path (docs/handoff/hierarchical-p.md "Search reach at
        // distance").
        hme_centre_per_axis: 0.0, [0.0, 1.0],
            "1 holds the HME window centre inside the level borders per axis by that axis' window (an accurate vertical seed beyond 64 luma is kept); 0 holds both axes by the widest window",
        // Off (1) until judged with the layer structure; distance-1 streams
        // are the same at any value (docs/handoff/hierarchical-p.md "Search
        // reach at distance": HME path at distance 4, analysis SAD -4.4 %,
        // +0.5..+1.3 % instructions on layered streams).
        hme_distance_scale: 1.0, [1.0, 4.0],
            "largest factor the reference distance widens the HME window (and the predictive search's wide walk) by, each side at most ±64 luma: 1 keeps the window at every distance; higher finds the larger motion of frames predicted from further back, at more positions on those frames only",
        // The predictive search (`nc_analysis::motion` `predict.rs`, the
        // owner's analysis redesign 2026-12-03): off until judged on real
        // encodes; starting values from the design hand-over.
        predict: 0.0, [0.0, 1.0],
            "1: superblocks on the hierarchical path take the predictive search (free candidates, a short descent, and the coarse walk only where the result is unexpectedly bad) instead of HME and the full-pel window",
        predict_radius: 1.0, [0.0, 2.0],
            "the predictive search's descent ring radius in luma samples (0: the cross of the four nearest positions): higher measures more positions per ring",
        predict_steps: 2.0, [0.0, 3.0],
            "the predictive search's most descent rings: higher follows a vector further",
        predict_trigger: nc_analysis::motion::PREDICT_TRIGGER, [0.0, 4.0],
            "the predictive search runs its coarse walk where the 64x64 SAD per sample is above this times its neighbourhood's: lower walks more often (0 with a 0 floor: always)",
        predict_floor_per_sample: nc_analysis::motion::PREDICT_FLOOR_PER_SAMPLE, [0.0, 32.0],
            "a 64x64 luma SAD per sample at or below this never makes the predictive search walk: lower walks more often",
        predict_window: 1.0, [0.0, 1.0],
            "1: the predictive search's recovery ends with the full-pel window around the coarse walk's vector; 0: a descent from it (fewer positions)",
        // Off until judged (Astra's review 2026-12-05, finding 3).
        predict_walk_keeps_zero: 0.0, [0.0, 1.0],
            "1: the predictive search's coarse walk returns zero where zero's quarter-level SAD is below every position it walked",
        predict_distance_scale: 0.0, [0.0, 1.0],
            "1: the predictive search's descent steps and coarse-walk budget grow with the reference distance, and its walk trigger is divided by it",
        predict_audit: 0.0, [0.0, 1.0],
            "1: on base frames a learned share of superblocks also runs the hierarchical search, keeps the better vectors, and the share rises where that search wins",
        search_compare: 0.0, [0.0, 1.0],
            "Diagnostic: 1 runs both the predictive and the hierarchical search on every superblock on the hierarchical path and records them in the label dump (`sb/search_compare`); the stream is `analysis.predict`'s search",
        hme_level1_max_variance: 0.0, [0.0, 10000.0],
            "HME level 1 only on frames whose mean 8x8 luma variance is below this (0 = every frame; SVT M12 uses 1000): lower is faster",
        // The three zero-vector gates judge the scene's change, a level SAD
        // per level sample since 2026-12-03 (`motion.rs`; the keys keep
        // their names so presets and tools keep working).
        static_sad_per_pixel: nc_analysis::motion::STATIC_SAD_PER_SAMPLE, [0.0, 3.5],
            "superblocks whose zero-vector level SAD per level sample (the scene's change) is below this are static (no search): higher is faster",
        one_position_sad_per_pixel: nc_analysis::motion::ONE_POSITION_SAD_PER_SAMPLE, [0.0, 5.5],
            "below this zero-vector level SAD per level sample the full-pel search is the zero vector alone: higher is faster",
        skip_hme_sad_per_pixel: nc_analysis::motion::SKIP_HME_SAD_PER_SAMPLE, [0.0, 7.5],
            "below this zero-vector level SAD per level sample HME is skipped and the window centres on zero: higher is faster",
        // The refined half of coding's static decision
        // (`nc_analysis::refined`): the planner's static node, the RD split
        // and the static skip's offer. v0.12.0's `analysis.recon_static_step` (AV1 fast and
        // medium only); now an engine default for every codec and preset.
        // One fraction for every frame: on frames no slot takes, recall
        // plateaus by 0.15 x step (refined.rs).
        refined_step: nc_analysis::refined::REFINED_STEP_FRACTION, [0.0, 1.0],
            "a block whose every 8x8 cell's zero-vector SAD per luma sample against the reconstruction is under this times the coding's sample step, never under the scene's noise floor, is refined: with still neighbours and zero analysis vectors, static for the planner, the RD split and the static skip (0 = the noise floor alone)",
        // The dark half of the refined rule (`nc_analysis::refined`, "Dark
        // and low-light content"): engine default, every codec and preset.
        refined_luma: nc_analysis::refined::REFINED_LUMA_FRACTION, [0.0, 1.0],
            "a cell is refined only where its zero-vector SAD per luma sample is also within this fraction of its mean luma (never under the noise floor or one level a sample): lower holds dark cells tighter (slower, finer); 0 = no luma term",
        // The coherent half of the refined rule (`nc_analysis::refined`,
        // "Coherent drift"): engine default, every codec and preset.
        refined_drift: nc_analysis::refined::REFINED_DRIFT_FRACTION, [0.0, 1.0],
            "a cell is refined only where its signed zero-vector change (source sum less reference sum) is within this fraction of its refined limit: a smooth pan or a gain drift has |change| near its SAD, noise far below it; lower is tighter (slower, finer); 1 = no drift term",
        zero_gate_shift_bias: 0.0, [-1.0, 2.0],
            "linear scale shift on the three zero-vector motion gates (`scale = (1 + shift).max(0)`; all 0 is the fixed gates)",
        zero_gate_shift_nonbase: 0.0, [-1.0, 2.0],
            "linear scale shift on the three zero-vector motion gates for non-base frames (frame role)",
        zero_gate_shift_lambda: 0.0, [-1.0, 2.0],
            "linear scale shift on the three zero-vector motion gates per (ln(λ) - 3.5) / 4",
        zero_gate_shift_noise: 0.0, [-1.0, 2.0],
            "linear scale shift on the three zero-vector motion gates per luma noise sigma / 5 (the luma sigma is twice `noise_sigma`)",
        zero_gate_shift_neighbour_mv: 0.0, [-1.0, 2.0],
            "linear scale shift on the three zero-vector motion gates per moving-neighbour SB fraction [0, 1]",
        // Below 8: the noise-relative cells (worst moving 8x8 block, scene-sanity
        // 2026-11-22). nceval.train against 64 (base 05225aed19dd, draw 2026-11-22),
        // L3 / final check J: HEVC medium -0.06 / -0.36, slower -0.24 / -0.01;
        // VVC medium -0.27 / -0.10, slow -0.10 / +0.20, slower -0.08 / -0.50;
        // AV1 medium -0.41 / -0.40, slow -0.11 / -0.48, slower -0.42 / -0.49;
        // VP9 medium -0.10 / -0.73, slow -0.09 / +0.07; AV2 medium +0.06 / -0.53,
        // slow -0.41 / -0.31, slower -0.36 / +0.12 %. Cycles +0.5..+3.0 %. The
        // demo's small-movers scene: BD-J -7.5 (HEVC, VVC) to -10.5 % (AV1).
        // Rungs not screened (and HEVC slow, L3 +0.33 %) pin 64.
        zero_gate_cell: 0.0, [0.0, 64.0],
            "what the three zero-vector gates judge (`motion.rs` step 1): 64 the superblock's average zero-vector SAD per pixel, 8 or 16 its worst cell of that side, below 8 its worst 8x8 block among those pre-analysis' noise-relative test finds moving: the cells see a small mover the superblock average hides, at more motion search",
    }
}

param_group! {
    /// The stillness detector (`nc_analysis::still`) the static-content
    /// levers read (`decision.static_zero_vector`). It changes nothing on its
    /// own.
    /// Classifier measurements against a long-horizon oracle (TRAIN, 150
    /// frames; `docs/handoff/static-detect.md`): per-frame pre-analysis
    /// static (run 1, guard 0) has precision 0.45 (crowd 0.31), run 8 with
    /// guard 1 0.82 (crowd 0.56, static 0.97) at recall 0.80.
    pub struct StillParams ("still") {
        min_run: nc_analysis::still::DEFAULT_MIN_RUN as f32, [1.0, 32.0],
            "consecutive static frames before a block counts as still: higher is stricter",
        guard: nc_analysis::still::DEFAULT_GUARD as f32, [0.0, 3.0],
            "radius in 8x8 blocks that must also be static this frame: higher keeps further from motion",
    }
}

impl StillParams {
    /// The analysis crate's stillness configuration for these values.
    #[must_use]
    pub fn still_config(&self) -> nc_analysis::still::StillConfig {
        nc_analysis::still::StillConfig {
            min_run: self.min_run.round().clamp(1.0, f32::from(u8::MAX)) as u8,
            guard: self.guard.round().clamp(0.0, f32::from(u8::MAX)) as u8,
        }
    }
}

param_group! {
    /// The reuse term of block AQ (`reuse.rs`, `aq.rs`): still blocks are
    /// refined at the step their measured reuse warrants. Only backends
    /// with block-level QP use it; rate control budgets the offsets with
    /// the variance term's.
    pub struct PersistParams ("persist") {
        reuse: 1.0, [0.0, 1.0],
            "1 quantizes still blocks at the step their measured reuse warrants (lambda / (1 + reuse)) whenever their reconstruction is worse than that step delivers (`reuse.rs`): 0 is off",
        // Found by `static_recovery` with a stronger cadence
        // (`structure.inherited_depth`): the frame after a key is a cadence
        // leaf, and the one refinement of a starved key's still half landed
        // coarser by the leaf's offset (AV1: recovered 46.9 dB against an
        // undisturbed 49.0; 48.4 with the static-scaled cadence).
        /// 2 since rc-key-budget (2026-11-21; final-check per codec and preset
        /// in docs/handoff/rate-control.md "Reuse offsets on keys"); the SVC
        /// presets pin 1: `ReuseTerm::key_cells`.
        /// H.264, HEVC, AV1 and VP9 Default set 0 (2026-11-27, their
        /// `DEFAULT_PARAMS`); AV2 and VVC keep 2: the same final check read
        /// AV2 +0.20% [+0.02, +0.39] and VVC +0.32% [+0.14, +0.53] with 0.
        reuse_keys: 2.0, [0.0, 2.0],
            "the reuse term on keys: 1 codes each still block at the step that keeps its quality (planned against the inter level), 0 codes keys at their own quantizer, 2 does the first unless rate control's allowance bounds the key (its bits are fixed, so the offsets would coarsen the rest)",
        reuse_level_price: 0.0, [0.0, 1.0],
            "1 prices a still block's refinement against the inter level on every frame: on a frame the QP cadence codes coarser (a leaf) the block gets that much more offset, so a recovery does not depend on the role of the frame it falls on; 0 prices it against the frame's own quantizer",
    }
}

impl AnalysisParams {
    /// The analysis crate's search configuration for these values.
    #[must_use]
    pub fn search_config(&self) -> nc_analysis::motion::SearchConfig {
        nc_analysis::motion::SearchConfig {
            window_half_width: self.window_half_width.round() as i16,
            window_half_height: self.window_half_height.round() as i16,
            window_exit_per_sample: self.window_exit_sad_per_pixel,
            hme_range_x: self.hme_range_x.round() as i16,
            hme_range_y: self.hme_range_y.round() as i16,
            hme_distance_scale: self.hme_distance_scale.round() as u32,
            // Frame-dependent: set per frame by the analyzer.
            distance: 1,
            corrections: nc_analysis::motion::SearchCorrections {
                centre_per_axis: self.hme_centre_per_axis >= 0.5,
                walk_keeps_zero: self.predict_walk_keeps_zero >= 0.5,
            },
            hme_level1: self.hme_level1 >= 0.5,
            hme_level1_max_variance: if self.hme_level1_max_variance > 0.0 {
                self.hme_level1_max_variance
            } else {
                f32::INFINITY
            },
            mixed_motion: self.mixed_motion >= 0.5,
            quadrant_min_per_sample: if self.quadrant_min_sad_per_pixel > 0.0 {
                self.quadrant_min_sad_per_pixel
            } else {
                f32::INFINITY
            },
            gates: nc_analysis::motion::ZeroVectorGates {
                static_per_sample: self.static_sad_per_pixel,
                one_position_per_sample: self.one_position_sad_per_pixel,
                skip_hme_per_sample: self.skip_hme_sad_per_pixel,
                cell: nc_analysis::motion::GateCell::from_side(self.zero_gate_cell),
            },
            // Frame-dependent: set per frame by `with_motion_shifts`.
            zero_gate_shift: None,
            window_exit_shift: None,
            predict: nc_analysis::motion::PredictConfig {
                enabled: self.predict >= 0.5,
                radius: self.predict_radius.round() as i16,
                steps: self.predict_steps.round() as u8,
                trigger: self.predict_trigger,
                floor_per_sample: self.predict_floor_per_sample,
                window: self.predict_window >= 0.5,
                distance_scale: if self.predict_distance_scale >= 0.5 {
                    nc_analysis::motion::MAX_DISTANCE_SCALE
                } else {
                    1
                },
                audit: nc_analysis::motion::AuditConfig {
                    enabled: self.predict_audit >= 0.5,
                    ..nc_analysis::motion::AuditConfig::default()
                },
                compare: self.search_compare >= 0.5,
            },
            // Frame-dependent: the frame's λ, set per frame.
            mv_cost_per_bit: 0.0,
            // Frame-dependent: set per frame (`Analyzer::set_motion_evidence`).
            motion_evidence: None,
        }
        .clamped()
    }

    /// Whether the motion exits carry linear shifts
    /// (`analysis.{zero_gate,window_exit}_shift_*`), which make the search
    /// settings differ from frame to frame.
    #[must_use]
    pub fn has_motion_shifts(&self) -> bool {
        [
            self.zero_gate_shift_bias,
            self.zero_gate_shift_nonbase,
            self.zero_gate_shift_lambda,
            self.zero_gate_shift_noise,
            self.zero_gate_shift_neighbour_mv,
            self.window_exit_shift_bias,
            self.window_exit_shift_nonbase,
            self.window_exit_shift_lambda,
            self.window_exit_shift_noise,
        ]
        .iter()
        .any(|&term| term != 0.0)
    }

    /// `search` with the motion exits' linear shifts of a frame: its
    /// constant terms (whether it is a `nonbase` frame, its λ) folded into
    /// each shift's bias, leaving the per-SB features to the search.
    pub fn with_motion_shifts(
        &self,
        search: &mut nc_analysis::motion::SearchConfig,
        nonbase: bool,
        lambda: f32,
    ) {
        let frame = [flag_feature(nonbase), log_lambda_feature(lambda)];
        let frame_bias = |bias: f32, weights: [f32; 2]| {
            LinearThreshold::new(bias, weights).map_or(bias, |shift| shift.at(&frame))
        };
        search.zero_gate_shift = LinearThreshold::new(
            frame_bias(
                self.zero_gate_shift_bias,
                [self.zero_gate_shift_nonbase, self.zero_gate_shift_lambda],
            ),
            [
                self.zero_gate_shift_noise,
                self.zero_gate_shift_neighbour_mv,
            ],
        );
        search.window_exit_shift = LinearThreshold::new(
            frame_bias(
                self.window_exit_shift_bias,
                [
                    self.window_exit_shift_nonbase,
                    self.window_exit_shift_lambda,
                ],
            ),
            [self.window_exit_shift_noise],
        );
    }
}
