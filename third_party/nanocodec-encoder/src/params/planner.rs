//! The partition planner's parameters (`planner.*`).

param_group! {
    /// The partition planner (`partition_plan.rs`, SVT's very-light PD0 and
    /// depth removal).
    pub struct PlannerParams ("planner") {
        /// See `partition_plan.rs` for the measurements behind the default.
        lambda_scale: 2.0, [0.25, 8.0],
            "planner λ multiple of the mode-decision λ: higher splits less",
        noise_split: 0.0, [0.0, 1.0],
            "1 splits a still node of 32x32 or more that fails the noise skip's test (`decision.noise_skip`) when some of its quarters pass it, so they can skip: more of a noisy still picture is skipped (AV1 and HEVC plan large leaves)",
        distortion_cap_per_lambda: 0.125, [0.0, 1.0],
            "per-sample distortion cap as a fraction of planner λ: higher lets noisy blocks split",
        split_rate_factor: 2.0, [0.5, 4.0],
            "multiple of the split symbol's bits: higher splits less",
        /// See `Planner::leaf_bits`.
        leaf_bits: 0.0, [0.0, 64.0],
            "mode and vector bits charged to every planned inter leaf (0 = the backend's estimate, `planner.leaf_bits_estimate`): higher splits less, as each extra block pays its signalling",
        /// See `Planner::leaf_bits`.
        leaf_bits_estimate: 1.0, [0.0, 1.0],
            "1 charges every planned inter leaf the backend's estimate of its cheapest signalling (`CodecBackend::planner_leaf_bits`) where `planner.leaf_bits` is 0; 0 charges nothing",
        /// See `Planner::distortion`.
        dc_bits: 4.0, [0.0, 256.0],
            "bits a leaf's mean residual costs to code, in planner λ: its mean error counts as distortion up to this cost (0 = free, SVT's variance): higher splits less where coarse quantisation leaves block means uncoded",
        bias_base: 1100.0, [800.0, 1400.0],
            "parent cost multiplier (‰) before quantiser slope: higher favours splitting",
        bias_q_slope: 150.0, [0.0, 400.0],
            "parent cost multiplier reduction (‰) at the top quantiser: higher keeps more parents at high QP",
        bias_min: 900.0, [700.0, 1100.0],
            "lowest parent bias (‰)",
        bias_max: 1200.0, [1000.0, 1500.0],
            "highest parent bias (‰)",
        /// SVT's `HIGH_8x8_DIST_VAR_TH` (50000) capped too often for us; 3x
        /// keeps more 64x64 leaves where the planner's cost already prefers
        /// them. Real-use screen at k 0.1: AV1 proxy-6 `J_real` −0.6%, HEVC
        /// proxy-4 −0.3%, no guards (500000: AV1 −0.7%); 720p AV1
        /// `FoodMarket` 100 kbps MS-SSIM .769 → .773.
        high_8x8_cost_variance: 150_000.0, [5_000.0, 1_000_000.0],
            "8x8 cost spread above which blocks are capped at 32x32: lower caps more",
        /// No depth removal by default (2026-11-15): the planner keeps the
        /// 16x16 and 8x8 children it would drop. Adoption screens (k 0.1,
        /// pool draw 2026-11-15, L3 600 f): HEVC -1.01% (with merge 4),
        /// AV2 -3.12% (with parity hiding), AV1 -0.66% [-1.13, -0.24], VVC
        /// +0.01% [-0.02, +0.05] (equal), VP9 -0.06% [-0.20, +0.08] (BETTER). AV1 tripped the periodic-key
        /// pulse guard by 0.01 dB (+0.26 > +0.25), adopted on judgement. The Fast presets
        /// pin the old 25 / 50.
        depth_removal_th_32_16: 0.0, [0.0, 200.0],
            "depth removal 32→16 improvement threshold (‰): higher removes small blocks more",
        depth_removal_th_16_8: 0.0, [0.0, 400.0],
            "depth removal 16→8 improvement threshold (‰): higher removes small blocks more",
        depth_removal_qp_scale: 2.0, [0.0, 8.0],
            "depth removal threshold multiplier: higher removes small blocks more",
        depth_removal_min_quantizer: 0.0, [0.0, 1.0],
            "relative quantizer (0 finest, 1 coarsest) below which depth removal is skipped: higher keeps small blocks on offer at fine quantizers, at more planning work",
        /// 4 (16x16) is SVT M10+ (`partition_plan.rs`); 3 re-allows 8x8
        /// inter blocks, 5 stops at 32x32.
        inter_min_log2: 4.0, [3.0, 5.0],
            "smallest planned inter block inside the frame (log2, rounded): lower splits finer at extra planning and mode-decision work",
        /// The fine-floor gate (`fine_floor.rs`): all 0 (off) keeps the
        /// floor on every superblock, byte-identical.
        fine_floor_bias: 0.0, [-4.0, 4.0],
            "the fine-floor gate's score where every feature is 0: per inter superblock the floor `planner.inter_min_log2` holds where the score (with the other `fine_floor_*` terms) is at least 0, else it is one level higher (all terms 0: off, the floor everywhere): higher allows the smallest blocks on more superblocks, at more planning and trial work",
        fine_floor_camera: 0.0, [-4.0, 4.0],
            "fine-floor score per unit of ln(1 + the frame's camera motion, luma samples per frame, from the global motion fit)",
        fine_floor_motion_gain: 0.0, [-4.0, 4.0],
            "fine-floor score per unit of ln(best 16x16 motion-search SAD sum / best 8x8 SAD sum) over the superblock: what finer vectors predict better",
        fine_floor_residual: 0.0, [-4.0, 4.0],
            "fine-floor score per unit of ln(1 + best 16x16 motion-search SAD per sample / quantizer step): the residual left at 16x16",
        /// Rows of screen text at a pitch that is not a multiple of 16 jump
        /// by whole samples on different frames, so one 16x16 holds rows
        /// with different motion (`partition_plan.rs` "Motion-gated floor").
        /// 0 (off) by default.
        inter_floor_motion_gate: 0.0, [0.0, 16.0],
            "a block at the inter floor (`planner.inter_min_log2`) whose quadrants' motion-search vectors differ by at least this many whole samples may also be split one level below it (0: off): lower opens the floor more often, at more planning work",
        /// Camera content rarely has quadrants that each match exactly at
        /// their own vector; text that moved by whole samples does. The
        /// vector test alone opened the floor on natural clips too.
        inter_floor_sad_ratio: 1.0, [0.0, 1.0],
            "with the motion-gated floor on, it opens only where the quadrants' own motion-search SADs sum to at most this fraction of the block's (1: no SAD test): lower opens it only where the quadrants' own vectors predict them much better",
        /// 2 vs fixed 16x16 (with AV1's then key-frame chroma scaling), AV1 TRAIN6
        /// 150f: PSNR-YUV/V1 BD −3.78%/−5.04%, every clip better on both;
        /// about +110–215M instructions per 720p key frame.
        intra_plan: 2.0, [0.0, 2.0],
            "key frames: 0 codes the configured fixed block size, 1 plans the partition by source variance, 2 by the backend's transform-based leaf cost where it has one (AV1; others keep the fixed size), at extra planning work",
        /// 1050: the transform leaf cost predicts DC only, so it misses what
        /// smaller blocks gain from their own directions (a 64x64 VVC CU
        /// with 32-point units costs the same as its four 32x32 CUs). `VVenC`'s
        /// all-intra partitions in our encoder gain ~5% YUV; 1050, all-intra
        /// fixed-QP BD (4 TRAIN clips, PSNR-YUV): VVC −1.1%, AV1 −1.1%, HEVC
        /// −1.6%, VP9 −1.1%, AV2 −1.9%. Real-use screen at k 0.1, proxy-6:
        /// VVC `J_real` −0.6%, AV1 −0.4%, no guards. Best-of-four-directions
        /// leaf costs gain luma but lose chroma (+0.2% to +2.4% YUV), also
        /// with a reference-noise term (docs/handoff/res-indep.md).
        intra_bias: 1050.0, [800.0, 1400.0],
            "key-frame parent cost multiplier (‰): higher favours smaller intra blocks, spending more work and partition bits for finer prediction",
        intra_min_log2: 3.0, [3.0, 6.0],
            "smallest planned key-frame block (log2): higher is faster and cheaper to signal, but predicts detail worse",
        /// Key-plan rectangles (`key_plan.rs` "Shapes"), only for backends
        /// declaring key-frame shapes (VVC `vvc.intra_mtt`).
        key_shape_ratio: 0.0, [0.0, 2.0],
            "key frames, transform planning: a planned leaf becomes the backend's cheapest rectangular shape where the shape's estimated cost (its parts' leaf costs and shape bits) is below this fraction of the leaf's (0: no shapes): higher plans more rectangles; with the key RD search they are then coded against the leaf",
        /// Rectangular leaves (`partition_plan.rs` "Rectangular shapes"),
        /// only for backends declaring shapes.
        rect_min_log2: 3.0, [2.0, 6.0],
            "smallest side (log2) of a planned rectangular inter leaf: higher plans fewer, larger shapes at less planning work",
        rect_against_leaf: 1.0, [0.0, 1.0],
            "1 offers rectangular shapes where the square plan is one leaf as well as where it splits; 0 only replaces quad splits (fewer, cheaper shapes)",
        rect_bias: 1000.0, [800.0, 3000.0],
            "rectangular shape cost multiplier (‰) against the plan it competes with: higher plans fewer shapes (each extra leaf's signalling is not in the planner's cost)",
        rect_motion_gate: 1.0, [0.0, 16.0],
            "measure a rectangular shape only where every motion-search vector of one leaf differs from every one of the next by at least this many whole samples (0 measures every declared shape): higher is faster, with fewer shapes",
        /// Speed gate of the zero-out trial (`partition_plan.rs` "Zero-out"):
        /// skips it where the leaf's residual sigma is below this fraction
        /// of the step, where the four leaves' fine detail would quantise
        /// to zero too. VVC Default instructions (gate, 30 f, QP 36,
        /// Johnny): ungated +14 %, 0.2 -0.8 % against the former QP floor;
        /// `pool_meva_hospital_g301` CBR 150 / 400 mean PSNR-Y 0: 41.65 /
        /// 46.36, 0.1: 41.70 / 46.36, 0.2: 41.78 / 46.57, 0.3: 41.43 / 46.49.
        zero_out_gate: 0.2, [0.0, 1.0],
            "inter leaves larger than the backend's full-spectrum transform (VVC's 64-point units) are confirmed against four leaves by coded cost only where their residual's standard deviation is at least this fraction of the quantizer step (0: always): higher skips more trials, keeping large leaves whose fine detail would quantise away anyway",
        /// The zero-trial split selector (`split_selector.rs`).
        // 1 since 2026-12-03 (uniform settings): every codec with the inter planner set it, and
        // it now runs on every fast and medium-side rung (screens in the VP9 and VVC preset
        // files); H.264 has no inter planner (streams unchanged). The rungs that still pin 0
        // carry their figures.
        split_selector: 1.0, [0.0, 1.0],
            "1 shifts the inter planner's parent bias at each node by a fitted function of its residual, quadrant and motion-search evidence (`split_selector.rs`), 0 compares the plain variance costs: 1 follows the coded cost's split decisions more closely at no coding work",
        split_selector_scale: 1.0, [0.0, 3.0],
            "multiple of the split selector's fitted bias shift (`planner.split_selector`): 0 is the plain planner, higher trusts the selector more",
        /// Tuned corrections to the selector's fitted `h` (`split_selector.rs`
        /// `SelectorTerms`): all 0 is the fitted selector exactly.
        split_selector_d_bias: 0.0, [-2.0, 2.0],
            "with the split selector on, added to the selector's intercept (positive favours the split; 0: the fitted selector)",
        split_selector_d_residual: 0.0, [-2.0, 2.0],
            "with the split selector on, added to its coefficient of ln(1 + residual variance per sample / λ) (positive favours the split; 0: the fitted selector)",
        split_selector_d_mean: 0.0, [-2.0, 2.0],
            "with the split selector on, added to its coefficient of ln(1 + mean residual energy per sample / λ) (positive favours the split; 0: the fitted selector)",
        split_selector_d_quadrant_gain: 0.0, [-2.0, 2.0],
            "with the split selector on, added to its coefficient of ln(quadrant variance sum / node variance) (positive favours the split; 0: the fitted selector)",
        split_selector_d_quadrant_imbalance: 0.0, [-2.0, 2.0],
            "with the split selector on, added to its coefficient of ln(largest / smallest quadrant variance) (positive favours the split; 0: the fitted selector)",
        split_selector_d_vector_distance: 0.0, [-2.0, 2.0],
            "with the split selector on, added to its coefficient of ln(1 + quadrant vector distance) (positive favours the split; 0: the fitted selector)",
        split_selector_d_search_split_gain: 0.0, [-2.0, 2.0],
            "with the split selector on, added to its coefficient of ln(split SAD / whole SAD) (positive favours the split; 0: the fitted selector)",
        split_selector_d_node_64: 0.0, [-2.0, 2.0],
            "with the split selector on, added to its 64x64-node term (positive favours the split; 0: the fitted selector)",
        split_selector_d_node_32: 0.0, [-2.0, 2.0],
            "with the split selector on, a 32x32-node term (the fit has none) (positive favours the split; 0: the fitted selector)",
        split_selector_d_lambda: 0.0, [-2.0, 2.0],
            "with the split selector on, a term per unit of ln λ (the fit has none) (positive favours the split; 0: the fitted selector)",
        /// The distilled flip guide (`flip_guide.rs`): an oracle-grade
        /// experiment, default off.
        flip_tree: 0.0, [0.0, 8.0],
            "k > 0 has the inter planner take the other choice of leaf or quad split wherever the k-th generated decision tree (`flip_trees.rs`, distilled from the RD partition search) says the search would, without a trial; 0 keeps the planner's choice",
        flip_direction: 0.0, [0.0, 2.0],
            "with the flip guide on (`planner.flip_tree`), which flips it may make (rounded): 0 both, 1 only a planned split coded as its leaf, 2 only a planned leaf split",
        rect_rd: 0.0, [0.0, 1.0],
            "1 has the backend's inter rate-distortion cost (sub-sample vector, transform, quantisation, coefficient and mode bits) confirm each shape the variance model plans against the square plan, 0 trusts the variance model: 1 rejects shapes that cost more to code, at a coded-cost trial per planned shape",
        /// The RD partition search (`rd_split.rs`): inter-picture nodes
        /// decided by coding their candidates, for backends with node
        /// trials (`CodecBackend::begin_node_trial`).
        rd_split: 0.0, [0.0, 1.0],
            "1 decides each inter node's partition by coding its candidates (leaf, quad split, rectangular shapes near the plan) and keeping the cheapest coded one, 0 codes the planned partition: 1 is much slower, better partitions",
        rd_split_deeper: 1.0, [0.0, 3.0],
            "with the RD partition search on, quad splits are tried up to this many levels below the planned leaves (rounded): higher is slower, finer partitions on offer",
        rd_split_shallower: 1.0, [0.0, 3.0],
            "with the RD partition search on, leaves are tried up to this many levels above the planned leaves (rounded): higher is slower, larger leaves on offer",
        rd_split_shapes: 2.0, [0.0, 2.0],
            "with the RD partition search on, which nodes also try the backend's rectangular shapes (rounded): 0 only the planned shape, 1 nodes the plan codes as a leaf or shape, 2 wherever a leaf is tried: higher is slower",
        rd_split_skip_exit: 1.0, [0.0, 1.0],
            "with the RD partition search on, 1 tries nothing smaller at a node whose planned leaf codes as a skip CU: faster, rarely worse",
        rd_split_margin: 0.0, [0.0, 4.0],
            "with the RD partition search on, a planned node is also coded the other way (split for a planned leaf, leaf for a planned split) only where the planner's cost of that alternative is below this multiple of its choice's (0: everywhere): lower is faster, searches only the nodes the variance model nearly tied",
        /// The context gate (`rd_split.rs`, `depth_context.rs`).
        rd_split_context: 0.0, [0.0, 1.0],
            "with the RD partition search on, 1 tries a planned node's alternative (split for a leaf, leaf for a split) only where the leaves coded around it (left and above neighbours, the co-located area of the last frame) suggest it (`rd_split_deepen_context`, `rd_split_merge_context`), 0 everywhere: 1 is faster",
        rd_split_deepen_context: -1.0, [-3.0, 3.0],
            "with the context gate on, a planned leaf tries the split only where the smaller of its neighbours' and co-located leaf levels, relative to its own, is at most this (rounded): lower is faster",
        rd_split_merge_context: -1.0, [-4.0, 4.0],
            "with the context gate on, a planned split tries the leaf only where its neighbours' and co-located leaf levels relative to its own (each clamped to +-2) sum to at least this (rounded): higher is faster",
        rd_split_frame_period: 1.0, [1.0, 16.0],
            "with the RD partition search on, it runs on one inter frame in this many (rounded; the others code their plan): higher is faster",
        rd_split_deepen_residual: 0.0, [0.0, 4.0],
            "with the RD partition search on, a planned leaf tries the split only where its residual variance per sample (at its search vector, from planning) is at least this many λ (0: everywhere): higher is faster",
        /// The post-trial stop (`rd_split.rs` `FirstTrialStop`): a planned
        /// inter node skips its alternatives where `bias + w · features` of
        /// its planned candidate's coding is above 0; all 0 never stops.
        rd_split_stop_bias: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term the score's constant: a positive score skips the planned node's other candidates (all 0: never)",
        rd_split_stop_cost: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of ln(1 + the planned candidate's coded cost per sample / λ): a positive score skips the planned node's other candidates (all 0: never)",
        rd_split_stop_bits: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of ln(1 + its bits per 8x8): a positive score skips the planned node's other candidates (all 0: never)",
        rd_split_stop_distortion: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of ln(1 + its distortion per sample / λ): a positive score skips the planned node's other candidates (all 0: never)",
        rd_split_stop_skip: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term for a planned leaf coded as a skip CU: a positive score skips the planned node's other candidates (all 0: never)",
        rd_split_stop_nonzero: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of ln(1 + its non-zero levels per 8x8): a positive score skips the planned node's other candidates (all 0: never)",
        rd_split_stop_planned_split: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term for a planned split (0: a planned leaf): a positive score skips the planned node's other candidates (all 0: never)",
        rd_split_stop_size: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per level of the node's log2 size above 16x16: a positive score skips the planned node's other candidates (all 0: never)",
        rd_split_stop_margin: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of ln(planner margin) (clamped to [0, 2]; the planner then records its margins): a positive score skips the planned node's other candidates (all 0: never)",
        rd_split_stop_neighbours: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per level of the neighbours' leaf log2 relative to the node (clamped to +-2): a positive score skips the planned node's other candidates (all 0: never)",
        rd_split_stop_co_located: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per level of the co-located leaf log2 relative to the node (clamped to +-2): a positive score skips the planned node's other candidates (all 0: never)",
        /// The stop network's terms (`stop_value.rs`), added to the post-trial
        /// stop's score: `Σ net_h{j} · h_j − net_weight · value`, the network's
        /// last hidden activations (in [0, 1]) and its predicted value of the
        /// alternatives (the stop's bias is the constant). All 0: the network
        /// is not run (the linear stop exactly). Tuned on encodes; the hidden
        /// layers are fitted offline.
        rd_split_stop_net_weight: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of minus the stop network's predicted log value of the planned node's other candidates: a positive score skips them (all net terms 0: the network is off)",
        rd_split_stop_net_h0: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of the stop network's last hidden activation 0 (in [0, 1]): a positive score skips the planned node's other candidates (all net terms 0: the network is off)",
        rd_split_stop_net_h1: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of the stop network's last hidden activation 1 (in [0, 1]): a positive score skips the planned node's other candidates (all net terms 0: the network is off)",
        rd_split_stop_net_h2: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of the stop network's last hidden activation 2 (in [0, 1]): a positive score skips the planned node's other candidates (all net terms 0: the network is off)",
        rd_split_stop_net_h3: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of the stop network's last hidden activation 3 (in [0, 1]): a positive score skips the planned node's other candidates (all net terms 0: the network is off)",
        rd_split_stop_net_h4: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of the stop network's last hidden activation 4 (in [0, 1]): a positive score skips the planned node's other candidates (all net terms 0: the network is off)",
        rd_split_stop_net_h5: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of the stop network's last hidden activation 5 (in [0, 1]): a positive score skips the planned node's other candidates (all net terms 0: the network is off)",
        rd_split_stop_net_h6: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of the stop network's last hidden activation 6 (in [0, 1]): a positive score skips the planned node's other candidates (all net terms 0: the network is off)",
        rd_split_stop_net_h7: 0.0, [-8.0, 8.0],
            "with the RD partition search on, the post-trial stop's term per unit of the stop network's last hidden activation 7 (in [0, 1]): a positive score skips the planned node's other candidates (all net terms 0: the network is off)",
        rd_split_tt_margin: 0.05, [0.0, 1.0],
            "with the RD partition search on, a ternary shape is tried only where the binary shape of its direction cost at most this fraction more than the best so far (1: always): lower is faster",
        rd_split_tail_satd: 0.0, [0.0, 1.0],
            "with the RD partition search on, fraction of an approximate luma SATD tail cost counted when pruning a split or shape near its bound (0: exact search without this estimate)",
        /// The RD partition search on key frames (`rd_split.rs` "Key
        /// frames"): needs the key plan (`intra_plan` above 0) and the
        /// backend's node trials. Measured in
        /// docs/analysis/key-frame-rdo-2026-11-21.md.
        key_rd_split: 0.0, [0.0, 1.0],
            "key frames: 1 decides each node's partition by coding the leaf and the quad split near the key plan and keeping the cheaper coded one, 0 codes the planned partition: 1 is much slower on key frames only, better key partitions",
        /// Off by default: AV1 key rectangles (`av1.key_rect_partitions`),
        /// docs/analysis/key-frame-rdo-2026-11-21.md section 11.
        key_rd_shapes: 0.0, [0.0, 1.0],
            "key frames, with the key RD partition search on: 1 also tries the backend's rectangular partitions wherever a leaf is a candidate (each coded by coded cost)",
        /// Cheaper key rectangles (docs/analysis/av1-key-intra-2026-11-28.md
        /// section 5): the full search by default.
        key_rd_shape_leaves: 1.0, [0.0, 1.0],
            "with `planner.key_rd_shapes`, 1 tries rectangles at every node where a leaf is tried, 0 only at the key plan's leaves: lower is faster",
        /// The leaf-cost gate of key shapes (`rd_split.rs` "Key shapes").
        key_rd_shape_min_cost: 0.0, [0.0, 64.0],
            "with `planner.key_rd_shapes`, shapes are tried only where the leaf, coded first, costs at least this many λ per 8x8 of its area (0: always): higher is faster, rectangles only where the leaf predicts badly",
        key_rd_deeper: 1.0, [0.0, 3.0],
            "with the key-frame RD partition search on, quad splits are tried up to this many levels below the planned leaves (rounded): higher is slower, finer key partitions on offer",
        key_rd_shallower: 1.0, [0.0, 3.0],
            "with the key-frame RD partition search on, leaves are tried up to this many levels above the planned leaves (rounded): higher is slower, larger key blocks on offer",
        /// The key search's margin gate (`rd_split.rs` "Key frames"): the
        /// intra counterpart of `rd_split_margin`, read from the key plan's
        /// margins. Measured in docs/analysis/intra-selection-2026-11-21.md.
        key_rd_margin: 0.0, [0.0, 4.0],
            "with the key-frame RD partition search on, a planned key node is also coded the other way only where the key plan's cost of that alternative is below this multiple of its choice's (0: everywhere): lower is faster, searches only the nodes the transform estimate nearly tied",
        key_rd_leaf_first: 0.0, [0.0, 1.0],
            "with the key-frame RD partition search on, 1 codes the leaf before a planned split where both are tried, so the split stops at the leaf's cost (same streams but for exact cost ties): faster where the plan over-splits",
    }
}
