//! Inter-frame block partitioning: SVT-AV1's "very light PD0" (VLPD0).
//!
//! `docs/reference/svt-av1-m12-rtc.md` §2. Per superblock, before any block
//! is coded:
//!
//! 1. **Size cap.** The largest block is 32x32 instead of 64x64 when the
//!    spread of the superblock's 8x8 motion-search costs is high
//!    (`get_max_block_size_rtc`: `me_8x8_cost_variance > 50000 · q_weight`).
//!    Past the codec's largest quantizer (`FramePlan::lambda_scale` > 1) the
//!    threshold grows with λ, and the parent bias below keeps falling with
//!    the planned quantizer (see "Rate awareness").
//! 2. **Depth removal.** Splitting below 32x32 is not even considered when
//!    the motion-search costs barely improve from 32x32 to 16x16 to 8x8
//!    (`set_depth_removal_level_controls`, level 7; the relative-improvement
//!    thresholds 25‰ and 50‰ scaled as SVT scales them).
//! 3. **Cost per block**: the variance of the whole-sample motion-compensated
//!    prediction from the *reconstructed* reference (best of the block's
//!    search vector and zero), plus its mean error up to the cost of coding
//!    the mean (`planner.dc_bits` λ), capped per sample at λ/8, plus λ · the
//!    bits of `PARTITION_NONE` (`compute_lpd0_cost_inter`, which counts the
//!    variance alone).
//! 4. **Split decision**, bottom-up: keep the parent if
//!    `bias · parent ≤ 1000 · (children + λ · 2 · bits(PARTITION_SPLIT))`,
//!    `bias = 1100 − 150 · q + {25, 50, 75}` by 8x8 cost spread, clipped to
//!    900..1200 (`test_split_partition_pd0`, `svt_aom_sig_deriv_enc_dec_pd0`).
//!
//! Inter blocks are 64, 32 or 16 square; 8x8 only where the frame edge
//! forces it (SVT disallows 8x8 from M10 up). `planner.inter_min_log2`
//! moves that floor: 8x8 for a quality-first preset, 32x32 for a fast one.
//!
//! ## Motion-gated floor
//!
//! `planner.inter_floor_motion_gate` opens the floor one level where the
//! motion search itself says a floor block holds parts that move apart:
//! two of its quadrants' search vectors differ by at least that many whole
//! samples. What it skips elsewhere: the planning and coding of blocks
//! below the floor, as with the plain floor. Why that is safe: a block
//! whose quadrants share a vector is predicted as well by one vector, so
//! the split could only buy residual detail, which the floor already gives
//! up. `planner.inter_floor_sad_ratio` also asks that the quadrants' own
//! vectors predict them much better than the block's (their summed SADs a
//! fraction of its SAD), the signature of content that moved by whole
//! samples; camera noise and texture rarely show it. The case it serves: screen text whose row pitch is not a multiple
//! of 16 (854x480 demo scene: 14.67 samples) jumps by 0 or 1 sample on
//! different frames for different rows. Measured on that scene at QP 34:
//! ledger idea `motion-gated-inter-floor`.
//!
//! ## Rate awareness
//!
//! SVT's variance treats each leaf's mean residual as free. Four children
//! then always "gain" the differences between their means, though at coarse
//! quantizers those means stay uncoded (skipped blocks) or cost a DC
//! coefficient each. `FoodMarket` at 100 kbps (AV1, 300 frames): at 720p the
//! children's variance was 12% below the parent's at the median while their
//! squared error was equal (same vectors), so 78% of the area went to 32x32
//! blocks: four times the blocks 360p codes for the same picture area, and
//! 0.75 dB below 360p upscaled. Charging the mean up to `dc_bits` λ (4: 4 to
//! 64 measured the same), with the λ-aware limits below, took 64x64 from 22%
//! to 64% of the area: PSNR-Y 26.24 → 26.76 dB, MS-SSIM 0.740 → 0.766
//! (360p upscaled: 27.14, 0.788; 360p itself moved ±0.03 dB). At 300 kbps,
//! where the 720p partition already matched 360p's, it is neutral to
//! slightly positive; `ParkJoy` and `CrowdRun` at 100 kbps +0.06 and +0.13 dB.
//! Normal operating range (real-use CBR screen at k 0.1, proxy-6, 150
//! frames): AV1 `J_real` −1.5%, HEVC −0.6%, no guard tripped.
//!
//! SVT's quantizer weighting sees only the coded quantizer, which stops at
//! the codec's largest. Past it the rate control raises λ instead
//! (`FramePlan::lambda_scale`, the squared step ratio): the size-cap
//! threshold is scaled by it, as distortion spreads are compared against
//! λ, and the bias formula's quantizer continues by
//! [`QUANTIZER_PER_STEP_OCTAVE`] per octave of planned step.
//!
//! SVT's units: its `RDCOST(λ, R, D)` weighs a bit at λ/128 squared-error
//! units, so its per-sample distortion cap `λ >> 10` is our λ/8.
//!
//! ## Zero-out
//!
//! A leaf larger than the backend's largest full-spectrum transform
//! ([`CodecBackend::full_spectrum_log2`]: VVC's 64x64 CU with one 64-point
//! unit, which codes only its 32x32 lowest frequencies) cannot code its
//! residual's fine detail at any quantizer. Neither the prediction variance
//! nor the static rule (a static node stays whole) sees that, so such a
//! leaf is confirmed by the backend's coded cost (`inter_leaf_cost`, whose
//! reconstruction error includes the discarded energy) against four leaves.
//! `pool_meva_hospital_g301` (static, CBR 400, 600 f): without it every P
//! picture planned 64x64 static leaves, 78 % of their residual energy lay
//! above frequency 32, and the P pictures settled 2.2 dB PSNR-Y below VVC's
//! former QP floor for 64-point units (46.63 → 44.40 dB; with it 46.57).
//! A backend without a coded cost (AV1 and AV2, whose 64-point transforms
//! also code only their 32 lowest frequencies) gets the four leaves
//! whenever the trial would run.
//! `planner.zero_out_gate` (0.2) skips the trial where the leaf's residual
//! is far below the step: ungated it cost +14 % instructions at QP 36,
//! gated the Default is -0.8..+1.2 % against the floor (docs/handoff/vvc.md,
//! "Zero-out").
//!
//! ## Rectangular shapes
//!
//! For a backend that declares rectangular partitions
//! ([`CodecBackend::partition_shapes`]: VVC binary/ternary splits, AV1
//! `PARTITION_HORZ/VERT`), a node that may be a leaf also prices its shapes
//! with the same leaf-cost model: each rectangular leaf's capped
//! prediction variance at its own best whole-sample vector, plus λ times the
//! shape's partition bits and a leaf's mode bits per leaf. A shape replaces
//! the square plan when it is cheaper than the plan it competes with: a
//! leaf weighted by the parent bias (a shape is a kind of split), or the
//! quad split's cost. Cheap in the real-time way (SVT-AV1 prunes its
//! non-square shapes with similar gates; `VVenC`'s fast MTT modes likewise):
//!
//! - nothing is measured for static nodes, nodes the planner may not code
//!   as leaves, or shapes whose leaves would be smaller than
//!   `planner.rect_min_log2`;
//! - a shape is measured only when the motion search separates its leaves
//!   (`planner.rect_motion_gate`: every search vector of one leaf differs
//!   from every one of the next by that many samples): leaves predicted by
//!   about one vector rarely repay the extra block's bits;
//! - its measurement stops as soon as the summed cost (times
//!   `planner.rect_bias`) reaches the plan it competes with (costs are
//!   nonnegative, so this is exact).
//!
//! The variance model overrates shapes: it misses the transform, which codes
//! smooth residual cheaply, and on whole samples a second vector gains what
//! the square leaf's sub-sample refinement would gain anyway. With
//! `planner.rect_rd` the backend's coded cost
//! ([`CodecBackend::inter_leaf_cost`], at sub-sample refined vectors)
//! confirms each planned shape against the square plan: the variance model
//! proposes, the coded cost decides.

use std::cell::{LazyCell, OnceCell, RefCell};

use nc_analysis::motion::SbStats;
use nc_analysis::preanalysis::PreAnalysis;
use nc_analysis::{MotionAnalysis, ResidualSad};
use nc_common::{Picture, Source};
use nc_dsp::{Dsp, Variance};

use crate::backend::CodecBackend;
use crate::decision::{Measurer, is_square_leaf, is_static, leaf_area, n_variance, refined_vector};
use crate::encoder::{MAX_TILING_SQUARES, search_vector, search_vectors};
use crate::flip_guide::{self, FlipDirection, FlipTree};
use crate::mv::{MV_UNITS_PER_SAMPLE, Mv};
use crate::noise_skip::NoiseMap;
use crate::params::PlannerParams;
use crate::partition::Block;
use crate::shape::{MAX_SHAPE_PARTS, PartitionShape, ShapeSet};
use crate::split_selector::{SelectorTerms, SplitEvidence};
use crate::trial_inputs::TrialInputs;

mod terms;
/// Largest block when the 8x8 cost spread is high (32x32).
const CAPPED_MAX_LOG2: u8 = 5;
// The planner's tunable thresholds and multipliers are `PlannerParams`
// (`params.rs`); the notes below explain their hand-tuned defaults.
//
// `lambda_scale` (default 2): the planner weighs bits and caps distortion
// with the backend's λ times this. With the mode-decision λ itself the
// planner split far more than SVT (low-light: 79% of the area in 32x32
// blocks against SVT's 78% in 64x64), spending coefficient bits on smaller
// transforms. Quick clips, 10 s IP, PSNR-YUV BD vs svtav1-m12 with ×2
// against ×1: AV1 −3.2 points overall (crowd −8, dashcam −7, low-light −4,
// static +3), HEVC −3.2 points; ×4 measured the same as ×2.
// `distortion_cap_per_lambda` (1/8): per-sample distortion cap as a
// fraction of λ (SVT `λ >> 10`). `split_rate_factor` (2): SVT counts the
// split symbol twice (`use_accurate_part_ctx = false`). `bias_*`: the
// parent-bias formula (‰). `high_8x8_cost_variance`: SVT
// `HIGH_8x8_DIST_VAR_TH`. `depth_removal_*`: SVT depth-removal thresholds
// and its `qp_scale_factor`.

/// Parent-bias additions (‰) for an increasing 8x8 cost spread.
const BIAS_SPREAD_STEPS: [(f32, f32); 3] = [(500.0, 25.0), (1000.0, 50.0), (2000.0, 75.0)];
/// SVT quantiser scale (0..63) the formulas above are written in.
const SVT_QP_MAX: f32 = 63.0;
/// Relative quantizer (0..1 over the codec's range) per octave of step near
/// the top of the range: H.264/HEVC 6/51 exactly; AV1 about 36/255 near
/// qindex 255, VVC 6/63. Continues the parent-bias formula past the largest
/// quantizer.
const QUANTIZER_PER_STEP_OCTAVE: f32 = 6.0 / 51.0;

/// The chosen partition of a node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Partition {
    /// Code the node as one block, with the residual statistics measured
    /// for it while planning (`None` for blocks the planner did not cost).
    Leaf(Option<LeafStats>),
    /// Split into four quadrants (raster order).
    Split(Box<[Partition; 4]>),
    /// Coded as the rectangular leaves of a shape, with their measured
    /// statistics (coding order; only the shape's part count are used).
    Shaped(PartitionShape, Box<[Option<LeafStats>; MAX_SHAPE_PARTS]>),
}

impl Partition {
    /// Whether any leaf in the plan belongs to a rectangular partition.
    pub(super) fn has_shape(&self) -> bool {
        match self {
            Self::Leaf(_) => false,
            Self::Shaped(..) => true,
            Self::Split(children) => children.iter().any(Self::has_shape),
        }
    }

    /// The log2 of the smallest leaf side of this partition of a node of
    /// side `1 << log2`.
    pub fn smallest_side_log2(&self, log2: u8) -> u8 {
        match self {
            Partition::Leaf(_) => log2,
            Partition::Split(children) => children
                .iter()
                .map(|child| child.smallest_side_log2(log2 - 1))
                .min()
                .unwrap_or(log2),
            Partition::Shaped(shape, _) => shape.log2_min_side(log2),
        }
    }
}

/// Residual statistics of a planned leaf at its whole-sample search vector
/// and at the zero vector, reused by mode decision instead of measured
/// again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LeafStats {
    /// The motion-search vector `search` was measured at: the block's
    /// [`search_vector`], or for a rectangle the best of its tiling
    /// squares' vectors ([`search_vectors`]).
    pub search_mv: Mv,
    pub search: Variance,
    pub zero: Variance,
}

/// Quadtree depths below the superblock [`NodeMargins`] holds (128 down
/// to 8).
const MARGIN_DEPTHS: usize = 5;
/// Nodes of a quadtree [`MARGIN_DEPTHS`] deep: `(4^depths - 1) / 3`.
const MARGIN_NODES: usize = ((1 << (2 * MARGIN_DEPTHS)) - 1) / 3;

/// How decisively the planner chose each node of one superblock's plan:
/// the cost of the alternative it rejected (the quad split of a planned
/// leaf, the leaf of a planned split) over the cost of its choice, at
/// least 1 (a planned leaf's split is often costed only until it lost, so
/// its margin is a lower bound). Nodes the planner did not weigh both ways
/// read 1 (no confidence). The RD partition search uses it as its gate
/// (`planner.rd_split_margin`; on key frames the key plan's,
/// `planner.key_rd_margin`): only nodes the planner nearly tied are coded
/// both ways.
#[derive(Debug, Clone)]
pub(crate) struct NodeMargins {
    sb_log2: u8,
    sb_x: usize,
    sb_y: usize,
    margins: [f32; MARGIN_NODES],
    /// The trial value network's inputs at each node the planner weighed
    /// both ways (`trial_inputs.rs`), where they are recorded
    /// ([`Planner::record_inputs`]).
    inputs: Option<Box<[Option<TrialInputs>; MARGIN_NODES]>>,
    /// The planner's compared leaf and split costs at each node it weighed
    /// both ways, recorded with the inputs (the label dump).
    costs: Option<Box<PlanCosts>>,
}

impl NodeMargins {
    /// No margins known, for superblock `sb`; `record_inputs` also keeps
    /// the trial value network's inputs.
    pub fn new(sb: &Block, record_inputs: bool) -> Self {
        Self {
            sb_log2: sb.log2_size(),
            sb_x: sb.x,
            sb_y: sb.y,
            margins: [1.0; MARGIN_NODES],
            inputs: record_inputs.then(|| Box::new([None; MARGIN_NODES])),
            costs: record_inputs.then(|| Box::new([None; MARGIN_NODES])),
        }
    }

    /// The slot of square `node` of the superblock, if deep enough to hold.
    fn index(&self, node: &Block) -> Option<usize> {
        let depth = usize::from(self.sb_log2.checked_sub(node.log2_size())?);
        if depth >= MARGIN_DEPTHS {
            return None;
        }
        let log2 = usize::from(node.log2_size());
        let (col, row) = ((node.x - self.sb_x) >> log2, (node.y - self.sb_y) >> log2);
        let first = ((1 << (2 * depth)) - 1) / 3;
        Some(first + (row << depth) + col)
    }

    /// Note how decisively `node` was decided: `rejected` against `chosen`.
    pub fn note(&mut self, node: &Block, chosen: f32, rejected: f32) {
        if let Some(i) = self.index(node) {
            self.margins[i] = (rejected / chosen.max(f32::MIN_POSITIVE)).max(1.0);
        }
    }

    /// The planner's margin at `node` (1 where unknown).
    pub fn get(&self, node: &Block) -> f32 {
        self.index(node).map_or(1.0, |i| self.margins[i])
    }

    /// Note the trial value network's inputs at `node`, from the planner's
    /// `evidence` there, after its margin ([`Self::note`]).
    pub fn note_inputs(&mut self, node: &Block, evidence: &SplitEvidence, planned_split: bool) {
        if let (Some(i), Some(inputs)) = (self.index(node), self.inputs.as_mut()) {
            inputs[i] = Some(TrialInputs::new(evidence, self.margins[i], planned_split));
        }
    }

    /// Note the planner's compared `leaf` and `split` costs at `node`, where
    /// they are recorded.
    pub fn note_costs(&mut self, node: &Block, leaf: f32, split: f32) {
        if let (Some(i), Some(costs)) = (self.index(node), self.costs.as_mut()) {
            costs[i] = Some((leaf, split));
        }
    }

    /// The planner's compared leaf and split costs at `node`, where recorded.
    pub fn costs(&self, node: &Block) -> Option<(f32, f32)> {
        self.costs.as_ref()?[self.index(node)?]
    }

    /// The trial value network's inputs at `node`, where the planner weighed
    /// it both ways and they were recorded.
    pub fn inputs(&self, node: &Block) -> Option<TrialInputs> {
        self.inputs.as_ref()?[self.index(node)?]
    }
}

/// The planner's compared (leaf, split) costs per margin node.
type PlanCosts = [Option<(f32, f32)>; MARGIN_NODES];

/// Everything the planner needs for one frame.
pub(crate) struct Planner<'a, B: CodecBackend> {
    pub dsp: &'a Dsp,
    pub backend: &'a B,
    pub source: &'a Source<'a>,
    pub reference: &'a Picture,
    pub motion: Option<&'a MotionAnalysis>,
    /// Static map (`None` on the first inter frame).
    pub pre: Option<&'a PreAnalysis>,
    /// Whether `motion` and `pre` measured the reconstruction the frame
    /// predicts from (`FrameInputs::on_reference`). Elsewhere (the frame's
    /// final primary slot is not the one its analysis searched) the
    /// search's vectors stay hints, but its SADs describe another
    /// prediction: the planner plans as without them
    /// ([`Self::residual_motion`]).
    pub on_reference: bool,
    /// The noise split (`planner.noise_split`): the noise map and the noise
    /// skip's test, `None` while either is off.
    pub noise: Option<NoiseTest<'a>>,
    /// Coded picture size.
    pub width: usize,
    pub height: usize,
    /// Tunable thresholds.
    pub params: &'a PlannerParams,
    /// Whether rectangular shapes may be planned (not under intra refresh).
    pub shapes: bool,
    /// The frame's [`FramePlan::lambda_scale`]: λ's growth past the codec's
    /// largest quantizer (1 within its range).
    ///
    /// [`FramePlan::lambda_scale`]: crate::backend::FramePlan::lambda_scale
    pub lambda_headroom: f32,
    /// The frame quantizer's sample step (the zero-out and split tests).
    pub step: f32,
    /// The squares a skip test settled before the plan
    /// (`settled_squares.rs`): coded as their skips, never measured.
    pub settled: &'a crate::settled_squares::SettledSquares,
    /// [`Self::leaf_bits`], computed on first use: the backend prices it
    /// from about thirty CDFs, which do not change while one superblock is
    /// planned, and every costed node needs it (re-pricing it per node was
    /// 1.7% of AV1 Faster's P-frame instructions).
    pub leaf_bits: OnceCell<f32>,
    /// The margins of the superblock being planned ([`Self::plan`]). Boxed:
    /// they are 2.7 KiB, and a frame that records none (every fast rung's
    /// inter frames) moved that much three times per superblock to clear,
    /// take and store an empty slot (0.56 % of AV1 veryfast's P-frame
    /// instructions, x86 callgrind 2026-11-25; streams identical).
    pub margins: RefCell<Option<Box<NodeMargins>>>,
    /// Whether the margins also record the trial value network's inputs
    /// (`trial_inputs.rs`): for the label dump and the value gate.
    pub record_inputs: bool,
    /// The split selector's tuned correction (`split_selector::selector_terms`).
    pub selector_terms: Option<SelectorTerms>,
}

/// The noise skip's test (`noise_skip.rs`) as the planner's noise split
/// applies it.
#[derive(Clone, Copy)]
pub(crate) struct NoiseTest<'a> {
    pub map: &'a NoiseMap,
    /// `decision.noise_skip`.
    pub scale: f32,
    /// `decision.noise_skip_chroma_ratio`.
    pub chroma_ratio: f32,
    /// The frame quantizer's sample step.
    pub step: f32,
}

/// Smallest node the noise split splits: its quarters are the noise skip's
/// smallest block (16x16).
const NOISE_SPLIT_MIN_LOG2: u8 = 5;

/// Residual statistics of a node already measured at up to two vectors
/// (its parent's search vector and the zero vector), from the parent's
/// quadrant measurements ([`Measurer::measure_quadrants`]).
#[derive(Debug, Clone, Copy)]
struct Known([Option<(Mv, Variance)>; 2]);

impl Known {
    const NONE: Self = Self([None; 2]);

    /// The statistics at `mv`, if known.
    fn get(&self, mv: Mv) -> Option<Variance> {
        self.0
            .iter()
            .flatten()
            .find(|(at, _)| *at == mv)
            .map(|&(_, stats)| stats)
    }
}

/// The statistics of a block from those of its quadrants.
fn sum_of(parts: [Variance; 4]) -> Variance {
    parts
        .iter()
        .fold(Variance { sse: 0, sum: 0 }, |total, part| Variance {
            sse: total.sse + part.sse,
            sum: total.sum + part.sum,
        })
}

/// Which square plan of a node won, for its rectangular shapes to compete
/// against ([`Planner::or_shape`]).
#[derive(Debug, Clone, Copy)]
enum Winner {
    /// The leaf, of this variance cost.
    Leaf(f32),
    /// The split.
    Split,
}

/// Per-superblock limits derived from the motion statistics.
#[derive(Debug, Clone, Copy)]
struct Limits {
    max_log2: u8,
    /// Smallest block allowed inside the frame (`inter_min_log2`, or 32 after
    /// depth removal).
    min_log2: u8,
    bias: f32,
}

/// Whether the motion search separates neighbouring `parts`: every
/// tiling-square vector of one differs from every one of the next by at
/// least `samples` whole samples in some component.
pub(crate) fn motion_separates(
    motion: Option<&MotionAnalysis>,
    parts: &[Block],
    samples: f32,
) -> bool {
    let vectors = |part: &Block| {
        let mut out = [Mv::ZERO; MAX_TILING_SQUARES];
        let count = search_vectors(motion, part, &mut out);
        (out, count)
    };
    let threshold = (samples * MV_UNITS_PER_SAMPLE as f32).round() as i32;
    parts.windows(2).any(|pair| {
        let ((a, a_count), (b, b_count)) = (vectors(&pair[0]), vectors(&pair[1]));
        a[..a_count].iter().all(|u| {
            b[..b_count].iter().all(|v| {
                let dx = (i32::from(u.x) - i32::from(v.x)).abs();
                let dy = (i32::from(u.y) - i32::from(v.y)).abs();
                dx.max(dy) >= threshold
            })
        })
    })
}

/// Whether two of `vectors` differ by at least `samples` whole samples in
/// some component.
fn any_pair_apart(vectors: &[Mv], samples: f32) -> bool {
    let threshold = (samples * MV_UNITS_PER_SAMPLE as f32).round() as i32;
    vectors.iter().enumerate().any(|(i, u)| {
        vectors[i + 1..].iter().any(|v| {
            let dx = (i32::from(u.x) - i32::from(v.x)).abs();
            let dy = (i32::from(u.y) - i32::from(v.y)).abs();
            dx.max(dy) >= threshold
        })
    })
}

impl<B: CodecBackend> Planner<'_, B> {
    /// Plan the superblock `sb`. Keep margins for a search that reads them
    /// and keep the full evidence for a label dump.
    pub fn plan(&self, sb: Block, record_margins: bool) -> Partition {
        *self.margins.borrow_mut() = (record_margins || self.record_inputs)
            .then(|| Box::new(NodeMargins::new(&sb, self.record_inputs)));
        let limits = self.limits(&sb);
        self.plan_node(sb, limits, Known::NONE).1
    }

    /// The margins of the superblock last planned.
    pub fn take_margins(&self) -> Option<Box<NodeMargins>> {
        self.margins.borrow_mut().take()
    }

    /// Note how decisively `node` was decided: `rejected` against `chosen`
    /// (`planned_split`: the split was chosen), and with `evidence` the
    /// trial value network's inputs there.
    fn note_margin(
        &self,
        node: &Block,
        (chosen, rejected): (f32, f32),
        planned_split: bool,
        evidence: Option<&SplitEvidence>,
    ) {
        if let Some(margins) = self.margins.borrow_mut().as_mut() {
            margins.note(node, chosen, rejected);
            let (leaf, split) = if planned_split {
                (rejected, chosen)
            } else {
                (chosen, rejected)
            };
            margins.note_costs(node, leaf, split);
            if let Some(evidence) = evidence {
                margins.note_inputs(node, evidence, planned_split);
            }
        }
    }

    /// Whether `node` is coded as its leaf, its biased `leaf` cost weighed
    /// against its `split` cost (the margin noted, with `recorded` evidence
    /// the trial inputs too), unless the flip guide overturns that.
    fn leaf_wins(
        &self,
        node: &Block,
        (leaf, split): (f32, f32),
        (guide, evidence, recorded): (
            Option<&FlipTree>,
            Option<&SplitEvidence>,
            Option<&SplitEvidence>,
        ),
    ) -> bool {
        let planned_leaf = leaf <= split;
        let decided = if planned_leaf {
            (leaf, split)
        } else {
            (split, leaf)
        };
        self.note_margin(node, decided, !planned_leaf, recorded);
        planned_leaf != self.guide_flips(guide, node, evidence, decided, !planned_leaf)
    }

    /// Whether the flip guide (`planner.flip_tree`) overturns the planner's
    /// choice at `node`, decided at `chosen` against `rejected` (the costs its
    /// margin is taken from; `planned_split`: the split was chosen). Nodes
    /// without the planner's evidence keep its choice.
    fn guide_flips(
        &self,
        guide: Option<&FlipTree>,
        node: &Block,
        evidence: Option<&SplitEvidence>,
        (chosen, rejected): (f32, f32),
        planned_split: bool,
    ) -> bool {
        let (Some(guide), Some(evidence)) = (guide, evidence) else {
            return false;
        };
        if !FlipDirection::of(self.params.flip_direction).allows(planned_split) {
            return false;
        }
        let sb_log2 = self.backend.superblock_log2();
        let sb_mask = !((1usize << sb_log2) - 1);
        let sb = Block::square(node.x & sb_mask, node.y & sb_mask, sb_log2);
        let margin = (rejected / chosen.max(f32::MIN_POSITIVE)).max(1.0);
        let inputs = TrialInputs::new(evidence, margin, planned_split);
        flip_guide::flips(guide, &inputs, (node, &sb), self.backend.lambda())
    }

    /// (cost, partition) of the cheapest way to code `node`.
    /// `known` holds statistics of `node` its parent already measured.
    #[allow(
        clippy::too_many_lines,
        reason = "one bottom-up decision: the leaf, the quadrants with the early exit, the flip guide"
    )]
    fn plan_node(&self, node: Block, limits: Limits, known: Known) -> (f32, Partition) {
        let inside = node.is_inside(self.width, self.height);
        let min_block = self.backend.min_block_log2();
        let can_split = node.log2_size() > min_block
            && (!inside
                || node.log2_size() > limits.min_log2
                || self.motion_opens_floor(&node, limits));
        let may_be_leaf = inside && node.log2_size() <= limits.max_log2;
        let lambda = self.backend.lambda() * self.params.lambda_scale;

        if inside && let Some(plan) = self.settled_plan(node, limits, can_split) {
            return plan;
        }
        // A static node is never split: splitting only spends partition and
        // mode bits on blocks whose residual quantises to zero anyway.
        let mut children_known = [Known::NONE; 4];
        let leaf = may_be_leaf.then(|| {
            let quadrants = can_split.then_some(&mut children_known);
            let (distortion, stats) = self.distortion_reusing(&node, known, quadrants);
            (
                distortion
                    + lambda * (self.backend.partition_bits(&node, false) + self.leaf_bits()),
                stats,
            )
        });
        if can_split && leaf.is_some() && self.noise_quarters_disagree(&node) {
            return self.split(node, limits, children_known);
        }
        let is_static = leaf.is_some() && self.pre.is_some_and(|pre| is_static::<B>(pre, &node));
        if is_static {
            return leaf.map_or((0.0, Partition::Leaf(None)), |(cost, stats)| {
                self.unless_zeroed_out(&node, can_split, (cost, Partition::Leaf(Some(stats))))
            });
        }
        if !can_split {
            return match leaf {
                Some((cost, stats)) => {
                    let leaf = (cost, Partition::Leaf(Some(stats)));
                    self.or_shape(&node, limits, Winner::Leaf(cost), leaf)
                }
                None => (0.0, Partition::Leaf(None)),
            };
        }
        let leaf_cost = leaf.map(|(cost, _)| cost);
        let selects = self.params.split_selector >= 0.5;
        let guide = flip_guide::tree(self.params.flip_tree);
        let evidence = match &leaf {
            Some((_, stats)) if selects || self.record_inputs || guide.is_some() => {
                Some(self.split_evidence(&node, stats, &children_known))
            }
            _ => None,
        };
        let limits = match &evidence {
            Some(evidence) if selects => Limits {
                bias: limits.bias
                    * evidence.bias_factor(
                        self.params.split_selector_scale,
                        self.selector_terms.as_ref(),
                    ),
                ..limits
            },
            _ => limits,
        };
        let recorded = evidence.as_ref().filter(|_| self.record_inputs);
        let mut split_cost =
            lambda * self.params.split_rate_factor * self.backend.partition_bits(&node, true);
        let mut children = std::array::from_fn(|_| Partition::Leaf(None));
        // The flip guide overturned the early exit's leaf: plan every quadrant.
        let mut forced_split = false;
        for (i, child) in node.quadrants().into_iter().enumerate() {
            // All remaining distortion/rate costs are nonnegative. Preserve
            // the full search's tie rule while avoiding children that cannot
            // improve its decision (SVT's depth early exit).
            // Isolated legal-rate P probes: HEVC −1.1%, AV1 −1.2%, with
            // byte-identical streams and therefore zero BD-rate change.
            if let Some(cost) = leaf_cost
                && !forced_split
                && limits.bias * cost <= 1000.0 * split_cost
            {
                if self.guide_flips(
                    guide,
                    &node,
                    evidence.as_ref(),
                    (limits.bias * cost, 1000.0 * split_cost),
                    false,
                ) {
                    forced_split = true;
                } else {
                    self.note_margin(
                        &node,
                        (limits.bias * cost, 1000.0 * split_cost),
                        false,
                        recorded,
                    );
                    let best = (cost, Partition::Leaf(leaf.map(|(_, stats)| stats)));
                    let best = self.unless_zeroed_out(&node, can_split, best);
                    return self.or_shape(&node, limits, Winner::Leaf(cost), best);
                }
            }
            if child.x >= self.width || child.y >= self.height {
                // Outside the frame: no syntax, no cost.
                continue;
            }
            let (cost, plan) = self.plan_node(child, limits, children_known[i]);
            split_cost += cost;
            children[i] = plan;
        }
        if forced_split {
            return (split_cost, Partition::Split(Box::new(children)));
        }
        let leaf_wins = leaf_cost.is_some_and(|cost| {
            self.leaf_wins(
                &node,
                (limits.bias * cost, 1000.0 * split_cost),
                (guide, evidence.as_ref(), recorded),
            )
        });
        match leaf_cost {
            Some(cost) if leaf_wins => {
                let best = (cost, Partition::Leaf(leaf.map(|(_, stats)| stats)));
                let best = self.unless_zeroed_out(&node, can_split, best);
                self.or_shape(&node, limits, Winner::Leaf(cost), best)
            }
            Some(_) => self.or_shape(
                &node,
                limits,
                Winner::Split,
                (split_cost, Partition::Split(Box::new(children))),
            ),
            None => (split_cost, Partition::Split(Box::new(children))),
        }
    }

    /// Whether `node`, at the frame's inter floor, may be split once more:
    /// two of its quadrants' motion-search vectors differ by at least
    /// `planner.inter_floor_motion_gate` whole samples (module docs,
    /// "Motion-gated floor"). Never below a floor that depth removal raised.
    fn motion_opens_floor(&self, node: &Block, limits: Limits) -> bool {
        let gate = self.params.inter_floor_motion_gate;
        let floor = self.params.inter_min_log2.round() as u8;
        if gate <= 0.0 || node.log2_size() != floor || limits.min_log2 != floor {
            return false;
        }
        let quadrants = node.quadrants();
        let vectors = quadrants.map(|quadrant| search_vector::<B>(self.motion, &quadrant));
        any_pair_apart(&vectors, gate) && self.quadrants_predicted_apart(node)
    }

    /// Whether `node`'s quadrants, each at its own motion-search vector,
    /// have a summed SAD of at most `planner.inter_floor_sad_ratio` of the
    /// block's SAD at its one vector (the aggregated field's `split_sad()`
    /// against `whole_sad()`).
    fn quadrants_predicted_apart(&self, node: &Block) -> bool {
        let ratio = self.params.inter_floor_sad_ratio;
        if ratio >= 1.0 {
            return true;
        }
        let log2 = node.log2_size();
        let (col, row) = ((node.x >> log2) as isize, (node.y >> log2) as isize);
        // Residual: the search's match SADs at the node's size.
        self.residual_motion()
            .and_then(|(motion, pre)| motion.residual_with(pre).aggregated_block(log2, col, row))
            .is_some_and(|b| b.split_sad().luma() as f32 <= ratio * b.whole_sad().luma() as f32)
    }

    /// The noise split: whether `node` is a still node (every cell trusted
    /// by the noise map) that fails the noise skip's test while some of its
    /// quarters pass it. As one leaf it would be coded whole, quarters that
    /// are within the camera's noise included; split, those quarters skip.
    ///
    /// What it skips: large leaves on noisy still content, which the noise
    /// skip rejects for one changing 8x8 cell (a still webcam at 1 Mbps:
    /// 45% of AV1's area failed, 77% of it in 64x64 leaves, and the 16x16
    /// quarters of a third of that would pass). Why safe: it only adds
    /// partition bits on still nodes where at least one quarter then codes
    /// nothing; nodes that pass whole or fail in every quarter are planned
    /// as before.
    fn noise_quarters_disagree(&self, node: &Block) -> bool {
        let Some(noise) = self.noise else {
            return false;
        };
        let pictures = (self.source, self.reference);
        let passes = |block: &Block| {
            noise.map.explains(
                self.dsp,
                block,
                pictures,
                noise.scale,
                noise.chroma_ratio,
                noise.step,
            )
        };
        node.log2_size() >= NOISE_SPLIT_MIN_LOG2
            && node.is_inside(self.width, self.height)
            && noise.map.trusts(node)
            && !passes(node)
            && node.quadrants().iter().any(passes)
    }

    /// The plan of `node` (inside the picture) where a skip test settled
    /// it or a quadrant of it (`settled_squares.rs`), or `None` to plan it
    /// as usual. A settled node is a leaf with nothing measured, as large
    /// as the codec codes (a skip leaf costs no trial, and the largest is
    /// the cheapest to signal); a node holding a settled quadrant is split
    /// with no leaf trial of its own, exposing that quadrant, and the rest
    /// is planned as usual. The shape of the static fast path's hook
    /// (work/fastpath-codecs 1264ca8af), read from the one map every
    /// producer fills.
    ///
    /// Speed heuristic. What it skips: the leaf trial (distortion, cost)
    /// of a settled node and of a node holding one. Why it is safe: the
    /// settled square is coded as its skip whatever the plan says; only
    /// the plan's cost is not measured there.
    fn settled_plan(
        &self,
        node: Block,
        limits: Limits,
        can_split: bool,
    ) -> Option<(f32, Partition)> {
        if self.settled.settled(&node).is_some() {
            // Larger than the codec's largest leaf: its quadrants are settled too.
            return Some(if node.log2_size() <= self.backend.max_leaf_log2() {
                (0.0, Partition::Leaf(None))
            } else {
                self.split(node, limits, [Known::NONE; 4])
            });
        }
        (can_split && self.settled.any_settled_quadrant(&node))
            .then(|| self.split(node, limits, [Known::NONE; 4]))
    }

    /// (cost, plan) of `node` split into its four quarters, each planned
    /// on its own.
    fn split(&self, node: Block, limits: Limits, known: [Known; 4]) -> (f32, Partition) {
        let lambda = self.backend.lambda() * self.params.lambda_scale;
        let mut cost =
            lambda * self.params.split_rate_factor * self.backend.partition_bits(&node, true);
        let mut children = std::array::from_fn(|_| Partition::Leaf(None));
        for (i, child) in node.quadrants().into_iter().enumerate() {
            let (child_cost, plan) = self.plan_node(child, limits, known[i]);
            cost += child_cost;
            children[i] = plan;
        }
        (cost, Partition::Split(Box::new(children)))
    }

    /// The planner's evidence at `node` for the split selector's factor on
    /// the parent bias (`split_selector.rs`) and the trial value network's
    /// inputs (`trial_inputs.rs`), from its leaf statistics `stats` and what
    /// its measurement told its quadrants (`quadrants`). Where the node's
    /// statistics came from its parent the quadrants are unknown and the
    /// selector goes without them: measuring them cost +0.3..0.5 % ARM cycles
    /// on HEVC / VP9 for the same fixed-QP J (docs/handoff/planner-selector.md).
    fn split_evidence(
        &self,
        node: &Block,
        stats: &LeafStats,
        quadrants: &[Known; 4],
    ) -> SplitEvidence {
        let log2 = node.log2_size();
        let quadrants = match quadrants.map(|known| known.get(stats.search_mv)) {
            [Some(a), Some(b), Some(c), Some(d)] => Some([a, b, c, d]),
            _ => None,
        };
        let vector_distance = node
            .quadrants()
            .iter()
            .map(|quadrant| {
                let v = search_vector::<B>(self.motion, quadrant);
                (i32::from(v.x) - i32::from(stats.search_mv.x)).unsigned_abs()
                    + (i32::from(v.y) - i32::from(stats.search_mv.y)).unsigned_abs()
            })
            .sum();
        // Residual: the search's whole and split match SADs of the node.
        let search_sads = self.residual_motion().and_then(|(motion, pre)| {
            let (col, row) = ((node.x >> log2) as isize, (node.y >> log2) as isize);
            let block = motion.residual_with(pre).aggregated_block(log2, col, row)?;
            Some((block.whole_sad().luma(), block.split_sad().luma()))
        });
        SplitEvidence {
            log2,
            lambda: self.backend.lambda(),
            leaf: stats.search,
            quadrants,
            vector_distance,
            search_sads,
        }
    }

    /// `best`, the square plan of leaf-capable `node` that `winner` chose,
    /// or the cheapest rectangular shape of the node that beats it (module
    /// docs, "Rectangular shapes").
    fn or_shape(
        &self,
        node: &Block,
        limits: Limits,
        winner: Winner,
        best: (f32, Partition),
    ) -> (f32, Partition) {
        if !B::RECTANGULAR_LEAVES.provided() || !self.shapes {
            return best;
        }
        let shapes = self.backend.partition_shapes(node);
        if shapes.is_empty() || node.log2_size() < limits.min_log2 {
            return best;
        }
        // A shape competes like a split: against the leaf with the parent
        // bias, or against the split's own cost. A leaf that won stays the
        // rival when it is planned as its quadrants (`unless_zeroed_out`,
        // whose plan keeps the leaf's cost, unbiased).
        let mut bound = match winner {
            Winner::Leaf(_) if self.params.rect_against_leaf < 0.5 => return best,
            Winner::Leaf(leaf_cost) => limits.bias * leaf_cost / 1000.0,
            Winner::Split => best.0,
        };
        let lambda = self.backend.lambda() * self.params.lambda_scale;
        let bias = self.params.rect_bias / 1000.0;
        let mut chosen = None;
        for shape in self.worth_measuring(node, shapes) {
            let parts = shape.parts(node);
            let parts = &parts[..shape.part_count()];
            let mut cost = lambda
                * (self.backend.shape_bits(node, shape) + parts.len() as f32 * self.leaf_bits());
            let mut stats = [None; MAX_SHAPE_PARTS];
            for (slot, part) in stats.iter_mut().zip(parts) {
                if bias * cost >= bound {
                    break;
                }
                let (distortion, part_stats) = self.distortion(part);
                cost += distortion;
                *slot = Some(part_stats);
            }
            if bias * cost < bound {
                bound = bias * cost;
                chosen = Some((cost, Partition::Shaped(shape, Box::new(stats))));
            }
        }
        match chosen {
            Some(shaped)
                if self.params.rect_rd < 0.5
                    || self.coded_cost_confirms(node, &best.1, &shaped.1) =>
            {
                shaped
            }
            _ => best,
        }
    }

    /// The shapes of `shapes` worth measuring at `node`: leaves no smaller
    /// than `planner.rect_min_log2` that the motion search separates
    /// (`planner.rect_motion_gate`).
    fn worth_measuring(
        &self,
        node: &Block,
        shapes: ShapeSet,
    ) -> impl Iterator<Item = PartitionShape> + use<'_, B> {
        let min_side = (self.params.rect_min_log2.round() as u8).max(self.backend.min_block_log2());
        let gate = self.params.rect_motion_gate;
        let node = *node;
        shapes.iter().filter(move |shape| {
            let parts = shape.parts(&node);
            shape.log2_min_side(node.log2_size()) >= min_side
                && (gate <= 0.0
                    || motion_separates(self.motion, &parts[..shape.part_count()], gate))
        })
    }

    /// The leaf plan `leaf` of `node`, or four leaves when `node` is
    /// larger than the backend's largest full-spectrum transform
    /// ([`CodecBackend::full_spectrum_log2`]) and the backend's coded cost
    /// ([`CodecBackend::inter_leaf_cost`]) prefers them, or has none (module
    /// docs, "Zero-out"). The plan keeps the leaf's variance cost: the parent
    /// compares variance costs.
    fn unless_zeroed_out(
        &self,
        node: &Block,
        can_split: bool,
        leaf: (f32, Partition),
    ) -> (f32, Partition) {
        if !can_split || node.log2_size() <= self.backend.full_spectrum_log2() {
            return leaf;
        }
        let Partition::Leaf(Some(stats)) = &leaf.1 else {
            return leaf;
        };
        // Speed gate (`planner.zero_out_gate`): residual this far below the
        // step leaves the four leaves' fine detail quantised away too.
        let area = leaf_area::<B>(node) as f32;
        if (n_variance::<B>(stats.search, node) as f32)
            < area * (self.params.zero_out_gate * self.step).powi(2)
        {
            return leaf;
        }
        let lambda = self.backend.lambda();
        let Some(leaf_cost) = self.coded_cost(node, stats) else {
            return (leaf.0, self.full_spectrum_quadrants(node));
        };
        let leaf_cost = leaf_cost + lambda * self.backend.partition_bits(node, false);
        let mut split_cost = lambda * self.backend.partition_bits(node, true);
        let mut children = std::array::from_fn(|_| Partition::Leaf(None));
        for (slot, child) in children.iter_mut().zip(node.quadrants()) {
            // Coded costs are nonnegative: the split cannot win any more.
            if split_cost >= leaf_cost {
                return leaf;
            }
            let (_, child_stats) = self.distortion(&child);
            let Some(cost) = self.coded_cost(&child, &child_stats) else {
                return leaf;
            };
            split_cost += cost + lambda * self.backend.partition_bits(&child, false);
            *slot = Partition::Leaf(Some(child_stats));
        }
        if split_cost < leaf_cost {
            (leaf.0, Partition::Split(Box::new(children)))
        } else {
            leaf
        }
    }

    /// Four leaves of `node`, for a backend without a coded cost to weigh
    /// a zeroed-out leaf against them: its residual is not far below the
    /// step (`planner.zero_out_gate`), so the detail above the transform's
    /// coded frequencies would stay uncoded at any quantizer. AV1 after a
    /// starved key (`static_recovery.rs`, 128x64, the refinement at step
    /// 5.25): its static 64x64 leaf left every cell at mean squared error
    /// 33-43 (32.7 dB, and the reuse term then held it), four 32x32 leaves
    /// 2.1-2.9 (44.7 dB).
    fn full_spectrum_quadrants(&self, node: &Block) -> Partition {
        let children = node
            .quadrants()
            .map(|child| Partition::Leaf(Some(self.distortion(&child).1)));
        Partition::Split(Box::new(children))
    }

    /// Whether the backend's rate-distortion cost (`planner.rect_rd`,
    /// [`CodecBackend::inter_leaf_cost`]) confirms the variance model's
    /// choice of `shaped` over the `square` plan of `node`: the shape's
    /// leaves and symbols cost less than the square leaf, or than a quad
    /// split into four leaves (a deeper split is kept). The variance model
    /// proposes, the coded cost decides: it prices a few nodes, and
    /// rejects shapes that save prediction variance the transform would
    /// have coded cheaply anyway. True where the backend has no estimate.
    fn coded_cost_confirms(&self, node: &Block, square: &Partition, shaped: &Partition) -> bool {
        let lambda = self.backend.lambda();
        let leaf = |block: &Block, stats: &LeafStats| {
            self.coded_cost(block, stats)
                .map(|cost| cost + lambda * self.backend.partition_bits(block, false))
        };
        let square_cost = match square {
            Partition::Leaf(Some(stats)) => leaf(node, stats),
            Partition::Split(children) => node.quadrants().iter().zip(children.iter()).try_fold(
                lambda * self.backend.partition_bits(node, true),
                |sum, (child, plan)| match plan {
                    Partition::Leaf(Some(stats)) => leaf(child, stats).map(|cost| sum + cost),
                    _ => None,
                },
            ),
            _ => return false,
        };
        let Partition::Shaped(shape, stats) = shaped else {
            unreachable!("the variance model proposes a shape");
        };
        let shape_cost = shape
            .parts(node)
            .iter()
            .zip(stats.iter())
            .take(shape.part_count())
            .try_fold(
                lambda * self.backend.shape_bits(node, *shape),
                |sum, (part, stats)| {
                    let stats = stats
                        .as_ref()
                        .expect("a proposed shape measured every leaf");
                    self.coded_cost(part, stats).map(|cost| sum + cost)
                },
            );
        // No estimate at all: the variance model decides.
        let Some(shape_cost) = shape_cost else {
            return true;
        };
        square_cost.is_some_and(|square| shape_cost < square)
    }

    /// The backend's rate-distortion cost of leaf `block`
    /// ([`CodecBackend::inter_leaf_cost`]) at its planned search vector
    /// refined to sub-sample precision ([`refined_vector`]): whole-sample
    /// vectors overstate what a second vector gains, since mode decision
    /// refines the square leaf's vector too (pan: a 64x64 leaf
    /// whose motion is fractional splits into halves at neighbouring whole
    /// samples).
    fn coded_cost(&self, block: &Block, stats: &LeafStats) -> Option<f32> {
        let measurer = Measurer::new::<B>(self.dsp, self.source, self.reference, block);
        let mv = refined_vector::<B>(&measurer, block, (stats.search_mv, stats.search));
        self.backend
            .inter_leaf_cost(self.source, self.reference, block, mv)
    }

    /// Mode and vector bits charged to every leaf: `planner.leaf_bits` when
    /// set, else the backend's estimate (`planner.leaf_bits_estimate` 1),
    /// else none. Without them the leaf cost is
    /// distortion plus partition bits only, and codecs whose partition
    /// symbols are dear next to split neighbours (VP9, AV1) split where one
    /// block would pay: VP9 `pan_bdd_00cef86b` at 250 kbps coded 2% of its
    /// area in 64x64 blocks against HEVC's 28%, and 2 bits per leaf gained
    /// +0.72 dB P-frame PSNR-Y there (crowd at 800 kbps +0.15 dB). VP9's
    /// estimate (`planner_leaf_bits`): `J_real` TRAIN proxy-6 -4.4% (full
    /// -3.4%, low -5.4%; bodycam -10.9%, pan -2.9%), no guards, +0.5%
    /// instructions; long-GOP (one key, 300 frames, crowd and pan at 400
    /// kbps) without drift.
    fn leaf_bits(&self) -> f32 {
        *self.leaf_bits.get_or_init(|| {
            if self.params.leaf_bits > 0.0 {
                self.params.leaf_bits
            } else if self.params.leaf_bits_estimate >= 0.5 {
                self.backend.planner_leaf_bits()
            } else {
                0.0
            }
        })
    }

    /// Capped prediction variance of `node` at its best whole-sample vector,
    /// and the residual statistics it was computed from.
    fn distortion(&self, node: &Block) -> (f32, LeafStats) {
        self.distortion_reusing(node, Known::NONE, None)
    }

    /// [`Self::distortion`], taking the statistics in `known` instead of
    /// measuring them again, and with `quadrants` filling in what a square
    /// node's measurements tell each of its quadrants (the planner may
    /// visit them next). Exact: residual sums add up over the quadrants.
    fn distortion_reusing(
        &self,
        node: &Block,
        known: Known,
        quadrants: Option<&mut [Known; 4]>,
    ) -> (f32, LeafStats) {
        let area = leaf_area::<B>(node) as f32;
        let cap = self.backend.lambda()
            * self.params.lambda_scale
            * self.params.distortion_cap_per_lambda
            * area;
        // One measurer for both vectors: its setup costs about as much as
        // a small block's measurement. Set up on first use: a node whose
        // parent's quadrant measurements cover both vectors (`known`) never
        // measures (AV1 veryfast P frames -0.1 % instructions, x86
        // callgrind 2026-11-25; streams identical).
        let measurer =
            LazyCell::new(|| Measurer::new::<B>(self.dsp, self.source, self.reference, node));
        let square = is_square_leaf::<B>(node) && node.is_square();
        let mut quadrants = quadrants.filter(|_| square);
        // Known statistics, else the block's own measurement, split over
        // its quadrants for them when it can be.
        let mut measure = |mv: Mv, slot: usize| {
            if let Some(stats) = known.get(mv) {
                return stats;
            }
            if let Some(children) = quadrants.as_deref_mut()
                && let Some(parts) = measurer.measure_quadrants(mv)
            {
                for (child, part) in children.iter_mut().zip(parts) {
                    child.0[slot] = Some((mv, part));
                }
                return sum_of(parts);
            }
            measurer.measure(mv)
        };
        let (search_mv, search) = if is_square_leaf::<B>(node) {
            let mv = search_vector::<B>(self.motion, node);
            (mv, measure(mv, 0))
        } else {
            self.best_search_vector(&measurer, node)
        };
        // A zero search vector (static content) is already measured.
        let zero = if search_mv == Mv::ZERO {
            search
        } else {
            measure(Mv::ZERO, 1)
        };
        let stats = LeafStats {
            search_mv,
            search,
            zero,
        };
        // The mean residual is not free: coding it costs about `dc_bits`,
        // and below that it stays as error (module docs, "Rate awareness").
        let mean_cost = self.backend.lambda() * self.params.lambda_scale * self.params.dc_bits;
        let distortion = [stats.search, stats.zero]
            .iter()
            .map(|&s| {
                let variance = n_variance::<B>(s, node);
                let mean_energy = u64::from(s.sse) - variance;
                variance as f32 + (mean_energy as f32).min(mean_cost)
            })
            .fold(f32::MAX, f32::min)
            .min(cap);
        (distortion, stats)
    }

    /// The best of rectangular `node`'s tiling-square search vectors
    /// ([`search_vectors`]) by residual variance, with its statistics.
    fn best_search_vector(&self, measurer: &Measurer<'_>, node: &Block) -> (Mv, Variance) {
        let mut vectors = [Mv::ZERO; MAX_TILING_SQUARES];
        let count = search_vectors(self.motion, node, &mut vectors);
        vectors[..count]
            .iter()
            .map(|&mv| (mv, measurer.measure(mv)))
            .min_by_key(|&(_, stats)| n_variance::<B>(stats, node))
            .expect("a block has a tiling square")
    }

    /// The planned quantizer: (SVT's 0..63 scale of the coded quantizer,
    /// the relative quantizer continued past the largest, λ's headroom).
    fn plan_quantizer(&self) -> (f32, f32, f32) {
        let coded_q = self.backend.relative_quantizer();
        // Past the largest quantizer: the planned quantizer, continued by
        // the step octaves λ grew by (λ ∝ step²).
        let headroom = self.lambda_headroom.max(1.0);
        let q = coded_q + QUANTIZER_PER_STEP_OCTAVE * 0.5 * headroom.log2();
        (coded_q * SVT_QP_MAX, q, headroom)
    }

    /// The motion search and pre-analysis, where their SADs measured the
    /// reconstruction the frame predicts from ([`Self::on_reference`]).
    fn residual_motion(&self) -> Option<(&MotionAnalysis, &PreAnalysis)> {
        self.motion.zip(self.pre).filter(|_| self.on_reference)
    }

    /// Superblock `sb`'s motion-search statistics, where they measured the
    /// reconstruction the frame predicts from ([`Self::on_reference`]).
    fn superblock_stats(&self, sb: &Block) -> Option<SbStats> {
        let s = sb.size();
        let (motion, _) = self.residual_motion()?;
        // Residual: the superblock's search statistics.
        motion
            .residual()
            .superblocks()?
            .try_get((sb.x / s) as isize, (sb.y / s) as isize)
            .copied()
    }

    /// The inputs of superblock `sb`'s limits besides the parameters: the
    /// relative planned quantizer and the 8x8 search-cost spread.
    fn limit_inputs(&self, sb: &Block) -> (f32, f32) {
        let spread = self
            .superblock_stats(sb)
            .map_or(0.0, |s| s.cost_variance_8x8);
        (self.plan_quantizer().1, spread)
    }

    fn limits(&self, sb: &Block) -> Limits {
        let (qp, q, headroom) = self.plan_quantizer();
        let stats = self.superblock_stats(sb);
        let spread = stats.map_or(0.0, |s| s.cost_variance_8x8);

        let max_log2 = if spread > self.params.high_8x8_cost_variance * qp_weight(qp) * headroom {
            CAPPED_MAX_LOG2
        } else {
            sb.log2_size()
        };

        let floor = self.params.inter_min_log2.round() as u8;
        // Depth removal pays at coarse quantizers, where small blocks rarely
        // repay their bits. At fine quantizers it keeps fine texture in
        // 32x32 blocks: off everywhere, TreesAndGrass 1080p gained 8.9%
        // luma BD at fixed QP, yet J_real TRAIN lost 0.4% at low rates.
        let removable = q >= self.params.depth_removal_min_quantizer;
        let min_log2 = match stats {
            Some(s)
                if removable
                    && remove_below_32(
                        s.me_dist().map(ResidualSad::luma),
                        spread,
                        qp,
                        self.params,
                    ) =>
            {
                CAPPED_MAX_LOG2.max(floor)
            }
            _ => floor,
        };

        let mut bias = self.params.bias_base - self.params.bias_q_slope * q;
        for (threshold, add) in BIAS_SPREAD_STEPS.iter().rev() {
            if spread > *threshold {
                bias += add;
                break;
            }
        }
        let max_log2 = max_log2.min(self.backend.max_leaf_log2());
        Limits {
            max_log2,
            min_log2: min_log2.min(max_log2),
            bias: bias.clamp(self.params.bias_min, self.params.bias_max),
        }
    }
}

impl<B: CodecBackend> Planner<'_, B> {
    /// Depth removal's margin for superblock `sb` ([`removal_margin`]),
    /// where removal was tested and did not fire: `None` elsewhere (removal
    /// off, below its quantizer, or the frame's smallest block already 32x32).
    pub fn depth_removal_margin(&self, sb: &Block) -> Option<f32> {
        let (qp, q, _) = self.plan_quantizer();
        let floor = self.params.inter_min_log2.round() as u8;
        if q < self.params.depth_removal_min_quantizer || floor >= CAPPED_MAX_LOG2 {
            return None;
        }
        let stats = self.superblock_stats(sb)?;
        removal_margin(
            stats.me_dist().map(ResidualSad::luma),
            stats.cost_variance_8x8,
            qp,
            self.params,
        )
        .filter(|&margin| margin >= 1.0)
    }
}

/// SVT's quantiser weighting of thresholds
/// (`svt_aom_get_qp_based_th_scaling_factors`).
fn qp_weight(qp: f32) -> f32 {
    if qp < 46.0 {
        qp.max(10.0) / SVT_QP_MAX
    } else {
        1.05 - (-(qp - 35.0) / 10.0).exp()
    }
}

/// SVT depth removal: drop the sizes below 32x32 when splitting 32x32 into
/// 16x16, and 16x16 into 8x8, would each improve the summed motion-search
/// cost of the superblock by less than the scaled thresholds.
/// `me_dist` is [8x8, 16x16, 32x32, 64x64].
fn remove_below_32(me_dist: [u32; 4], spread: f32, qp: f32, params: &PlannerParams) -> bool {
    removal_terms(me_dist, spread, qp, params).is_some_and(|t| {
        t.improve_32 < params.depth_removal_th_32_16 * t.scale
            && t.improve_16 < params.depth_removal_th_16_8 * t.scale
    })
}

/// How far a superblock that keeps its small blocks is from removal
/// (`threshold_control.rs`): the larger of its two improvements over
/// their scaled thresholds (at least 1 where removal did not fire), `None`
/// where removal is not tested or a threshold is 0.
fn removal_margin(me_dist: [u32; 4], spread: f32, qp: f32, params: &PlannerParams) -> Option<f32> {
    let (th_32, th_16) = (params.depth_removal_th_32_16, params.depth_removal_th_16_8);
    if th_32 <= 0.0 || th_16 <= 0.0 {
        return None;
    }
    removal_terms(me_dist, spread, qp, params)
        .map(|t| (t.improve_32 / (th_32 * t.scale)).max(t.improve_16 / (th_16 * t.scale)))
}

/// The two relative improvements (‰) depth removal compares, and its
/// threshold scale; `None` where the spread band never removes.
struct RemovalTerms {
    improve_32: f32,
    improve_16: f32,
    scale: f32,
}

fn removal_terms(
    me_dist: [u32; 4],
    spread: f32,
    qp: f32,
    params: &PlannerParams,
) -> Option<RemovalTerms> {
    let headroom = (SVT_QP_MAX - qp - 10.0).max(1.0);
    let band = spread / headroom;
    let band_factor = if band < 25_000.0 {
        4.0
    } else if band < 50_000.0 {
        2.0
    } else {
        return None;
    };
    let scale =
        band_factor * ((headroom as u32 >> 4).max(1) as f32) * params.depth_removal_qp_scale;
    let improvement = |coarse: u32, fine: u32| -> f32 {
        if fine == 0 {
            0.0
        } else {
            (coarse.saturating_sub(fine)) as f32 * 1000.0 / fine as f32
        }
    };
    let [c8, c16, c32, _] = me_dist;
    Some(RemovalTerms {
        improve_32: improvement(c32, c16),
        improve_16: improvement(c16, c8),
        scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BlockDecision, FramePlan};
    use crate::shape::ShapeSet;
    use nc_common::PlaneIndex;

    /// A backend with one bit per partition symbol that declares binary
    /// shapes when `shapes` is set; with `rect_coded_cost`, its
    /// `inter_leaf_cost` prices rectangles at that and squares at nothing.
    struct ShapeBackend {
        shapes: bool,
        rect_coded_cost: Option<f32>,
    }
    impl CodecBackend for ShapeBackend {
        const CONTEXT_CHAIN: bool = false;
        // A stub: no container.
        fn spatial_unit_overhead_bytes(&self, _: &[usize], _: Option<u8>) -> usize {
            0
        }

        type LeafChoices = ();

        crate::test_backend::inert_hooks!(
            families,
            filters,
            stream,
            frame,
            layout,
            static_skips,
            ranking,
            final_stage
        );

        const RECTANGULAR_LEAVES: crate::Support = crate::Support::Provided;
        fn new(_: &crate::config::EncoderConfig) -> Result<Self, crate::config::ConfigError> {
            Ok(Self {
                shapes: true,
                rect_coded_cost: None,
            })
        }
        fn superblock_log2(&self) -> u8 {
            5
        }
        fn min_block_log2(&self) -> u8 {
            3
        }
        fn lambda(&self) -> f32 {
            1.0
        }
        fn partition_bits(&self, _: &Block, _: bool) -> f32 {
            1.0
        }
        fn partition_shapes(&self, _: &Block) -> ShapeSet {
            if self.shapes {
                ShapeSet::of(&[PartitionShape::Horizontal, PartitionShape::Vertical])
            } else {
                ShapeSet::EMPTY
            }
        }
        fn shape_bits(&self, _: &Block, _: PartitionShape) -> f32 {
            1.0
        }
        fn inter_leaf_cost(
            &self,
            _: &nc_common::Source<'_>,
            _: &Picture,
            block: &Block,
            _: Mv,
        ) -> Option<f32> {
            self.rect_coded_cost
                .map(|cost| if block.is_square() { 0.0 } else { cost })
        }
        fn begin_frame(&mut self, _: &FramePlan) {}
        fn begin_superblock(&mut self, _: usize, _: usize) {}
        fn write_partition(&mut self, _: &Block, _: bool) {}
        fn encode_block(
            &mut self,
            _: &Block,
            _: &BlockDecision,
            _: &nc_common::Source<'_>,
            _: Option<&Picture>,
            _: &mut Picture,
        ) {
        }

        fn coded_bits(&mut self) -> Option<f64> {
            None
        }

        fn kept_leaf(&self, _: &Block) -> crate::backend::KeptLeaf {
            crate::backend::KeptLeaf::default()
        }
        fn end_frame(&mut self) -> Vec<u8> {
            Vec::new()
        }
    }

    fn picture_with(f: impl Fn(usize, usize) -> u8) -> Picture {
        let mut p = Picture::new(32, 32, 0).unwrap();
        let mut y = p.plane_mut(PlaneIndex::Y).view_mut();
        for r in 0..32 {
            for (c, v) in y.row_mut(r).iter_mut().enumerate() {
                *v = f(r, c);
            }
        }
        p
    }

    /// The plan of a 32x32 block whose residual against the reference is
    /// +40 in its top half and -40 in its bottom half.
    fn plan_of_two_halves(shapes: bool, rect_coded_cost: Option<f32>) -> Partition {
        let params = PlannerParams {
            rect_motion_gate: 0.0,
            inter_min_log2: 3.0,
            rect_rd: if rect_coded_cost.is_some() { 1.0 } else { 0.0 },
            ..PlannerParams::default()
        };
        with_two_halves(shapes, rect_coded_cost, &params, |planner| {
            planner.plan(Block::square(0, 0, 5), false)
        })
    }

    /// `run` on a planner of the 32x32 picture of [`plan_of_two_halves`].
    fn with_two_halves<T>(
        shapes: bool,
        rect_coded_cost: Option<f32>,
        params: &PlannerParams,
        run: impl FnOnce(&Planner<'_, ShapeBackend>) -> T,
    ) -> T {
        let source = picture_with(|r, c| (100 + (r * 3 + c * 5) % 17) as u8);
        let reference = picture_with(|r, c| {
            let s = 100 + (r * 3 + c * 5) % 17;
            (if r < 16 { s - 40 } else { s + 40 }) as u8
        });
        let planner = Planner {
            dsp: &Dsp::new(),
            backend: &ShapeBackend {
                shapes,
                rect_coded_cost,
            },
            source: &Source::from(&source),
            reference: &reference,
            motion: None,
            pre: None,
            on_reference: false,
            noise: None,
            width: 32,
            height: 32,
            params,
            shapes: true,
            lambda_headroom: 1.0,
            step: 1.0,
            settled: &crate::settled_squares::SettledSquares::default(),
            leaf_bits: OnceCell::new(),
            margins: RefCell::default(),
            record_inputs: false,
            selector_terms: None,
        };
        run(&planner)
    }

    #[test]
    fn a_zeroed_out_leaf_stays_the_rival_of_its_shapes() {
        // The leaf won and is planned as its quadrants (`unless_zeroed_out`): with
        // `planner.rect_against_leaf` off, no shape competes with it.
        let params = PlannerParams {
            rect_motion_gate: 0.0,
            inter_min_log2: 3.0,
            rect_against_leaf: 0.0,
            ..PlannerParams::default()
        };
        let node = Block::square(0, 0, 5);
        let limits = Limits {
            max_log2: 5,
            min_log2: 3,
            bias: 1000.0,
        };
        let quadrants = Partition::Split(Box::new(std::array::from_fn(|_| Partition::Leaf(None))));
        let (cost, plan) = with_two_halves(true, None, &params, |planner| {
            planner.or_shape(&node, limits, Winner::Leaf(1e9), (1e9, quadrants))
        });
        assert_eq!(cost, 1e9);
        assert!(matches!(plan, Partition::Split(_)));
    }

    #[test]
    fn halves_with_different_residuals_plan_a_horizontal_shape() {
        assert!(matches!(
            plan_of_two_halves(true, None),
            Partition::Shaped(PartitionShape::Horizontal, _)
        ));
        // Without declared shapes the quadtree splits instead.
        assert!(matches!(
            plan_of_two_halves(false, None),
            Partition::Split(_)
        ));
    }

    #[test]
    fn the_coded_cost_confirms_or_rejects_a_planned_shape() {
        // `planner.rect_rd`: cheap coded rectangles keep the shape, dear
        // ones fall back to the square plan.
        assert!(matches!(
            plan_of_two_halves(true, Some(0.0)),
            Partition::Shaped(PartitionShape::Horizontal, _)
        ));
        assert!(matches!(
            plan_of_two_halves(true, Some(1e9)),
            Partition::Split(_)
        ));
    }

    #[test]
    fn depth_removal_needs_small_improvements() {
        // The engine default removes nothing; the Fast rungs' thresholds
        // exercise the mechanism.
        let fast = PlannerParams {
            depth_removal_th_32_16: 25.0,
            depth_removal_th_16_8: 50.0,
            ..PlannerParams::default()
        };
        // 32x32 barely worse than 16x16 and 8x8: remove.
        assert!(remove_below_32(
            [1000, 1002, 1004, 1100],
            100.0,
            30.0,
            &fast
        ));
        // 32x32 much worse than 16x16: keep the smaller sizes.
        assert!(!remove_below_32([500, 600, 1500, 2000], 100.0, 30.0, &fast));
        // At the engine default the barely-worse case keeps them too.
        assert!(!remove_below_32(
            [1000, 1002, 1004, 1100],
            100.0,
            30.0,
            &PlannerParams::default()
        ));
    }

    #[test]
    fn removal_margin_is_at_least_one_exactly_where_removal_keeps_small_blocks() {
        let fast = PlannerParams {
            depth_removal_th_32_16: 25.0,
            depth_removal_th_16_8: 50.0,
            ..PlannerParams::default()
        };
        for me_dist in [
            [1000, 1002, 1004, 1100],
            [500, 600, 1500, 2000],
            [900, 950, 1100, 1200],
        ] {
            let margin = removal_margin(me_dist, 100.0, 30.0, &fast).expect("removal is tested");
            assert_eq!(margin >= 1.0, !remove_below_32(me_dist, 100.0, 30.0, &fast));
        }
        assert!(
            removal_margin(
                [1000, 1002, 1004, 1100],
                100.0,
                30.0,
                &PlannerParams::default()
            )
            .is_none()
        );
    }

    #[test]
    fn the_floor_opens_only_for_quadrants_a_sample_apart() {
        let unit = MV_UNITS_PER_SAMPLE as i16;
        let still = [Mv::ZERO; 4];
        let mut jumped = still;
        jumped[3] = Mv { x: 0, y: unit };
        assert!(!any_pair_apart(&still, 1.0));
        assert!(any_pair_apart(&jumped, 1.0));
        assert!(!any_pair_apart(&jumped, 2.0));
        // A sub-sample disagreement does not open a whole-sample gate.
        jumped[3] = Mv { x: unit / 2, y: 0 };
        assert!(!any_pair_apart(&jumped, 1.0));
    }

    #[test]
    fn smallest_side_of_a_plan() {
        let leaf = || Partition::Leaf(None);
        assert_eq!(leaf().smallest_side_log2(6), 6);
        let quad = Partition::Split(Box::new([leaf(), leaf(), leaf(), leaf()]));
        assert_eq!(quad.smallest_side_log2(6), 5);
        let deeper = Partition::Split(Box::new([quad, leaf(), leaf(), leaf()]));
        assert_eq!(deeper.smallest_side_log2(6), 4);
    }

    #[test]
    fn qp_weight_is_continuous_enough() {
        assert!((qp_weight(45.0) - qp_weight(46.0)).abs() < 0.1);
        assert!(qp_weight(10.0) < qp_weight(40.0));
    }
}
