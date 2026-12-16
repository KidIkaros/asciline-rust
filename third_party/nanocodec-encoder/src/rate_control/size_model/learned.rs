//! The learned size model, rate control's one forecast: an offline-fitted
//! one-hidden-layer network forecasting ln(first-coding bits per luma
//! pixel) of an inter picture from its pre-coding facts and a candidate
//! step, plus an online per-role correction (an EMA of its log error) and
//! a second stage correcting it from the previous coded pictures
//! (`stage2.rs`); keys have their own network ([`LearnedSizeModel::plan_key`]).
//!
//! The weights (`weights.rs`) and the exact input specification come from
//! `~/nanocodec-data/scratch/rc-size-offline/export.py` on the dataset
//! `/mldata/nanocodec-datasets/rc-size-model-20261208` and its six-codec
//! extension (export6: 1.22M inter first codings, 144 source families; its
//! SPEC.md). Frozen and held out by family, with the online correction, it
//! forecast H.264/HEVC/AV1 first codings at median |ln error| 0.168
//! against the incumbent's 0.206 (export3, the three-codec fit: 0.161 and
//! 0.59 % off by more than 4x against 0.183 and 3.12 %; the first four
//! inter pictures after a key 4.9 % against 32.6 %).
//!
//! Cost: the step-independent inputs' share of the first layer is summed
//! once per picture and role ([`LearnedSizeModel::plan`]); a candidate step
//! adds only the seven step-dependent inputs (ln step, the reference step
//! ratio, five zero-motion shares below fractions of the step).

use super::key_weights::{KEY_B1, KEY_B2, KEY_HI, KEY_LO, KEY_MEAN, KEY_SCALE, KEY_W1, KEY_W2};
use super::network::Network;
use super::stage2::{self, Coded, MAX_INTER_INDEX};
use super::train_range::{KEY_TRAIN_MAX, KEY_TRAIN_MIN};
use super::weights::{
    EMA_WEIGHT, S1_B1 as B1, S1_B2 as B2, S1_HI as HI, S1_LO as LO, S1_MEAN as MEAN,
    S1_SCALE as SCALE, S1_W1 as W1, S1_W2 as W2,
};
use crate::config::Codec;
use crate::qp_cadence::CadenceRole;

const INPUTS: usize = LO.len();
const HIDDEN: usize = B1.len();
const ROLES: usize = CadenceRole::COUNT;
/// The planned picture's own row, after the cadence roles' rows.
pub(crate) const PICTURE: usize = ROLES;
const ROWS: usize = ROLES + 1;
/// Learned histories: one per distinct set of structural inputs (layer 0,
/// 1 or 2+; base or not; referenced or not).
const HISTORIES: usize = 3 * 2 * 2;

/// Input positions (the export's INPUTS order).
const LN_STEP: usize = 0;
const LN_MC_SAD: usize = 1;
const LN_ZERO_SAD: usize = 2;
const LN_SOURCE_CHANGE: usize = 3;
const LN_INTRA_VAR: usize = 4;
const LN_REF_STEP_RATIO: usize = 5;
const LAYER: usize = 6;
const BASE_ROLE: usize = 9;
const NOT_REFERENCED: usize = 10;
const CODEC: usize = 11;
const HISTOGRAM: usize = 17;
const BELOW_STEP: usize = 25;
/// ln luma samples of the picture: small pictures code at other rates per
/// pixel than the pool's 720p-1080p (coverage refit 2026-12-09).
const LN_PIXELS: usize = 30;
/// Key model input positions (`key_weights.rs` `KEY_INPUTS` order).
const KEY_LN_STEP: usize = 0;
const KEY_LN_CELL_SD: usize = 1;
const KEY_LN_PIXELS: usize = 2;
const KEY_CODEC: usize = 3;
const KEY_INPUT_COUNT: usize = KEY_LO.len();
const KEY_HIDDEN: usize = KEY_B1.len();
/// The first-key model (`key_weights.rs`).
const KEY_NETWORK: Network<KEY_INPUT_COUNT, KEY_HIDDEN> = Network {
    lo: KEY_LO,
    hi: KEY_HI,
    mean: KEY_MEAN,
    scale: KEY_SCALE,
    w1: KEY_W1,
    b1: KEY_B1,
    w2: KEY_W2,
    b2: KEY_B2,
};
/// Bisection rounds inverting the key model over its fitted ln step range
/// (4.4 ln units: 2^-24 of it, far under a quantizer step).
const KEY_STEP_ROUNDS: u32 = 24;
/// The step-dependent inputs.
const STEP_DEPENDENT: [usize; 7] = [
    LN_STEP,
    LN_REF_STEP_RATIO,
    BELOW_STEP,
    BELOW_STEP + 1,
    BELOW_STEP + 2,
    BELOW_STEP + 3,
    BELOW_STEP + 4,
];
/// `below_step_j` reads the share below `S / 2^j` for these j.
const BELOW_STEP_SHIFTS: [i32; 5] = [2, 3, 4, 5, 6];

/// Past the fitted step range the forecast falls on from the range's edge
/// at the network's slope there, read over this span of ln step inside the
/// range, and at least [`MIN_EDGE_SLOPE`]: the encoder's planning table
/// runs past the range (VP9's to index 362, the range ends near step 570,
/// index 302), and a forecast flat past the edge left those steps
/// unreachable (the VP9 medium L1T2 dip sat at 302 on inputs 79-89 where
/// each kept coding needed 362).
const EDGE_SLOPE_SPAN: f32 = 0.1;
/// The least fall of ln bits per ln step past the fitted range's coarse
/// edge: bits at least inversely proportional to the step, the gentlest
/// slope the rate model's exponent takes (`RECODE_EXPONENT_RANGE`). Measured
/// re-codes there fall less (lambda headroom included: median 0.30 over
/// 11,775 pairs), but flatter would leave the coarse steps unreachable again.
const MIN_EDGE_SLOPE: f32 = 1.;
/// The least fall of ln bits per ln step past the fitted range's fine edge,
/// measured: pictures coded twice, both codings finer than the range (one
/// picture at two steps), median ln(bits ratio) / ln(step ratio) 2.28 over
/// 2,076 pairs from 1,163 streams (the size-model coverage capture 2.39, n
/// 1,790; the pool 1.86, n 286). With the coarse edge's floor of 1 the solve
/// read fine steps as cheap: a 128x64 first inter picture planned at H.264 q15
/// (step 3.5, under the range's 4.25) by a 1/step extrapolation.
const MIN_FINE_EDGE_SLOPE: f32 = 2.28;
/// The spread (sd of the ln error) of a forecast whose role has no
/// observation of the stream: the first inter picture's error after a
/// stream-start key, sd 0.72 over 8,208 starts held out by family
/// (`~/nanocodec-data/work/rc-size-model-offline-20261208.md` §6; nothing
/// known before coding predicts it, R² 0.076). An input outside the fitted
/// range takes it too: the fit holds no evidence there.
const COLD_SPREAD: f32 = 0.72;
/// The spread of a warm role's forecast, which the controller's feedback
/// absorbs as it absorbs form 0's (larger) errors: held out, warm pictures'
/// median |ln error| is 0.158 (same report §1), sd 0.158 / 0.6745 for a
/// normal error.
const WARM_SPREAD: f32 = 0.234;
/// The ln margin a cold role's forecast is planned with: 0.29 x the cold
/// correction's sd (sqrt([`COLD_SPREAD`]^2 - [`WARM_SPREAD`]^2) = 0.681).
/// A role's margin scales with the sd of its correction's error
/// ([`LearnedSizeModel::margin`]): this when cold, falling as the role's
/// first codings measure its correction.
///
/// Chosen on the pool, not offline. Measured (model 4, medium; 63 draw clips
/// x the 500/800 rungs, H.264, against form 0; quick stability tier, 32
/// runs with steering; `~/nanocodec-data/work/rc-guards-20261208.md`), for
/// margin 0.4 / 0.2 / 0.1 / 0:
/// - frames 1-29: dPSNR-Y -0.226 / -0.120 / -0.065 / -0.023 dB, at bytes
///   0.961 / 0.986 / 1.000 / 1.009 of form 0's. The whole stream is
///   unchanged (+0.001 to +0.005 dB).
/// - the opening does not dive at any value: first-four inter pictures over
///   2x their forecast 102 / 107 / 109 / 112 (form 0 136). The least budget
///   of frames 1-15 is not lower, and no picture is pushed to the cap.
/// - stability runs failing C3 / C4: 16/8, 14/7, 13/10, 13/11. The C4 runs
///   lost at 0.1 and 0 are a fireworks clip's, under AV1.
///
/// The offline cold optimum, 0.4, cut the first four inter pictures'
/// under-forecasts past 2x from 12.3 % to 4.5 % (report §6), but cost 0.23
/// dB on the opening. Model on, the synthetic 128x64 layered recovery test
/// (`static_recovery`, H.264) needs more than 0.2: a coverage gap of the
/// fit (no training picture under 540 wide).
const COLD_MARGIN: f32 = 0.2;

/// Per-sample SAD offset inside the logarithms (the export's `OFFSET`).
const SAD_LOG_OFFSET: f32 = 0.05;
/// The zero-motion histogram's bins: per-sample SAD under 0.5, 1, 2, ...,
/// 32 and the rest, so bin `b` is the bit length of `2 * sad / 64`.
pub(crate) const ZERO_SAD_BINS: usize = 8;
/// log2 of the per-sample SAD at the cumulative histogram's first point
/// (share 0) and at its last (bin 6's upper edge, 32).
const BELOW_LOG2_FIRST: f32 = -3.;
const BELOW_LOG2_LAST: f32 = 5.;

/// Past the codec's coarsest native quantizer the planned step raises only
/// the decision lambda (`rate.lambda_headroom`): the forecast falls by this
/// many ln bits per ln of the planned over the signalled step, the step the
/// network reads. Fitted on same-picture re-codes at one signalled step
/// whose lambda alone changed (offline 2026-12-08, 688 encodes at low
/// rates and 1/8 dips; least squares, residual median |ln|): H.264 0.35
/// (n 4,838, 0.18), HEVC 0.53 (4,657, 0.28), AV1 0.64 (4,369, 0.29), VP9
/// 0.69 (4,056, 0.29). Codec reason: measured per codec, the codecs'
/// mode decisions answer lambda differently. VVC and AV2 almost never
/// reach their cap (under 0.1 % of pictures): the pooled 0.54.
fn headroom_elasticity(codec: Codec) -> f32 {
    match codec {
        Codec::H264 => 0.35,
        Codec::Hevc => 0.53,
        Codec::Av1 => 0.64,
        Codec::Vp9 => 0.69,
        Codec::Vvc | Codec::Av2 => POOLED_HEADROOM_ELASTICITY,
    }
}
/// [`headroom_elasticity`] over the four codecs fitted (n 17,920).
const POOLED_HEADROOM_ELASTICITY: f32 = 0.54;

/// The export's codec one-hot order. Codec reason: the fitted network's
/// input positions, one per codec (not a per-codec setting).
fn codec_input(codec: Codec) -> usize {
    CODEC
        + match codec {
            Codec::H264 => 0,
            Codec::Hevc => 1,
            Codec::Av1 => 2,
            Codec::Vp9 => 3,
            Codec::Vvc => 4,
            Codec::Av2 => 5,
        }
}

/// A role's structural inputs: its temporal layer, whether it is a base
/// picture of its cadence and whether anything references it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoleInputs {
    pub temporal: u8,
    pub base: bool,
    pub referenced: bool,
}

impl RoleInputs {
    /// The index of the learned history these inputs key.
    fn history(self) -> usize {
        usize::from(self.temporal.min(2)) * 4
            + usize::from(self.base) * 2
            + usize::from(!self.referenced)
    }
}

/// What the online correction has learnt of pictures with one set of
/// structural inputs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct History {
    /// The EMA of ln(actual / model) (`None`: not seen yet).
    correction: Option<f32>,
    /// The variance of the correction's own error: how far the stream's
    /// pictures with these inputs may still sit from the corrected forecast,
    /// beyond a warm forecast's noise ([`LearnedSizeModel::margin`]; `None`:
    /// not seen yet, [`cold_uncertainty`]).
    uncertainty: Option<f32>,
    /// The last coded picture, as stage 2 reads it.
    coded: Option<Coded>,
}

/// A picture's first coding as the online correction learns it
/// ([`LearnedSizeModel::learn`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Observation {
    /// The history its structural inputs key ([`RoleInputs::history`]).
    history: usize,
    /// ln(actual / network forecast) at the step it was coded at.
    error: f32,
    /// The coding as stage 2 reads it.
    coded: Coded,
}

/// Stage 2's stream state (`stage2.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Stage2 {
    /// The stream's last coded inter picture.
    last: Option<Coded>,
    /// Inter pictures planned since the stream (or its last resolution
    /// change) began, saturating at [`MAX_INTER_INDEX`]: the export counts
    /// them once per stream (`export.py` `inter_idx`, the cumulative count
    /// per stream), and keeps the previous pictures' histories across keys,
    /// so a periodic key does not restart it (review 2026-12-09, finding 3:
    /// restarted, a periodic key fed stage 2 an opening count beside warm
    /// histories, a combination it was never fitted on).
    inter_count: u8,
    /// The planned picture's index and motion inputs.
    inter_index: u8,
    motion: [f32; 3],
}

/// An inter picture's pre-coding facts (`Complexity`, `FrameParams`), with
/// `None` where not measured.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PictureFacts {
    pub mc_sad: Option<f32>,
    pub zero_motion_sad: Option<f32>,
    pub source_change_sad: Option<f32>,
    pub intra_variance: f32,
    /// The primary reference's kept step, sample levels.
    pub reference_step: Option<f64>,
    /// Cells by per-sample zero-motion SAD bin ([`ZERO_SAD_BINS`]).
    pub zero_sad_bins: Option<[u32; ZERO_SAD_BINS]>,
}

/// The planned inter picture's inputs as the model read them
/// ([`LearnedSizeModel::planned_inputs`]): ln per-sample SADs with the
/// model's offset, `None` where not measured.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PlannedInputs {
    pub ln_mc_sad: Option<f32>,
    pub ln_zero_sad: Option<f32>,
    pub ln_source_change: Option<f32>,
    pub ln_intra_variance: f32,
    /// ln of the primary reference's kept step, sample levels.
    pub ln_reference_step: Option<f32>,
    /// The share of cells in the lowest zero-motion SAD bin.
    pub near_zero_share: Option<f32>,
}

/// The model's per-picture state and its online correction, kept per set of
/// structural inputs (the spec's slot: temporal layer and cadence role), so
/// a history learnt on one structure is not read by another's pictures.
/// The keys a stream has planned: its first key is learnt apart
/// ([`LearnedSizeModel::learn_key`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeysPlanned {
    /// None yet.
    None,
    /// The stream's first key (the one being planned or coded).
    First,
    /// A later key.
    Later,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LearnedSizeModel {
    codec: Option<usize>,
    /// Luma pixels of a coded picture.
    pixels: f64,
    /// Per row (each cadence role, then the planned picture), the first
    /// layer's sum over the step-independent inputs.
    base: [[f32; HIDDEN]; ROWS],
    /// Per row, its structural inputs.
    rows: [RoleInputs; ROWS],
    /// The planned picture's ln reference step (`None`: ratio input 0).
    ln_reference_step: Option<f32>,
    /// The planned picture's cumulative zero-motion shares c0..c6.
    cumulative: [f32; ZERO_SAD_BINS - 1],
    /// The planned picture's inputs ([`Self::planned_inputs`]).
    planned: PlannedInputs,
    /// Per set of structural inputs ([`RoleInputs::history`]).
    histories: [History; HISTORIES],
    /// Whether the model has planned an inter picture with measured motion
    /// facts since the stream (or its last resolution change) began.
    inter_facts: bool,
    /// Whether an input of the planned key lay outside the key fit's range.
    untrained_key: bool,
    /// The planned key's inputs, its step's left at 0 ([`Self::plan_key`]).
    key_inputs: [f32; KEY_INPUT_COUNT],
    /// The keys the stream (since its last resolution change) has planned.
    keys: KeysPlanned,
    /// The keys' online correction, ln: the last key's first coding against
    /// the key model ([`Self::learn_key`]; none before a key is coded).
    key_correction: Option<f32>,
    /// The most recently updated correction (a new role starts from it).
    last_correction: f32,
    /// Stage 2's state.
    stage2: Stage2,
    /// The coarsest step the encoder signals, sample levels: a planned
    /// step past it raises only lambda ([`headroom_elasticity`]).
    max_signalled_step: f64,
    /// The stream codec's [`headroom_elasticity`].
    headroom_elasticity: f32,
    /// The fewest bits a kept inter picture of the stream has taken: the
    /// drop test's floor ([`Self::least_bits`]).
    least_bits: Option<f64>,
    /// The planned picture's first coding, learnt but not yet published to
    /// its history and stage 2's state ([`Self::learn`], [`Self::publish`]).
    pending: Option<Observation>,
}

impl LearnedSizeModel {
    /// A model of pictures of `pixels` luma samples.
    pub(crate) fn new(pixels: f64) -> Self {
        Self {
            codec: None,
            pixels,
            base: [B1; ROWS],
            rows: [RoleInputs {
                temporal: 0,
                base: false,
                referenced: true,
            }; ROWS],
            ln_reference_step: None,
            cumulative: [0.; ZERO_SAD_BINS - 1],
            planned: PlannedInputs::default(),
            histories: [History::default(); HISTORIES],
            inter_facts: false,
            untrained_key: false,
            key_inputs: [0.; KEY_INPUT_COUNT],
            keys: KeysPlanned::None,
            key_correction: None,
            last_correction: 0.,
            stage2: Stage2::default(),
            max_signalled_step: f64::INFINITY,
            headroom_elasticity: POOLED_HEADROOM_ELASTICITY,
            least_bits: None,
            pending: None,
        }
    }

    /// The stream's codec (its one-hot input; none before it is told).
    pub(crate) fn set_codec(&mut self, codec: Codec) {
        self.codec = Some(codec_input(codec));
        self.headroom_elasticity = headroom_elasticity(codec);
    }

    /// The coarsest step the encoder signals, sample levels.
    pub(crate) fn set_max_signalled_step(&mut self, step: f64) {
        self.max_signalled_step = step;
    }

    /// The coarsest step the encoder signals, sample levels.
    pub(crate) fn max_signalled_step(&self) -> f64 {
        self.max_signalled_step
    }

    /// The step the encoder signals for planned base step `step`.
    pub(crate) fn signalled_step(&self, step: f64) -> f64 {
        self.signalled(step).0
    }

    /// The step the encoder signals for planned step `step`, and the ln
    /// bits lambda headroom takes off past it.
    fn signalled(&self, step: f64) -> (f64, f32) {
        let signalled = step.min(self.max_signalled_step);
        let fall = self.headroom_elasticity * ((step / signalled).ln() as f32).max(0.);
        (signalled, fall)
    }

    /// A resolution change: the corrections were learnt at the old size.
    pub(crate) fn resize(&mut self, pixels: f64) {
        *self = Self {
            codec: self.codec,
            max_signalled_step: self.max_signalled_step,
            headroom_elasticity: self.headroom_elasticity,
            ..Self::new(pixels)
        };
    }

    /// Plan a picture with `facts`, each cadence role's structural inputs
    /// `roles` (for the cycle's forecasts) and the picture's own `picture`
    /// (for its forecast, trust and learning: [`PICTURE`]).
    pub(crate) fn plan(
        &mut self,
        facts: &PictureFacts,
        roles: &[RoleInputs; ROLES],
        picture: RoleInputs,
    ) {
        // The previous picture's first coding, where it was not kept (a
        // dropped one): later pictures read it all the same.
        self.publish();
        self.inter_facts |= facts.mc_sad.is_some() || facts.zero_motion_sad.is_some();
        self.rows[..ROLES].copy_from_slice(roles);
        self.rows[PICTURE] = picture;
        let mut x = [0_f32; INPUTS];
        let ln_sad = |sad: Option<f32>| (sad.unwrap_or(0.).max(0.) + SAD_LOG_OFFSET).ln();
        x[LN_MC_SAD] = ln_sad(facts.mc_sad.or(facts.zero_motion_sad));
        x[LN_ZERO_SAD] = ln_sad(facts.zero_motion_sad);
        x[LN_SOURCE_CHANGE] = ln_sad(facts.source_change_sad);
        let stage2 = &mut self.stage2;
        stage2.motion = [x[LN_MC_SAD], x[LN_ZERO_SAD], x[LN_SOURCE_CHANGE]];
        stage2.inter_index = stage2.inter_count;
        stage2.inter_count = stage2.inter_count.saturating_add(1).min(MAX_INTER_INDEX);
        x[LN_INTRA_VAR] = (facts.intra_variance.max(0.) + 1.).ln();
        x[LN_PIXELS] = self.pixels.ln() as f32;
        if let Some(codec) = self.codec {
            x[codec] = 1.;
        }
        self.cumulative = [0.; ZERO_SAD_BINS - 1];
        if let Some(bins) = facts.zero_sad_bins {
            let cells: u32 = bins.iter().sum();
            let mut below = 0;
            for (bin, &count) in bins.iter().enumerate() {
                let share = count as f32 / cells.max(1) as f32;
                x[HISTOGRAM + bin] = share;
                below += count;
                if bin < ZERO_SAD_BINS - 1 {
                    self.cumulative[bin] = below as f32 / cells.max(1) as f32;
                }
            }
        }
        self.ln_reference_step = facts.reference_step.map(|step| step.ln() as f32);
        self.planned = PlannedInputs {
            ln_mc_sad: facts.mc_sad.or(facts.zero_motion_sad).map(|_| x[LN_MC_SAD]),
            ln_zero_sad: facts.zero_motion_sad.map(|_| x[LN_ZERO_SAD]),
            ln_source_change: facts.source_change_sad.map(|_| x[LN_SOURCE_CHANGE]),
            ln_intra_variance: x[LN_INTRA_VAR],
            ln_reference_step: self.ln_reference_step,
            near_zero_share: facts.zero_sad_bins.map(|_| self.cumulative[0]),
        };
        for (base, role) in self.base.iter_mut().zip(&self.rows) {
            x[LAYER..LAYER + 3].fill(0.);
            x[LAYER + usize::from(role.temporal.min(2))] = 1.;
            x[BASE_ROLE] = f32::from(u8::from(role.base));
            x[NOT_REFERENCED] = f32::from(u8::from(!role.referenced));
            *base = B1;
            for (input, &value) in x.iter().enumerate() {
                if STEP_DEPENDENT.contains(&input) {
                    continue;
                }
                let z = standardised(input, value);
                for (sum, weights) in base.iter_mut().zip(&W1) {
                    *sum += weights[input] * z;
                }
            }
        }
    }

    /// The share of cells whose per-sample zero-motion SAD is below `x`:
    /// the cumulative histogram, linear in log2 `x` between its points.
    fn below(&self, x: f32) -> f32 {
        let u = x
            .max(f32::MIN_POSITIVE)
            .log2()
            .clamp(BELOW_LOG2_FIRST, BELOW_LOG2_LAST);
        // Points at log2 -3 (share 0), then -1, 0, ..., 5 for c0..c6.
        let value = |point: usize| {
            if point == 0 {
                0.
            } else {
                self.cumulative[point - 1]
            }
        };
        let position = |point: usize| {
            if point == 0 {
                BELOW_LOG2_FIRST
            } else {
                point as f32 - 2.
            }
        };
        let mut point = 0;
        while point + 2 < ZERO_SAD_BINS && position(point + 1) <= u {
            point += 1;
        }
        let (u0, u1) = (position(point), position(point + 1));
        let f = ((u - u0) / (u1 - u0)).clamp(0., 1.);
        value(point) * (1. - f) + value(point + 1) * f
    }

    /// The network's ln bits per pixel for role `role` at sample step
    /// `step`, before the online correction. Past the fitted step range,
    /// every step-dependent input is read at the range's edge and the
    /// forecast falls on from there at the edge's slope
    /// ([`EDGE_SLOPE_SPAN`], at least [`MIN_EDGE_SLOPE`] coarse,
    /// [`MIN_FINE_EDGE_SLOPE`] fine).
    fn ln_bpp(&self, role: usize, step: f64, ln_reference: Option<f32>) -> f32 {
        let step = step as f32;
        let ln_step = step.ln();
        if (LO[LN_STEP]..=HI[LN_STEP]).contains(&ln_step) {
            return self.network(role, step, ln_reference);
        }
        let edge = ln_step.clamp(LO[LN_STEP], HI[LN_STEP]);
        let inner = if ln_step > edge {
            edge - EDGE_SLOPE_SPAN
        } else {
            edge + EDGE_SLOPE_SPAN
        };
        let at_edge = self.network(role, edge.exp(), ln_reference);
        let least = if ln_step > edge {
            MIN_EDGE_SLOPE
        } else {
            MIN_FINE_EDGE_SLOPE
        };
        let slope =
            ((self.network(role, inner.exp(), ln_reference) - at_edge) / (edge - inner)).max(least);
        at_edge - slope * (ln_step - edge)
    }

    /// The network's ln bits per pixel for role `role` at sample step
    /// `step`, inside the fitted range.
    fn network(&self, role: usize, step: f32, ln_reference: Option<f32>) -> f32 {
        let ln_step = step.ln();
        let mut dependent = [0_f32; STEP_DEPENDENT.len()];
        dependent[0] = ln_step;
        dependent[1] = ln_reference.map_or(0., |r| r - ln_step);
        for (value, shift) in dependent[2..].iter_mut().zip(BELOW_STEP_SHIFTS) {
            *value = self.below(step * 2_f32.powi(-shift));
        }
        let mut output = B2;
        for ((&base, weights), &w2) in self.base[role].iter().zip(&W1).zip(&W2) {
            let mut sum = base;
            for (&input, &value) in STEP_DEPENDENT.iter().zip(&dependent) {
                sum += weights[input] * standardised(input, value);
            }
            output += w2 * sum.max(0.);
        }
        output
    }

    /// The history row `row`'s structural inputs key.
    fn history(&self, row: usize) -> &History {
        &self.histories[self.rows[row].history()]
    }

    /// The correction row `row`'s forecasts take: its history's, or the
    /// most recent of any where it has none yet.
    fn correction(&self, row: usize) -> f32 {
        self.history(row).correction.unwrap_or(self.last_correction)
    }

    /// The inputs of the inter picture last planned, as the model read them.
    pub(crate) fn planned_inputs(&self) -> PlannedInputs {
        self.planned
    }

    /// Forecast bits of the planned picture in row `row` (a cadence role,
    /// or [`PICTURE`]) at planned sample step `step`: stage 1 at the step
    /// signalled with its correction, stage 2's correction of that, less what lambda headroom takes past the signalled step.
    pub(crate) fn bits(&self, row: usize, step: f64) -> f64 {
        self.bits_from(row, step, self.ln_reference_step)
    }

    /// [`Self::bits`] of a picture in row `row` whose reference is coded at
    /// planned sample step `reference` rather than the planned picture's
    /// own reference: a cycle's forecast (`LevelEngine::learned_level_step`)
    /// reads each role against its own reference in the cycle, so that it
    /// depends on the level alone, not on which picture of the cycle is
    /// being planned.
    pub(crate) fn bits_referenced(&self, row: usize, step: f64, reference: f64) -> f64 {
        let (reference, _) = self.signalled(reference);
        self.bits_from(row, step, Some(reference.ln() as f32))
    }

    /// Forecast bits of the planned picture in row `row` coded at signalled
    /// effective step `step` (its blocks' offsets included) with lambda
    /// raised past the native one by the step ratio `lambda_ratio` (1 in the
    /// native range): a coding as the encoder reports it
    /// (`Attempt::effective_step`, `Attempt::lambda_scale`), headroom and
    /// block offsets kept apart.
    pub(crate) fn bits_coded(&self, row: usize, step: f64, lambda_ratio: f64) -> f64 {
        let fall = self.headroom_elasticity * (lambda_ratio.ln() as f32).max(0.);
        let forecast = self.ln_bpp(row, step, self.ln_reference_step) + self.correction(row);
        let refined = forecast + self.stage2_correction(row, step, forecast) - fall;
        self.pixels * f64::from(refined).exp()
    }

    /// [`Self::bits`] with the reference's ln step `ln_reference`.
    fn bits_from(&self, row: usize, step: f64, ln_reference: Option<f32>) -> f64 {
        let (signalled, fall) = self.signalled(step);
        let forecast = self.ln_bpp(row, signalled, ln_reference) + self.correction(row);
        let refined = forecast + self.stage2_correction(row, signalled, forecast) - fall;
        self.pixels * f64::from(refined).exp()
    }

    /// The ln margin row `row`'s forecast is planned with: [`COLD_MARGIN`]
    /// scaled by the sd of its correction's error relative to a cold role's
    /// ([`cold_uncertainty`]). An input outside the fitted range does not
    /// reset it: the correction learns this stream's pictures in range or
    /// not, and its own residual is what is uncertain (a stream always out
    /// of range otherwise stayed cold for good). Each first coding of the role
    /// narrows it as one measurement of the correction (a Kalman update
    /// with a warm forecast's noise, [`WARM_SPREAD`]): one observation, which
    /// the correction takes at full weight, leaves about a third of the
    /// cold margin. A miss does not widen it: the correction absorbs it,
    /// and widening by each miss's unabsorbed remainder made the margin
    /// swing 0.09-0.97 from picture to picture on the `static_recovery`
    /// layered content.
    /// It replaces the trust states' bounds (an opening no finer than form
    /// 0's while cold, at most an octave finer than the role's last kept
    /// step after a 4x miss or with an untrained input), which pinned the
    /// level to history the forecast had already corrected: after a starved
    /// key, a later picture of the role was held at the key's coarse
    /// neighbourhood (`static_recovery` layered tests).
    pub(crate) fn margin(&self, row: usize) -> f64 {
        let cold = cold_uncertainty();
        let uncertainty = self.history(row).uncertainty.unwrap_or(cold);
        f64::from(COLD_MARGIN * (uncertainty / cold).sqrt())
    }

    /// The ln margin the planned key's forecast is planned with: as a cold
    /// role's where its spatial statistic lay outside the key fit's range,
    /// else none (the key model has no running error; held out it forecast
    /// stream starts at median |ln error| 0.135, as a warm inter role).
    pub(crate) fn key_margin(&self) -> f64 {
        if self.untrained_key {
            f64::from(COLD_MARGIN)
        } else {
            0.
        }
    }

    /// The fewest bits a kept inter picture of the stream has taken: the
    /// drop test's floor (`LevelEngine::smallest_inter_bits`), where an
    /// under-estimate lets through a picture that overflows (H.264 at 3
    /// kbit/s planned 8x into lambda headroom: every picture 96 bits). The
    /// forecasts themselves are not floored by it: a floor made "nothing
    /// fits" the solve's answer on still content (VVC `frame_hold` repeat).
    pub(crate) fn least_bits(&self) -> Option<f64> {
        self.least_bits
    }

    /// Stage 2's correction of row `row`'s forecast `forecast` at sample
    /// step `step`.
    fn stage2_correction(&self, row: usize, step: f64, forecast: f32) -> f32 {
        let context = stage2::Context {
            previous: self.history(row).coded,
            last: self.stage2.last,
            motion: self.stage2.motion,
            inter_index: self.stage2.inter_index,
            ln_pixels: self.pixels.ln() as f32,
        };
        let step = step as f32;
        stage2::correction(&context, step.ln(), forecast, self.below_step_4(step))
    }

    /// The planned picture's share of cells below a 16th of `step`
    /// (stage 1's `below_step_4`).
    fn below_step_4(&self, step: f32) -> f32 {
        self.below(step * 2_f32.powi(-BELOW_STEP_SHIFTS[2]))
    }

    /// The planned picture's first coding at sample step `step` took
    /// `bits`: its history's correction moves toward its log error.
    ///
    /// A history's first observation sets its correction outright: the
    /// network can miss a clip it was not fitted on by 12x on the first
    /// inter pictures (AV1 medium `ducks_take_off_pristine`), and the EMA's
    /// fifth of that left the next pictures planned against it.
    /// `planned` is the step the coding was planned at: past the signalled
    /// one, its lambda headroom is taken off the forecast learnt against.
    ///
    /// The observation is published to the histories only when the picture
    /// is kept ([`Self::kept`]) or the next is planned: until then every
    /// forecast of this picture, its retries' (`LevelEngine::model_retry`)
    /// included, reads the context it was planned with. Published at once,
    /// a retry read its own picture as its previous one, with no skip share
    /// yet, which disabled stage 2 for the very picture it had forecast
    /// (review 2026-12-09, finding 2).
    pub(crate) fn learn(&mut self, step: f64, planned: f64, bits: u64) {
        let ln_bpp = (bits.max(1) as f64 / self.pixels).ln() as f32;
        let (step, _) = self.signalled(step);
        let fall = self.headroom_elasticity * ((planned / step).ln() as f32).max(0.);
        let error = ln_bpp + fall - self.ln_bpp(PICTURE, step, self.ln_reference_step);
        let last_error = error - self.correction(PICTURE);
        let coded = Coded {
            ln_bpp,
            ln_step: (step as f32).ln(),
            residual: last_error,
            skip: None,
            below4: self.below_step_4(step as f32),
            motion: self.stage2.motion,
        };
        self.pending = Some(Observation {
            history: self.rows[PICTURE].history(),
            error,
            coded,
        });
    }

    /// Publish the pending first coding ([`Self::learn`]): its history's
    /// correction moves toward its error, its uncertainty takes it as one
    /// measurement, and stage 2 reads it as the previous picture.
    fn publish(&mut self) {
        let Some(observation) = self.pending.take() else {
            return;
        };
        self.stage2.last = Some(observation.coded);
        let history = &mut self.histories[observation.history];
        history.coded = Some(observation.coded);
        let error = observation.error;
        let new = history
            .correction
            .map_or(error, |old| old + EMA_WEIGHT * (error - old));
        history.correction = Some(new);
        let prior = history.uncertainty.unwrap_or_else(cold_uncertainty);
        let noise = WARM_SPREAD * WARM_SPREAD;
        history.uncertainty = Some(prior * noise / (prior + noise));
        self.last_correction = new;
    }

    /// Plan a key whose mean 8x8 luma cell sd (sample levels) is `cell_sd`
    /// (the key's spatial hint per cell: `1 + sqrt` of the cell's sum of
    /// squared deviations is 1 + 8 sd).
    ///
    /// The model (`key_weights.rs`) is the inter model's network form
    /// (8 hidden units) on ln step, ln(1 + cell sd), ln pixels and the
    /// codec, fitted on the pool's 8,208 stream-start keys and 20,928 first
    /// keys of small pictures, synthetic texture and stills. Held out by
    /// family, ln(actual / forecast), median |ln|, past 1.5x, under past
    /// 2x (`~/nanocodec-data/work/rc-guards-20261208.md`):
    /// - pool keys: this 0.142, 5.6 %, 0.10 %; the linear ln(1 + cell sd)
    ///   model before 0.135, 4.2 %, 0.05 %; ln(1 + variance) 0.183, 15.5
    ///   %, 1.12 %; form 0 0.200, 19.7 %, 0 %.
    /// - small and synthetic keys: this 0.173, 16.5 %; the linear model
    ///   0.343, 44 % (it planned the `frame_hold` sinusoid's key at 0.62 of
    ///   its budget); the sinusoid 0.451 -> 0.220, natural small pictures
    ///   0.297 -> 0.147. Pure noise stays unforecast (0.91; not camera
    ///   content).
    ///
    /// The linear model's form, not its data, was the limit: fitted on both
    /// sets it lost the pool (0.181). Every key is planned by it, a later
    /// (periodic) key with the keys' online correction ([`Self::learn_key`]).
    pub(crate) fn plan_key(&mut self, cell_sd: f32) {
        self.publish();
        self.keys = match self.keys {
            KeysPlanned::None => KeysPlanned::First,
            KeysPlanned::First | KeysPlanned::Later => KeysPlanned::Later,
        };
        let mut x = [0.; KEY_INPUT_COUNT];
        x[KEY_LN_CELL_SD] = (cell_sd.max(0.) + 1.).ln();
        x[KEY_LN_PIXELS] = self.pixels.ln() as f32;
        if let Some(input) = self.codec {
            x[input - CODEC + KEY_CODEC] = 1.;
        }
        self.untrained_key = x
            .iter()
            .enumerate()
            .any(|(i, v)| i != KEY_LN_STEP && !(KEY_TRAIN_MIN[i]..=KEY_TRAIN_MAX[i]).contains(v));
        self.key_inputs = x;
    }

    /// The planned key's first coding took `bits` at effective sample step
    /// `step` (its block offsets, steering included, realised): the keys'
    /// correction becomes its ln error against the key model, `first_weight`
    /// of it for the stream's first key (`rate.first_key_error_damp`):
    /// a stream's first key is coded
    /// unlike its later ones (its refinement and loan), and its full error
    /// carried over under-forecast the next key by 0.24 ln on average.
    ///
    /// Measured (`~/nanocodec-data/scratch/default-switch-audit/pkeys`: 30
    /// graded-pool clips x 6 codecs, medium, 300 frames, a key every 60, 720
    /// periodic keys; median |ln error|, past 1.5x, past 2x): this 0.046,
    /// 1.7 %, 0.42 %; form 0 0.065, 2.1 %, 0; the key model alone 0.130,
    /// 6.2 %, 0.42 %; from the second periodic key on 0.033, 0.6 %, 0
    /// against form 0's 0.060, 0.9 %, 0.
    pub(crate) fn learn_key(&mut self, step: f64, bits: u64, first_weight: f32) {
        let ln_bpp = (bits.max(1) as f64 / self.pixels).ln() as f32;
        let error = ln_bpp - self.key_network_ln_bpp((step as f32).ln());
        let weight = if self.keys == KeysPlanned::First {
            first_weight
        } else {
            1.
        };
        self.key_correction = Some(weight * error);
    }

    /// The key model's ln bits per pixel at ln sample step `ln_step`, with
    /// the keys' online correction.
    fn key_ln_bpp(&self, ln_step: f32) -> f32 {
        self.key_network_ln_bpp(ln_step) + self.key_correction.unwrap_or(0.)
    }

    /// The key model's network alone at ln sample step `ln_step`.
    fn key_network_ln_bpp(&self, ln_step: f32) -> f32 {
        let mut x = self.key_inputs;
        x[KEY_LN_STEP] = ln_step;
        KEY_NETWORK.eval(&x)
    }

    /// Forecast bits of the planned key at sample step `step` (the network
    /// clamps the step to the range it was fitted over).
    pub(crate) fn key_bits(&self, step: f64) -> f64 {
        self.pixels * f64::from(self.key_ln_bpp(step.ln() as f32)).exp()
    }

    /// The sample step at which the planned key's forecast is `bits`, within
    /// the steps it was fitted over: the key model inverted by bisection.
    /// The forecast falls with the step at every point of the fitted range
    /// on every fitting row (checked by the export over a 40-point grid).
    pub(crate) fn key_step(&self, bits: f64) -> f64 {
        let target = (bits.max(1.) / self.pixels).ln() as f32;
        let (mut fine, mut coarse) = (KEY_LO[KEY_LN_STEP], KEY_HI[KEY_LN_STEP]);
        for _ in 0..KEY_STEP_ROUNDS {
            let middle = f32::midpoint(fine, coarse);
            if self.key_ln_bpp(middle) > target {
                fine = middle;
            } else {
                coarse = middle;
            }
        }
        f64::from(f32::midpoint(fine, coarse)).exp()
    }

    /// The planned picture was kept, taking `bits`, with skip share `skip`
    /// where measured (stage 2 reads it).
    pub(crate) fn kept(&mut self, bits: u64, skip: Option<f32>) {
        self.publish();
        let bits = bits as f64;
        self.least_bits = Some(self.least_bits.map_or(bits, |least| least.min(bits)));
        let history = &mut self.histories[self.rows[PICTURE].history()];
        if let Some(coded) = &mut history.coded {
            coded.skip = skip;
        }
        if let Some(last) = self.stage2.last.as_mut() {
            last.skip = skip;
        }
    }

    /// Whether the model has planned an inter picture from measured motion
    /// facts: before, its forecasts read no content at all.
    pub(crate) fn has_inter_facts(&self) -> bool {
        self.inter_facts
    }
}

/// The variance of a cold role's correction error: a cold forecast's
/// beyond a warm one's ([`COLD_SPREAD`], [`WARM_SPREAD`]).
fn cold_uncertainty() -> f32 {
    COLD_SPREAD * COLD_SPREAD - WARM_SPREAD * WARM_SPREAD
}

fn standardised(input: usize, value: f32) -> f32 {
    (value.clamp(LO[input], HI[input]) - MEAN[input]) / SCALE[input]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The export's 200 test rows (31 raw inputs, then ln bpp before the
    /// EMA) through the same arithmetic as [`LearnedSizeModel::ln_bpp`].
    #[test]
    fn network_matches_the_export_test_vectors() {
        let rows = include_str!("test_vectors.txt");
        let mut checked = 0;
        for line in rows.lines().filter(|l| !l.starts_with('#')) {
            let v: Vec<f32> = line
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            let (x, expected) = (&v[..INPUTS], v[INPUTS]);
            let mut output = B2;
            for (k, weights) in W1.iter().enumerate() {
                let sum: f32 = B1[k]
                    + (0..INPUTS)
                        .map(|i| weights[i] * standardised(i, x[i]))
                        .sum::<f32>();
                output += W2[k] * sum.max(0.);
            }
            assert!((output - expected).abs() < 1e-4, "{output} vs {expected}");
            checked += 1;
        }
        assert_eq!(checked, 200);
    }

    /// The input positions named here are the export's.
    #[test]
    fn input_positions_match_the_export() {
        use super::super::weights::S1_INPUTS as INPUTS;
        let named = [
            (LN_STEP, "ln_step"),
            (LN_MC_SAD, "ln_mc_sad"),
            (LN_ZERO_SAD, "ln_zero_sad"),
            (LN_SOURCE_CHANGE, "ln_source_change"),
            (LN_INTRA_VAR, "ln_intra_var"),
            (LN_REF_STEP_RATIO, "ln_ref_step_ratio"),
            (LAYER, "layer0"),
            (BASE_ROLE, "base_role"),
            (NOT_REFERENCED, "not_referenced"),
            (CODEC, "codec_h264"),
            (codec_input(Codec::Av2), "codec_av2"),
            (codec_input(Codec::Vvc), "codec_vvc"),
            (HISTOGRAM, "hist0"),
            (BELOW_STEP, "below_step_2"),
            (BELOW_STEP + 4, "below_step_6"),
            (LN_PIXELS, "ln_pixels"),
        ];
        for (position, name) in named {
            assert_eq!(INPUTS[position], name);
        }
    }

    /// The key model's export test vectors through [`LearnedSizeModel::key_bits`].
    #[test]
    fn key_model_matches_the_export_test_vectors() {
        use super::super::key_weights::KEY_INPUTS;
        assert_eq!(KEY_INPUTS[KEY_LN_STEP], "ln_step");
        assert_eq!(KEY_INPUTS[KEY_LN_CELL_SD], "ln_cell_sd");
        assert_eq!(KEY_INPUTS[KEY_LN_PIXELS], "ln_pixels");
        assert_eq!(KEY_INPUTS[KEY_CODEC], "codec_h264");
        let codecs = [
            Codec::H264,
            Codec::Hevc,
            Codec::Av1,
            Codec::Vp9,
            Codec::Vvc,
            Codec::Av2,
        ];
        let mut checked = 0;
        for line in include_str!("key_test_vectors.txt")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let v: Vec<f64> = line
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            let pixels = v[KEY_LN_PIXELS].exp();
            let mut model = LearnedSizeModel::new(pixels);
            let one_hot = v[KEY_CODEC..KEY_CODEC + codecs.len()]
                .iter()
                .position(|&x| x > 0.5);
            if let Some(codec) = one_hot {
                model.set_codec(codecs[codec]);
            }
            model.plan_key((v[KEY_LN_CELL_SD].exp() - 1.) as f32);
            let step = v[KEY_LN_STEP].exp();
            let ln_bpp = (model.key_bits(step) / pixels).ln();
            assert!(
                (ln_bpp - v[KEY_INPUTS.len()]).abs() < 1e-4,
                "{ln_bpp} vs {}",
                v[KEY_INPUTS.len()]
            );
            // The inversion returns a step inside the fitted range.
            let middle = f64::from(KEY_LO[KEY_LN_STEP] + KEY_HI[KEY_LN_STEP])
                .exp()
                .sqrt();
            assert!((model.key_step(model.key_bits(middle)) / middle - 1.).abs() < 1e-3);
            checked += 1;
        }
        assert!(checked > 0);
    }

    fn model_with_histogram() -> LearnedSizeModel {
        let mut model = LearnedSizeModel::new(1280. * 720.);
        model.set_codec(Codec::H264);
        let facts = PictureFacts {
            mc_sad: Some(2.),
            zero_motion_sad: Some(4.),
            source_change_sad: Some(3.),
            intra_variance: 200.,
            reference_step: Some(20.),
            zero_sad_bins: Some([100, 200, 300, 200, 100, 50, 30, 20]),
        };
        let role = RoleInputs {
            temporal: 0,
            base: false,
            referenced: true,
        };
        model.plan(&facts, &[role; ROLES], role);
        model
    }

    /// A later key is planned by the key model with the keys' correction:
    /// the first key's error damped by its weight, then each key's in full.
    #[test]
    fn later_keys_carry_the_last_keys_error() {
        let mut model = model_with_histogram();
        model.plan_key(10.);
        let step = 20.;
        let network = model.key_bits(step);
        model.learn_key(step, (2. * network) as u64, 0.3);
        model.plan_key(10.);
        let first = (model.key_bits(step) / network).ln();
        assert!((first - 0.3 * 2_f64.ln()).abs() < 1e-3, "{first}");
        model.learn_key(step, (0.5 * network) as u64, 0.3);
        model.plan_key(10.);
        let later = (model.key_bits(step) / network).ln();
        assert!((later - 0.5_f64.ln()).abs() < 1e-3, "{later}");
    }

    /// Stage 2's opening input counts a stream's inter pictures once, as
    /// the export does: the first eight after the stream's key count up, and
    /// the inter pictures after a later (periodic) key stay saturated.
    #[test]
    fn the_opening_count_runs_once_per_stream() {
        let mut model = model_with_histogram();
        let index = |model: &LearnedSizeModel| model.stage2.inter_index;
        model.plan_key(10.);
        let role = model.rows[PICTURE];
        let facts = PictureFacts {
            mc_sad: Some(2.),
            zero_motion_sad: Some(4.),
            ..PictureFacts::default()
        };
        let mut seen = Vec::new();
        for _ in 0..10 {
            model.plan(&facts, &[role; ROLES], role);
            seen.push(index(&model));
        }
        assert_eq!(seen[..9], [1, 2, 3, 4, 5, 6, 7, 8, 8]);
        model.plan_key(10.);
        for _ in 0..8 {
            model.plan(&facts, &[role; ROLES], role);
            assert_eq!(index(&model), MAX_INTER_INDEX);
        }
    }

    /// The split first layer gives the full network's answer.
    #[test]
    fn split_layer_matches_the_full_pass() {
        let model = model_with_histogram();
        let step = 24.;
        let mut x = [0_f32; INPUTS];
        x[LN_STEP] = 24_f32.ln();
        x[LN_MC_SAD] = 2.05_f32.ln();
        x[LN_ZERO_SAD] = 4.05_f32.ln();
        x[LN_SOURCE_CHANGE] = 3.05_f32.ln();
        x[LN_INTRA_VAR] = 201_f32.ln();
        x[LN_REF_STEP_RATIO] = (20_f32 / 24.).ln();
        x[LAYER] = 1.;
        x[CODEC] = 1.;
        x[LN_PIXELS] = (1280_f32 * 720.).ln();
        let bins = [100., 200., 300., 200., 100., 50., 30., 20.];
        for (i, b) in bins.iter().enumerate() {
            x[HISTOGRAM + i] = b / 1000.;
        }
        for (k, shift) in BELOW_STEP_SHIFTS.iter().enumerate() {
            x[BELOW_STEP + k] = model.below(24. * 2_f32.powi(-shift));
        }
        let mut full = B2;
        for (k, weights) in W1.iter().enumerate() {
            let sum: f32 = B1[k]
                + (0..INPUTS)
                    .map(|i| weights[i] * standardised(i, x[i]))
                    .sum::<f32>();
            full += W2[k] * sum.max(0.);
        }
        assert!((model.ln_bpp(0, step, model.ln_reference_step) - full).abs() < 1e-4);
    }

    #[test]
    fn below_interpolates_the_cumulative_histogram() {
        let model = model_with_histogram();
        // Cumulative shares 0.1, 0.3, 0.6, 0.8, 0.9, 0.95, 0.98 at 0.5..32.
        assert!((model.below(0.5) - 0.1).abs() < 1e-6);
        assert!((model.below(2_f32.sqrt()) - 0.45).abs() < 1e-6);
        assert!((model.below(0.125)).abs() < 1e-6);
        assert!((model.below(1000.) - 0.98).abs() < 1e-6);
    }

    #[test]
    fn correction_follows_the_log_error() {
        let mut model = model_with_histogram();
        let step = 30.;
        let forecast = model.bits(0, step);
        // The first observation sets the correction outright.
        model.learn(step, step, (forecast * 2.).round() as u64);
        model.publish();
        let corrected = model.bits(0, step);
        assert!((corrected / forecast - 2.).abs() < 1e-3);
        // Later ones move it by the EMA weight.
        model.learn(step, step, (corrected * 2.).round() as u64);
        model.publish();
        let moved = model.bits(0, step) / corrected;
        assert!((moved.ln() - f64::from(EMA_WEIGHT) * 2_f64.ln()).abs() < 1e-3);
        // Every row with the same inputs reads the same history.
        assert!((model.bits(1, step) / model.bits(PICTURE, step) - 1.).abs() < 1e-9);
        assert!(model.bits(0, 60.) < model.bits(0, 15.));
    }

    /// Past the fitted step range the forecast continues from the edge's
    /// value at no gentler than 1 ln bit per ln step, on both sides.
    #[test]
    fn past_the_fitted_range_the_forecast_falls_at_the_edge_slope() {
        let model = model_with_histogram();
        for (edge, outward) in [(HI[LN_STEP], 1_f64), (LO[LN_STEP], -1.)] {
            let edge = f64::from(edge).exp();
            let at = model.bits(0, edge);
            let just_past = model.bits(0, edge * (outward * 1e-4).exp());
            assert!((just_past / at - 1.).abs() < 1e-3, "{just_past} {at}");
            let doubled = model.bits(0, edge * (outward * 2_f64.ln()).exp());
            if outward > 0. {
                assert!(doubled <= at / 2. * (1. + 1e-4), "{doubled} {at}");
            } else {
                assert!(doubled >= at * 2. * (1. - 1e-4), "{doubled} {at}");
            }
        }
    }

    /// A role's margin is the cold one before it has learnt and falls with
    /// each first coding it learns from, whatever its error (the correction
    /// absorbs the error) and whether or not an input lay outside the
    /// fitted range; a key's is the cold one only where its variance lies
    /// outside the key fit's.
    #[test]
    fn the_margin_falls_with_each_observation() {
        let mut model = model_with_histogram();
        assert!((model.margin(PICTURE) - f64::from(COLD_MARGIN)).abs() < 1e-6);
        // A variance past the fitted range (ln 7.2): no wider when cold, and
        // its observations shrink it as any.
        let role = RoleInputs {
            temporal: 0,
            base: false,
            referenced: true,
        };
        let facts = PictureFacts {
            intra_variance: 1e5,
            mc_sad: Some(2.),
            zero_motion_sad: Some(4.),
            ..PictureFacts::default()
        };
        model.plan(&facts, &[role; ROLES], role);
        assert!((model.margin(PICTURE) - f64::from(COLD_MARGIN)).abs() < 1e-6);
        let mut held = model.margin(PICTURE);
        for miss in [5., 1., 1. / 5., 1., 1., 1.] {
            let bits = (model.bits(PICTURE, 30.) * miss).round() as u64;
            model.learn(30., 30., bits);
            model.publish();
            assert!(model.margin(PICTURE) < held, "{miss}");
            held = model.margin(PICTURE);
        }
        // One observation leaves about a third of the cold margin.
        let mut one = model_with_histogram();
        let bits = (one.bits(PICTURE, 30.) * 3.).round() as u64;
        one.learn(30., 30., bits);
        one.publish();
        let left = one.margin(PICTURE) / f64::from(COLD_MARGIN);
        assert!((0.2..0.4).contains(&left), "{left}");
        // A key's variance.
        model.plan_key(20.);
        assert_eq!(model.key_margin(), 0.);
        model.plan_key(1e4);
        assert!((model.key_margin() - f64::from(COLD_MARGIN)).abs() < 1e-6);
    }

    /// The history is keyed by the picture's structural inputs: a newly
    /// layered T0 picture does not read the history flat ordinary pictures
    /// warmed (it starts cold, from their last correction), and theirs is
    /// kept for when they return.
    #[test]
    fn a_new_structure_starts_its_own_history() {
        let mut model = model_with_histogram();
        for _ in 0..2 {
            let bits = (model.bits(PICTURE, 30.) * 2.).round() as u64;
            model.learn(30., 30., bits);
            model.publish();
        }
        let flat_margin = model.margin(PICTURE);
        assert!(flat_margin < f64::from(COLD_MARGIN));
        let flat = model.correction(PICTURE);
        let layered = RoleInputs {
            temporal: 0,
            base: true,
            referenced: true,
        };
        let facts = PictureFacts {
            mc_sad: Some(2.),
            zero_motion_sad: Some(4.),
            source_change_sad: Some(3.),
            intra_variance: 200.,
            reference_step: Some(20.),
            zero_sad_bins: Some([100, 200, 300, 200, 100, 50, 30, 20]),
        };
        model.plan(&facts, &[layered; ROLES], layered);
        assert!((model.margin(PICTURE) - f64::from(COLD_MARGIN)).abs() < 1e-6);
        assert!((model.correction(PICTURE) - flat).abs() < 1e-9);
        let bits = (model.bits(PICTURE, 30.) * 3.).round() as u64;
        model.learn(30., 30., bits);
        model.publish();
        // Back on the flat structure: its own history, still warm.
        let flat_inputs = RoleInputs {
            base: false,
            ..layered
        };
        model.plan(&facts, &[flat_inputs; ROLES], flat_inputs);
        assert!((model.margin(PICTURE) - flat_margin).abs() < 1e-9);
        assert!((model.correction(PICTURE) - flat).abs() < 1e-9);
    }

    /// Stage 2 adds its correction once a previous picture with the same
    /// structural inputs was coded and kept with a skip share; before, and
    /// after a picture kept without one, it adds nothing.
    #[test]
    fn stage2_corrects_from_the_previous_coded_picture() {
        let mut unmeasured = model_with_histogram();
        let mut measured = model_with_histogram();
        for (model, skip) in [(&mut unmeasured, None), (&mut measured, Some(0.4))] {
            assert_eq!(model.stage2_correction(PICTURE, 30., 0.), 0.);
            let bits = (model.bits(PICTURE, 30.) * 1.5).round() as u64;
            model.learn(30., 30., bits);
            model.publish();
            model.kept(1, skip);
        }
        let facts = PictureFacts {
            mc_sad: Some(2.5),
            zero_motion_sad: Some(4.),
            source_change_sad: Some(3.),
            intra_variance: 200.,
            reference_step: Some(30.),
            zero_sad_bins: Some([100, 200, 300, 200, 100, 50, 30, 20]),
        };
        let rows = measured.rows;
        for model in [&mut unmeasured, &mut measured] {
            model.plan(&facts, &rows[..ROLES].try_into().unwrap(), rows[PICTURE]);
        }
        let ratio = measured.bits(PICTURE, 30.) / unmeasured.bits(PICTURE, 30.);
        assert!((ratio - 1.).abs() > 1e-4, "{ratio}");
        assert_eq!(unmeasured.stage2_correction(PICTURE, 30., 0.), 0.);
    }

    /// The fewest bits a kept inter picture has taken is kept for the drop
    /// test; the forecasts are not floored by it.
    #[test]
    fn the_least_kept_picture_does_not_floor_the_forecast() {
        let mut model = model_with_histogram();
        let far = 1e5;
        let before = model.bits(PICTURE, far);
        assert!(before < 96.);
        model.kept(96, None);
        model.kept(120, None);
        assert_eq!(model.least_bits(), Some(96.));
        assert!((model.bits(PICTURE, far) - before).abs() < 1e-9);
    }
}
