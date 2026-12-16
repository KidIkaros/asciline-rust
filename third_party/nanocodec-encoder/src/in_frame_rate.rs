//! In-frame rate control: watch a frame's bits superblock by superblock
//! while it is coded, so a frame that would pass the buffer's re-code
//! ceiling lands inside it in one coding.
//!
//! Under the buffer bound (`rate.recode_overflow`, docs/handoff/rate-control.md
//! "Buffer as a hard bound") a frame past its room is coded again, coarser
//! (`LevelEngine::recode_quantizer`): static refinement bursts can cost
//! 30-100x their prediction, and each re-code is a whole further coding of
//! the frame (1.7-7.6 % of encode time at the fast and medium rungs,
//! 4-17 % on drone and static clips; census 2026-11-23 in the handoff).
//!
//! The frame's bits are predicted per superblock before coding (each
//! superblock's share from the analysis' complexity, blended with the last
//! frame's actual shares), and after each superblock the bits the entropy
//! coder has written (`CodecBackend::coded_bits`) are compared with that
//! prediction. Two uses, both always on where the codec has block-QP syntax
//! (not on spatial streams, whose layers share one buffer):
//!
//! - **Reactive steering**: when the projected total
//!   passes `rate.in_frame_aim` of the room, the superblocks after it are
//!   coded coarser, by at most `rate.in_frame_step_qp` per superblock and
//!   `rate.in_frame_max_qp` in all. Row steering of this kind was rejected
//!   as a re-code replacement before (docs/analysis/
//!   within-frame-rate-control-2026-11-14.md section 4.2: frames after a key
//!   kept their lower rows up to 12 QP coarser, worst-1 % PSNR-Y
//!   -1.5..-5.5 dB).
//! - **Proactive steering**:
//!   before the first superblock the frame's size is also predicted from the
//!   last frame of its kind (its bits per unit of complexity in each
//!   superblock, at its step); where the larger prediction passes the aim
//!   the whole frame starts evenly coarser by the offset that fits it, and
//!   superblocks then correct it by at most `rate.in_frame_correct_qp`
//!   either way.
//!
//! The steering offset rides on the block-quantizer path block AQ uses
//! (H.264 `mb_qp_delta`, HEVC/VVC `cu_qp_delta`, AV1/AV2 `delta_q`; VP9 codes
//! it only on frames with segmentation on), so λ follows it.

use crate::spatial::MAX_SPATIAL_LAYERS;
use nc_analysis::preanalysis::{BlockMoments, PreAnalysis};

use crate::aq::{bits_weight, cell_activity, cells_to_code};
use crate::params::RateParams;
use crate::qp_cadence::QP_UNITS_PER_OCTAVE;

/// Side of a pre-analysis cell (8x8 luma), log2.
const CELL_LOG2: u8 = 3;

/// Share of the aim a frame's larger prediction (rate control's, or the
/// last frame of its kind's) must reach for the frame to be watched (and
/// steered) at all. Far below it the watch is skipped: its per-superblock
/// reading of the coder cost HEVC fast 1.6 % of its instructions in
/// pricing alone (callgrind, 2026-11-23), and a steered AV1 frame codes a
/// `delta_q` symbol in every superblock (with every frame steered the
/// screens' clips that never re-code lost +0.3..+0.8 % J, `nceval.quick`
/// probe, bodycam and lowlight, 2026-11-23).
const WATCH_ARMING: f64 = 0.5;

/// Fewest watched units a frame needs to be steered: steering acts on the
/// units after the one that shows the overshoot, so a picture of a few
/// superblocks gains nothing, yet still codes block-QP syntax. On the
/// 128x64 starved-key test (`static_recovery`, AV1 veryfast, two units) the
/// syntax alone, with no offset ever moved, coded the starved key 10 %
/// smaller at qindex 177, its re-code stopped a step finer, and the
/// recovery frame after it lost 1.15 dB.
const STEER_MIN_UNITS: usize = 8;

/// log2 of the smallest superblock watched on its own: smaller ones (H.264
/// macroblocks) are watched a row at a time. Per macroblock the watch cost
/// H.264 medium 0.95 % of its instructions (`end_superblock` and `begin`,
/// callgrind, 150 frames of 720p, 2026-11-23).
const WATCH_MIN_LOG2: u8 = 6;

/// Whether superblocks of side `1 << superblock_log2` are watched a row at
/// a time ([`WATCH_MIN_LOG2`]) rather than one by one.
pub(crate) fn watches_rows(superblock_log2: u8) -> bool {
    superblock_log2 < WATCH_MIN_LOG2
}

/// The watched units of a `width` x `height` picture of superblocks of
/// side `1 << superblock_log2`, as `(columns, rows)`: one column of whole
/// rows where [`watches_rows`].
pub(crate) fn watch_grid(width: usize, height: usize, superblock_log2: u8) -> (usize, usize) {
    let side = 1 << superblock_log2;
    let rows = height.div_ceil(side);
    if watches_rows(superblock_log2) {
        (1, rows)
    } else {
        (width.div_ceil(side), rows)
    }
}

/// Largest offset, in QP units, a stream's first key heading under its
/// prediction is steered finer by: smaller than the coarser side's
/// `rate.in_frame_max_qp`, as a finer offset on a noisy early reading can
/// itself cause the overshoot the coarser side then corrects.
const KEY_FINER_MAX_QP: f64 = 4.;

/// Share of a first key's predicted bits that must be coded before it is
/// steered finer: the early projection reads few superblocks.
const KEY_FINER_AFTER_SHARE: f64 = 0.25;

/// Key frames and inter frames keep their own shares: a key's bits follow
/// its texture, an inter frame's its motion error.
const KINDS: usize = 2;

/// How a frame is steered (`rate.in_frame_*`).
#[derive(Debug, Clone, Copy)]
struct Steer {
    /// Share of the buffer room the projection must stay under.
    aim: f64,
    /// Largest offset, in QP units.
    max_qp: f64,
    /// Largest change of the offset after one superblock, in QP units.
    step_qp: f64,
    /// Bits-versus-step slope that turns a projected overshoot into QP units.
    exponent: f64,
    /// With proactive steering, how far superblocks may move the starting
    /// offset, in QP units; reactive steering moves it within `[0, max_qp]`.
    proactive_correction: Option<f64>,
    /// Whether a coding heading under its prediction is steered finer
    /// toward it ([`KEY_FINER_MAX_QP`], a stream's first key).
    finer_to_plan: bool,
}

/// The settings of [`InFrameRate`].
#[derive(Debug, Clone, Copy)]
struct Settings {
    steer: Steer,
    /// Weight of the last frame's actual shares against the analysis'
    /// complexity shares.
    history: f64,
    /// Share of the room the projection aims under (`rate.in_frame_aim`).
    aim: f64,
    /// Bits-versus-step slope of the predictions (`rate.in_frame_exponent`).
    exponent: f64,
}

/// The last coded frame of a kind: what the next one's prediction reads.
#[derive(Debug, Default)]
struct Past {
    /// Actual bits of each superblock.
    bits: Vec<f64>,
    /// Their sum, taken once when the coding finished: every watch test of
    /// the frames after it reads it.
    total: f64,
    /// Analysis complexity of each superblock.
    weights: Vec<f64>,
    /// The frame's quantizer step.
    step: f64,
}

/// What a coding of a frame starts from ([`InFrameRate::begin`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameStart {
    pub key: bool,
    /// Whether its blocks may be coded off its quantizer (`FramePlan::block_qp`).
    pub steerable: bool,
    /// Watched units in the frame ([`watch_grid`]; 0: not watched).
    pub units: usize,
    /// Rate control's predicted bits for the coding.
    pub predicted: f64,
    /// Bits the frame may take before it is re-coded.
    pub room: f64,
    /// The frame quantizer's step.
    pub step: f64,
    /// The coder's position before the first superblock.
    pub start: f64,
}

/// One coding's state.
#[derive(Debug)]
struct Coding {
    /// The spatial layer and kind (inter, key) of the frame.
    layer: usize,
    kind: usize,
    /// Watched units in the frame.
    units: usize,
    /// Predicted share of the frame's bits by the end of each superblock;
    /// empty when the coding is not steered (nothing reads it then).
    cumulative: Vec<f64>,
    /// Predicted bits of the frame at the starting offset.
    predicted: f64,
    room: f64,
    step: f64,
    weights: Vec<f64>,
    /// The coder's position when the frame started, and at the end of the
    /// last finished superblock.
    start: f64,
    last: f64,
    /// Actual bits of each finished superblock.
    bits: Vec<f64>,
    /// The offset the next blocks take, and the one the frame started at,
    /// in QP units.
    offset: f64,
    initial: f64,
    /// How this coding is steered (`None`: only watched, its bits the
    /// history of the next frame of its kind).
    steer: Option<Steer>,
    /// Whether its offset changed the quantizer any leaf was coded at
    /// ([`Self::note_steered_leaf`], told by the encoder after the native
    /// rounding and the backend's projection): a requested offset that
    /// rounds to the same quantizer acted on nothing.
    steered: bool,
}

/// In-frame rate control of one encoder (see the module doc).
#[derive(Debug)]
pub(crate) struct InFrameRate {
    settings: Settings,
    /// The last coded frame of each kind (inter, key) in each spatial layer: a
    /// layer's pictures are predicted from its own, never from another layer's
    /// of another size.
    past: [[Past; KINDS]; MAX_SPATIAL_LAYERS],
    /// The spatial layer of the frames being coded ([`Self::set_layer`]).
    layer: usize,
    /// The finished coding of the frame being coded, kept as its kind's `past` only when the
    /// frame is committed ([`Self::commit`]): a discarded coding (a re-code, the recode
    /// contract's trial) must not become the history its own later codings are steered by.
    finished: Option<(usize, usize, Past)>,
    /// The analysis complexity of each superblock of the frame being coded
    /// ([`Self::set_frame_weights`]).
    weights: Vec<f64>,
    coding: Option<Coding>,
    /// Whether the last finished coding steered any blocks
    /// ([`Self::steered`]).
    last_steered: bool,
}

impl InFrameRate {
    /// The control `params` configure.
    pub(crate) fn new(params: &RateParams) -> Self {
        Self {
            settings: Settings {
                steer: Steer {
                    aim: f64::from(params.in_frame_aim),
                    max_qp: f64::from(params.in_frame_max_qp),
                    step_qp: f64::from(params.in_frame_step_qp),
                    exponent: f64::from(params.in_frame_exponent),
                    proactive_correction: Some(f64::from(params.in_frame_correct_qp)),
                    finer_to_plan: false,
                },
                history: f64::from(params.in_frame_history),
                aim: f64::from(params.in_frame_aim),
                exponent: f64::from(params.in_frame_exponent),
            },
            past: Default::default(),
            layer: 0,
            finished: None,
            weights: Vec::new(),
            coding: None,
            last_steered: false,
        }
    }

    /// The frame about to be coded is not watched: its codings, should a
    /// re-code be watched after all, share the frame's bits equally.
    pub(crate) fn clear_frame_weights(&mut self) {
        self.weights.clear();
    }

    /// The frame about to be coded has these superblock complexities
    /// ([`superblock_weights`]), read by every coding of it.
    pub(crate) fn set_frame_weights(&mut self, weights: Vec<f64>) {
        self.weights = weights;
    }

    /// Whether a frame (`key` or inter) with rate control's `predicted` bits
    /// and `room`, planned at `step`, is watched: its larger prediction
    /// (rate control's, or the last watched frame of its kind's bits at this
    /// step, [`past_frame_size`]) comes within [`WATCH_ARMING`] of the aim;
    /// and always a key with no key before it to read ([`Past::step`] 0, a
    /// stream's first): its only prediction is rate control's, and where
    /// that under-reads, the key, the costliest picture, was coded again.
    /// Keys were once never watched, as planned loans the key cap sizes
    /// near its room; measured with the learned size model and steering
    /// on, medium, 150 frames (key codings, instructions against the
    /// retired source-change size model unwatched, key PSNR-Y):
    /// AV1 `pool_drone_rounda_roundabouthd_c004` 849k 2 -> 1, +8.2 % ->
    /// -0.8 %, 40.56 -> 41.30 dB; VVC `pool_static_antare_cart_shouting_fixed_10`
    /// 462k 2 -> 1, +8.5 % -> +4.6 %, 31.86 -> 32.71 dB, and under the
    /// source-change model 2 -> 1 as well; keys on target (AV1 `pool_in_to_tree_pristine`,
    /// `external_otw_portrait_crowd_1080p`) watched with no offset moved.
    /// It reads no superblock weights, so a frame that is not watched costs
    /// none ([`superblock_weights`] is computed only for watched frames).
    pub(crate) fn watches(&self, key: bool, (predicted, room): (f64, f64), step: f64) -> bool {
        if !room.is_finite() {
            return false;
        }
        let past = &self.past[self.layer][usize::from(key)];
        if key && past.step <= 0. {
            return true;
        }
        let from_past = past_frame_size(past, step, self.settings.exponent);
        predicted.max(from_past) > WATCH_ARMING * self.settings.aim * room
    }

    /// Whether a frame [`Self::watches`] of `units` watched units is also
    /// steered (at least [`STEER_MIN_UNITS`]; its blocks then carry
    /// block-QP syntax, `FramePlan::block_qp`).
    pub(crate) fn steers_watched(
        &self,
        key: bool,
        bounds: (f64, f64),
        step: f64,
        units: usize,
    ) -> bool {
        units >= STEER_MIN_UNITS && self.watches(key, bounds, step)
    }

    /// The size a coding of `bits` at `from_step` predicts for a coding at
    /// `step`, under the predictions' bits-versus-step slope
    /// (`rate.in_frame_exponent`).
    pub(crate) fn size_at_step(&self, bits: f64, from_step: f64, step: f64) -> f64 {
        if from_step <= 0. || step <= 0. {
            return 0.;
        }
        bits * (from_step / step).powf(self.settings.exponent)
    }

    /// The frame about to be coded is not watched ([`Self::watches`]).
    pub(crate) fn skip_frame(&mut self) {
        self.coding = None;
    }

    /// Whether a coding is being watched.
    pub(crate) fn watching(&self) -> bool {
        self.coding.is_some()
    }

    /// Start watching a coding of a frame. Without a finite room there is
    /// nothing to watch for, and the frame codes as without this control.
    pub(crate) fn begin(&mut self, frame: &FrameStart) {
        self.coding = None;
        self.last_steered = false;
        let units = frame.units;
        if self.weights.len() != units {
            self.weights = vec![1.; units];
        }
        if units == 0 || !frame.room.is_finite() || frame.room <= 0. || frame.predicted <= 0. {
            return;
        }
        let kind = usize::from(frame.key);
        let past = &self.past[self.layer][kind];
        let blend = if past.bits.len() == units {
            self.settings.history
        } else {
            0.
        };
        // A key with no key before it has no past to start a proactive
        // offset from, and its prediction is the one that missed: it is
        // steered reactively, from the frame's quantizer up to the largest
        // offset, rather than within the proactive band around a start of
        // 0 (`rate.in_frame_correct_qp`, 2 QP: a first key that overshot
        // 1.8x reached it and was still coded again, VVC medium
        // `pool_drone_rounda_roundabouthd_c004` 566k).
        let reactive = frame.key && past.step <= 0.;
        let steer = (frame.steerable && units >= STEER_MIN_UNITS)
            .then_some(self.settings.steer)
            .map(|steer| Steer {
                proactive_correction: steer.proactive_correction.filter(|_| !reactive),
                finer_to_plan: reactive,
                ..steer
            });
        let cumulative = if steer.is_some() {
            cumulative_shares(&self.weights, past, blend)
        } else {
            Vec::new()
        };
        let (initial, predicted) = match steer {
            Some(steer) if steer.proactive_correction.is_some() => {
                let from_past = past_size(past, &self.weights, frame.step, steer.exponent);
                let predicted = frame.predicted.max(from_past.unwrap_or(0.));
                let fits = steer.aim * frame.room;
                let offset = qp_for_ratio(predicted / fits, steer.exponent).clamp(0., steer.max_qp);
                (offset, predicted * ratio_for_qp(offset, steer.exponent))
            }
            _ => (0., frame.predicted),
        };
        self.coding = Some(Coding {
            layer: self.layer,
            kind,
            units,
            cumulative,
            predicted,
            room: frame.room,
            step: frame.step,
            weights: self.weights.clone(),
            start: frame.start,
            last: frame.start,
            bits: Vec::with_capacity(units),
            offset: initial,
            initial,
            steer,
            steered: false,
        });
    }

    /// The offset, in QP units, the blocks coded next take (0 when idle).
    pub(crate) fn offset_qp(&self) -> f64 {
        self.coding.as_ref().map_or(0., |c| c.offset)
    }

    /// Superblock `unit` (in coding order) is coded and the coder stands at
    /// `coded` bits: with steering, move the offset towards what keeps the
    /// projected frame under the aim.
    pub(crate) fn end_superblock(&mut self, unit: usize, coded: f64) {
        let Some(c) = self.coding.as_mut() else {
            return;
        };
        c.bits.push((coded - c.last).max(0.));
        c.last = coded;
        let Some(steer) = c.steer else {
            return;
        };
        let done_share = c.cumulative.get(unit).copied().unwrap_or(1.);
        let spent = coded - c.start;
        if done_share <= 0. || done_share >= 1. {
            return;
        }
        let pace = (spent / (done_share * c.predicted)).max(f64::MIN_POSITIVE);
        let projected_rest = (1. - done_share) * c.predicted * pace;
        let allowed_rest = steer.aim * c.room - spent;
        let wanted = if allowed_rest <= 0. {
            steer.max_qp
        } else {
            qp_for_ratio(projected_rest / allowed_rest, steer.exponent)
        };
        // Reactive: only the overshoot steers, and under the aim the offset
        // relaxes towards the frame's quantizer, never finer. Proactive:
        // within a small band around the starting offset.
        let (low, high) = match steer.proactive_correction {
            Some(band) => (
                (c.initial - band).max(0.),
                (c.initial + band).min(steer.max_qp),
            ),
            None => (0., steer.max_qp),
        };
        // A first key under the aim and, once a share of it is coded, under
        // its prediction is steered finer toward the prediction, by at most
        // KEY_FINER_MAX_QP; heading over the prediction (yet under the
        // aim) it holds its offset; over the aim the coarser side acts.
        // Its target is the prediction or the aim, whichever is less: a
        // prediction above the room steered toward itself past the aim
        // (prediction 1,200 bits, room 1,000, aim 0.9, 400 spent at 45.5 %
        // of the weight: 879 projected, then -1 QP projected about 1,004;
        // review 2026-12-09, finding 4).
        let target = c.predicted.min(steer.aim * c.room);
        let finer = steer.finer_to_plan && wanted <= 0. && spent >= KEY_FINER_AFTER_SHARE * target;
        let (wanted, low, high) = if finer {
            let planned_rest = target - spent;
            let to_plan = if planned_rest > 0. {
                qp_for_ratio(projected_rest / planned_rest, steer.exponent)
            } else {
                steer.max_qp
            };
            (to_plan, -KEY_FINER_MAX_QP, c.offset.max(0.))
        } else {
            (wanted, low, high)
        };
        c.offset = (c.offset + wanted.clamp(-steer.step_qp, steer.step_qp)).clamp(low, high);
    }

    /// The coding's offset changed the quantizer a leaf was coded at.
    pub(crate) fn note_steered_leaf(&mut self) {
        self.set_coding_steered(true);
    }

    /// Whether the coding in progress has steered a leaf so far: a trial's
    /// part of it is undone with the trial (`engine_trial.rs`).
    pub(crate) fn coding_steered(&self) -> bool {
        self.coding.as_ref().is_some_and(|c| c.steered)
    }

    /// Put back [`Self::coding_steered`] as a trial's mark or kept state had it.
    pub(crate) fn set_coding_steered(&mut self, steered: bool) {
        if let Some(c) = self.coding.as_mut() {
            c.steered = steered;
        }
    }

    /// Whether the last finished coding steered any leaf to another
    /// quantizer ([`Self::note_steered_leaf`]): its part
    /// of the coding's realised block ratio need not repeat on a re-code
    /// (`Attempt::steered`).
    pub(crate) fn steered(&self) -> bool {
        self.last_steered
    }

    /// The coding is done: hold its bits until the frame is committed (the last coding of a
    /// frame is the one kept). An unwatched or incomplete coding holds nothing, so that an
    /// earlier, discarded coding of the same frame is never what [`Self::commit`] keeps.
    pub(crate) fn finish(&mut self) {
        self.last_steered = self.coding.as_ref().is_some_and(|c| c.steered);
        self.finished = self
            .coding
            .take()
            .filter(|c| c.bits.len() == c.units)
            .map(|c| {
                let past = Past {
                    total: c.bits.iter().sum(),
                    bits: c.bits,
                    weights: c.weights,
                    step: c.step,
                };
                (c.layer, c.kind, past)
            });
    }

    /// The frame is committed: its kept coding's bits become the history of its kind, for the
    /// next frame of that kind.
    pub(crate) fn commit(&mut self) {
        if let Some((layer, kind, past)) = self.finished.take() {
            self.past[layer][kind] = past;
        }
    }

    /// The frames coded next are spatial layer `layer`'s (0 on a single-layer
    /// stream).
    pub(crate) fn set_layer(&mut self, layer: u8) {
        self.layer = usize::from(layer).min(MAX_SPATIAL_LAYERS - 1);
    }
}

/// The size `past` predicts for a frame of superblock complexity `weights`
/// at `step`: each superblock at the past frame's bits per unit of
/// complexity in it, scaled by the step ratio under `exponent` (`None`
/// when the layouts differ).
fn past_size(past: &Past, weights: &[f64], step: f64, exponent: f64) -> Option<f64> {
    if past.bits.len() != weights.len() || past.step <= 0. || step <= 0. {
        return None;
    }
    let units = past.bits.iter().zip(&past.weights).zip(weights);
    let at_past_step: f64 = units
        .filter(|&((_, &before), _)| before > 0.)
        .map(|((&bits, &before), &now)| bits * now / before)
        .sum();
    Some(at_past_step * (past.step / step).powf(exponent))
}

/// The size `past` predicts for a frame at `step`: its bits, scaled by the
/// step ratio under `exponent` (0 without a past frame).
fn past_frame_size(past: &Past, step: f64, exponent: f64) -> f64 {
    if past.step <= 0. || step <= 0. {
        return 0.;
    }
    past.total * (past.step / step).powf(exponent)
}

/// QP units that scale a frame's bits down by `ratio` under `exponent`.
fn qp_for_ratio(ratio: f64, exponent: f64) -> f64 {
    QP_UNITS_PER_OCTAVE / exponent * ratio.log2()
}

/// The bits ratio an offset of `qp` units gives under `exponent`.
fn ratio_for_qp(qp: f64, exponent: f64) -> f64 {
    (-qp * exponent / QP_UNITS_PER_OCTAVE).exp2()
}

/// The expected-bits weight of each watched unit (a [`watch_grid`] of
/// superblocks of side `1 << superblock_log2`, `columns` x `rows`, raster
/// order): the sum of its cells' block AQ weights (`aq::bits_weight`) of
/// their motion error, or of their spatial detail in a `key` (coded
/// without reference), or equal weights without an analysis. One pass over
/// the cell rows with no per-cell index arithmetic (with a division and a
/// clamp per cell it cost 0.6 M instructions a 720p frame, 1.1-1.5 % of the
/// encode).
pub(crate) fn superblock_weights(
    pre: Option<&PreAnalysis>,
    (columns, rows): (usize, usize),
    superblock_log2: u8,
    key: bool,
) -> Vec<f64> {
    let units = columns * rows;
    let Some(pre) = pre.filter(|p| p.cols() > 0) else {
        return vec![1.; units];
    };
    let mut weights = vec![0.; units];
    let shift = superblock_log2.saturating_sub(CELL_LOG2);
    let cells_per_unit = if columns == 1 { pre.cols() } else { 1 << shift };
    let mut cell_weights = cells_to_code(pre).map(|(moments, zero)| {
        bits_weight(if key {
            cell_activity_spatial(moments)
        } else {
            cell_activity(moments, zero)
        })
    });
    for cell_row in 0..pre.rows() {
        let row = (cell_row >> shift).min(rows - 1);
        let units = &mut weights[row * columns..(row + 1) * columns];
        let mut row_weights = cell_weights.by_ref().take(pre.cols());
        for unit in units.iter_mut() {
            if row_weights.len() == 0 {
                break;
            }
            let sum: f32 = row_weights.by_ref().take(cells_per_unit).sum();
            *unit += f64::from(sum);
        }
        // Cells past the last unit count nowhere; the next row starts at
        // its own first cell.
        row_weights.for_each(drop);
    }
    weights
}

/// A key's cell activity: its spatial detail (a key has no reference).
fn cell_activity_spatial(moments: BlockMoments) -> f32 {
    moments.sum_sq_dev as f32
}

/// `weights` scaled to sum to 1 (equal shares when they sum to nothing).
/// The predicted share of a frame's bits by the end of each unit: each
/// unit's share of the complexity `weights` (equal shares when they sum to
/// 0), blended by `blend` with its share of the `past` frame's bits. Written
/// in one pass, with the operations of the separate normalisation it
/// replaced in the same order, so the shares are bit-identical.
fn cumulative_shares(weights: &[f64], past: &Past, blend: f64) -> Vec<f64> {
    let weight_total: f64 = weights.iter().sum();
    let equal = 1. / weights.len() as f64;
    let mut total = 0.;
    weights
        .iter()
        .enumerate()
        .map(|(unit, &weight)| {
            let c = if weight_total > 0. {
                weight / weight_total
            } else {
                equal
            };
            let share = past.bits.get(unit).map_or(0., |b| b / past.total.max(1.));
            total += blend * share + (1. - blend) * c;
            total
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn control() -> InFrameRate {
        InFrameRate::new(&RateParams::default())
    }

    fn frame(weights: &[f64], predicted: f64, room: f64) -> FrameStart {
        FrameStart {
            key: false,
            steerable: true,
            units: weights.len(),
            predicted,
            room,
            step: 10.,
            start: 0.,
        }
    }

    /// A stream's first key is always watched, even far under its room.
    #[test]
    fn a_first_key_is_always_watched() {
        let r = control();
        assert!(r.watches(true, (1000., 4000.), 10.));
    }

    /// A stream's first key predicted above its room and running under the
    /// aim is steered finer only toward the aim, never past it: after every
    /// superblock the projection at the offset reached stays under the aim
    /// (review 2026-12-09, finding 4: prediction 1,200, room 1,000, aim
    /// 0.9, 400 bits at 45.5 % of the weight; toward the prediction its
    /// projection reached about 1,004).
    #[test]
    fn a_first_key_steered_finer_stays_under_its_aim() {
        let mut r = control();
        let (units, predicted, room) = (11_u32, 1200., 1000.);
        let aim = f64::from(RateParams::default().in_frame_aim);
        let exponent = f64::from(RateParams::default().in_frame_exponent);
        r.begin(&FrameStart {
            key: true,
            ..frame(&[1.; 11], predicted, room)
        });
        assert!(r.watching());
        // Nothing coded in the first four superblocks (no finer step before
        // a quarter of the target), then 400 bits at 5/11 of the weight:
        // projected 880, under the aim of 900.
        for unit in 0..4 {
            r.end_superblock(unit, 0.);
        }
        r.end_superblock(4, 400.);
        let done = 5. / f64::from(units);
        let rest = (1. - done) * predicted * (400. / (done * predicted));
        let projected = 400. + rest * ratio_for_qp(r.offset_qp(), exponent);
        assert!(r.offset_qp() < 0., "under its aim the key is steered finer");
        assert!(
            projected <= aim * room * (1. + 1e-9),
            "projected {projected:.0}"
        );
    }

    #[test]
    fn a_frame_on_its_prediction_keeps_offset_zero() {
        let mut r = control();
        r.begin(&frame(&[1.; 4], 1000., 4000.));
        for unit in 0..4 {
            r.end_superblock(unit, 250. * (unit + 1) as f64);
            assert_eq!(r.offset_qp(), 0.);
        }
    }

    #[test]
    fn a_burst_past_its_room_is_coded_coarser_superblock_by_superblock() {
        let mut r = control();
        r.begin(&frame(&[1.; 8], 1000., 4000.));
        // Ten times its prediction: the projection passes the room.
        r.end_superblock(0, 1250.);
        let first = r.offset_qp();
        assert!(first > 0.);
        r.end_superblock(1, 2500.);
        assert!(r.offset_qp() > first);
        assert!(r.offset_qp() <= f64::from(RateParams::default().in_frame_max_qp));
    }

    #[test]
    fn a_discarded_coding_is_not_the_history_its_frame_is_steered_by() {
        // The recode contract (`CodecBackend::RECODE`, `debug.recode_identity`): coding a frame
        // once more must start from the same history. A first coding that is discarded (here
        // a huge trial) leaves the next coding of the frame as the first one started.
        let coded = |trial: bool| {
            let mut r = control();
            r.begin(&frame(&[1.; 8], 1000., 1e6));
            for unit in 0..8 {
                r.end_superblock(unit, 1000. * (unit + 1) as f64);
            }
            r.finish();
            r.commit();
            if trial {
                r.begin(&frame(&[1.; 8], 1000., 4000.));
                for unit in 0..8 {
                    r.end_superblock(unit, 1e5 * (unit + 1) as f64);
                }
                r.finish();
            }
            r.begin(&frame(&[1.; 8], 1000., 4000.));
            r.offset_qp()
        };
        assert_eq!(coded(true), coded(false));
    }

    #[test]
    fn a_discarded_coding_is_not_kept_when_the_kept_one_is_unwatched() {
        // A watched first coding that is re-coded, the re-code not watched (`skip_frame`): the
        // frame commits no history, not the discarded coding's.
        let history = |recoded: bool| {
            let mut r = control();
            r.begin(&frame(&[1.; 8], 1000., 1e6));
            for unit in 0..8 {
                r.end_superblock(unit, 1e5 * (unit + 1) as f64);
            }
            r.finish();
            if recoded {
                r.skip_frame();
                r.finish();
            }
            r.commit();
            r.past[0][0].bits.clone()
        };
        assert_eq!(history(false).len(), 8);
        assert_eq!(history(true), [] as [f64; 0]);
    }

    #[test]
    fn proactive_steering_starts_evenly_coarser_from_the_last_frame() {
        let mut r = control();
        // The last frame took 8000 bits at the same step and complexity.
        r.begin(&frame(&[1.; 8], 1000., 1e6));
        for unit in 0..8 {
            r.end_superblock(unit, 1000. * (unit + 1) as f64);
        }
        r.finish();
        r.commit();
        r.begin(&frame(&[1.; 8], 1000., 4000.));
        let start = r.offset_qp();
        assert!(start > 0.);
        // Superblocks move it at most the correction band.
        r.end_superblock(0, 1e5);
        assert!(r.offset_qp() <= start + f64::from(RateParams::default().in_frame_correct_qp));
    }

    #[test]
    fn a_picture_of_a_few_superblocks_is_not_steered() {
        let mut r = control();
        r.begin(&frame(&[1.; 2], 1000., 4000.));
        r.end_superblock(0, 1e5);
        assert_eq!(r.offset_qp(), 0.);
    }

    #[test]
    fn without_a_room_nothing_is_steered() {
        let mut r = control();
        r.begin(&frame(&[1.; 8], 1000., f64::INFINITY));
        r.end_superblock(0, 1e9);
        assert_eq!(r.offset_qp(), 0.);
    }
}
