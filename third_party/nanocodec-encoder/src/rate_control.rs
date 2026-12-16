//! Low-delay frame-level rate control: actual packet feedback and a virtual VBV.
//!
//! The target is a long-term line (the debit term, `budget.rs`): the debt
//! (bits spent over the target line) beyond a key's scheduled loan is repaid,
//! and keys' loans are repaid within `rate.key_repay_seconds`, so the
//! average over windows longer than that horizon lands at or under the
//! target. Single frames and seconds may exceed it (keys, static refinement
//! bursts) within the strict-CBR buffer's re-code ceiling
//! (`rate.recode_overflow`).
//! The guarantee and its measurements: `docs/handoff/rate-control.md`,
//! "Target as a long-term ceiling".
//!
//! No padding, lookahead or re-encoding is performed. Bounds and scene cuts can
//! make a requested rate unattainable; counters expose that fact. With
//! [`RateControlConfig::frame_drop`] the encoder skips inter frames that would
//! overflow the buffer even at the maximum quantizer ([`LevelEngine::should_drop`]).
//! With `rate.loss_aware` (default off), loss-aware CBR (`loss_rate.rs`) caps
//! frame sizes for arrival over a lossy packet link.
use crate::loss_rate::LossRateControl;
use crate::params::RateParams;
use crate::qp_cadence::{CadenceRole, LayerLadder, MotionHint, QpCadence};
use crate::quality_cap::QualityFloor;
use crate::reference_refinement::RefineTools;
use crate::skip_budget::SkipBudget;
use crate::still_rate::StillRate;
use crate::still_refine::KeyQuality;
use crate::{FrameRate, StreamRate};
use key_budget::{KeyCaps, KeySchedule, ToldToKey};
use size_model::LearnedSizeModel;
use std::fmt;
pub mod api;
pub(crate) mod block_terms;
mod budget;
pub(crate) mod default_controller;
mod feedback;
mod fixed_share;
mod frame_plan;
mod key_budget;
mod levels;
pub(crate) mod max_step;
pub(crate) use levels::RunningStillness;
mod misprediction;
mod rtc;
pub(crate) mod size_model;
pub mod traced;
pub use fixed_share::FixedShare;
pub(crate) use misprediction::MispredictionWatch;
pub use misprediction::{MISPREDICTION_FRAMES_KEPT, MispredictionSummary, RateMisprediction};
pub use rtc::RtcRateControl;

/// Runtime target and low-delay controller tuning; quantizer bounds are actual QP/qindex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateControlConfig {
    /// Long-term encoded packet bitrate, in bits/second.
    pub target_bps: u64,
    /// Peak drain rate; `None` allows twice the target, with VBV headroom for keys.
    pub peak_bps: Option<u64>,
    /// Virtual decoder buffer duration in milliseconds.
    pub buffer_ms: u32,
    /// The decoder buffer's fullness when the stream starts, in
    /// milliseconds at the target rate (`--buffer-initial-ms`): the receiver
    /// waits until this much has arrived before it decodes, so the first
    /// frames may send this much ahead of the drain (x264 `--vbv-init`, SVT,
    /// libvpx and libaom `--buf-initial-sz`). The encoder's buckets start
    /// with the rest of the buffer taken, `buffer_ms` less this, and every
    /// bound on them (the budgets, the re-code ceiling, the first key's cap)
    /// sees it. `None`: the buffer starts full (the buckets empty), as
    /// before this setting, which is `Some(buffer_ms)`.
    pub buffer_initial_ms: Option<u32>,
    /// Minimum actual QP/qindex; `None` uses the codec minimum.
    pub min_quantizer: Option<u32>,
    /// Maximum actual QP/qindex; `None` uses the codec maximum.
    pub max_quantizer: Option<u32>,
    /// Maximum native quantizer change between inter frames; defaults to4QP/20AV1indices.
    /// Keys use their own budget/model directly within the actual QP bounds.
    /// Live explicit bound changes take priority over this movement limit.
    pub max_step: Option<u32>,
    /// Keyframe budget relative to an inter frame, amortized over the GOP.
    pub keyframe_boost: f64,
    /// Skip (emit nothing for) an inter frame whose predicted size at the
    /// maximum quantizer would overflow the buffer: the only way to hold an
    /// unreachable target. Off by default.
    pub frame_drop: bool,
    /// Hold every frame inside one buffer drained at the target, the rule a
    /// hard VBV keeps: the re-code ceiling becomes [`STRICT_RECODE_CEILING`]
    /// for keys and inter frames whatever `rate.recode_overflow` says. Off by
    /// default, where the ceiling tolerates short overflows the way the
    /// reference encoders' worst points do (docs/handoff/rate-control.md,
    /// "Buffer as a hard bound (0.6.1)").
    pub strict_buffer: bool,
    /// The quality-for-compute exchange rate the default controller's
    /// per-section choices weigh their predicted quality and instruction
    /// changes with: per cent of quality one per cent of instructions is
    /// worth (the structure choice now; the per-section tool selection
    /// reads the same rate). Higher asks for cheaper sections. `None`: the
    /// preset's own (`rate.compute_weight`, its rung's front slope). Taken
    /// at the next section boundary; changeable on a live encoder.
    pub compute_weight: Option<f64>,
}
/// Default [`RateControlConfig::buffer_ms`].
pub const DEFAULT_BUFFER_MS: u32 = 1000;
/// EWMA weight of the RTC controller's per-cycle model feedback
/// (`rtc/cycle.rs`).
const MODEL_SMOOTHING: f64 = 0.25;
/// The exponent of a picture's bits in its step that a mix of block offsets
/// is weighed at, to one effective offset (`block_terms/price.rs`), and that
/// the RTC controller's models assume.
pub(crate) const RATE_EXPONENT: f64 = 1.1;

impl RateControlConfig {
    /// Construct a low-delay target with a 1 s buffer, the size the browser
    /// panels and every measurement use; all settings remain adjustable.
    /// The earlier 500 ms default had no recorded reason and made CLI and
    /// C API runs differ from measured ones: AV2's inter re-code ceiling
    /// (then 1.1 buffers) re-coded 17-26 of 150 frames on `crowd_mot20_02`
    /// at 600 kbps with 500 ms, none with 1000 ms.
    #[must_use]
    pub const fn new(target_bps: u64) -> Self {
        Self {
            target_bps,
            peak_bps: None,
            buffer_ms: DEFAULT_BUFFER_MS,
            buffer_initial_ms: None,
            min_quantizer: None,
            max_quantizer: None,
            max_step: None,
            keyframe_boost: 8.,
            frame_drop: false,
            strict_buffer: false,
            compute_weight: None,
        }
    }

    /// The peak drain rate: `peak_bps`, else twice the target.
    #[must_use]
    pub const fn peak_rate_bps(&self) -> u64 {
        match self.peak_bps {
            Some(peak) => peak,
            None => self.target_bps.saturating_mul(2),
        }
    }

    /// The peak rate and buffer size the stream's level must allow (the
    /// buffer at the target rate, as rate control sizes it).
    #[must_use]
    pub const fn stream_rate(&self) -> StreamRate {
        StreamRate {
            peak_bps: self.peak_rate_bps(),
            buffer_bits: self.target_bps.saturating_mul(self.buffer_ms as u64) / 1000,
        }
    }
}
/// The re-code ceiling of [`RateControlConfig::strict_buffer`], in buffers.
pub const STRICT_RECODE_CEILING: f64 = 1.;
/// The re-code ceiling a frame is held to: `ceiling` (a `rate.recode_overflow*`
/// value, 0 = never re-code), and at most one buffer under `strict`. A
/// configured ceiling under one buffer stays in force under `strict`: it is
/// the headroom a stream that lands under its target needs to stay within
/// one buffer at the rate it achieves (docs/analysis/first-key-2026-11-25.md).
fn effective_recode_ceiling(ceiling: f64, strict: bool) -> f64 {
    if !strict {
        ceiling
    } else if ceiling > 0. {
        ceiling.min(STRICT_RECODE_CEILING)
    } else {
        STRICT_RECODE_CEILING
    }
}
/// A codec's rate-model calibration, from [`crate::CodecBackend::rate_model`]:
/// its lossy quantizer range, how far the inter quantizer may move per frame
/// and its quantizer's sample step. These depend on how the codec's quantizer
/// maps to a step, so they are the backend's, not the engine's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateModel {
    /// Smallest lossy quantizer (QP 0; qindex 1, qindex 0 being lossless).
    pub min_quantizer: u32,
    /// Largest quantizer.
    pub max_quantizer: u32,
    /// Default [`RateControlConfig::max_step`], in native quantizer units:
    /// about two thirds of an octave of step (4 QP; 20 qindex of the
    /// AV1/VP9 AC table, 0.44-0.55 octave in its working range).
    pub max_step: u32,
    /// The first key's bits-per-pixel prior at the seed quantizer (`nanocodec
    /// --bitrate` without `--qp`: QP 32, qindex 180), times spatial activity:
    /// the forecast the stream's first key was sized by before the learned
    /// size model (form 0's bootstrap, `rate.first_key_prior`,
    /// `LevelEngine::first_key_prior_step`). Measured per codec as 0.08
    /// (QP) or 0.03 (qindex) times the first key's median spend of its plan
    /// at R2's 12-frame cap (2026-11-30, 30 history clips x 4 CBR rates,
    /// medium; docs/analysis/key-size-regression-2026-11-30.md section 6),
    /// then times each codec's key bundle's bytes at equal quantizer
    /// (docs/handoff/key-frame-size.md). 0: no prior (the shared defaults).
    pub first_key_bits_per_pixel: f64,
    /// Quantiser step in sample units (the step of an orthonormal transform
    /// coefficient) per unit of `CodecBackend::rate_control_quantizer_step`:
    /// what the reuse term's distortion model (`reuse.rs`) and the quality
    /// ceiling (`quality_cap.rs`) need.
    pub sample_step_scale: f64,
}
impl RateModel {
    /// H.264/HEVC QP scale (step doubles every 6 QP).
    pub const QP: Self = Self {
        min_quantizer: 0,
        max_quantizer: 51,
        max_step: 4,
        first_key_bits_per_pixel: 0.,
        sample_step_scale: H26X_SAMPLE_STEP_AT_QP0,
    };
    /// AV1 and VP9 qindex: both use the same 8-bit AC step table.
    pub const AC_LOOKUP_QINDEX: Self = Self {
        min_quantizer: 1,
        max_quantizer: 255,
        max_step: 20,
        first_key_bits_per_pixel: 0.,
        sample_step_scale: 1. / AC_LOOKUP_PER_SAMPLE_STEP,
    };
}
/// H.264/HEVC/VVC quantiser step at QP 0 in sample units (`Qstep(QP) =
/// 0.625 · 2^(QP/6)`, H.264 §8.5.12 scaling: `Qstep(4) = 1`), against the
/// unit-step `2^(QP/6)` of the default rate-control step.
const H26X_SAMPLE_STEP_AT_QP0: f64 = 0.625;
/// AV1 and VP9 AC quantiser values are in eighths of a sample step (their
/// transforms scale coefficients by 8 relative to orthonormal).
const AC_LOOKUP_PER_SAMPLE_STEP: f64 = 8.;
/// The QP cadence rate control plans with: the configured one.
pub(crate) fn rate_cadence(params: &RateParams) -> QpCadence {
    QpCadence::from_params(params)
}
/// Invalid rate-control settings; rejected without changing the active controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateControlError(pub &'static str);
impl fmt::Display for RateControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for RateControlError {}
/// Actual measured packet totals and best-effort VBV state since RC was enabled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateControlStats {
    /// Actual frame quantizer, including keys; live bound changes clamp this choice
    /// immediately before the next frame is encoded.
    pub current_quantizer: u32,
    /// Clamped virtual buffer occupancy,0..1; see overflow counter for excursions.
    pub buffer_fullness: f64,
    /// Average packet bitrate since RC was enabled, not a rolling-window estimate.
    pub actual_bps: f64,
    /// Actual packet bits, without synthetic padding.
    pub total_bits: u64,
    /// Frames encoded with this controller.
    pub frames: u64,
    /// Current configured target bitrate.
    pub target_bps: u64,
    /// Physical VBV overflow events (including buffer shrink on reconfiguration).
    pub buffer_overflows: u64,
    /// Largest actual packet observed, in bits.
    pub max_frame_bits: u64,
    /// Frames exceeding their peak-rate-plus-buffer-headroom allowance.
    pub peak_overflows: u64,
    /// Frames at maximum QP that still exceeded their assigned frame budget.
    pub target_unreachable_frames: u64,
    /// Input frames skipped by [`RateControlConfig::frame_drop`] (not in `frames`).
    pub dropped_frames: u64,
    /// Frames coded a second time, coarser, because the first coding would
    /// have overflowed the buffer (`rate.recode_overflow`).
    pub recoded_frames: u64,
    /// Packets kept past a strict buffer's room (`strict_buffer`): frames
    /// that could not fit even at the maximum quantizer
    /// (`LevelEngine::charge_strict`), reported loudly by the CLI; 0 for
    /// spatially layered streams (not judged yet).
    pub strict_overruns: u64,
    /// Frames coded far outside their prediction (`rate.mispredict_factor`):
    /// a grossly mispredicting controller, flagged loudly by the CLI.
    pub mispredicted_frames: u64,
    /// Bits of the last periodic key's planned loan not yet repaid by the
    /// following inter frames: `actual_bps` minus this over the elapsed
    /// time is the rate the controller is converging to, so a rate check
    /// on a stream shorter than the repayment horizon can tell the planned
    /// key burst from a real overshoot.
    pub key_loan_bits: f64,
    /// How the latest frame was planned, a rate-log diagnostic.
    pub plan: RatePlanTrace,
}
impl RateControlStats {
    /// The statistics of a controller that has coded nothing, at quantizer
    /// `quantizer` and target `target_bps`.
    pub(crate) fn start(quantizer: u32, target_bps: u64) -> Self {
        Self {
            current_quantizer: quantizer,
            buffer_fullness: 0.,
            actual_bps: 0.,
            total_bits: 0,
            frames: 0,
            target_bps,
            buffer_overflows: 0,
            max_frame_bits: 0,
            peak_overflows: 0,
            target_unreachable_frames: 0,
            dropped_frames: 0,
            recoded_frames: 0,
            mispredicted_frames: 0,
            strict_overruns: 0,
            key_loan_bits: 0.,
            plan: RatePlanTrace::default(),
        }
    }
}
/// The controller's plan of the latest frame and its state after it: a
/// diagnostic for the rate log (`nanocodec --rate-log`), read by no decision.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RatePlanTrace {
    /// Bits the frame was budgeted, after the debt correction.
    pub budget_bits: f64,
    /// Bits forecast for the coding kept: the model at the frame's quantizer,
    /// or after a re-code the goal it was re-coded to.
    pub predicted_bits: f64,
    /// Inter level quantizer (before cadence offsets; the key's own on a key).
    pub level_quantizer: u32,
    /// Cadence offset applied, in QP units (negative is finer).
    pub cadence_offset: f64,
    /// Share of unchanged blocks the frame's analysis saw.
    pub static_fraction: f64,
    /// The frame's spatial complexity hint (`Complexity::spatial`: what a
    /// key is planned from); 0 on an inter frame that did not measure it.
    pub spatial_hint: f64,
    /// The frame's temporal complexity hint (`Complexity::temporal`: what
    /// an inter frame is planned from).
    pub temporal_hint: f64,
    /// Camera motion in luma samples per frame (`MotionHint`; 0 without
    /// motion analysis).
    pub camera_motion: f64,
    /// Compensable share of the frame difference (`MotionHint`; 0 without
    /// motion analysis or against a reference further back than the
    /// previous picture).
    pub compensable: f64,
    /// Debt beyond the scheduled key loan after the frame, in bits.
    pub excess_bits: f64,
    /// The debit term after the frame, in bits.
    pub debit_bits: f64,
    /// The strict buffer's room when the frame's packet arrived, in bits.
    pub strict_room_bits: f64,
}
/// A quantizer imposed on the next frame in place of the one rate control
/// planned ([`crate::Encoder::force_next_quantizer`]): an oracle for
/// measuring what a quantizer sequence costs with every other part of the
/// controller (its tools, budgets and buffers) unchanged, e.g. a stream's
/// own logged sequence smoothed (`eval/nceval/rc_oracle.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForcedQuantizer {
    /// The frame's quantizer, as `RateControlStats::current_quantizer`
    /// reports it (past the codec's largest within the λ headroom).
    pub quantizer: u32,
    /// The inter level the frame stands for (the level later frames are
    /// smoothed against, and the reuse term's step); the quantizer itself
    /// when `None`. Ignored on keys.
    pub level: Option<u32>,
}
/// How a frame has been coded so far: its re-codes, the (step, bits) of its
/// previous coding (`recode_quantizer`), and whether its quantizer was
/// imposed ([`LevelEngine::force`]: never re-coded, so the oracle's
/// sequence is coded as given).
#[derive(Debug, Clone, Copy, Default)]
struct FrameCoding {
    recodes: u32,
    trial: Option<(f64, f64)>,
    first_bits: Option<u64>,
    /// The optional ordinary-picture allocation limit, separate from the
    /// physical buffer room. Reset when the next picture is selected.
    picture_limit: Option<f64>,
    forced: bool,
    /// The most bits the encoder accepts for the picture
    /// (`FrameParams::hard_room_bits`); `None`: it imposes none.
    hard_room: Option<f64>,
    /// The learned size model has learnt from this picture's first coding
    /// ([`LevelEngine::observe_coding`]).
    first_coding_observed: bool,
    /// The last trial as the encoder coded it: its effective step (sample
    /// levels) and its lambda over the native one's, as a step ratio
    /// ([`LevelEngine::note_trial`]; `None`: not reported).
    trial_coded: Option<(f64, f64)>,
}
#[derive(Debug, Clone, Copy)]
struct Settings {
    config: RateControlConfig,
    min: u32,
    max: u32,
    step: u32,
    peak: f64,
    capacity: f64,
}
/// The largest live exchange rate (`RateControlConfig::compute_weight`),
/// `rate.compute_weight`'s own upper bound.
const MAX_COMPUTE_WEIGHT: f64 = 100.;

/// Check `config` for a codec calibrated by `model` as the legacy
/// controller does (target, buffer, initial fullness, ordered quantizer
/// bounds and step, peak, model tuning), for a controller driven through
/// the trait, which sees only the checked values.
/// # Errors
/// The first setting out of range.
pub(crate) fn validate_config(
    config: RateControlConfig,
    model: &RateModel,
) -> Result<(), RateControlError> {
    Settings::new(config, model).map(|_| ())
}
impl Settings {
    fn new(config: RateControlConfig, model: &RateModel) -> Result<Self, RateControlError> {
        let (lo, hi, step) = (model.min_quantizer, model.max_quantizer, model.max_step);
        let min = config.min_quantizer.unwrap_or(lo);
        let max = config.max_quantizer.unwrap_or(hi);
        let step = config.max_step.unwrap_or(step);
        if config.target_bps == 0 || config.target_bps > 100_000_000_000 {
            return Err(RateControlError("target bitrate outside1..100Gbps"));
        }
        if config.buffer_ms == 0 || config.buffer_ms > 60_000 {
            return Err(RateControlError("buffer duration outside1..60000ms"));
        }
        if config
            .buffer_initial_ms
            .is_some_and(|ms| ms == 0 || ms > config.buffer_ms)
        {
            return Err(RateControlError(
                "initial buffer fullness outside 1..buffer ms",
            ));
        }
        if min < lo || max > hi || min > max || step == 0 || step > hi {
            return Err(RateControlError("invalid codec quantizer bounds or step"));
        }
        let peak = config.peak_rate_bps();
        if peak < config.target_bps || peak > 100_000_000_000 {
            return Err(RateControlError("peak bitrate must cover target"));
        }
        if !config.keyframe_boost.is_finite() || !(1. ..=64.).contains(&config.keyframe_boost) {
            return Err(RateControlError("invalid rate-model tuning"));
        }
        // The live exchange rate takes `rate.compute_weight`'s own range: a
        // NaN or infinite weight would reach the structure choice's scores,
        // a negative one reverse its preference for cheaper sections.
        if config
            .compute_weight
            .is_some_and(|weight| !(0. ..=MAX_COMPUTE_WEIGHT).contains(&weight))
        {
            return Err(RateControlError("compute weight outside 0..100"));
        }
        Ok(Self {
            config,
            min,
            max,
            step,
            peak: peak as f64,
            capacity: config.target_bps as f64 * f64::from(config.buffer_ms) / 1000.,
        })
    }

    /// Bits the decoder buffer holds when the stream starts
    /// ([`RateControlConfig::buffer_initial_ms`]), if set: what the first
    /// frames may send ahead of the drain.
    fn initial_fullness(&self) -> Option<f64> {
        self.config
            .buffer_initial_ms
            .map(|ms| self.config.target_bps as f64 * f64::from(ms) / 1000.)
    }

    /// The share of the encoder's buckets taken when the stream starts: the
    /// buffer less its initial fullness (0 when that is unset, a full start).
    fn initial_occupancy(&self) -> f64 {
        self.initial_fullness()
            .map_or(0., |full| (self.capacity - full).max(0.))
    }
}
/// Same-frame preanalysis hints. No additional pixel pass is needed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Complexity {
    /// The sum over the frame's 8x8 blocks of `1 + sqrt(sum of squared
    /// deviations)`: a key's spatial hint. `None` on an inter frame, whose
    /// plan does not read it.
    pub spatial: Option<f64>,
    /// An inter frame's motion-compensated SAD total, the rate log's
    /// temporal hint (its plan reads the learned model's facts). `None`
    /// where the search measured none.
    pub temporal: Option<f64>,
    /// Share of 8x8 blocks unchanged since the previous source frame;
    /// `None` where not measured (the running stillness is not fed).
    pub static_fraction: Option<f64>,
    /// Planned block-level quantizer offsets of the frame, as one effective
    /// offset in QP units (`LevelEngine::effective_block_offset`); 0 when
    /// every block is coded at the frame quantizer.
    pub block_qp_offset: f64,
    /// The frame's motion against its reference, for the cadence's motion
    /// gate and the camera-motion readers (`None` without a motion fit).
    pub motion: Option<MotionHint>,
    /// The input takes no flat cadence place and gets no boost: a
    /// duplicate inside motion (`Encoder` `input_repeats`;
    /// [`LevelEngine::pass_cadence_place`]).
    pub repeat: bool,
}
impl Complexity {
    /// The hints of a picture without analysis (smaller than the analysis
    /// pyramid): unit hints, nothing static.
    pub const UNANALYSED: Self = Self {
        spatial: Some(1.),
        temporal: Some(1.),
        static_fraction: Some(0.),
        block_qp_offset: 0.,
        motion: None,
        repeat: false,
    };
}

/// Range of the debt correction of a frame budget (`budget`): a buffer of
/// debt quarters it, a buffer of credit doubles it at most.
const MIN_BUDGET_CORRECTION: f64 = 0.25;
/// Least of a held key's repayment phase, in uniform budgets, left to its
/// inter frames when the key alone takes the whole phase (`boost_repaying`).
const HELD_KEY_MIN_PHASE_SHARE: f64 = 1.;
const MAX_BUDGET_CORRECTION: f64 = 2.;
/// Coded frames over which the time of held frames (`hold.rs`) is spread
/// ([`LevelEngine::hold_frame`]): the smoothing horizon of the held
/// time per coded frame. A single held frame's interval is spent over about
/// this many frames; a steady repeat (every other frame) reaches its two
/// intervals per coded frame within about as many.
const HELD_TIME_FRAMES: f64 = 8.;
/// Range of the slope a second re-code measures between two codings.
const RECODE_EXPONENT_RANGE: (f64, f64) = (1., 4.);
/// When a frame is coded again into the buffer, and how: the ceiling
/// (`rate.recode_overflow`, as a multiple of the capacity, 0 = off), the share of the room the
/// re-code aims at (`rate.recode_fill`), the bits-versus-step slope the
/// first re-code assumes (`rate.recode_first_exponent`) and the re-codes
/// one frame may spend (`rate.recode_max`). Under the buffer bound a static
/// refinement burst is re-coded into its room, and every bit it lands short
/// of the room is refinement lost (HEVC fast `fit_static_otw283` 600 kbps
/// frame 8: room about 220 kbit, kept 114 kbit).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RecodeRule {
    ceiling: f64,
    pub(crate) fill: f64,
    pub(crate) first_exponent: f64,
    pub(crate) max: u32,
}
impl RecodeRule {
    pub(crate) fn of(params: &RateParams) -> Self {
        Self {
            ceiling: f64::from(params.recode_overflow),
            fill: f64::from(params.recode_fill),
            first_exponent: f64::from(params.recode_first_exponent),
            // A count, rounded: the tuner searches it as a real.
            max: params.recode_max.round() as u32,
        }
    }

    /// The re-code ceiling (0 = off), one buffer under `strict`
    /// (`effective_recode_ceiling`).
    pub(crate) fn ceiling(&self, strict: bool) -> f64 {
        effective_recode_ceiling(self.ceiling, strict)
    }
}
/// Largest debit term, in buffers: the bias it can cancel (frames coming in
/// a third over their budgets leave the proportional correction a quarter
/// buffer of excess). Unbounded, the excess of a key's start-up seconds
/// wound it up and static scenes then ran 6% under the target for the next
/// 15 s (`long_static_chirla_s024c2` AV1 400 kbps, 5 s horizon).
const DEBIT_MAX_BUFFERS: f64 = 0.25;
/// Time constant of the running share of unchanged blocks the still-scene
/// key settings read: about a second of history, so one frame's flash or
/// pan does not decide a 10 s phase.
const STILL_AVERAGE_SECONDS: f64 = 1.0;
/// PSNR change per octave of quantizer step where distortion goes with the
/// step squared (20 log10 2): how far a key's step must move to gain the dB
/// its inter frames stand above the last key (`quality_matched_ratio`).
const DB_PER_STEP_OCTAVE: f64 = 6.02;
/// Model slot of key frames; inter roles follow at `INTER_MODEL + role`.
const KEY_MODEL: usize = 0;
const INTER_MODEL: usize = 1;
const MODEL_CLASSES: usize = INTER_MODEL + CadenceRole::COUNT;

/// One frame's share of a buffer it shares with other frames of the same
/// instant (a spatial layer of a temporal unit), planned by the combined
/// buffer model ([`default_controller::spatial::CombinedCbrBuffer`]) and
/// applied by [`LevelEngine::select`]. [`LayerShare::WHOLE`] is a
/// stream's whole budget: no change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LayerShare {
    /// Multiplier of the inter budget, `(0, 1]`.
    pub budget_scale: f64,
    /// Bits another layer left unspent this unit: added to this inter
    /// frame's budget and to its drain, so the combined drain is unchanged.
    pub reallocated_bits: f64,
    /// Room left in the combined buffer this unit (`INFINITY`: no limit).
    pub room_bits: f64,
    /// Finest quantizer an inter frame may take.
    pub min_inter_quantizer: Option<u32>,
    /// Quantizer range of a key picture anchored to another layer's.
    pub key_anchor: Option<KeyAnchor>,
}

impl LayerShare {
    /// The whole budget: nothing shared.
    pub const WHOLE: Self = Self {
        budget_scale: 1.0,
        reallocated_bits: 0.0,
        room_bits: f64::INFINITY,
        min_inter_quantizer: None,
        key_anchor: None,
    };
}

/// Quantizer range of a key picture anchored to another layer's quantizer
/// (spatial SVC `S1` key or repair pictures predicted from `S0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KeyAnchor {
    /// Finest quantizer.
    pub min: u32,
    /// Coarsest quantizer (at least `min`).
    pub max: u32,
    /// When the layer has no inter quantizer yet, start its inter level this
    /// far above the key's.
    pub seed_inter_offset: Option<u32>,
}

#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the rate controller tracks independent coding decisions"
)]
pub(crate) struct LevelEngine {
    settings: Settings,
    /// The codec's calibration (quantizer range, step limit, sample step).
    calibration: RateModel,
    /// Nominal frame rate.
    fps: f64,
    /// Rate of the frame being coded: `fps`, or the inverse of its real
    /// capture interval ([`LevelEngine::set_frame_interval`]). Budgets
    /// and buffer drain follow it, so variable-rate input and dropped
    /// camera frames are budgeted by time, not by frame count.
    frame_fps: f64,
    /// Seconds of input coded so far (for the measured bitrate).
    elapsed: f64,
    period: u32,
    steps: Vec<f64>,
    pixels: f64,
    current: u32,
    /// Inter-frame *level* quantizer (before cadence offsets): what smoothing limits.
    last_inter_quantizer: Option<u32>,
    /// QP offset from that level to the mean step of the mini-GOP it was
    /// planned for (`level_mean_offset`): 0 for flat streams.
    last_level_mean_offset: f64,
    /// The quality ceiling: the finest step any frame may use.
    quality_floor: QualityFloor,
    /// Whether the quality cap raised the current frame's quantizer.
    quality_capped: bool,
    /// This controller plans one spatial layer (`mark_spatial_layer`).
    spatial_layer: bool,
    /// The least cadence strength the structure set for the next frame
    /// (`set_cadence_depth`).
    cadence_depth: Option<f64>,
    /// The learned size model: the forecast of every picture's bits
    /// (`size_model/learned.rs`).
    learned: LearnedSizeModel,
    /// Scale on the offsets between the pictures of a cadence cycle or
    /// layered mini-GOP (`rate.cadence_depth_scale`).
    depth_scale: f64,
    /// Whether [`Self::depth_scale`] was chosen for the span (a forced depth
    /// or a learned option's): then it is the cadence's whole depth, and the
    /// measured inheritance no longer raises the strength under it
    /// ([`Self::cadence_strength_at`]).
    depth_chosen: bool,
    /// The ln margin the current picture's learned plan was made with
    /// (`LearnedSizeModel::margin`; 0 without one).
    learned_margin: f64,
    /// The sample step of the picture a spare-budget refinement refines
    /// ([`Self::set_refine_cap`]): the next inter plan is at least one step
    /// finer; `None` for any other picture.
    refine_cap: Option<f64>,
    cadence: QpCadence,
    /// Per-layer quantizer offsets of a layered structure.
    ladder: LayerLadder,
    /// Budget of the first key relative to an inter frame
    /// (`rate.first_key_boost_scale` times the configured boost), before any
    /// inter level exists to size it by quality ([`LevelEngine::key_step`]).
    first_key_boost: f64,
    /// Planned boost of the key whose loan is being repaid.
    loan_boost: f64,
    /// Frames coded since the last key (the loan repayment phase).
    frames_since_key: u32,
    /// Inter budget of the frames held since the last coded frame
    /// (`hold_frame`).
    held_pending: f64,
    /// Running mean of the held frames' inter budget per coded frame, over
    /// [`HELD_TIME_FRAMES`]: what inter budgets add (`held_budget`).
    held_per_frame: f64,
    /// The held time's bits in the current frame's budget (`held_budget`).
    held_spent: f64,
    /// Effective step ratio of the frame's block-level offsets (planned at
    /// `select`, replaced by the realised one before `feedback`); 1 without.
    block_ratio: f64,
    /// `rate.key_repay_seconds`: each key's repay horizon and the debit
    /// term's horizon.
    key_repay_seconds: f64,
    /// `rate.key_repay_still_from`: the running unchanged-block share from
    /// which a scene is still (`rate.key_hold_still`).
    key_repay_still_from: f64,
    /// Running share of unchanged 8x8 blocks over the inter frames: their
    /// mean until [`STILL_AVERAGE_SECONDS`] of them are in, then an average
    /// with that time constant; 0 before the first one.
    still_share: f64,
    /// Inter frames counted into `still_share` (saturating).
    still_frames: u32,
    /// `rate.key_cap_buffer`, `rate.key_cap_buffer_first` and
    /// `rate.key_cap_frames_first` (`key_bits_cap`).
    key_caps: KeyCaps,
    key_cap_buffer_still: f64,
    /// `rate.key_level_mean`: share of `level_mean_offset` a key takes.
    key_level_mean: f64,
    /// `rate.key_level_finer`: QP units a key's quality requirement is
    /// finer than the inter level.
    key_level_finer: f64,
    /// `rate.key_quality_match`: share of `quality_matched_ratio` a key takes.
    key_quality_match: f64,
    /// Step of the last key frame coded (`quality_matched_ratio`).
    last_key_step: Option<f64>,
    /// `rate.key_reserve`: share of the next key's empty-buffer room the
    /// inter frames before it keep free (`key_reserve_room`).
    key_reserve: f64,
    /// Where the frame being planned stands against the key schedule.
    key_schedule: KeySchedule,
    first_key_keep_loan: f64,
    first_key_refine_qp: f64,
    first_key_refine_frame: u64,
    /// First-key refinement passes taken or expired (`first_key_refine_pass`).
    first_key_refine_settled: usize,
    /// Whether the frame being planned refreshes the base prediction chain
    /// ([`crate::layer::LayerPosition::refreshes_base_chain`]).
    current_inherited: bool,
    startup_max_cam: f64,
    first_key_refine_from: f64,
    first_key_refine_full: f64,
    first_key_refine_mv_shoulder: f64,
    first_key_refine_mv_scale: f64,
    first_key_refine_cam_shoulder: f64,
    first_key_refine_cam_scale: f64,
    /// `rate.first_key_error_damp`: the share of the stream's first key's
    /// forecast error the keys' correction leaves out (`observe_coding`).
    first_key_error_damp: f64,
    /// `rate.first_key_prior`: the stream's first key is planned no finer
    /// than its bits-per-pixel prior's step (`first_key_prior_step`).
    first_key_prior: bool,
    /// The seed quantizer the first-key prior is calibrated at.
    seed: u32,
    /// The refinement frame's coding tools (`reference_refinement.rs`).
    first_key_refine_tools: Option<RefineTools>,
    last_refine_applied: bool,
    last_refine_mean_qp: f64,
    frame_min_quantizer: u32,
    first_key_loan_credit: f64,
    key_still_boost: f64,
    key_still_applied: f64,
    /// When and how frames are re-coded into the buffer.
    recode: RecodeRule,
    /// How the current frame has been coded so far (re-codes, forcing).
    coding: FrameCoding,
    last_key_index: u64,
    /// The QP cadence's origin: the last key's index plus the repeat frames
    /// since (`repeat_frame`), so that cadence places count coded pictures
    /// as they do when held frames are dropped (`Encoder` `cadence_origin`).
    cadence_origin: u64,
    /// Model slot of the frame awaiting feedback.
    current_slot: usize,
    fullness: f64,
    /// Outstanding key loan (what the last key borrowed), amortized by the
    /// frames after it. Subtracting it from actual target debt keeps a key's
    /// planned burst from a second, unintended penalty on those frames.
    scheduled_key_debt: f64,
    last_index: u64,
    occupancy: f64,
    /// The same leaky bucket drained at the target rather than the peak
    /// rate: what a strict-CBR receiver holds. Only frame dropping reads it.
    target_occupancy: f64,
    /// That bucket replayed as `nceval`'s strict-CBR check does: not
    /// clipped at the capacity, so its peak is the buffer fullness a
    /// receiver sees (`rate.recode_overflow`).
    strict_occupancy: f64,
    last_budget: f64,
    /// `rate.level_step_scale`.
    level_step_scale: f64,
    /// Loss-aware CBR state (`rate.loss_aware`, `loss_rate.rs`).
    loss: LossRateControl,
    /// `rate.still_level_damping`.
    still_level_damping: f64,
    last_peak: f64,
    last_key: bool,
    last_predicted: f64,
    /// The debit term: bits of excess (debt beyond the scheduled key loan)
    /// not yet repaid, accumulated over the repay horizon, at most
    /// `rate.debit_credit` buffers below zero ([`Self::debit`]).
    debit: f64,
    /// `rate.debit_credit`: most undershoot the debt keeps, in buffers (so a reconfigured
    /// buffer scales it).
    debit_credit: f64,
    /// `rate.credit_headroom`: the strict-buffer line, in buffers, past which
    /// an inter frame draws no undershoot credit ([`Self::headroom_bounded`]).
    credit_headroom: f64,
    /// The current frame's share of a combined buffer ([`Self::select`]):
    /// its budget scale and room apply to the frame plan only, its
    /// reallocated bits also to the frame's drain ([`Self::feedback`]).
    share: LayerShare,
    /// Net bits transferred across spatial layers (+forfeited to upper layers,
    /// -received via `share.reallocated_bits`) for [`Self::ledger_room`].
    ledger_transferred_bits: f64,
    stats: RateControlStats,
    /// The skip-aware budget (`rate.skip_budget`).
    skip_budget: SkipBudget,
    /// The current frame's skip-aware budget scale (1 for keys and when
    /// off): its budget and what its interval drains from the debt.
    frame_skip_scale: f64,
    /// The current frame's budget without the skip-aware scale: what it
    /// would have been planned, debt repayment included.
    unscaled_budget: f64,
    /// The refinement loan, quiet run-up and held key of still scenes.
    still: StillRate,
    /// The last key's quality and the inter frames' since (the quiet
    /// run-up's strength).
    key_quality: KeyQuality,
}
impl LevelEngine {
    pub fn new(
        config: RateControlConfig,
        calibration: RateModel,
        rate: FrameRate,
        period: u32,
        seed: u32,
        steps: Vec<f64>,
        pixels: usize,
        params: &RateParams,
        ladder: LayerLadder,
    ) -> Result<Self, RateControlError> {
        let s = Settings::new(config, &calibration)?;
        if steps.len() <= s.max as usize || steps.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(RateControlError("invalid backend quantizer steps"));
        }
        let q = seed.clamp(s.min, s.max);
        Ok(Self {
            settings: s,
            calibration,
            fps: f64::from(rate.num) / f64::from(rate.den),
            frame_fps: f64::from(rate.num) / f64::from(rate.den),
            elapsed: 0.,
            period,
            steps,
            pixels: pixels as f64,
            current: q,
            last_inter_quantizer: None,
            last_level_mean_offset: 0.,
            quality_floor: QualityFloor::new(params, calibration.sample_step_scale),
            quality_capped: false,
            spatial_layer: false,
            cadence_depth: None,
            learned: LearnedSizeModel::new(pixels as f64),
            depth_scale: f64::from(params.cadence_depth_scale),
            depth_chosen: false,
            learned_margin: 0.,
            refine_cap: None,
            cadence: rate_cadence(params),
            first_key_boost: config.keyframe_boost * f64::from(params.first_key_boost_scale),
            loan_boost: config.keyframe_boost * f64::from(params.first_key_boost_scale),
            frames_since_key: 0,
            held_pending: 0.,
            held_per_frame: 0.,
            held_spent: 0.,
            block_ratio: 1.,
            key_repay_seconds: f64::from(params.key_repay_seconds),
            key_repay_still_from: f64::from(params.key_repay_still_from),
            still_share: 0.,
            still_frames: 0,
            key_caps: KeyCaps::of(params),
            key_cap_buffer_still: f64::from(params.key_cap_buffer_still),
            key_level_mean: f64::from(params.key_level_mean),
            key_level_finer: f64::from(params.key_level_finer),
            key_quality_match: f64::from(params.key_quality_match),
            last_key_step: None,
            key_reserve: f64::from(params.key_reserve),
            key_schedule: KeySchedule::default(),
            first_key_keep_loan: f64::from(params.first_key_keep_loan),
            first_key_refine_qp: f64::from(params.first_key_refine_qp),
            first_key_refine_frame: params.first_key_refine_frame.round().clamp(1., 4.) as u64,
            first_key_refine_settled: 0,
            current_inherited: true,
            startup_max_cam: 0.,
            first_key_refine_from: f64::from(params.first_key_refine_from),
            first_key_refine_full: f64::from(params.first_key_refine_full),
            first_key_refine_mv_shoulder: f64::from(params.first_key_refine_mv_shoulder),
            first_key_refine_mv_scale: f64::from(params.first_key_refine_mv_scale),
            first_key_refine_cam_shoulder: f64::from(params.first_key_refine_cam_shoulder),
            first_key_refine_cam_scale: f64::from(params.first_key_refine_cam_scale),
            first_key_error_damp: f64::from(params.first_key_error_damp),
            first_key_prior: params.first_key_prior > 0.,
            seed: q,
            first_key_refine_tools: RefineTools::of(params),
            last_refine_applied: false,
            last_refine_mean_qp: 0.,
            frame_min_quantizer: 0,
            first_key_loan_credit: 0.,
            key_still_boost: f64::from(params.key_still_boost),
            key_still_applied: 0.,
            recode: RecodeRule::of(params),
            coding: FrameCoding::default(),
            ladder,
            last_key_index: 0,
            cadence_origin: 0,
            current_slot: KEY_MODEL,
            fullness: s.capacity / 2.,
            scheduled_key_debt: 0.,
            last_index: 0,
            occupancy: s.initial_occupancy(),
            target_occupancy: s.initial_occupancy(),
            strict_occupancy: s.initial_occupancy(),
            last_budget: 1.,
            level_step_scale: f64::from(params.level_step_scale),
            loss: LossRateControl::of(params),
            still_level_damping: f64::from(params.still_level_damping),
            last_peak: 1.,
            last_key: false,
            last_predicted: 1.,
            debit: 0.,
            debit_credit: f64::from(params.debit_credit),
            credit_headroom: f64::from(params.credit_headroom),
            share: LayerShare::WHOLE,
            ledger_transferred_bits: 0.,
            stats: RateControlStats::start(q, config.target_bps),
            skip_budget: SkipBudget::new(params),
            frame_skip_scale: 1.,
            unscaled_budget: 0.,
            still: StillRate::new(params, f64::from(rate.num) / f64::from(rate.den)),
            key_quality: KeyQuality::default(),
        })
    }
    /// Apply a changed target, peak or buffer mid-stream (a transport's
    /// new bandwidth estimate), keeping the models.
    ///
    /// The target debt (and the key loan inside it) scales with the target:
    /// it is kept as time at the target rate. The correction reads debt
    /// relative to the buffer (target × buffer time), so a debt kept in bits
    /// would correct twice as hard after halving the target, repaying bits
    /// the old, faster channel already carried; a changed buffer alone
    /// keeps the debt in bits (a larger buffer corrects it more gently).
    /// Measured (2x down at frame 150 of 300, single key, `crowd_mot20` and
    /// `pan_jaad` 720p, H.264/HEVC/AV1): with the debt kept in bits the first
    /// 1 s window reached ±10% of the new target only after 55–67 frames,
    /// QP overshot its settled level by 3 (H.264) for the first 10 frames
    /// with a 0.7–1.6 dB dip, and the 5 s after the change coded 509–534
    /// kbps for 600; scaled, the first window is within 10%, there is no
    /// overshoot or dip, and they code 562–564 kbps. 2x up is unchanged.
    /// A key coded during a short dip (`static_recovery`: 30 -> 4 -> 30
    /// kbps around a requested key) comes back with its loan scaled up as
    /// well: the frames after it repay more bits than it took, an
    /// undershoot (the target is a ceiling). Keeping a rising target's debt
    /// in bits instead was measured there (AV1 Veryfast, static half at
    /// frame 28 against the undisturbed stream): the earlier key's loan,
    /// scaled down for the dip, never came back, -1.86 dB (-2.62 dB with
    /// the loan carried, `carried_loan_boost`); kept as time with the loan
    /// carried, -0.51 dB.
    pub fn reconfigure(&mut self, config: RateControlConfig) -> Result<(), RateControlError> {
        let s = Settings::new(config, &self.calibration)?;
        if self.steps.len() <= s.max as usize {
            return Err(RateControlError("quantizer table too short"));
        }
        let debt = self.fullness - self.settings.capacity / 2.;
        let scale = config.target_bps as f64 / self.settings.config.target_bps as f64;
        self.fullness = s.capacity / 2. + debt * scale;
        self.scheduled_key_debt *= scale;
        self.debit *= scale;
        // Bits already queued do not vanish when the buffer shrinks: they drain
        // at the new rate, so the occupancy is kept, not clipped to the new
        // capacity. Clipped, the controller planned the frames after a rate
        // drop as if the excess had been sent and spent it again (the
        // rate-dip case of `tools/dev/rc_stability.py`). An occupancy still
        // above the capacity after the next frame is counted as an overflow
        // there (`feedback`), once.
        // Keep the first key's scale while applying a changed boost.
        let boost_change = config.keyframe_boost / self.settings.config.keyframe_boost;
        self.first_key_boost *= boost_change;
        self.loan_boost *= boost_change;
        self.settings = s;
        // Preserve real accumulated target debt. Only the part of the old
        // key reservation repayable by the remaining Ps is still scheduled;
        // shrinking the target must not forgive an already emitted large key.
        // Increasing it cannot invent credit for a key that was never emitted.
        let remaining = if self.stats.frames == 0 {
            0
        } else {
            u64::from(self.repay_frames().saturating_sub(self.frames_since_key))
        };
        let repayment = (self.uniform_budget() - self.loan_inter_budget()).max(0.);
        self.scheduled_key_debt = self.scheduled_key_debt.min(remaining as f64 * repayment);
        self.current = self.current.clamp(s.min, s.max);
        self.last_inter_quantizer = self.last_inter_quantizer.map(|q| q.clamp(s.min, s.max));
        self.stats.current_quantizer = self.current;
        self.stats.buffer_fullness = (self.occupancy / s.capacity).clamp(0., 1.);
        self.stats.target_bps = config.target_bps;
        Ok(())
    }
    fn quantizer_for(&self, step: f64) -> u32 {
        quantizer_for_step(&self.steps, (self.settings.min, self.settings.max), step)
    }

    /// The picture has `pixels` luma samples from the next frame on (a
    /// resolution change): the learned model restarts its corrections,
    /// learnt at the old size (`LearnedSizeModel::resize`).
    pub fn set_picture_size(&mut self, pixels: usize) {
        self.pixels = pixels as f64;
        self.learned.resize(pixels as f64);
    }

    /// Frames from the next frame to the next scheduled key (`None`: none
    /// scheduled), from the encoder's key schedule (`key_clock.rs`), the one
    /// source of it: a timestamped stream's keys follow time, not frame
    /// counts.
    pub(crate) fn set_frames_to_key(&mut self, frames: Option<u64>) {
        self.key_schedule.told = ToldToKey::Frames(frames);
    }

    /// Frames between scheduled key frames from now on (`u32::MAX`: none,
    /// as with intra refresh), for the key budget's amortization.
    pub fn set_key_period(&mut self, period: u32) {
        self.period = period;
    }

    /// Untimed frames from now on are `1 / fps` apart (a camera's new
    /// nominal rate; timestamped frames follow their own intervals).
    pub fn set_nominal_rate(&mut self, fps: f64) {
        self.fps = fps;
    }
    /// Time the next frame covers: the seconds since the previous frame's
    /// capture, or `None` for the nominal `1 / fps` (whose arithmetic is
    /// exactly that of a controller without timestamps).
    pub fn set_frame_interval(&mut self, seconds: Option<f64>) {
        self.frame_fps = seconds.map_or(self.fps, |s| 1. / s);
    }

    /// The base layer's share of the flat cadence's offsets in layered
    /// mini-GOPs (`layers.base_cadence`) from the next picture's plan on (a
    /// measurement's forced span changes it,
    /// `default_controller/structure_force.rs`).
    pub(crate) fn set_base_cadence(&mut self, share: f64) {
        self.ladder = self.ladder.with_base_cadence(share as f32);
    }

    /// The base layer's share of the flat cadence's offsets in force.
    pub(crate) fn base_cadence(&self) -> f64 {
        self.ladder.base_cadence()
    }

    /// The scale on the cadence and ladder offsets from the next picture's
    /// plan on (`rate.cadence_depth_scale`; a measurement's forced span
    /// changes it, `default_controller/structure_force.rs`); `chosen`: a
    /// force or a learned option chose it, so it is the whole depth
    /// ([`Self::depth_chosen`]).
    pub(crate) fn set_depth_scale(&mut self, scale: f64, chosen: bool) {
        self.depth_scale = scale;
        self.depth_chosen = chosen;
    }

    /// The QP units on the flat cadence's leaf pictures from the next
    /// picture's plan on (`rate.cadence_leaf_penalty`; a structure option or
    /// a measurement's forced span changes it).
    pub(crate) fn set_leaf_penalty(&mut self, leaf: f64) {
        self.cadence = self.cadence.with_leaf_penalty(leaf);
    }

    /// The flat cadence's leaf penalty in force.
    pub(crate) fn leaf_penalty(&self) -> f64 {
        self.cadence.leaf_penalty()
    }
    /// The nominal frames per second untimed frames are budgeted at.
    #[cfg(test)]
    pub(crate) fn nominal_fps(&self) -> f64 {
        self.fps
    }
}

/// Smallest quantizer in `bounds.0..=bounds.1` whose step in `steps` is at
/// least `step`, or `bounds.1` when `step` exceeds every entry.
pub(crate) fn quantizer_for_step(steps: &[f64], bounds: (u32, u32), step: f64) -> u32 {
    (bounds.0..=bounds.1)
        .find(|&q| steps[q as usize] >= step)
        .unwrap_or(bounds.1)
}

#[cfg(test)]
mod tests;
