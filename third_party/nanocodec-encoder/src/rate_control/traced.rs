//! A debug and check layer for any [`RateControl`]: [`Traced`] wraps a
//! controller, forwards the four calls to it unchanged (it never alters a
//! decision), and beside it keeps what the stability checks need, from the
//! calls alone and independently of the controller's own state:
//!
//! - its own leaky-bucket replay of the channel (the queue grows by kept
//!   bits, drains at [`RateConfig::peak_bps`] or the target as time
//!   advances, a reconfiguration keeps the queue);
//! - one [`InputRow`] per input, with one [`PictureRow`] per picture (its
//!   parameters, the decision, every coding, the kept one, the queue before
//!   and after), written as CSV whose columns are a superset of what the
//!   stability checker reads from the encoder's `--rate-log`
//!   (`eval/nceval/rc_stability.py` `read_logs`), with the same names and
//!   units, so `tools/dev/rc_stability.py` judges a stream coded under any
//!   controller;
//! - each structure choice ([`RateControl::plan_structure`]): the patterns
//!   offered, the encoder's own and the answer, an illegal answer warned
//!   ([`Warning::IllegalStructure`]);
//! - online [`Warning`]s for gross failures, the checker's thresholds where
//!   it has one (docs/rate-control-spec.md C1, C3, C4, C8): plain events the
//!   encoder prints.
//!
//! The replay judges against the configured buffer (`buffer_bits`), the
//! checker against a 1 s buffer at the target; they agree when the encoder
//! is configured as the benchmark runs it.

use super::api::{
    Attempt, CadencePlace, CodeDecision, CodingIntent, ComplexityValues, ControllerStats, Decision,
    Feedback, FrameKind, FrameParams, HoldTrace, HoldVerdict, HoldView, LayerDue, Measurements,
    PictureIds, PictureRole, RateConfig, RateControl, ReceiverReport, Retry, StructureChoice,
    StructureOptions, TemporalPattern, kept_prefix,
};
use super::size_model::ZERO_SAD_BINS;
use std::collections::VecDeque;
use std::fmt;
use std::io::{self, Write};
use std::time::Duration;

mod facts;
pub use facts::{CellFacts, KeptFacts};

/// Where the warnings fire.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceLimits {
    /// FORECAST MISS: a first coding more than this factor over or under
    /// its forecast, both floored at a quarter of a frame's drain (C3).
    pub forecast_miss_factor: f64,
    /// OVERSIZED PICTURE: a non-key input over this many frame drains (C4).
    pub oversized_drains: f64,
    /// RATE OFF TARGET: the sliding window the rate is judged over (the
    /// checker's key-loan horizon, `RATE_MIN_SECONDS`, so one key's loan
    /// fits inside it) ...
    pub rate_window: Duration,
    /// ... and the most its kept bits may be, as a share of what the
    /// channel carried at the target: about C2's ceiling (1.01 over the
    /// whole run, the late key's loan excused), with room for a key whose
    /// loan the window has not yet seen repaid. The target is a ceiling:
    /// undershoot is not warned about (C2 judges it, excusing resolved
    /// static content).
    pub rate_ceiling: f64,
    /// RETRIES: the most codings of one picture (C8).
    pub max_codings: usize,
}

impl Default for TraceLimits {
    fn default() -> Self {
        Self {
            forecast_miss_factor: 4.,
            oversized_drains: 10.,
            rate_window: Duration::from_secs(5),
            rate_ceiling: 1.05,
            max_codings: 3,
        }
    }
}

/// What the encoder told the controller of a picture ([`FrameParams`]
/// without its borrowed block data).
#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the flags of `FrameParams` it records"
)]
pub struct PictureParams {
    /// Key or inter.
    pub kind: FrameKind,
    /// Spatial layer id.
    pub spatial: u8,
    /// Temporal layer id.
    pub temporal: u8,
    /// Whether later pictures predict from it.
    pub referenced: bool,
    /// Whether the encoder could honour a drop.
    pub droppable: bool,
    /// Pictures after it that could not be dropped.
    pub protected_after: u32,
    /// Whether the analysis found a scene change.
    pub scene_change: bool,
    /// The input's pre-analysis means, read only for a rate log
    /// ([`Traced::set_logged`]; defaults otherwise).
    pub complexity: ComplexityValues,
    /// The step its primary reference was kept at.
    pub reference_step: Option<f64>,
    /// The encoder's hard limit, bits.
    pub hard_room_bits: Option<u64>,
    /// Its place in the encoder's cadence.
    pub cadence: Option<CadencePlace>,
    /// Whether it repeats the previous input.
    pub repeat: bool,
    /// Frame hold's test of the input, where hold tested it.
    pub hold: Option<HoldTrace>,
    /// The per-cell facts the controller was given, summarised, if any.
    pub blocks: Option<CellFacts>,
    /// Which pictures it is and predicts from.
    pub ids: PictureIds,
    /// The inheritance's base-picture strength.
    pub inheritance_strength: Option<f64>,
    /// Cells by per-sample zero-motion SAD bin, over every cell
    /// ([`zero_sad_bins`]), read only for a rate log.
    pub zero_sad_bins: Option<[u32; ZERO_SAD_BINS]>,
}

/// Every cell of `cells` counted by its per-sample zero-motion SAD bin, the
/// learned size model's histogram input over the whole picture (the
/// offline fit reads it from the rate log; the controller samples the
/// cells instead, `default_controller/learned_inputs.rs`); `None` without a
/// reference.
fn zero_sad_bins(cells: &super::api::PictureCells<'_>) -> Option<[u32; ZERO_SAD_BINS]> {
    const CELL_SAMPLES: u32 = 64;
    let mut bins = [0_u32; ZERO_SAD_BINS];
    for cell in 0..cells.grid.len() {
        let sad = u32::from(cells.cells.zero_motion_sad(cell)?);
        // Bin b holds 2^(b-1) <= sad / 64 < 2^b, bin 0 below a half.
        let doubled = 2 * sad / CELL_SAMPLES;
        let bin = (u32::BITS - doubled.leading_zeros()) as usize;
        bins[bin.min(ZERO_SAD_BINS - 1)] += 1;
    }
    Some(bins)
}

impl PictureParams {
    /// What `frame` told the controller, with its pre-analysis means
    /// `complexity`.
    fn new(frame: &FrameParams<'_>, complexity: ComplexityValues) -> Self {
        Self {
            kind: frame.kind,
            spatial: frame.spatial,
            temporal: frame.temporal,
            referenced: frame.referenced,
            droppable: frame.droppable,
            protected_after: frame.protected_after,
            scene_change: frame.scene_change,
            complexity,
            reference_step: frame.reference_step,
            hard_room_bits: frame.hard_room_bits,
            cadence: frame.cadence,
            repeat: frame.repeat,
            hold: frame.hold,
            blocks: frame.blocks.as_ref().map(CellFacts::from),
            ids: frame.ids,
            inheritance_strength: frame.inheritance_strength,
            zero_sad_bins: None,
        }
    }
}

/// What the controller answered ([`Decision`] without its borrowed map).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DecisionRecord {
    /// Code at `step`.
    Code {
        /// Quantizer step, sample levels.
        step: f64,
        /// The most bits the picture should take.
        max_bits: Option<f64>,
        /// The bits it was aimed at.
        target_bits: Option<f64>,
        /// The bits the first coding was forecast at.
        forecast_bits: Option<f64>,
        /// Whether a per-cell offset map came with it.
        block_map: bool,
        /// Whether it asked for the kept coding's leaves.
        record_leaves: bool,
        /// What it asked the picture to be coded for.
        intent: CodingIntent,
    },
    /// Drop the input.
    Drop,
}

impl From<&Decision<'_>> for DecisionRecord {
    fn from(decision: &Decision<'_>) -> Self {
        match *decision {
            Decision::Code(CodeDecision {
                step,
                max_bits,
                target_bits,
                forecast_bits,
                block_offsets,
                record_leaves,
                intent,
                ..
            }) => Self::Code {
                step,
                max_bits,
                target_bits,
                forecast_bits,
                block_map: block_offsets.is_some(),
                record_leaves,
                intent,
            },
            Decision::Drop => Self::Drop,
        }
    }
}

/// One picture's trace.
#[derive(Clone, Debug, PartialEq)]
pub struct PictureRow {
    /// What the encoder told the controller.
    pub params: PictureParams,
    /// What the controller answered.
    pub decision: DecisionRecord,
    /// The encoder overrode the controller step for a repeat or forced replay.
    pub step_overridden: bool,
    /// Every coding, in order (the kept one last); empty for a drop.
    pub attempts: Vec<Attempt>,
    /// The controller's answer to each trial it asked to code again, in
    /// order (the decision's own forecast stays the first coding's).
    pub retries: Vec<Retry>,
    /// The coding kept; `None` for a drop.
    pub kept: Option<Attempt>,
    /// The replay's queue when the picture was decided and after it was
    /// kept, bits.
    pub queue_before: f64,
    /// See `queue_before`.
    pub queue_after: f64,
    /// Cells the kept coding refreshed
    /// ([`KeptStats::refreshed_cells`](super::api::KeptStats::refreshed_cells)),
    /// where the encoder reported them.
    pub refreshed_cells: Option<usize>,
    /// The kept coding's other facts, summarised.
    pub kept_facts: KeptFacts,
}

impl PictureRow {
    /// The controller's forecast of the first coding, bits.
    #[must_use]
    pub fn forecast_bits(&self) -> Option<f64> {
        match self.decision {
            DecisionRecord::Code { forecast_bits, .. } => forecast_bits,
            DecisionRecord::Drop => None,
        }
    }

    /// The first coding's size, bits.
    #[must_use]
    pub fn first_bits(&self) -> Option<u64> {
        self.attempts.first().map(|a| a.bits)
    }
}

/// How an input went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputKind {
    /// Time passed, nothing was decided.
    Held,
    /// Every picture was dropped.
    Dropped,
    /// Some picture was a key.
    Key,
    /// Coded, no key.
    Inter,
}

impl InputKind {
    /// The rate log's `type` value (the encoder's `FrameType` names).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Held => "Held",
            Self::Dropped => "Dropped",
            Self::Key => "Key",
            Self::Inter => "Inter",
        }
    }
}

/// One structure choice ([`RateControl::plan_structure`]).
#[derive(Clone, Debug, PartialEq)]
pub struct StructureRecord {
    /// The patterns offered, each with whether flat cadences came with it.
    pub offered: Vec<(TemporalPattern, bool)>,
    /// The encoder's own pattern.
    pub encoder_pattern: TemporalPattern,
    /// The controller's answer, as given.
    pub choice: StructureChoice,
    /// Whether the answer was legal (else the encoder took its own choice).
    pub legal: bool,
}

/// A pattern's short name in the rate log.
const fn pattern_name(pattern: TemporalPattern) -> &'static str {
    match pattern {
        TemporalPattern::Flat => "flat",
        TemporalPattern::TwoLayer => "L1T2",
        TemporalPattern::ThreeLayer => "L1T3",
    }
}

impl StructureRecord {
    /// The rate log's `structure_offered`: the patterns, `;`-separated, a
    /// flat one with cadence periods as `flat+cadence`.
    #[must_use]
    pub fn offered_text(&self) -> String {
        self.offered
            .iter()
            .map(|&(pattern, cadence)| {
                let suffix = if cadence { "+cadence" } else { "" };
                format!("{}{suffix}", pattern_name(pattern))
            })
            .collect::<Vec<_>>()
            .join(";")
    }

    /// The rate log's `structure_choice`: `encoder`, a pattern, a flat one
    /// with its cadence's period as `flat@8`; prefixed `illegal:` when
    /// refused.
    #[must_use]
    pub fn choice_text(&self) -> String {
        let choice = match self.choice {
            StructureChoice::EncoderChoice => "encoder".to_owned(),
            StructureChoice::Pattern {
                pattern,
                flat_cadence: None,
            } => pattern_name(pattern).to_owned(),
            StructureChoice::Pattern {
                pattern,
                flat_cadence: Some(cadence),
            } => format!("{}@{}", pattern_name(pattern), cadence.period()),
        };
        if self.legal {
            choice
        } else {
            format!("illegal:{choice}")
        }
    }
}

/// One input's trace: its pictures and the replay around them.
#[derive(Clone, Debug, PartialEq)]
pub struct InputRow {
    /// Input ordinal, 0 the first `advance`.
    pub input: u64,
    /// Capture time: the sum of the `advance` intervals.
    pub time: Duration,
    /// The interval `advance` reported for it.
    pub elapsed: Duration,
    /// The target in force, bits per second.
    pub target_bps: u64,
    /// The replay's capacity in force, bits.
    pub capacity_bits: f64,
    /// The replay's queue after the input's drain and after its pictures.
    pub queue_before: f64,
    /// See `queue_before`.
    pub queue_after: f64,
    /// Its pictures in coding order; empty for a held input.
    pub pictures: Vec<PictureRow>,
    /// Bits the stream's container added around its pictures
    /// (`KeptStats::container_bits`: VP9's superframe index or escape byte
    /// on a spatial unit); 0 elsewhere.
    pub container_bits: u64,
    /// Inputs with a picture coded more than once so far, this one included
    /// (the rate log's cumulative `recoded_frames`).
    pub recoded_inputs: u64,
    /// The native quantizer (QP or `base_q_idx`) of the last picture coded
    /// so far, as the encoder notes it ([`Traced::note_native_quantizer`]):
    /// the rate log's `qp`. Not part of the trait (steps are
    /// codec-neutral there); `None` before the encoder notes one.
    pub native_quantizer: Option<u32>,
    /// The structure choice made at the input, if one was asked.
    pub structure: Option<StructureRecord>,
    /// On a spatial stream, the layers due and the layers kept
    /// ([`RateControl::plan_unit`], its answer as [`kept_prefix`] clamps
    /// it); `None` on a held input and on a single-layer stream.
    pub unit_plan: Option<UnitPlan>,
    /// The controller's own state after the input's advance
    /// ([`RateControl::debug_state`]), empty where it reports none.
    pub controller_state: Vec<(&'static str, f64)>,
}

/// One spatial input's layer plan ([`InputRow::unit_plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitPlan {
    /// Layers due.
    pub due: u8,
    /// Layers the encoder codes (0: the whole input dropped).
    pub kept: u8,
}

impl InputRow {
    /// How it went.
    #[must_use]
    pub fn kind(&self) -> InputKind {
        let coded = || self.pictures.iter().filter(|p| p.kept.is_some());
        if self.unit_plan.is_some_and(|plan| plan.kept == 0) {
            InputKind::Dropped
        } else if self.pictures.is_empty() {
            InputKind::Held
        } else if coded().next().is_none() {
            InputKind::Dropped
        } else if coded().any(|p| p.params.kind == FrameKind::Key) {
            InputKind::Key
        } else {
            InputKind::Inter
        }
    }

    /// Bits transmitted for it: its pictures' kept bits and the container's
    /// around them.
    #[must_use]
    pub fn bits(&self) -> u64 {
        self.pictures
            .iter()
            .filter_map(|p| p.kept)
            .map(|a| a.bits)
            .sum::<u64>()
            + self.container_bits
    }

    /// The most codings of one of its pictures.
    #[must_use]
    pub fn codings(&self) -> usize {
        self.pictures
            .iter()
            .map(|p| p.attempts.len())
            .max()
            .unwrap_or(0)
    }

    /// The forecasts of its coded pictures summed, when every one has one.
    #[must_use]
    pub fn forecast_bits(&self) -> Option<f64> {
        self.coded().map(PictureRow::forecast_bits).sum()
    }

    /// The first codings of its coded pictures summed.
    #[must_use]
    pub fn first_bits(&self) -> Option<u64> {
        self.coded().map(PictureRow::first_bits).sum()
    }

    fn coded(&self) -> impl Iterator<Item = &PictureRow> {
        self.pictures.iter().filter(|p| p.kept.is_some())
    }
}

/// A gross failure, raised as it happens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Warning {
    /// A first coding more than the limit over or under its forecast.
    ForecastMiss {
        /// Input ordinal.
        input: u64,
        /// Spatial layer id.
        spatial: u8,
        /// Temporal layer id.
        temporal: u8,
        /// The decision's `forecast_bits`.
        forecast: f64,
        /// The first coding's bits.
        first: u64,
        /// `first / forecast`, both floored at a quarter frame drain.
        ratio: f64,
    },
    /// The replay's queue over its capacity by bits this picture added
    /// (bits carried over a capacity cut are not counted against it).
    BufferOverrun {
        /// Input ordinal.
        input: u64,
        /// The replay's queue after the picture, bits.
        queue: f64,
        /// The configured capacity, bits.
        capacity: f64,
    },
    /// A non-key input over the limit in frame drains.
    OversizedPicture {
        /// Input ordinal.
        input: u64,
        /// The input's kept bits so far.
        bits: u64,
        /// `bits` over one frame's drain at the target.
        drains: f64,
    },
    /// Kept bits over the sliding window above the ceiling share of the
    /// channel.
    RateOffTarget {
        /// The input that completed the window.
        input: u64,
        /// Kept bits over the channel's bits at the target.
        ratio: f64,
        /// The window's length.
        window: Duration,
    },
    /// A picture coded more times than the limit.
    Retries {
        /// Input ordinal.
        input: u64,
        /// Spatial layer id.
        spatial: u8,
        /// Its codings.
        codings: usize,
    },
    /// The first coded picture without a forecast: from here the
    /// controller's forecasts cannot be judged (C3); counted in
    /// [`TraceCounts::no_forecast`], raised once.
    NoForecast {
        /// Input ordinal.
        input: u64,
    },
    /// A structure answer outside the options offered: the encoder coded its
    /// own choice.
    IllegalStructure {
        /// Input ordinal.
        input: u64,
    },
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ForecastMiss {
                input,
                spatial,
                temporal,
                forecast,
                first,
                ratio,
            } => write!(
                f,
                "FORECAST MISS input {input} S{spatial}T{temporal}: first coding {first} b \
                 vs forecast {forecast:.0} b = {ratio:.2}x"
            ),
            Self::BufferOverrun {
                input,
                queue,
                capacity,
            } => write!(
                f,
                "BUFFER OVERRUN input {input}: queue {queue:.0} b over capacity {capacity:.0} b"
            ),
            Self::OversizedPicture {
                input,
                bits,
                drains,
            } => write!(
                f,
                "OVERSIZED PICTURE input {input}: non-key {bits} b = {drains:.1} frame drains"
            ),
            Self::RateOffTarget {
                input,
                ratio,
                window,
            } => write!(
                f,
                "RATE OFF TARGET at input {input}: {ratio:.3} of the target over the last {:.1} s",
                window.as_secs_f64()
            ),
            Self::Retries {
                input,
                spatial,
                codings,
            } => write!(f, "RETRIES input {input} S{spatial}: {codings} codings"),
            Self::NoForecast { input } => write!(
                f,
                "NO FORECAST from input {input}: the controller gives no forecast_bits; its \
                 forecasts cannot be judged (C3)"
            ),
            Self::IllegalStructure { input } => write!(
                f,
                "ILLEGAL STRUCTURE input {input}: the controller chose a structure not offered; \
                 the encoder's own was coded"
            ),
        }
    }
}

/// How often each warning fired, and the pictures without a forecast.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceCounts {
    /// [`Warning::ForecastMiss`] raised.
    pub forecast_miss: u64,
    /// [`Warning::BufferOverrun`] raised.
    pub buffer_overrun: u64,
    /// [`Warning::OversizedPicture`] raised.
    pub oversized_picture: u64,
    /// [`Warning::RateOffTarget`] raised (once per excursion).
    pub rate_off_target: u64,
    /// [`Warning::Retries`] raised.
    pub retries: u64,
    /// Coded pictures whose decision had no `forecast_bits`.
    pub no_forecast: u64,
    /// [`Warning::IllegalStructure`] raised.
    pub illegal_structure: u64,
}

/// The leaky bucket, replayed from the calls.
#[derive(Clone, Copy, Debug, Default)]
struct Bucket {
    queued: f64,
    capacity: f64,
    drain_bps: f64,
    /// Bits queued when the capacity was cut, still draining: an overrun
    /// only by these is the past rate's, not this picture's (the checker's
    /// `Run::overruns` convention).
    carried: f64,
}

impl Bucket {
    fn configure(&mut self, config: &RateConfig, first: bool) {
        let capacity = config.buffer_bits as f64;
        if first {
            self.queued = config.initial_queued_bits as f64;
        } else if capacity < self.capacity {
            self.carried = self.queued;
        } else if capacity > self.capacity {
            self.carried = 0.;
        }
        self.capacity = capacity;
        self.drain_bps = config.peak_bps.unwrap_or(config.target_bps) as f64;
    }

    fn drain(&mut self, elapsed: Duration) {
        let drained = self.drain_bps * elapsed.as_secs_f64();
        self.queued = (self.queued - drained).max(0.);
        self.carried = (self.carried - drained).max(0.);
    }

    /// Add kept bits; whether they overran the capacity.
    fn add(&mut self, bits: u64) -> bool {
        self.queued += bits as f64;
        bits > 0 && self.queued - self.carried > self.capacity
    }
}

/// The sliding window of (seconds, channel bits, kept bits) per input.
#[derive(Clone, Debug, Default)]
struct RateWindow {
    inputs: VecDeque<(f64, f64, f64)>,
    /// Off target at the last judgement: a warning fires on entering.
    off: bool,
}

impl RateWindow {
    /// Add an input; the window's rate as a share of its channel, once the
    /// window is full.
    fn push(&mut self, seconds: f64, channel: f64, bits: f64, window: f64) -> Option<f64> {
        self.inputs.push_back((seconds, channel, bits));
        let total = |inputs: &VecDeque<(f64, f64, f64)>| inputs.iter().map(|i| i.0).sum::<f64>();
        while self
            .inputs
            .front()
            .is_some_and(|first| total(&self.inputs) - first.0 >= window)
        {
            self.inputs.pop_front();
        }
        let channel: f64 = self.inputs.iter().map(|i| i.1).sum();
        (total(&self.inputs) >= window && channel > 0.)
            .then(|| self.inputs.iter().map(|i| i.2).sum::<f64>() / channel)
    }
}

/// See the module doc.
#[derive(Debug)]
pub struct Traced<R> {
    inner: R,
    limits: TraceLimits,
    config: Option<RateConfig>,
    bucket: Bucket,
    inputs: u64,
    time: Duration,
    recoded: u64,
    /// The last native quantizer the encoder noted.
    native_quantizer: Option<u32>,
    current: Option<InputRow>,
    rows: VecDeque<InputRow>,
    warnings: VecDeque<Warning>,
    counts: TraceCounts,
    window: RateWindow,
    /// The current input already raised OVERSIZED PICTURE.
    oversized: bool,
    /// Whether a rate log reads the rows ([`Self::set_logged`]).
    logged: bool,
    /// Whether a reader takes the warnings ([`Self::set_warned`]).
    warned: bool,
}

impl<R: RateControl> Traced<R> {
    /// Trace `inner` with the default limits.
    pub fn new(inner: R) -> Self {
        Self::with_limits(inner, TraceLimits::default())
    }

    /// Trace `inner`, warning at `limits`.
    pub fn with_limits(inner: R, limits: TraceLimits) -> Self {
        Self {
            inner,
            limits,
            config: None,
            bucket: Bucket::default(),
            inputs: 0,
            time: Duration::ZERO,
            recoded: 0,
            native_quantizer: None,
            current: None,
            rows: VecDeque::new(),
            warnings: VecDeque::new(),
            counts: TraceCounts::default(),
            window: RateWindow::default(),
            oversized: false,
            logged: true,
            warned: true,
        }
    }

    /// The traced controller.
    pub fn inner(&self) -> &R {
        &self.inner
    }

    /// Whether a rate log reads the rows (on from the start): without one,
    /// no completed input is kept for [`Self::take_row`] (a caller that never
    /// takes them would hold every input's record), and each picture's
    /// [`FrameParams::complexity`] is not read for its row, so its block sums
    /// are made only where the controller reads them.
    pub fn set_logged(&mut self, logged: bool) {
        self.logged = logged;
    }

    /// Whether a reader takes the warnings (on from the start): without one,
    /// no warning is kept for [`Self::take_warning`]; [`Self::counts`] counts
    /// them all the same.
    pub fn set_warned(&mut self, warned: bool) {
        self.warned = warned;
    }

    /// The completed inputs not yet taken.
    pub fn rows(&self) -> impl Iterator<Item = &InputRow> {
        self.rows.iter()
    }

    /// The oldest completed input, removed (an input completes at the next
    /// `advance`, or at [`Self::finish`]).
    pub fn take_row(&mut self) -> Option<InputRow> {
        self.rows.pop_front()
    }

    /// The oldest warning not yet taken.
    pub fn take_warning(&mut self) -> Option<Warning> {
        self.warnings.pop_front()
    }

    /// Warning counts so far.
    pub fn counts(&self) -> TraceCounts {
        self.counts
    }

    /// The replay's queue, bits.
    pub fn queued_bits(&self) -> f64 {
        self.bucket.queued
    }

    /// The encoder codes the picture in hand at a step other than the one
    /// its decision priced (a quantizer forced by `--qp-replay`, a coded
    /// repeat at the last picture's): the decision's forecast was for
    /// another action, so it is not judged (no FORECAST MISS) and the rate
    /// log leaves the picture's forecast empty.
    pub fn note_step_overridden(&mut self) {
        if let Some(PictureRow {
            decision: DecisionRecord::Code { forecast_bits, .. },
            step_overridden,
            ..
        }) = self.picture()
        {
            *forecast_bits = None;
            *step_overridden = true;
        }
    }

    /// The encoder coded the picture just kept at native quantizer
    /// `quantizer` (QP or `base_q_idx`): recorded for the rate log's `qp`,
    /// which the checker reads for its finest-step excuse (C2).
    pub fn note_native_quantizer(&mut self, quantizer: u32) {
        self.native_quantizer = Some(quantizer);
        if let Some(row) = self.current.as_mut() {
            row.native_quantizer = Some(quantizer);
        }
    }

    /// Complete the last input (at the end of the stream).
    pub fn finish(&mut self) {
        self.close_input();
    }

    /// One frame's drain at the target: bits per nominal input interval.
    fn frame_drain(&self) -> f64 {
        self.config.as_ref().map_or(0., |c| {
            c.target_bps as f64 * f64::from(c.frame_rate.den) / f64::from(c.frame_rate.num.max(1))
        })
    }

    fn warn(&mut self, warning: Warning) {
        let counts = &mut self.counts;
        match warning {
            Warning::ForecastMiss { .. } => counts.forecast_miss += 1,
            Warning::BufferOverrun { .. } => counts.buffer_overrun += 1,
            Warning::OversizedPicture { .. } => counts.oversized_picture += 1,
            Warning::RateOffTarget { .. } => counts.rate_off_target += 1,
            Warning::Retries { .. } => counts.retries += 1,
            Warning::IllegalStructure { .. } => counts.illegal_structure += 1,
            // counted per picture in `compute`, raised once
            Warning::NoForecast { .. } => {}
        }
        if self.warned {
            self.warnings.push_back(warning);
        }
    }

    fn open_input(&mut self, elapsed: Duration) {
        self.close_input();
        self.bucket.drain(elapsed);
        self.time += elapsed;
        self.current = Some(InputRow {
            input: self.inputs,
            time: self.time,
            elapsed,
            target_bps: self.config.as_ref().map_or(0, |c| c.target_bps),
            capacity_bits: self.bucket.capacity,
            queue_before: self.bucket.queued,
            queue_after: self.bucket.queued,
            pictures: Vec::new(),
            container_bits: 0,
            recoded_inputs: self.recoded,
            native_quantizer: self.native_quantizer,
            structure: None,
            unit_plan: None,
            controller_state: Vec::new(),
        });
        self.inputs += 1;
        self.oversized = false;
    }

    fn close_input(&mut self) {
        let Some(mut row) = self.current.take() else {
            return;
        };
        if row.codings() > 1 {
            self.recoded += 1;
        }
        row.recoded_inputs = self.recoded;
        let seconds = row.elapsed.as_secs_f64();
        if seconds > 0. {
            let window = self.limits.rate_window.as_secs_f64();
            let channel = row.target_bps as f64 * seconds;
            let ratio = self
                .window
                .push(seconds, channel, row.bits() as f64, window);
            let off = ratio.is_some_and(|r| r > self.limits.rate_ceiling);
            if off && !self.window.off {
                self.warn(Warning::RateOffTarget {
                    input: row.input,
                    ratio: ratio.unwrap_or_default(),
                    window: self.limits.rate_window,
                });
            }
            self.window.off = off;
        }
        if self.logged {
            self.rows.push_back(row);
        }
    }

    /// The picture being coded.
    fn picture(&mut self) -> Option<&mut PictureRow> {
        self.current.as_mut()?.pictures.last_mut()
    }

    /// Record a coding of the current picture; the forecast check on its
    /// first.
    fn record_attempt(&mut self, attempt: Attempt) {
        let floor = self.frame_drain() / 4.;
        let input = self.current.as_ref().map_or(0, |r| r.input);
        let factor = self.limits.forecast_miss_factor;
        let Some(picture) = self.picture() else {
            return;
        };
        picture.attempts.push(attempt);
        let (Some(forecast), 1) = (picture.forecast_bits(), picture.attempts.len()) else {
            return;
        };
        let ratio = (attempt.bits as f64).max(floor) / forecast.max(floor);
        if !(1. / factor..=factor).contains(&ratio) {
            let (spatial, temporal) = (picture.params.spatial, picture.params.temporal);
            self.warn(Warning::ForecastMiss {
                input,
                spatial,
                temporal,
                forecast,
                first: attempt.bits,
                ratio,
            });
        }
    }

    /// The coding `attempt` was kept, its input's container adding
    /// `container_bits` to the queue (`KeptStats::container_bits`).
    fn keep(&mut self, attempt: Attempt, container_bits: u64) {
        // An attempt the controller accepted (or one the encoder would not
        // re-code: no strictly coarser quantizer) is kept as it was tried:
        // the same coding, already recorded. A re-code is at a strictly
        // coarser quantizer, so a new coding never repeats the last step.
        if self.picture().and_then(|p| p.attempts.last()) != Some(&attempt) {
            self.record_attempt(attempt);
        }
        let overran = self.bucket.add(attempt.bits + container_bits);
        let queue = self.bucket.queued;
        let drain = self.frame_drain();
        let Some(row) = self.current.as_mut() else {
            return;
        };
        row.queue_after = queue;
        row.container_bits += container_bits;
        let (input, capacity, bits) = (row.input, row.capacity_bits, row.bits() + attempt.bits);
        let non_key = row.pictures.iter().all(|p| p.params.kind != FrameKind::Key);
        let Some(picture) = row.pictures.last_mut() else {
            return;
        };
        picture.kept = Some(attempt);
        picture.queue_after = queue;
        let (spatial, codings) = (picture.params.spatial, picture.attempts.len());
        if overran {
            self.warn(Warning::BufferOverrun {
                input,
                queue,
                capacity,
            });
        }
        let drains = bits as f64 / drain.max(1.);
        if non_key && !self.oversized && drains > self.limits.oversized_drains {
            self.oversized = true;
            self.warn(Warning::OversizedPicture {
                input,
                bits,
                drains,
            });
        }
        if codings > self.limits.max_codings {
            self.warn(Warning::Retries {
                input,
                spatial,
                codings,
            });
        }
    }
}

impl<R: RateControl> RateControl for Traced<R> {
    fn configure(&mut self, config: &RateConfig) {
        self.inner.configure(config);
        self.bucket.configure(config, self.config.is_none());
        self.config = Some(config.clone());
    }

    fn advance(&mut self, elapsed: Duration) {
        self.inner.advance(elapsed);
        self.open_input(elapsed);
        if let Some(row) = self.current.as_mut() {
            row.controller_state = self.inner.debug_state();
        }
    }

    fn compute(&mut self, frame: &FrameParams<'_>) -> Decision<'_> {
        if self.current.is_none() {
            // A compute without its advance breaks the call order; trace it
            // as an input of no time rather than lose it.
            self.open_input(Duration::ZERO);
        }
        // The decision borrows the inner controller (its block map), so it
        // is recorded through the other fields directly.
        let decision = self.inner.compute(frame);
        let complexity = if self.logged {
            frame.complexity.values()
        } else {
            ComplexityValues::default()
        };
        let mut params = PictureParams::new(frame, complexity);
        if self.logged {
            params.zero_sad_bins = frame.blocks.as_ref().and_then(zero_sad_bins);
        }
        let record = DecisionRecord::from(&decision);
        let queue = self.bucket.queued;
        let Some(row) = self.current.as_mut() else {
            return decision;
        };
        let input = row.input;
        row.pictures.push(PictureRow {
            params,
            decision: record,
            step_overridden: false,
            attempts: Vec::new(),
            retries: Vec::new(),
            kept: None,
            queue_before: queue,
            queue_after: queue,
            refreshed_cells: None,
            kept_facts: KeptFacts::default(),
        });
        if let DecisionRecord::Code {
            forecast_bits: None,
            ..
        } = record
        {
            self.counts.no_forecast += 1;
            // Raised once, counted above (`warn` would borrow the whole trace
            // while the decision borrows the controller).
            if self.counts.no_forecast == 1 && self.warned {
                self.warnings.push_back(Warning::NoForecast { input });
            }
        }
        decision
    }

    fn feedback(&mut self, event: Feedback<'_>) -> Option<Retry> {
        let answer = self.inner.feedback(event);
        match event {
            Feedback::Trial(attempt) => {
                self.record_attempt(attempt);
                if let (Some(retry), Some(picture)) = (answer, self.picture()) {
                    picture.retries.push(retry);
                }
            }
            Feedback::Kept(attempt, stats) => {
                self.keep(attempt, stats.container_bits);
                if let Some(picture) = self.picture() {
                    picture.refreshed_cells = stats
                        .refreshed_cells
                        .map(|cells| cells.iter().filter(|&&refreshed| refreshed).count());
                    picture.kept_facts = KeptFacts::from(&stats);
                }
            }
        }
        answer
    }

    fn plan_structure(&mut self, options: &StructureOptions<'_>) -> StructureChoice {
        let choice = self.inner.plan_structure(options);
        if self.current.is_none() {
            self.open_input(Duration::ZERO);
        }
        let legal = options.admits(choice);
        let input = self.current.as_ref().map_or(0, |row| row.input);
        if let Some(row) = self.current.as_mut() {
            row.structure = Some(StructureRecord {
                offered: options
                    .options
                    .iter()
                    .map(|o| (o.pattern, !o.flat_cadences.is_empty()))
                    .collect(),
                encoder_pattern: options.encoder_pattern,
                choice,
                legal,
            });
        }
        if !legal {
            self.warn(Warning::IllegalStructure { input });
        }
        choice
    }

    fn returns_block_maps(&self) -> bool {
        self.inner.returns_block_maps()
    }

    fn measurements(&self) -> Measurements {
        self.inner.measurements()
    }

    fn debug_state(&self) -> Vec<(&'static str, f64)> {
        self.inner.debug_state()
    }

    fn statistics(&self) -> Option<ControllerStats> {
        self.inner.statistics()
    }

    fn hold_view(&self) -> Option<HoldView> {
        self.inner.hold_view()
    }

    fn receiver_report(&mut self, report: ReceiverReport) {
        self.inner.receiver_report(report);
    }

    fn plan_unit(&mut self, due: &[LayerDue]) -> u8 {
        let answer = self.inner.plan_unit(due);
        if self.current.is_none() {
            self.open_input(Duration::ZERO);
        }
        if let Some(row) = self.current.as_mut() {
            row.unit_plan = Some(UnitPlan {
                due: u8::try_from(due.len()).unwrap_or(u8::MAX),
                kept: kept_prefix(due, answer),
            });
        }
        answer
    }

    fn hold_view_of(&self, spatial: u8) -> Option<HoldView> {
        self.inner.hold_view_of(spatial)
    }
}

/// A boxed controller is a controller: lets the encoder trace whichever
/// implementation `rate.controller` built (`Traced<Box<dyn RateControl>>`).
impl<R: RateControl + ?Sized> RateControl for Box<R> {
    fn configure(&mut self, config: &RateConfig) {
        (**self).configure(config);
    }

    fn advance(&mut self, elapsed: Duration) {
        (**self).advance(elapsed);
    }

    fn compute(&mut self, frame: &FrameParams<'_>) -> Decision<'_> {
        (**self).compute(frame)
    }

    fn feedback(&mut self, event: Feedback<'_>) -> Option<Retry> {
        (**self).feedback(event)
    }

    fn plan_structure(&mut self, options: &StructureOptions<'_>) -> StructureChoice {
        (**self).plan_structure(options)
    }

    fn returns_block_maps(&self) -> bool {
        (**self).returns_block_maps()
    }

    fn measurements(&self) -> Measurements {
        (**self).measurements()
    }

    fn debug_state(&self) -> Vec<(&'static str, f64)> {
        (**self).debug_state()
    }

    fn statistics(&self) -> Option<ControllerStats> {
        (**self).statistics()
    }

    fn hold_view(&self) -> Option<HoldView> {
        (**self).hold_view()
    }

    fn receiver_report(&mut self, report: ReceiverReport) {
        (**self).receiver_report(report);
    }

    fn plan_unit(&mut self, due: &[LayerDue]) -> u8 {
        (**self).plan_unit(due)
    }

    fn hold_view_of(&self, spatial: u8) -> Option<HoldView> {
        (**self).hold_view_of(spatial)
    }
}

/// The rate log's header. The first ten columns are the ones the stability
/// checker reads, by the encoder's names and units (`bytes` in bytes, rates
/// in bit/s, `qp` a native index, the rest in bits); the `trace_` columns
/// are the replay's, the rest the per-picture detail (pictures separated by
/// `|`, attempts by `;`; `block_maps` 1 where the controller returned a
/// per-cell offset map; `structure_offered` / `structure_choice` the
/// structure choice made at the input, [`StructureRecord`]). The last
/// columns are what each picture's size is modelled from (`FrameParams`),
/// empty where unknown: its cadence place as `b` or `o` (base, ordinary)
/// then `position/length`, the repeat flag, frame hold's test of the input
/// ([`hold_text`]), the reference step, the
/// complexity means, every attempt's effective step
/// (`tools/dev/rc_size_model_fit.py` refits the size model from them), the
/// picture's ids ([`facts::ids_text`]) and its per-cell facts' sums
/// ([`CellFacts::text`]), the kept coding's ([`KeptFacts::text`]), and the
/// controller's own state ([`RateControl::debug_state`]). Tools read
/// columns by name.
pub const CSV_HEADER: &str = "frame,type,bytes,codings,recoded_frames,target_bps,\
temporal_layer,forecast_first_bits,first_coding_bits,qp,time_us,pictures,steps,\
effective_steps,block_maps,refreshed_cells,max_bits,target_bits,attempts,\
trace_queue_before_bits,trace_queue_after_bits,trace_capacity_bits,structure_offered,\
structure_choice,cadence,repeat,hold,reference_step,intra_variance,zero_motion_sad,mc_sad,\
source_change_sad,low_motion_share,camera_motion,compensable_share,attempt_effective_steps,\
picture_ids,cell_facts,kept_facts,controller_state,unit_plan,zero_sad_bins";

/// Frame hold's test of an input as a rate-log cell: what decided, then
/// `@level/last`, the sample steps of the inter level and of the last key or
/// high-quality picture the test read.
fn hold_text(trace: HoldTrace) -> String {
    let verdict = match trace.verdict {
        HoldVerdict::Held => "held",
        HoldVerdict::Refine => "refine",
        HoldVerdict::Changed => "changed",
        HoldVerdict::NearExceeded => "near_exceeded",
        HoldVerdict::NearExceededLuma => "near_exceeded_luma",
        HoldVerdict::NotComparable => "not_comparable",
        HoldVerdict::Recurrence => "recurrence",
        HoldVerdict::Refinement => "refinement",
    };
    format!("{verdict}@{:.3}/{:.3}", trace.level_step, trace.last_step)
}

/// Write [`CSV_HEADER`].
///
/// # Errors
/// The writer's.
pub fn write_csv_header(out: &mut impl Write) -> io::Result<()> {
    writeln!(out, "{CSV_HEADER}")
}

/// Write one input's line under [`CSV_HEADER`].
///
/// # Errors
/// The writer's.
pub fn write_csv_row(out: &mut impl Write, row: &InputRow) -> io::Result<()> {
    let optional = |value: Option<u64>| value.map_or_else(String::new, |v| v.to_string());
    // A controller's bits are real numbers; the log keeps whole bits.
    let optional_bits = |value: Option<f64>| value.map_or_else(String::new, |v| format!("{v:.0}"));
    let per_picture = |f: &dyn Fn(&PictureRow) -> String| {
        row.pictures.iter().map(f).collect::<Vec<_>>().join("|")
    };
    let decided =
        |p: &PictureRow, pick: fn(Option<f64>, Option<f64>) -> Option<f64>| match p.decision {
            DecisionRecord::Code {
                max_bits,
                target_bits,
                ..
            } => optional_bits(pick(max_bits, target_bits)),
            DecisionRecord::Drop => "drop".into(),
        };
    let coded = row.kind() != InputKind::Held && row.kind() != InputKind::Dropped;
    let (forecast, first) = if coded {
        (row.forecast_bits(), row.first_bits())
    } else {
        (None, None)
    };
    write!(
        out,
        "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.0},{:.0},{:.0},{},{}",
        row.input,
        row.kind().name(),
        row.bits().div_ceil(8),
        row.codings(),
        row.recoded_inputs,
        row.target_bps,
        row.pictures.first().map_or(0, |p| p.params.temporal),
        optional_bits(forecast),
        optional(first),
        optional(row.native_quantizer.map(u64::from)),
        row.time.as_micros(),
        row.pictures.len(),
        per_picture(&|p| p
            .kept
            .map_or_else(String::new, |a| format!("{:.3}", a.step))),
        per_picture(&|p| p
            .kept
            .map_or_else(String::new, |a| format!("{:.3}", a.effective_step))),
        per_picture(&|p| match p.decision {
            DecisionRecord::Code { block_map, .. } => u8::from(block_map).to_string(),
            DecisionRecord::Drop => String::new(),
        }),
        per_picture(&|p| p
            .refreshed_cells
            .map_or_else(String::new, |n| n.to_string())),
        per_picture(&|p| decided(p, |max, _| max)),
        per_picture(&|p| decided(p, |_, target| target)),
        per_picture(&|p| p
            .attempts
            .iter()
            .map(|a| format!("{}@{:.3}", a.bits, a.step))
            .collect::<Vec<_>>()
            .join(";")),
        row.queue_before,
        row.queue_after,
        row.capacity_bits,
        row.structure
            .as_ref()
            .map_or_else(String::new, StructureRecord::offered_text),
        row.structure
            .as_ref()
            .map_or_else(String::new, StructureRecord::choice_text),
    )?;
    write_model_columns(out, row)
}

/// The size-model inputs closing a rate-log line ([`CSV_HEADER`]).
fn write_model_columns(out: &mut impl Write, row: &InputRow) -> io::Result<()> {
    let per_picture = |f: &dyn Fn(&PictureRow) -> String| {
        row.pictures.iter().map(f).collect::<Vec<_>>().join("|")
    };
    let measured = |value: Option<f32>| value.map_or_else(String::new, |v| format!("{v:.4}"));
    let columns = [
        per_picture(&|p| {
            p.params.cadence.map_or_else(String::new, |place| {
                let role = if place.role == PictureRole::Base {
                    'b'
                } else {
                    'o'
                };
                format!("{role}{}/{}", place.position, place.length)
            })
        }),
        per_picture(&|p| u8::from(p.params.repeat).to_string()),
        per_picture(&|p| p.params.hold.map_or_else(String::new, hold_text)),
        per_picture(&|p| {
            p.params
                .reference_step
                .map_or_else(String::new, |step| format!("{step:.3}"))
        }),
        per_picture(&|p| format!("{:.4}", p.params.complexity.intra_variance)),
        per_picture(&|p| measured(p.params.complexity.zero_motion_sad)),
        per_picture(&|p| measured(p.params.complexity.mc_sad)),
        per_picture(&|p| measured(p.params.complexity.source_change_sad)),
        per_picture(&|p| measured(p.params.complexity.low_motion_share)),
        per_picture(&|p| measured(p.params.complexity.camera_motion)),
        per_picture(&|p| measured(p.params.complexity.compensable_share)),
        per_picture(&|p| {
            p.attempts
                .iter()
                .map(|a| format!("{:.3}", a.effective_step))
                .collect::<Vec<_>>()
                .join(";")
        }),
        per_picture(&|p| facts::ids_text(&p.params.ids)),
        per_picture(&|p| p.params.blocks.map_or_else(String::new, |f| f.text())),
        per_picture(&|p| p.kept_facts.text()),
        row.controller_state
            .iter()
            .map(|(name, value)| format!("{name}={value:.3}"))
            .collect::<Vec<_>>()
            .join(";"),
        row.unit_plan
            .map_or_else(String::new, |plan| format!("{}/{}", plan.kept, plan.due)),
        per_picture(&|p| {
            p.params.zero_sad_bins.map_or_else(String::new, |bins| {
                bins.iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join("/")
            })
        }),
    ];
    writeln!(out, ",{}", columns.join(","))
}

#[cfg(test)]
mod tests;
