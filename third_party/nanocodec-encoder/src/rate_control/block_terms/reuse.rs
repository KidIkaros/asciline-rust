//! The temporal-reuse term of block AQ: a still block whose reconstruction
//! has become worse than its long-run quality is refined back, at the price
//! its reuse by later frames warrants.
//!
//! A still block is coded once and then copied, so a poor copy stays poor:
//! a starved key, a scene cut, a loss recovery, an intra refresh, a looping
//! source or a rate dip all leave still content worse than the stream can
//! afford, and nothing in ordinary mode decision notices (the residual of a
//! copy sits under the frame quantizer's dead zone). This term tracks the
//! reconstruction error of the 8x8 cells and makes the long-run quality a
//! fixed point the encoder returns to:
//!
//! - **Measurement.** A key measures every cell. On inter frames the
//!   engine marks every block it coded *dirty*, unless it copied the frame
//!   before at the zero vector (a static skip, or a block its backend
//!   reports as a copy); a clean copy keeps its error. Each inter frame
//!   tracks one row of cells in [`MEASURE_PERIOD`]: a cell whose source
//!   moved forgets its history, a still cell that is dirty, unknown or
//!   moved since its measurement is measured. Refined cells are measured
//!   in the frame that refines them. Measuring every row with a still cell
//!   on every frame cost H.264 `H.264 Faster` ~10% of its instructions and
//!   ~8% of its Jetson cycles; now ~3% (`docs/handoff/rate-control.md`).
//!
//! - **Target.** A cell's long-run quality is the better of what it had
//!   before a coding made it markedly worse (`restore`: the error before a
//!   jump beyond the measurement spread, kept until the cell is back or its
//!   source moves) and what coding it at the inter level would deliver: the
//!   error of its last coding scaled by the squared ratio of the steps
//!   (distortion grows with the squared step). The first restores content
//!   a later frame degraded; the second lifts content that never was coded
//!   well (a starved first key). Slow drift is not a jump and is left
//!   alone: refining it on `crowd_pp22_027` re-refined a fifth of the still
//!   cells every frame (H.264 600 kbps: -0.55 dB at equal rate).
//! - **Gate.** An inter frame refines a still cell when it is worse than
//!   its target beyond the measurement spread and its source's own
//!   frame-to-frame change (sensor noise: a copy holds an earlier frame's),
//!   when its price step can still lower its error, and at most once per
//!   doubling of its reuse. Only the degraded cells get an offset (block AQ
//!   averages them over the codec's quantizer square), so the term costs
//!   nothing where nothing degraded.
//! - **Price.** A block reused by `R` later frames carries its distortion
//!   into each of them while its bits are paid once: minimising
//!   `D·(1 + R) + λ·bits` is the frame's problem at `λ / (1 + R)`, and since
//!   λ grows with the squared step in every codec, its step may be the
//!   frame's over `sqrt(1 + R)` ([`REUSE_QP_PER_OCTAVE`] per octave of
//!   `1 + R`; x264's mb-tree and libaom's TPL derive the same weight from a
//!   lookahead). `R` is measured: a block still for `r` frames is expected
//!   to stay still `r` more (the only scale-free estimate from a run
//!   length), never past the next scheduled key. The step never goes below
//!   the cell's noise, which the next frame replaces.
//! - **Keys** code every block again: a still cell gets the step that keeps
//!   it no worse than it is (or its target, if better), no finer than its
//!   price; `persist.reuse_keys` leaves them at the key's own quantizer,
//!   always or when the buffer bounds the key ([`ReuseRefine::key_cells`]).
//!
//! Measured: `crates/nc-cli/tests/static_recovery.rs`; the looped waterfall
//! in `docs/handoff/rate-control.md`.
//!
//! One implementation for every controller: plain facts in (each cell's
//! still runs and source change, the coded blocks as [`BlockRecord`]s, the
//! cells' squared errors through [`CellErrors`]), per-cell offsets out. The
//! encoder's block planner feeds it from its analysis and measures with
//! the reuse kernel (`reuse.rs`); a plugged controller from
//! the rate-control interface's facts (`default_controller.rs`), measuring through
//! the kept picture's errors the interface lends (`KeptStats::cell_errors`)
//! with the same kernel.

use nc_analysis::noise::LUMA_SIGMA_PER_LEVEL_SIGMA;

use crate::qp_cadence::{QP_UNITS_PER_OCTAVE, step_ratio};

/// QP units finer per octave of `1 + R` (reuse count): the step scales with
/// `(1 + R)^(-1/2)` because λ is proportional to the squared step.
const REUSE_QP_PER_OCTAVE: f64 = QP_UNITS_PER_OCTAVE / 2.;
/// log2 of the side of a measurement cell (the pre-analysis 8x8 grid).
const CELL_LOG2: u8 = 3;
/// Side of a measurement cell.
const CELL: usize = 1 << CELL_LOG2;
/// Samples per cell.
const CELL_SAMPLES: f64 = (CELL * CELL) as f64;
/// Half-level samples in a cell: what the scene's change of it sums over.
const CELL_LEVEL_SAMPLES: f64 = nc_analysis::scene_change::LEVEL_SAMPLES as f64;
/// Mean squared error of a uniform quantiser per squared step (`Δ²/12`):
/// how fine a step stays above a cell's noise.
const UNIFORM_NOISE_PER_SQUARED_STEP: f64 = 1. / 12.;
/// Mean squared value per squared mean absolute value of a zero-mean
/// Gaussian (`π/2`): turns a cell's frame-to-frame SAD into the mean
/// squared change of its source.
const GAUSSIAN_SQUARE_PER_SQUARED_ABS: f64 = std::f64::consts::FRAC_PI_2;
/// Spread of a cell's error measurement: three standard deviations of a
/// mean squared error over a cell's 64 samples (a Gaussian error's square
/// has relative deviation `sqrt(2)`, so the mean of 64 has `sqrt(2/64)`).
/// Copies of an unchanged reconstruction fluctuate within it with the
/// source's noise; a degraded re-coding (the looped waterfall's periodic
/// key: 3.5x) is far outside it.
const SPREAD: f64 = 1. + TOLERANCE_SIGMAS * std::f64::consts::SQRT_2 / CELL as f64;
/// Standard deviations of [`SPREAD`].
const TOLERANCE_SIGMAS: f64 = 3.;
/// How much looser [`ReuseRefine::plan`]'s prefilter is than the test it
/// guards: it computes the level's error in another order, which may round
/// differently in the last bits.
const PREFILTER_MARGIN: f64 = 1. - 1e-9;
/// Rounds [`degrade_below`] up past the f32 it is kept in (relative
/// rounding 2^-24).
const PREFILTER_ROUNDING: f64 = 1. + 1e-6;
/// [`ReuseRefine::flags`]: the cell's error is known.
const KNOWN: u8 = 1;
/// [`ReuseRefine::flags`]: the cell is owed an earlier error or has a
/// refinement attempt on record.
const OWES: u8 = 2;
/// [`ReuseRefine::flags`]: the cell is refined in the frame being coded.
const REFINED: u8 = 4;
/// [`ReuseRefine::flags`]: the cell was coded since its error was measured
/// (the measurement waits for its row's turn, [`MEASURE_PERIOD`]).
const DIRTY: u8 = 8;
/// An inter frame tracks one row of cells in this many (refined cells at
/// once; keys every cell). Noisy still content is re-coded with a small
/// residual every frame, and an error fluctuates around a level: tracking
/// every cell every frame cost ~5% of Jetson H.264 Faster cycles, and a
/// degradation is now caught, and refined, at most this many frames late.
const MEASURE_PERIOD: usize = 4;
/// Independent noise realisations in a cell's frame-to-frame change (its
/// source's noise variance is half the change).
const NOISE_REALISATIONS: f64 = 2.;

/// Most QP units [`ReuseRefine::hold_still`] codes a held cell coarser than
/// the frame: two octaves of step put any residual of its error deep in the
/// dead zone.
const MAX_HOLD_OFFSET: f64 = 12.;

/// Each cell's change since the previous source picture, as the scene
/// measured it: a level SAD over the cell's half-resolution samples
/// (`nc_analysis::SceneSad::level`).
pub(crate) trait SceneChange {
    /// Cells of the picture's 8x8 grid.
    fn cells(&self) -> usize;
    /// Cell `cell`'s change; `None` where not measured (no reference).
    fn change(&self, cell: usize) -> Option<u64>;
}

/// The squared luma error of the kept reconstruction against the source, a
/// run of cells at a time.
pub(crate) trait CellErrors {
    /// The squared errors of the `out.len()` cells of `row` from column
    /// `col`, each over its 64 samples of the coded picture.
    fn measure(&mut self, row: usize, col: usize, out: &mut [u32]);
}

/// A block the kept coding coded, as the term reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BlockRecord {
    /// Its top-left luma sample.
    pub origin: (usize, usize),
    /// Its exclusive bottom-right luma sample.
    pub end: (usize, usize),
    /// A copy of its reference at the zero vector.
    pub copy: bool,
    /// Its sample-domain quantizer step.
    pub step: f64,
}

/// What the reuse term needs to know about the frame being planned.
#[derive(Clone, Copy)]
pub(crate) struct ReuseFrame<'a> {
    /// Each cell's still run of this frame (also on key frames): its
    /// consecutive static pictures where it is still, 0 elsewhere
    /// (`nc_analysis::still::StillMap::runs`).
    pub still_runs: &'a [u8],
    /// Cells per row of the grid.
    pub cols: usize,
    /// Each cell's change since the previous source picture.
    pub scene: &'a dyn SceneChange,
    /// Whether every block is coded again (a key frame).
    pub key: bool,
    /// Frames until the next scheduled key frame, which ends every reuse
    /// (`None`: no key is scheduled).
    pub horizon: Option<u64>,
    /// The inter level's quantiser step in sample units (an orthonormal
    /// transform coefficient's step).
    pub sample_step: f64,
    /// QP units the frame itself is planned coarser than the inter level
    /// by its role (a QP cadence leaf frame), which a refinement takes
    /// back; 0 on other frames, and unused without
    /// `persist.reuse_level_price`.
    pub role_offset: f64,
    /// On a key: whether rate control's allowance bounds it
    /// (`LevelEngine::key_bound_by_allowance`; false when not asked,
    /// `ReuseRefine::wants_key_bound`).
    pub key_bound: bool,
}

impl ReuseFrame<'_> {
    /// Later frames expected to reuse a block still for `run` frames.
    fn reuse(&self, run: u8) -> u64 {
        self.horizon
            .map_or(u64::from(run), |h| h.min(u64::from(run)))
    }
}

/// The coding of the frame just coded, for [`ReuseRefine::observe`].
#[derive(Clone, Copy)]
pub(crate) struct CodedFrame<'a> {
    /// Whether every block was coded again (a key frame).
    pub key: bool,
    /// The frame quantizer's step in sample units.
    pub sample_step: f64,
    /// Each cell's source change, if the frame was analysed.
    pub scene: Option<&'a dyn SceneChange>,
    /// Each cell's static run (0 where the source moved) and still run,
    /// if the frame was analysed.
    pub runs: Option<(&'a [u8], &'a [u8])>,
}

/// The offsets being planned, and which cells have one.
struct PlannedOffsets {
    offsets: Vec<f64>,
    cells: Vec<usize>,
}

impl PlannedOffsets {
    /// Plan `cell` at `offset` (QP units).
    fn set(&mut self, cell: usize, offset: f64) {
        if offset != 0. {
            self.offsets[cell] = offset;
            self.cells.push(cell);
        }
    }
}

/// What a key's still cells are coded at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyCells {
    /// The step that keeps each no worse than it is, within its price.
    Kept,
    /// The key's own quantizer, like every other block.
    KeyQuantizer,
    /// Kept, unless the key's bits are bounded by the buffer
    /// (`ReuseFrame::key_bound`): then at the key's own quantizer.
    KeptUnlessBound,
}

/// What the price of an inter frame's refinement is an offset from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PriceBase {
    /// The frame's own quantizer: on a frame the QP cadence codes coarser
    /// (a leaf) the refinement lands that much coarser too.
    Frame,
    /// The inter level, whatever the frame's role
    /// (`persist.reuse_level_price`).
    Level,
}

/// Per-cell reconstruction history of one stream.
#[derive(Debug, Clone)]
pub(crate) struct ReuseRefine {
    /// Whether the codec codes the offsets per block (else one per frame).
    per_block: bool,
    /// What a refinement's price is an offset from.
    price_base: PriceBase,
    /// What a key's still cells are coded at (`persist.reuse_keys`).
    keys: KeyCells,
    cols: usize,
    /// Frames observed so far: the index of the frame being coded.
    frame: u32,
    /// [`MEASURE_PERIOD`] (1 in tests that follow every frame).
    period: usize,
    /// Mean squared luma error of every cell's reconstruction against its
    /// source when last measured (infinite: unknown); empty before the
    /// first frame. Stored as `f32`, read widened ([`stored_error`]).
    error: Vec<f32>,
    /// The frame of every cell's last measurement: its error holds while
    /// its source has been static since (`StillMap::static_runs`).
    measured: Vec<u32>,
    /// The error to restore every cell to: what it had before a coding
    /// made it worse beyond [`SPREAD`]; infinite when nothing is owed
    /// (a stored error, `f32`: [`stored_error`]).
    restore: Vec<f32>,
    /// The offset of each cell's last refinement since its source last
    /// moved or it was restored (infinite: none). A further refinement at
    /// the same price buys no more, so the next waits until the cell's
    /// reuse, and with it the price, has doubled: without this,
    /// `crowd_pp22_027` H.264 refined a sixth of its still cells every
    /// frame, cells some decision keeps degrading again.
    attempt: Vec<f64>,
    /// Error and sample step of every cell's last coding (key frames and
    /// refinements; other inter frames copy still cells); the error is a
    /// stored error (`f32`: [`stored_error`]).
    coded_error: Vec<f32>,
    coded_step: Vec<f64>,
    /// The finest sample step every cell was coded at since its source
    /// last moved (infinite: unknown), for [`Self::hold_still`].
    held: Vec<f64>,
    /// The squared inter-level step below which each cell may be degraded
    /// (rounded up; 0: never, an unknown error): the planner's prefilter,
    /// one small array instead of the cells' history.
    degrade_below: Vec<f32>,
    /// [`KNOWN`], [`OWES`], [`REFINED`] and [`DIRTY`] of every cell: what a
    /// pass over the grid needs, without reading the history.
    flags: Vec<u8>,
    /// Offset of every cell in the frame being coded, QP units.
    offsets: Vec<f64>,
    /// The cells of [`Self::offsets`] that are not zero.
    offset_cells: Vec<usize>,
    /// Whether any cell of the frame being coded has an offset.
    any_offset: bool,
    /// Whether the frame being coded predicts from the frame before, so
    /// that a block copied from its reference at the zero vector is as the
    /// term last saw it.
    copies_previous: bool,
    /// The last frame that measured every cell (a key): the plan after it
    /// looks at every row, so that a starved key is refined the frame
    /// after it.
    measured_all: Option<u32>,
    /// Cells `plan` looks at (scratch).
    candidates: Vec<usize>,
    /// Cells `observe` looks at (scratch).
    pending: Vec<usize>,
    /// One run of cells' squared errors (scratch).
    row_scratch: Vec<u32>,
}

impl ReuseRefine {
    /// A term for a codec with (`per_block`) or without block quantizers.
    /// Offsets are per cell: block AQ averages them over the codec's
    /// quantizer squares, so a few degraded cells refine their square only
    /// a little (applying a degraded cell's price to every still cell of
    /// its square refined 10-25x as many AV1 cells as were degraded).
    pub fn new(per_block: bool) -> Self {
        Self {
            per_block,
            price_base: PriceBase::Frame,
            keys: KeyCells::Kept,
            cols: 0,
            frame: 0,
            period: MEASURE_PERIOD,
            error: Vec::new(),
            measured: Vec::new(),
            restore: Vec::new(),
            attempt: Vec::new(),
            coded_error: Vec::new(),
            coded_step: Vec::new(),
            held: Vec::new(),
            degrade_below: Vec::new(),
            flags: Vec::new(),
            offsets: Vec::new(),
            offset_cells: Vec::new(),
            any_offset: false,
            copies_previous: false,
            measured_all: None,
            candidates: Vec::new(),
            pending: Vec::new(),
            row_scratch: Vec::new(),
        }
    }

    /// A fresh term with this one's settings (block quantizers, pricing,
    /// key cells), for a new picture size: the per-cell history is laid out
    /// for the old one.
    #[must_use]
    pub fn restarted(&self) -> Self {
        Self {
            price_base: self.price_base,
            keys: self.keys,
            ..Self::new(self.per_block)
        }
    }

    /// This term pricing refinements against the inter level on every
    /// frame (`persist.reuse_level_price`), or against the frame's own
    /// quantizer.
    #[must_use]
    pub fn level_priced(self, level_priced: bool) -> Self {
        Self {
            price_base: if level_priced {
                PriceBase::Level
            } else {
                PriceBase::Frame
            },
            ..self
        }
    }

    /// What this term codes a key's still cells at (`persist.reuse_keys`:
    /// 0 the key's own quantizer, 1 the step that keeps each, 2 that unless
    /// the buffer bounds the key).
    ///
    /// Why the bound matters: a key's offsets are planned against the inter
    /// level and apply to the key's quantizer. A key planned at its quality
    /// takes the offsets as extra bits, which go to the still background
    /// later frames copy (crowd: HEVC Default `external_cevo_outdoor_crowd`
    /// 144 kbps, keys every 10 s, keys 84 / 97 kbit 34.16 / 35.79 dB with
    /// them, 65 / 65 kbit 33.02 / 33.98 dB without). A key the buffer
    /// bounds has its bits fixed: the frame quantizer rises to pay for the
    /// finer cells and every other cell is coded that much coarser (HEVC
    /// Slow `static_chirla_seq_024` 93 kbps: q45 37.96 dB for 89.6 kbit
    /// with them, q29 39.00 dB for 86.4 kbit without)
    /// (docs/handoff/rate-control.md "Reuse offsets on keys").
    #[must_use]
    pub fn key_cells(self, mode: f64) -> Self {
        let keys = match mode.round() as u8 {
            0 => KeyCells::KeyQuantizer,
            1 => KeyCells::Kept,
            _ => KeyCells::KeptUnlessBound,
        };
        Self { keys, ..self }
    }

    /// Whether `frame` is a key whose still cells are coded at its own
    /// quantizer ([`Self::key_cells`]).
    fn key_at_quantizer(&self, frame: &ReuseFrame<'_>) -> bool {
        frame.key
            && match self.keys {
                KeyCells::Kept => false,
                KeyCells::KeyQuantizer => true,
                KeyCells::KeptUnlessBound => frame.key_bound,
            }
    }

    /// Whether planning a key needs `ReuseFrame::key_bound`.
    pub fn wants_key_bound(&self) -> bool {
        self.keys == KeyCells::KeptUnlessBound
    }

    /// Whether refinements are priced against the inter level
    /// ([`Self::level_priced`]): the planner then needs each frame's
    /// [`ReuseFrame::role_offset`].
    pub fn prices_at_level(&self) -> bool {
        self.price_base == PriceBase::Level
    }

    /// QP units a refinement in `frame` takes back from the frame's own
    /// quantizer. The price is a step relative to the inter level: on a
    /// frame its role codes coarser, the offset from the frame's quantizer
    /// is that much larger. (`attempt` records the offset as applied, so
    /// the next refinement of such a cell waits for slightly more than a
    /// doubling of its reuse.)
    fn taken_back(&self, frame: &ReuseFrame<'_>) -> f64 {
        match self.price_base {
            PriceBase::Level => frame.role_offset,
            PriceBase::Frame => 0.,
        }
    }

    /// Every cell's offset in the planned frame, in QP units relative to
    /// the inter level (negative is finer), on the pre-analysis grid; empty
    /// when no cell has one.
    pub fn offsets(&self) -> &[f64] {
        if self.any_offset { &self.offsets } else { &[] }
    }

    /// Cell `cell`'s state, for the label dump's study of the term
    /// (`labels::CellLabel`): its last measured error and how many frames
    /// ago it was measured, the error it is owed back to (infinite: none),
    /// its last coding's error and step, the finest step since its source
    /// last moved, its flags (known 1, owes 2, refined 4, dirty 8) and its
    /// planned offset. `None` outside the grid.
    pub fn cell_state(&self, cell: usize) -> Option<[f32; 8]> {
        let error = *self.error.get(cell)?;
        let age = self.frame.saturating_sub(self.measured[cell]);
        let offset = self.offsets.get(cell).copied().unwrap_or(0.);
        Some([
            error,
            age as f32,
            self.restore[cell],
            self.coded_error[cell],
            self.coded_step[cell] as f32,
            self.held[cell] as f32,
            f32::from(self.flags[cell]),
            offset as f32,
        ])
    }

    /// The finest planned offset over the 8x8 cells of `block` (QP units;
    /// 0 where none is planned), on a pre-analysis grid `cols` cells wide:
    /// negative where the term refines the block in the planned frame.
    pub fn finest_offset(&self, block: &crate::partition::Block, cols: usize) -> f64 {
        let offsets = self.offsets();
        if offsets.is_empty() || cols == 0 {
            return 0.;
        }
        let rows = offsets.len() / cols;
        let (col0, row0) = (block.x >> CELL_LOG2, block.y >> CELL_LOG2);
        let col_end = (col0 + (block.width() >> CELL_LOG2).max(1)).min(cols);
        let row_end = (row0 + (block.height() >> CELL_LOG2).max(1)).min(rows);
        (row0..row_end)
            .flat_map(|row| offsets[row * cols + col0.min(col_end)..row * cols + col_end].iter())
            .fold(0., |finest: f64, &offset| finest.min(offset))
    }

    /// The cells of [`Self::offsets`] that are not zero, in the order they
    /// were planned (the plan's, then the prekey hold's).
    pub fn offset_cells(&self) -> &[usize] {
        if self.any_offset {
            &self.offset_cells
        } else {
            &[]
        }
    }

    /// Whether `row` of cells takes its turn in the frame being coded.
    fn turn(&self, row: usize) -> bool {
        (row + self.frame as usize).is_multiple_of(self.period)
    }

    /// Plan the offsets of `frame`. Only still cells can carry one: a key,
    /// and the frame after one, look at all of them, other inter frames at
    /// the rows whose turn came last frame (those just tracked), a few
    /// operations per still cell after a branch-free prefilter.
    pub fn plan(&mut self, frame: &ReuseFrame<'_>) {
        let cols = frame.cols;
        let runs = frame.still_runs;
        let cells = frame.scene.cells();
        if self.offsets.len() == runs.len() {
            for &cell in &self.offset_cells {
                self.offsets[cell] = 0.;
                if let Some(flags) = self.flags.get_mut(cell) {
                    *flags &= !REFINED;
                }
            }
        } else {
            self.offsets.clear();
            self.offsets.resize(runs.len(), 0.);
        }
        self.offset_cells.clear();
        self.any_offset = false;
        let measured = self.cols == cols && self.error.len() == runs.len();
        if !measured || cells != runs.len() || cols == 0 || self.key_at_quantizer(frame) {
            return;
        }
        // What coding the cell at the inter level would deliver.
        let at_level = |cell: usize| {
            f64::from(self.coded_error[cell]) * (frame.sample_step / self.coded_step[cell]).powi(2)
        };
        let target = |cell: usize| f64::from(self.restore[cell]).min(at_level(cell));
        // A copy is worse than its target only beyond the measurements'
        // spread.
        let degraded_from = |cell: usize| target(cell) * SPREAD;
        // A still cell's price: its reuse-weighted offset, never finer than
        // the step whose quantisation noise is its source's own noise.
        let price = |cell: usize, change: f64| {
            let reuse = frame.reuse(runs[cell]);
            let noise_step = step_for_distortion(change / NOISE_REALISATIONS);
            let offset = reuse_offset(reuse as f64).max(offset_to(noise_step, frame.sample_step));
            (reuse > 0 && offset < 0.).then_some(offset)
        };
        // The cells to look at: on a key every still cell; on an inter
        // frame those of the rows tracked last frame that may be degraded
        // at this frame's step ([`degrade_below`], tested in f32 rounded
        // down so that it stays a necessary condition).
        let squared_step = frame.sample_step * frame.sample_step;
        let mut squared_step_f32 = squared_step as f32;
        if f64::from(squared_step_f32) > squared_step {
            squared_step_f32 = squared_step_f32.next_down();
        }
        let mut candidates = std::mem::take(&mut self.candidates);
        candidates.clear();
        let rows = runs.len() / cols;
        // The rows tracked last frame: their turn was at frame - 1.
        let last =
            |row: usize| (row + self.frame as usize + self.period - 1).is_multiple_of(self.period);
        let every_row = frame.key || self.measured_all == Some(self.frame.wrapping_sub(1));
        for row in (0..rows).filter(|&row| every_row || last(row)) {
            let cells = row * cols..(row + 1) * cols;
            let wanted = |(&run, &below): (&u8, &f32)| {
                u8::from(run != 0) & (u8::from(frame.key) | u8::from(squared_step_f32 < below))
            };
            let (runs, below) = (&runs[cells.clone()], &self.degrade_below[cells]);
            // A branch-free test of the whole row first: nearly every row
            // holds no candidate.
            if runs.iter().zip(below).map(wanted).fold(0, |any, w| any | w) == 0 {
                continue;
            }
            for (i, cell) in runs.iter().zip(below).enumerate() {
                if wanted(cell) != 0 && (frame.key || squared_step < f64::from(*cell.1)) {
                    candidates.push(row * cols + i);
                }
            }
        }
        let mut planned = PlannedOffsets {
            offsets: std::mem::take(&mut self.offsets),
            cells: std::mem::take(&mut self.offset_cells),
        };
        for &cell in &candidates {
            let change = source_change(frame.scene.change(cell));
            if frame.key {
                let Some(price) = price(cell, change) else {
                    continue;
                };
                // Keep the cell no worse than it is (or at its target), at
                // no more than its price: the step of its last coding
                // scaled to that error.
                let keep = f64::from(self.error[cell]).min(target(cell));
                let keep_step = self.coded_step[cell]
                    * (keep / f64::from(self.coded_error[cell]).max(f64::MIN_POSITIVE)).sqrt();
                planned.set(
                    cell,
                    price.max(offset_to(keep_step, frame.sample_step).min(0.)),
                );
                continue;
            }
            // Refine a degraded cell, and only where its price step can
            // still lower its error (a residual whose error is below that
            // step's quantisation noise codes to nothing). An unknown or
            // dirty cell is skipped: its error is not its reconstruction's.
            let error = f64::from(self.error[cell]);
            let current = self.flags[cell] & (KNOWN | DIRTY) == KNOWN;
            if !current || error <= degraded_from(cell) + change {
                continue;
            }
            let Some(price) = price(cell, change) else {
                continue;
            };
            let refinable = error > expected_distortion(frame.sample_step * step_ratio(price));
            let finer = price < self.attempt[cell] - REUSE_QP_PER_OCTAVE;
            if refinable && finer {
                planned.set(cell, price - self.taken_back(frame));
            }
        }
        self.any_offset = !planned.cells.is_empty();
        if self.per_block && self.flags.len() == planned.offsets.len() {
            for &cell in &planned.cells {
                self.flags[cell] |= REFINED;
            }
        }
        (self.offsets, self.offset_cells) = (planned.offsets, planned.cells);
        self.candidates = candidates;
    }

    /// Hold the still cells of an ordinary frame of `frame` (after
    /// [`Self::plan`]) at the finest step they were coded at since their
    /// source settled (`held`): a cell still for `min_run` frames whose
    /// held step is coarser than the frame's gets the offset to it, so its
    /// residual (that step's quantisation noise) codes to nothing and it is
    /// copied. Without this a frame whose level fell below the quality a
    /// still picture holds (cheap still frames lower the level) refines the
    /// whole picture unplanned: the bursts planned refinements replace (AV1
    /// `chirla` 93 kbps with the cadence flat: 10-14-budget frames at the
    /// level). A cell whose source moved forgets its held step.
    pub fn hold_still(&mut self, frame: &ReuseFrame<'_>, min_run: u8) {
        let runs = frame.still_runs;
        if frame.key || self.held.len() != runs.len() {
            return;
        }
        for (cell, &run) in runs.iter().enumerate() {
            if run == 0 {
                self.held[cell] = f64::INFINITY;
                continue;
            }
            let held = self.held[cell];
            if run < min_run
                || self.offsets[cell] != 0.
                || !held.is_finite()
                || held <= frame.sample_step
            {
                continue;
            }
            self.offsets[cell] = offset_to(held, frame.sample_step).min(MAX_HOLD_OFFSET);
            self.offset_cells.push(cell);
        }
        self.any_offset = !self.offset_cells.is_empty();
    }

    /// Whether the planned frame is an inter frame predicting from the
    /// frame before (`previous_reference`), so that a block copied from its
    /// reference at the zero vector leaves its cells as the term last saw
    /// them.
    pub fn set_reference(&mut self, previous_reference: bool) {
        self.copies_previous = previous_reference;
    }

    /// Mark the cells `block` changed dirty, holding its step.
    fn mark_block(&mut self, block: BlockRecord) {
        let ((x, y), (x_end, y_end)) = (block.origin, block.end);
        let (copy, step) = (block.copy, block.step);
        let cols = self.cols;
        if (copy && self.copies_previous) || cols == 0 {
            return;
        }
        let (col0, col1) = ((x / CELL).min(cols), (x_end / CELL).min(cols));
        for row in (y / CELL)..y_end / CELL {
            // Rows past the picture (a block over its padding) end it.
            let cells = row * cols + col0..row * cols + col1;
            let Some(flags) = self.flags.get_mut(cells.clone()) else {
                break;
            };
            for flags in flags {
                *flags |= DIRTY;
            }
            if let Some(held) = self.held.get_mut(cells) {
                for held in held {
                    *held = held.min(step);
                }
            }
        }
    }

    /// Track the coded frame (`coded`) over the cells of the pre-analysis
    /// grid of `width` x `height` visible luma samples: its `blocks`, and
    /// the squared errors `errors` measures (over whole cells, so an edge
    /// cell is measured over its padding).
    pub fn observe(
        &mut self,
        errors: &mut dyn CellErrors,
        (width, height): (usize, usize),
        coded: CodedFrame<'_>,
        blocks: impl IntoIterator<Item = BlockRecord>,
    ) {
        for block in blocks {
            self.mark_block(block);
        }
        let (cols, rows) = (width.div_ceil(CELL), height.div_ceil(CELL));
        let cells = cols * rows;
        let fresh = self.cols != cols || self.restore.len() != cells;
        self.cols = cols;
        let scene = coded.scene.filter(|scene| scene.cells() == cells);
        let runs = coded.runs.filter(|(runs, _)| runs.len() == cells);
        if let Some((scene, runs)) = scene.zip(runs).filter(|_| !fresh && !coded.key) {
            self.observe_inter(errors, (scene, runs), coded);
        } else {
            self.observe_all(errors, rows, scene, coded, fresh);
            self.measured_all = Some(self.frame);
        }
        self.frame = self.frame.wrapping_add(1);
        self.copies_previous = false;
    }

    /// Measure every cell (a key, the first frame, or a frame without
    /// analysis).
    fn observe_all(
        &mut self,
        errors: &mut dyn CellErrors,
        rows: usize,
        scene: Option<&dyn SceneChange>,
        coded: CodedFrame<'_>,
        fresh: bool,
    ) {
        let cols = self.cols;
        let cells = cols * rows;
        if fresh {
            for values in [&mut self.error, &mut self.restore, &mut self.coded_error] {
                values.clear();
                values.resize(cells, f32::INFINITY);
            }
            self.attempt.clear();
            self.attempt.resize(cells, f64::INFINITY);
            self.coded_step.clear();
            self.coded_step.resize(cells, coded.sample_step);
            self.held.clear();
            self.held.resize(cells, f64::INFINITY);
            self.measured.clear();
            self.measured.resize(cells, self.frame);
            self.degrade_below.clear();
            self.degrade_below.resize(cells, 0.);
            self.flags.clear();
            self.flags.resize(cells, 0);
        }
        let mut scratch = std::mem::take(&mut self.row_scratch);
        scratch.resize(cols, 0);
        for row in 0..rows {
            errors.measure(row, 0, &mut scratch);
            for (col, &sse) in scratch.iter().enumerate() {
                let cell = row * cols + col;
                // The first frame has no history to follow.
                let before = if fresh {
                    f64::INFINITY
                } else {
                    f64::from(self.error[cell])
                };
                self.error[cell] = stored_error(sse);
                self.measured[cell] = self.frame;
                self.coded(cell, coded);
                // Scene: how much did the block's source change?
                let change = scene.map_or(f64::INFINITY, |scene| source_change(scene.change(cell)));
                self.follow(cell, before, change);
                self.refresh(cell);
            }
        }
        self.row_scratch = scratch;
    }

    /// Track the cells of an inter frame in the rows whose turn it is, and
    /// the refined cells. Only still cells are planned, so only they are
    /// measured: a dirty one (coded since its measurement), an unknown one,
    /// one whose source moved since its measurement, and a refined one; a
    /// copy keeps its error; a moved cell forgets it. A degradation is so
    /// caught at most [`MEASURE_PERIOD`] frames late, and each frame reads
    /// a fraction of the grid and pictures.
    fn observe_inter(
        &mut self,
        errors: &mut dyn CellErrors,
        (scene, (static_runs, still_runs)): (&dyn SceneChange, (&[u8], &[u8])),
        coded: CodedFrame<'_>,
    ) {
        let cols = self.cols;
        let rows = scene.cells() / cols;
        let mut pending = std::mem::take(&mut self.pending);
        pending.clear();
        for row in (0..rows).filter(|&row| self.turn(row)) {
            let cells = row * cols..(row + 1) * cols;
            let flags = &self.flags[cells.clone()];
            let runs = static_runs[cells.clone()]
                .iter()
                .zip(&still_runs[cells.clone()]);
            let measured = &self.measured[cells.clone()];
            let frame = self.frame;
            // Nothing to do for a known, clean copy measured since its
            // source settled, for a cell not still (not planned), nor for
            // a moved cell without history.
            let needs = |((&flags, (&run, &still)), &measured): ((&u8, (&u8, &u8)), &u32)| {
                let stale = frame.wrapping_sub(measured) > u32::from(run);
                (run == 0 && flags != 0) || (still != 0 && (flags != KNOWN || stale))
            };
            pending.extend(
                flags
                    .iter()
                    .zip(runs)
                    .zip(measured)
                    .enumerate()
                    .filter(|&(_, cell)| needs(cell))
                    .map(|(i, _)| cells.start + i),
            );
        }
        self.track_cells(errors, &pending, (scene, static_runs), coded);
        if self.per_block && self.any_offset {
            // Refined cells are measured in the frame that refines them.
            pending.clear();
            let refined = self
                .offset_cells
                .iter()
                .filter(|&&cell| !self.turn(cell / cols));
            pending.extend(refined);
            self.track_cells(errors, &pending, (scene, static_runs), coded);
        }
        self.pending = pending;
    }

    /// [`Self::track`] the ascending `cells`, measured in runs along their
    /// rows (one kernel call each).
    fn track_cells(
        &mut self,
        errors: &mut dyn CellErrors,
        cells: &[usize],
        (scene, static_runs): (&dyn SceneChange, &[u8]),
        coded: CodedFrame<'_>,
    ) {
        let cols = self.cols;
        let mut scratch = std::mem::take(&mut self.row_scratch);
        for run in cells.chunk_by(|&a, &b| b == a + 1 && b % cols != 0) {
            let (first, row) = (run[0] % cols, run[0] / cols);
            scratch.resize(run.len(), 0);
            errors.measure(row, first, &mut scratch);
            for (&cell, &sse) in run.iter().zip(&scratch) {
                self.track(cell, sse, (scene, static_runs[cell]), coded);
            }
        }
        self.row_scratch = scratch;
    }

    /// Track `cell` of an inter frame, whose squared error is now `sse`;
    /// its source has been static for `run` frames.
    fn track(
        &mut self,
        cell: usize,
        sse: u32,
        (scene, run): (&dyn SceneChange, u8),
        coded: CodedFrame<'_>,
    ) {
        let flags = self.flags[cell];
        if run == 0 || self.frame.wrapping_sub(self.measured[cell]) > u32::from(run) {
            // The source moved since the last measurement: that history
            // means nothing for the new content.
            self.error[cell] = f32::INFINITY;
            self.restore[cell] = f32::INFINITY;
            self.attempt[cell] = f64::INFINITY;
            if run == 0 {
                self.degrade_below[cell] = 0.;
                self.flags[cell] = 0;
                return;
            }
        }
        let before = f64::from(self.error[cell]);
        // A clean copy keeps its error (its source's noise aside).
        if flags & DIRTY != 0 || !before.is_finite() || flags & REFINED != 0 {
            self.error[cell] = stored_error(sse);
            self.measured[cell] = self.frame;
        }
        self.coded(cell, coded);
        // Scene: how much did the block's source change?
        self.follow(cell, before, source_change(scene.change(cell)));
        self.refresh(cell);
    }

    /// Refresh `cell`'s [`Self::flags`] (clean, unless it is refined in the
    /// frame being coded) and [`Self::degrade_below`] after its history
    /// changed.
    fn refresh(&mut self, cell: usize) {
        let (error, restore) = (f64::from(self.error[cell]), f64::from(self.restore[cell]));
        let known = if error.is_finite() { KNOWN } else { 0 };
        let owes = if restore.is_finite() || self.attempt[cell].is_finite() {
            OWES
        } else {
            0
        };
        self.flags[cell] = known | owes;
        self.degrade_below[cell] = degrade_below(
            error,
            restore,
            (f64::from(self.coded_error[cell]), self.coded_step[cell]),
        );
    }

    /// Record the coding of `cell` if it was refined in the frame just
    /// coded (every cell on a key).
    fn coded(&mut self, cell: usize, coded: CodedFrame<'_>) {
        let refined = self.per_block && self.any_offset && self.offsets.len() == self.error.len();
        let offset = if refined { self.offsets[cell] } else { 0. };
        if coded.key || offset < 0. {
            self.coded_error[cell] = self.error[cell];
            self.coded_step[cell] = coded.sample_step * step_ratio(offset);
            if coded.key {
                self.held[cell] = self.coded_step[cell];
            }
        }
        if !coded.key && offset < 0. {
            self.attempt[cell] = offset;
        }
    }

    /// Follow `cell`'s error from `before` to its new one, its source
    /// having changed by `change` (mean squared).
    fn follow(&mut self, cell: usize, before: f64, change: f64) {
        let error = f64::from(self.error[cell]);
        if change > before {
            // The source moved by more than the old reconstruction's
            // error: that history means nothing for the new content.
            self.restore[cell] = f32::INFINITY;
            self.attempt[cell] = f64::INFINITY;
        } else if error > before * SPREAD + change {
            // A coding made the cell markedly worse. `before` is a widened
            // stored error, so the narrowing is exact.
            self.restore[cell] = self.restore[cell].min(before as f32);
        } else if error <= f64::from(self.restore[cell]) * SPREAD {
            self.restore[cell] = f32::INFINITY;
            self.attempt[cell] = f64::INFINITY;
        }
    }
}

/// The mean squared error of a cell of squared error `sse`, as the history
/// stores it. Every value `sse / 64` takes (`sse` at most 64 x 255², the
/// 4,161,601 values `0..=4,161,600`) is a multiple of 2⁻⁶ below 2¹⁷, so
/// within `f32`'s 24-bit significand: the narrowing is exact and the
/// widened value is the `f64` the history held before (tested), so every
/// comparison and product on it stays `f64` and unchanged, at half the
/// bytes.
fn stored_error(sse: u32) -> f32 {
    (f64::from(sse) / CELL_SAMPLES) as f32
}

/// Offset of a block reused by `reuse` later frames, in QP units.
fn reuse_offset(reuse: f64) -> f64 {
    -REUSE_QP_PER_OCTAVE * (1. + reuse).log2()
}

/// QP-unit offset from step `from` to step `to`.
fn offset_to(to: f64, from: f64) -> f64 {
    QP_UNITS_PER_OCTAVE * (to / from).log2()
}

/// Mean squared frame-to-frame change of a cell's source in luma samples,
/// from the scene's change of it (0 without one). That is a level SAD, so
/// it gives the level's mean absolute change; the term weighs the change
/// against coded errors and quantizer steps, which are the luma's, where
/// the noise it stands for is twice the level's: the one factor, stated
/// here.
fn source_change(change: Option<u64>) -> f64 {
    let level_mean_abs = change.unwrap_or(0) as f64 / CELL_LEVEL_SAMPLES;
    let mean_abs = f64::from(LUMA_SIGMA_PER_LEVEL_SIGMA) * level_mean_abs;
    GAUSSIAN_SQUARE_PER_SQUARED_ABS * mean_abs * mean_abs
}

/// The squared inter-level step below which a cell with this history may
/// be degraded in [`ReuseRefine::plan`]: a necessary condition for its test
/// (which adds the source change, never negative), rounded up. Zero for an
/// unknown error (never planned on an inter frame).
fn degrade_below(error: f64, restore: f64, (coded_error, coded_step): (f64, f64)) -> f32 {
    let spread = SPREAD * PREFILTER_MARGIN;
    if !error.is_finite() {
        return 0.;
    }
    // Owed an earlier error, or coded perfectly: degraded at any step.
    if error > restore * spread || coded_error <= 0. {
        return f32::INFINITY;
    }
    // At the inter level the cell would have `coded_error · s² /
    // coded_step²`; it is degraded only beyond that times the spread.
    let below = error * coded_step * coded_step / (coded_error * spread);
    (below * PREFILTER_ROUNDING) as f32
}

/// Mean squared error of a block coded at `sample_step`.
fn expected_distortion(sample_step: f64) -> f64 {
    UNIFORM_NOISE_PER_SQUARED_STEP * sample_step * sample_step
}

/// The step whose expected distortion is `distortion`.
fn step_for_distortion(distortion: f64) -> f64 {
    (distortion / UNIFORM_NOISE_PER_SQUARED_STEP).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One row of cells whose sources changed by these level SADs.
    struct Changes(Vec<u64>);

    impl SceneChange for Changes {
        fn cells(&self) -> usize {
            self.0.len()
        }

        fn change(&self, cell: usize) -> Option<u64> {
            self.0.get(cell).copied()
        }
    }

    /// Cells whose reconstruction holds a flat `value` over a zero source.
    struct Flat(Vec<u8>);

    impl CellErrors for Flat {
        fn measure(&mut self, row: usize, col: usize, out: &mut [u32]) {
            assert_eq!(row, 0);
            for (cell, out) in out.iter_mut().enumerate() {
                let value = u32::from(self.0[col + cell]);
                *out = (CELL * CELL) as u32 * value * value;
            }
        }
    }

    /// A one-row frame of `runs` whose cells changed by `sad` each.
    fn changes(sad: &[u64]) -> Changes {
        Changes(sad.to_vec())
    }

    /// What coding at step 16 delivers in these tests (`Δ²/12`).
    const LEVEL: f64 = 256. / 12.;

    /// A term over `error.len()` cells owed `restore`, that last coded
    /// every cell at step 16 with error [`LEVEL`] and now measures `error`.
    fn term(restore: &[f64], error: &[f64]) -> ReuseRefine {
        let cells = error.len();
        let stored = |values: &[f64]| values.iter().map(|&v| v as f32).collect();
        ReuseRefine {
            cols: cells,
            frame: 1,
            period: 1,
            measured: vec![0; cells],
            coded_error: vec![LEVEL as f32; cells],
            coded_step: vec![16.; cells],
            degrade_below: error
                .iter()
                .zip(restore)
                .map(|(&error, &restore)| degrade_below(error, restore, (LEVEL, 16.)))
                .collect(),
            flags: vec![KNOWN; cells],
            attempt: vec![f64::INFINITY; cells],
            error: stored(error),
            restore: stored(restore),
            ..ReuseRefine::new(true)
        }
    }

    #[test]
    fn a_restarted_term_keeps_its_settings() {
        let term = ReuseRefine::new(true).level_priced(true).key_cells(2.0);
        let restarted = term.restarted();
        assert!(restarted.wants_key_bound() && restarted.prices_at_level());
    }

    #[test]
    fn reuse_weight_follows_lambda_over_one_plus_reuse() {
        // Reused by 3 later frames: λ/4, so half the step (6 QP units).
        assert!((reuse_offset(3.) + QP_UNITS_PER_OCTAVE).abs() < 1e-12);
    }

    #[test]
    fn inter_frames_refine_still_cells_worse_than_their_target() {
        // At step 16 the level delivers 21.3 (32.6 with the tolerance).
        let runs = [3, 3, 3, 0];
        let unchanged = changes(&[0; 4]);
        let frame = ReuseFrame {
            still_runs: &runs,
            cols: runs.len(),
            scene: &unchanged,
            key: false,
            horizon: None,
            sample_step: 16.,
            role_offset: 0.,
            key_bound: false,
        };
        // Owed 5 at 9, worse than the level (50), owed 5 at 5, and owed 5 at
        // 50 but not still.
        let inf = f64::INFINITY;
        let mut t = term(&[5., inf, 5., 5.], &[9., 50., 5., 50.]);
        t.plan(&frame);
        let price = reuse_offset(3.);
        assert_eq!(t.offsets(), &[price, price, 0., 0.]);
        // Source noise no coding removes (a mean change of 1.5 per level
        // sample, 3 per luma sample, 14 squared) keeps the gate shut on the
        // first cell, and bounds how fine the second may go.
        let noisy_source = changes(&[24; 4]);
        let noisy = ReuseFrame {
            scene: &noisy_source,
            ..frame
        };
        t.plan(&noisy);
        let noise_floor = offset_to(step_for_distortion(source_change(Some(24)) / 2.), 16.);
        assert_eq!(t.offsets(), &[0., noise_floor.max(price), 0., 0.]);
    }

    #[test]
    fn a_level_priced_refinement_takes_back_the_frames_role_offset() {
        let runs = [3, 3];
        let unchanged = changes(&[0; 2]);
        // A cadence leaf frame, 1.5 QP units coarser than the level.
        let leaf = ReuseFrame {
            still_runs: &runs,
            cols: runs.len(),
            scene: &unchanged,
            key: false,
            horizon: None,
            sample_step: 16.,
            role_offset: 1.5,
            key_bound: false,
        };
        let inf = f64::INFINITY;
        let price = reuse_offset(3.);
        // Priced against the frame, the refinement lands 1.5 units coarser
        // than its price; against the level, at its price.
        let mut by_frame = term(&[5., inf], &[9., 5.]);
        by_frame.plan(&leaf);
        assert_eq!(by_frame.offsets(), &[price, 0.]);
        let mut by_level = term(&[5., inf], &[9., 5.]).level_priced(true);
        by_level.plan(&leaf);
        assert_eq!(by_level.offsets(), &[price - 1.5, 0.]);
    }

    #[test]
    fn keys_keep_each_still_cells_target_within_its_price() {
        let runs = [200, 200, 0];
        let unchanged = changes(&[0; 3]);
        let frame = ReuseFrame {
            still_runs: &runs,
            cols: runs.len(),
            scene: &unchanged,
            key: true,
            horizon: Some(3),
            sample_step: 16.,
            role_offset: 0.,
            key_bound: false,
        };
        // Error 21.3/4 needs half the step to keep (-6, the price at reuse
        // 3); 21.3/64 would need an eighth, more than the price allows.
        let inf = f64::INFINITY;
        let mut t = term(&[inf; 3], &[LEVEL / 4., LEVEL / 64., 1.]);
        t.plan(&frame);
        let offsets = t.offsets();
        assert!((offsets[0] + QP_UNITS_PER_OCTAVE).abs() < 1e-9);
        assert!((offsets[1] + QP_UNITS_PER_OCTAVE).abs() < 1e-9);
        assert_eq!(offsets[2], 0.);
        // Off, a key carries none.
        let mut t = term(&[inf; 3], &[LEVEL / 4., LEVEL / 64., 1.]).key_cells(0.);
        t.plan(&frame);
        assert!(t.offsets().iter().all(|&offset| offset == 0.));
    }

    /// One inter frame of a one-row term over a zero source: the
    /// reconstruction holds `values`, `coded` cells were coded (the others
    /// copied) and `runs` are the cells' static runs; every row takes its
    /// turn. Returns the errors.
    fn code(
        t: &mut ReuseRefine,
        values: &[u8],
        (coded, runs): (&[bool], &[u8]),
        sad: u16,
    ) -> Vec<f64> {
        let width = CELL * values.len();
        t.set_reference(true);
        let blocks: Vec<BlockRecord> = coded
            .iter()
            .enumerate()
            .map(|(cell, &coded)| BlockRecord {
                origin: (cell * CELL, 0),
                end: ((cell + 1) * CELL, CELL),
                copy: !coded,
                step: 1.,
            })
            .collect();
        let scene = changes(&vec![u64::from(sad); values.len()]);
        // Static and still runs alike.
        let coded = CodedFrame {
            key: false,
            sample_step: 16.,
            scene: Some(&scene),
            runs: Some((runs, runs)),
        };
        t.observe(&mut Flat(values.to_vec()), (width, CELL), coded, blocks);
        t.error.iter().map(|&error| f64::from(error)).collect()
    }

    fn tracker() -> ReuseRefine {
        ReuseRefine {
            period: 1,
            ..ReuseRefine::new(true)
        }
    }

    #[test]
    fn a_jump_is_owed_until_restored_or_the_source_moves() {
        let mut t = tracker();
        let mut restore = |value: u8, sad: u16| {
            code(&mut t, &[value], (&[true], &[9]), sad);
            f64::from(t.restore[0])
        };
        assert_eq!(restore(1, 0), f64::INFINITY);
        // Error 1 -> 1.21 is within the spread, 1 -> 9 a jump...
        assert_eq!(restore(1, 0), f64::INFINITY);
        assert_eq!(restore(3, 0), 1.);
        // ...owed while it lasts, cleared once restored...
        assert_eq!(restore(3, 0), 1.);
        assert_eq!(restore(1, 0), f64::INFINITY);
        // ...or once the source moves by more than the old error (a mean
        // change of 2 per level sample, 4 per luma sample, 25 squared).
        assert_eq!(restore(3, 0), 1.);
        assert_eq!(restore(3, 2 * 16), f64::INFINITY);
    }

    #[test]
    fn copies_keep_their_error_and_moved_cells_forget_it() {
        let mut t = tracker();
        let inf = f64::INFINITY;
        assert_eq!(code(&mut t, &[1, 1], (&[true, true], &[9, 9]), 0), [1., 1.]);
        // A copy keeps its error; a moved cell has none.
        assert_eq!(
            code(&mut t, &[2, 2], (&[false, true], &[9, 0]), 0),
            [1., inf]
        );
        // Coded cells are measured, also one without an error.
        assert_eq!(code(&mut t, &[2, 2], (&[true, true], &[9, 9]), 0), [4., 4.]);
        assert_eq!(
            code(&mut t, &[3, 3], (&[false, true], &[9, 9]), 0),
            [4., 9.]
        );
        // A copy whose source moved and settled since its measurement is
        // measured again.
        assert_eq!(
            code(&mut t, &[3, 3], (&[false, false], &[1, 9]), 0),
            [9., 9.]
        );
    }

    #[test]
    fn rows_are_tracked_in_turn() {
        let mut t = ReuseRefine::new(true);
        code(&mut t, &[1], (&[true], &[9]), 0);
        // Coded again: measured only in its row's turn, every
        // MEASURE_PERIOD frames.
        let errors: Vec<f64> = (0..MEASURE_PERIOD)
            .map(|_| code(&mut t, &[2], (&[true], &[9]), 0)[0])
            .collect();
        let mut want = vec![1.; MEASURE_PERIOD];
        want[MEASURE_PERIOD - 1] = 4.;
        assert_eq!(errors, want);
    }

    #[test]
    fn every_stored_error_widens_back_exactly() {
        // Every squared error of an 8x8 cell of 8-bit samples.
        let max_sse = (CELL * CELL) as u32 * 255 * 255;
        for sse in 0..=max_sse {
            assert_eq!(f64::from(stored_error(sse)), f64::from(sse) / CELL_SAMPLES);
        }
    }
}
