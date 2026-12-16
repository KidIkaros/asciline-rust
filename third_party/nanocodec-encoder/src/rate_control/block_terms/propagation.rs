//! Layer propagation: per-block modulation of the temporal-layer quantizer
//! ladder on base (T0) frames, from how much of each base block the coded
//! frames of the last period carried (`layers.propagation`).
//!
//! A layered structure (L1T2, L1T3) codes T0 finer than the upper layers
//! (`qp_cadence::LayerLadder`) because later frames predict from it. The
//! ladder assumes every T0 block is reused alike. MB-tree (x264) and TPL
//! (libaom, SVT-AV1) estimate the reuse per block from a lookahead's
//! analysis costs. With no lookahead this term measures it instead, one
//! period late, from what the encoder coded:
//!
//! - **Carried share.** A block of a later frame of the period *carries* its
//!   reference when it was coded inter from the primary reference, with a
//!   residual or not (a skip, the static skip, a skip run, any inter leaf):
//!   its prediction is its reference, moved by its vector, which is what
//!   MB-tree propagates along. Counting only blocks without a residual
//!   (skips) made moving content look unreferenced: against the cells later
//!   frames actually predicted from (`realised_use_h4`), its forecast reached
//!   r 0.10 (AV1 slower) and 0.23 (HEVC slow), this one 0.45 and 0.45; on
//!   drone, crowd and pan clips 0.06-0.24 against 0.09-0.53 (2026-12-03,
//!   102-clip subset), and on the whole pool the skip-only carry lost at
//!   strength 1 (AV1 slower dJ +4.75 %, HEVC slow +2.00 % against main).
//!   Each frame's cells point, along
//!   their block's vector rounded to the 8x8 grid, at the cell of the
//!   period's base frame they carry (chained through the frames between, as
//!   [`Self::observe`] keeps one origin map per frame of the period); every
//!   carrying cell counts one for its origin. At the next base frame a base
//!   cell's count over the period's frames is its measured share: 1 is a
//!   cell every later frame copied. This is the label dump's
//!   `realised_use` reuse (`tools/dev/reuse_calibration.py`).
//! - **Forecast.** The measured shares are averaged into a history
//!   (`layers.propagation_memory`, 0.5) and mapped, co-located, to the next
//!   period's share by one fitted line ([`FORECAST_INTERCEPT`],
//!   [`FORECAST_SLOPE`]; table and command below). No pixel pass, no
//!   analysis cost and no vector of the analysis: the coded stream's own
//!   decisions over the frames just coded.
//!
//! **Calibration** (2026-12-03, `reuse_calibration.py calibrate DIR --forecast
//! encoder --target next`; fitted on half the clip families, judged on the
//! other half): see `docs/handoff/static-detect.md` "Layer propagation from
//! the coded frames". The target is the same carried share one period on,
//! so a history of it correlates with it partly by construction: the
//! whole-pool A/B decides, not the correlation.
//!
//! **Offset** (one-sided): `strength · gate · top · (1 - forecast)`, where
//! `top` is the ladder's top-layer offset: a block nothing reused goes up to
//! `strength` of the way to the top layer's quantizer, a block reused like
//! a still one keeps the T0 quantizer. Rate control budgets the offsets as
//! any block AQ (`LevelEngine::effective_block_offset`), so the bits
//! move inside the T0 frame from unreferenced to referenced blocks; under
//! fixed QP they are saved.
//!
//! **Gate**: each period compares the forecast made for the previous base
//! frame with the share then measured (mapped alike); the moving average of
//! the mean absolute difference (QP units) closes the gate linearly up to
//! `layers.propagation_gate`, so content whose reuse the history does not
//! predict (a shaking camera) keeps the static ladder.
//!
//! **No history** (the first period after a key, a scene cut, which codes
//! a key, or a new geometry): no offsets until a period has been coded and
//! measured. A key is its own period's base, so the first offsets come at
//! the next base frame: on a layered L1T3 stream 4 frames after the key, on
//! a flat cadence stream one cadence cycle after it.
//!
//! **Before a key** (`layers.propagation_prekey`): no offsets in the last
//! `rate.prekey_quiet` seconds before a scheduled periodic key. The offsets
//! coarsen a T0 frame's blocks, so rate control lowers its level, and a key
//! planned from that level came out finer than the frames before it (AV1
//! Faster final check: long-window key pulse +0.40 dB; with the stop +0.00).
//!
//! **Layered periods** (the caller's choice of which frames plan at layer
//! 0, `default_controller/propagation.rs` `Opens`): where the base layer
//! takes a share of the QP cadence, only its boosted anchor opens a period,
//! as a flat cadence base does; the base-layer frames between refresh a
//! slot and are chained, the upper layers' carries are counted. Without a
//! base-layer cadence every base-layer frame opens one.
//!
//! **Flat streams** (`layers.propagation_flat`): a flat chain has no layers,
//! but its QP cadence (`qp_cadence.rs`) codes every period-th frame finer for
//! the same reason the ladder codes T0 finer. With the flag, the cadence's
//! base frames take the T0 role, the frames of a cadence cycle form the
//! period (each predicts from the one before, so the carry runs along the
//! chain), and the cycle's base-to-leaf span ([`QpCadence::span`]) is the
//! room the offsets move in, as the top-layer offset is on a layered stream.
//! Where the cadence is off (period 1, or no strength under camera motion)
//! the span is 0 and so are the offsets; so it is at a fixed quantizer,
//! where the offsets would only coarsen blocks (`Encoder::propagation_role`).
//!
//! [`QpCadence::span`]: crate::qp_cadence::QpCadence::span
//!
//! Cost: one pass over a coded frame's leaves and cells, one over the cells
//! at a base frame; an origin map per frame of the period that refreshes a
//! reference slot (the base's is implicit; maps are reused across periods).
//!
//! **Shared** (`block_terms`): one implementation for the encoder's block
//! planner (`aq.rs`, which reads each leaf's carry from the engine's
//! record) and for a controller behind the rate control trait
//! (`default_controller.rs`, which reads the kept leaves the trait lends,
//! `KeptLeaves`). It works from plain facts only: per picture its id, its
//! place in the period ([`PropagationFrame`]) and the references it was
//! coded with ([`PictureIds`]); per kept inter leaf its place, vector,
//! sources and the share of its prediction that survived ([`CarriedLeaf`]).

use crate::chunk::HqChunks;
use crate::mv::MV_UNITS_PER_SAMPLE;
use crate::params::LayerParams;
use crate::rate_control::api::{CodedLeaf, LeafSource, PictureIds};

/// log2 of the side of a cell (the 8x8 analysis grid).
const CELL_LOG2: u32 = 3;
/// Vector units per cell side.
const MV_UNITS_PER_CELL: i32 = MV_UNITS_PER_SAMPLE << CELL_LOG2;
/// Most frames a period runs after its base before a frame that refreshes a
/// slot opens the next one: twice the longest cadence period, so a period
/// between cadence bases always closes at its base, and a caller whose bases
/// stop coming (a start-up cadence that ends into none; a switch to layers
/// that puts the cadence bases on upper-layer frames) keeps at most this
/// many origin maps instead of one per base-layer frame until the next key.
const MAX_PERIOD_FRAMES: u32 = 2 * HqChunks::Even.period() as u32;
/// Weight of the gate's error history per period.
const GATE_MEMORY: f64 = 0.75;
/// The forecast of a cell's carried share over the next period from its
/// history: `FORECAST_INTERCEPT + FORECAST_SLOPE · history`, clamped to
/// `[0, 1]` (fitted by `reuse_calibration.py`, the module doc).
const FORECAST_INTERCEPT: f32 = 0.2244;
/// See [`FORECAST_INTERCEPT`].
const FORECAST_SLOPE: f32 = 0.7055;

/// The period structure a frame belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Period {
    /// A layered mini-GOP (`LayerPosition::layers > 1`).
    Layered,
    /// A flat frame whose QP cadence is on: its cycle stands in for the
    /// period (`layers.propagation_flat`).
    Cadence,
    /// A flat frame without a cadence.
    None,
}

/// What the propagation needs of the frame being planned.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PropagationFrame {
    /// The picture's id ([`PictureIds::picture`]).
    pub picture: u64,
    pub key: bool,
    /// What period the frame belongs to.
    pub period: Period,
    /// Temporal layer (0 is the base); on a flat stream 0 for the
    /// cadence's base frames, 1 for the others.
    pub layer: u8,
    /// The ladder's top-layer offset (QP units), the coarsest it codes; on
    /// a flat stream the cadence's base-to-leaf span.
    pub top_offset: f64,
    /// The frame lies in the run-up to a scheduled periodic key
    /// (`rate.prekey_quiet`).
    pub before_key: bool,
    /// The 8x8 cell grid of the frame (columns, rows).
    pub grid: (usize, usize),
    /// The frame replaces a reference slot (`FrameReferences::refresh`):
    /// a frame that refreshes none is never predicted from, so its origin
    /// map is not kept.
    pub refreshes: bool,
}

/// A cell of a period frame's origin map: the base cell it carries and the
/// share of it that survived the chain.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Origin {
    cell: u32,
    kept: f32,
}

impl Origin {
    /// A cell that carries no base cell: it counts nothing (`+0` added to
    /// cell 0, which leaves every count as it was).
    const NONE: Self = Self { cell: 0, kept: 0. };
}

/// The origin of every cell of a period's frame.
#[derive(Debug, Clone)]
enum OriginMap {
    /// The period's base: every cell is its own origin (implicit, nothing
    /// stored).
    Base,
    /// A later frame's cells.
    Cells(Vec<Origin>),
}

/// One kept inter leaf as the propagation reads it: where it lies, what it
/// predicted from, and how much of that prediction survived into it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CarriedLeaf {
    /// Its top-left luma sample.
    pub origin: (usize, usize),
    /// Its luma width and height (powers of two).
    pub size: (usize, usize),
    /// Its vector into the first reference `source` names, quarter luma
    /// samples.
    pub vector: (i16, i16),
    /// Which references it predicted from.
    pub source: LeafSource,
    /// The share of its prediction that survives into it, `0..=1` (1: no
    /// residual; 0: a residual not measured).
    pub share: f32,
}

impl CarriedLeaf {
    /// The carry of a kept leaf the rate control trait lends; `None` for an
    /// intra leaf. A residual whose survival was not measured carries
    /// nothing, as the engine's record holds it.
    pub fn of_kept(leaf: &CodedLeaf) -> Option<Self> {
        leaf.prediction.map(|prediction| Self {
            origin: leaf.origin,
            size: leaf.size,
            vector: prediction.vector,
            source: prediction.source,
            share: prediction.survival.unwrap_or(0.),
        })
    }
}

/// [`Propagation::forecast_state`]: the forecast, the previous period's
/// measured share, and the number of frames it was measured over.
pub(crate) type ForecastState<'a> = (Option<&'a [f32]>, Option<&'a [f32]>, u32);

/// Per-stream propagation state.
#[derive(Debug, Clone)]
pub(crate) struct Propagation {
    strength: f64,
    /// Whether offsets stop in the run-up to a key (`layers.propagation_prekey`).
    prekey: bool,
    /// Whether flat streams run the term over their cadence cycles
    /// (`layers.propagation_flat`).
    flat: bool,
    memory: f32,
    gate_error: f64,
    grid: (usize, usize),
    /// The picture being coded, whether it continues the running period
    /// (false: it starts one) and whether it refreshes a reference slot, as
    /// [`Self::plan`] saw it.
    planned: Option<(u64, bool, bool)>,
    /// The running period's frames coded so far, base first, with the
    /// origin of each of their cells.
    origins: Vec<(u64, OriginMap)>,
    /// Origin maps of earlier periods, kept for reuse (no allocation per
    /// frame).
    spare: Vec<Vec<Origin>>,
    /// Carrying cells per base cell over the running period.
    carried: Vec<f32>,
    /// Frames of the running period after its base, coded so far.
    frames: u32,
    /// Moving average of the measured shares, `None` without history.
    history: Option<Vec<f32>>,
    /// The base frame's forecast share per cell, `None` before one exists.
    forecast: Option<Vec<f32>>,
    /// The last completed period's measured share per cell.
    measured: Option<Vec<f32>>,
    /// Frames [`Self::measured`] was measured over.
    measured_frames: u32,
    /// Moving average of the forecast's offset error (QP units).
    error: f64,
    /// Offset error of the last measured period.
    last_error: Option<f64>,
    /// The current frame's offsets (QP units), empty when it has none.
    offsets: Vec<f64>,
}

impl Propagation {
    /// `None` when `layers.propagation` is 0.
    pub fn new(params: &LayerParams) -> Option<Self> {
        (params.propagation > 0.).then(|| Self {
            strength: f64::from(params.propagation),
            prekey: params.propagation_prekey >= 0.5,
            flat: params.propagation_flat >= 0.5,
            memory: params.propagation_memory,
            gate_error: f64::from(params.propagation_gate),
            grid: (0, 0),
            planned: None,
            origins: Vec::new(),
            spare: Vec::new(),
            carried: Vec::new(),
            frames: 0,
            history: None,
            forecast: None,
            measured: None,
            measured_frames: 0,
            error: 0.,
            last_error: None,
            offsets: Vec::new(),
        })
    }

    /// Whether a frame of `period` belongs to a period.
    fn periodic(&self, period: Period) -> bool {
        match period {
            Period::Layered => true,
            Period::Cadence => self.flat,
            Period::None => false,
        }
    }

    /// The base frame's forecast share per cell (set on a base frame with
    /// history; the next base frame replaces it), the last period's
    /// measured share and its frame count, for the label dump.
    pub fn forecast_state(&self) -> ForecastState<'_> {
        (
            self.forecast.as_deref(),
            self.measured.as_deref(),
            self.measured_frames,
        )
    }

    /// The current frame's offsets, if it has any.
    pub fn offsets(&self) -> Option<&[f64]> {
        (!self.offsets.is_empty()).then_some(self.offsets.as_slice())
    }

    /// Plan the offsets of the frame about to be coded; a base frame closes
    /// the running period, measures it and starts the next.
    pub fn plan(&mut self, frame: &PropagationFrame) {
        // A frame planned again before its coding is kept (a re-coding,
        // `debug.stop_identity`) keeps its first plan: the period it opened
        // and the offsets it measured must not be planned a second time.
        if self
            .planned
            .is_some_and(|(picture, ..)| picture == frame.picture)
        {
            return;
        }
        self.offsets.clear();
        let cells = frame.grid.0 * frame.grid.1;
        if frame.key || !self.periodic(frame.period) || frame.grid != self.grid {
            // A key, a flat frame or a new geometry: this frame starts a
            // period with no history.
            self.grid = frame.grid;
            self.history = None;
            self.forecast = None;
            self.measured = None;
            self.start_period(frame.picture, cells);
            return;
        }
        let overdue = frame.refreshes && self.frames >= MAX_PERIOD_FRAMES;
        if frame.layer != 0 && !overdue {
            self.planned = Some((frame.picture, true, frame.refreshes));
            return;
        }
        if self.frames > 0 && self.carried.len() == cells {
            self.measure(frame.top_offset);
            self.forecast_offsets(frame);
        }
        self.start_period(frame.picture, cells);
    }

    /// Start a period at base picture `picture`.
    fn start_period(&mut self, picture: u64, cells: usize) {
        self.planned = Some((picture, false, true));
        let spare = &mut self.spare;
        spare.extend(self.origins.drain(..).filter_map(|(_, map)| match map {
            OriginMap::Cells(cells) => Some(cells),
            OriginMap::Base => None,
        }));
        self.carried.clear();
        self.carried.resize(cells, 0.);
        self.frames = 0;
    }

    /// Close the running period: its measured share per cell, the gate's
    /// error against the forecast made for it, and the history.
    fn measure(&mut self, top_offset: f64) {
        let frames = self.frames as f32;
        // Several later cells may carry one base cell: past 1 it is fully carried.
        let measured: Vec<f32> = self.carried.iter().map(|&c| (c / frames).min(1.)).collect();
        if let Some(forecast) = &self.forecast {
            let error = forecast
                .iter()
                .zip(&measured)
                .map(|(&f, &m)| f64::from((f - forecast_share(m)).abs()))
                .sum::<f64>()
                / measured.len().max(1) as f64
                * top_offset.max(0.);
            self.error = match self.last_error {
                Some(_) => GATE_MEMORY * self.error + (1. - GATE_MEMORY) * error,
                None => error,
            };
            self.last_error = Some(error);
        }
        let memory = self.memory;
        match self.history.as_mut() {
            Some(history) => {
                for (h, &m) in history.iter_mut().zip(&measured) {
                    *h = memory * *h + (1. - memory) * m;
                }
            }
            None => self.history = Some(measured.clone()),
        }
        self.measured = Some(measured);
        self.measured_frames = self.frames;
    }

    /// The base frame's forecast from the history, and its offsets.
    fn forecast_offsets(&mut self, frame: &PropagationFrame) {
        let Some(history) = &self.history else {
            return;
        };
        let forecast: Vec<f32> = history.iter().map(|&h| forecast_share(h)).collect();
        // A finer key would be planned from the level the offsets lowered
        // (the frame's blocks went coarser, so its level finer).
        let quiet = self.prekey && frame.before_key;
        let scale = if quiet {
            0.
        } else {
            self.strength * self.gate() * frame.top_offset.max(0.)
        };
        if scale > 0. {
            self.offsets
                .extend(forecast.iter().map(|&f| scale * f64::from(1. - f)));
        }
        self.forecast = Some(forecast);
    }

    /// The gate (0..1) from the forecast's recent error.
    fn gate(&self) -> f64 {
        if self.gate_error <= 0. {
            return 1.;
        }
        (1. - self.error / self.gate_error).clamp(0., 1.)
    }

    /// Fold in the kept picture `ids` names, coded with its references, whose
    /// kept coding's inter leaves carried `leaves`.
    pub fn observe(&mut self, ids: PictureIds, leaves: impl IntoIterator<Item = CarriedLeaf>) {
        let Some((planned, continues, refreshes)) = self.planned.take() else {
            return;
        };
        let (cols, rows) = self.grid;
        let index = ids.picture;
        if planned != index || cols == 0 {
            return;
        }
        if !continues {
            self.origins.push((index, OriginMap::Base));
            return;
        }
        self.frames += 1;
        // A reference outside the period carries nothing of its base.
        let origins = &self.origins;
        let find = |frame: Option<u64>| {
            frame
                .and_then(|f| origins.iter().find(|(i, _)| *i == f))
                .map(|(_, map)| match map {
                    OriginMap::Base => Reference::Base,
                    OriginMap::Cells(cells) => Reference::Cells(cells),
                })
        };
        let (primary, secondary) = (find(ids.primary), find(ids.secondary));
        // A frame no later frame predicts from needs no map: its carries
        // are counted, not chained.
        let mut map = refreshes.then(|| {
            let mut map = self.spare.pop().unwrap_or_default();
            map.clear();
            map.resize(cols * rows, Origin::NONE);
            map
        });
        let mut pass = FramePass {
            carried: &mut self.carried,
            grid: (cols, rows),
            secondary,
        };
        // One block loop per reference kind and per chained or not, so the
        // common block (from the primary alone) costs no test per block
        // or cell beyond its own.
        match (primary, map.as_deref_mut()) {
            (Some(Reference::Base), Some(map)) => {
                pass.run(leaves, primary, Some(&base_origin), &mut |i, o| {
                    map[i] = o;
                });
            }
            (Some(Reference::Base), None) => {
                pass.run(leaves, primary, Some(&base_origin), &mut |_, _| {});
            }
            (Some(Reference::Cells(cells)), Some(map)) => {
                pass.run(leaves, primary, Some(&|i: usize| cells[i]), &mut |i, o| {
                    map[i] = o;
                });
            }
            (Some(Reference::Cells(cells)), None) => {
                pass.run(leaves, primary, Some(&|i: usize| cells[i]), &mut |_, _| {});
            }
            (None, Some(map)) => {
                pass.run(leaves, None, None::<&fn(usize) -> Origin>, &mut |i, o| {
                    map[i] = o;
                });
            }
            (None, None) => pass.run(leaves, None, None::<&fn(usize) -> Origin>, &mut |_, _| {}),
        }
        if let Some(map) = map {
            self.origins.push((index, OriginMap::Cells(map)));
        }
    }
}

/// The origins of a reference frame of the running period.
#[derive(Debug, Clone, Copy)]
enum Reference<'a> {
    /// The period's base: every cell its own origin, kept whole.
    Base,
    /// A later frame's origin map.
    Cells(&'a [Origin]),
}

/// The base cell `cell` as its own origin, kept whole.
fn base_origin(cell: usize) -> Origin {
    Origin {
        cell: cell as u32,
        kept: 1.,
    }
}

/// One coded frame's carry pass over its blocks
/// ([`Propagation::observe`]).
struct FramePass<'a, 'r> {
    carried: &'a mut [f32],
    grid: (usize, usize),
    secondary: Option<Reference<'r>>,
}

impl FramePass<'_, '_> {
    /// Count every carried leaf of the frame, the origins of its primary
    /// reference read through `origin` (`None`: outside the period), and
    /// hand each cell's origin to `chain`.
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "one copy per reference kind and chain: the block loop must fuse with them"
    )]
    fn run(
        &mut self,
        leaves: impl IntoIterator<Item = CarriedLeaf>,
        primary: Option<Reference<'_>>,
        origin: Option<&impl Fn(usize) -> Origin>,
        chain: &mut impl FnMut(usize, Origin),
    ) {
        for leaf in leaves {
            match (leaf.source, origin) {
                (LeafSource::Primary, Some(origin)) => {
                    let walk = Walk::new(&leaf, leaf.vector, self.grid);
                    walk.run(self.carried, origin, leaf.share, chain);
                }
                (LeafSource::Primary, None) => {}
                _ => self.carry_parts(&leaf, primary, chain),
            }
        }
    }

    /// A block predicted from another reference than the primary alone
    /// (rare): each reference carries its part, the chain following the
    /// first.
    #[inline(never)]
    fn carry_parts(
        &mut self,
        leaf: &CarriedLeaf,
        primary: Option<Reference<'_>>,
        chain: &mut dyn FnMut(usize, Origin),
    ) {
        let (mv, share) = (leaf.vector, leaf.share);
        let half = share / 2.;
        let (first, second) = match leaf.source {
            LeafSource::Primary => ((primary, mv, share), None),
            LeafSource::Secondary => ((self.secondary, mv, share), None),
            LeafSource::Compound { secondary_vector } => (
                (primary, mv, half),
                Some((self.secondary, secondary_vector, half)),
            ),
            LeafSource::Pair { second_vector } => {
                ((primary, mv, half), Some((primary, second_vector, half)))
            }
        };
        for (n, (reference, mv, share)) in std::iter::once(first).chain(second).enumerate() {
            let mut no_chain = |_: usize, _: Origin| {};
            let chain: &mut dyn FnMut(usize, Origin) =
                if n == 0 { &mut *chain } else { &mut no_chain };
            let walk = Walk::new(leaf, mv, self.grid);
            match reference {
                Some(Reference::Base) => walk.run(self.carried, &base_origin, share, chain),
                Some(Reference::Cells(cells)) => {
                    walk.run(self.carried, &|i: usize| cells[i], share, chain);
                }
                None => {}
            }
        }
    }
}

/// The cells of a leaf and the reference cells its vector lands on, on
/// a `cols` x `rows` grid.
struct Walk {
    cols: usize,
    rows_max: isize,
    x: std::ops::Range<usize>,
    y: std::ops::Range<usize>,
    /// The vector in cells.
    shift: (isize, isize),
    /// Where every source cell lies inside the grid (most blocks): the
    /// source's index less the cell's, one offset for the whole block.
    inside: Option<isize>,
}

impl Walk {
    #[inline]
    fn new(leaf: &CarriedLeaf, mv: (i16, i16), (cols, rows): (usize, usize)) -> Self {
        let (dx, dy) = (cell_shift(mv.0), cell_shift(mv.1));
        let ((x, y), (width, height)) = (leaf.origin, leaf.size);
        let (x0, y0) = (x >> CELL_LOG2, y >> CELL_LOG2);
        let x1 = (x0 + (width >> CELL_LOG2).max(1)).min(cols);
        let y1 = (y0 + (height >> CELL_LOG2).max(1)).min(rows);
        let within = |from: usize, to: usize, d: isize, size: usize| {
            from as isize + d >= 0 && to as isize + d <= size as isize
        };
        let inside = (within(x0, x1, dx, cols) && within(y0, y1, dy, rows))
            .then_some(dy * cols as isize + dx);
        Self {
            cols,
            rows_max: rows as isize - 1,
            x: x0..x1,
            y: y0..y1,
            shift: (dx, dy),
            inside,
        }
    }

    /// Hand every cell of the block, with the origin `source` gives its
    /// reference cell (clamped to the grid) carried on `share` of, to
    /// `chain`, and add its kept share to its origin's count, row by row,
    /// left to right.
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "one copy per source and chain closure: the per-cell visit must fuse with them"
    )]
    fn run(
        &self,
        carried: &mut [f32],
        source: &impl Fn(usize) -> Origin,
        share: f32,
        chain: &mut (impl FnMut(usize, Origin) + ?Sized),
    ) {
        let mut visit = |to: usize, from: usize| {
            let origin = source(from);
            let kept = origin.kept * share;
            chain(
                to,
                Origin {
                    cell: origin.cell,
                    kept,
                },
            );
            carried[origin.cell as usize] += kept;
        };
        if let Some(delta) = self.inside {
            for y in self.y.clone() {
                let row = y * self.cols;
                for at in row + self.x.start..row + self.x.end {
                    visit(at, at.wrapping_add_signed(delta));
                }
            }
            return;
        }
        let (dx, dy) = self.shift;
        let last = self.cols as isize - 1;
        for y in self.y.clone() {
            let from = (y as isize + dy).clamp(0, self.rows_max) as usize * self.cols;
            for x in self.x.clone() {
                let sx = (x as isize + dx).clamp(0, last) as usize;
                visit(y * self.cols + x, from + sx);
            }
        }
    }
}

/// The forecast share of a cell from its measured history.
fn forecast_share(history: f32) -> f32 {
    (FORECAST_INTERCEPT + FORECAST_SLOPE * history).clamp(0., 1.)
}

/// A vector component (codec vector units) in whole cells, rounded to the
/// nearest.
fn cell_shift(mv: i16) -> isize {
    let units = i32::from(mv);
    let half = MV_UNITS_PER_CELL / 2;
    (units + half).div_euclid(MV_UNITS_PER_CELL) as isize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> LayerParams {
        LayerParams {
            propagation: 1.,
            propagation_memory: 0.,
            ..LayerParams::default()
        }
    }

    fn frame(picture: u64, layer: u8) -> PropagationFrame {
        PropagationFrame {
            picture,
            key: picture == 0,
            period: Period::Layered,
            layer,
            top_offset: 4.,
            before_key: false,
            grid: (2, 1),
            refreshes: true,
        }
    }

    /// Picture `picture`, predicting from the one before it.
    fn ids(picture: u64) -> PictureIds {
        PictureIds {
            picture,
            primary: picture.checked_sub(1),
            secondary: None,
        }
    }

    /// An 8-high leaf at `x` of `width` carrying `share` of the primary at
    /// `vector`, or another `source`.
    fn leaf(
        x: usize,
        width: usize,
        (vector, source, share): ((i16, i16), LeafSource, f32),
    ) -> CarriedLeaf {
        CarriedLeaf {
            origin: (x, 0),
            size: (width, 8),
            vector,
            source,
            share,
        }
    }

    /// Cell 0 (8x8 at x 0) carried along the zero vector, cell 1 coded
    /// intra (no carry).
    fn leaves() -> Vec<CarriedLeaf> {
        vec![leaf(0, 8, ((0, 0), LeafSource::Primary, 1.))]
    }

    #[test]
    fn a_carried_cell_keeps_the_base_quantizer_and_a_coded_one_goes_up() {
        let mut p = Propagation::new(&params()).unwrap();
        for index in 0..4 {
            p.plan(&frame(index, u8::from(index != 0)));
            p.observe(ids(index), leaves());
        }
        p.plan(&frame(4, 0));
        let offsets = p.offsets().unwrap();
        let top = 4.;
        let expected = |share: f32| top * f64::from(1. - forecast_share(share));
        assert!((offsets[0] - expected(1.)).abs() < 1e-6);
        assert!((offsets[1] - expected(0.)).abs() < 1e-6);
        assert!(offsets[1] > offsets[0]);
        assert_eq!(p.forecast_state().2, 3);
    }

    /// L1T2 with periods from one boosted base-layer picture (the anchor,
    /// planned at layer 0) to the next: picture `index` predicts from the
    /// base-layer picture before it (two back, or one back for an
    /// upper-layer picture).
    fn l1t2(index: u64) -> (PropagationFrame, PictureIds) {
        let upper = index % 2 == 1;
        let frame = PropagationFrame {
            refreshes: !upper,
            ..frame(index, u8::from(!index.is_multiple_of(4)))
        };
        let back = if upper { 1 } else { 2 };
        let ids = PictureIds {
            picture: index,
            primary: index.checked_sub(back),
            secondary: None,
        };
        (frame, ids)
    }

    /// The anchor's cells are carried through the base-layer pictures of the
    /// period, which chain, and counted on the upper-layer pictures, which
    /// do not: cell 0 is copied by every picture, cell 1 by the upper-layer
    /// pictures alone (the base-layer picture between codes it intra), so
    /// the second upper-layer picture, predicting from that base-layer
    /// picture, carries nothing of anchor cell 1.
    #[test]
    fn a_layered_period_runs_from_anchor_to_anchor() {
        let mut p = Propagation::new(&params()).unwrap();
        let both = [
            leaf(0, 8, ((0, 0), LeafSource::Primary, 1.)),
            leaf(8, 8, ((0, 0), LeafSource::Primary, 1.)),
        ];
        for index in 0..4 {
            let (frame, ids) = l1t2(index);
            p.plan(&frame);
            let leaves = if index == 2 { leaves() } else { both.to_vec() };
            p.observe(ids, leaves);
        }
        let (anchor, _) = l1t2(4);
        p.plan(&anchor);
        let (_, measured, frames) = p.forecast_state();
        assert_eq!(frames, 3);
        let measured = measured.unwrap();
        assert!((measured[0] - 1.).abs() < 1e-6, "{measured:?}");
        assert!((measured[1] - 1. / 3.).abs() < 1e-6, "{measured:?}");
        assert!(p.offsets().unwrap()[1] > p.offsets().unwrap()[0]);
    }

    /// Base pictures that stop coming: a period closes at the first frame
    /// that refreshes a slot once it has run [`MAX_PERIOD_FRAMES`], so the
    /// origin maps kept stay bounded.
    #[test]
    fn a_period_without_its_next_base_closes_when_overdue() {
        let mut p = Propagation::new(&params()).unwrap();
        for index in 0..200 {
            let (frame, ids) = l1t2(index);
            p.plan(&PropagationFrame {
                layer: u8::from(index != 0),
                ..frame
            });
            p.observe(ids, leaves());
            // An upper-layer frame may run one past the bound: only a frame
            // that refreshes a slot opens a period.
            assert!(p.frames <= MAX_PERIOD_FRAMES + 1, "{index}: {}", p.frames);
            assert!(p.origins.len() <= MAX_PERIOD_FRAMES as usize + 1);
        }
        assert!(p.forecast_state().1.is_some());
    }

    /// A base-layer picture that opens a period after every upper-layer
    /// picture (no base-layer cadence) measures that picture alone.
    #[test]
    fn every_base_layer_picture_opens_a_period_without_a_base_layer_cadence() {
        let mut p = Propagation::new(&params()).unwrap();
        for index in 0..3 {
            let (frame, ids) = l1t2(index);
            p.plan(&PropagationFrame {
                layer: u8::from(index % 2 == 1),
                ..frame
            });
            p.observe(ids, leaves());
        }
        assert_eq!(p.forecast_state().2, 1);
    }

    #[test]
    fn the_carry_follows_the_vector_to_its_base_cell() {
        let mut p = Propagation::new(&params()).unwrap();
        p.plan(&frame(0, 0));
        p.observe(ids(0), []);
        p.plan(&frame(1, 1));
        // Cell 0 carries base cell 1 (one cell to the right).
        let shift = (MV_UNITS_PER_CELL as i16, 0);
        p.observe(ids(1), [leaf(0, 8, (shift, LeafSource::Primary, 1.))]);
        p.plan(&frame(2, 0));
        let (_, measured, frames) = p.forecast_state();
        assert_eq!(frames, 1);
        assert_eq!(measured.unwrap(), [0., 1.]);
    }

    #[test]
    fn a_partly_carried_cell_counts_its_share_along_the_chain() {
        let mut p = Propagation::new(&params()).unwrap();
        p.plan(&frame(0, 0));
        p.observe(ids(0), []);
        for index in 1..3 {
            p.plan(&frame(index, 1));
            p.observe(
                ids(index),
                [leaf(0, 16, ((0, 0), LeafSource::Primary, 0.5))],
            );
        }
        p.plan(&frame(3, 0));
        let (_, measured, frames) = p.forecast_state();
        assert_eq!(frames, 2);
        // Frame 1 keeps half of each base cell, frame 2 half of that.
        assert_eq!(measured.unwrap(), [0.375, 0.375]);
    }

    #[test]
    fn a_pair_credits_half_to_each_vectors_base_cell() {
        let mut p = Propagation::new(&params()).unwrap();
        p.plan(&frame(0, 0));
        p.observe(ids(0), []);
        p.plan(&frame(1, 1));
        // Cell 0's first vector lands on base cell 0, its second on cell 1.
        let second_vector = (MV_UNITS_PER_CELL as i16, 0);
        let pair = LeafSource::Pair { second_vector };
        p.observe(ids(1), [leaf(0, 8, ((0, 0), pair, 1.))]);
        p.plan(&frame(2, 0));
        let (_, measured, frames) = p.forecast_state();
        assert_eq!(frames, 1);
        assert_eq!(measured.unwrap(), [0.5, 0.5]);
    }

    /// A reference outside the running period (here none: the coded
    /// references name no picture of it) carries nothing.
    #[test]
    fn a_reference_outside_the_period_carries_nothing() {
        let mut p = Propagation::new(&params()).unwrap();
        p.plan(&frame(0, 0));
        p.observe(ids(0), []);
        p.plan(&frame(1, 1));
        let outside = PictureIds {
            picture: 1,
            primary: Some(7),
            secondary: None,
        };
        p.observe(outside, leaves());
        p.plan(&frame(2, 0));
        assert_eq!(p.forecast_state().1.unwrap(), [0., 0.]);
    }

    #[test]
    fn a_key_starts_without_history() {
        let mut p = Propagation::new(&params()).unwrap();
        p.plan(&frame(0, 0));
        p.observe(ids(0), []);
        assert!(p.offsets().is_none());
        assert!(p.forecast_state().1.is_none());
    }

    /// A kept leaf's carry as the trait lends it: an unmeasured residual
    /// carries nothing, an intra leaf is no carry.
    #[test]
    fn a_kept_leaf_without_a_measured_survival_carries_nothing() {
        use crate::rate_control::api::LeafPrediction;
        let kept = |survival| CodedLeaf {
            origin: (8, 0),
            size: (8, 8),
            step: 10.,
            zero_vector_copy: false,
            prediction: Some(LeafPrediction {
                vector: (4, 0),
                source: LeafSource::Primary,
                survival,
            }),
        };
        let carried = CarriedLeaf::of_kept(&kept(None)).unwrap();
        assert_eq!(carried, leaf(8, 8, ((4, 0), LeafSource::Primary, 0.)));
        assert_eq!(CarriedLeaf::of_kept(&kept(Some(0.25))).unwrap().share, 0.25);
        let intra = CodedLeaf {
            prediction: None,
            ..kept(None)
        };
        assert_eq!(CarriedLeaf::of_kept(&intra), None);
    }

    #[test]
    fn vectors_round_to_the_nearest_cell() {
        assert_eq!(cell_shift(0), 0);
        assert_eq!(cell_shift((MV_UNITS_PER_CELL / 2 - 1) as i16), 0);
        assert_eq!(cell_shift((MV_UNITS_PER_CELL / 2) as i16), 1);
        assert_eq!(cell_shift(-(MV_UNITS_PER_CELL / 2 + 1) as i16), -1);
    }
}
