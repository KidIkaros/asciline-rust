//! The static decision's evidence for one coding (`decision::is_static`;
//! docs/handoff/static-detect.md "The static decision"): which units (the
//! codec's smallest block) are static candidates: every 8x8 cell refined
//! at the coding's step (`nc_analysis::refined`) where the analysis' 16x16
//! vector against the reconstruction is zero. What the coding in progress
//! made of a candidate's neighbours is not kept here: the codec's own
//! record of its coded blocks answers (`decision::refined_static`,
//! `CodecBackend::coded_zero_copy`).
//!
//! The candidates are computed in one pass as the coding begins, not per
//! call: every reader (planner, RD split, skip run, static skip, leaf) asks
//! of each of its nodes, and evaluating the refined test per call cost a
//! moving clip about 3 % of its instructions for a decision that almost
//! never fires there (`frame_cost`, H.264 veryfast, ducks, 093f6729e:
//! `is_static` 1.46 M instructions a frame, the per-cell vector reads and
//! copies another 0.9 M).
//!
//! The pass writes one eligibility bit per *unit*, the codec's smallest
//! block (H.264: the 16x16 macroblock, its four 8x8 cells all tested;
//! other codecs: the 8x8 cell), so the decision's main test reads one bit
//! per unit of the block asked. A unit is eligible where every cell of it
//! is refined and the 16x16 analysis vector over each is zero. The zero
//! vectors come as a word a row segment of 64 squares
//! (`Residual::zero_best_into`): an empty word rules out the segment, and
//! cells are tested only at its candidate positions. A coding with no
//! eligible unit (most frames of moving content) builds nothing more: no
//! block of it can be static.
//!
//! Built as a cell map, a square scan, a zero-vector grid and a mask, the
//! eligibility cost a 720p moving clip about 1 M instructions a frame
//! (`frame_cost`, H.264 veryfast, ducks, aeae3e18d).
//!
//! With the fast path off (or off the reference, or on a moving camera)
//! nothing is built (`StaticRule::Scene`): `decision::is_static` reads the
//! scene's flags as main does, and the coding costs what main's does.
//!
//! One map per encoder, cleared as each coding of a frame begins.

use crate::decision::PRE_ANALYSIS_BLOCK_LOG2;
use nc_analysis::MotionAnalysis;
use nc_analysis::RefinedRow;
use nc_analysis::chroma_cells::ChromaCells;
use nc_analysis::preanalysis::PreAnalysis;
use nc_common::{Picture, Plane, PlaneIndex, SourceFetch, SourcePlane};
use nc_dsp::Dsp;

/// An 8x8 cell's side in samples.
const CELL: usize = 1 << PRE_ANALYSIS_BLOCK_LOG2;

/// The samples the evidence measures its candidates' drift and hot-4x4
/// terms from ([`StaticEvidence::begin`]): the coding's source and the
/// reference it copies from, the one pre-analysis measured.
pub(crate) struct CellSamples<'a, 's> {
    pub(crate) dsp: &'a Dsp,
    pub(crate) source: &'a mut SourceFetch<'s>,
    pub(crate) reference: &'a Picture,
}

/// Per cell of the unit row being classified, what
/// [`StaticEvidence::measure_units`] measured of its candidates' cells,
/// one array per cell row of a unit (at most two: a 16x16 unit).
#[derive(Debug, Default)]
struct CellMeasures {
    /// The kernel's SADs (pre-analysis stored the same; not read).
    sads: Vec<u16>,
    /// Each cell's largest 4x4 zero-vector SAD.
    quad_max: [Vec<u16>; 2],
    /// Each reference cell's sample sum (where a drift bound reads it).
    ref_sums: [Vec<u16>; 2],
}

impl CellMeasures {
    /// Room for a cell row of `cols` cells.
    fn resize(&mut self, cols: usize) {
        self.sads.resize(cols, 0);
        for row in 0..2 {
            self.quad_max[row].resize(cols, 0);
            self.ref_sums[row].resize(cols, 0);
        }
    }
}

/// The analysis field size the zero-vector evidence is read at (16x16:
/// the whole-pool records' macroblock vector; the 8x8 search's best on a
/// still block is often a sample off zero).
const ZERO_LOG2: u8 = PRE_ANALYSIS_BLOCK_LOG2 + 1;
/// The zero-vector square's side in cells, log2.
const ZERO_SHIFT: u8 = ZERO_LOG2 - PRE_ANALYSIS_BLOCK_LOG2;

/// Which static decision a coding reads (`decision::is_static`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) enum StaticRule {
    /// The scene's noise-relative static flag on every cell: where the
    /// refined fast path is off (`decision.refined_skip` 0).
    #[default]
    Scene,
    /// The refined rule at sample step `step` (`nc_analysis::refined`)
    /// with zero analysis vectors and still neighbours, the smallest block
    /// of side `1 << min_log2`: with the fast path on.
    Refined {
        /// The coding's sample step.
        step: f32,
        /// The codec's smallest block.
        min_log2: u8,
        /// The 4x4 luma SAD bound at the frame's quantizer the fast path
        /// holds every 4x4 to (`static_skip.rs` `hot_4x4_bound`): a unit
        /// whose every 4x4 SAD is within it is luma-clean
        /// ([`StaticEvidence::luma_verdict`]).
        clean_sad: u32,
    },
}

/// The evidence of the coding in progress (module docs): one eligibility
/// flag per unit, raster order, so the decision's main test is a run of
/// bits read with no per-cell lookup.
#[derive(Debug, Default)]
pub(crate) struct StaticEvidence {
    /// The picture in cells.
    cols: usize,
    rows: usize,
    /// A unit's side in cells, log2 (module docs).
    unit_shift: u8,
    /// Units per row (a partial unit at the picture's edge is never
    /// eligible).
    unit_cols: usize,
    /// Per unit, one bit: every cell a candidate (refined rule: refined at
    /// the coding's step, with a zero analysis vector on the 16x16 square
    /// holding it).
    eligible: BitRows,
    /// Per unit, one bit, of the eligible units: no 4x4 zero-vector SAD of
    /// it over `clean_sad` (exact: from each cell's largest 4x4 SAD).
    clean: BitRows,
    /// The 4x4 luma SAD bound `clean` was tested at.
    clean_sad: u32,
    /// The candidates' measured cells, scratch for one unit row.
    measures: CellMeasures,
    /// Per unit, one bit: its chroma cells' largest 4x4 SADs measured
    /// (`chroma_max`; eligible 16x16 units only).
    chroma_measured: BitRows,
    /// Per plane (U, V), per unit: its chroma cell's largest 4x4 SAD where
    /// `chroma_measured`.
    chroma_max: [Vec<u16>; 2],
    /// Per 16x16 square, one bit (`Residual::zero_best_into`): whether
    /// the analysis vector is zero; scratch while the units are classified.
    zero: Vec<u64>,
    /// Whether any unit is eligible: without one, no block of the coding
    /// is static and readers stop at one flag.
    active: bool,
    /// The coding's rule.
    rule: StaticRule,
}

impl StaticEvidence {
    /// Begin a coding of a `width` x `height` luma picture with
    /// pre-analysis `pre` and motion `motion` (none on a key frame) under
    /// `rule`: every cell not coded, and the eligible units.
    pub(crate) fn begin(
        &mut self,
        (width, height): (usize, usize),
        (pre, motion): (Option<&PreAnalysis>, Option<&MotionAnalysis>),
        rule: StaticRule,
        samples: CellSamples<'_, '_>,
    ) {
        let cell = 1usize << PRE_ANALYSIS_BLOCK_LOG2;
        (self.cols, self.rows) = (width.div_ceil(cell), height.div_ceil(cell));
        self.active = false;
        self.rule = rule;
        self.eligible.clear();
        // The scene rule builds nothing: `decision::is_static` reads the
        // scene's flags as main does.
        let StaticRule::Refined {
            step,
            min_log2,
            clean_sad,
        } = rule
        else {
            return;
        };
        self.unit_shift = min_log2.saturating_sub(PRE_ANALYSIS_BLOCK_LOG2);
        let side = 1usize << self.unit_shift;
        self.unit_cols = self.cols.div_ceil(side);
        let unit_rows = self.rows.div_ceil(side);
        // Residual: which cells are refined at this coding's step against
        // the reconstruction it copies, with zero vectors?
        let Some(field) = pre
            .zip(motion)
            .map(|(pre, motion)| motion.residual_with(pre))
        else {
            return;
        };
        let Some(zero_size) = field.zero_best_into(ZERO_LOG2, &mut self.zero) else {
            return;
        };
        let zero_words = zero_size.0.div_ceil(WORD_BITS);
        self.eligible.reset(self.unit_cols, unit_rows);
        self.clean.reset(self.unit_cols, unit_rows);
        self.chroma_measured.reset(self.unit_cols, unit_rows);
        for maxima in &mut self.chroma_max {
            maxima.resize(self.unit_cols * unit_rows, 0);
        }
        self.clean_sad = clean_sad;
        let limit = field.refined_limit_at(step);
        // The SAD and luma terms first, on what pre-analysis stored; the
        // drift and hot-4x4 terms only for the units that pass them
        // (`measure_units`).
        let refined = field.refined_cells(limit.without_drift());
        let drifting = limit.bounds_drift().then(|| field.refined_cells(limit));
        let CellSamples {
            dsp,
            source,
            reference,
        } = samples;
        self.measures.resize(self.cols);
        // A unit lies within one zero-vector square (no codec's smallest
        // block is larger than 16x16): a square's bit covers its units.
        debug_assert!(self.unit_shift <= ZERO_SHIFT);
        let spread = ZERO_SHIFT - self.unit_shift;
        // Units wholly inside the picture's columns (a partial unit at the
        // edge is never eligible).
        let inside_units = self.cols >> self.unit_shift;
        let zero_rows = zero_size.1;
        for unit_row in 0..unit_rows {
            let row = unit_row << self.unit_shift;
            let zero_row = row >> ZERO_SHIFT;
            // A unit reaching below the picture or the field: none.
            if zero_row >= zero_rows || row + side > self.rows {
                continue;
            }
            let zero = &self.zero[zero_row * zero_words..(zero_row + 1) * zero_words];
            // The unit's first and last cell rows (one row at 8x8), fetched
            // only for a row segment with a candidate: on moving content
            // most segments' zero word is empty and no cell is tested.
            let mut cells = None;
            let mut any = false;
            for word in 0..self.eligible.words_per_row {
                let candidates = spread_bits(zero, word, spread)
                    & low_bits(inside_units.saturating_sub(word * WORD_BITS));
                if candidates == 0 {
                    continue;
                }
                let (first, last) =
                    cells.get_or_insert_with(|| (refined.row(row), refined.row(row + side - 1)));
                let eligible = stored_eligible((first, last), word, candidates, self.unit_shift);
                self.eligible.words[unit_row * self.eligible.words_per_row + word] = eligible;
                any |= eligible != 0;
            }
            // Of the units passing the stored terms, those passing the
            // measured ones, and of those the luma-clean: the row's source
            // fetched once, only for a row with a unit to measure.
            if any {
                let rows = drifting
                    .as_ref()
                    .map(|cells| (cells.row(row), cells.row(row + side - 1)));
                let samples = (dsp, &mut *source, reference);
                any = self.measure_row(unit_row, samples, rows, field.chroma_cells());
            }
            self.active |= any;
        }
    }

    /// Of unit row `unit_row`'s units passing the stored terms (its
    /// `eligible` words so far), keep those passing the measured ones and
    /// mark the luma-clean (`rows`: the unit's first and last cell rows
    /// under the whole limit, `None` without a drift bound); for the kept
    /// ones, where `chroma` holds their chroma SADs, measure their chroma
    /// cells' largest 4x4 SADs ([`Self::chroma_maxima`]). Whether any is
    /// left.
    ///
    /// Speed heuristic, exact. What it skips: measuring each cell's largest
    /// 4x4 SAD and reference sum (luma and chroma) in pre-analysis, on every
    /// cell of every frame: pre-analysis runs its plain SAD kernels, as with
    /// the fast path off, and only the cells of units the stored terms leave
    /// are measured here, from the same samples by the same kernel
    /// (`Dsp::sad_quad_max_8x8_row`). Why it is safe: only an eligible
    /// unit's measurements are read (the drift term, [`Self::luma_verdict`],
    /// [`Self::chroma_maxima`]). Measured: docs/handoff/static-fast-path.md
    /// "Step 2".
    fn measure_row(
        &mut self,
        unit_row: usize,
        (dsp, source, reference): (&Dsp, &mut SourceFetch<'_>, &Picture),
        rows: Option<(RefinedRow<'_>, RefinedRow<'_>)>,
        chroma: Option<&ChromaCells>,
    ) -> bool {
        let row = unit_row << self.unit_shift;
        let side = 1usize << self.unit_shift;
        let words = self.eligible.words_per_row;
        let y = row * CELL;
        let luma = source.fetch_luma(0..self.cols * CELL, y..y + side * CELL);
        let reference_luma = reference.plane(PlaneIndex::Y);
        let CellMeasures {
            sads,
            quad_max,
            ref_sums,
        } = &mut self.measures;
        for word in 0..words {
            for (start, len) in kernel_spans(self.eligible.words[unit_row * words + word]) {
                let first = (word * WORD_BITS + start) << self.unit_shift;
                let cells = first..first + (len << self.unit_shift);
                for r in 0..side {
                    let sums = rows.is_some().then(|| &mut ref_sums[r][..]);
                    let out = (&mut sads[..], &mut quad_max[r][..], sums);
                    measure_cells(dsp, (&luma, reference_luma), (row + r, cells.clone()), out);
                }
            }
        }
        let mut any = false;
        for word in 0..words {
            let index = unit_row * words + word;
            let eligible = self.eligible.words[index];
            if eligible == 0 {
                continue;
            }
            let (eligible, clean) = self.measured_units(word, eligible, rows);
            self.eligible.words[index] = eligible;
            self.clean.words[unit_row * self.clean.words_per_row + word] = clean;
            any |= eligible != 0;
        }
        if any && let Some(cells) = chroma.filter(|_| self.unit_shift == ZERO_SHIFT) {
            self.measure_chroma(unit_row, (dsp, source, reference), cells);
        }
        any
    }

    /// Measure the chroma cells (one a plane a 16x16 unit) of unit row
    /// `unit_row`'s eligible units that `cells` holds SADs of: each one's
    /// largest 4x4 SAD, kept for [`Self::chroma_maxima`].
    fn measure_chroma(
        &mut self,
        unit_row: usize,
        (dsp, source, reference): (&Dsp, &mut SourceFetch<'_>, &Picture),
        cells: &ChromaCells,
    ) {
        let words = self.eligible.words_per_row;
        let units = unit_row * self.unit_cols..(unit_row + 1) * self.unit_cols;
        let y = unit_row * 2 * CELL;
        for (plane, maxima) in [PlaneIndex::U, PlaneIndex::V]
            .into_iter()
            .zip(&mut self.chroma_max)
        {
            let samples = source.fetch_plane(plane, 0..self.cols * CELL, y..y + 2 * CELL);
            let planes = (&samples, reference.plane(plane));
            for word in 0..words {
                let index = unit_row * words + word;
                let eligible = self.eligible.words[index];
                for (start, len) in kernel_spans(eligible) {
                    let first = word * WORD_BITS + start;
                    // Units whose chroma the analysis did not measure (an
                    // edge, NV12 input) keep no maxima: their verdict reads
                    // the samples.
                    if !cells.holds(first, unit_row, len, 1) {
                        continue;
                    }
                    let out = (
                        &mut self.measures.sads[..],
                        &mut maxima[units.clone()],
                        None,
                    );
                    measure_cells(dsp, planes, (unit_row, first..first + len), out);
                    // Both planes are held alike (`ChromaCells::holds`).
                    self.chroma_measured.words[index] |= (low_bits(len) << start) & eligible;
                }
            }
        }
    }

    /// Of the `eligible` units of segment `word` of the unit row just
    /// measured ([`Self::measure_row`]): those whose cells pass the drift
    /// term (`rows`: the unit's first and last cell rows under the whole
    /// limit; `None` without a drift bound), and of those the luma-clean
    /// ones (no 4x4 SAD over `clean_sad`), one bit a unit.
    fn measured_units(
        &self,
        word: usize,
        eligible: u64,
        rows: Option<(RefinedRow<'_>, RefinedRow<'_>)>,
    ) -> (u64, u64) {
        let side = 1usize << self.unit_shift;
        let CellMeasures {
            quad_max, ref_sums, ..
        } = &self.measures;
        let (mut passing, mut clean) = (0u64, 0u64);
        let mut units = eligible;
        while units != 0 {
            let bit = units.trailing_zeros() as usize;
            units &= units - 1;
            let col = (word * WORD_BITS + bit) << self.unit_shift;
            let cols = col..col + side;
            let drift_ok = rows.is_none_or(|(first, last)| {
                first.all_with_reference_sums(cols.clone(), &ref_sums[0][cols.clone()])
                    && (side == 1
                        || last.all_with_reference_sums(cols.clone(), &ref_sums[1][cols.clone()]))
            });
            if drift_ok {
                passing |= 1 << bit;
                let hot = quad_max[..side].iter().any(|maxima| {
                    maxima[cols.clone()]
                        .iter()
                        .any(|&max| u32::from(max) > self.clean_sad)
                });
                clean |= u64::from(!hot) << bit;
            }
        }
        (passing, clean)
    }

    /// The largest 4x4 SADs (U, V) of the chroma cells of the block of
    /// `extent` cells at `first`: one eligible 16x16 unit whose chroma the
    /// evidence measured ([`Self::measure_chroma`]); `None` otherwise.
    #[inline]
    pub(crate) fn chroma_maxima(
        &self,
        (col, row): (usize, usize),
        extent: (usize, usize),
    ) -> Option<[u16; 2]> {
        let side = 1usize << self.unit_shift;
        if self.unit_shift != ZERO_SHIFT || extent != (side, side) {
            return None;
        }
        let (unit_col, unit_row) = (col >> self.unit_shift, row >> self.unit_shift);
        if !self.chroma_measured.get(unit_col, unit_row) {
            return None;
        }
        let index = unit_row * self.unit_cols + unit_col;
        Some([self.chroma_max[0][index], self.chroma_max[1][index]])
    }

    /// Whether the coding reads the refined rule (with still neighbours;
    /// the scene rule reads the cells alone): the refined fast path's
    /// evidence, measured against the reference the coding copies from.
    #[inline]
    pub(crate) fn refined(&self) -> bool {
        matches!(self.rule, StaticRule::Refined { .. })
    }

    /// Whether every 4x4 luma SAD of the block of `extent` cells at
    /// `first`, a static candidate ([`Self::all_static`]), is within the
    /// 4x4 luma SAD bound `bound` now, where the evidence settles it with no
    /// sample read: `Some(true)` where every unit is clean at a bound no
    /// looser than `bound`; `Some(false)` where a unit is not clean, its bit
    /// exact, at a bound no tighter than `bound`; `None` otherwise (the
    /// samples decide; a block coded at another class's quantizer may have
    /// another bound). Faint edges moving inside a cell hid under the cell
    /// SAD (correctness review, 2026-12-04, finding 3).
    #[inline]
    pub(crate) fn luma_verdict(
        &self,
        (col, row): (usize, usize),
        extent: (usize, usize),
        bound: u32,
    ) -> Option<bool> {
        let shift = self.unit_shift;
        let side = 1 << shift;
        let clean = if extent == (side, side) {
            self.clean.get(col >> shift, row >> shift)
        } else {
            let units = (col >> shift)..(col + extent.0).div_ceil(side);
            ((row >> shift)..(row + extent.1).div_ceil(side))
                .all(|unit_row| self.clean.all_set(unit_row, units.clone()))
        };
        if clean && self.clean_sad <= bound {
            Some(true)
        } else if !clean && self.clean_sad >= bound {
            Some(false)
        } else {
            None
        }
    }

    /// Whether every cell of the block of `extent` cells at `first` is a
    /// static candidate (refined at the coding's step, zero analysis
    /// vector); false where the block reaches outside the picture. The row
    /// flag first, inlined into every reader: on moving content most
    /// blocks' unit row has no eligible unit.
    #[inline]
    pub(crate) fn all_static(&self, first: (usize, usize), extent: (usize, usize)) -> bool {
        // No eligible unit (most frames of moving content): no block.
        if !self.active {
            return false;
        }
        let shift = self.unit_shift;
        // One unit inside the picture's columns (every H.264 macroblock):
        // its bit, which is clear for a unit reaching below the picture.
        // The general walk cost such a block ~68 instructions a call
        // (`frame_cost`, a static 720p call).
        let side = 1 << shift;
        if extent == (side, side) && first.0 + side <= self.cols {
            return self.eligible.get(first.0 >> shift, first.1 >> shift);
        }
        self.units_eligible(first, extent)
    }

    /// [`Self::all_static`] past the row flag: one flag per unit, as a
    /// block is a whole number of units, aligned to them (no block is
    /// smaller than the codec's smallest).
    fn units_eligible(&self, (col, row): (usize, usize), (cols, rows): (usize, usize)) -> bool {
        let shift = self.unit_shift;
        let side = 1 << shift;
        debug_assert!(
            ((col | row | cols | rows) & (side - 1)) == 0,
            "a block is a whole number of aligned units"
        );
        if col + cols > self.cols || row + rows > self.rows {
            return false;
        }
        // Rounded out, so a smaller block (none is asked) is never
        // answered by an empty run.
        let units = (col >> shift)..(col + cols).div_ceil(side);
        ((row >> shift)..(row + rows).div_ceil(side))
            .all(|unit_row| self.eligible.all_set(unit_row, units.clone()))
    }
}

/// Candidates in a unit row segment from which its cells are tested in
/// one pass a cell row ([`unit_word`]) rather than unit by unit: the pass
/// tests all 64 (H.264: 128) cells of each row whatever the candidates.
const ROW_PASS_CANDIDATES: u32 = 8;

/// Of the `candidates` of segment `word` of a unit row whose first and last
/// cell rows are `(first, last)` (units of side `1 << unit_shift` cells),
/// those whose every cell passes the stored terms, one bit a unit.
fn stored_eligible(
    (first, last): (&RefinedRow<'_>, &RefinedRow<'_>),
    word: usize,
    mut candidates: u64,
    unit_shift: u8,
) -> u64 {
    let side = 1usize << unit_shift;
    if candidates.count_ones() >= ROW_PASS_CANDIDATES {
        // Many candidates (static background): every cell of the segment
        // in one branch-free pass a cell row.
        let last = if side == 1 {
            u64::MAX
        } else {
            unit_word(last, word, side)
        };
        return candidates & unit_word(first, word, side) & last;
    }
    let mut eligible = 0u64;
    while candidates != 0 {
        let bit = candidates.trailing_zeros() as usize;
        candidates &= candidates - 1;
        let col = (word * WORD_BITS + bit) << unit_shift;
        // H.264: a failed cell of the first row skips the second.
        if first.all(col..col + side) && (side == 1 || last.all(col..col + side)) {
            eligible |= 1 << bit;
        }
    }
    eligible
}

/// The kernel calls measuring the units of `eligible` (one bit a unit of a
/// row segment), as (first unit, units): one span from its first to its
/// last unit where it holds many (static background: one call, a few
/// units measured needlessly), otherwise each run of adjacent units.
fn kernel_spans(eligible: u64) -> impl Iterator<Item = (usize, usize)> {
    let dense = eligible.count_ones() >= ROW_PASS_CANDIDATES;
    let mut units = if dense && eligible != 0 {
        let start = eligible.trailing_zeros();
        let end = WORD_BITS as u32 - eligible.leading_zeros();
        low_bits((end - start) as usize) << start
    } else {
        eligible
    };
    std::iter::from_fn(move || {
        if units == 0 {
            return None;
        }
        let start = units.trailing_zeros() as usize;
        let len = (!(units >> start)).trailing_zeros() as usize;
        units &= !(low_bits(len) << start);
        Some((start, len))
    })
}

/// Measure cells `cells` of cell row `row` of one plane (`source`'s samples
/// against `reference`'s, both in that plane's coordinates): each cell's
/// SAD, largest 4x4 SAD and, where given, reference sum, into the arrays
/// at the cells' indices.
fn measure_cells(
    dsp: &Dsp,
    (source, reference): (&SourcePlane<'_>, &Plane),
    (row, cells): (usize, std::ops::Range<usize>),
    (sads, quad_max, mut ref_sums): (&mut [u16], &mut [u16], Option<&mut [u16]>),
) {
    let y = row * CELL;
    for part in source
        .parts(cells.start * CELL..cells.end * CELL, y..y + CELL)
        .as_slice()
    {
        let width = part.view.width();
        let blocks = part.x / CELL..(part.x + width) / CELL;
        let from = reference
            .region(part.x as isize, y as isize, width, CELL)
            .expect("a candidate's cells lie inside the padded reference");
        dsp.sad_quad_max_8x8_row(
            &part.view,
            &from,
            &mut sads[blocks.clone()],
            &mut quad_max[blocks.clone()],
            ref_sums.as_deref_mut().map(|sums| &mut sums[blocks]),
        );
    }
}

/// Of cell row `cells`, the units of segment `word` (units of `side` cells,
/// 1 or 2) whose cells in that row are all refined, one bit a unit.
fn unit_word(cells: &nc_analysis::RefinedRow<'_>, word: usize, side: usize) -> u64 {
    if side == 1 {
        return cells.word(word);
    }
    debug_assert_eq!(side, 2, "a unit is at most 16x16");
    // A unit's two cells are bits 2k and 2k + 1 of a cell word: both set,
    // then every even bit packed into the word's half.
    let pairs = |cell_word: usize| {
        let bits = cells.word(cell_word);
        pack_even_bits(bits & (bits >> 1))
    };
    pairs(2 * word) | (pairs(2 * word + 1) << (WORD_BITS / 2))
}

/// The even bits of `bits`, packed into the low 32 (the inverse of the
/// bit-interleave spread in [`spread_bits`]).
#[inline]
fn pack_even_bits(bits: u64) -> u64 {
    let mut x = bits & EVEN_BITS;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    (x | (x >> 16)) & u64::from(u32::MAX)
}

/// Bits in a word of [`BitRows`].
const WORD_BITS: usize = u64::BITS as usize;

/// The `n` lowest bits of a word (all where `n` >= 64).
#[inline]
fn low_bits(n: usize) -> u64 {
    if n >= WORD_BITS {
        u64::MAX
    } else {
        (1 << n) - 1
    }
}

/// The bits of word `word` of a row that positions `columns` cover.
#[inline]
fn span_mask(columns: &std::ops::Range<usize>, word: usize) -> u64 {
    let first = word * WORD_BITS;
    low_bits(columns.end - first) & !low_bits(columns.start.saturating_sub(first))
}

/// Every even bit of a word (the bit-interleave spread's last mask).
const EVEN_BITS: u64 = 0x5555_5555_5555_5555;

/// Word `word` of a row of bits each standing for `1 << spread` positions
/// of a finer row (`spread` 0 or 1), at the finer row's positions: 0 past
/// the row's end.
#[inline]
fn spread_bits(coarse: &[u64], word: usize, spread: u8) -> u64 {
    if spread == 0 {
        return coarse.get(word).copied().unwrap_or(0);
    }
    debug_assert_eq!(spread, 1, "a square spreads over at most two units a row");
    let Some(&source) = coarse.get(word / 2) else {
        return 0;
    };
    // The half of the coarse word this fine word covers, each bit doubled
    // (the bit-interleave spread of a 32-bit half).
    let mut x = (source >> ((word % 2) * WORD_BITS / 2)) & u64::from(u32::MAX);
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & EVEN_BITS;
    x | (x << 1)
}

/// A grid of bits, a whole number of words a row, so a row segment of up
/// to 64 positions is one word: a reader rules out a segment with one test
/// and a writer touches a segment with one store.
#[derive(Debug, Default)]
struct BitRows {
    /// The grid's size in positions.
    cols: usize,
    rows: usize,
    /// Words a row.
    words_per_row: usize,
    /// The bits, row by row; position `col` at bit `col % 64` of word
    /// `col / 64`.
    words: Vec<u64>,
}

impl BitRows {
    /// No positions.
    fn clear(&mut self) {
        (self.cols, self.rows, self.words_per_row) = (0, 0, 0);
        self.words.clear();
    }

    /// A `cols` x `rows` grid, every bit clear.
    fn reset(&mut self, cols: usize, rows: usize) {
        (self.cols, self.rows) = (cols, rows);
        self.words_per_row = cols.div_ceil(WORD_BITS);
        self.words.clear();
        self.words.resize(self.words_per_row * rows, 0);
    }

    /// Position (`col`, `row`)'s bit; false outside the grid.
    #[inline]
    fn get(&self, col: usize, row: usize) -> bool {
        col < self.cols
            && row < self.rows
            && self.words[row * self.words_per_row + col / WORD_BITS] >> (col % WORD_BITS) & 1 != 0
    }

    /// Whether every bit of `cols` (inside the grid) of row `row` is set.
    fn all_set(&self, row: usize, cols: std::ops::Range<usize>) -> bool {
        if row >= self.rows || cols.end > self.cols {
            return false;
        }
        let words = &self.words[row * self.words_per_row..(row + 1) * self.words_per_row];
        (cols.start / WORD_BITS..cols.end.div_ceil(WORD_BITS)).all(|word| {
            let span = span_mask(&cols, word);
            words[word] & span == span
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nc_analysis::Grid;
    use nc_analysis::preanalysis::BlockStats;

    #[test]
    fn a_row_pass_tests_each_unit_as_the_unit_by_unit_test_does() {
        let mut rng = nc_common::SplitMix64::new(11);
        // 150 cells wide (three words, the last partial), SADs around the
        // limit, sums dark to bright.
        let (cols, rows) = (150, 2);
        let blocks = (0..cols * rows)
            .map(|_| {
                let sad = rng.below(700) as u16;
                let sum = rng.below(255 * 64) as u16;
                BlockStats::new(sum, 0, rng.chance(95).then_some(sad), true)
            })
            .collect();
        let pre = PreAnalysis::from_blocks(Grid::from_cells(cols, rows, blocks), 1.0);
        let refined = pre
            .residual()
            .refined_cells(pre.residual().refined_limit_at(30.0).without_drift());
        for side in [1, 2] {
            let (first, last) = (refined.row(0), refined.row(side - 1));
            for word in 0..3 {
                let row_pass = unit_word(&first, word, side) & unit_word(&last, word, side);
                for bit in 0..WORD_BITS {
                    let col = (word * WORD_BITS + bit) * side;
                    let one_by_one = first.all(col..col + side) && last.all(col..col + side);
                    assert_eq!(
                        row_pass >> bit & 1 != 0,
                        one_by_one,
                        "side {side}, cell {col}"
                    );
                }
            }
        }
        assert_eq!(pack_even_bits(0b1101_0110), 0b1110);
        assert_eq!(pack_even_bits(1 << 62), 1 << 31);
    }

    #[test]
    fn spread_bits_doubles_each_square_over_its_units() {
        let coarse = [0b101u64 | (1 << 32) | (1 << 63)];
        assert_eq!(spread_bits(&coarse, 0, 0), coarse[0]);
        assert_eq!(spread_bits(&coarse, 0, 1), 0b11_0011);
        assert_eq!(spread_bits(&coarse, 1, 1), 0b11 | (0b11 << 62));
        assert_eq!(spread_bits(&coarse, 2, 1), 0, "past the row's end");
        assert_eq!(low_bits(3), 0b111);
        assert_eq!(low_bits(64), u64::MAX);
        assert_eq!(span_mask(&(62..66), 0), 0b11 << 62);
        assert_eq!(span_mask(&(62..66), 1), 0b11);
    }

    /// The neighbour state as a cell map, as the halo's was built from:
    /// every cell kept (0 pending, 1 copy, 2 coded otherwise).
    fn begin_flat(
        map: &mut StaticEvidence,
        analysis: (Option<&PreAnalysis>, Option<&MotionAnalysis>),
        rule: StaticRule,
    ) {
        let picture = Picture::new(32, 24, 16).unwrap();
        let mut source = SourceFetch::whole(nc_common::Source::from_picture(&picture));
        let samples = CellSamples {
            dsp: &Dsp::new(),
            source: &mut source,
            reference: &picture,
        };
        map.begin((32, 24), analysis, rule, samples);
    }

    #[test]
    fn a_frame_without_a_refined_cell_has_no_static_block() {
        let mut map = StaticEvidence::default();
        let rule = StaticRule::Refined {
            step: 1.0,
            min_log2: 4,
            clean_sad: 0,
        };
        begin_flat(&mut map, (None, None), rule);
        assert!(!map.all_static((2, 2), (1, 1)));
    }

    #[test]
    fn a_coded_picture_taller_than_its_analysis_is_read_on_the_analysed_grid() {
        // 32x16 analysed (4 x 2 cells), coded padded to 32x24 (3 rows): the
        // c8i screen of cf9191594 panicked on such a geometry (360-line
        // clips, coded 368).
        let still = BlockStats::new(64 * 100, 0, Some(0), true);
        let pre = PreAnalysis::from_blocks(Grid::filled(4, 2, still), 1.0);
        let mut map = StaticEvidence::default();
        let rule = StaticRule::Refined {
            step: 20.0,
            min_log2: 3,
            clean_sad: 0,
        };
        begin_flat(&mut map, (Some(&pre), None), rule);
        // No motion field: no zero vectors, so nothing is static.
        assert!(!map.all_static((0, 0), (1, 1)));
        assert!(!map.all_static((0, 2), (1, 1)));
        // The scene rule builds nothing (`decision::is_static` reads the
        // scene): no refined verdict.
        begin_flat(&mut map, (Some(&pre), None), StaticRule::Scene);
        assert!(!map.refined() && !map.all_static((0, 0), (4, 2)));
    }
}
