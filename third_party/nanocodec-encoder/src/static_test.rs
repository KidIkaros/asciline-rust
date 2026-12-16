//! The shared static test's evidence: what a block's zero-vector residual
//! (source less the co-located samples of the reconstruction it predicts
//! from) looks like against the frame quantizer, cheapest first.
//!
//! The test is a hierarchy, as the real-time references decide a skip
//! (`docs/handoff/fast-analysis.md`, "The shared static test"): an energy
//! measure against the quantizer with an accept bound and a reject bound at
//! each level, and a small transform only for the undecided middle. It is
//! not a proof that every coefficient quantises to zero: its bounds are
//! fitted on the J a skip loses against what the full decision codes
//! (`tools/dev/fit_gate.py`, decision `static`).
//!
//! 1. [`ZeroSads::luma`], [`ZeroSads::chroma`]: the block's total SADs.
//! 2. [`ZeroSads::luma_cell`], [`ZeroSads::chroma_cell`]: its worst 8x8
//!    cell's (a chroma cell is the 8x8 chroma block of a 16x16 luma unit).
//! 3. The finer check, H.264's static skip made the shared one:
//!    [`ZeroSads::luma_block`] and [`ZeroSads::chroma_block`], the worst
//!    4x4 block's SADs, with `chroma_cell` as the chroma DC's, against the
//!    codec's bounds ([`crate::CodecBackend::static_sad_limits`]). Beside
//!    it [`LowFrequencies`]: each cell's residual downscaled 2:1 to 4x4 and
//!    Walsh-Hadamard transformed, its DC and lowest frequencies against the
//!    quantizer's dead zone ([`crate::CodecBackend::dead_zones`]).
//!
//! Where the frame was analysed against the picture the block predicts
//! from (`FrameInputs::on_reference`) the luma cells' SADs are the
//! pre-analysis' own
//! (`PreAnalysis::reference_sad`), in hand before any sample is read. They
//! settle most blocks ([`luma_implied`], [`chroma_implied`]): clearly over
//! the bounds, the normal path (exact); clearly under them, a skip
//! ([`GATE_ACCEPT_BOUNDS`]); the finer check only runs for the undecided
//! middle.

use nc_analysis::chroma_cells::ChromaCells;
use nc_common::{Picture, PlaneIndex, PlaneView, PlaneViewMut, Source};
use nc_dsp::{BlockSize, Dsp};

use crate::backend::SkipPlanes;
use crate::mv::Mv;
use crate::partition::Block;

/// Side of the luma units the evidence is gathered over: four 8x8 luma
/// cells and one 8x8 cell of each 4:2:0 chroma plane. A tested block is a
/// whole number of them.
pub const UNIT: usize = 16;
/// Side of a cell.
const CELL: usize = 8;
/// Side of a cell downscaled 2:1: one 4x4 transform.
const TILE: usize = CELL / 2;
/// Entries of a tile.
const TILE_AREA: usize = TILE * TILE;
/// The two lowest frequencies of a 4x4 Walsh-Hadamard transform in raster
/// order: one sign change across, one down.
const LOWEST: [usize; 2] = [1, TILE];

/// Where a block's prediction is read in the reference: displaced from the
/// co-located samples by a whole number of luma samples, even in both
/// directions so the 4:2:0 chroma planes move by whole samples too. The
/// prediction is then a copy in every codec (no interpolation), and the
/// evidence below is measured against exactly what a skip at that vector
/// reconstructs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Displacement {
    /// Luma samples to the right.
    x: isize,
    /// Luma samples down.
    y: isize,
}

impl Displacement {
    /// The co-located samples: the zero vector.
    pub const ZERO: Self = Self { x: 0, y: 0 };

    /// The displacement of vector `mv`, or `None` where its prediction is
    /// not a copy in every plane (a fractional or odd vector).
    #[must_use]
    pub fn of(mv: Mv) -> Option<Self> {
        let whole = |v: i16| (v % COPY_VECTOR_UNITS == 0).then_some(isize::from(v / MV_UNITS));
        Some(Self {
            x: whole(mv.x)?,
            y: whole(mv.y)?,
        })
    }

    /// Whether this is the zero vector.
    #[must_use]
    pub fn is_zero(self) -> bool {
        self == Self::ZERO
    }

    /// The top-left corner of `block`'s prediction in a plane subsampled
    /// by `shift`.
    pub(crate) fn corner(self, block: &Block, shift: usize) -> (isize, isize) {
        self.corner_of((block.x, block.y), shift)
    }

    /// As [`Self::corner`] for the block at luma `(x, y)`.
    fn corner_of(self, (x, y): (usize, usize), shift: usize) -> (isize, isize) {
        (
            (x as isize + self.x) >> shift,
            (y as isize + self.y) >> shift,
        )
    }
}

/// Vector units (quarter luma samples) of one luma sample, and of the two
/// luma samples a vector must be a multiple of to move chroma by whole
/// samples.
const MV_UNITS: i16 = crate::mv::MV_UNITS_PER_SAMPLE as i16;
const COPY_VECTOR_UNITS: i16 = 2 * MV_UNITS;

/// Levels 1 and 2: zero-vector SADs of a block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZeroSads {
    /// Luma, the whole block.
    pub luma: u32,
    /// The largest of its 8x8 luma cells.
    pub luma_cell: u32,
    /// The largest of its 4x4 luma blocks.
    pub luma_block: u32,
    /// Both chroma planes, the whole block.
    pub chroma: u32,
    /// The largest 8x8 chroma cell of either plane.
    pub chroma_cell: u32,
    /// The largest 4x4 chroma block of either plane.
    pub chroma_block: u32,
}

/// Level 3: the largest magnitudes over a block's cells of the 4x4
/// Walsh-Hadamard transform of each cell's residual downscaled 2:1. In
/// sums over the 16 downscaled samples: a quarter of the 8x8 cell's own
/// sum, so twice an orthonormal 8x8 transform's coefficient.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LowFrequencies {
    /// Luma DC.
    pub luma_dc: u32,
    /// Luma, the two lowest frequencies after DC.
    pub luma_low: u32,
    /// Luma, every frequency but DC.
    pub luma_ac: u32,
    /// Chroma DC, either plane.
    pub chroma_dc: u32,
    /// Chroma, the two lowest frequencies after DC.
    pub chroma_low: u32,
    /// Chroma, every frequency but DC.
    pub chroma_ac: u32,
}

/// Samples of a 4x4 block's side and of a chroma cell's: an orthonormal
/// transform's DC is the block's sum over its side.
const DC_GAIN_4X4: f32 = 4.0;
/// As [`DC_GAIN_4X4`] for an 8x8 cell.
const DC_GAIN_8X8: f32 = 8.0;

/// The finer bounds `[luma 4x4, chroma 4x4, chroma DC]`
/// ([`crate::CodecBackend::static_sad_limits`]) of a codec with dead zones
/// `[luma, chroma]`: the SAD bounds a block's sum, so a block's DC is
/// inside the dead zone while its SAD is within the dead zone times the
/// block's side (H.264's bounds are the same idea in its integer
/// transform's units).
#[must_use]
pub fn sad_limits([luma, chroma]: [f32; 2]) -> [u32; 3] {
    [
        (DC_GAIN_4X4 * luma) as u32,
        (DC_GAIN_4X4 * chroma) as u32,
        (DC_GAIN_8X8 * chroma) as u32,
    ]
}

/// A codec's bounds at the preset's scales `[luma, chroma]`
/// (`decision.static_skip`, times `decision.static_skip_chroma_scale` for
/// chroma).
#[must_use]
pub fn scaled([luma, block, dc]: [u32; 3], [luma_scale, chroma_scale]: [f32; 2]) -> [u32; 3] {
    let scale = |bound: u32, by: f32| (bound as f32 * by) as u32;
    [
        scale(luma, luma_scale),
        scale(block, chroma_scale),
        scale(dc, chroma_scale),
    ]
}

/// Every 8x8 luma quadrant of a unit within its bound
/// (`nc_dsp::MacroblockSad::luma_quadrants`).
const ALL_QUADRANTS: u8 = 0b1111;

/// The shared static test's finer check, H.264's static skip test for
/// every codec: whether each [`UNIT`] of `block` (which [`covers`] holds
/// for) has every 4x4 luma SAD, every 4x4 chroma SAD and each 8x8 chroma
/// SAD of its zero-vector residual within `limits`
/// ([`crate::CodecBackend::static_sad_limits`]). `None` where the pictures
/// do not hold the whole block.
#[must_use]
#[inline]
pub fn within_limits(
    dsp: &Dsp,
    block: &Block,
    source: &Source<'_>,
    reference: &Picture,
    at: Displacement,
    limits: [u32; 3],
) -> Option<bool> {
    let [luma, u, v] = block_views(block, source, reference, at)?;
    // One unit (an H.264 macroblock): one fused kernel on the block's views.
    // (A luma SAD of the unit in front of it, rejecting over sixteen 4x4
    // bounds, was measured and removed: failing units are rarely that far
    // over, so it cost H.264 veryfast +1.0 % of a base frame and +2.6 % of
    // a disposable one, streams identical, callgrind.)
    if block.width() == UNIT && block.height() == UNIT {
        let sad = dsp.macroblock_sad((&luma.0, &luma.1), [(&u.0, &u.1), (&v.0, &v.1)], limits);
        return Some(sad.luma_quadrants == ALL_QUADRANTS && sad.chroma == [true; 2]);
    }
    // A larger block: one kernel call per row of cells, not one per unit
    // with its sub-views (the same 4x4 SADs against the same bounds; a
    // 64x64 block is 16 calls for 96 cells). Luma first: a moving block
    // fails in its first rows, before chroma is read.
    let [luma_limit, chroma_limit, dc_limit] = limits;
    Some(
        rows_within(dsp, &luma, luma_limit, None)
            && rows_within(dsp, &u, chroma_limit, Some(dc_limit))
            && rows_within(dsp, &v, chroma_limit, Some(dc_limit)),
    )
}

/// The luma SAD of `block` against its prediction at displacement `at`
/// in `prediction`; `None` where the pictures do not hold the block or it
/// is larger than a SAD kernel's block.
#[must_use]
pub fn luma_sad(
    dsp: &Dsp,
    block: &Block,
    source: &Source<'_>,
    prediction: &Picture,
    at: Displacement,
) -> Option<u32> {
    let (src, from) = plane_pair(PlaneIndex::Y, block, source, prediction, at)?;
    let size = BlockSize::new(block.width(), block.height())?;
    Some(dsp.sad(size, &src, &from))
}

/// The band of the skip test: the SAD bounds (`[luma 4x4, chroma 4x4,
/// chroma DC]`) past which a cell rejects its block unread
/// ([`cell_rejects`]), and the `[luma, chroma]` dead zones the residual's
/// low frequencies are held to ([`frequencies_within`]).
pub type Band = ([u32; 3], [f32; 2]);

/// The SAD form of the test on one set of planes of `block`, against a
/// prediction already written at the block's own position in `prediction`
/// (a codec's inter prediction of a candidate that is not a whole-sample
/// copy, [`crate::CodecBackend::predict_at`]): every 4x4 SAD of the planes
/// (and each chroma cell's SAD) within `limits`. A set of planes at a
/// time, so that chroma is predicted only where luma passes. `None` where
/// the pictures do not hold the block.
#[must_use]
pub fn planes_within(
    dsp: &Dsp,
    block: &Block,
    source: &Source<'_>,
    prediction: &Picture,
    planes: SkipPlanes,
    [luma_limit, block_limit, dc_limit]: [u32; 3],
) -> Option<bool> {
    for &plane in planes.planes() {
        let pair = plane_pair(plane, block, source, prediction, Displacement::ZERO)?;
        let passes = if plane == PlaneIndex::Y {
            rows_within(dsp, &pair, luma_limit, None)
        } else {
            rows_within(dsp, &pair, block_limit, Some(dc_limit))
        };
        if !passes {
            return Some(false);
        }
    }
    Some(true)
}

/// The 8x8 cells in a row of the widest block the test is offered: a
/// 128-sample superblock's luma.
const MAX_ROW_CELLS: usize = 16;

/// Whether every 4x4 block of the plane `pair` (whole 8x8 cells) has its
/// SAD within `block_limit` and, with `cell_limit` (chroma: the DC bound),
/// every 8x8 cell its SAD within that. Stops at the first row of cells
/// that fails.
fn rows_within(
    dsp: &Dsp,
    (src, from): &PlanePair<'_>,
    block_limit: u32,
    cell_limit: Option<u32>,
) -> bool {
    let width = src.width();
    let mut quads = [[0u16; 4]; MAX_ROW_CELLS];
    let Some(quads) = quads.get_mut(..width / CELL) else {
        return false;
    };
    (0..src.height()).step_by(CELL).all(|y| {
        let (Some(src), Some(from)) = (
            src.sub_view(0, y, width, CELL),
            from.sub_view(0, y, width, CELL),
        ) else {
            return false;
        };
        dsp.sad_quads_8x8_row(&src, &from, quads);
        // Branch-free folds the compiler vectorises, one compare per row:
        // a short-circuiting test per 4x4 block cost as much as the kernel
        // (callgrind, AV1 veryfast: 0.31 M of the test's 0.92 M a frame).
        let worst_block = quads
            .as_flattened()
            .iter()
            .fold(0u16, |worst, &sad| worst.max(sad));
        // A cell's SAD is at most 64 * 255: it fits 16 bits.
        let worst_cell = cell_limit.map(|_| {
            quads.iter().fold(0u16, |worst, cell| {
                worst.max(cell[0] + cell[1] + cell[2] + cell[3])
            })
        });
        u32::from(worst_block) <= block_limit
            && worst_cell
                .zip(cell_limit)
                .is_none_or(|(cell, limit)| u32::from(cell) <= limit)
    })
}

/// 4x4 blocks of an 8x8 cell.
const BLOCKS_PER_CELL: u32 = 4;

/// 4x4 bounds within which an 8x8 cell's SAD passes without its 4x4 blocks
/// being read (the accept gate).
///
/// Speed heuristic. What it skips: the 4x4 test of a cell whose SAD is
/// within two 4x4 bounds (one bound would be exact: every 4x4 block is then
/// within it; four is the most the test can pass). Why it is safe: such a
/// cell fails the 4x4 test only when over half its SAD sits in one 4x4
/// block, and replayed offline on all six codecs (`tools/dev/fit_gate.py
/// --decision static --gate 2`, five clips, two rates, base and disposable
/// frames; docs/handoff/fast-analysis.md "The offline proof") it accepts
/// at most 0.6 points more of the offered area and loses at most 0.003
/// points more of the frames' J than the exact gate, while the 4x4 test
/// runs on 2 to 10 times less area. Acts only where pre-analysis measured
/// the reference the block predicts from; measured CPU there:
/// docs/handoff/fast-analysis.md "The accept gate".
const GATE_ACCEPT_BOUNDS: u32 = 2;

/// Whether a luma cell's SAD rejects its block against the 4x4 bound
/// `luma_limit` without its samples being read: over four times the bound
/// some 4x4 block of the cell is over it, exactly.
#[must_use]
pub fn cell_rejects(worst_cell: u32, luma_limit: u32) -> bool {
    worst_cell > BLOCKS_PER_CELL * luma_limit
}

/// Whether a luma cell's SAD passes its block's luma against the 4x4
/// bound `luma_limit` without its samples being read
/// ([`GATE_ACCEPT_BOUNDS`]).
#[must_use]
pub fn cell_accepts(worst_cell: u32, luma_limit: u32) -> bool {
    worst_cell <= GATE_ACCEPT_BOUNDS * luma_limit
}

/// What the worst 8x8 luma cell's SAD says of the finer check's luma half:
/// within [`GATE_ACCEPT_BOUNDS`] 4x4 bounds the block passes
/// (`Some(true)`); over four times the bound some 4x4 block is over it,
/// exactly (`Some(false)`); between them the samples decide (`None`).
#[must_use]
pub fn luma_implied(worst_cell: u32, luma_limit: u32) -> Option<bool> {
    if cell_accepts(worst_cell, luma_limit) {
        Some(true)
    } else if cell_rejects(worst_cell, luma_limit) {
        Some(false)
    } else {
        None
    }
}

/// As [`luma_implied`] for one 8x8 chroma cell's SAD against the 4x4 and
/// DC bounds (`limits[1]`, `limits[2]`): the DC bound is on the cell's own
/// SAD.
#[must_use]
pub fn chroma_implied(cell: u32, [_, block_limit, dc_limit]: [u32; 3]) -> Option<bool> {
    if cell <= (GATE_ACCEPT_BOUNDS * block_limit).min(dc_limit) {
        Some(true)
    } else if cell > dc_limit || cell > BLOCKS_PER_CELL * block_limit {
        Some(false)
    } else {
        None
    }
}

/// As [`chroma_implied`], but accepting a cell unread only where no 4x4 of
/// it can exceed the 4x4 bound (its SAD within one bound, and the DC
/// bound): the same verdict as the samples' 4x4 test wherever it gives one.
/// [`chroma_implied`]'s two bounds let a change concentrated in one 4x4
/// (+32 and -32 in one 4x4 at an AC bound of 32: SAD 64, signed change 0)
/// pass unread where the 4x4 test refuses it (review of the refined fast
/// path, 2026-12-04, finding 1).
#[must_use]
pub fn chroma_settled(cell: u32, [_, block_limit, dc_limit]: [u32; 3]) -> Option<bool> {
    if cell <= block_limit.min(dc_limit) {
        Some(true)
    } else if cell > dc_limit || cell > BLOCKS_PER_CELL * block_limit {
        Some(false)
    } else {
        None
    }
}

/// The finer check's chroma half from the chroma cells' SADs alone, where
/// they settle it ([`chroma_implied`] of every cell of both planes);
/// `None` where a cell's 4x4 blocks must be read, or the pictures do not
/// hold the whole block.
#[must_use]
pub fn chroma_cells_implied(
    dsp: &Dsp,
    block: &Block,
    source: &Source<'_>,
    reference: &Picture,
    at: Displacement,
    limits: [u32; 3],
) -> Option<bool> {
    let cell = BlockSize::new(CELL, CELL).expect("8x8 is a block size");
    for plane in [PlaneIndex::U, PlaneIndex::V] {
        let pair = plane_pair(plane, block, source, reference, at)?;
        for (x, y) in unit_offsets(block) {
            let (src, from) = pair_at(&pair, (x / 2, y / 2), CELL)?;
            if !chroma_implied(dsp.sad(cell, &src, &from), limits)? {
                return Some(false);
            }
        }
    }
    Some(true)
}

/// [`chroma_cells_implied`] from the chroma cells' SADs the analysis
/// measured against the same reference at the zero vector (`stored`, on
/// the whole-unit grid, `nc_analysis::chroma_cells`), each cell judged by
/// `verdict` ([`chroma_implied`]: the same verdict from the same SADs, in
/// the same order; or [`chroma_settled`]), with no sample read. `None`
/// where a unit of the block has none stored (the caller measures them).
#[must_use]
pub fn stored_chroma_cells_implied(
    block: &Block,
    stored: &ChromaCells,
    limits: [u32; 3],
    verdict: fn(u32, [u32; 3]) -> Option<bool>,
) -> Option<Option<bool>> {
    let (col, row) = (block.x / UNIT, block.y / UNIT);
    let (cols, rows) = (block.width() / UNIT, block.height() / UNIT);
    // Every unit holds SADs, or the caller measures them all.
    if !stored.holds(col, row, cols, rows) {
        return None;
    }
    // Plane by plane, units in raster order: `chroma_cells_implied`'s order.
    for plane in 0..2 {
        for r in row..row + rows {
            for &sad in stored.run(plane, col, r, cols) {
                match verdict(u32::from(sad), limits) {
                    Some(true) => {}
                    verdict => return Some(verdict),
                }
            }
        }
    }
    Some(Some(true))
}

/// The finer check's chroma half exactly at the zero vector for one
/// whole unit: every 4x4 within the 4x4 bound and every cell within the DC
/// bound, as the samples' test, from the cells' SADs the analysis stored
/// against the same reference (`stored`) and their largest 4x4 SADs
/// (`maxima`, U and V: `StaticEvidence::chroma_maxima`), with no sample
/// read. `None` where `block` is not one unit or `stored` holds none.
#[must_use]
pub fn stored_chroma_quads_within(
    block: &Block,
    stored: &ChromaCells,
    maxima: [u16; 2],
    [_, block_limit, dc_limit]: [u32; 3],
) -> Option<bool> {
    let (col, row) = (block.x / UNIT, block.y / UNIT);
    if block.width() != UNIT || block.height() != UNIT || !stored.holds(col, row, 1, 1) {
        return None;
    }
    Some((0..2).all(|plane| {
        let sad = stored.run(plane, col, row, 1)[0];
        u32::from(maxima[plane]) <= block_limit && u32::from(sad) <= dc_limit
    }))
}

/// Whether `block` is one the static test covers: whole [`UNIT`]s.
#[must_use]
pub fn covers(block: &Block) -> bool {
    block.width().is_multiple_of(UNIT) && block.height().is_multiple_of(UNIT)
}

/// A plane's source and reference samples under a block.
type PlanePair<'a> = (PlaneView<'a>, PlaneView<'a>);

/// The source and reference samples of every plane under `block` (4:2:0),
/// or `None` where the pictures do not hold them: fetched once a block,
/// its units are sub-views.
#[inline]
fn block_views<'a>(
    block: &Block,
    source: &Source<'a>,
    reference: &'a Picture,
    at: Displacement,
) -> Option<[PlanePair<'a>; 3]> {
    Some([
        plane_pair(PlaneIndex::Y, block, source, reference, at)?,
        plane_pair(PlaneIndex::U, block, source, reference, at)?,
        plane_pair(PlaneIndex::V, block, source, reference, at)?,
    ])
}

/// The source and reference samples of `plane` under `block` (4:2:0).
// Inline hint: three calls per tested block; out of line each cost about
// 85 instructions of argument passing and checks (callgrind, H.264
// veryfast, 2026-12-02).
#[inline(always)]
#[allow(
    clippy::inline_always,
    reason = "three calls per tested block, see the comment above"
)]
fn plane_pair<'a>(
    plane: PlaneIndex,
    block: &Block,
    source: &Source<'a>,
    reference: &'a Picture,
    at: Displacement,
) -> Option<PlanePair<'a>> {
    let shift = usize::from(plane != PlaneIndex::Y);
    let (x, y) = (block.x >> shift, block.y >> shift);
    let (width, height) = (block.width() >> shift, block.height() >> shift);
    let (from_x, from_y) = at.corner(block, shift);
    let from = reference
        .plane(plane)
        .region(from_x, from_y, width, height)?;
    Some((source.plane(plane).region(x, y, width, height)?, from))
}

/// The `side`-square part of `pair` at `(x, y)` within it.
#[inline]
fn pair_at<'a>(pair: &PlanePair<'a>, (x, y): (usize, usize), side: usize) -> Option<PlanePair<'a>> {
    Some((
        pair.0.sub_view(x, y, side, side)?,
        pair.1.sub_view(x, y, side, side)?,
    ))
}

/// The luma offsets of `block`'s units within it.
fn unit_offsets(block: &Block) -> impl Iterator<Item = (usize, usize)> {
    let (width, height) = (block.width(), block.height());
    (0..height)
        .step_by(UNIT)
        .flat_map(move |y| (0..width).step_by(UNIT).map(move |x| (x, y)))
}

/// The top-left luma corners of `block`'s units.
fn units(block: &Block) -> impl Iterator<Item = (usize, usize)> {
    let (x0, y0, width, height) = (block.x, block.y, block.width(), block.height());
    (y0..y0 + height)
        .step_by(UNIT)
        .flat_map(move |y| (x0..x0 + width).step_by(UNIT).map(move |x| (x, y)))
}

/// The source and reference samples of `plane` under the unit at luma
/// `(x, y)` (4:2:0), or `None` where the reference does not hold them.
fn unit_views<'a>(
    plane: PlaneIndex,
    (x, y): (usize, usize),
    source: &Source<'a>,
    reference: &'a Picture,
    at: Displacement,
) -> Option<(PlaneView<'a>, PlaneView<'a>)> {
    let shift = usize::from(plane != PlaneIndex::Y);
    let side = UNIT >> shift;
    let (from_x, from_y) = at.corner_of((x, y), shift);
    let (x, y) = (x >> shift, y >> shift);
    let from = reference.plane(plane).region(from_x, from_y, side, side)?;
    Some((source.plane(plane).region(x, y, side, side)?, from))
}

/// Levels 1 and 2 of `block` (which [`covers`] holds for), measured from
/// the samples; `None` where the pictures do not hold the whole block.
#[must_use]
pub fn zero_sads(
    dsp: &Dsp,
    block: &Block,
    source: &Source<'_>,
    reference: &Picture,
    at: Displacement,
) -> Option<ZeroSads> {
    let cell = BlockSize::new(CELL, CELL).expect("8x8 is a block size");
    let small = BlockSize::new(TILE, TILE).expect("4x4 is a block size");
    let mut sads = ZeroSads::default();
    for unit in units(block) {
        let (src, from) = unit_views(PlaneIndex::Y, unit, source, reference, at)?;
        for quad in dsp.sad_quads_16x16(&src, &from) {
            let sad: u32 = quad.iter().map(|&s| u32::from(s)).sum();
            sads.luma += sad;
            sads.luma_cell = sads.luma_cell.max(sad);
            let worst = quad.iter().copied().max().unwrap_or(0);
            sads.luma_block = sads.luma_block.max(u32::from(worst));
        }
        for plane in [PlaneIndex::U, PlaneIndex::V] {
            let (src, from) = unit_views(plane, unit, source, reference, at)?;
            let sad = dsp.sad(cell, &src, &from);
            sads.chroma += sad;
            sads.chroma_cell = sads.chroma_cell.max(sad);
            for (bx, by) in [(0, 0), (TILE, 0), (0, TILE), (TILE, TILE)] {
                let views = (
                    src.sub_view(bx, by, TILE, TILE)?,
                    from.sub_view(bx, by, TILE, TILE)?,
                );
                let sad = dsp.sad(small, &views.0, &views.1);
                sads.chroma_block = sads.chroma_block.max(sad);
            }
        }
    }
    Some(sads)
}

/// A [`LowFrequencies`] magnitude over an orthonormal 8x8 transform's
/// coefficient: the 4x4 sums of the 2:1 downscaled residual are a quarter
/// of the cell's own, and an orthonormal 8x8 coefficient is the cell's sum
/// over 8.
const LOW_FREQUENCY_GAIN: f32 = 2.0;

/// The band test: whether the DC and every AC frequency of each cell of
/// `block`'s zero-vector residual, downscaled 2:1 (the magnitudes of
/// [`low_frequencies`]), is within its plane's bound (`dead_zones`:
/// `[luma, chroma]`, a multiple of [`crate::CodecBackend::dead_zones`]). `None` where the pictures do not
/// hold the whole block.
#[must_use]
pub fn low_frequencies_within(
    dsp: &Dsp,
    block: &Block,
    source: &Source<'_>,
    reference: &Picture,
    at: Displacement,
    dead_zones: [f32; 2],
) -> Option<bool> {
    let within = |planes| frequencies_within(dsp, block, source, reference, at, planes, dead_zones);
    Some(within(SkipPlanes::Luma)? && within(SkipPlanes::Chroma)?)
}

/// [`low_frequencies_within`] of one set of `planes`, against `prediction`
/// at displacement `at` (the reference at a whole-sample candidate, or a
/// codec's prediction at the block's own position): a strip of cells at a
/// time, ending at the first strip over its bound ([`strips_within`]).
#[must_use]
pub fn frequencies_within(
    dsp: &Dsp,
    block: &Block,
    source: &Source<'_>,
    prediction: &Picture,
    at: Displacement,
    planes: SkipPlanes,
    [luma, chroma]: [f32; 2],
) -> Option<bool> {
    // Magnitudes are whole numbers: within the bound is within its floor.
    let bound = |dead_zone: f32| (LOW_FREQUENCY_GAIN * dead_zone) as u32;
    for &plane in planes.planes() {
        let pair = plane_pair(plane, block, source, prediction, at)?;
        let zone = if plane == PlaneIndex::Y { luma } else { chroma };
        if !strips_within(dsp, &pair, bound(zone)) {
            return Some(false);
        }
    }
    Some(true)
}

/// Whether every cell of the plane `pair` (whole 8x8 cells) has the DC and
/// every AC of the 4x4 Walsh-Hadamard transform of its downscaled residual
/// within `bound`: one kernel call a row of cells
/// (`Dsp::half_hadamard_row_peaks`: both sides downscaled 2:1 as the
/// pyramid's half level, the largest |DC| and |AC| of their difference),
/// ending at the first row over the bound, so a block that fails reads
/// little.
///
/// The half levels are made inside the kernel, from the samples the block
/// predicts from, not kept per picture: the box sums are the transform's
/// 16-bit input, only blocks in the band pay for them, and the level is by
/// construction the half level of the reconstruction the block predicts
/// from, in every temporal structure and at any displacement.
fn strips_within(dsp: &Dsp, (src, from): &PlanePair<'_>, bound: u32) -> bool {
    let width = src.width();
    (0..src.height()).step_by(CELL).all(|y| {
        let (Some(ours), Some(theirs)) = (
            src.sub_view(0, y, width, CELL),
            from.sub_view(0, y, width, CELL),
        ) else {
            return false;
        };
        let peaks = dsp.half_hadamard_row_peaks(&ours, &theirs);
        u32::from(peaks.dc.max(peaks.ac)) <= bound
    })
}

/// Level 3 of `block` (which [`covers`] holds for); `None` where the
/// pictures do not hold the whole block.
#[must_use]
pub fn low_frequencies(
    dsp: &Dsp,
    block: &Block,
    source: &Source<'_>,
    reference: &Picture,
    at: Displacement,
) -> Option<LowFrequencies> {
    let gain = transform_gain(dsp);
    let mut low = LowFrequencies::default();
    for unit in units(block) {
        let (src, from) = unit_views(PlaneIndex::Y, unit, source, reference, at)?;
        for (cx, cy) in [(0, 0), (CELL, 0), (0, CELL), (CELL, CELL)] {
            let views = (
                src.sub_view(cx, cy, CELL, CELL)?,
                from.sub_view(cx, cy, CELL, CELL)?,
            );
            let [dc, lowest, ac] = cell_frequencies(dsp, &views.0, &views.1, gain);
            low.luma_dc = low.luma_dc.max(dc);
            low.luma_low = low.luma_low.max(lowest);
            low.luma_ac = low.luma_ac.max(ac);
        }
        for plane in [PlaneIndex::U, PlaneIndex::V] {
            let (src, from) = unit_views(plane, unit, source, reference, at)?;
            let [dc, lowest, ac] = cell_frequencies(dsp, &src, &from, gain);
            low.chroma_dc = low.chroma_dc.max(dc);
            low.chroma_low = low.chroma_low.max(lowest);
            low.chroma_ac = low.chroma_ac.max(ac);
        }
    }
    Some(low)
}

/// The transform kernel's DC of an all-ones tile: its output is brought to
/// plain sums (a DC of [`TILE_AREA`]) by this.
fn transform_gain(dsp: &Dsp) -> u32 {
    dsp.h264_hadamard_4x4(&[1; TILE_AREA])[0]
        .unsigned_abs()
        .max(1)
}

/// `[DC, lowest two, every AC]`: the largest magnitudes of the transform
/// of one 8x8 cell's downscaled residual, as plain sums.
fn cell_frequencies(dsp: &Dsp, src: &PlaneView<'_>, from: &PlaneView<'_>, gain: u32) -> [u32; 3] {
    let mut tiles = [[0u8; TILE_AREA]; 2];
    for (view, tile) in [src, from].into_iter().zip(&mut tiles) {
        let mut out =
            PlaneViewMut::new(tile, TILE, TILE, TILE).expect("the buffer holds a 4x4 tile");
        dsp.downscale_2x(view, &mut out);
    }
    let residual: [i32; TILE_AREA] =
        std::array::from_fn(|i| i32::from(tiles[0][i]) - i32::from(tiles[1][i]));
    let coefficients = dsp.h264_hadamard_4x4(&residual);
    let sums = |c: i32| c.unsigned_abs() * TILE_AREA as u32 / gain;
    let lowest = LOWEST.iter().map(|&k| sums(coefficients[k])).max();
    let ac = coefficients[1..].iter().map(|&c| sums(c)).max();
    [sums(coefficients[0]), lowest.unwrap_or(0), ac.unwrap_or(0)]
}

/// The squared error of `block` against `reference`'s co-located samples
/// (the error of coding it as a zero-vector copy, or with the
/// reconstruction for `reference`, as coded): every plane, unweighted; `None` where the pictures do not
/// hold the whole block.
#[must_use]
pub fn block_error(
    dsp: &Dsp,
    block: &Block,
    source: &Source<'_>,
    reference: &Picture,
    at: Displacement,
) -> Option<u64> {
    let mut error = 0;
    for plane in PlaneIndex::ALL {
        let shift = usize::from(plane != PlaneIndex::Y);
        let (x, y) = (block.x >> shift, block.y >> shift);
        let (width, height) = (block.width() >> shift, block.height() >> shift);
        let (from_x, from_y) = at.corner(block, shift);
        let from = reference
            .plane(plane)
            .region(from_x, from_y, width, height)?;
        let src = source.plane(plane).region(x, y, width, height)?;
        error += dsp.sse(&src, &from);
    }
    Some(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(value: u8) -> Picture {
        let mut p = Picture::new(64, 64, 0).unwrap();
        for plane in PlaneIndex::ALL {
            p.plane_mut(plane).view_mut().fill(value);
        }
        p
    }

    #[test]
    fn a_level_shift_shows_in_the_sads_and_the_dc_only() {
        let dsp = Dsp::new();
        let (source, reference) = (picture(103), picture(100));
        let block = Block::square(16, 16, 5);
        assert!(covers(&block));
        let source = Source::from(&source);
        let sads = zero_sads(&dsp, &block, &source, &reference, Displacement::ZERO).unwrap();
        // 3 per sample: 32x32 luma, two 16x16 chroma planes, 8x8 cells.
        assert_eq!(
            sads,
            ZeroSads {
                luma: 3 * 1024,
                luma_cell: 3 * 64,
                luma_block: 3 * 16,
                chroma: 3 * 512,
                chroma_cell: 3 * 64,
                chroma_block: 3 * 16,
            }
        );
        let low = low_frequencies(&dsp, &block, &source, &reference, Displacement::ZERO).unwrap();
        // A tile's DC is the sum of its 16 downscaled samples.
        assert_eq!((low.luma_dc, low.chroma_dc), (48, 48));
        assert_eq!((low.luma_ac, low.chroma_ac), (0, 0));
        assert_eq!(
            block_error(&dsp, &block, &source, &reference, Displacement::ZERO),
            Some(9 * (1024 + 512))
        );
    }

    #[test]
    fn the_band_test_passes_a_flat_shift_within_the_dead_zone_and_fails_an_edge() {
        let dsp = Dsp::new();
        let reference = picture(100);
        let block = Block::square(0, 0, 5);
        // A level shift of 1: every cell's DC is 16 (the 4x4 sum), its AC 0.
        let shifted = picture(101);
        let source = Source::from(&shifted);
        let within = |dead_zone| {
            low_frequencies_within(
                &dsp,
                &block,
                &source,
                &reference,
                Displacement::ZERO,
                [dead_zone; 2],
            )
        };
        assert_eq!(within(8.0), Some(true));
        assert_eq!(within(7.9), Some(false));
        // One cell with a vertical edge of 8 levels: an AC of 64 (8 on eight
        // of the sixteen downscaled samples, against the other eight).
        let mut edged = picture(100);
        for y in 0..8 {
            for sample in &mut edged.plane_mut(PlaneIndex::Y).view_mut().row_mut(y)[..4] {
                *sample += 8;
            }
        }
        let source = Source::from(&edged);
        let ac = low_frequencies(&dsp, &block, &source, &reference, Displacement::ZERO).unwrap();
        assert_eq!((ac.luma_dc, ac.luma_ac), (64, 64));
        assert_eq!(
            low_frequencies_within(
                &dsp,
                &block,
                &source,
                &reference,
                Displacement::ZERO,
                [31.9; 2]
            ),
            Some(false)
        );
        assert_eq!(
            low_frequencies_within(
                &dsp,
                &block,
                &source,
                &reference,
                Displacement::ZERO,
                [32.0; 2]
            ),
            Some(true)
        );
    }

    #[test]
    fn the_band_test_agrees_with_the_labels_low_frequencies() {
        let dsp = Dsp::new();
        let reference = picture(100);
        // Blocks of one unit (H.264: a one-tile chroma strip) and of four.
        for block in [Block::square(16, 32, 4), Block::square(0, 0, 6)] {
            for seed in 0..200usize {
                let mut source = picture(100);
                for plane in PlaneIndex::ALL {
                    let mut view = source.plane_mut(plane).view_mut();
                    for y in 0..view.height() {
                        for (x, sample) in view.row_mut(y).iter_mut().enumerate() {
                            let noise = (x * 31 + y * 17 + seed * 101 + x * y * 7) % (2 + seed % 9);
                            *sample += noise as u8 + u8::from(x / 8 == seed % 8) * (seed % 5) as u8;
                        }
                    }
                }
                let source = Source::from(&source);
                let low =
                    low_frequencies(&dsp, &block, &source, &reference, Displacement::ZERO).unwrap();
                for dead_zone in [1.0f32, 2.5, 4.0, 8.0, 16.0] {
                    let bound = LOW_FREQUENCY_GAIN * dead_zone;
                    let within = |magnitude: u32| magnitude as f32 <= bound;
                    let slow = within(low.luma_dc.max(low.luma_ac))
                        && within(low.chroma_dc.max(low.chroma_ac));
                    assert_eq!(
                        low_frequencies_within(
                            &dsp,
                            &block,
                            &source,
                            &reference,
                            Displacement::ZERO,
                            [dead_zone; 2]
                        ),
                        Some(slow),
                        "{block:?} seed {seed} dead zone {dead_zone}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_large_block_passes_exactly_when_each_of_its_units_does() {
        let dsp = Dsp::new();
        let reference = picture(100);
        let block = Block::square(0, 0, 6);
        let limits = [12, 6, 20];
        // One changed sample at a time, in each plane, at several strengths:
        // the row form must find it wherever the per-unit form does.
        for plane in PlaneIndex::ALL {
            for (x, y, strength) in [
                (0, 0, 5),
                (17, 9, 7),
                (31, 31, 13),
                (5, 30, 21),
                (20, 3, 40),
            ] {
                let mut source = picture(100);
                source.plane_mut(plane).view_mut().row_mut(y)[x] += strength;
                let source = Source::from(&source);
                let by_unit = units(&block).all(|(x, y)| {
                    let unit = Block::square(x, y, 4);
                    within_limits(&dsp, &unit, &source, &reference, Displacement::ZERO, limits)
                        == Some(true)
                });
                assert_eq!(
                    within_limits(
                        &dsp,
                        &block,
                        &source,
                        &reference,
                        Displacement::ZERO,
                        limits
                    ),
                    Some(by_unit),
                    "{plane:?} ({x}, {y}) +{strength}"
                );
            }
        }
    }

    #[test]
    fn the_cell_gates_agree_with_the_finer_check_wherever_they_answer() {
        let dsp = Dsp::new();
        let reference = picture(100);
        let block = Block::square(16, 16, 4);
        // A few shapes of change, each at several strengths.
        for pattern in 0..4usize {
            for strength in 0..40u8 {
                let mut source = picture(100);
                for plane in PlaneIndex::ALL {
                    let mut view = source.plane_mut(plane).view_mut();
                    for y in 0..view.height() {
                        for (x, sample) in view.row_mut(y).iter_mut().enumerate() {
                            let on = match pattern {
                                0 => true,
                                1 => (x + y) % 2 == 0,
                                2 => x % 8 < 2 && y % 8 < 2,
                                _ => plane != PlaneIndex::Y,
                            };
                            if on {
                                *sample += strength;
                            }
                        }
                    }
                }
                let source = Source::from(&source);
                let limits = [40, 30, 90];
                let sads =
                    zero_sads(&dsp, &block, &source, &reference, Displacement::ZERO).unwrap();
                let full = within_limits(
                    &dsp,
                    &block,
                    &source,
                    &reference,
                    Displacement::ZERO,
                    limits,
                )
                .unwrap();
                let luma = luma_implied(sads.luma_cell, limits[0]);
                let chroma = chroma_cells_implied(
                    &dsp,
                    &block,
                    &source,
                    &reference,
                    Displacement::ZERO,
                    limits,
                );
                // The analysis' stored cells give the same chroma verdict.
                let cell = BlockSize::new(CELL, CELL).unwrap();
                let stored_sad = |plane| {
                    let (src, from) =
                        plane_pair(plane, &block, &source, &reference, Displacement::ZERO).unwrap();
                    u16::try_from(dsp.sad(cell, &src, &from)).unwrap()
                };
                let stored = [stored_sad(PlaneIndex::U), stored_sad(PlaneIndex::V)];
                // The block's unit row measured up to and including it.
                let mut grid = ChromaCells::new(4, 4);
                let [mut u, mut v] = [[0u16; 4]; 2];
                let unit = block.x / UNIT;
                (u[unit], v[unit]) = (stored[0], stored[1]);
                grid.set_row(block.y / UNIT, [&u[..=unit], &v[..=unit]]);
                let from_stored =
                    stored_chroma_cells_implied(&block, &grid, limits, chroma_implied);
                assert_eq!(
                    from_stored,
                    Some(chroma),
                    "pattern {pattern} strength {strength}"
                );
                if luma == Some(false) || chroma == Some(false) {
                    assert!(!full, "pattern {pattern} strength {strength}");
                }
                // The accept gate passes only cells within its bounds, and
                // within one bound it agrees with the finer check.
                if luma == Some(true) {
                    assert!(sads.luma_cell <= GATE_ACCEPT_BOUNDS * limits[0]);
                }
                if sads.luma_cell <= limits[0] && sads.chroma_cell <= limits[1] {
                    assert_eq!((luma, chroma), (Some(true), Some(true)));
                    assert!(full, "pattern {pattern} strength {strength}");
                }
            }
        }
    }

    /// A deterministic generator for the trials below: uniform in
    /// `0..range`.
    struct Trials(u64);
    impl Trials {
        fn next(&mut self, range: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) % u64::from(range)) as u32
        }

        /// A textured reference and a source of it with noise of random
        /// strength and a sign-cancelling pair of random amplitude at the
        /// ends of one 4x4's row (in a luma 4x4 and the first chroma 4x4
        /// of the macroblock at (16, 16)): a change concentrated in one 4x4
        /// (review, 2026-12-04, finding 1).
        fn pair(&mut self) -> (Picture, Picture) {
            let mut reference = picture(0);
            for plane in PlaneIndex::ALL {
                let mut view = reference.plane_mut(plane).view_mut();
                for y in 0..view.height() {
                    for sample in view.row_mut(y) {
                        *sample = 64 + self.next(128) as u8;
                    }
                }
            }
            let mut source = reference.clone();
            let strength = self.next(12);
            let pair = self.next(80) as i32 / 2;
            for plane in PlaneIndex::ALL {
                let mut view = source.plane_mut(plane).view_mut();
                for y in 0..view.height() {
                    for sample in view.row_mut(y) {
                        let noise = self.next(2 * strength + 1) as i32 - strength as i32;
                        *sample = (i32::from(*sample) + noise) as u8;
                    }
                }
                let (x, y) = if plane == PlaneIndex::Y {
                    (20, 21)
                } else {
                    (8, 9)
                };
                let row = view.row_mut(y);
                row[x] = (i32::from(row[x]) + pair).min(255) as u8;
                row[x + 3] = (i32::from(row[x + 3]) - pair).max(0) as u8;
            }
            (source, reference)
        }
    }

    /// The refined fast path's luma verdict with no sample read is the
    /// sample test's own: every 4x4 SAD within the bound exactly where each
    /// cell's largest 4x4 SAD (`Dsp::sad_quad_max_8x8_row`, what
    /// pre-analysis stores) is, at that largest SAD and one below it.
    #[test]
    fn the_stored_luma_verdict_is_the_sample_tests_own() {
        let dsp = Dsp::new();
        let block = Block::square(16, 16, 4);
        let mut trials = Trials(0x9e37_79b9_7f4a_7c15);
        for trial in 0..2000 {
            let (source, reference) = trials.pair();
            let (src, from) = (
                source.plane(PlaneIndex::Y).view(),
                reference.plane(PlaneIndex::Y).view(),
            );
            let mut worst = 0;
            for row in 0..2 {
                let cells = [src, from].map(|view| view.sub_view(16, 16 + 8 * row, 16, 8).unwrap());
                let (mut sads, mut maxima) = ([0u16; 2], [0u16; 2]);
                dsp.sad_quad_max_8x8_row(&cells[0], &cells[1], &mut sads, &mut maxima, None);
                worst = worst.max(u32::from(maxima.into_iter().max().unwrap_or(0)));
            }
            let source = Source::from(&source);
            for hot in [worst.saturating_sub(1), worst] {
                let bounds = [hot, u32::MAX, u32::MAX];
                let samples = within_limits(
                    &dsp,
                    &block,
                    &source,
                    &reference,
                    Displacement::ZERO,
                    bounds,
                );
                assert_eq!(samples, Some(worst <= hot), "trial {trial} luma at {hot}");
            }
        }
    }

    /// The refined fast path's chroma verdicts with no sample read are the
    /// sample test's own: from the stored cells with their largest 4x4 SADs
    /// always ([`stored_chroma_quads_within`]), from the cell SADs alone
    /// ([`chroma_settled`]) wherever they give one.
    #[test]
    fn the_stored_chroma_verdicts_are_the_sample_tests_own() {
        let dsp = Dsp::new();
        let block = Block::square(16, 16, 4);
        let mut trials = Trials(0x2545_f491_4f6c_dd1d);
        for trial in 0..2000 {
            let (source, reference) = trials.pair();
            let source = Source::from(&source);
            let limits = [u32::MAX, 16 + trials.next(40), 60 + trials.next(200)];
            let full = within_limits(
                &dsp,
                &block,
                &source,
                &reference,
                Displacement::ZERO,
                limits,
            )
            .unwrap();
            // Each plane's cell: its SAD and its largest 4x4 SAD.
            let measure = |plane| {
                let (src, from) =
                    plane_pair(plane, &block, &source, &reference, Displacement::ZERO).unwrap();
                let (mut sad, mut max) = ([0u16], [0u16]);
                dsp.sad_quad_max_8x8_row(&src, &from, &mut sad, &mut max, None);
                (sad[0], max[0])
            };
            let [(u_sad, u_max), (v_sad, v_max)] = [PlaneIndex::U, PlaneIndex::V].map(measure);
            let settled = [u_sad, v_sad].map(|sad| chroma_settled(u32::from(sad), limits));
            if settled.iter().all(|verdict| *verdict == Some(true)) {
                assert!(full, "trial {trial}: chroma settled within, samples refuse");
            }
            if settled.contains(&Some(false)) {
                assert!(!full, "trial {trial}: chroma settled over, samples pass");
            }
            // The block is unit (1, 1) of a 4x4 grid.
            let mut grid = ChromaCells::new(4, 4);
            grid.set_row(1, [&[0, u_sad], &[0, v_sad]]);
            assert_eq!(
                stored_chroma_quads_within(&block, &grid, [u_max, v_max], limits),
                Some(full),
                "trial {trial}: stored chroma maxima"
            );
        }
    }

    #[test]
    fn a_block_outside_the_pictures_or_off_the_unit_grid_is_not_tested() {
        let dsp = Dsp::new();
        let (source, reference) = (picture(1), picture(1));
        let outside = Block::square(64, 0, 4);
        assert!(
            zero_sads(
                &dsp,
                &outside,
                &Source::from(&source),
                &reference,
                Displacement::ZERO
            )
            .is_none()
        );
        assert!(!covers(&Block::square(0, 0, 3)));
    }
}
