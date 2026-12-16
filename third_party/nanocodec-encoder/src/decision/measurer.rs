//! The luma measurer: residual variance and SSE of candidate predictions
//! (whole-sample copies and bilinear sub-sample positions) against the source,
//! with the block-shape helpers and windows it measures over.

use super::MeasureScratch;
use crate::backend::CodecBackend;
use crate::labels::IntraTrialLabel;
use crate::mv::{MV_UNITS_PER_SAMPLE, Mv};
use crate::params::DecisionParams;
use crate::partition::Block;
use crate::psy::ac_energy;
use crate::refresh::RefreshWindow;
use nc_analysis::preanalysis::PreAnalysis;
use nc_common::{Picture, Plane, PlaneIndex, PlaneView, PlaneViewMut, Source};
use nc_dsp::{BlockSize, Dsp, Filter, SUBPEL_VARIANCE_POSITIONS, Variance, WindowVariance};
use std::cell::Cell;

/// `n · variance` of residual statistics over `block`: the sum of squared
/// residuals minus the squared residual sum over the area.
pub(crate) fn n_variance<B: CodecBackend>(stats: Variance, block: &Block) -> u64 {
    let log2_width = u32::from(block.log2_width);
    let log2_height = if B::RECTANGULAR_LEAVES.provided() {
        u32::from(block.log2_height)
    } else {
        log2_width
    };
    u64::from(stats.n_variance_pow2(log2_width + log2_height))
}

/// Width and height of leaf `block` of backend `B`: for square-only
/// backends ([`CodecBackend::RECTANGULAR_LEAVES`] false) the side twice, so
/// the compiler sees one value (the square path's cost).
#[inline]
pub(crate) fn leaf_extent<B: CodecBackend>(block: &Block) -> (usize, usize) {
    if B::RECTANGULAR_LEAVES.provided() {
        (block.width(), block.height())
    } else {
        let side = block.width();
        (side, side)
    }
}

/// Whether leaf `block` of backend `B` is square: always for square-only
/// backends, without comparing the sides ([`leaf_extent`]).
#[inline]
pub(crate) fn is_square_leaf<B: CodecBackend>(block: &Block) -> bool {
    !B::RECTANGULAR_LEAVES.provided() || block.is_square()
}

/// log2 of the shorter side of leaf `block` of backend `B`
/// ([`leaf_extent`]).
#[inline]
pub(crate) fn leaf_log2_min_side<B: CodecBackend>(block: &Block) -> u8 {
    if B::RECTANGULAR_LEAVES.provided() {
        block.log2_min_side()
    } else {
        block.log2_width
    }
}

/// Area of leaf `block` of backend `B` in luma samples ([`leaf_extent`]).
#[inline]
pub(crate) fn leaf_area<B: CodecBackend>(block: &Block) -> usize {
    let (width, height) = leaf_extent::<B>(block);
    width * height
}

/// Residual statistics of one block at many vectors, with the source view
/// and kernel size set up once: the sum and sum of squares of the luma
/// residual of the block predicted from the reference at a vector;
/// [`n_variance`] of them is the mean-removed distortion mode decision
/// ranks by. Sub-sample positions use libaom's bilinear sub-pixel variance
/// (SVT's `svf`). Reference samples outside the picture repeat its edge:
/// reconstructions carry extended borders, and vectors that reach past them
/// use a clamped copy of the reference window.
///
/// Not generic over the backend (only [`Measurer::new`] is): its methods
/// stay shared, out-of-line functions, as before rectangular leaves. Generic,
/// every method inlined into its single caller per backend and H.264 Fast
/// cost +0.5-0.8% Jetson cycles.
pub(crate) struct Measurer<'a> {
    pub(super) dsp: &'a Dsp,
    src: PlaneView<'a>,
    plane: &'a Plane,
    /// The whole reference plane, borders included, and the block's
    /// top-left in its coordinates: positions are offsets into this one
    /// view, so a measurement needs no window construction.
    padded: PlaneView<'a>,
    origin: (isize, isize),
    /// The block's variance against windows of `padded`.
    windows: WindowVariance<'a>,
    block: Block,
    pub(super) size: BlockSize,
    /// Intra refresh: vectors this window forbids measure as
    /// [`FORBIDDEN_STATS`], so no ranking ever picks them.
    refresh: Option<&'a RefreshWindow>,
    /// The decision's shared scratch: the buffer exact predictions reuse
    /// (a local one is used without it) and the search position count.
    scratch: Option<&'a MeasureScratch>,
    /// Exact predictions also report their AC energy ([`crate::psy`]),
    /// measured in the residual variance pass.
    energy: bool,
    /// `decision.distortion_row_step` 2: whole-sample and exact
    /// distortions are measured on the even rows only, at this half-height
    /// size (`None`: every row).
    even_rows: Option<BlockSize>,
    /// The source block's AC energy once known ([`Self::source_energy`]):
    /// both the psy term and the intra gate need it.
    source_energy: Cell<Option<u64>>,
    /// Pre-analysis whose 8x8 moments give that energy without a variance
    /// pass, where they cover the block.
    source_moments: Option<&'a PreAnalysis>,
}

/// Smallest quadrant side [`Measurer::measure_quadrants`] splits a block
/// into: below it four kernel calls cost more than the reuse saves.
const MIN_QUADRANT_SIDE: usize = 16;

/// Statistics of a vector intra refresh forbids: a larger distortion than
/// any real block has (`4096 * 255^2 < u32::MAX`), while the zero vector,
/// always allowed for clean blocks, keeps every ranking finite.
pub(super) const FORBIDDEN_STATS: Variance = Variance {
    sse: u32::MAX,
    sum: 0,
};

/// How a [`Measurer`] measures beyond its block. The default: no refresh
/// window, no shared scratch, no prediction energy, every row.
///
/// One value given to [`Measurer::with_setup`], so the measurer is built in
/// place: a chain of by-value builder steps copied the whole measurer (272
/// bytes) once per leaf decision, +0.26 % instructions at H.264 veryfast.
#[derive(Clone, Copy, Default)]
pub(crate) struct MeasureSetup<'a> {
    /// Intra refresh: the vectors this window forbids measure as
    /// [`FORBIDDEN_STATS`].
    pub(crate) refresh: Option<&'a RefreshWindow>,
    /// Predict exact candidates into this scratch's buffer instead of a
    /// fresh one, and count the positions measured in it
    /// ([`DecisionScratch::search_positions`]).
    pub(crate) scratch: Option<&'a MeasureScratch>,
    /// Exact predictions also measure their AC energy.
    pub(crate) energy: bool,
    /// Whole-sample and exact distortions on every `row_step`th row only
    /// (1 or 2; blocks below 8x8 keep every row).
    pub(crate) row_step: f32,
    /// Take the source block's AC energy from these 8x8 moments, which must
    /// describe exactly the source samples the block covers.
    pub(crate) source_moments: Option<&'a PreAnalysis>,
}

impl<'a> MeasureSetup<'a> {
    /// The decision parameters' setup: prediction energy where the psy term
    /// is on, their row step, `refresh` and `source_moments`.
    pub(crate) fn of(
        params: &DecisionParams,
        refresh: Option<&'a RefreshWindow>,
        source_moments: Option<&'a PreAnalysis>,
    ) -> Self {
        Self {
            refresh,
            scratch: None,
            energy: params.psy_strength > 0.0,
            row_step: params.distortion_row_step,
            source_moments,
        }
    }
}

impl<'a> Measurer<'a> {
    /// The measurer of leaf `block` of backend `B` ([`leaf_extent`]), set up
    /// by default.
    pub(crate) fn new<B: CodecBackend>(
        dsp: &'a Dsp,
        source: &'a Source<'a>,
        reference: &'a Picture,
        block: &Block,
    ) -> Self {
        Self::with_setup::<B>(dsp, source, reference, block, MeasureSetup::default())
    }

    /// The measurer of leaf `block` of backend `B` ([`leaf_extent`]) with
    /// `setup`.
    #[inline]
    pub(crate) fn with_setup<B: CodecBackend>(
        dsp: &'a Dsp,
        source: &'a Source<'a>,
        reference: &'a Picture,
        block: &Block,
        setup: MeasureSetup<'a>,
    ) -> Self {
        let (w, h) = leaf_extent::<B>(block);
        let plane = reference.plane(PlaneIndex::Y);
        let src = source.plane(PlaneIndex::Y).block(block.x, block.y, w, h);
        let padded = plane.padded_view();
        let size = BlockSize::new(w, h).expect("engine blocks are kernel sizes");
        Self {
            dsp,
            windows: dsp.window_variance(size, &padded, &src),
            src,
            plane,
            padded,
            origin: (
                (block.x + plane.border_x()) as isize,
                (block.y + plane.border_y()) as isize,
            ),
            block: *block,
            size,
            refresh: setup.refresh,
            scratch: setup.scratch,
            energy: setup.energy,
            even_rows: (setup.row_step >= 1.5)
                .then(|| BlockSize::new(block.width(), block.height() / 2))
                .flatten(),
            source_energy: Cell::new(None),
            source_moments: setup.source_moments,
        }
    }

    /// The block's width and height.
    #[inline]
    pub(super) fn extent(&self) -> (usize, usize) {
        (self.block.width(), self.block.height())
    }

    /// Residual statistics of `pred` against the source: over every row,
    /// or over the even rows scaled to the whole block.
    pub(super) fn residual_stats(&self, pred: &PlaneView<'_>) -> Variance {
        match self.even_rows {
            None => self.dsp.variance(self.size, &self.src, pred),
            Some(half) => {
                let stats = self
                    .dsp
                    .variance(half, &even_rows(&self.src), &even_rows(pred));
                Variance {
                    sse: stats.sse * 2,
                    sum: stats.sum * 2,
                }
            }
        }
    }

    /// Note `count` block predictions measured, where they are counted.
    #[inline]
    fn count_positions(&self, count: u64) {
        if let Some(scratch) = self.scratch {
            scratch.count_positions(count);
        }
    }

    /// Whether intra refresh allows predicting the block from `mv`.
    #[inline]
    pub(crate) fn allows(&self, mv: Mv) -> bool {
        self.refresh.is_none_or(|w| w.allows(&self.block, mv))
    }

    /// Predict the block at `mv` into compound `i16` precision (`AV1 §7.11.3.4`).
    pub(super) fn predict_compound_into(&self, filter: Filter, mv: Mv, dst: &mut [i16]) {
        let (dx, dy) = mv.full_pel();
        let per_unit = filter.positions() as i32 / MV_UNITS_PER_SAMPLE;
        let (phase_x, phase_y) = mv.fraction();
        let (fx, fy) = ((phase_x * per_unit) as usize, (phase_y * per_unit) as usize);
        let before = filter.before() as isize;
        let extra = filter.taps() - 1;
        let (w, h) = self.extent();
        let (span_w, span_h) = (w + extra, h + extra);
        let (x0, y0) = (
            self.block.x as isize + dx as isize - before,
            self.block.y as isize + dy as isize - before,
        );
        if let Some(window) = self.plane.region(x0, y0, span_w, span_h) {
            self.dsp
                .predict_compound(filter, self.size, &window, (fx, fy), dst, w);
        } else {
            let gathered = clamped_window(self.plane, x0, y0, span_w, span_h);
            let window = PlaneView::new(&gathered, span_w, span_w, span_h)
                .expect("window covers its samples");
            self.dsp
                .predict_compound(filter, self.size, &window, (fx, fy), dst, w);
        }
    }

    /// Residual statistics of the block predicted at `mv` with the codec's
    /// own luma interpolation `filter` (the prediction the codec will code).
    pub(crate) fn measure_exact(&self, mv: Mv, filter: Filter) -> Variance {
        if !self.allows(mv) {
            return FORBIDDEN_STATS;
        }
        if mv.is_full_pel() {
            // Whole-sample vectors are copies under any filter.
            return self.measure(mv);
        }
        self.with_exact_prediction(mv, filter, |stats, _, _| stats)
    }

    /// Borrow the exact samples while they are alive, avoiding a second filter
    /// when a backend preserves the improving candidate for reconstruction.
    pub(super) fn with_exact_prediction<R>(
        &self,
        mv: Mv,
        filter: Filter,
        consume: impl FnOnce(Variance, &[u8], Option<u64>) -> R,
    ) -> R {
        debug_assert!(!mv.is_full_pel());
        self.count_positions(1);
        let (dx, dy) = mv.full_pel();
        let per_unit = filter.positions() as i32 / MV_UNITS_PER_SAMPLE;
        let (phase_x, phase_y) = mv.fraction();
        let (fx, fy) = ((phase_x * per_unit) as usize, (phase_y * per_unit) as usize);
        let before = filter.before() as isize;
        let extra = filter.taps() - 1;
        let (w, h) = self.extent();
        let span = (w + extra, h + extra);
        let (x0, y0) = (
            self.block.x as isize + dx as isize - before,
            self.block.y as isize + dy as isize - before,
        );
        let area = w * h;
        if let Some(buffer) = self.scratch.map(|s| &s.prediction) {
            let mut buffer = buffer.borrow_mut();
            if buffer.len() < area {
                buffer.resize(area, 0);
            }
            let pred = &mut buffer[..area];
            let (stats, energy) = self.predict_into(filter, x0, y0, span, fx, fy, pred);
            consume(stats, pred, energy)
        } else {
            let mut pred = vec![0; area];
            let (stats, energy) = self.predict_into(filter, x0, y0, span, fx, fy, &mut pred);
            consume(stats, &pred, energy)
        }
    }

    /// [`Self::measure_exact`]'s prediction into `pred` (the block's area):
    /// its residual statistics and, when the measurer measures energy, the
    /// prediction's AC energy from the same pass.
    fn predict_into(
        &self,
        filter: Filter,
        x0: isize,
        y0: isize,
        (span_w, span_h): (usize, usize),
        fx: usize,
        fy: usize,
        pred: &mut [u8],
    ) -> (Variance, Option<u64>) {
        let (w, h) = self.extent();
        let mut dst = PlaneViewMut::new(pred, w, w, h).expect("block fits");
        let predict = |window: &PlaneView<'_>, dst: &mut PlaneViewMut<'_>| {
            // H.264 luma through its phase-specialised kernels (the same samples).
            if filter == Filter::H264Luma {
                self.dsp.h264_predictor(filter, self.size).predict(
                    window.data(),
                    window.stride(),
                    fx,
                    fy,
                    dst.data_mut(),
                    w,
                );
            } else {
                self.dsp.predict(filter, self.size, window, fx, fy, dst);
            }
        };
        if let Some(window) = self.plane.region(x0, y0, span_w, span_h) {
            predict(&window, &mut dst);
        } else {
            let gathered = clamped_window(self.plane, x0, y0, span_w, span_h);
            let window = PlaneView::new(&gathered, span_w, span_w, span_h)
                .expect("window covers its samples");
            predict(&window, &mut dst);
        }
        // Even-row distortion has no fused form, as for whole-sample
        // vectors (`measure_with_energy`): the energy is measured later
        // from the pixels where it is needed.
        if self.energy && self.even_rows.is_none() {
            let (stats, energy) = self.stats_and_energy(&dst.as_view());
            (stats, Some(energy))
        } else {
            (self.residual_stats(&dst.as_view()), None)
        }
    }

    /// Residual statistics of `pred` against the source over every row, and
    /// `pred`'s AC energy ([`crate::psy::ac_energy`]), in one pass.
    pub(super) fn stats_and_energy(&self, pred: &PlaneView<'_>) -> (Variance, u64) {
        let measured = self.dsp.variance_energy(self.size, &self.src, pred);
        let (w, h) = self.extent();
        let area = (w * h) as u32;
        (
            measured.residual,
            u64::from(measured.prediction.n_variance(area)),
        )
    }

    /// [`Self::measure`] of the whole-sample vector `mv` and, when the
    /// measurer measures energy and every row, the reference block's AC
    /// energy from the same pass (`variance_energy`, ~1.2x a `variance`
    /// pass on NEON, where [`Self::prediction_energy`] later is a second
    /// one over the same samples). Even-row distortion and forbidden
    /// vectors have no fused form and report no energy.
    // Out of line: inlined, the gate for measurers without energy grew
    // `code_leaf` and cost H.264 Fast +0.6% Jetson cycles (bodycam) for
    // AV1's 0.03% host instructions.
    pub(super) fn measure_with_energy(&self, mv: Mv) -> (Variance, Option<u64>) {
        if !self.allows(mv) {
            return (FORBIDDEN_STATS, None);
        }
        debug_assert!(mv.is_full_pel());
        if !self.energy || self.even_rows.is_some() {
            return (self.measure(mv), None);
        }
        self.count_positions(1);
        let (w, h) = self.extent();
        let (dx, dy) = mv.full_pel();
        let (x, y) = (
            self.block.x as isize + dx as isize,
            self.block.y as isize + dy as isize,
        );
        let (stats, energy) = if let Some(view) = self.plane.region(x, y, w, h) {
            self.stats_and_energy(&view)
        } else {
            let gathered = clamped_window(self.plane, x, y, w, h);
            self.stats_and_energy(
                &PlaneView::new(&gathered, w, w, h).expect("window covers its samples"),
            )
        };
        (stats, Some(energy))
    }

    /// The source block's AC energy ([`crate::psy::ac_energy`]), found once
    /// and only when asked for: from the pre-analysis moments where they
    /// cover the block (the same value), else with a variance pass.
    pub(super) fn source_energy(&self) -> u64 {
        if let Some(energy) = self.source_energy.get() {
            return energy;
        }
        let block = &self.block;
        let energy = self
            .source_moments
            .filter(|_| block.is_square())
            .and_then(|pre| pre.luma_energy(block.x, block.y, block.log2_width))
            .unwrap_or_else(|| ac_energy(self.dsp, self.size, &self.src));
        self.source_energy.set(Some(energy));
        energy
    }

    /// Whether the label dump prices every intra trial
    /// ([`DecisionScratch::record_intra_trials`]).
    pub(super) fn records_intra_trials(&self) -> bool {
        self.scratch.is_some_and(|s| s.records_intra_trials.get())
    }

    /// Keep `trial` for the label dump (only while it records them).
    pub(super) fn record_intra_trial(&self, trial: IntraTrialLabel) {
        if let Some(scratch) = self.scratch {
            scratch.intra_trial.set(Some(trial));
        }
    }

    /// The label dump's sums of an intra trial (`IntraTrialLabel`): the source
    /// block's `Σ|x − mean|` and the residual SAD at `mv` from the bilinear
    /// prediction (eighth-sample phases, rounded) the ranking measures, the
    /// window clamped into the padded reference. Scalar: the dump only.
    pub(super) fn intra_trial_sums(&self, mv: Mv) -> (u32, u32) {
        let (w, h) = self.extent();
        let src: Vec<i32> = self
            .src
            .rows()
            .take(h)
            .flat_map(|row| row[..w].iter().map(|&v| i32::from(v)))
            .collect();
        let area = src.len() as i32;
        let mean = (src.iter().sum::<i32>() + area / 2) / area;
        let mae = src.iter().map(|&v| (v - mean).unsigned_abs()).sum();
        let (x, y, fx, fy) = self.window_of(mv);
        let clamp = |v: isize, extent: usize, limit: usize| {
            v.clamp(0, (limit - extent - 1) as isize) as usize
        };
        let (x, y) = (
            clamp(x, w, self.padded.width()),
            clamp(y, h, self.padded.height()),
        );
        let (fx, fy) = (fx as i32, fy as i32);
        let eighths = SUBPEL_VARIANCE_POSITIONS as i32;
        let mut sad = 0u32;
        for r in 0..h {
            let (top, bottom) = (self.padded.row(y + r), self.padded.row(y + r + 1));
            for c in 0..w {
                let at = |row: &[u8], dx: usize| i32::from(row[x + c + dx]);
                let upper = at(top, 0) * (eighths - fx) + at(top, 1) * fx;
                let lower = at(bottom, 0) * (eighths - fx) + at(bottom, 1) * fx;
                let half = eighths * eighths / 2;
                let pred = (upper * (eighths - fy) + lower * fy + half) / (eighths * eighths);
                sad += (src[r * w + c] - pred).unsigned_abs();
            }
        }
        (mae, sad)
    }

    /// AC energy of the prediction at `mv` ([`crate::psy`]): `pixels` when the
    /// caller holds them (exact sub-sample predictions), otherwise the
    /// whole-sample reference block; 0 for vectors intra refresh forbids.
    pub(super) fn prediction_energy(&self, mv: Mv, pixels: Option<&[u8]>) -> u64 {
        let (w, h) = self.extent();
        let energy = |view: &PlaneView<'_>| ac_energy(self.dsp, self.size, view);
        if let Some(pixels) = pixels {
            return energy(&PlaneView::new(pixels, w, w, h).expect("prediction covers the block"));
        }
        if !self.allows(mv) {
            return 0;
        }
        let (dx, dy) = mv.full_pel();
        let (x, y) = (
            self.block.x as isize + dx as isize,
            self.block.y as isize + dy as isize,
        );
        if let Some(view) = self.plane.region(x, y, w, h) {
            energy(&view)
        } else {
            let gathered = clamped_window(self.plane, x, y, w, h);
            energy(&PlaneView::new(&gathered, w, w, h).expect("window covers its samples"))
        }
    }

    /// Residual statistics of the block at each of `mvs` (the cross of one
    /// refinement stage): [`Self::measure`] of each, measured in one batched
    /// call when all four are ordinary bilinear windows inside the padded
    /// reference.
    pub(crate) fn measure_four(&self, mvs: [Mv; 4]) -> [Variance; 4] {
        if let [Some(a), Some(b), Some(c), Some(d)] = mvs.map(|mv| self.bilinear_window(mv))
            && let Some(stats) = self
                .dsp
                .halfpel_cross_variance(self.size, &self.padded, &self.src, [a, b, c, d])
                .or_else(|| self.windows.at_four([a, b, c, d]))
        {
            self.count_positions(4);
            stats
        } else {
            self.measure_four_fallback(mvs)
        }
    }

    /// A refresh boundary, sampled whole-pel position or clamped reference
    /// needs the individual measurement for each vector.
    #[cold]
    #[inline(never)]
    fn measure_four_fallback(&self, mvs: [Mv; 4]) -> [Variance; 4] {
        mvs.map(|mv| self.measure(mv))
    }

    /// The bilinear window `(x, y, fx, fy)` [`Self::measure`] reads in the
    /// padded reference for `mv`, when it measures `mv` that way and the
    /// window starts inside the plane: allowed, and not a whole-sample
    /// vector it measures on even rows only. (The window may still end
    /// outside the plane.)
    #[inline]
    fn bilinear_window(&self, mv: Mv) -> Option<(usize, usize, usize, usize)> {
        let (x, y, fx, fy) = self.window_of(mv);
        let even_rows_copy = fx == 0 && fy == 0 && self.even_rows.is_some();
        if !self.allows(mv) || even_rows_copy {
            return None;
        }
        let (x, y) = padded_position(x, y)?;
        Some((x, y, fx, fy))
    }

    /// Top-left of `mv`'s (w + 1) x (h + 1) bilinear window in the padded
    /// reference and its eighth-sample phases.
    #[inline]
    fn window_of(&self, mv: Mv) -> (isize, isize, usize, usize) {
        let (dx, dy) = mv.full_pel();
        // Bilinear kernel offsets are in 1/8 samples.
        let to_eighths = (SUBPEL_VARIANCE_POSITIONS as i32) / MV_UNITS_PER_SAMPLE;
        let (phase_x, phase_y) = mv.fraction();
        (
            self.origin.0 + dx as isize,
            self.origin.1 + dy as isize,
            (phase_x * to_eighths) as usize,
            (phase_y * to_eighths) as usize,
        )
    }

    /// Whether the (w + 1) x (h + 1) window at (`x`, `y`) lies in the
    /// padded reference.
    fn inside(&self, x: isize, y: isize) -> bool {
        x >= 0
            && y >= 0
            && (x as usize) + self.extent().0 < self.padded.width()
            && (y as usize) + self.extent().1 < self.padded.height()
    }

    /// Residual statistics of the four quadrants of the block at `mv`, in
    /// raster order ([`Block::quadrants`]): each equals what the quadrant's
    /// own measurer returns for `mv`, and their sums are this block's
    /// [`Self::measure`]. The planner measures a node this way so that its
    /// children reuse the vectors it shares with them. `None` where that
    /// equality is not plain addition: odd or sub-8 sides, a window outside
    /// the padded reference (clamped copies), intra refresh, row sampling.
    pub(crate) fn measure_quadrants(&self, mv: Mv) -> Option<[Variance; 4]> {
        let (w, h) = self.extent();
        let (half_w, half_h) = (w / 2, h / 2);
        let (x, y, fx, fy) = self.window_of(mv);
        let measurable = self.refresh.is_none()
            && self.even_rows.is_none()
            && half_w >= MIN_QUADRANT_SIDE
            && half_h >= MIN_QUADRANT_SIDE
            && self.inside(x, y);
        if !measurable {
            return None;
        }
        let size = BlockSize::new(half_w, half_h)?;
        let (x, y) = (x as usize, y as usize);
        self.count_positions(1);
        Some(
            [(0, 0), (half_w, 0), (0, half_h), (half_w, half_h)].map(|(dx, dy)| {
                let src = self
                    .src
                    .sub_view(dx, dy, half_w, half_h)
                    .expect("a quadrant lies inside its block");
                self.dsp
                    .prediction_variance(size, &self.padded, x + dx, y + dy, fx, fy, &src)
            }),
        )
    }

    /// Residual statistics of the block at `mv`.
    pub(crate) fn measure(&self, mv: Mv) -> Variance {
        if !self.allows(mv) {
            return FORBIDDEN_STATS;
        }
        self.count_positions(1);
        let (w, h) = self.extent();
        // Every vector reads a (w + 1) x (h + 1) window: within the padded
        // plane it is measured in place, otherwise from a clamped copy.
        let (x, y, fx, fy) = self.window_of(mv);
        if fx == 0 && fy == 0 && self.even_rows.is_some() && self.inside(x, y) {
            let window = self
                .padded
                .sub_view(x as usize, y as usize, w, h)
                .expect("inside the padded plane");
            self.residual_stats(&window)
        } else if let Some(stats) =
            padded_position(x, y).and_then(|(x, y)| self.windows.at(x, y, fx, fy))
        {
            stats
        } else {
            self.measure_clamped(mv, fx, fy)
        }
    }

    /// Copy the edge samples only when the vector exceeds the padded reference.
    #[cold]
    #[inline(never)]
    fn measure_clamped(&self, mv: Mv, fx: usize, fy: usize) -> Variance {
        let (w, h) = self.extent();
        let (dx, dy) = mv.full_pel();
        let x = self.block.x as isize + dx as isize;
        let y = self.block.y as isize + dy as isize;
        let gathered = clamped_window(self.plane, x, y, w + 1, h + 1);
        let window =
            PlaneView::new(&gathered, w + 1, w + 1, h + 1).expect("window covers its samples");
        self.dsp
            .prediction_variance(self.size, &window, 0, 0, fx, fy, &self.src)
    }
}

/// Position (`x`, `y`) of the padded reference as indices, `None` left of or
/// above the plane.
#[inline]
fn padded_position(x: isize, y: isize) -> Option<(usize, usize)> {
    Some((usize::try_from(x).ok()?, usize::try_from(y).ok()?))
}

/// The even rows of `view` (0, 2, …): twice the stride, half the height.
fn even_rows<'v>(view: &PlaneView<'v>) -> PlaneView<'v> {
    PlaneView::new(
        view.data(),
        2 * view.stride(),
        view.width(),
        view.height() / 2,
    )
    .expect("a view's even rows lie inside it")
}

/// A `width` x `height` copy of `plane` at (`x0`, `y0`) with coordinates
/// clamped to the picture (for vectors reaching past the extended border).
fn clamped_window(plane: &Plane, x0: isize, y0: isize, width: usize, height: usize) -> Vec<u8> {
    let view = plane.view();
    let (last_x, last_y) = (view.width() as isize - 1, view.height() as isize - 1);
    let mut out = vec![0u8; width * height];
    for (r, row) in out.chunks_exact_mut(width).enumerate() {
        let src = view.row((y0 + r as isize).clamp(0, last_y) as usize);
        for (c, v) in row.iter_mut().enumerate() {
            *v = src[(x0 + c as isize).clamp(0, last_x) as usize];
        }
    }
    out
}

/// `n · variance` of the source luma of `block`: the residual variance of a
/// flat (DC) prediction, used as intra's distortion when ranking (the
/// block's AC energy, [`crate::psy::ac_energy`]).
pub(crate) fn source_variance<B: CodecBackend>(
    dsp: &Dsp,
    source: &Source<'_>,
    block: &Block,
) -> u64 {
    let (w, h) = leaf_extent::<B>(block);
    let size = BlockSize::new(w, h).expect("partition blocks are kernel sizes");
    let src = source.plane(PlaneIndex::Y).block(block.x, block.y, w, h);
    ac_energy(dsp, size, &src)
}
