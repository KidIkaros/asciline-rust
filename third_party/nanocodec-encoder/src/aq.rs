//! Block adaptive quantization: a per-block quantizer offset, in QP units,
//! from two terms that add.
//!
//! - **Variance** (`rate.aq_strength`): detailed (high-variance) blocks mask
//!   quantization noise, flat blocks show it, so moving bits from the first
//!   to the second at equal rate improves perceived quality (x264's and
//!   libvpx's variance AQ; the idea, not their code). The term is
//!   `strength * (log2(variance) - mean log2 variance of the frame)`, finer
//!   where flatter than average.
//! - **Reuse** (`persist.reuse`, `reuse.rs`): still blocks whose measured
//!   reconstruction fell below their long-run quality are refined, at the
//!   step their reuse warrants. Its offsets follow from λ and are not
//!   clamped by `rate.aq_max_offset`, which bounds the two heuristic terms.
//! - **Layer propagation** (`layers.propagation`, `block_terms/propagation.rs`):
//!   on base frames of a layered structure, blocks the last period's frames
//!   reused little go towards the top layer's quantizer. Its offsets are
//!   pooled, rounded to `layers.propagation_grid` and not clamped (they are
//!   bounded by the ladder).
//!
//! The analysis already has every 8x8 block's sum of squared deviations
//! so no pixel pass is added. Cell offsets are pooled per
//! aligned square of the codec's quantizer granularity
//! (`CodecBackend::BLOCK_QP_LOG2`), so every leaf inside one shares its
//! offset and rate control budgets the offsets the codec can code, then
//! clamped to `±rate.aq_max_offset`. Offsets are converted to the codec's
//! native quantizer through its step table, so a QP unit means the same step
//! ratio in every codec. Only backends with block-level QP syntax
//! (`CodecBackend::SUPPORTS_BLOCK_QP`) receive non-zero offsets.

use nc_analysis::ResidualSad;
use nc_analysis::preanalysis::{BlockMoments, PreAnalysis};

use crate::coded_blocks::CodedBlock;
use crate::params::{LayerParams, ParamOverrides, PersistParams, RateParams};
use crate::partition::Block;
use crate::qp_cadence::{nearest_quantizer, step_ratio};
use crate::rate_control::api::{BlockMap, PictureIds};
use crate::rate_control::block_terms::concentration::Bounds;
use crate::rate_control::block_terms::key_aq::{KeyAq, MAX_COARSER_QP, PersistenceCell};
use crate::rate_control::block_terms::pool::{
    add_pooled_term, add_term, pool_nonzero, pool_squares,
};
use crate::rate_control::block_terms::propagation::{
    CarriedLeaf, ForecastState, Propagation, PropagationFrame,
};

/// Side of a pre-analysis cell (8x8 luma).
const CELL_LOG2: u8 = 3;
/// Samples per cell, the divisor of `sum_sq_dev` for the variance.
const CELL_SAMPLES: f64 = 64.;
/// A map's offset cells are weighed in one streamed pass over the grid when
/// more than one cell in this many holds an offset, else cell by cell.
const DENSE_WEIGHING: usize = 8;
/// Variance floor, so flat blocks do not dominate the log mean.
const MIN_VARIANCE: f64 = 1.;
/// Largest spread of `log2(variance)` over a frame's cells: an 8-bit 8x8
/// block's variance is at most `255² / 4` (half its samples at 0, half at
/// 255), below `2^14`, and [`MIN_VARIANCE`] puts the floor at `2^0`.
const LOG2_VARIANCE_SPAN: f64 = 14.;
/// Distinct offsets kept free for the reuse term (added after the grid)
/// when the codec codes only a few per frame.
const RESERVED_REUSE_OFFSETS: usize = 1;

/// Per-frame block AQ state of one encoder.
#[derive(Debug)]
pub(crate) struct BlockAq {
    /// Variance term strength (`rate.aq_strength`, 0 = off).
    strength: f64,
    /// Largest offset either way, in QP units (`rate.aq_max_offset`).
    max_offset: f64,
    /// log2 of the side of the square sharing one offset
    /// (`CodecBackend::BLOCK_QP_LOG2`).
    unit_log2: u8,
    /// Grid (QP units) the heuristic terms are rounded to when the codec
    /// codes only a few distinct offsets per frame
    /// (`CodecBackend::BLOCK_QP_OFFSETS`), else `None`.
    offset_step: Option<f64>,
    /// The layer propagation term (`layers.propagation`), if on, and the
    /// picture it planned last with the references it is coded with.
    propagation: Option<Propagation>,
    propagation_ids: Option<PictureIds>,
    /// Grid (QP units) the propagation term is rounded to, 0 for none.
    propagation_grid: f64,
    cols: usize,
    /// Offset of every cell of the current frame in QP units, pooled per
    /// quantizer square (the heuristic terms clamped).
    offset: Vec<f64>,
    /// A term pooled on its own before it is added to `offset` (scratch;
    /// only used when `offset` already holds another term).
    term: Vec<f64>,
    /// The cells of `offset` that are not zero.
    nonzero: Vec<usize>,
    /// The key AQ term's scratch.
    key_aq: KeyAq,
    /// Whether any cell of the planned frame has a non-zero offset.
    active: bool,
    /// Sum of `bit_weight` over the frame.
    total_weight: f64,
    /// Expected share of the frame's bits of every cell (rate control's
    /// block-offset weight): its residual activity, temporal where the
    /// pre-analysis has a previous frame, spatial otherwise.
    bit_weight: Vec<f32>,
    /// Whether every cell's `bit_weight` is this frame's (the dense plan, or
    /// [`Self::complete_weights`] for a steered frame); a sparse plan holds
    /// only its offset squares' weights.
    whole_weights: bool,
    /// Whether `total_weight` is this frame's.
    total_current: bool,
}

impl BlockAq {
    /// `None` when every term is off. Offsets are planned per aligned
    /// `1 << unit_log2` square (cells of 8x8 at 3 or below), at most
    /// `max_offsets` distinct non-zero ones per frame.
    pub fn new(overrides: &ParamOverrides, unit_log2: u8, max_offsets: usize) -> Option<Self> {
        let params = RateParams::from_overrides(overrides);
        let persist = PersistParams::from_overrides(overrides);
        let layers = LayerParams::from_overrides(overrides);
        let propagation = Propagation::new(&layers);
        Self::planned(&params, &persist, &layers).then(|| Self {
            strength: f64::from(params.aq_strength),
            max_offset: f64::from(params.aq_max_offset),
            unit_log2,
            offset_step: heuristic_offset_step(params.aq_max_offset, max_offsets),
            propagation,
            propagation_ids: None,
            propagation_grid: f64::from(layers.propagation_grid),
            cols: 0,
            offset: Vec::new(),
            term: Vec::new(),
            nonzero: Vec::new(),
            key_aq: KeyAq::default(),
            active: false,
            total_weight: 0.,
            bit_weight: Vec::new(),
            whole_weights: false,
            total_current: false,
        })
    }

    /// Whether [`Self::new`] builds a planner for these parameters: one of
    /// its terms is on (variance AQ, the reuse term, layer propagation).
    pub fn planned(params: &RateParams, persist: &PersistParams, layers: &LayerParams) -> bool {
        params.aq_strength > 0. || persist.reuse >= 0.5 || Propagation::new(layers).is_some()
    }

    /// The layer propagation term's forecast state, if it is on
    /// (`Propagation::forecast_state`; the label dump).
    pub fn propagation_state(&self) -> Option<ForecastState<'_>> {
        self.propagation.as_ref().map(Propagation::forecast_state)
    }

    /// Whether the layer propagation term is on.
    pub fn propagates(&self) -> bool {
        self.propagation.is_some()
    }

    /// Fold the frame being planned, coded with the references `ids`
    /// names, into the layer propagation term, if on (before
    /// [`Self::plan`]).
    pub fn plan_layer(&mut self, frame: &PropagationFrame, ids: PictureIds) {
        if let Some(propagation) = self.propagation.as_mut() {
            propagation.plan(frame);
            self.propagation_ids = Some(ids);
        }
    }

    /// Fold the coded frame `index`'s kept blocks into the layer
    /// propagation term, if on: each block's carry as the engine recorded
    /// it (on a re-coded frame, the share the first coding measured,
    /// `decision_replay.rs`).
    pub fn observe_layer(&mut self, index: u64, blocks: &[CodedBlock]) {
        let Some(propagation) = self.propagation.as_mut() else {
            return;
        };
        // A frame not planned (no analysis) is no picture of the term's.
        let Some(ids) = self
            .propagation_ids
            .take()
            .filter(|ids| ids.picture == index)
        else {
            return;
        };
        propagation.observe(ids, blocks.iter().filter_map(recorded_carry));
    }

    /// Plan exactly `map`, or none: a plugged rate controller's map
    /// (`encoder/plugged_blocks.rs`), which owns the picture's offsets; the
    /// variance and layer terms are not applied. Its list of non-zero cells
    /// is the controller's, so a map is never scanned here; a map the
    /// controller pooled on the codec's squares ([`BlockMap::squares`]) is
    /// coded as lent, any other pooled here.
    pub fn plan_offsets(&mut self, pre: &PreAnalysis, map: Option<BlockMap<'_>>) {
        self.cols = pre.cols();
        self.whole_weights = false;
        self.total_current = false;
        let Some(map) = map.filter(|m| m.qp_offsets.len() == pre.block_count()) else {
            self.active = false;
            return;
        };
        let offsets = map.qp_offsets;
        match (map.cells, map.squares) {
            (Some(cells), true) => self.plan_squares(pre, offsets, cells),
            (None, true) => self.plan_dense_squares(pre, offsets),
            (Some(cells), false) => self.plan_reuse_only(pre, offsets, cells.iter().copied()),
            (None, false) => {
                let nonzero = (0..offsets.len()).filter(|&cell| offsets[cell] != 0.);
                self.plan_reuse_only(pre, offsets, nonzero);
            }
        }
    }

    /// Plan no offsets for the frame (one without an analysis).
    pub fn clear_plan(&mut self) {
        self.active = false;
    }

    /// Measure the frame from its pre-analysis; `reuse` is the reuse
    /// term's offset of every cell (`reuse.rs`), if it is on.
    pub fn plan(&mut self, pre: &PreAnalysis, reuse: Option<&[f64]>) {
        self.cols = pre.cols();
        self.whole_weights = false;
        self.total_current = false;
        let reuse = reuse.filter(|r| r.iter().any(|&offset| offset != 0.));
        let cells = pre.block_count();
        let layer = self
            .propagation
            .as_ref()
            .and_then(Propagation::offsets)
            .filter(|l| l.len() == cells && l.iter().any(|&offset| offset != 0.));
        let heuristic = self.strength > 0. || layer.is_some();
        if !heuristic && reuse.is_none() {
            // Nothing to plan (most frames with only the reuse term on):
            // the frame codes as without block AQ.
            self.active = false;
            return;
        }
        if !heuristic && let Some(reuse) = reuse.filter(|r| r.len() == cells) {
            let nonzero = (0..reuse.len()).filter(|&cell| reuse[cell] != 0.);
            self.plan_reuse_only(pre, reuse, nonzero);
            return;
        }
        // The total is summed only where rate control reads it
        // ([`Self::complete_weights`]).
        fill_cell_weights(&mut self.bit_weight, pre);
        self.whole_weights = true;
        // Only the terms present are built: an absent one adds zeros (a
        // frame with only the layer term filled and scanned two zero maps,
        // 2 x 253 KiB at 1080p).
        let variance = self.strength > 0. && !self.variance_rounds_away();
        let reuse = reuse.filter(|r| r.len() == cells);
        if !variance && reuse.is_none() && layer.is_none() {
            // Every offset is provably zero; the weights above stay for the
            // passes that add offsets after this one (base-frame and
            // periodic-key AQ, the first-key refinement).
            self.active = false;
            return;
        }
        self.offset.clear();
        if variance {
            self.offset.extend(pre.block_moments().map(|b| {
                (f64::from(b.sum_sq_dev) / CELL_SAMPLES)
                    .max(MIN_VARIANCE)
                    .log2()
            }));
            let count = self.offset.len().max(1) as f64;
            let mean = self.offset.iter().sum::<f64>() / count;
            for offset in &mut self.offset {
                *offset = self.strength * (*offset - mean);
            }
            if self.unit_log2 > CELL_LOG2 {
                pool_nonzero(&mut self.offset, self.cols, self.unit_log2);
            }
            let max = self.max_offset;
            for offset in &mut self.offset {
                let clamped = offset.clamp(-max, max);
                *offset = self
                    .offset_step
                    .map_or(clamped, |step| (clamped / step).round() * step);
            }
        }
        // Summed in the order variance + reuse + layer, each pooled on its
        // own, as rate control's offsets always were.
        let grid = (self.cols, self.unit_log2);
        if let Some(reuse) = reuse {
            add_term((&mut self.offset, &mut self.term), reuse, grid, 0.);
        }
        if let Some(layer) = layer {
            add_pooled_term(
                (&mut self.offset, &mut self.term),
                layer,
                grid,
                self.propagation_grid,
            );
        }
        self.nonzero.clear();
        self.nonzero
            .extend((0..self.offset.len()).filter(|&cell| self.offset[cell] != 0.));
        self.active = !self.nonzero.is_empty();
    }

    /// Whether the variance term is too weak to move any cell by a coded
    /// step: with only a few distinct offsets per frame its values are
    /// rounded to `offset_step`, and when its largest possible magnitude
    /// (`strength` x [`LOG2_VARIANCE_SPAN`]; pooling only averages them) is
    /// under half a step, every cell rounds to 0, as if it were off. (VP9 Fast's
    /// `rate.aq_strength` is 0.0003: its per-cell `log2` cost ~1 % of the
    /// rung's instructions for offsets that were always 0.)
    fn variance_rounds_away(&self) -> bool {
        self.offset_step
            .is_some_and(|step| self.strength * LOG2_VARIANCE_SPAN < step / 2.)
    }

    /// Plan a frame whose only offsets are the reuse term's `reuse`: a few
    /// refined cells, so only their quantizer squares are pooled and
    /// written (the general path pooled and scanned every cell, ~2% of
    /// Jetson H.264 Faster cycles on the frames that refine anything).
    /// `nonzero` lists `reuse`'s non-zero cells in ascending order.
    fn plan_reuse_only(
        &mut self,
        pre: &PreAnalysis,
        reuse: &[f64],
        nonzero: impl IntoIterator<Item = usize>,
    ) {
        self.clear_sparse(reuse.len());
        let side = 1usize << self.unit_log2.saturating_sub(CELL_LOG2);
        pool_squares(
            reuse,
            nonzero,
            (self.cols, side),
            (&mut self.offset, &mut self.nonzero),
        );
        self.weigh_offset_cells(pre);
    }

    /// Plan `offsets` (QP units, one value per codec square) on its
    /// ascending non-zero `cells` as they are: a controller's map pooled on
    /// the codec's squares as this planner pools (`pool_squares` again only
    /// re-averaged equal values, 0.13 M instructions a 720p picture under
    /// HEVC's dense base-MC maps).
    fn plan_squares(&mut self, pre: &PreAnalysis, offsets: &[f64], cells: &[usize]) {
        self.clear_sparse(offsets.len());
        for &cell in cells {
            self.offset[cell] = offsets[cell];
        }
        self.nonzero.extend_from_slice(cells);
        self.weigh_offset_cells(pre);
    }

    /// [`Self::plan_squares`] of a dense map, listed as it is copied: one
    /// pass over the grid.
    fn plan_dense_squares(&mut self, pre: &PreAnalysis, offsets: &[f64]) {
        self.clear_sparse(offsets.len());
        for (cell, (&offset, planned)) in offsets.iter().zip(self.offset.iter_mut()).enumerate() {
            if offset != 0. {
                *planned = offset;
                self.nonzero.push(cell);
            }
        }
        self.weigh_offset_cells(pre);
    }

    /// Size the planner's buffers for `cells` cells and clear the last
    /// sparse plan's offsets (only its cells hold any).
    fn clear_sparse(&mut self, cells: usize) {
        if self.bit_weight.len() != cells {
            self.bit_weight.clear();
            self.bit_weight.resize(cells, 0.);
        }
        if self.offset.len() == cells {
            for &cell in &self.nonzero {
                self.offset[cell] = 0.;
            }
        } else {
            self.offset.clear();
            self.offset.resize(cells, 0.);
        }
        self.nonzero.clear();
    }

    /// Weigh the offset cells, the only weights read (the leaves coded off
    /// the frame quantizer lie inside their squares: a square is the codec's
    /// largest block): cell by cell where they are few, streamed over the
    /// grid where they are many (a gather per cell cost about 13
    /// instructions where the streamed pass costs about 4). The planner's
    /// total stays the analysis' kept sum ([`Self::complete_weights`]).
    fn weigh_offset_cells(&mut self, pre: &PreAnalysis) {
        if self.nonzero.len() * DENSE_WEIGHING > self.offset.len() {
            fill_cell_weights(&mut self.bit_weight, pre);
        } else {
            for &cell in &self.nonzero {
                self.bit_weight[cell] = bit_weight_of(pre, cell);
            }
        }
        self.active = !self.nonzero.is_empty();
    }

    /// The frame's total weight, and with `every_cell` every cell's
    /// [`bit_weight`], this frame's, once: for a frame planned sparsely (the
    /// reuse term alone, then any cadence-base or key term), whose planner
    /// weighed only its offset squares. A no-op where they are current. The
    /// total alone is one pass of the pre-analysis' block grid
    /// (`PreAnalysis::residual_weight_sum`, about 2 instructions a cell);
    /// every cell's weight is wanted only where in-frame steering may offset
    /// leaves outside the squares.
    ///
    /// The total is the same measure as the squares' weights: rate control
    /// reads the offset leaves' share of it (`effective_block_offset`),
    /// which is a share only if the part never exceeds the whole. Rate
    /// control's temporal hint, used for it before, is another measure (the
    /// scene's change, summed over the half-resolution level's blocks): it
    /// read 4-5x under the cells' sum on every inter frame of AV1 medium
    /// `fit_static_otw283` at 500 kbps (frame 8: 69,924 against 282,296;
    /// frame 13: 51,226 against 275,906), so offset leaves holding three
    /// quarters of a frame's weight counted as three times all of it. With
    /// the early skip on, frame 8's +3 QP squares realised +39 QP, its bits
    /// were learnt at 88x its step, the base role's model rose 1,000x and
    /// the level climbed at its step limit with the buffer empty (73 against
    /// 173 kB in 60 frames); with it off the realised offsets were 5-35x
    /// their squares' (docs/handoff/rate-control.md).
    ///
    /// Every cell, not only the total: in-frame steering offsets leaves
    /// outside the planned squares, and their weights must be this frame's
    /// too (a sparse plan left zero or an earlier frame's there).
    pub fn complete_weights(&mut self, pre: &PreAnalysis, every_cell: bool) {
        if every_cell && !self.whole_weights {
            fill_cell_weights(&mut self.bit_weight, pre);
            self.whole_weights = true;
            self.total_current = false;
        }
        if !self.total_current {
            self.total_weight = if self.whole_weights {
                self.bit_weight.iter().map(|&w| f64::from(w)).sum()
            } else {
                pre.residual_weight_sum()
            };
            self.total_current = true;
        }
    }

    /// The offsets of the frame are final: list the cells that carry one and give each its
    /// expected bits weight from this frame's statistics `pre` (a frame planned without
    /// the heuristic terms holds no weights, or an earlier frame's). The offsets are on
    /// `pre`'s grid: one pass over the frame's cells beside them.
    fn finish_offsets(&mut self, pre: &PreAnalysis) {
        self.nonzero.clear();
        if self.bit_weight.len() != self.offset.len() {
            self.bit_weight.clear();
            self.bit_weight.resize(self.offset.len(), 0.);
        }
        let cells = cells_to_code(pre)
            .zip(&self.offset)
            .zip(&mut self.bit_weight);
        for (cell, (((moments, zero), &offset), weight)) in cells.enumerate() {
            if offset != 0. {
                self.nonzero.push(cell);
                *weight = bit_weight(moments, zero);
            }
        }
        self.active = !self.nonzero.is_empty();
    }

    /// The bounds of a heuristic term's centred offsets: `±max_offset`
    /// finer, at most `coarser` coarser, on the codec's offset grid.
    fn heuristic_bounds(&self, coarser: f64) -> Bounds {
        Bounds {
            finer: self.max_offset,
            coarser,
            step: self.offset_step,
        }
    }

    /// Add a term's `centred` map (0 where it offsets nothing) to the
    /// frame's offsets, which start from zero on a frame planned without
    /// any, and finish them.
    fn add_centred(&mut self, pre: &PreAnalysis, centred: &[f64]) {
        let n = centred.len();
        self.cols = pre.cols();
        if !self.active || self.offset.len() != n {
            self.offset.clear();
            self.offset.resize(n, 0.);
            self.nonzero.clear();
        }
        for (offset, &add) in self.offset.iter_mut().zip(centred) {
            if add != 0. {
                *offset += add;
            }
        }
        self.finish_offsets(pre);
    }

    /// Key AQ (`block_terms/key_aq.rs`) on a non-initial key at
    /// `strength_qp`, with the still map `still` and the previous frame's
    /// camera motion `last_camera_motion`: its centred map added to the
    /// frame's offsets.
    pub fn apply_periodic_key_aq(
        &mut self,
        pre: &PreAnalysis,
        still: &nc_analysis::still::StillMap,
        strength_qp: f64,
        last_camera_motion: f64,
    ) {
        let n = pre.block_count();
        let runs = still.runs.cells();
        // Residual: does the frame have a reference at all?
        if n != runs.len() || pre.residual().zero_sad(0).is_none() {
            return;
        }
        let cell = |cell: usize| PersistenceCell {
            variance_sum: pre.moments(cell).map_or(0, |m| m.sum_sq_dev),
            // Residual: how well does the reference predict each block in place?
            zero_sad: pre.residual().zero_sad(cell).map_or(0, ResidualSad::luma),
            still_run: runs[cell],
        };
        let bounds = self.heuristic_bounds(self.max_offset.min(MAX_COARSER_QP));
        let shape = (n, pre.cols(), self.unit_log2);
        let mut term = std::mem::take(&mut self.key_aq);
        if let Some(centred) = term.plan((strength_qp, bounds), last_camera_motion, shape, cell) {
            self.add_centred(pre, centred);
        }
        self.key_aq = term;
    }

    /// Whether the planned frame has any non-zero offset.
    pub fn active(&self) -> bool {
        self.active
    }

    /// Expected bits weight of the whole frame (every cell's).
    pub fn total_weight(&self) -> f64 {
        self.total_weight
    }

    /// Expected bits weight of `block`: the sum over the cells it covers.
    pub fn block_weight(&self, block: &Block) -> f64 {
        if self.cols == 0 {
            return 0.;
        }
        let rows = self.bit_weight.len() / self.cols;
        let (width, height) = cell_extent(block);
        let (col0, row0) = (block.x >> CELL_LOG2, block.y >> CELL_LOG2);
        (row0..(row0 + height).min(rows))
            .flat_map(|row| (col0..(col0 + width).min(self.cols)).map(move |col| (row, col)))
            .map(|(row, col)| f64::from(self.bit_weight[row * self.cols + col]))
            .sum()
    }

    /// Offset of `block` in QP units: the mean offset of the cells it
    /// covers inside the picture.
    #[inline]
    pub fn offset_qp(&self, block: &Block) -> f64 {
        if self.cols == 0 {
            return 0.;
        }
        let (width, height) = cell_extent(block);
        let (col0, row0) = (block.x >> CELL_LOG2, block.y >> CELL_LOG2);
        // A block inside one quantizer square has the square's pooled
        // offset in every cell: read one (the mean over its cells, below,
        // was a few dozen instructions per leaf on every frame with an
        // offset).
        let side = 1usize << self.unit_log2.saturating_sub(CELL_LOG2);
        if width.max(height) <= side && self.unit_log2 > CELL_LOG2 {
            return self
                .offset
                .get(row0 * self.cols + col0)
                .copied()
                .unwrap_or(0.);
        }
        let rows = self.offset.len() / self.cols;
        let (mut sum, mut count) = (0., 0.);
        for row in row0..(row0 + height).min(rows) {
            for col in col0..(col0 + width).min(self.cols) {
                sum += self.offset[row * self.cols + col];
                count += 1.;
            }
        }
        if count == 0. {
            return 0.;
        }
        sum / count
    }
}

/// A recorded block's carry as layer propagation reads it; `None` for an
/// intra block.
fn recorded_carry(block: &CodedBlock) -> Option<CarriedLeaf> {
    block.carried.map(|carry| CarriedLeaf {
        origin: block.origin(),
        size: block.extent(),
        vector: carry.mv,
        source: carry.from.into(),
        share: carry.share,
    })
}

/// Every cell's moments and its SAD at the zero vector (`None` without a
/// reference), in raster order: what [`cell_activity`] and [`bit_weight`]
/// read of a cell.
pub(crate) fn cells_to_code(
    pre: &PreAnalysis,
) -> impl ExactSizeIterator<Item = (BlockMoments, Option<ResidualSad>)> + '_ {
    // Residual: what is left to code of each block at the zero vector?
    pre.block_moments().zip(pre.residual().zero_sads())
}

/// Expected share of the frame's bits of a cell: its residual activity,
/// temporal (its zero-vector SAD `zero`) where the pre-analysis has a
/// previous frame, spatial otherwise.
fn bit_weight(moments: BlockMoments, zero: Option<ResidualSad>) -> f32 {
    1. + (zero.map_or(moments.sum_sq_dev, ResidualSad::luma) as f32).sqrt()
}

/// Every cell's [`bit_weight`] from `pre` into `weights`.
fn fill_cell_weights(weights: &mut Vec<f32>, pre: &PreAnalysis) {
    weights.clear();
    // Gathered first, then the square roots on their own: that loop
    // vectorises (in one pass it cost ~20 instructions per cell). f32 is
    // ample for a weight and halves the passes' memory.
    weights.extend(cells_to_code(pre).map(|(moments, zero)| cell_activity(moments, zero)));
    for weight in weights.iter_mut() {
        *weight = bits_weight(*weight);
    }
}

/// The frame's total expected bits weight: every cell's [`bit_weight`],
/// summed in raster order (the tests' oracle of [`BlockAq::complete_weights`]).
#[cfg(test)]
fn total_bit_weight(pre: &PreAnalysis) -> f64 {
    cells_to_code(pre)
        .map(|(moments, zero)| f64::from(bit_weight(moments, zero)))
        .sum()
}

/// [`bit_weight`] of cell `cell` (raster index) of `pre`.
///
/// # Panics
///
/// If `cell` is outside the grid.
pub(crate) fn bit_weight_of(pre: &PreAnalysis, cell: usize) -> f32 {
    let moments = pre.moments(cell).expect("an offset cell is on the grid");
    // Residual: what is left to code of the block at the zero vector?
    bit_weight(moments, pre.residual().zero_sad(cell))
}

/// `(width, height)` of `block` in cells (at least one each).
fn cell_extent(block: &Block) -> (usize, usize) {
    let cells = |log2: u8| (1usize << log2 >> CELL_LOG2).max(1);
    (cells(block.log2_width), cells(block.log2_height))
}

/// The grid step (QP units) that leaves the heuristic terms
/// `max_offsets - RESERVED_REUSE_OFFSETS` distinct non-zero values, evenly
/// either side of zero over `±max_offset`; `None` when the codec codes any
/// offset. Without it, a codec with a few per-frame offsets (VP9's
/// segments) handed them to the first values in coding order and coded the
/// rest at the nearest: the realised offsets missed rate control's plan
/// (VP9 variance AQ 1: key frames 17% over their budget, `J_real` +23%).
pub(crate) fn heuristic_offset_step(max_offset: f32, max_offsets: usize) -> Option<f64> {
    if max_offsets == usize::MAX {
        return None;
    }
    let per_side = max_offsets.saturating_sub(RESERVED_REUSE_OFFSETS) / 2;
    (per_side > 0).then(|| f64::from(max_offset) / per_side as f64)
}

/// A cell's activity: its motion error against the reference (its
/// zero-vector SAD `zero`) where the analysis has one, else its sum of
/// squared deviations.
#[inline]
pub(crate) fn cell_activity(moments: BlockMoments, zero: Option<ResidualSad>) -> f32 {
    zero.map_or(moments.sum_sq_dev, ResidualSad::luma) as f32
}

/// The expected-bits weight of a cell of `activity` ([`cell_activity`]):
/// bits grow about with the residual's magnitude, its square root.
#[inline]
pub(crate) fn bits_weight(activity: f32) -> f32 {
    1. + activity.sqrt()
}

/// A QP-unit offset as a native quantizer offset from `quantizer`, within
/// `bounds`, through the codec's step table.
pub(crate) fn native_offset(steps: &[f64], bounds: (u32, u32), quantizer: u32, offset: f64) -> i16 {
    if offset == 0. {
        return 0;
    }
    let target = steps[quantizer as usize] * step_ratio(offset);
    (i64::from(nearest_quantizer(steps, bounds, target)) - i64::from(quantizer)) as i16
}

#[cfg(test)]
mod tests {
    use super::*;
    use nc_analysis::grid::Grid;
    use nc_analysis::preanalysis::BlockStats;

    #[test]
    fn flat_blocks_get_finer_and_busy_blocks_coarser() {
        let mut o = ParamOverrides::default();
        o.set("rate.aq_strength", 1.);
        o.set("persist.reuse", 0.);
        let mut aq = BlockAq::new(&o, 0, usize::MAX).unwrap();
        // Left half flat (variance 4), right half busy (variance 256).
        let cells = (0..4)
            .map(|i| BlockStats::new(0, if i % 2 == 0 { 4 * 64 } else { 256 * 64 }, None, false))
            .collect();
        aq.plan(
            &PreAnalysis::from_blocks(Grid::from_cells(2, 2, cells), 0.),
            None,
        );
        let block = |x| Block::square(x, 0, 3);
        assert!((aq.offset_qp(&block(0)) + 3.).abs() < 1e-9);
        assert!((aq.offset_qp(&block(8)) - 3.).abs() < 1e-9);
        let steps: Vec<f64> = (0..52).map(|q| step_ratio(f64::from(q))).collect();
        assert_eq!(native_offset(&steps, (0, 51), 30, -3.), -3);
        assert_eq!(native_offset(&steps, (0, 51), 50, 3.), 1);
        let mut off = ParamOverrides::default();
        off.set("persist.reuse", 0.);
        assert!(BlockAq::new(&off, 0, usize::MAX).is_none());
    }

    #[test]
    fn few_offset_codecs_get_offsets_on_a_grid_that_fits() {
        let mut o = ParamOverrides::default();
        o.set("rate.aq_strength", 1.);
        o.set("persist.reuse", 0.);
        // Seven offsets (VP9's segments): three a side of zero, 8/3 apart.
        let mut aq = BlockAq::new(&o, 0, 7).unwrap();
        let cells = (0..16)
            .map(|i| BlockStats::new(0, (1u32 << i) * 64, None, false))
            .collect();
        aq.plan(
            &PreAnalysis::from_blocks(Grid::from_cells(16, 1, cells), 0.),
            None,
        );
        let step = 8. / 3.;
        let mut levels: Vec<i64> = (0..16)
            .map(|x| aq.offset_qp(&Block::square(x * 8, 0, 3)) / step)
            .inspect(|level| assert!((level - level.round()).abs() < 1e-9))
            .map(|level| level.round() as i64)
            .collect();
        levels.dedup();
        assert_eq!(levels, [-3, -2, -1, 0, 1, 2, 3]);
        assert_eq!(heuristic_offset_step(8., usize::MAX), None);
    }

    #[test]
    fn leaves_share_the_offset_of_their_quantizer_square() {
        let mut o = ParamOverrides::default();
        o.set("rate.aq_strength", 1.);
        o.set("persist.reuse", 0.);
        let mut aq = BlockAq::new(&o, 4, usize::MAX).unwrap();
        // One 16x16 square: a flat and a busy column; a busy square beside it.
        let cells = (0..8)
            .map(|i| BlockStats::new(0, if i % 4 == 0 { 4 * 64 } else { 256 * 64 }, None, false))
            .collect();
        aq.plan(
            &PreAnalysis::from_blocks(Grid::from_cells(4, 2, cells), 0.),
            None,
        );
        let leaf = |x, y| aq.offset_qp(&Block::square(x, y, 3));
        let square = aq.offset_qp(&Block::square(0, 0, 4));
        for (x, y) in [(0, 0), (8, 0), (0, 8), (8, 8)] {
            assert!((leaf(x, y) - square).abs() < 1e-9);
        }
        assert!(leaf(0, 0) < leaf(16, 0));
    }

    /// Reuse offsets of a 4x2 grid (two 16x16 quantizer squares): one
    /// refined cell in the first square.
    const ONE_REFINED_CELL: [f64; 8] = [-4., 0., 0., 0., 0., 0., 0., 0.];

    #[test]
    fn a_variance_term_that_rounds_away_adds_nothing() {
        let cells = || {
            (0..8)
                .map(|i| BlockStats::new(0, (i + 1) * 64, None, false))
                .collect()
        };
        let pre = PreAnalysis::from_blocks(Grid::from_cells(4, 2, cells()), 1.);
        let plan = |strength: f32, reuse: Option<&[f64]>| {
            let mut o = ParamOverrides::default();
            o.set("rate.aq_strength", strength);
            o.set("persist.reuse", 1.);
            // Seven offsets: a step of 8 / 3, far above 0.0001 x 14.
            let mut aq = BlockAq::new(&o, 4, 7).unwrap();
            aq.plan(&pre, reuse);
            aq
        };
        // Provably zero: inactive, with the frame's weights for later passes.
        let mut empty = plan(0.0001, None);
        assert!(!empty.active());
        empty.complete_weights(&pre, false);
        assert_eq!(empty.total_weight(), total_bit_weight(&pre));
        // With a reuse offset: the reuse term's offsets alone.
        let (weak, reuse_only) = (
            plan(0.0001, Some(&ONE_REFINED_CELL)),
            plan(0., Some(&ONE_REFINED_CELL)),
        );
        for x in (0..32).step_by(8) {
            for y in [0, 8] {
                let block = Block::square(x, y, 3);
                assert_eq!(weak.offset_qp(&block), reuse_only.offset_qp(&block));
            }
        }
        assert_eq!(weak.offset_qp(&Block::square(0, 0, 3)), -1.);
    }

    /// A sparse plan's weights outside its offset squares are this frame's
    /// once completed: in-frame steering offsets leaves there and reads
    /// them (`note_leaf_offset`). A busy frame, then a quiet one of the same
    /// size, reuse offsets on the left both times; the right half's weights
    /// must equal a dense plan's of the quiet frame, not the busy frame's
    /// (or zero).
    #[test]
    fn completed_sparse_weights_are_this_frames_everywhere() {
        const COLS: usize = 4;
        const ROWS: usize = 2;
        let frame = |sad: u16| {
            PreAnalysis::from_blocks(
                Grid::from_cells(
                    COLS,
                    ROWS,
                    vec![BlockStats::new(0, 100 * 64, Some(sad), false); COLS * ROWS],
                ),
                0.,
            )
        };
        let (busy, quiet) = (frame(8_000), frame(50));
        let reuse: Vec<f64> = (0..COLS * ROWS)
            .map(|cell| if cell % COLS < COLS / 2 { 3. } else { 0. })
            .collect();
        let mut o = ParamOverrides::default();
        o.set("rate.aq_strength", 0.);
        o.set("persist.reuse", 1.);
        let mut aq = BlockAq::new(&o, 3, usize::MAX).unwrap();
        for pre in [&busy, &quiet] {
            aq.plan(pre, Some(&reuse));
            assert!(aq.active());
            aq.complete_weights(pre, true);
        }
        let right = Block::square(8 * (COLS - 1), 0, 3);
        let oracle = f64::from(bit_weight_of(&quiet, COLS - 1));
        assert_eq!(aq.block_weight(&right), oracle);
        assert_eq!(aq.total_weight(), total_bit_weight(&quiet));
    }

    #[test]
    fn a_reuse_square_whose_offsets_cancel_carries_none() {
        let mut o = ParamOverrides::default();
        o.set("rate.aq_strength", 0.);
        o.set("persist.reuse", 1.);
        // 16x16 quantizer squares of 2x2 cells.
        let mut aq = BlockAq::new(&o, 4, usize::MAX).unwrap();
        let pre = PreAnalysis::from_blocks(
            Grid::from_cells(2, 2, vec![BlockStats::new(0, 100 * 64, None, false); 4]),
            1.,
        );
        aq.plan(&pre, Some(&[-4.0, 4.0, -4.0, 4.0]));
        assert!(!aq.active());
    }

    #[test]
    fn periodic_key_aq_concentrates_on_persistent_blocks_and_caps_coarsening() {
        let mut o = ParamOverrides::default();
        o.set("rate.aq_strength", 0.);
        o.set("rate.aq_max_offset", 6.);
        o.set("persist.reuse", 1.);
        let mut aq = BlockAq::new(&o, 3, usize::MAX).unwrap();
        let mut analyzer = nc_analysis::SourceChain::new(
            nc_analysis::Analyzer::new(128, 64, nc_dsp::Dsp::new()).unwrap(),
        );
        let mut p0 = nc_common::Picture::new(128, 64, 128).unwrap();
        let mut p1 = nc_common::Picture::new(128, 64, 128).unwrap();
        for y in 0..64 {
            for x in 0..128 {
                let v0 = (60 + (x % 64) * 2 + y) as u8;
                p0.plane_mut(nc_common::PlaneIndex::Y).view_mut().row_mut(y)[x] = v0;
                p1.plane_mut(nc_common::PlaneIndex::Y).view_mut().row_mut(y)[x] = if x < 64 {
                    v0
                } else {
                    ((x * 37 + y * 59) % 200 + 20) as u8
                };
            }
        }
        let _ = analyzer.analyze(&p0).unwrap();
        let f1 = analyzer.analyze(&p1).unwrap();
        // High camera motion shuts it off cleanly.
        aq.apply_periodic_key_aq(f1.pre(), f1.scene().still().unwrap(), 4.0, 10.0);
        assert!(!aq.active());
        // Still camera sharpens persistent left half and caps right-half coarsening <= +2.0.
        aq.apply_periodic_key_aq(f1.pre(), f1.scene().still().unwrap(), 4.0, 0.0);
        let left = aq.offset_qp(&Block::square(0, 0, 3));
        let right = aq.offset_qp(&Block::square(80, 0, 3));
        assert!(
            left < 0.0 && right > 0.0 && right <= 2.0 + 1e-6,
            "left={left} right={right}"
        );
    }
}
