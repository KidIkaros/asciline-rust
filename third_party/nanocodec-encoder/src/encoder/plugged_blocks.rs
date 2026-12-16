//! A plugged rate controller's block data (`rate_control/api.rs`): the
//! per-cell analysis handed to it on every analysed picture, the map of a
//! controller that returns maps (`RateControl::returns_block_maps`,
//! `CodeDecision::block_offsets`) applied as the picture's only block
//! quantizer offsets, the effective step of each coding, the cells the
//! kept coding refreshed for a controller that asked for them
//! (`Measurements::refreshed_cells`), and the kept coding's luma error,
//! measured where the controller reads it (`KeptStats::cell_errors`).
//!
//! One owner of quantizer offsets: under a plugged controller the encoder's
//! own quantizer-changing block terms (variance AQ, the reuse term, layer
//! propagation, base-frame and key AQ) are off whether or not the controller
//! plans blocks; without a map every block is coded at the frame step, but
//! for in-frame steering, the encoder's mid-frame mechanism
//! (`plugged_steering.rs`). Tools that do not change quantizers (the SSIM
//! activity map) stay.

use super::BlockPlan;
use super::Encoder;
use super::rate_plan::realised_qp_offset;
use crate::aq::BlockAq;
use crate::backend::CodecBackend;
use crate::coded_blocks::CodedBlock;
use crate::key_oracle::{make_bits_neutral, with_key_map};
use crate::params::ParamOverrides;
use crate::qp_cadence::QP_UNITS_PER_OCTAVE;
use crate::rate_control::api::{
    BlockMap, BlockQuantizerGrid, CellView, CodeDecision, Decision, Grid8, MeasureCells,
    PictureCells, SceneCells,
};
use crate::reuse::cell_row_sse;
use nc_analysis::FrameAnalysis;
use nc_common::{Picture, PlaneIndex, SourceFetch};
use nc_dsp::Dsp;
use std::cell::{Cell, RefCell};

/// The parameter that makes [`BlockAq::new`] build a block planner where the
/// preset builds none: the reuse term's switch, which alone needs no other
/// setting (the plugged path never plans the term itself).
const OFFSETS_ONLY_PARAM: &str = "persist.reuse";

/// A block's step finer than the base step by more than this ratio counts as
/// refined (steps of adjacent native quantizers differ by far more).
const REFINED_RATIO: f64 = 1. - 1e-6;

/// The block state of a plugged controller.
#[derive(Debug, Default)]
pub(super) struct PluggedBlocks {
    /// The picture's grid, while one is planned.
    grid: Option<Grid8>,
    /// The kept coding's refreshed cells (reused across pictures).
    refreshed: Vec<bool>,
}

impl PluggedBlocks {
    /// The per-cell analysis of `analysis` on a picture `width` x `height`
    /// of a codec whose block quantizers are `block_quantizers`; `None`
    /// for a picture without an analysis, whose map is then refused.
    pub(super) fn stats<'a>(
        &mut self,
        analysis: Option<&'a FrameAnalysis>,
        size: (usize, usize),
        block_quantizers: Option<BlockQuantizerGrid>,
    ) -> Option<PictureCells<'a>> {
        let cells = analysis.map(|analysis| picture_cells(analysis, size, block_quantizers));
        self.grid = cells.map(|cells| cells.grid);
        cells
    }

    /// Take the block answer of the controller's `decision`: its map,
    /// returned to be planned at once while the decision is in hand (so it
    /// is read as lent, never copied), only from a controller that
    /// declared maps (`returns_maps`).
    ///
    /// # Panics
    /// An answer the controller did not declare, or one not shaped to the
    /// picture's grid: a defect of the controller, reported at once.
    pub(super) fn take_answers<'a>(
        &mut self,
        decision: &Decision<'a>,
        returns_maps: bool,
    ) -> Option<BlockMap<'a>> {
        let map = match *decision {
            Decision::Code(CodeDecision { block_offsets, .. }) => block_offsets,
            Decision::Drop => None,
        };
        assert!(
            map.is_none() || returns_maps,
            "a controller that declared no block maps (`RateControl::returns_block_maps`) returned one"
        );
        map.inspect(|map| self.check_map(map))
            .filter(|map| map.cells.is_none_or(|cells| !cells.is_empty()))
    }

    /// Check the controller's `map` against the picture's grid: in every
    /// build, at a constant cost, its size, its list's last cell inside the
    /// grid and its first no later than its last; each listed cell
    /// (ascending, finite, non-zero) and the zeros off the list in debug
    /// builds and the tests. A per-cell check in release cost 74 k
    /// instructions a 720p picture on dense maps (HEVC base-MC, callgrind).
    /// What a list out of contract does in release: a listed cell past the
    /// grid panics at its index (safe Rust); a listed zero codes that cell
    /// at the base step, as a map of 0 there would; a repeated cell is
    /// planned twice to the same value; a non-zero cell left off the list
    /// is coded at the base step (that offset is lost); a non-finite offset
    /// (and its pooled square) is coded at a bound of the codec's range.
    /// The stream stays legal in every case; only the controller's own plan
    /// is off.
    ///
    /// # Panics
    /// A map that is not one value per cell of the picture's grid, or a
    /// list whose last cell is outside it or before its first (in debug
    /// builds, any break of the contract): a defect of the controller,
    /// reported at once.
    fn check_map(&self, map: &BlockMap<'_>) {
        let cells = self.grid.map_or(0, |grid| grid.len());
        let listed = map.cells.unwrap_or_default();
        let ends = listed.first().zip(listed.last());
        assert!(
            map.qp_offsets.len() == cells
                && ends.is_none_or(|(&first, &last)| first <= last && last < cells),
            "a block offset map must hold one value per grid cell ({cells}) and list cells of the grid in order"
        );
        debug_assert!(
            map.qp_offsets.iter().all(|o| o.is_finite())
                && map.cells.is_none_or(|cells| {
                    cells.windows(2).all(|pair| pair[0] < pair[1])
                        && cells.iter().all(|&cell| map.qp_offsets[cell] != 0.)
                        && map.qp_offsets.iter().filter(|&&o| o != 0.).count() == cells.len()
                }),
            "a block offset map is finite, and non-zero on its ascending list of cells, 0 off it"
        );
    }

    /// The cells of the grid the kept coding `coded` refined: coded finer
    /// than the frame step `coded_step`, with intra or residual data (a
    /// skipped or copied block refreshes nothing), read by
    /// [`Self::refreshed`]; false (none) before a grid.
    pub(super) fn refresh(&mut self, coded: &[CodedBlock], coded_step: f64) -> bool {
        let Some(grid) = self.grid else {
            return false;
        };
        self.refreshed.clear();
        self.refreshed.resize(grid.len(), false);
        for block in coded {
            let refined = block.step < coded_step * REFINED_RATIO;
            let residual = !block.copy && block.carried.is_none_or(|carry| carry.share < 1.);
            if !(refined && residual) {
                continue;
            }
            let ((x0, y0), (x1, y1)) = (block.origin(), block.end());
            let cell = Grid8::CELL;
            for row in y0 / cell..y1.div_ceil(cell).min(grid.rows) {
                for col in x0 / cell..x1.div_ceil(cell).min(grid.cols) {
                    self.refreshed[row * grid.cols + col] = true;
                }
            }
        }
        true
    }

    /// The cells the last [`Self::refresh`] found refreshed.
    pub(super) fn refreshed(&self) -> &[bool] {
        &self.refreshed
    }
}

impl<B: CodecBackend> Encoder<B> {
    /// Whether the kept leaves' survival shares are measured
    /// (`LeafPrediction::survival`): for layer propagation, or a plugged
    /// controller that asked (`Measurements::leaf_survival`).
    pub(super) fn measures_survival(&self) -> bool {
        self.layer.aq.as_ref().is_some_and(BlockAq::propagates)
            || self.plugged_measurements().leaf_survival
    }

    /// Whether the plugged controller asked for the leaves of the picture
    /// being coded or the cells they refreshed
    /// (`CodeDecision::record_leaves`, `Measurements::refreshed_cells`):
    /// the frame's coded blocks are recorded for it.
    pub(super) fn plugged_records_leaves(&self) -> bool {
        self.plugged_leaves_requested() || self.plugged_measurements().refreshed_cells
    }

    /// Set the stream's block-quantizer syntax up for a plugged controller
    /// that returns maps (`RateControl::returns_block_maps`), and only for
    /// one: the syntax costs bits (HEVC and VVC signal it in the picture
    /// parameter set, AV1 in every frame header), and under a plugged
    /// controller the encoder's own block terms are off, so its maps are
    /// the only offsets. A controller that returns maps gets a block
    /// planner where the preset built none (the preset's own, where it
    /// built one, applies the map unchanged); one that returns none gets no
    /// planner and no syntax (the syntax stress test keeps its own).
    ///
    /// The syntax is the coded sequence's, fixed by the parameter sets a
    /// key repeats (HEVC and VVC write them only on an intra picture), so
    /// it changes only where a sequence starts: before the first input, on
    /// a new sequence (`set_resolution`), and at a key. A controller
    /// installed mid-stream whose declaration differs from the syntax in
    /// force is staged ([`Self::stage_block_syntax`]).
    pub(super) fn set_up_block_syntax(&mut self, returns_maps: bool) {
        if !B::SUPPORTS_BLOCK_QP {
            return;
        }
        if returns_maps {
            // A preset's planner came with its syntax (`enable_backend_options`).
            if self.layer.aq.is_none() {
                let (qp_log2, qp_offsets) = self.backend.block_qp_grid();
                let mut overrides = ParamOverrides::default();
                overrides.set(OFFSETS_ONLY_PARAM, 1.);
                self.layer.aq = BlockAq::new(&overrides, qp_log2, qp_offsets);
                self.backend.set_block_qp(true);
            }
        } else {
            self.layer.aq = None;
            self.backend.set_block_qp(self.random.is_some());
        }
    }

    /// The syntax a controller declaring `returns_maps`, installed after
    /// the first input, needs: `None` when the stream has it (a block
    /// planner is the syntax for maps: built with it), else the change to
    /// make at the next key. A controller that returns maps on a stream
    /// without the syntax forces that key at once, so its first map is
    /// coded; one that returns none keeps the old syntax, unused, until the
    /// key the schedule brings.
    pub(super) fn stage_block_syntax(&mut self, returns_maps: bool) -> Option<bool> {
        if !B::SUPPORTS_BLOCK_QP || returns_maps == self.layer.aq.is_some() {
            return None;
        }
        if returns_maps {
            self.force_keyframe = true;
        }
        Some(returns_maps)
    }

    /// The codec's block-quantizer square and offset count, as a plugged
    /// controller is told them (`PictureCells::block_quantizers`).
    pub(super) fn block_quantizer_grid(&self) -> Option<BlockQuantizerGrid> {
        B::SUPPORTS_BLOCK_QP.then(|| {
            let (side_log2, max_offsets) = self.backend.block_qp_grid();
            BlockQuantizerGrid {
                side_log2,
                max_offsets,
            }
        })
    }

    /// The block plan under a plugged controller: its map, if any, as the
    /// only block offsets (module doc).
    pub(super) fn plan_plugged_blocks(&mut self, analysis: Option<&FrameAnalysis>) -> BlockPlan {
        self.reuse_frame = None;
        if let Some(analysis) = analysis {
            let pre = analysis.pre();
            if self.decision_params.ssim_rd_strength > 0.0 {
                self.activity_map
                    .plan(pre, self.decision_params.ssim_rd_strength);
            }
            // The map was planned with the decision (`plan_plugged_map`).
            if let Some(aq) = self.layer.aq.as_mut().filter(|aq| aq.active()) {
                aq.complete_weights(pre, false);
            }
        }
        BlockPlan { reuse_frame: false }
    }

    /// Plan the block planner's offsets from the controller's `map` of the
    /// picture `analysis` describes, while the decision lending it is in
    /// hand: pooled on the codec's quantizer squares straight from the
    /// controller's storage. None without an analysis (a repeat).
    ///
    /// A key offset map the caller set (`set_next_key_offsets`) is taken by
    /// every analysed picture and, on a `key` of its size, added to the
    /// controller's map: an encoder-side oracle the controller never sees,
    /// added as one more block term. The controller does
    /// not price it, so the sum is made bits-neutral against the
    /// controller's own map (`make_bits_neutral`): the oracle moves bits
    /// between the key's cells and the controller's step and map set the
    /// key's size. A stream without block
    /// quantizer syntax ignores it: it has no way to code it.
    pub(super) fn plan_plugged_map(
        &mut self,
        analysis: Option<&FrameAnalysis>,
        map: Option<BlockMap<'_>>,
        key: bool,
    ) {
        let Some(analysis) = analysis else {
            if let Some(aq) = self.layer.aq.as_mut() {
                aq.clear_plan();
            }
            return;
        };
        let pre = analysis.pre();
        let key_map = self
            .key_offsets
            .take()
            .filter(|m| key && m.len() == pre.block_count());
        let square_log2 = self.backend.block_qp_grid().0;
        let Some(aq) = self.layer.aq.as_mut() else {
            return;
        };
        let Some(key_map) = key_map else {
            aq.plan_offsets(pre, map);
            return;
        };
        let controller = map.map(|m| m.qp_offsets);
        let mut offsets = with_key_map(controller, &key_map);
        make_bits_neutral(&mut offsets, controller, pre, square_log2);
        aq.plan_offsets(
            pre,
            Some(BlockMap {
                qp_offsets: &offsets,
                cells: None,
                // The sum is per cell: the encoder pools it.
                squares: false,
            }),
        );
    }

    /// The effective step of the coding just made at base step `base`:
    /// the bit-weighted harmonic mean of the steps its leaves signalled
    /// (`Attempt::effective_step`); `base` without block offsets.
    pub(super) fn plugged_effective_step(&self, base: f64) -> f64 {
        let Some(aq) = self.plugged_realised_planner() else {
            return base;
        };
        let total = aq.total_weight();
        if total <= 0. {
            return base;
        }
        let ratio = |offset: f64| (offset / QP_UNITS_PER_OCTAVE).exp2();
        let offset_weight: f64 = self.block_offsets.iter().map(|leaf| leaf.weight).sum();
        let inverse: f64 = self
            .block_offsets
            .iter()
            .map(realised_qp_offset)
            .map(|(w, offset)| w / ratio(offset))
            .sum::<f64>()
            + (total - offset_weight).max(0.);
        base * total / inverse
    }
}

/// The per-cell analysis of `analysis` on a picture `width` x `height` of a
/// codec whose block quantizers are `block_quantizers`: borrowed views, as
/// a decision and the kept picture's feedback are both given them.
pub(super) fn picture_cells(
    analysis: &FrameAnalysis,
    (width, height): (usize, usize),
    block_quantizers: Option<BlockQuantizerGrid>,
) -> PictureCells<'_> {
    let pre = analysis.pre();
    let grid = Grid8 {
        cols: pre.cols(),
        rows: pre.rows(),
        width,
        height,
    };
    // Scene: what changed since the reference's source, cell by cell?
    let scene = analysis.scene();
    // Residual: how far is each cell from the reference's reconstruction?
    let residual = analysis.residual();
    // Scene: which cells have been static, and still, for how long?
    let still = scene.still();
    PictureCells {
        grid,
        cells: CellView::new(pre, scene, residual),
        reference_steps: None,
        static_runs: still.map(|still| still.static_runs.cells()),
        still_runs: still.map(|still| still.runs.cells()),
        // Scene: how did each cell move since the reference's source?
        scene_motion: scene.blocks().map(SceneCells::new),
        block_quantizers,
    }
}

/// The kept picture's luma error against its source
/// ([`crate::rate_control::api::KeptErrors`]), measured only where the
/// controller reads it, with the reuse term's row kernel, on the 8x8 grid of
/// the picture's size: synchronous with its `Kept` feedback, the only time
/// it is lent.
pub(super) struct KeptPicture<'a, 'b> {
    dsp: &'a Dsp,
    source: RefCell<&'a mut SourceFetch<'b>>,
    recon: nc_common::PlaneView<'a>,
    grid: Grid8,
    measured: Cell<bool>,
}

impl<'a, 'b> KeptPicture<'a, 'b> {
    /// The kept coding `recon` of `source`, a picture `width` x `height`.
    pub(super) fn new(
        dsp: &'a Dsp,
        (source, recon): (&'a mut SourceFetch<'b>, &'a Picture),
        (width, height): (usize, usize),
    ) -> Self {
        Self {
            dsp,
            source: RefCell::new(source),
            recon: recon.plane(PlaneIndex::Y).view(),
            grid: Grid8 {
                cols: width.div_ceil(Grid8::CELL),
                rows: height.div_ceil(Grid8::CELL),
                width,
                height,
            },
            measured: Cell::new(false),
        }
    }
}

impl MeasureCells for KeptPicture<'_, '_> {
    fn measure(&self, row: usize, first_col: usize, out: &mut [u32]) {
        assert!(
            row < self.grid.rows && first_col + out.len() <= self.grid.cols,
            "cells measured inside the picture's grid ({} x {})",
            self.grid.cols,
            self.grid.rows
        );
        self.measured.set(true);
        let mut source = self.source.borrow_mut();
        cell_row_sse(
            self.dsp,
            (&mut **source, &self.recon),
            (first_col * Grid8::CELL, row * Grid8::CELL),
            out,
        );
    }

    fn measured(&self) -> bool {
        self.measured.get()
    }

    fn cells(&self) -> usize {
        self.grid.len()
    }
}
