//! The encoder's side of the reuse term (`rate_control/block_terms/reuse.rs`)
//! on the legacy controller's path: its facts from the analysis (each
//! cell's source change, `PreAnalysis`), its coded blocks from the engine's
//! record (`coded_blocks.rs`), and its cells' squared errors measured from
//! the coded pictures with one kernel call a run of cells.

use nc_analysis::SceneSad;
use nc_analysis::preanalysis::PreAnalysis;
use nc_common::{PlaneView, SourceFetch};
use nc_dsp::Dsp;

use crate::coded_blocks::CodedBlock;
use crate::rate_control::block_terms::reuse::{BlockRecord, CellErrors, SceneChange};

/// Side of a measurement cell (the pre-analysis 8x8 grid).
const CELL: usize = 8;

impl SceneChange for PreAnalysis {
    fn cells(&self) -> usize {
        self.block_count()
    }

    fn change(&self, cell: usize) -> Option<u64> {
        // Scene: how much did the block's source change?
        self.scene().change(cell).map(SceneSad::level)
    }
}

/// The reuse term's view of a coded block.
pub(crate) fn record(block: &CodedBlock) -> BlockRecord {
    BlockRecord {
        origin: block.origin(),
        end: block.end(),
        copy: block.copy,
        step: block.step,
    }
}

/// The squared errors of the coded picture `recon` against `source`.
pub(crate) struct PictureErrors<'a, 'b> {
    pub dsp: &'a Dsp,
    pub source: &'a mut SourceFetch<'b>,
    pub recon: PlaneView<'a>,
}

impl CellErrors for PictureErrors<'_, '_> {
    fn measure(&mut self, row: usize, col: usize, out: &mut [u32]) {
        cell_row_sse(
            self.dsp,
            (&mut *self.source, &self.recon),
            (col * CELL, row * CELL),
            out,
        );
    }
}

/// The squared error of each cell of the row of `out.len()` cells from
/// (`x`, `y`), between the source's luma and `recon`'s: measured in the
/// parts the source lies in, which are whole cells.
pub(crate) fn cell_row_sse(
    dsp: &Dsp,
    (source, recon): (&mut SourceFetch<'_>, &PlaneView<'_>),
    (x, y): (usize, usize),
    out: &mut [u32],
) {
    let (columns, rows) = (x..x + out.len() * CELL, y..y + CELL);
    let luma = source.fetch_luma(columns.clone(), rows.clone());
    for part in luma.parts(columns, rows) {
        let width = part.view.width();
        let recon = recon
            .sub_view(part.x, y, width, CELL)
            .expect("the coded picture covers whole cells");
        let first = (part.x - x) / CELL;
        dsp.sse_8x8_row(&part.view, &recon, &mut out[first..first + width / CELL]);
    }
}
