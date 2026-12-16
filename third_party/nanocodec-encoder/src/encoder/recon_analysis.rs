//! The encoder's side of the analysis: every frame is analysed against
//! the reconstruction in its reference slot, and every reader of the
//! scene's change reads it source against source (no model of a
//! reference's coding error is kept and nothing is relative to a quantizer
//! step). Here: the analysis SADs mode decision may reuse when they were
//! measured against the very reference a block predicts from.

use nc_analysis::{FrameAnalysis, NO_REFERENCE_PICTURES, ReferencePictures};

use super::FrameInputs;
use super::search_seeds::square_sad;
use crate::backend::CodecBackend;
use crate::decision::{AnalysisSads, PRE_ANALYSIS_BLOCK_LOG2, is_square_leaf, leaf_log2_min_side};
use crate::params::DecisionParams;
use crate::partition::Block;
use crate::references::ReferencePool;

/// The analysis SADs of square leaf `block` at the zero vector and at its
/// search vector (`search_vector`), where the frame's analysis measured
/// the reference this block predicts from (`FrameInputs::on_reference`):
/// the zero SAD sums pre-analysis' 8x8 SADs against the reference, the
/// search SAD is the motion field's at the block's size. The search SAD is
/// an estimate (the full-pel grid reads every other row, doubled), fit for
/// ranking and gating, not as a coded cost. `None` elsewhere:
/// rectangles, sizes the search does not report, cells outside the grids
/// or the picture (`inside` false), and while nothing reads them
/// (`decision.analysis_zero_prune` off).
pub(crate) fn analysis_sads<B: CodecBackend>(
    frame: &FrameInputs<'_>,
    block: &Block,
    inside: bool,
    params: &DecisionParams,
) -> Option<AnalysisSads> {
    if !inside
        || params.analysis_zero_prune <= 0.
        || !frame.on_reference
        || !is_square_leaf::<B>(block)
        || !block.is_square()
    {
        return None;
    }
    // Residual: the block's zero-vector and best-match SADs against the
    // reconstruction it is predicted from.
    let field = frame.motion?.residual_with(frame.pre?);
    let log2 = leaf_log2_min_side::<B>(block);
    let (col, row) = ((block.x >> log2) as isize, (block.y >> log2) as isize);
    let search = square_sad(field, log2, col, row)?;
    let cells = 1isize << (log2 - PRE_ANALYSIS_BLOCK_LOG2);
    let (col0, row0) = (
        (block.x >> PRE_ANALYSIS_BLOCK_LOG2) as isize,
        (block.y >> PRE_ANALYSIS_BLOCK_LOG2) as isize,
    );
    let mut zero = 0;
    for r in row0..row0 + cells {
        for c in col0..col0 + cells {
            zero += field.zero_sad_at(c, r)?.luma();
        }
    }
    Some(AnalysisSads { zero, search })
}

/// The reconstruction in each slot of `pool`, for an analyzer matching
/// against them (none while a frame is being coded).
pub(crate) fn slot_pictures(pool: Option<&ReferencePool>) -> ReferencePictures<'_> {
    pool.map_or(NO_REFERENCE_PICTURES, ReferencePool::slot_pictures)
}

/// Whether `analysis`' SADs and vectors were measured against the picture
/// in reference `slot`: a frame predicting from that slot reuses them as
/// measurements of its own prediction, any other frame may not.
pub(crate) fn measured_against(analysis: Option<&FrameAnalysis>, slot: usize) -> bool {
    // Residual: which slot's reconstruction were the SADs measured against?
    analysis.and_then(|a| a.residual().slot()) == Some(slot)
}
