//! Diagnostics of the key-frame inheritance oracle
//! (`docs/analysis/key-frame-study-2026-11-21.md`): what a hindsight
//! measurement of each key cell's reuse needs, and the map such a
//! measurement hands back.
//!
//! - [`CellAnalysis`]: the analysis of the frame just coded per 8x8 luma
//!   cell (its sum of squared deviations, the 8x8 motion search's vector
//!   and SAD), read out after every frame (`nanocodec encode
//!   --analysis-log`). An offline pass propagates the frames' reuse back to
//!   the key along the vectors, as MB-tree and TPL do with a lookahead.
//! - A key offset map ([`crate::Encoder::set_next_key_offsets`], `nanocodec
//!   encode --key-offsets`): QP offsets per 8x8 cell imposed on the next key
//!   frame on top of the block AQ terms, budgeted by rate control like any
//!   block offset.
//!
//! Both are oracles for measuring an allocation, not controls: nothing in
//! the encoder writes or reads them unless a caller does, and streams are
//! unchanged without them.

use crate::aq::bit_weight_of;

/// log2 of the analysis cell's side, luma samples (8x8).
const CELL_LOG2: u8 = 3;
use crate::qp_cadence::QP_UNITS_PER_OCTAVE;
use nc_analysis::FrameAnalysis;
use nc_analysis::preanalysis::PreAnalysis;

/// One 8x8 luma cell of [`CellAnalysis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnalysisCell {
    /// Sum of squared deviations from the cell's mean (its intra activity).
    pub sum_sq_dev: u32,
    /// SAD of the 8x8 motion search's best match (`None` on a frame without
    /// motion analysis: a key, the first frame).
    pub motion_sad: Option<u32>,
    /// The best match's vector, in luma samples (zero without motion).
    pub mv: (i16, i16),
}

/// The analysis of one frame per 8x8 luma cell, in raster order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellAnalysis {
    /// Cells per row.
    pub cols: usize,
    /// Rows of cells.
    pub rows: usize,
    /// `cols * rows` cells.
    pub cells: Vec<AnalysisCell>,
}

impl CellAnalysis {
    /// Read `analysis` out per cell. The motion field is the 8x8 one, on
    /// the same cell grid as the pre-analysis.
    #[must_use]
    pub fn of(analysis: &FrameAnalysis) -> Self {
        let pre = analysis.pre();
        // Residual: each block's best match against the reference.
        let mut found = analysis.residual().block_rows().map(Iterator::flatten);
        let cells = pre
            .block_moments()
            .map(|b| {
                let motion = found.as_mut().and_then(Iterator::next);
                AnalysisCell {
                    sum_sq_dev: b.sum_sq_dev,
                    motion_sad: motion.map(|m| m.sad().luma()),
                    mv: motion.map_or((0, 0), |m| (m.mv.x, m.mv.y)),
                }
            })
            .collect();
        Self {
            cols: pre.cols(),
            rows: pre.rows(),
            cells,
        }
    }
}

/// `offsets` (the block AQ terms' unclamped offsets of every cell, if any)
/// plus a key offset map `map` of the same cells, QP units. Offsets of
/// another length are none (the reuse term before it has measured cells
/// hands an empty slice, which block AQ ignores too).
#[must_use]
pub(crate) fn with_key_map(offsets: Option<&[f64]>, map: &[f64]) -> Vec<f64> {
    match offsets {
        Some(offsets) if offsets.len() == map.len() => {
            offsets.iter().zip(map).map(|(a, b)| a + b).collect()
        }
        _ => map.to_vec(),
    }
}

/// `combined` (one offset per cell of `pre`, QP units: the controller's
/// map, `controller`, plus the oracle's) shifted by the one constant that
/// gives it the predicted bits of `controller` alone (a uniform zero map
/// when `None`). A plugged controller prices only its own map, so the
/// oracle moves bits between the key's cells and leaves the key's size to
/// the controller, as the legacy controller budgeted it among its block
/// offsets. Centring against the controller's map, not a zero one, matters
/// where that map is not uniform: cells it already made finer carry more
/// of the bits (review 2026-12-07: a -12 oracle on the half a controller
/// had made 12 finer moved the key's effective step from 6.39 to 4.75 at
/// the same base step).
pub(crate) fn make_bits_neutral(
    combined: &mut [f64],
    controller: Option<&[f64]>,
    pre: &PreAnalysis,
    square_log2: u8,
) {
    let before = predicted_bits(controller, pre, square_log2);
    let after = predicted_bits(Some(combined), pre, square_log2);
    if before <= 0. || after <= 0. {
        return;
    }
    // A constant shift moves every pooled square's offset by itself, so the
    // prediction scales by `2^(-shift / 6)`: solved in closed form.
    let shift = QP_UNITS_PER_OCTAVE * (after / before).log2();
    for offset in combined {
        *offset += shift;
    }
}

/// The predicted bits (relative units) of coding `pre` at the offsets
/// `map` (`None`: zero), as the encoder codes a map: each quantizer square
/// of side `2^square_log2` samples at the mean offset of its cells
/// (`BlockMap::squares`), its bits its cells' summed weight (`aq.rs`
/// `bit_weight`) at a cost inverse to its step, as the encoder reports a
/// coding's effective step (`Attempt::effective_step`).
fn predicted_bits(map: Option<&[f64]>, pre: &PreAnalysis, square_log2: u8) -> f64 {
    let Some(map) = map else {
        return pre.residual_weight_sum();
    };
    let (cols, rows) = (pre.cols(), pre.rows());
    let side = 1usize << square_log2.saturating_sub(CELL_LOG2);
    let mut bits = 0.;
    for top in (0..rows).step_by(side) {
        for left in (0..cols).step_by(side) {
            let (mut weight, mut sum, mut count) = (0., 0., 0.);
            for row in top..(top + side).min(rows) {
                let cells = row * cols + left..row * cols + (left + side).min(cols);
                for (cell, &offset) in cells.clone().zip(&map[cells]) {
                    weight += f64::from(bit_weight_of(pre, cell));
                    sum += offset;
                    count += 1.;
                }
            }
            bits += weight * (-sum / count / QP_UNITS_PER_OCTAVE).exp2();
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_map_adds_to_the_terms_offsets() {
        assert_eq!(with_key_map(None, &[1., -2.]), vec![1., -2.]);
        assert_eq!(with_key_map(Some(&[0.5, 0.5]), &[1., -2.]), vec![1.5, -1.5]);
        assert_eq!(with_key_map(Some(&[]), &[1., -2.]), vec![1., -2.]);
    }
}
