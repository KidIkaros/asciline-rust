//! A sparse per-cell offset map pooled onto the codec's block-quantizer
//! squares: the one pooling every controller's reuse offsets and the
//! encoder's own block planner (`aq.rs` `BlockAq::plan_reuse_only`) go through, so a
//! controller can read its map as the encoder will code it; a dense
//! map pooled onto them square by square ([`pool_units`]); and the
//! composition of several terms, each pooled on its own and summed in
//! order ([`add_term`], [`add_pooled_term`]), as the encoder's block planner
//! and a controller composing the shared terms both build a map.

/// log2 of a cell's side, luma samples.
const CELL_LOG2: u8 = 3;

/// Pool `map` (QP units per cell on a grid `cols` cells wide) onto squares
/// of `side` x `side` cells: every square holding a non-zero cell takes the
/// plain mean of its cells in `pooled` (which holds zeros wherever this
/// writes), and its cells are appended to `cells`, square by square in the
/// order of each square's first non-zero cell, row by row within it. A
/// square whose mean is 0 (offsets that cancel, a held and a refined cell)
/// carries nothing. `nonzero` lists the map's non-zero cells in ascending
/// order (a sparse map's own list, or a scan of a dense one).
pub(crate) fn pool_squares(
    map: &[f64],
    nonzero: impl IntoIterator<Item = usize>,
    (cols, side): (usize, usize),
    (pooled, cells): (&mut [f64], &mut Vec<usize>),
) {
    let rows = map.len() / cols.max(1);
    for cell in nonzero {
        if pooled[cell] != 0. {
            // Its square is pooled already.
            continue;
        }
        let (row0, col0) = ((cell / cols) / side * side, (cell % cols) / side * side);
        let (row1, col1) = ((row0 + side).min(rows), (col0 + side).min(cols));
        let index = |row: usize, col: usize| row * cols + col;
        let sum: f64 = (row0..row1)
            .flat_map(|row| (col0..col1).map(move |col| (row, col)))
            .map(|(row, col)| map[index(row, col)])
            .sum();
        let mean = sum / ((row1 - row0) * (col1 - col0)) as f64;
        if mean == 0. {
            continue;
        }
        for row in row0..row1 {
            pooled[index(row, col0)..index(row, col1)].fill(mean);
            cells.extend(index(row, col0)..index(row, col1));
        }
    }
}

/// Give every cell of the `cols`-wide grid `values` the mean of its aligned
/// `1 << unit_log2` quantizer square (the cells of it inside the picture),
/// so each leaf and each cell of rate control's estimate carries the offset
/// the codec can code there.
pub(crate) fn pool_units(values: &mut [f64], cols: usize, unit_log2: u8) {
    let rows = values.len() / cols;
    let side = 1usize << (unit_log2 - CELL_LOG2);
    for row0 in (0..rows).step_by(side) {
        // A band of all-zero offsets pools to itself: the reuse term's few
        // refined cells leave nearly every band so (pooling them all cost
        // ~17 instructions per cell on every frame it refines anything).
        let band = row0 * cols..(row0 + side).min(rows) * cols;
        if values[band].iter().all(|&v| v == 0.) {
            continue;
        }
        for col0 in (0..cols).step_by(side) {
            let (row1, col1) = ((row0 + side).min(rows), (col0 + side).min(cols));
            let index = |row: usize, col: usize| row * cols + col;
            let sum: f64 = (row0..row1)
                .flat_map(|row| (col0..col1).map(move |col| (row, col)))
                .map(|(row, col)| values[index(row, col)])
                .sum();
            let mean = sum / ((row1 - row0) * (col1 - col0)) as f64;
            for row in row0..row1 {
                values[index(row, col0)..index(row, col1)].fill(mean);
            }
        }
    }
}

/// Add the term `values` (one per cell of the `cols`-wide grid), pooled per
/// `1 << unit_log2` quantizer square and then rounded to `step` (0: none),
/// to `offset`; the first term present is built in `offset` itself, a
/// later one in `scratch`.
pub(crate) fn add_term(
    (offset, scratch): (&mut Vec<f64>, &mut Vec<f64>),
    values: &[f64],
    (cols, unit_log2): (usize, u8),
    step: f64,
) {
    let first = offset.is_empty();
    let term = if first { &mut *offset } else { &mut *scratch };
    term.clear();
    term.extend_from_slice(values);
    if unit_log2 > CELL_LOG2 {
        pool_nonzero(term, cols, unit_log2);
    }
    if step > 0. {
        for value in term.iter_mut() {
            *value = (*value / step).round() * step;
        }
    }
    if !first {
        for (offset, &value) in offset.iter_mut().zip(scratch.iter()) {
            *offset += value;
        }
    }
}

/// [`add_term`] for a dense term (layer propagation's: nearly every cell
/// set) in two streaming passes per band of quantizer squares: each
/// square's cells of `values` summed into `sums` (scratch) row by row, so
/// in the order [`add_term`] sums them (from -0, as `Iterator::sum`), then
/// its mean, rounded to `step` (0: none), written to its cells of `offset`
/// (the first term) or added to them. No copy of the term and no scratch
/// map. A square of zeros pools to zero as an all-zero band does there
/// (the values are offsets of one sign, so no zero's sign differs).
pub(crate) fn add_pooled_term(
    (offset, sums): (&mut Vec<f64>, &mut Vec<f64>),
    values: &[f64],
    (cols, unit_log2): (usize, u8),
    step: f64,
) {
    let first = offset.is_empty();
    if first {
        offset.resize(values.len(), 0.);
    }
    let rows = values.len() / cols.max(1);
    let shift = unit_log2.saturating_sub(CELL_LOG2);
    let side = 1usize << shift;
    let squares = cols.div_ceil(side);
    for row0 in (0..rows).step_by(side) {
        let row1 = (row0 + side).min(rows);
        sums.clear();
        sums.resize(squares, -0.);
        for row in row0..row1 {
            for (col, &value) in values[row * cols..(row + 1) * cols].iter().enumerate() {
                sums[col >> shift] += value;
            }
        }
        // Each square's mean, rounded, in place of its sum.
        let height = row1 - row0;
        for (square, sum) in sums.iter_mut().enumerate() {
            let width = (cols - square * side).min(side);
            let mean = *sum / (height * width) as f64;
            *sum = if step > 0. {
                (mean / step).round() * step
            } else {
                mean
            };
        }
        for row in row0..row1 {
            let cells = &mut offset[row * cols..(row + 1) * cols];
            for (col, cell) in cells.iter_mut().enumerate() {
                let value = sums[col >> shift];
                if first {
                    *cell = value;
                } else {
                    *cell += value;
                }
            }
        }
    }
}

/// [`pool_units`], skipping a map whose offsets are all zero (it pools to
/// itself).
pub(crate) fn pool_nonzero(values: &mut [f64], cols: usize, unit_log2: u8) {
    if values.iter().any(|&v| v != 0.) {
        pool_units(values, cols, unit_log2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squares_take_their_cells_mean_in_first_cell_order() {
        // A 4x2 grid in 2x2 squares: the right square holds -4 and +4
        // (cancelling), the left one -8 in one cell.
        let map = [0., -8., -4., 0., 0., 0., 4., 0.];
        let mut pooled = [0.; 8];
        let mut cells = Vec::new();
        let nonzero = (0..map.len()).filter(|&cell| map[cell] != 0.);
        pool_squares(&map, nonzero, (4, 2), (&mut pooled, &mut cells));
        assert_eq!(pooled, [-2., -2., 0., 0., -2., -2., 0., 0.]);
        assert_eq!(cells, [0, 1, 4, 5]);
    }
}
