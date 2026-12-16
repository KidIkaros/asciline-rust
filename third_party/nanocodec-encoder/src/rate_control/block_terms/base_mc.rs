//! Base-MC concentration (`rate.base_mc_aq_qp`): on a cadence base picture,
//! the cells the scene predicts well from their own small motion are coded
//! finer and the unpredictable ones coarser, at about no change in the
//! picture's bits (`concentration.rs`): the pictures up to the next base
//! copy the first kind, so their detail is worth more there.
//!
//! One implementation, for any controller, from the facts every controller
//! is lent: each cell's sum of squared deviations (`CellView::variance_sum`)
//! and its scene motion (`SceneCells`), and the picture's camera motion
//! (`Complexity`). Which pictures it runs on is the caller's: the default
//! controller's cadence base pictures after [`BASE_MC_FIRST_FRAME`].

use crate::input_moments::LUMA_SAD_PER_LEVEL_SAD;
use crate::rate_control::block_terms::concentration::{
    Bounds, Concentration, match_weight, strength_at,
};
use crate::rate_control::block_terms::first_key::RefineCell;

/// The last frame without base-MC concentration: the key and the two
/// frames after it, which refine it (`first_key.rs`).
pub(crate) const BASE_MC_FIRST_FRAME: u64 = 2;

/// Luma samples of a cell (8x8).
const CELL_SAMPLES: f64 = 64.;
/// A cell's motion (px) up to which it keeps its whole weight, and the
/// scale of its decay past it: a moving cell's detail moves on, so its
/// successors re-use less of it in place.
const MOTION_SHOULDER: f64 = 1.;
const MOTION_SCALE: f64 = 3.;

/// The term at `strength_qp` (QP units, `rate.base_mc_aq_qp`) within
/// `bounds`, and its scratch.
#[derive(Debug, Default, Clone)]
pub(crate) struct BaseMcConcentration {
    core: Concentration,
}

impl BaseMcConcentration {
    /// Plan a base picture of `cells` cells on a grid `cols` wide, with
    /// block quantizers `1 << unit_log2` samples square, at camera motion
    /// `camera_motion` (px/frame); `cell` gives each cell's facts (its
    /// variance sum, scene vector and scene SAD, as the first-key
    /// refinement reads them). Returns the centred map, QP units per cell;
    /// `None` where it offsets nothing.
    pub fn plan(
        &mut self,
        (strength_qp, bounds): (f64, Bounds),
        camera_motion: f64,
        (cells, cols, unit_log2): (usize, usize, u8),
        cell: impl Fn(usize) -> RefineCell,
    ) -> Option<&[f64]> {
        let strength = strength_at(strength_qp, camera_motion)?;
        let weights = (0..cells).map(|index| weight(cell(index)));
        self.core
            .plan(strength, weights, (cols, unit_log2), bounds, |_| true)
    }
}

/// A cell's weight: how well its own motion predicts it (its scene SAD
/// against its deviation), less where it moves.
fn weight(facts: RefineCell) -> f64 {
    let match_error = f64::from(LUMA_SAD_PER_LEVEL_SAD) * facts.sad as f64 / CELL_SAMPLES;
    let (x, y) = (f64::from(facts.vector.0), f64::from(facts.vector.1));
    // Not `hypot`: the rounding the streams were tuned with.
    let motion = (x.powi(2) + y.powi(2)).sqrt();
    let decay = (-(motion - MOTION_SHOULDER).max(0.) / MOTION_SCALE).exp();
    match_weight(facts.variance_sum, match_error) * decay
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOUNDS: Bounds = Bounds {
        finer: 8.,
        coarser: 8.,
        step: None,
    };

    #[test]
    fn still_well_predicted_cells_go_finer_and_moving_ones_less() {
        let facts = |sad: u64, vector: (i16, i16)| RefineCell {
            variance_sum: 64 * 100,
            vector,
            sad,
        };
        let mut term = BaseMcConcentration::default();
        let cells = [facts(0, (0, 0)), facts(10_000, (0, 0))];
        let map = term
            .plan((4., BOUNDS), 0., (2, 2, 3), |cell| cells[cell])
            .unwrap();
        assert_eq!(map, [-2., 2.]);
        let moving = [facts(0, (8, 0)), facts(10_000, (0, 0))];
        let map = term
            .plan((4., BOUNDS), 0., (2, 2, 3), |cell| moving[cell])
            .unwrap();
        assert!(map[0] > -2. && map[0] < 0.);
        // A moving camera shuts the term off: its pictures are not copied
        // in place.
        let fast_camera = 10.;
        assert!(
            term.plan((4., BOUNDS), fast_camera, (2, 2, 3), |cell| cells[cell])
                .is_none()
        );
    }
}
