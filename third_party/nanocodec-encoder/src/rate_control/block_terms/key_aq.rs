//! Key AQ (`rate.key_aq_qp`): on a key after the first, the cells that
//! persist (their reference leaves them in place, or they have been still
//! for a while) are coded finer and the changing ones coarser, at about no
//! change in the key's bits (`concentration.rs`): the pictures after the
//! key copy the persistent background, so its detail is worth more.
//!
//! One implementation, shared by the encoder's block planner
//! (`aq.rs` `BlockAq::apply_periodic_key_aq`) and any controller, from the
//! facts every controller is lent: each cell's sum of squared deviations
//! (`CellView::variance_sum`), its zero-vector SAD against the reference's
//! reconstruction (`CellView::zero_motion_sad`) and its still run
//! (`PictureCells::still_runs`), and the camera motion of the picture
//! before the key (the key's own is not measured against its reference).

use crate::rate_control::block_terms::concentration::{
    Bounds, Concentration, match_weight, strength_at,
};

/// Luma samples of a cell (8x8).
const CELL_SAMPLES: f64 = 64.;
/// The still run (pictures) at which a cell counts as wholly persistent.
const FULL_STILL_RUN: f64 = 8.;
/// The mean weights outside which a key is not concentrated: below, nearly
/// everything changed (a scene cut); above, the scene is uniformly static.
const MIN_MEAN_WEIGHT: f64 = 0.05;
const MAX_MEAN_WEIGHT: f64 = 0.95;
/// The most a cell is coded coarser (QP units): coarsening the changing
/// part of a key costs its quality at once, while the gain elsewhere comes
/// later.
pub(crate) const MAX_COARSER_QP: f64 = 2.;

/// One cell's facts the term reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PersistenceCell {
    /// The sum of squared deviations of its luma samples from their mean.
    pub variance_sum: u32,
    /// Its SAD against the reference's reconstruction at the zero vector,
    /// sample levels over its 64 samples (0 where not measured).
    pub zero_sad: u32,
    /// The pictures it has been still, saturating at 255.
    pub still_run: u8,
}

/// The term's scratch.
#[derive(Debug, Default, Clone)]
pub(crate) struct KeyAq {
    core: Concentration,
}

impl KeyAq {
    /// Plan a non-initial key of `cells` cells on a grid `cols` wide, with
    /// block quantizers `1 << unit_log2` samples square, at `strength_qp`
    /// (QP units, `rate.key_aq_qp`) within `bounds` and the previous
    /// picture's camera motion `camera_motion` (px/frame); `cell` gives
    /// each cell's facts. Returns the centred map, QP units per cell;
    /// `None` where it offsets nothing.
    pub fn plan(
        &mut self,
        (strength_qp, bounds): (f64, Bounds),
        camera_motion: f64,
        (cells, cols, unit_log2): (usize, usize, u8),
        cell: impl Fn(usize) -> PersistenceCell,
    ) -> Option<&[f64]> {
        let strength = strength_at(strength_qp, camera_motion)?;
        let weights = (0..cells).map(|index| weight(cell(index)));
        let accepts = |mean: f64| (MIN_MEAN_WEIGHT..=MAX_MEAN_WEIGHT).contains(&mean);
        self.core
            .plan(strength, weights, (cols, unit_log2), bounds, accepts)
    }
}

/// A cell's weight: the larger of how well its reference predicts it in
/// place and how long it has been still. The scene's change was tried in
/// place of the reference's prediction and ranked marginally worse on long
/// windows (HEVC medium, key share 1/150: dJ +0.12 %, score +0.13 [-0.10,
/// +0.40]; 1/300: +0.08 %; 2026-12-03).
fn weight(facts: PersistenceCell) -> f64 {
    let match_error = f64::from(facts.zero_sad) / CELL_SAMPLES;
    let in_place = match_weight(facts.variance_sum, match_error);
    let still = (f64::from(facts.still_run) / FULL_STILL_RUN).clamp(0., 1.);
    in_place.max(still)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOUNDS: Bounds = Bounds {
        finer: 8.,
        coarser: MAX_COARSER_QP,
        step: None,
    };

    fn cell(zero_sad: u32, still_run: u8) -> PersistenceCell {
        PersistenceCell {
            variance_sum: 64 * 100,
            zero_sad,
            still_run,
        }
    }

    #[test]
    fn persistent_cells_go_finer_and_changing_ones_coarser_within_the_cap() {
        let cells = [
            cell(0, 0),
            cell(10_000, 0),
            cell(10_000, 8),
            cell(10_000, 0),
        ];
        let mut term = KeyAq::default();
        let map = term
            .plan((8., BOUNDS), 0., (4, 4, 3), |index| cells[index])
            .unwrap();
        assert_eq!(map, [-4., 2., -4., 2.]);
    }

    #[test]
    fn a_scene_cut_is_not_concentrated() {
        let mut term = KeyAq::default();
        let changed = |_| cell(10_000, 0);
        assert!(term.plan((8., BOUNDS), 0., (4, 4, 3), changed).is_none());
    }
}
