//! Zero-centred block concentration: the shared core of the terms that move
//! a picture's bits between its cells at about no change in its total,
//! base-MC concentration (`base_mc.rs`) and key AQ (`key_aq.rs`). Each term
//! gives every cell a weight in 0..1 (how much its bits buy later
//! pictures); a cell is coded finer by its weight's excess over the
//! picture's mean weight, coarser by its shortfall. The deltas are pooled on
//! the codec's block-quantizer squares, centred, clamped and put on the
//! codec's offset grid, in that order, as the encoder's block planner
//! (`aq.rs`) pools its own maps, so that one implementation serves it and
//! every controller.

use crate::rate_control::block_terms::pool::pool_units;

/// log2 of a cell's side, luma samples.
const CELL_LOG2: u8 = 3;
/// Luma samples of a cell (8x8).
const CELL_SAMPLES: f64 = 64.;
/// The camera motion (px/frame) up to which a term keeps its whole
/// strength, and the scale of its decay past it: under a moving camera
/// little of a picture is re-used in place, so concentrating buys less.
const CAMERA_SHOULDER: f64 = 1.;
const CAMERA_SCALE: f64 = 2.;
/// The least strength (QP units, after the camera decay) worth planning.
const MIN_STRENGTH_QP: f64 = 0.25;
/// The least per-cell delta (QP units) kept before pooling.
const MIN_DELTA_QP: f64 = 0.1;
/// A centred offset this small (QP units) is left out of the map.
const CENTRED_EPSILON: f64 = 1e-6;
/// Below this standard deviation (sample levels) a cell is flat: it counts
/// as predicted only where its match error is at most
/// [`FLAT_MATCH_ERROR`] (a ratio to a tiny deviation means nothing).
const FLAT_SIGMA: f64 = 4.;
/// The mean absolute match error (sample levels) a flat cell may have and
/// still count as predicted.
const FLAT_MATCH_ERROR: f64 = 1.;
/// The prediction goodness at which a cell's weight starts, and the span
/// over which it rises to 1 (0.50 to 0.85).
const GOODNESS_FROM: f64 = 0.5;
const GOODNESS_SPAN: f64 = 0.35;

/// How far a term's centred offsets may go, QP units, and the codec's grid
/// for them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bounds {
    /// The most a cell may be coded finer (`rate.aq_max_offset`).
    pub finer: f64,
    /// The most a cell may be coded coarser.
    pub coarser: f64,
    /// The grid the offsets are rounded to where the codec codes only a few
    /// distinct offsets a picture (`aq.rs` `heuristic_offset_step`).
    pub step: Option<f64>,
}

/// The term's strength `strength_qp` at camera motion `camera_motion`
/// (px/frame); `None` where it is too weak to plan.
pub(crate) fn strength_at(strength_qp: f64, camera_motion: f64) -> Option<f64> {
    let decay = (-(camera_motion - CAMERA_SHOULDER).max(0.) / CAMERA_SCALE).exp();
    let strength = strength_qp * decay;
    (strength_qp > 0. && strength >= MIN_STRENGTH_QP).then_some(strength)
}

/// How well a cell of squared-deviation sum `variance_sum` is predicted at
/// a mean absolute match error `match_error` (sample levels), as a weight
/// in 0..1: its prediction goodness (`1 - error / sigma`) from
/// [`GOODNESS_FROM`] over [`GOODNESS_SPAN`].
pub(crate) fn match_weight(variance_sum: u32, match_error: f64) -> f64 {
    let sigma = (f64::from(variance_sum) / CELL_SAMPLES).sqrt();
    let good = if sigma < FLAT_SIGMA {
        if match_error <= FLAT_MATCH_ERROR {
            1.
        } else {
            0.
        }
    } else {
        (1. - match_error / sigma).clamp(0., 1.)
    };
    ((good - GOODNESS_FROM) / GOODNESS_SPAN).clamp(0., 1.)
}

/// The core's scratch and its last centred map.
#[derive(Debug, Default, Clone)]
pub(crate) struct Concentration {
    map: Vec<f64>,
}

impl Concentration {
    /// Concentrate at `strength` (QP units, [`strength_at`]) by `weights`,
    /// one per cell of a grid `cols` cells wide in raster order, on block
    /// quantizer squares `1 << unit_log2` samples wide, within `bounds`;
    /// `accepts` may refuse the picture by its mean weight. Returns the
    /// centred map (QP units per cell, 0 where it offsets nothing); `None`
    /// where it offsets no cell.
    pub fn plan(
        &mut self,
        strength: f64,
        weights: impl ExactSizeIterator<Item = f64>,
        (cols, unit_log2): (usize, u8),
        bounds: Bounds,
        accepts: impl FnOnce(f64) -> bool,
    ) -> Option<&[f64]> {
        let map = &mut self.map;
        map.clear();
        let cells = weights.len();
        if cells == 0 || cols == 0 {
            return None;
        }
        let mut sum = 0.;
        map.extend(weights.inspect(|&weight| sum += weight));
        let mean = sum / cells as f64;
        if !accepts(mean) {
            return None;
        }
        let mut any = false;
        for value in map.iter_mut() {
            let delta = -strength * (*value - mean);
            *value = if delta.abs() >= MIN_DELTA_QP {
                any = true;
                delta
            } else {
                0.
            };
        }
        if !any {
            return None;
        }
        if unit_log2 > CELL_LOG2 {
            pool_units(map, cols, unit_log2);
        }
        let mean = map.iter().sum::<f64>() / cells as f64;
        for value in map.iter_mut() {
            let clamped = (*value - mean).clamp(-bounds.finer, bounds.coarser);
            let centred = bounds
                .step
                .map_or(clamped, |step| (clamped / step).round() * step);
            *value = if centred.abs() > CENTRED_EPSILON {
                centred
            } else {
                0.
            };
        }
        Some(map)
    }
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
    fn weighted_cells_go_finer_about_the_mean() {
        let mut core = Concentration::default();
        let map = core
            .plan(4., [1., 0.].into_iter(), (2, CELL_LOG2), BOUNDS, |_| true)
            .unwrap();
        assert_eq!(map, [-2., 2.]);
    }

    #[test]
    fn a_uniform_or_refused_picture_offsets_nothing() {
        let mut core = Concentration::default();
        let uniform = [0.5; 4].into_iter();
        assert!(
            core.plan(4., uniform, (2, CELL_LOG2), BOUNDS, |_| true)
                .is_none()
        );
        let refused = [1., 0.].into_iter();
        assert!(
            core.plan(4., refused, (2, CELL_LOG2), BOUNDS, |_| false)
                .is_none()
        );
    }

    #[test]
    fn a_moving_camera_weakens_the_term() {
        assert_eq!(strength_at(4., 0.), Some(4.));
        assert!(strength_at(4., 3.).unwrap() < 4.);
        assert_eq!(strength_at(4., 20.), None);
        assert_eq!(strength_at(0., 0.), None);
    }
}
