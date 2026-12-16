//! The first-key refinement term: on the inter picture planned to refine
//! the stream's first key, each cell is coded finer by how well the scene
//! predicts it from its own motion, so the detail the key lost is re-sent
//! where later pictures will copy it. The map is pooled on the codec's
//! block-quantizer squares and centred; its mean is the frame step's shift,
//! which keeps the picture's bits about where its plan put them.
//!
//! One implementation for any controller, from the facts every controller
//! is lent: each cell's sum of squared deviations
//! (`CellView::variance_sum`) and its scene motion (`SceneCells`). Which
//! picture refines, and how far, is the controller's
//! (`LevelEngine::first_key_mc_block_refine`).

use crate::input_moments::LUMA_SAD_PER_LEVEL_SAD;
use crate::rate_control::block_terms::pool::pool_units;

/// log2 of a cell's side, luma samples.
const CELL_LOG2: u8 = 3;
/// Luma samples of a cell (8x8).
const CELL_SAMPLES: f64 = 64.;
/// Below this standard deviation (sample levels) a cell is flat: it counts
/// as predicted only where its match error is at most
/// [`FLAT_MATCH_ERROR`].
const FLAT_SIGMA: f64 = 4.;
/// The mean absolute match error (sample levels) a flat cell may have and
/// still count as predicted.
const FLAT_MATCH_ERROR: f64 = 1.;
/// The camera motion (px/frame) above which the split schedule's first
/// pass refines nothing, and a cell's `|mv|` (px) above which that pass
/// skips it: the first pass takes only certain zero-vector cells.
const FIRST_PASS_STILL: f64 = 0.5;
/// The least refinement (QP units) worth coding, for a cell and for the
/// picture as a whole.
const MIN_REFINE_QP: f64 = 0.1;
/// A centred offset this small (QP units) is left out of the map.
const CENTRED_EPSILON: f64 = 1e-6;

/// What one picture refining the first key does, as the controller plans
/// it (`LevelEngine::first_key_mc_block_refine` from
/// `rate.first_key_refine_*`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FirstKeyRefine {
    /// QP units finer than the frame's quantizer a fully weighted block is
    /// coded at.
    pub refine_qp: f64,
    /// Motion-compensation goodness at which a block's weight starts (0)
    /// and is full (1).
    pub from: f64,
    pub full: f64,
    /// A block's `|mv|` (px) above which its weight decays, and the decay's
    /// scale (0: none).
    pub mv_shoulder: f64,
    pub mv_scale: f64,
    /// Camera motion (px/frame) above which every weight decays, and the
    /// decay's scale (0: none).
    pub cam_shoulder: f64,
    pub cam_scale: f64,
    /// The camera motion measured since the key.
    pub camera_motion: f64,
    /// `0` single-shot; `1` split, first picture (certain zero-vector
    /// blocks only, recorded); `2` split, second picture (skips the blocks
    /// of 1).
    pub pass: u8,
}

/// One cell's facts the term reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RefineCell {
    /// The sum of squared deviations of its luma samples from their mean.
    pub variance_sum: u32,
    /// Its scene motion vector, whole luma samples.
    pub vector: (i16, i16),
    /// Its SAD at that vector on the half-resolution level, sample levels.
    pub sad: u64,
}

/// The term's state: the cells the split schedule's first pass refined,
/// and the centred map of the last picture planned.
#[derive(Debug, Default)]
pub(crate) struct FirstKeyRefinement {
    first_pass: Vec<bool>,
    centred: Vec<f64>,
}

impl FirstKeyRefinement {
    /// Plan `plan` on a picture of `cells` cells on a grid `cols` wide,
    /// whose block quantizers are `1 << unit_log2` luma samples square;
    /// `cell` gives each cell's facts. Returns the frame step's shift
    /// (QP units, the map's mean before centring, negative for finer)
    /// with the centred map in [`Self::centred`]; `None` where nothing
    /// refines.
    pub fn plan(
        &mut self,
        plan: &FirstKeyRefine,
        (cells, cols, unit_log2): (usize, usize, u8),
        cell: impl Fn(usize) -> RefineCell,
    ) -> Option<f64> {
        let FirstKeyRefine {
            refine_qp,
            from,
            full,
            mv_shoulder,
            mv_scale,
            cam_shoulder,
            cam_scale,
            camera_motion,
            pass,
        } = *plan;
        if cells == 0 || cols == 0 || refine_qp <= 0. {
            return None;
        }
        if pass == 1 {
            self.first_pass.clear();
            self.first_pass.resize(cells, false);
            if camera_motion > FIRST_PASS_STILL {
                return None;
            }
        }
        let cam_decay = decay(camera_motion, cam_shoulder, cam_scale);
        if cam_decay * refine_qp < MIN_REFINE_QP {
            return None;
        }
        let span = full - from;
        let refine = &mut self.centred;
        refine.clear();
        refine.resize(cells, 0.);
        let mut any = false;
        for (index, out) in refine.iter_mut().enumerate() {
            if pass == 2 && self.first_pass.get(index).copied().unwrap_or(false) {
                continue;
            }
            let facts = cell(index);
            let mv_mag = f64::from(facts.vector.0).hypot(f64::from(facts.vector.1));
            if pass == 1 && mv_mag > FIRST_PASS_STILL {
                continue;
            }
            let sigma = (f64::from(facts.variance_sum) / CELL_SAMPLES).sqrt();
            let match_error = f64::from(LUMA_SAD_PER_LEVEL_SAD) * facts.sad as f64 / CELL_SAMPLES;
            let good = if sigma < FLAT_SIGMA {
                if match_error <= FLAT_MATCH_ERROR {
                    1.
                } else {
                    0.
                }
            } else {
                (1. - match_error / sigma).clamp(0., 1.)
            };
            if pass == 1 && good < full {
                continue;
            }
            let mc_weight = if span > 0. {
                ((good - from) / span).clamp(0., 1.)
            } else if good >= full {
                1.
            } else {
                0.
            };
            let weight = mc_weight * decay(mv_mag, mv_shoulder, mv_scale) * cam_decay;
            if weight * refine_qp >= MIN_REFINE_QP {
                *out = -refine_qp * weight;
                any = true;
                if pass == 1 {
                    self.first_pass[index] = true;
                }
            }
        }
        if !any {
            return None;
        }
        if unit_log2 > CELL_LOG2 {
            pool_units(refine, cols, unit_log2);
        }
        let mean = refine.iter().sum::<f64>() / cells as f64;
        for offset in refine.iter_mut() {
            let centred = *offset - mean;
            *offset = if centred.abs() > CENTRED_EPSILON {
                centred
            } else {
                0.
            };
        }
        Some(-mean)
    }

    /// The last planned picture's centred map, QP units per cell (0 where
    /// it offsets nothing).
    pub fn centred(&self) -> &[f64] {
        &self.centred
    }
}

/// The weight left by `value` past `shoulder`, decaying with `scale` (0:
/// no decay).
fn decay(value: f64, shoulder: f64, scale: f64) -> f64 {
    if scale > 0. {
        (-(value - shoulder).max(0.) / scale).exp()
    } else {
        1.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(pass: u8) -> FirstKeyRefine {
        FirstKeyRefine {
            refine_qp: 6.,
            from: 0.2,
            full: 0.8,
            mv_shoulder: 0.,
            mv_scale: 0.,
            cam_shoulder: 0.,
            cam_scale: 0.,
            camera_motion: 0.,
            pass,
        }
    }

    #[test]
    fn well_predicted_cells_refine_and_the_map_is_centred() {
        // Two cells: one textured and perfectly predicted, one textured and
        // not predicted at all.
        let mut term = FirstKeyRefinement::default();
        let facts = |cell: usize| RefineCell {
            variance_sum: 64 * 100,
            vector: (0, 0),
            sad: if cell == 0 { 0 } else { 10_000 },
        };
        let shift = term.plan(&plan(0), (2, 2, CELL_LOG2), facts).unwrap();
        assert_eq!(shift, 3.);
        assert_eq!(term.centred(), [-3., 3.]);
    }

    #[test]
    fn the_second_pass_skips_the_first_pass_cells() {
        let mut term = FirstKeyRefinement::default();
        let facts = |_| RefineCell {
            variance_sum: 64 * 100,
            vector: (0, 0),
            sad: 0,
        };
        assert!(term.plan(&plan(1), (2, 2, CELL_LOG2), facts).is_some());
        assert_eq!(term.plan(&plan(2), (2, 2, CELL_LOG2), facts), None);
    }
}
