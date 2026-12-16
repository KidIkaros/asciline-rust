//! Buy finer residuals where an anchor's stable source disagrees with its
//! reconstruction. The remembered error is a spending signal at this location;
//! every offer still requires evidence from the current reference.

use super::super::api::{Grid8, PictureCells};
use crate::aq::bits_weight;

/// Both SAD grids cover an 8x8 luma cell, but the source comparison is
/// measured on 16 downsampled values and the reconstruction on 64.
const SAMPLES: u16 = 64;
const SOURCE_SCALE: u16 = 4;
const UNKNOWN: u16 = u16::MAX;

#[derive(Clone, Copy, Debug)]
struct History {
    best: u16,
    run: u32,
    last_refresh: u32,
}

impl Default for History {
    fn default() -> Self {
        Self {
            best: UNKNOWN,
            run: 0,
            last_refresh: 0,
        }
    }
}

impl History {
    fn needs_repair(self, error: u16) -> bool {
        self.best != UNKNOWN && error != UNKNOWN && error > self.best.saturating_add(2 * SAMPLES)
    }
}

/// Shares of the unrefined frame cost available from earned savings and
/// from the picture's full allowance, including bounded repair borrowing.
#[derive(Clone, Copy)]
pub(super) struct Allowance {
    pub(super) earned: f64,
    pub(super) total: f64,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Refinement {
    grid: Option<Grid8>,
    history: Vec<History>,
    /// Proposed observations become history only once the packet is kept.
    observed: Vec<u16>,
    pub(super) offsets: Vec<f32>,
    planned: bool,
}

impl Refinement {
    pub(super) fn plan(
        &mut self,
        blocks: PictureCells<'_>,
        base: f64,
        finest: f64,
        allowance: Allowance,
        elasticity: f64,
        frames_to_key: Option<u32>,
    ) -> f64 {
        let grid = blocks.grid;
        if self.grid != Some(grid) {
            self.history.clear();
            self.history.resize(grid.len(), History::default());
            self.grid = Some(grid);
        }
        self.observed.clear();
        self.offsets.clear();
        self.planned = true;
        let mut weight = 0.;
        let mut repair = 0.;
        let mut optional = 0.;
        for (cell, h) in self.history.iter().enumerate() {
            let sad = blocks.cells.zero_motion_sad(cell);
            let importance =
                bits_weight(sad.map_or_else(|| blocks.cells.variance_sum(cell) as f32, f32::from));
            weight += f64::from(importance);
            let stable = blocks.cells.is_static(cell) == Some(true);
            let error = sad
                .zip(blocks.cells.source_change_sad(cell))
                .filter(|_| stable && grid.visible_samples(cell) > 0)
                .map(|(recon, source)| recon.saturating_sub(source.saturating_mul(SOURCE_SCALE)));
            self.observed.push(error.unwrap_or(UNKNOWN));
            // Motion and source noise cannot be repaired by sending finer
            // coefficients for this location. A grossly damaged reference
            // merits a larger correction even immediately after a prior refresh.
            // A first static observation alone cannot distinguish a pause from
            // a persistent predictor. Count kept source observations, never trials.
            let run = h.run.saturating_add(1);
            let reuse = frames_to_key.map_or(run, |n| run.min(n.saturating_sub(1)));
            let offset: f32 = match error {
                _ if h.run == 0 || reuse == 0 => 0.,
                Some(e)
                    if h.last_refresh > 0
                        && run / 2 < h.last_refresh
                        && e <= h.best.saturating_add(2 * SAMPLES) =>
                {
                    0.
                }
                Some(e) if e >= 8 * SAMPLES => -2.,
                Some(e) if e >= 3 * SAMPLES => -1.,
                Some(e) if e >= SAMPLES => -0.5,
                _ => 0.,
            };
            // The same reuse price as the engine: step / sqrt(1 + reuse).
            // Round toward the less expensive of the map's three depths.
            let price = if reuse >= 15 {
                -2.
            } else if reuse >= 3 {
                -1.
            } else {
                -0.5
            };
            let offset = offset.max(price);
            // Where the predictor's actual step is known, paying to repeat
            // its precision cannot improve it. A frame-wide base step is
            // insufficient to establish that fact for a cell.
            let local_ref = blocks
                .reference_steps
                .and_then(|v| v.steps.get(cell).copied());
            let ratio = match offset {
                -2. => 0.25,
                -1. => 0.5,
                -0.5 => std::f64::consts::FRAC_1_SQRT_2,
                _ => 1.,
            };
            if offset < 0.
                && base > finest
                && local_ref
                    .is_none_or(|s| !s.is_finite() || (base * ratio).max(finest) < f64::from(s))
            {
                let increment = f64::from(importance) * (ratio.recip() - 1.);
                if error.is_some_and(|e| h.needs_repair(e)) {
                    repair += increment;
                } else {
                    optional += increment;
                }
                self.offsets.push(offset);
            } else {
                self.offsets.push(0.);
            }
        }
        self.price_offsets(weight, repair, optional, allowance, elasticity)
    }

    fn price_offsets(
        &mut self,
        weight: f64,
        repair: f64,
        optional: f64,
        allowance: Allowance,
        elasticity: f64,
    ) -> f64 {
        // In harmonic-step coordinates the contributions of cells add.
        // Spend earned bits on optional detail; only measured deterioration
        // may borrow from future pictures. Both draw on the same final cap.
        let capacity = |share: f64| (1. + share).powf(elasticity.recip()) - 1.;
        let weight = weight.max(1.);
        let optional = optional / weight;
        let paid = optional.min(capacity(allowance.earned));
        let demand = repair / weight + paid;
        if demand <= 0. || allowance.total <= 0. {
            self.offsets.clear();
            return 0.;
        }
        let scale = (capacity(allowance.total) / demand).min(1.);
        let optional_scale = if optional > 0. {
            scale * paid / optional
        } else {
            0.
        };
        if scale < 1. || paid < optional {
            let levels = |factor: f64| {
                [3., 1., std::f64::consts::SQRT_2 - 1.]
                    .map(|increment| -(1. + factor * increment).log2() as f32)
            };
            let repair_levels = levels(scale);
            let optional_levels = levels(optional_scale);
            for (i, offset) in self.offsets.iter_mut().enumerate() {
                let levels = if self.history[i].needs_repair(self.observed[i]) {
                    &repair_levels
                } else {
                    &optional_levels
                };
                *offset = match *offset {
                    -2. => levels[0],
                    -1. => levels[1],
                    -0.5 => levels[2],
                    _ => 0.,
                };
            }
        }
        ((1. + demand * scale).powf(elasticity) - 1.).min(allowance.total)
    }

    pub(super) fn kept(&mut self, refreshed: Option<&[bool]>) {
        if !self.planned {
            return;
        }
        self.planned = false;
        for (i, (h, &e)) in self.history.iter_mut().zip(&self.observed).enumerate() {
            if e == UNKNOWN {
                *h = History::default();
            } else {
                h.best = h.best.min(e);
                h.run = h.run.saturating_add(1);
                if refreshed.is_some_and(|v| v.get(i) == Some(&true)) {
                    h.last_refresh = h.run;
                    h.best = e;
                }
            }
        }
    }
}
