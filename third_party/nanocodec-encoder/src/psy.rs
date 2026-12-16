//! The psychovisual term of mode decisions (`decision.psy_strength`), shared
//! by the engine's inter ranking and any backend decision made on
//! predictions (AV2's interpolation filter choice).
//!
//! As x264/x265's psy-rd: a candidate whose prediction holds less (or more)
//! AC energy than the source pays `strength · |E(source) − E(prediction)|`,
//! with E a block's `n · variance` (its energy about its own mean). That is
//! in squared-error units, the same as the ranked distortion, so it adds to
//! a cost directly. Mean-removed residual distortion alone prefers smooth
//! predictions (sub-sample interpolation, smoothing filters, DC intra) that
//! blur texture; the term keeps candidates that preserve its energy.

use nc_analysis::preanalysis::PreAnalysis;
use nc_common::PlaneView;
use nc_dsp::{BlockSize, Dsp};

use crate::partition::Block;

/// SSIM contrast stability constant `C2 ≈ (0.03 * 255)^2 ≈ 58.5`, rounded to
/// 64.0 for variance-domain activity scaling (libaom `--tune=ssim` / rav1e
/// activity masking).
const ACTIVITY_FLOOR: f64 = 64.0;
/// Samples per 8x8 pre-analysis cell.
const CELL_SAMPLES: f64 = 64.0;
/// Lower and upper bounds on the per-block λ multiplier.
const LAMBDA_SCALE_MIN: f64 = 0.5;
const LAMBDA_SCALE_MAX: f64 = 2.0;

/// Per-frame spatial-activity λ map (`decision.ssim_rd_strength`): modulates
/// mode-decision λ per block from the pre-analysis 8x8 variances with zero
/// bitstream overhead. Taking the minimum cell scale across a block protects
/// sharp edges (whose flat side has low variance) while masking uniform busy
/// texture.
#[derive(Debug, Default)]
pub(crate) struct ActivityMap {
    cols: usize,
    rows: usize,
    cell_scale: Vec<f32>,
}

impl ActivityMap {
    /// Populate per-8x8-cell λ scales for one frame from `pre`.
    pub fn plan(&mut self, pre: &PreAnalysis, strength: f32) {
        let cells = pre.block_count();
        self.cols = pre.cols();
        self.rows = cells.checked_div(self.cols).unwrap_or(0);
        self.cell_scale.clear();
        if cells == 0 || strength <= 0.0 {
            return;
        }
        let strength = f64::from(strength);
        let mut sum_log = 0.0_f64;
        self.cell_scale.reserve(cells);
        for b in pre.block_moments() {
            let var = f64::from(b.sum_sq_dev) / CELL_SAMPLES;
            let log_act = (var + ACTIVITY_FLOOR).ln();
            sum_log += log_act;
            self.cell_scale.push(log_act as f32);
        }
        let mean_log = sum_log / cells as f64;
        for s in &mut self.cell_scale {
            let scale = ((f64::from(*s) - mean_log) * strength)
                .exp()
                .clamp(LAMBDA_SCALE_MIN, LAMBDA_SCALE_MAX);
            *s = scale as f32;
        }
    }

    /// Edge-preserving λ multiplier for `block`: the minimum 8x8 cell scale
    /// inside the block, or `1.0` when inactive.
    #[inline]
    #[must_use]
    pub fn block_scale(&self, block: &Block) -> f32 {
        if self.cell_scale.is_empty() || self.cols == 0 {
            return 1.0;
        }
        let c0 = (block.x >> 3).min(self.cols - 1);
        let r0 = (block.y >> 3).min(self.rows - 1);
        let c1 = ((block.x + block.width()).div_ceil(8)).min(self.cols);
        let r1 = ((block.y + block.height()).div_ceil(8)).min(self.rows);
        let mut min_scale = f32::INFINITY;
        for r in r0..r1 {
            let row = r * self.cols;
            for c in c0..c1 {
                min_scale = min_scale.min(self.cell_scale[row + c]);
            }
        }
        if min_scale.is_finite() {
            min_scale
        } else {
            1.0
        }
    }
}

/// `n · variance` of the `size` block `view` (at most 64x64): its AC energy.
#[must_use]
pub fn ac_energy(dsp: &Dsp, size: BlockSize, view: &PlaneView<'_>) -> u64 {
    let area = (size.width() * size.height()) as u32;
    u64::from(dsp.block_sums(size, view).n_variance(area))
}

/// The psychovisual penalty, in squared-error units, of a prediction with
/// AC energy `prediction_energy` for a source block with `source_energy`.
#[must_use]
pub fn psy_penalty(strength: f32, source_energy: u64, prediction_energy: u64) -> f32 {
    strength * (source_energy as f32 - prediction_energy as f32).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_is_the_variance_about_the_mean() {
        let dsp = Dsp::new();
        let size = BlockSize::new(8, 8).unwrap();
        let flat = [77u8; 64];
        let flat = PlaneView::new(&flat, 8, 8, 8).unwrap();
        assert_eq!(ac_energy(&dsp, size, &flat), 0);
        // Alternating 0/2: deviation 1 everywhere, energy 64.
        let alternating: Vec<u8> = (0..64)
            .map(|i| if (i + i / 8) % 2 == 0 { 0 } else { 2 })
            .collect();
        let alternating = PlaneView::new(&alternating, 8, 8, 8).unwrap();
        assert_eq!(ac_energy(&dsp, size, &alternating), 64);
        assert_eq!(psy_penalty(0.5, 64, 0), 32.0);
        assert_eq!(psy_penalty(0.5, 0, 64), 32.0);
    }
}
