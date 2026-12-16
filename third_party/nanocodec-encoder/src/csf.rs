//! Contrast-sensitivity (CSF) weights by scan position: the psychovisual
//! frequency tilt of the trellis (`quant.trellis_csf`, `trellis.rs`) of every
//! codec. (The rate trim's tilt, `quant.rd_trim_csf`, was never shipped and
//! was removed 2026-12-03.)
//!
//! The eye resolves low spatial frequencies best (the contrast sensitivity
//! function; Mannos and Sakrison, "The effects of a visual fidelity criterion
//! on the encoding of images", IEEE Trans. IT 1974). Weighting a candidate
//! level's distortion by a falling function of its scan position keeps the
//! first AC coefficients (structure, which MS-SSIM and VMAF reward) and lets
//! the high-frequency tail go cheaper, at no syntax cost. The scan position
//! stands in for frequency in every block size: the weight is a smooth
//! power law in it, `(e^PIVOT / pos)^(SLOPE · tilt)`, clamped. DC (position 0)
//! keeps weight 1, so the block mean is priced as before.

use crate::trellis::Candidates;

/// Scan positions with their own weight: a 32x32 block's, the most any codec
/// codes (64-point transforms code only their low 32x32 quarter). Later
/// positions share the last weight.
const MAX_SCAN_POSITIONS: usize = 1024;
/// `ln` of the scan position whose weight is 1 (position e² ≈ 7.4): the
/// first seven AC positions weigh more, every later one less.
const PIVOT_LN_POSITION: f64 = 2.0;
/// Weight exponent per unit of `ln` position at tilt 1: the weight falls as
/// `pos^(-1/4)`, about 0.84x per doubling of the position (tilt 0.5, the
/// screened value, 0.92x).
const SLOPE: f64 = 0.25;
/// Bounds on a weight: past them the tilt would price a level's distortion
/// as negligible (or dominant) whatever λ says.
const MIN_WEIGHT: f64 = 0.4;
const MAX_WEIGHT: f64 = 2.0;

/// The weight of scan position `scan_index` at `tilt` (1 at DC and while
/// the tilt is 0 or less). One `exp`: the trellis, which weighs every
/// candidate, keeps a [`CsfWeights`] table of it.
#[must_use]
pub fn csf_weight(tilt: f32, scan_index: usize) -> f32 {
    if tilt <= 0.0 || scan_index == 0 {
        return 1.0;
    }
    let ln_pos = (scan_index.min(MAX_SCAN_POSITIONS - 1) as f64).ln();
    ((PIVOT_LN_POSITION - ln_pos) * SLOPE * f64::from(tilt))
        .exp()
        .clamp(MIN_WEIGHT, MAX_WEIGHT) as f32
}

/// The weights of one tilt by scan position; empty (every weight 1) while
/// the tilt is 0. Built once per tilt: no transcendental in a block's loop.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CsfWeights {
    tilt: f32,
    weights: Vec<f32>,
}

impl CsfWeights {
    /// The weights of `tilt` (0 or less: off).
    #[must_use]
    pub fn new(tilt: f32) -> Self {
        if tilt <= 0.0 {
            return Self::default();
        }
        let weights = (0..MAX_SCAN_POSITIONS)
            .map(|pos| csf_weight(tilt, pos))
            .collect();
        Self { tilt, weights }
    }

    /// Whether every weight is 1.
    #[must_use]
    pub fn is_off(&self) -> bool {
        self.weights.is_empty()
    }

    /// The weight of scan position `scan_index`.
    #[inline]
    #[must_use]
    pub fn weight(&self, scan_index: usize) -> f32 {
        match self.weights.last() {
            Some(&last) => self.weights.get(scan_index).copied().unwrap_or(last),
            None => 1.0,
        }
    }

    /// Weights the distortion of `candidates` (one per scan position, DC
    /// first) in place, rebuilding the table first if `tilt` differs from
    /// the one it holds (a codec's trellis keeps one table and is handed the
    /// tilt per block).
    pub fn weigh_candidates(&mut self, tilt: f32, candidates: &mut [Candidates]) {
        if tilt.to_bits() != self.tilt.to_bits() {
            *self = Self::new(tilt);
        }
        if self.is_off() {
            return;
        }
        for (cands, &w) in candidates.iter_mut().zip(&self.weights).skip(1) {
            for d in &mut cands.distortion {
                *d *= w;
            }
        }
        if let Some(&last) = self.weights.last() {
            for cands in candidates.iter_mut().skip(MAX_SCAN_POSITIONS) {
                for d in &mut cands.distortion {
                    *d *= last;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_tilt_is_flat_and_dc_is_never_weighted() {
        let off = CsfWeights::new(0.0);
        assert!(off.is_off());
        assert_eq!(off.weight(5), 1.0);
        let on = CsfWeights::new(0.5);
        assert_eq!(on.weight(0), 1.0);
    }

    #[test]
    fn weights_fall_through_one_at_the_pivot_and_stay_clamped() {
        let w = CsfWeights::new(0.5);
        assert!(w.weight(1) > 1.0 && w.weight(7) > 1.0 && w.weight(8) < 1.0);
        assert!((2..MAX_SCAN_POSITIONS).all(|p| w.weight(p) <= w.weight(p - 1)));
        let steep = CsfWeights::new(2.0);
        assert_eq!(steep.weight(MAX_SCAN_POSITIONS + 10), MIN_WEIGHT as f32);
    }

    #[test]
    fn candidates_are_weighted_after_dc() {
        let mut csf = CsfWeights::default();
        let mut cands = vec![
            Candidates {
                levels: [1, 0, 0],
                distortion: [4.0, 4.0, 4.0],
                count: 2,
            };
            3
        ];
        csf.weigh_candidates(0.5, &mut cands);
        assert_eq!(cands[0].distortion, [4.0; 3]);
        assert_eq!(cands[2].distortion[0], 4.0 * csf.weight(2));
    }
}
