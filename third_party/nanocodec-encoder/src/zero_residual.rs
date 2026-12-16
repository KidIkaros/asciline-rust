//! Pre-transform detection of residuals that would quantise to zero, shared
//! by the codec backends.
//!
//! A backend that skips the forward transform for an inter block must guess
//! whether its residual would have coded anything. The test here compares the
//! residual with the quantiser in the units of an orthonormal 2-D DCT, where
//! energy is preserved (Parseval), so no transform is run:
//!
//! - the block's DC coefficient is exactly `sum / n` for an `n`-square block;
//! - the energy of the remaining (AC) coefficients is the mean-removed
//!   residual energy, which bounds every one of them.
//!
//! A residual that is mostly a DC offset is therefore judged by its DC alone
//! (cheap to code DC-only), and texture by its mean-removed energy. That
//! energy is split as in Cisco Thor's early-skip check
//! (`enc/encode_block.c`: `check_early_skip_sub_block`, which transforms 2x2
//! averages of each sub-block and compares every coefficient with a fraction
//! of the first quantiser level): the mean-removed energy of each 8x8
//! sub-block (local texture, which concentrates in few coefficients) and the
//! energy of the sub-block means around the block mean (smooth gradients
//! across the block, the low frequencies). Each part must stay below the
//! squared AC zero limit times `texture_scale`. With `texture_scale` = 1 and
//! one 8x8 sub-block the test is a proof up to the transform's integer
//! rounding; larger blocks and scales trade that guarantee for more skips
//! (energy spread over many coefficients rarely puts one above the limit).
//! libaom's `predict_skip_txfm` (`av1/encoder/tx_search.c`) uses the same
//! quantiser-relative idea with a per-pixel MSE gate and a transform pass.
//!
//! Thor: BSD-2-Clause, Cisco Systems; libaom: BSD-2-Clause, Alliance for Open
//! Media. Ideas only, reimplemented (see `THIRD_PARTY.md`).

use nc_common::PlaneView;
use nc_dsp::{Dsp, Variance};

/// Side of the sub-blocks whose texture is judged separately.
const SUB_BLOCK: usize = 8;
/// Sub-blocks along a row of the largest block (64 samples).
const MAX_SUB_BLOCKS_PER_ROW: usize = 64 / SUB_BLOCK;
/// Samples in a sub-block.
const SUB_BLOCK_AREA: i64 = (SUB_BLOCK * SUB_BLOCK) as i64;

/// The largest orthonormal-DCT coefficient magnitudes that still quantise to
/// zero, in residual sample units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZeroLimits {
    /// For the DC coefficient.
    pub dc: f32,
    /// For every AC coefficient.
    pub ac: f32,
}

/// True when the residual `src − pred` of an `n`-square block (`n` a
/// multiple of 8) would quantise to all zeros by the test in the module
/// docs, with the AC energy allowance scaled by `texture_scale` (≥ 1).
///
/// # Panics
///
/// If `n` is not a multiple of 8 or the views are smaller than `n`.
#[must_use]
pub fn residual_quantises_to_zero(
    dsp: &Dsp,
    n: usize,
    src: &PlaneView<'_>,
    pred: &PlaneView<'_>,
    limits: ZeroLimits,
    texture_scale: f32,
) -> bool {
    let scales = TextureScales {
        sub_block: texture_scale,
        gradient: texture_scale,
    };
    residual_quantises_to_zero_scaled(dsp, n, src, pred, limits, scales)
}

/// [`residual_quantises_to_zero`] given the residual's block statistics
/// `known` (its SSE and sum, already measured by the caller), which settle
/// most blocks without reading a sample: exact, the same answer as the
/// sample test.
///
/// - `|DC| = |sum| / n` is the test's own DC term: at or over its limit the
///   test fails whatever the texture.
/// - The block's mean-removed energy `E = sse − sum² / n²` is the sum of the
///   sub-blocks' mean-removed energies and the energy of their means around
///   the block mean (the gradient), all non-negative. Below both allowances,
///   every part is below its own: the test passes. Above all the sub-block
///   allowances plus the gradient's, some part is over: it fails.
///
/// Otherwise (or with `known` `None`) the samples decide.
///
/// # Panics
///
/// As [`residual_quantises_to_zero`].
#[must_use]
pub fn residual_quantises_to_zero_known(
    dsp: &Dsp,
    n: usize,
    (src, pred): (&PlaneView<'_>, &PlaneView<'_>),
    limits: ZeroLimits,
    texture_scale: f32,
    known: Option<Variance>,
) -> bool {
    residual_quantises_to_zero_known_lazy(dsp, n, || (*src, *pred), limits, texture_scale, known)
}

/// [`residual_quantises_to_zero_known`] for a caller that has not built the
/// source and prediction views: `views` builds them only where the
/// statistics leave the verdict open (and, in debug builds, to check a
/// settled verdict against the sample test).
///
/// # Panics
///
/// As [`residual_quantises_to_zero`].
#[must_use]
pub fn residual_quantises_to_zero_known_lazy<'v>(
    dsp: &Dsp,
    n: usize,
    views: impl FnOnce() -> (PlaneView<'v>, PlaneView<'v>),
    limits: ZeroLimits,
    texture_scale: f32,
    known: Option<Variance>,
) -> bool {
    let settled = known.and_then(|stats| settled_by_block_stats(n, stats, limits, texture_scale));
    if let Some(answer) = settled {
        if cfg!(debug_assertions) {
            let (src, pred) = views();
            debug_assert_eq!(
                answer,
                residual_quantises_to_zero(dsp, n, &src, &pred, limits, texture_scale)
            );
        }
        return answer;
    }
    let (src, pred) = views();
    residual_quantises_to_zero(dsp, n, &src, &pred, limits, texture_scale)
}

/// Whether the residual of a `width` x `height` block with statistics
/// `stats` provably quantises to all zeros in an orthonormal 2-D transform
/// of that size, whatever its distribution: the DC coefficient is
/// `sum / √area`, and every AC coefficient's magnitude is at most the
/// square root of the mean-removed energy `sse − sum² / area` (Parseval),
/// so both below their limits (each times [`PROOF_MARGIN`], room for the
/// codecs' integer transform rounding) leave no level. Unlike
/// [`residual_quantises_to_zero`] no texture is let through: a `true` here
/// is what transforming and quantising would find.
#[must_use]
pub fn residual_provably_zero(
    (width, height): (usize, usize),
    stats: Variance,
    limits: ZeroLimits,
) -> bool {
    let area = (width * height) as f64;
    let sum = f64::from(stats.sum);
    let dc = sum.abs() / area.sqrt();
    let energy = f64::from(stats.sse) - sum * sum / area;
    let (dc_limit, ac_limit) = (
        PROOF_MARGIN * f64::from(limits.dc),
        PROOF_MARGIN * f64::from(limits.ac),
    );
    dc < dc_limit && energy < ac_limit * ac_limit
}

/// The share of the zero limits [`residual_provably_zero`] allows: the
/// codecs' integer transforms round each stage, so a coefficient may
/// exceed its orthonormal value by a little.
const PROOF_MARGIN: f64 = 0.9;

/// Relative margin on the energy bounds of [`settled_by_block_stats`], so
/// the floating-point sums of the sample test (other operations, other
/// rounding) cannot fall on the other side of a limit.
const ENERGY_MARGIN: f64 = 1e-6;

/// The answer of [`residual_quantises_to_zero`] (texture scale
/// `texture_scale`) implied by the residual's block statistics alone, if
/// they imply one ([`residual_quantises_to_zero_known`]).
fn settled_by_block_stats(
    n: usize,
    stats: Variance,
    limits: ZeroLimits,
    texture_scale: f32,
) -> Option<bool> {
    let block_sum = i64::from(stats.sum);
    // The same expression as the sample test's DC check.
    let dc = block_sum as f64 / n as f64;
    if dc.abs() >= f64::from(limits.dc) {
        return Some(false);
    }
    let area = (n * n) as f64;
    let sse = f64::from(stats.sse);
    let energy = sse - (block_sum * block_sum) as f64 / area;
    let margin = ENERGY_MARGIN * (sse + 1.0);
    let allowance = f64::from(texture_scale) * f64::from(limits.ac).powi(2);
    let sub_blocks = ((n / SUB_BLOCK) * (n / SUB_BLOCK)) as f64;
    if energy + margin < allowance {
        Some(true)
    } else if energy - margin > (sub_blocks + 1.0) * allowance {
        Some(false)
    } else {
        None
    }
}

/// The AC energy allowances of [`residual_quantises_to_zero_scaled`], in
/// squared AC zero limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextureScales {
    /// For each 8x8 sub-block's mean-removed energy.
    pub sub_block: f32,
    /// For the energy of the sub-block means around the block mean.
    pub gradient: f32,
}

/// [`residual_quantises_to_zero`] with separate allowances for the
/// sub-blocks' texture and the block's gradient. A sub-block's energy
/// reaches a coefficient of a larger block only through the basis
/// restricted to its 64 samples (a fraction `64 / n²` of the basis energy),
/// so its allowance may grow with the block where the gradient's may not.
///
/// # Panics
///
/// If `n` is not a multiple of 8 or the views are smaller than `n`.
#[must_use]
pub fn residual_quantises_to_zero_scaled(
    dsp: &Dsp,
    n: usize,
    src: &PlaneView<'_>,
    pred: &PlaneView<'_>,
    limits: ZeroLimits,
    scales: TextureScales,
) -> bool {
    assert!(
        n.is_multiple_of(SUB_BLOCK),
        "block side {n} is not a multiple of 8"
    );
    let ac_squared = f64::from(limits.ac).powi(2);
    let sub_block_limit = f64::from(scales.sub_block) * ac_squared;
    let gradient_limit = f64::from(scales.gradient) * ac_squared;
    let mut block_sum = 0_i64;
    // Sum over sub-blocks of sum_i^2 / 64: the energy of the sub-block means.
    let mut mean_energy = 0.0_f64;
    let mut row_stats = [Variance::default(); MAX_SUB_BLOCKS_PER_ROW];
    let row_stats = &mut row_stats[..n / SUB_BLOCK];
    for y in (0..n).step_by(SUB_BLOCK) {
        let src_row = src
            .sub_view(0, y, n, SUB_BLOCK)
            .expect("row inside the block");
        let pred_row = pred
            .sub_view(0, y, n, SUB_BLOCK)
            .expect("row inside the block");
        dsp.variance_8x8_row(&src_row, &pred_row, row_stats);
        for stats in row_stats.iter() {
            let sum = i64::from(stats.sum);
            let sum_sq = (sum * sum) as f64 / SUB_BLOCK_AREA as f64;
            if f64::from(stats.sse) - sum_sq >= sub_block_limit {
                return false;
            }
            block_sum += sum;
            mean_energy += sum_sq;
        }
    }
    let area = (n * n) as f64;
    let dc = block_sum as f64 / n as f64;
    let gradient_energy = mean_energy - (block_sum * block_sum) as f64 / area;
    dc.abs() < f64::from(limits.dc) && gradient_energy < gradient_limit
}

#[cfg(test)]
mod tests {
    use super::*;

    fn views(n: usize, residual: impl Fn(usize, usize) -> i32) -> (Vec<u8>, Vec<u8>) {
        let pred = vec![128_u8; n * n];
        let src = (0..n * n)
            .map(|i| (128 + residual(i % n, i / n)).clamp(0, 255) as u8)
            .collect();
        (src, pred)
    }

    fn check(n: usize, residual: impl Fn(usize, usize) -> i32, limits: ZeroLimits) -> bool {
        let (src, pred) = views(n, residual);
        let src = PlaneView::new(&src, n, n, n).unwrap();
        let pred = PlaneView::new(&pred, n, n, n).unwrap();
        residual_quantises_to_zero(&Dsp::new(), n, &src, &pred, limits, 1.0)
    }

    #[test]
    fn a_proof_needs_dc_and_energy_inside_the_margin() {
        let limits = ZeroLimits { dc: 10.0, ac: 10.0 };
        let stats = |sse, sum| Variance { sse, sum };
        // 16x16: DC = sum / 16; energy = sse - sum^2 / 256.
        assert!(residual_provably_zero((16, 16), stats(80, 0), limits));
        assert!(!residual_provably_zero((16, 16), stats(82, 0), limits));
        assert!(residual_provably_zero((16, 16), stats(159, 143), limits));
        assert!(!residual_provably_zero((16, 16), stats(159, 145), limits));
    }

    #[test]
    fn dc_offset_is_judged_by_the_dc_limit_alone() {
        // A constant 2 over 16x16: DC = 512 / 16 = 32, no AC energy.
        let limits = |dc| ZeroLimits { dc, ac: 1.0 };
        assert!(check(16, |_, _| 2, limits(33.0)));
        assert!(!check(16, |_, _| 2, limits(31.0)));
    }

    #[test]
    fn local_texture_and_gradients_count_as_ac() {
        let limits = ZeroLimits {
            dc: 1000.0,
            ac: 6.0,
        };
        // Zero-mean checkerboard of ±1 in one 8x8 sub-block: energy 64 > 36.
        let texture = |x: usize, y: usize| {
            if x < 8 && y < 8 {
                if (x + y).is_multiple_of(2) { 1 } else { -1 }
            } else {
                0
            }
        };
        assert!(!check(16, texture, limits));
        // Left half +1, right half −1: flat inside every sub-block, but the
        // sub-block means carry 256 of gradient energy.
        assert!(!check(16, |x, _| if x < 8 { 1 } else { -1 }, limits));
        assert!(check(16, |_, _| 0, limits));
    }

    #[test]
    fn block_statistics_settle_blocks_as_the_samples_do() {
        let dsp = Dsp::new();
        // A small deterministic generator: residuals of every scale, from
        // well inside the limits to far outside them.
        let mut state = 0x9e37_79b9_u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut settled = 0;
        for trial in 0..400 {
            let n = [8, 16, 32][trial % 3];
            let amplitude = (trial / 3 % 12) as i32;
            let offset = (trial / 36 % 5) as i32 - 2;
            let residual: Vec<i32> = (0..n * n)
                .map(|_| offset + (next() % (2 * amplitude as u32 + 1)) as i32 - amplitude)
                .collect();
            let (src, pred) = views(n, |x, y| residual[y * n + x]);
            let src = PlaneView::new(&src, n, n, n).unwrap();
            let pred = PlaneView::new(&pred, n, n, n).unwrap();
            let size = nc_dsp::BlockSize::new(n, n).unwrap();
            let stats = dsp.variance(size, &src, &pred);
            let limits = ZeroLimits { dc: 24.0, ac: 9.0 };
            let samples = residual_quantises_to_zero(&dsp, n, &src, &pred, limits, 1.5);
            if let Some(answer) = settled_by_block_stats(n, stats, limits, 1.5) {
                assert_eq!(
                    answer, samples,
                    "n {n} amplitude {amplitude} offset {offset}"
                );
                settled += 1;
            }
        }
        assert!(settled > 200, "only {settled} of 400 settled");
    }
}
