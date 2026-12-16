//! The price of a block offset map: the single offset whose step gives a
//! picture the bits its blocks' mix of offsets gives, with bits scaling as
//! `step^-RATE_EXPONENT`. One implementation for the level engine (planned
//! and realised maps) and for the encoder's own reader of the offsets a
//! picture realised (the reference inheritance, `Encoder::realised_block_offset`),
//! whichever controller planned them.

use crate::qp_cadence::{QP_UNITS_PER_OCTAVE, step_ratio};
use crate::rate_control::RATE_EXPONENT;

/// The single offset, in QP units, whose step gives a picture the same bits
/// as its blocks' `(weight, offset)` mix at [`RATE_EXPONENT`], `weight` being each
/// block's expected share of the bits: the weighted mean of
/// `ratio^-RATE_EXPONENT` is what matters. `total_weight` covers every block;
/// `offsets` lists those with a non-zero offset (the others' ratio is
/// exactly 1, so a picture with a few refined blocks costs a few terms).
pub(crate) fn effective_block_offset(
    total_weight: f64,
    offsets: impl Iterator<Item = (f64, f64)>,
) -> f64 {
    let mut weighted = total_weight;
    // Neighbouring cells mostly share their quantizer square's offset,
    // so the last term is reused while the offset repeats: the same
    // value, without a `powf` per cell (it was 1.9 % of HEVC Faster's
    // instructions on bodycam, x86 callgrind).
    let mut last: Option<(f64, f64)> = None;
    for (weight, offset) in offsets.filter(|&(_, offset)| offset != 0.) {
        let term = match last {
            Some((previous, term)) if previous.to_bits() == offset.to_bits() => term,
            _ => {
                let term = step_ratio(offset).powf(-RATE_EXPONENT) - 1.;
                last = Some((offset, term));
                term
            }
        };
        weighted += weight * term;
    }
    if total_weight <= 0. || weighted <= 0. {
        return 0.;
    }
    -QP_UNITS_PER_OCTAVE / RATE_EXPONENT * (weighted / total_weight).log2()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Half the weight an octave finer: the mean of `2^1.1` and 1, read
    /// back as one offset at the same exponent.
    #[test]
    fn half_the_weight_an_octave_finer_prices_between_the_two() {
        let offset = effective_block_offset(2., std::iter::once((1., -QP_UNITS_PER_OCTAVE)));
        let expected = -QP_UNITS_PER_OCTAVE / 1.1 * f64::midpoint(2_f64.powf(1.1), 1.).log2();
        assert_eq!(offset.to_bits(), expected.to_bits());
        assert!(offset < 0. && offset > -QP_UNITS_PER_OCTAVE);
    }
}
