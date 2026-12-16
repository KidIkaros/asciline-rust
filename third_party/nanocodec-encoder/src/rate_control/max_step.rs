//! `--max-qp-step` (`RateControlConfig::max_step`, native quantizers) as the
//! rate control trait carries it (`RateConfig::max_step_change`, octaves of
//! step), for the encoder, which sends it (`Encoder::plugged_max_step_change`).
//! The default controller needs no inverse: it takes the caller's native
//! value whole (`RateConfig::requested`).

/// What a span is measured on: the stream's step per native quantizer, the
/// codec's native bounds and the seed quantizer the span is centred on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpanBasis<'a> {
    pub(crate) steps: &'a [f64],
    pub(crate) bounds: (u32, u32),
    pub(crate) seed: u32,
}

impl SpanBasis<'_> {
    /// `span` native quantizers in octaves of step, measured across that
    /// many quantizers centred on the seed (exact for H.264/HEVC's 6 QP per
    /// octave; the AV1/VP9 qindex table's octaves per index vary with the
    /// index).
    pub(crate) fn octaves(&self, span: u32) -> f64 {
        let (low, high) = self.bounds;
        let last_from = high.saturating_sub(span).max(low);
        let from = self.seed.saturating_sub(span / 2).clamp(low, last_from);
        let to = (from + span).min(high);
        (self.steps[to as usize] / self.steps[from as usize]).log2()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_span_is_measured_in_octaves_around_the_seed() {
        // Six quantizers per octave (H.264): exact anywhere in the range.
        let even: Vec<f64> = (0..52).map(|q| 2f64.powf(f64::from(q) / 6.)).collect();
        let basis = SpanBasis {
            steps: &even,
            bounds: (0, 51),
            seed: 30,
        };
        assert!((basis.octaves(6) - 1.).abs() < 1e-12);
        // A span reaching past the top bound is measured from below it.
        let top = SpanBasis { seed: 51, ..basis };
        assert!((top.octaves(12) - 2.).abs() < 1e-12);
    }
}
