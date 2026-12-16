//! An inter picture can cross from mostly skipped to many coded residuals
//! within a few native quantizer steps. Fit the local rate elasticity using
//! two codings of the *same* picture; other pictures change the intercept.

use super::super::api::Attempt;
use super::{Class, MAX_SAMPLE_RATIO};

/// On the noisy-still diagnostic the inter retry pairs measured 2.33 at
/// the median (interquartile range 2.15--2.57). Bootstrap the quantizer in
/// the existing units, then apply this slope around an actual coding.
const INTER_ELASTICITY: f64 = 2.4;
const MIN_ELASTICITY: f64 = 1.;
const MAX_ELASTICITY: f64 = 5.;
/// Very close size/step pairs cannot identify a reliable slope after rounding.
const MIN_STEP_SPAN: f64 = 1.12;
/// A run of tiny codings probes finer by a quarter QP per picture. A single
/// skipped picture mixed with coded residuals must not erase the estimate.
const PROBE_STEP_RATIO: f64 = 0.971_531_94; // 2^(-1/24)

#[derive(Clone, Copy, Debug)]
pub(super) struct Curve {
    step: f64,
    /// Bits divided by measured work at the anchor step.
    density: f64,
    pub(super) slope: f64,
    skips: u8,
}

impl Curve {
    /// libvpx's one-pass size model uses inter/key rate factors of
    /// 1,800,000/2,700,000 at equal step. Anchor that ratio to the bits
    /// actually kept at the key's step, in this encoder's units.
    pub(super) fn inter_from_key(key: Attempt, work: f64) -> Self {
        const INTER_TO_KEY_RATE: f64 = 2. / 3.;
        Self {
            step: key.effective_step,
            density: key.bits.max(1) as f64 * INTER_TO_KEY_RATE / work,
            slope: INTER_ELASTICITY,
            skips: 0,
        }
    }

    /// When a layer returns, its last residual-bearing coding and the current GOP's
    /// key both predict its size. Average the two estimates in log bits.
    pub(super) fn with_previous_inter(mut self, previous: Attempt, work: f64) -> Self {
        let predicted = self.predict(work, previous.effective_step);
        self.density *= (previous.bits.max(1) as f64 / predicted).sqrt();
        self
    }

    pub(super) fn prior_slope(class: Class) -> f64 {
        match class {
            Class::Key => 1.,
            Class::Inter | Class::CutInter => INTER_ELASTICITY,
        }
    }

    pub(super) fn step_for(self, work: f64, target: f64) -> f64 {
        self.step * (work * self.density / target).powf(self.slope.recip())
    }

    pub(super) fn predict(self, work: f64, step: f64) -> f64 {
        work * self.density * (self.step / step).powf(self.slope)
    }

    /// A tiny inter packet gives an upper limit on residual cost at its Q,
    /// but almost all of its measured size can be headers and skip syntax.
    pub(super) fn censored(class: Class, bits: u64, target: f64) -> bool {
        !matches!(class, Class::Key) && bits as f64 <= (target / 12.).clamp(120., 1024.)
    }

    /// A header-sized packet bounds cost at its step. Only a coding
    /// with measurable residuals can anchor the rate curve for another frame.
    pub(super) fn residual_sample(
        class: Class,
        target: f64,
        first: Option<Attempt>,
        kept: Attempt,
    ) -> Option<Attempt> {
        if Self::censored(class, kept.bits, target) {
            first.filter(|a| !Self::censored(class, a.bits, target))
        } else {
            Some(kept)
        }
    }

    pub(super) fn slope_from_pair(
        class: Class,
        target: f64,
        old: f64,
        first: Option<Attempt>,
        last: Attempt,
    ) -> f64 {
        let Some(first) = first else { return old };
        let span = last.effective_step / first.effective_step;
        if span < MIN_STEP_SPAN
            || last.bits >= first.bits
            || Self::censored(class, last.bits, target)
        {
            return old;
        }
        let measured = (first.bits as f64 / last.bits.max(1) as f64).ln() / span.ln();
        old.midpoint(measured.clamp(MIN_ELASTICITY, MAX_ELASTICITY))
    }

    pub(super) fn observe(
        old: Option<Self>,
        class: Class,
        target: f64,
        work: f64,
        first: Option<Attempt>,
        kept: Attempt,
    ) -> Self {
        let prior = old.map_or(Self::prior_slope(class), |c| c.slope);
        let slope = Self::slope_from_pair(class, target, prior, first, kept);
        let sample = Self::residual_sample(class, target, first, kept);
        let Some(sample) = sample else {
            // No measured residual-bearing coding. Keep the last useful
            // anchor; if every picture is tiny, gradually test finer steps.
            let mut curve = old.unwrap_or(Self {
                step: kept.effective_step,
                density: target.max(1.) / work,
                slope,
                skips: 0,
            });
            curve.skips = curve.skips.saturating_add(1);
            if curve.skips >= 3 {
                // A buffer-forced coarse coding cannot raise an earlier residual anchor.
                let floor = (kept.effective_step * 0.5).min(curve.step);
                curve.step = (curve.step * PROBE_STEP_RATIO).max(floor);
            }
            return curve;
        };
        let density = sample.bits.max(1) as f64 / work;
        let density = old.map_or(density, |c| {
            let estimated = c.predict(1., sample.effective_step);
            estimated
                * (density / estimated)
                    .clamp(1. / MAX_SAMPLE_RATIO, MAX_SAMPLE_RATIO)
                    .sqrt()
        });
        Self {
            step: sample.effective_step,
            density,
            slope,
            skips: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_only_pictures_at_the_buffer_ceiling_keep_the_inter_anchor() {
        let mut anchor = Curve {
            step: 12.,
            density: 2.,
            slope: INTER_ELASTICITY,
            skips: 0,
        };
        let forced = Attempt::at(112, 1810.);
        for _ in 0..8 {
            anchor = Curve::observe(Some(anchor), Class::Inter, 0., 100., None, forced);
        }
        assert!((anchor.step - 12.).abs() < f64::EPSILON);
    }
}
