//! RTC inter-packet pricing for a controller that supplies its own allocation
//! and retry policy. A measurable trial can price the picture if the kept coding contains only skip syntax.

use super::super::api::{Attempt, FrameParams, KeyCause};
use super::{Class, Curve};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CurveKey {
    temporal: u8,
    mapped: bool,
}

#[derive(Debug)]
struct Sample {
    key: CurveKey,
    work: f64,
    target: f64,
    first_attempt: Option<Attempt>,
}

/// Raw bits for a whole reference picture at the area at which it was coded.
#[derive(Clone, Copy, Debug)]
struct ReferenceSample {
    attempt: Attempt,
    pixels: f64,
}

#[derive(Default, Debug)]
pub(crate) struct PacketForecast {
    curves: Vec<(CurveKey, Curve)>,
    pending: Option<Sample>,
    used: bool,
    pending_opening: Option<u64>,
    opening_key: Option<(u64, ReferenceSample)>,
    pending_refinement: Option<(u64, f64)>,
    refined_parent: Option<(u64, ReferenceSample)>,
}

impl PacketForecast {
    pub(crate) fn inter_elasticity() -> f64 {
        Curve::prior_slope(Class::Inter)
    }

    /// Clear the inter forecast after a bitrate change. The opening key
    /// remains a valid sample of the same reference at the same picture size.
    pub(crate) fn reset_for_rate_change(&mut self) {
        *self = Self {
            opening_key: self.opening_key,
            ..Self::default()
        };
    }

    pub(crate) fn plan_key(&mut self, picture: u64, cause: Option<KeyCause>) {
        self.forget_refined_parent();
        self.opening_key = None;
        self.pending_opening = (cause == Some(KeyCause::First)).then_some(picture);
    }

    /// Estimate the first inter packet before a stream has an inter sample.
    /// Coefficients fit on 12 source families and frozen before validation
    /// on another 24. Both terms are sample magnitudes relative to the step.
    pub(crate) fn opening_price(
        &self,
        frame: &FrameParams<'_>,
        pixels: f64,
        step: f64,
        port_quote: f64,
    ) -> Option<f64> {
        const INTERCEPT: f64 = -11.787_500_652_327_92;
        const MOTION: f64 = 16.402_084_463_209_206;
        const TEXTURE: f64 = 6.553_484_295_010_277;
        const RAW_BITS_PER_LUMA_PIXEL: f64 = 12.;
        const ZERO_INTERCEPT: f64 = -0.542_106_405_097_244_1;
        const ZERO_SLOPE: f64 = 5.467_881_366_411_603;
        const ZERO_MIN: f64 = 0.040_676_310_139_748_39;
        const ZERO_MAX: f64 = 0.851_142_779_348_507_6;
        const MAX_CORRECTION: f64 = 1.;

        let (key_id, key) = self.opening_key?;
        if frame.ids.primary != Some(key_id)
            || key.pixels.to_bits() != pixels.to_bits()
            || !(step > 0. && pixels > 0. && port_quote > 0.)
        {
            return None;
        }
        let activity = frame
            .complexity
            .mc_sad()
            .or_else(|| frame.complexity.zero_motion_sad())?;
        let texture = f64::from(frame.complexity.intra_variance()).sqrt();
        let log_density = INTERCEPT
            + MOTION * (1. + f64::from(activity) / step).log2()
            + TEXTURE * (1. + texture / step).log2();
        // This compressed-packet fit has steep tails outside its calibration
        // range. Defer to the port if the fit alone predicts more bits than
        // an uncompressed 8-bit 4:2:0 picture. This gates an estimate; it
        // does not limit the packet or the encoder's allocation.
        if log_density > RAW_BITS_PER_LUMA_PIXEL.log2() {
            return None;
        }
        let blended_log_bits = (port_quote.log2() + pixels.log2() + log_density) / 2.;
        // With no inter sample yet, the distance to the reconstructed key
        // helps distinguish pictures with the same motion-compensated mean.
        // Fit on 24 recording families. Limit the correction to one octave
        // and to the observed range of the normalized zero-vector error.
        let correction = frame.complexity.zero_motion_sad().map_or(0., |sad| {
            let normalized = (1. + f64::from(sad) / step)
                .log2()
                .clamp(ZERO_MIN, ZERO_MAX);
            (ZERO_INTERCEPT + ZERO_SLOPE * normalized).clamp(-MAX_CORRECTION, MAX_CORRECTION)
        });
        let price = (blended_log_bits + correction).exp2();
        (price.is_finite() && price > 0.).then_some(price)
    }

    pub(crate) fn kept_key(&mut self, key: Attempt, pixels: f64) {
        self.opening_key = self.pending_opening.take().map(|id| {
            (
                id,
                ReferenceSample {
                    attempt: Self::priced_attempt(key, false),
                    pixels,
                },
            )
        });
    }

    /// A planned rebuild of the reference spends more like its source key
    /// than an ordinary inter. Use that key as a second size observation
    /// while the port price can still be the untrained slot's budget.
    /// The planner places that pass on the first eligible base reference.
    /// The key sample prices that pass once, irrespective of its input index.
    pub(crate) fn refinement_price(
        &mut self,
        picture: u64,
        pixels: f64,
        step: f64,
        port_quote: f64,
        target: f64,
    ) -> Option<f64> {
        let (_, key) = self.opening_key.take()?;
        self.pending_refinement = Some((picture, target));
        if !(step > 0. && port_quote > 0.) {
            return None;
        }
        // At equal work per pixel, only the key contribution scales with area.
        let key_quote = Curve::inter_from_key(key.attempt, 1.).predict(pixels / key.pixels, step);
        let price = (key_quote * port_quote).sqrt();
        (price.is_finite() && price > 0.).then_some(price)
    }

    fn forget_refined_parent(&mut self) {
        self.refined_parent = None;
        self.pending_refinement = None;
    }

    /// The next ordinary base has no ordinary layer sample until after it
    /// codes. Its refined primary supplies one size observation at a known
    /// step. Blend it with the port quote while the normal curve is cold.
    pub(crate) fn child_price(
        &mut self,
        primary: Option<u64>,
        pixels: f64,
        step: f64,
        port_quote: f64,
        learned: Option<f64>,
    ) -> Option<f64> {
        let parent = self.refined_parent.take();
        learned.or_else(|| {
            let (id, sample) = parent?;
            let kept = sample.attempt;
            if primary != Some(id) || !(step > 0. && port_quote > 0.) {
                return None;
            }
            let ratio = (kept.effective_step / step).powf(Curve::prior_slope(Class::Inter));
            let price = (port_quote * kept.bits as f64 * ratio * (pixels / sample.pixels)).sqrt();
            (price.is_finite() && price > 0.).then_some(price)
        })
    }

    pub(crate) fn begin_picture(&mut self) {
        self.pending_opening = None;
        self.pending_refinement = None;
        self.pending = None;
        self.used = false;
    }

    pub(crate) fn used(&self) -> bool {
        self.used
    }

    pub(crate) fn plan(
        &mut self,
        frame: &FrameParams<'_>,
        pixels: f64,
        step: f64,
        target: f64,
        mapped: bool,
    ) -> Option<f64> {
        let key = CurveKey {
            temporal: frame.temporal,
            mapped,
        };
        let work = Class::Inter.work_per_pixel(frame) * pixels;
        let price = self
            .curves
            .iter()
            .find(|(observed, _)| *observed == key)
            .map(|(_, curve)| curve.predict(work, step))
            .filter(|price| price.is_finite() && *price > 0.);
        self.used = price.is_some();
        self.pending = Some(Sample {
            key,
            work,
            target,
            first_attempt: None,
        });
        price
    }

    pub(crate) fn trial(&mut self, attempt: Attempt) {
        if let Some(sample) = &mut self.pending {
            sample.first_attempt.get_or_insert(attempt);
        }
    }

    pub(crate) fn kept(&mut self, attempt: Attempt, pixels: f64) {
        if let Some((id, target)) = self.pending_refinement.take() {
            // A discarded trial never supplies the reference seen by the
            // child. A header-sized kept result is not a size anchor.
            self.refined_parent =
                (!Curve::censored(Class::Inter, attempt.bits, target)).then(|| {
                    (
                        id,
                        ReferenceSample {
                            attempt: Self::priced_attempt(attempt, false),
                            pixels,
                        },
                    )
                });
        }
        let Some(sample) = self.pending.take() else {
            return;
        };
        self.observe(&sample, attempt);
    }

    fn observe(&mut self, sample: &Sample, attempt: Attempt) {
        let Some(measured) =
            Curve::residual_sample(Class::Inter, sample.target, sample.first_attempt, attempt)
        else {
            return;
        };
        let measured = Self::priced_attempt(measured, sample.key.mapped);
        if let Some((_, curve)) = self.curves.iter_mut().find(|(key, _)| *key == sample.key) {
            *curve = Curve::observe(
                Some(*curve),
                Class::Inter,
                sample.target,
                sample.work,
                None,
                measured,
            );
        } else {
            let curve = Curve::observe(
                None,
                Class::Inter,
                sample.target,
                sample.work,
                None,
                measured,
            );
            self.curves.push((sample.key, curve));
        }
    }

    /// The retained map's price dependence is part of the mapped curve.
    /// Both training and prediction then use the base step of that picture.
    /// For pictures without a map, retain the actual effect of steering.
    fn priced_attempt(attempt: Attempt, mapped: bool) -> Attempt {
        let step = if mapped {
            attempt.step
        } else {
            attempt.effective_step
        };
        Attempt {
            effective_step: step * attempt.lambda_scale.sqrt(),
            ..attempt
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attempt(bits: u64, step: f64, effective_step: f64) -> Attempt {
        Attempt {
            effective_step,
            ..Attempt::at(bits, step)
        }
    }

    #[test]
    fn a_mapped_curve_uses_the_measured_coding_at_its_base_step() {
        let mut model = PacketForecast::default();
        let key = CurveKey {
            temporal: 0,
            mapped: true,
        };
        let sample = Sample {
            key,
            work: 100.,
            target: 1000.,
            first_attempt: Some(attempt(4000, 10., 2.)),
        };
        model.observe(&sample, attempt(1000, 20., 12.));
        let curve = model.curves[0].1;
        assert!((curve.predict(100., 20.) - 1000.).abs() < 1e-9);
    }

    #[test]
    fn a_header_sized_refining_picture_does_not_anchor_its_child() {
        let mut model = PacketForecast::default();
        model.plan_key(0, Some(KeyCause::First));
        model.kept_key(attempt(15_000, 8., 8.), 4096.);
        model.begin_picture();
        assert!(model.refinement_price(9, 4096., 8., 1000., 1000.).is_some());
        model.kept(attempt(80, 16., 16.), 4096.);
        assert_eq!(model.child_price(Some(9), 4096., 8., 1000., None), None);
    }

    #[test]
    fn the_first_refining_picture_consumes_the_opening_key_anchor() {
        let key = Attempt {
            effective_step: 4.,
            lambda_scale: 4.,
            ..Attempt::at(15000, 8.)
        };
        for refining_input in [2, 4, 8] {
            let mut forecast = PacketForecast::default();
            forecast.plan_key(0, Some(KeyCause::First));
            forecast.kept_key(key, 4096.);
            for _ in 0..refining_input {
                forecast.begin_picture();
            }
            assert_eq!(
                forecast.refinement_price(19, 4096., 8., 100., 1000.),
                Some(1000.)
            );
            forecast.begin_picture();
            assert_eq!(forecast.refinement_price(19, 4096., 8., 100., 1000.), None);
        }

        let mut forecast = PacketForecast::default();
        forecast.plan_key(0, Some(KeyCause::First));
        forecast.kept_key(key, 4096.);
        forecast.plan_key(12, Some(KeyCause::Periodic));
        forecast.kept_key(key, 4096.);
        assert_eq!(forecast.refinement_price(19, 4096., 8., 100., 1000.), None);
    }
    #[test]
    fn the_key_and_its_refining_child_are_priced_at_their_own_areas() {
        let sample = Attempt::at(15_000, 8.);
        let mut model = PacketForecast::default();
        model.plan_key(0, Some(KeyCause::First));
        model.kept_key(sample, 4096.);
        model.begin_picture();
        // At unchanged step the raw key contributes 10,000 inter bits at
        // its own size, hence 2,500 at a quarter area before blending.
        assert_eq!(
            model.refinement_price(9, 1024., 8., 100., 1000.),
            Some(500.)
        );
        model.kept(
            Attempt {
                bits: 1600,
                ..sample
            },
            1024.,
        );
        // The retained refinement was coded at the smaller size. Returning
        // to the original area now scales this observation up by four.
        assert_eq!(
            model.child_price(Some(9), 4096., 8., 100., None),
            Some(800.)
        );
    }

    #[test]
    fn only_the_first_ordinary_base_can_use_its_kept_refining_parent() {
        let kept = Attempt {
            effective_step: 6.,
            ..Attempt::at(1600, 8.)
        };
        for (primary, learned, expected) in [
            (
                Some(9),
                None,
                Some((160_000_f64 * (6_f64 / 8.).powf(2.4)).sqrt()),
            ),
            (Some(10), None, None),
            (None, None, None),
            (Some(9), Some(42.), Some(42.)),
        ] {
            let mut model = PacketForecast::default();
            model.plan_key(0, Some(KeyCause::First));
            model.kept_key(kept, 4096.);
            model.begin_picture();
            model.refinement_price(9, 4096., 4., 100., 1000.);
            assert!(model.refined_parent.is_none());
            model.kept(kept, 4096.);
            assert_eq!(
                model.child_price(primary, 4096., 8., 100., learned),
                expected
            );
            assert_eq!(model.child_price(Some(9), 4096., 8., 100., None), None);
        }
    }
}
