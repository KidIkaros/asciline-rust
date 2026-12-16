//! First-attempt price of a flat base from its preceding complete cadence cycle.
//! The hybrid prices the selected quantizer before any in-frame steering.

use super::super::api::{CadencePlace, PictureRole};

// Family-balanced least squares on 18 training recordings. The features are
// log2 sizes in frame budgets and log2 ratios of signalled quantizer steps.
const INTERCEPT: f64 = 0.392_058_19;
const BASE_BITS: f64 = 0.525_737_78;
const ORDINARY_BITS: f64 = 0.533_808_45;
const BASE_STEP: f64 = 1.639_865_22;
const ORDINARY_STEP: f64 = 0.856_180_17;
const SIZE_FLOOR: f64 = 0.25;

#[derive(Clone, Copy, Debug)]
struct Kept {
    bits: u64,
    step: f64,
}

#[derive(Default, Debug)]
pub(super) struct FlatPrice {
    period: u32,
    next: u32,
    base: Option<Kept>,
    ordinary: Option<Kept>,
    pending: Option<(u32, u32)>,
    pub(super) quote: Option<(f64, f64)>,
}

impl FlatPrice {
    pub(super) fn plan(&mut self, place: Option<CadencePlace>, step: f64, drain: f64) {
        self.quote = None;
        let Some(p) = place.filter(|p| {
            matches!(p.length, 4 | 8)
                && p.position < p.length
                && (p.position == 0) == (p.role == PictureRole::Base)
        }) else {
            *self = Self::default();
            return;
        };
        if self.period != p.length || self.next != p.position {
            *self = Self::default();
        }
        self.pending = Some((p.position, p.length));
        if p.position == 0
            && drain > 0.
            && step > 0.
            && let (Some(base), Some(ordinary)) = (self.base, self.ordinary)
        {
            let size = |bits: u64| (bits as f64 / drain).max(SIZE_FLOOR).log2();
            let log_price = INTERCEPT
                + BASE_BITS * size(base.bits)
                + ORDINARY_BITS * size(ordinary.bits)
                + BASE_STEP * (base.step / step).log2()
                + ORDINARY_STEP * (ordinary.step / step).log2();
            let price = drain * log_price.exp2().max(SIZE_FLOOR);
            self.quote = (log_price.is_finite() && price.is_finite()).then_some((price, step));
        }
    }

    pub(super) fn kept(&mut self, bits: u64, step: f64) {
        if let Some((position, period)) = self.pending.take() {
            let obs = (step.is_finite() && step > 0.).then_some(Kept { bits, step });
            if position == 0 {
                self.base = obs;
                self.ordinary = None;
            } else {
                self.ordinary = obs;
            }
            self.period = period;
            self.next = (position + 1) % period;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(position: u32) -> CadencePlace {
        CadencePlace {
            position,
            length: 4,
            role: if position == 0 {
                PictureRole::Base
            } else {
                PictureRole::Ordinary
            },
            flat_offsets: None,
        }
    }

    #[test]
    fn a_quote_uses_only_prior_kept_pictures_in_a_complete_cycle() {
        let mut state = FlatPrice::default();
        for pos in 0..4 {
            state.plan(Some(place(pos)), 2., 100.);
            assert!(state.quote.is_none());
            state.kept(100, 2.);
        }
        state.plan(Some(place(0)), 2., 100.);
        let quoted = state.quote.unwrap();
        assert!((quoted.0 - 100. * INTERCEPT.exp2()).abs() < 1e-9);
        state.kept(800, 5.);
        assert_eq!(state.quote, Some(quoted));
        state.plan(Some(place(2)), 2., 100.);
        state.kept(200, 2.);
        state.plan(Some(place(3)), 2., 100.);
        state.kept(200, 2.);
        state.plan(Some(place(0)), 2., 100.);
        assert!(state.quote.is_none());
    }
}
