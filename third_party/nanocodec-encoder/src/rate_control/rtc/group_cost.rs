//! Price a complete preceding dyadic group at a common base quantizer.
//! A partial group cannot predict the relative price of all three roles.
use super::{Class, Curve};

#[derive(Clone, Debug, Default)]
pub(super) struct GroupCost {
    count: usize,
    base_step: f64,
    costs: [f64; 3],
}

impl GroupCost {
    pub(super) fn record(&mut self, temporal: u8, bits: u64, step: f64) {
        const ORDER: [u8; 4] = [0, 2, 1, 2];
        if temporal == 0 {
            *self = Self::default();
            self.base_step = step;
        }
        if ORDER.get(self.count) != Some(&temporal) || step <= 0. {
            *self = Self::default();
            return;
        }
        let relative_step = [1., 2., 2. * std::f64::consts::SQRT_2][usize::from(temporal)];
        self.costs[usize::from(temporal)] += bits as f64
            * (step / (self.base_step * relative_step)).powf(Curve::prior_slope(Class::Inter));
        self.count += 1;
    }

    pub(super) fn shares(&self) -> Option<[f64; 3]> {
        let total: f64 = self.costs.iter().sum();
        (self.count == 4 && total.is_finite() && total > 0.).then(|| self.costs.map(|v| v / total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_disposable_pictures_contribute_and_a_missing_one_invalidates_the_group() {
        let mut group = GroupCost::default();
        let leaf_step = 20. * std::f64::consts::SQRT_2;
        for (id, bits, step) in [(0, 60, 10.), (2, 5, leaf_step), (1, 20, 20.)] {
            group.record(id, bits, step);
        }
        assert!(group.shares().is_none());
        group.record(2, 15, leaf_step);
        assert_eq!(group.shares(), Some([0.6, 0.2, 0.2]));
        group.record(0, 60, 10.);
        group.record(1, 20, 20.);
        assert!(group.shares().is_none());
    }
}
