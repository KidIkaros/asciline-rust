//! The per-block interpolation-filter choice shared by every codec whose
//! syntax lets an inter block code its own filter (VP9 `interp_filter`
//! §6.4.18, AV1 `interp_filter` §5.11.30, AV2's switchable filters).
//!
//! The codec predicts the block with the regular filter first, then offers
//! each other candidate it is allowed to try; the winner has the least
//! luma distortion plus λ-weighted filter-symbol bits. The codec supplies
//! the predictions, the distortion measure and the symbol costs (its
//! syntax); the rule and the gate live here.
//!
//! Speed heuristic (`gate.interp_search_max_gain`, continuous): another
//! filter can at best remove the regular prediction's error, and in practice
//! removes a small fraction of it, so a candidate is predicted only where
//! `max_gain` times the regular error exceeds its extra symbol cost
//! (λ x the bits it costs over regular). At 1 it skips only candidates that
//! cannot win, so every candidate is tried and the choice is exact; lower
//! values skip more. AV2 measured (crowd 720p, P-frame CPU): 0.25 +2.4 %,
//! 0.10 +1.6 %, 0.05 +1.4 % against no search, most of the PSNR gain kept
//! at 0.05. Its window BD effect per codec is in docs/handoff/av1.md
//! "Switchable interpolation filters".

/// One block's filter search: the best filter so far and the gate.
#[derive(Debug, Clone, Copy)]
pub struct InterpFilterSearch<F> {
    best: F,
    best_cost: f64,
    regular_distortion: f64,
    max_gain: f64,
}

impl<F: Copy> InterpFilterSearch<F> {
    /// A search that starts from the regular filter's prediction: its
    /// `cost` (distortion plus λ x its symbol bits, in the codec's units)
    /// and its `distortion` alone.
    #[must_use]
    pub fn new(regular: F, cost: f64, distortion: f64, max_gain: f64) -> Self {
        Self {
            best: regular,
            best_cost: cost,
            regular_distortion: distortion,
            max_gain,
        }
    }

    /// Whether a candidate whose symbol costs `extra_rate` more than
    /// regular's (λ x bits, the distortion's units; negative when it is
    /// cheaper) is worth predicting.
    #[must_use]
    pub fn worth_trying(&self, extra_rate: f64) -> bool {
        self.max_gain >= 1.0 || self.regular_distortion * self.max_gain > extra_rate
    }

    /// Offer a predicted candidate with its full `cost`; true when it is
    /// the new best (ties keep the earlier filter).
    pub fn offer(&mut self, filter: F, cost: f64) -> bool {
        let better = cost < self.best_cost;
        if better {
            self.best = filter;
            self.best_cost = cost;
        }
        better
    }

    /// The chosen filter.
    #[must_use]
    pub fn best(&self) -> F {
        self.best
    }
}

/// The index of the cheapest symbol of `bits` (the first of equals): the
/// filter of a block whose vector is whole-sample in every plane, which
/// predicts alike with every filter.
#[must_use]
pub fn cheapest_filter_symbol(bits: &[f32]) -> usize {
    (0..bits.len())
        .min_by(|&a, &b| bits[a].total_cmp(&bits[b]))
        .expect("at least one filter")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_gate_tries_every_candidate() {
        let search = InterpFilterSearch::new(0, 10.0, 0.0, 1.0);
        assert!(search.worth_trying(1e9));
    }

    #[test]
    fn gate_skips_candidates_whose_extra_bits_exceed_the_reachable_gain() {
        let search = InterpFilterSearch::new(0, 120.0, 100.0, 0.25);
        assert!(search.worth_trying(24.0));
        assert!(!search.worth_trying(25.0));
        assert!(search.worth_trying(-1.0));
    }

    #[test]
    fn ties_keep_the_earlier_filter() {
        let mut search = InterpFilterSearch::new(0, 50.0, 40.0, 1.0);
        assert!(!search.offer(1, 50.0));
        assert!(search.offer(2, 49.0));
        assert_eq!(search.best(), 2);
        assert_eq!(cheapest_filter_symbol(&[2.0, 1.0, 1.0]), 1);
    }
}
