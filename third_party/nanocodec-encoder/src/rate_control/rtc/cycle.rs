//! Price the entire flat cadence at one level. A temporal row already has
//! its own allocation, so its budget prices only pictures at that layer.
use super::super::api::{Attempt, FrameParams, PictureRole};
use super::super::{MODEL_SMOOTHING, RATE_EXPONENT};

#[derive(Clone, Debug, Default)]
pub(super) struct Cycle {
    models: [Option<f64>; 3],
    level: Option<f64>,
    probe_finer: bool,
    level_before_period_retry: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Observation {
    role: usize,
    ratio: f64,
    work: f64,
}

impl Observation {
    pub(super) fn is_boosted(self) -> bool {
        self.ratio < 1.
    }
}

impl Cycle {
    /// Step before the picture's cadence offset, as learned on the last kept coding.
    pub(super) fn inter_level(&self) -> Option<f64> {
        self.level
    }

    pub(super) fn plan(
        &self,
        frame: &FrameParams,
        layered: bool,
        work: f64,
        budget: f64,
        initial_step: f64,
        slew: f64,
    ) -> (f64, Observation) {
        let exponent = RATE_EXPONENT;
        let cadence = frame.cadence.filter(|c| !layered && c.length > 1);
        let strength = f64::from(frame.complexity.low_motion_share().unwrap_or_default());
        let (base, leaf) = cadence
            .and_then(|c| c.flat_offsets)
            .unwrap_or((-3. * strength, strength));
        let ratios = [
            crate::qp_cadence::step_ratio(base),
            1.,
            crate::qp_cadence::step_ratio(leaf),
        ];
        let (role, counts) = cadence.map_or((1, [0, 1, 0]), |c| {
            let leaves = c.length / 2;
            let role = if c.role == PictureRole::Base {
                0
            } else if c.position % 2 == 1 {
                2
            } else {
                1
            };
            (role, [1, c.length - leaves - 1, leaves])
        });
        let observation = Observation {
            role,
            ratio: ratios[role],
            work,
        };
        let seen = self.models.iter().flatten();
        let count = seen.clone().count();
        if count == 0 {
            return (initial_step, observation);
        }
        let fallback = seen.sum::<f64>() / count as f64;
        let weighted_cost: f64 = (0..3)
            .map(|i| {
                f64::from(counts[i])
                    * self.models[i].unwrap_or(fallback)
                    * ratios[i].powf(-exponent)
            })
            .sum();
        let pictures = counts.iter().sum::<u32>();
        let goal = (weighted_cost * work / (f64::from(pictures) * budget)).powf(1. / exponent);
        // A syntax-only picture pruned beyond the ceiling with an empty queue was
        // affordable. Let the current picture's own curve probe finer within
        // the normal slew limit without fitting residual cost to headers.
        let goal = if self.probe_finer {
            goal.min(initial_step / ratios[role])
        } else {
            goal
        };
        let level = self
            .level
            .map_or(goal, |last| goal.clamp(last / slew, last * slew));
        (level * ratios[role], observation)
    }

    pub(super) fn censored(&mut self, obs: Observation, attempt: Attempt, release_headroom: bool) {
        self.probe_finer = release_headroom;
        if release_headroom {
            self.level_before_period_retry = None;
            self.level = Some(attempt.step / obs.ratio);
        }
    }

    pub(super) fn kept(
        &mut self,
        obs: Observation,
        attempt: Attempt,
        step_before_period_cap: Option<f64>,
    ) {
        self.probe_finer = false;
        let value =
            attempt.bits.max(1) as f64 * attempt.effective_step.powf(RATE_EXPONENT) / obs.work;
        let model = &mut self.models[obs.role];
        *model = Some(model.map_or(value, |old| old + MODEL_SMOOTHING * (value - old)));
        self.level_before_period_retry = step_before_period_cap.map(|step| step / obs.ratio);
        self.level = Some(attempt.step / obs.ratio);
    }

    /// A period-end spending limit expires when a key opens the next period.
    /// Keep the learned picture costs and remove only that retry's slew penalty.
    pub(super) fn start_period(&mut self) {
        if let Some(level) = self.level_before_period_retry.take() {
            self.level = Some(level);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_period_retry_keeps_its_level_until_the_next_key() {
        let obs = Observation {
            role: 1,
            ratio: 2.,
            work: 10.,
        };
        let first = Attempt {
            effective_step: 20.,
            ..Attempt::at(8000, 24.)
        };
        let kept = Attempt {
            step: 96.,
            effective_step: 80.,
            bits: 1100,
            ..first
        };
        for (trial, expected_after_key) in [(Some(first.step), 12.), (None, 48.)] {
            let mut cycle = Cycle::default();
            cycle.kept(obs, kept, trial);
            assert_eq!(cycle.level, Some(48.));
            let model = cycle.models;
            cycle.start_period();
            assert_eq!(cycle.level, Some(expected_after_key));
            assert_eq!(cycle.models, model);
            cycle.start_period();
            assert_eq!(cycle.level, Some(expected_after_key));
        }
    }
}
