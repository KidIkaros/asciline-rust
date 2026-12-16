//! The controller's update rule: which way a tool's evidence moves its
//! multiplier, and how far the multiplier may go.
//!
//! The plain rule compares a cycle's loss rate with the target's
//! hysteresis band, whatever the evidence's size above `adapt.min_runs`.

use super::evidence::Evidence;

/// Which way a cycle's evidence moves a multiplier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Verdict {
    /// The cheap alternative loses less than the target: less work.
    Less,
    /// The evidence is within the hysteresis of the target.
    Hold,
    /// The cheap alternative loses more than the target: more work.
    More,
}

/// A tool's test of its evidence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Rule {
    /// The loss rate the preset accepts.
    pub target: f32,
    /// The factor around the target within which the multiplier holds.
    pub hysteresis: f32,
}

impl Rule {
    pub(super) fn judge(self, evidence: Evidence) -> Verdict {
        let rate = evidence.rate();
        let (low, high) = (self.target / self.hysteresis, self.target * self.hysteresis);
        if rate < low {
            Verdict::Less
        } else if rate > high {
            Verdict::More
        } else {
            Verdict::Hold
        }
    }
}

/// How a multiplier moves: the factor of one step and its bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Travel {
    pub step: f32,
    pub min: f32,
    pub max: f32,
}

impl Travel {
    /// `scale` after one step by `verdict` (above 1: the tool skips more).
    pub(super) fn moved(self, scale: f32, verdict: Verdict) -> f32 {
        let stepped = match verdict {
            Verdict::Less => scale * self.step,
            Verdict::Hold => scale,
            Verdict::More => scale / self.step,
        };
        stepped.clamp(self.min, self.max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULE: Rule = Rule {
        target: 0.2,
        hysteresis: 1.5,
    };

    fn evidence(wins: u64, runs: u64) -> Evidence {
        Evidence {
            runs,
            wins,
            samples: runs as u32,
        }
    }

    #[test]
    fn the_multiplier_holds_within_the_hysteresis_of_the_target() {
        assert_eq!(RULE.judge(evidence(10, 100)), Verdict::Less);
        assert_eq!(RULE.judge(evidence(14, 100)), Verdict::Hold);
        assert_eq!(RULE.judge(evidence(29, 100)), Verdict::Hold);
        assert_eq!(RULE.judge(evidence(31, 100)), Verdict::More);
    }

    #[test]
    fn a_step_stays_inside_the_bounds() {
        let travel = Travel {
            step: 1.25,
            min: 0.5,
            max: 4.0,
        };
        assert_eq!(travel.moved(1.0, Verdict::Less), 1.25);
        assert_eq!(travel.moved(1.0, Verdict::More), 0.8);
        assert_eq!(travel.moved(1.0, Verdict::Hold), 1.0);
        assert_eq!(travel.moved(3.9, Verdict::Less), 4.0);
        assert_eq!(travel.moved(0.55, Verdict::More), 0.5);
    }
}
