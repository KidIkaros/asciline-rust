//! Frame timestamps: capture times in, per-frame intervals out.
//!
//! Callers may give each frame its capture time in microseconds (camera
//! clocks, variable frame rate, frames dropped before the encoder). The
//! interval since the previous frame is what rate control budgets for the
//! frame. Frames without a timestamp are placed one nominal frame duration
//! after the previous one and budgeted at exactly the nominal rate, so a
//! stream coded without timestamps is unchanged.

use crate::config::FrameRate;

/// Microseconds per second.
pub const MICROS_PER_SECOND: i64 = 1_000_000;
/// Shortest interval a frame is budgeted for, in seconds: timestamps that
/// repeat or run backwards (clock jumps) count as this, not as zero time.
const MIN_INTERVAL_SECONDS: f64 = 0.001;
/// Longest interval a frame is budgeted for, in seconds: after a capture
/// stall the next frame gets at most one second of bitrate, not a burst
/// sized to the whole gap.
const MAX_INTERVAL_SECONDS: f64 = 1.0;

/// When a frame was captured and how long it covers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FrameTime {
    /// Capture time in microseconds.
    pub timestamp_us: i64,
    /// Seconds since the previous frame for rate control; `None` means
    /// the nominal frame duration.
    pub interval: Option<f64>,
    /// Whether the stream is timestamped: the caller gave this input's
    /// capture time or an earlier one's (a live source that may skip frames:
    /// the key schedule then follows time, `key_clock.rs`). An input without
    /// one in such a stream is placed one nominal interval after the previous
    /// capture and stays on the same clock.
    pub timed: bool,
    /// The input's place among every input given (coded, held or dropped):
    /// an untimed key schedule counts it (`key_clock.rs`).
    pub ordinal: u64,
}

/// The timestamps of the inputs given so far (each input is timed once,
/// whether it is coded, held or dropped).
#[derive(Debug, Clone)]
pub(crate) struct Timeline {
    /// One nominal frame duration, rounded to whole microseconds.
    nominal_us: i64,
    last_us: Option<i64>,
    /// Inputs timed so far.
    inputs: u64,
    /// Whether any input so far had a capture time.
    timestamped: bool,
}

impl Timeline {
    /// A timeline for a stream of nominal rate `rate` (non-zero).
    pub fn new(rate: FrameRate) -> Self {
        let num = i64::from(rate.num);
        let nominal_us = (MICROS_PER_SECOND * i64::from(rate.den) + num / 2) / num;
        Self {
            nominal_us,
            last_us: None,
            inputs: 0,
            timestamped: false,
        }
    }

    /// One nominal frame interval, in microseconds.
    pub fn nominal_us(&self) -> i64 {
        self.nominal_us
    }

    /// Untimed frames from now on are one nominal frame of `rate` apart.
    pub fn set_rate(&mut self, rate: FrameRate) {
        self.nominal_us = Self::new(rate).nominal_us;
    }

    /// Time the next input: `given` is its capture time, if known.
    pub fn next(&mut self, given: Option<i64>) -> FrameTime {
        let ordinal = self.inputs;
        self.inputs += 1;
        let time = match (given, self.last_us) {
            (Some(timestamp_us), Some(last)) => {
                let seconds = (timestamp_us - last) as f64 / MICROS_PER_SECOND as f64;
                FrameTime {
                    timestamp_us,
                    interval: Some(seconds.clamp(MIN_INTERVAL_SECONDS, MAX_INTERVAL_SECONDS)),
                    timed: true,
                    ordinal,
                }
            }
            (Some(timestamp_us), None) => FrameTime {
                timestamp_us,
                interval: None,
                timed: true,
                ordinal,
            },
            (None, last) => FrameTime {
                timestamp_us: last.map_or(0, |l| l + self.nominal_us),
                interval: None,
                timed: self.timestamped,
                ordinal,
            },
        };
        self.timestamped = time.timed;
        self.last_us = Some(time.timestamp_us);
        time
    }
}

#[cfg(test)]
mod tests {
    use super::{FrameTime, Timeline};
    use crate::config::FrameRate;

    #[test]
    fn untimed_frames_advance_nominally() {
        let mut t = Timeline::new(FrameRate {
            num: 30000,
            den: 1001,
        });
        assert_eq!(t.next(None).timestamp_us, 0);
        assert_eq!(
            t.next(None),
            FrameTime {
                timestamp_us: 33367,
                interval: None,
                timed: false,
                ordinal: 1,
            }
        );
    }

    #[test]
    fn timestamps_give_clamped_intervals() {
        let mut t = Timeline::new(FrameRate { num: 30, den: 1 });
        assert_eq!(t.next(Some(1_000_000)).interval, None);
        assert_eq!(t.next(Some(1_066_666)).interval, Some(0.066_666));
        assert_eq!(t.next(Some(1_066_666)).interval, Some(0.001));
        assert_eq!(t.next(Some(9_000_000)).interval, Some(1.0));
        let untimed = t.next(None);
        assert_eq!(untimed.timestamp_us, 9_033_333);
        assert!(untimed.timed, "a timestamped stream stays on capture time");
    }
}
