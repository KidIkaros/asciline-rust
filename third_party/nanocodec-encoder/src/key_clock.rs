//! The periodic key-frame schedule, in time.
//!
//! `intra_period` frames apart at the nominal rate. Every input is dated once
//! ([`crate::timeline::Timeline`]), coded or not: an untimed input by its
//! ordinal (one nominal interval each), so its keys fall every `intra_period`
//! inputs, and a timestamped one by its capture time, so its keys fall every
//! `intra_period` nominal intervals of capture time. Once a stream has given a
//! capture time it stays on that clock: an input without one is placed a
//! nominal interval after the previous capture, so mixing the two never
//! measures one input by ordinal and the next by time. An input frame hold omits
//! or rate control drops still counts: it never moves a later key. The input
//! at or past a deadline is the key, never held or dropped (`staging.rs`,
//! `held_frames.rs`); the schedule records it when it is coded. Untimed
//! inputs count ordinals rather than nominal time so that a frame rate change
//! (`Encoder::set_frame_rate`) does not re-scale the intervals already passed.
//! Timestamped frames from a live source may skip captures (a busy sender
//! drops frames before they reach the encoder): the first coded frame at or
//! past each period boundary is the key, so keys stay about `intra_period`
//! intervals of real time apart instead of `intra_period` coded frames, which
//! with half the frames skipped would be twice as long.
//!
//! A frame counts as at a boundary from half a nominal interval before it, so
//! jitter around the nominal spacing never moves a key by a frame.
//!
//! A requested or scene-cut key restarts the schedule: the next scheduled key
//! comes `intra_period` after it, not at the old boundary (x264 `keyint`,
//! SVT-AV1 and libaom `kf_max_dist` also count from the last key). Why: a
//! scheduled key a few frames after a forced one refreshes a picture just
//! refreshed, and its bits buy nothing. A scheduled key keeps the time grid,
//! so late captures do not drift it. This is the one source of the frames to
//! the next key: the encoder's frame types, its run-up to a key and rate
//! control's key planning all read it, each input's as one horizon
//! ([`KeyClock::horizon`], `Encoder::key_horizon`).

use crate::timeline::FrameTime;

/// Where inputs stand against the schedule.
#[derive(Debug, Clone)]
pub(crate) struct KeyClock {
    /// One nominal frame interval, in microseconds.
    nominal_us: i64,
    /// The input periods count from: the first coded one, then each
    /// unscheduled key.
    origin: Option<FrameTime>,
    /// The last period served: the latest any coded input fell in. It never
    /// moves back when capture time does (a real timestamp earlier than the
    /// estimate placed for an input without one, a clock jump), so one
    /// deadline gives one key; only a restart, or the next coded input after
    /// a frame rate change, sets it afresh.
    last_period: u64,
    /// The nominal interval changed: the next coded input re-measures the
    /// period served at the new rate (`set_nominal`).
    remeasure: bool,
}

impl KeyClock {
    pub fn new(nominal_us: i64) -> Self {
        Self {
            nominal_us,
            origin: None,
            last_period: 0,
            remeasure: false,
        }
    }

    /// Timestamped inputs from now on are measured in nominal intervals of
    /// `nominal_us` (a frame rate change). The time already passed is then
    /// counted in the new intervals, so the period served is re-measured at
    /// the next coded input rather than kept.
    pub fn set_nominal(&mut self, nominal_us: i64) {
        self.nominal_us = nominal_us;
        self.remeasure = true;
    }

    /// Nominal frames from the origin to input `at`: its ordinal's distance
    /// untimed, its capture time's (rounded to the nearest interval) when
    /// timestamped.
    fn elapsed(&self, at: FrameTime) -> u64 {
        let Some(origin) = self.origin else {
            return 0;
        };
        if at.timed {
            let since = at.timestamp_us - origin.timestamp_us + self.nominal_us / 2;
            u64::try_from(since.max(0) / self.nominal_us.max(1)).unwrap_or(0)
        } else {
            at.ordinal.saturating_sub(origin.ordinal)
        }
    }

    /// The next deadline after period `served` has been served: nominal
    /// frames from the origin to the start of the period after it. The one
    /// deadline both the schedule ([`Self::is_due`]) and the horizon
    /// ([`Self::frames_to_next`]) read.
    fn deadline_after(served: u64, period_frames: u64) -> u64 {
        served.saturating_add(1).saturating_mul(period_frames)
    }

    /// The last period served once input `at` is coded: the one it falls
    /// in, or a later one already served (a capture time behind the last
    /// key's never serves a deadline twice); after a frame rate change, the
    /// one it falls in (`set_nominal`).
    fn served_once_coded(&self, at: FrameTime, period_frames: u64) -> u64 {
        let period = self.elapsed(at) / period_frames;
        if self.remeasure {
            period
        } else {
            self.last_period.max(period)
        }
    }

    /// Whether input `at` is a scheduled key: the first coded input, or the
    /// first at or past the next deadline not yet served, a period of
    /// `period_frames` nominal frames after the last one served.
    pub fn is_due(&self, at: FrameTime, period_frames: u64) -> bool {
        self.origin.is_none()
            || self.elapsed(at) >= Self::deadline_after(self.last_period, period_frames)
    }

    /// Nominal frames from input `at`, once coded, to the next scheduled
    /// key: the next deadline not yet served once `at` serves its own, so
    /// an input whose capture time falls behind a key already coded counts
    /// to the deadline after that key, not to the one it served.
    pub fn frames_to_next(&self, at: FrameTime, period_frames: u64) -> u64 {
        let served = self.served_once_coded(at, period_frames);
        Self::deadline_after(served, period_frames).saturating_sub(self.elapsed(at))
    }

    /// The horizon of input `at` once coded: nominal frames from it to the
    /// next scheduled key of a schedule every `period_frames` (`u64::MAX`:
    /// none, intra refresh replacing keys; `None` then). A key that
    /// `restarts` the schedule (unscheduled: requested, a scene cut) serves
    /// a whole period, as its restart will count it (period 60, a request at
    /// 55: 60, the next key at 115). Any other input, a scheduled key captured
    /// late included, serves the rest of the grid's period, which a scheduled
    /// key keeps (at nominal position 63: 57, the next key at 120).
    pub fn horizon(&self, at: FrameTime, period_frames: u64, restarts: bool) -> Option<u64> {
        (period_frames != u64::MAX && period_frames > 0).then(|| {
            if restarts {
                period_frames
            } else {
                self.frames_to_next(at, period_frames)
            }
        })
    }

    /// Input `at` was coded.
    pub fn coded(&mut self, at: FrameTime, period_frames: u64) {
        self.last_period = self.served_once_coded(at, period_frames);
        self.remeasure = false;
        self.origin.get_or_insert(at);
    }

    /// Input `at` was coded as a key that was not scheduled (requested, a
    /// scene cut): the schedule restarts from it.
    pub fn restart(&mut self, at: FrameTime) {
        self.origin = Some(at);
        self.last_period = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::KeyClock;
    use crate::timeline::FrameTime;

    const NOMINAL_US: i64 = 33_333;
    const PERIOD: u64 = 30;

    /// Input `ordinal`, captured at `time_us` when timestamped.
    fn input(ordinal: u64, time_us: Option<i64>) -> FrameTime {
        FrameTime {
            timestamp_us: time_us.unwrap_or(ordinal as i64 * NOMINAL_US),
            interval: None,
            timed: time_us.is_some(),
            ordinal,
        }
    }

    /// Keys of timestamped inputs at `times`, coding each.
    fn keys(times: impl IntoIterator<Item = i64>) -> Vec<usize> {
        let mut clock = KeyClock::new(NOMINAL_US);
        times
            .into_iter()
            .enumerate()
            .filter_map(|(i, t)| {
                let at = input(i as u64, Some(t));
                let due = clock.is_due(at, PERIOD);
                clock.coded(at, PERIOD);
                due.then_some(i)
            })
            .collect()
    }

    /// Keys of untimed inputs `0..count`, coding those `coded` accepts or
    /// that are due (a due input is never omitted).
    fn untimed_keys(count: u64, coded: impl Fn(u64) -> bool) -> Vec<u64> {
        let mut clock = KeyClock::new(NOMINAL_US);
        (0..count)
            .filter(|&i| {
                let at = input(i, None);
                let due = clock.is_due(at, PERIOD);
                if due || coded(i) {
                    clock.coded(at, PERIOD);
                }
                due
            })
            .collect()
    }

    #[test]
    fn nominal_spacing_keys_every_period_frames() {
        assert_eq!(keys((0..100).map(|i| i * NOMINAL_US)), [0, 30, 60, 90]);
        assert_eq!(untimed_keys(100, |_| true), [0, 30, 60, 90]);
    }

    #[test]
    fn skipped_frames_keep_keys_on_time() {
        // Every other capture skipped: keys every 15 coded frames, about a second apart.
        assert_eq!(
            keys((0..100).step_by(2).map(|i| i * NOMINAL_US)),
            [0, 15, 30, 45]
        );
    }

    #[test]
    fn inputs_not_coded_do_not_move_untimed_keys() {
        // Held or dropped inputs (here every input from 3 to 40 that is not
        // due) still count: the keys stay every 30 inputs.
        assert_eq!(
            untimed_keys(100, |i| !(3..=40).contains(&i)),
            [0, 30, 60, 90]
        );
    }

    #[test]
    fn one_deadline_gives_one_key_however_time_moves() {
        // Capture times that wander back and forth (estimates later than the
        // real capture that follows, clock jumps): never more keys than
        // periods reached.
        let mut state = 0x2545_f491_u32;
        let times: Vec<i64> = (0..600_i64)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                i * NOMINAL_US + i64::from(state % 40) * NOMINAL_US - 20 * NOMINAL_US
            })
            .collect();
        let keyed = keys(times.iter().copied());
        let origin = times[0];
        let reached = times
            .iter()
            .map(|t| (t - origin + NOMINAL_US / 2).max(0) / (NOMINAL_US * PERIOD as i64))
            .max()
            .unwrap_or(0);
        assert!(
            keyed.len() as i64 <= reached + 1,
            "{keyed:?}, {reached} periods"
        );
        // An estimate past the deadline, then a real capture just before it.
        assert_eq!(
            keys([
                0,
                29 * NOMINAL_US,
                30 * NOMINAL_US,
                29 * NOMINAL_US + 10,
                31 * NOMINAL_US
            ]),
            [0, 2]
        );
    }

    #[test]
    fn jitter_does_not_move_a_key() {
        let jittered = (0..61).map(|i| i * NOMINAL_US + if i % 2 == 0 { 3000 } else { -3000 });
        assert_eq!(keys(jittered), [0, 30, 60]);
    }

    #[test]
    fn a_long_gap_gives_one_key() {
        assert_eq!(
            keys([0, NOMINAL_US, 200 * NOMINAL_US, 201 * NOMINAL_US]),
            [0, 2]
        );
    }

    #[test]
    fn frames_to_next_counts_nominal_frames() {
        let mut clock = KeyClock::new(NOMINAL_US);
        clock.coded(input(0, Some(0)), PERIOD);
        assert_eq!(clock.frames_to_next(input(0, Some(0)), PERIOD), 30);
        assert_eq!(
            clock.frames_to_next(input(10, Some(10 * NOMINAL_US)), PERIOD),
            20
        );
        assert_eq!(clock.frames_to_next(input(10, None), PERIOD), 20);
    }

    /// Period 60, untimed inputs `0..=last` coded, the first a key.
    fn coded_through(last: u64) -> KeyClock {
        let mut clock = KeyClock::new(NOMINAL_US);
        for i in 0..=last {
            clock.coded(input(i, None), 60);
        }
        clock
    }

    #[test]
    fn a_requested_key_serves_a_whole_period() {
        // An off-grid request at input 55 restarts the clock: the next key
        // comes at 115, not at the grid's 60.
        let clock = coded_through(54);
        let at = input(55, None);
        assert!(!clock.is_due(at, 60));
        assert_eq!(clock.horizon(at, 60, true), Some(60));
        let mut restarted = clock;
        restarted.coded(at, 60);
        restarted.restart(at);
        assert_eq!(restarted.horizon(at, 60, false), Some(60));
        assert!(restarted.is_due(input(115, None), 60));
    }

    #[test]
    fn a_late_scheduled_key_keeps_the_grid() {
        // Captures 60 to 62 skipped: the key due at 60 is captured at 63 and
        // serves the grid's period to 120.
        let mut clock = KeyClock::new(NOMINAL_US);
        let at = |i: i64| input(i as u64, Some(i * NOMINAL_US));
        for i in 0..60 {
            clock.coded(at(i), 60);
        }
        assert!(clock.is_due(at(63), 60));
        assert_eq!(clock.horizon(at(63), 60, false), Some(57));
        clock.coded(at(63), 60);
        assert_eq!(clock.horizon(at(63), 60, false), Some(57));
        assert!(clock.is_due(at(120), 60));
    }

    #[test]
    fn a_capture_behind_a_served_key_counts_to_the_next_deadline() {
        // Period 60 at 30 fps: the key at nominal position 60 is coded, then
        // the next input's capture time falls back to position 59. Its
        // deadline was served by that key: it is not a key, and the next
        // key comes at 120, 61 intervals away (not the 1 left to 60).
        let mut clock = KeyClock::new(NOMINAL_US);
        let at = |i: i64| input(i as u64, Some(i * NOMINAL_US));
        for i in 0..=60 {
            clock.coded(at(i), 60);
        }
        let behind = input(61, Some(59 * NOMINAL_US));
        assert!(!clock.is_due(behind, 60));
        assert_eq!(clock.horizon(behind, 60, false), Some(61));
        clock.coded(behind, 60);
        assert!(!clock.is_due(at(119), 60));
        assert!(clock.is_due(at(120), 60));
    }

    #[test]
    fn no_horizon_without_scheduled_keys() {
        // Intra refresh replacing periodic keys (`u64::MAX`), or no period.
        let clock = coded_through(10);
        let at = input(11, None);
        assert_eq!(clock.horizon(at, u64::MAX, false), None);
        assert_eq!(clock.horizon(at, u64::MAX, true), None);
        assert_eq!(clock.horizon(at, 0, false), None);
    }

    #[test]
    fn a_frame_rate_change_keeps_untimed_keys_on_inputs() {
        let mut clock = KeyClock::new(NOMINAL_US);
        for i in 0..20 {
            clock.coded(input(i, None), PERIOD);
        }
        clock.set_nominal(2 * NOMINAL_US);
        assert!(!clock.is_due(input(29, None), PERIOD));
        assert!(clock.is_due(input(30, None), PERIOD));
    }

    #[test]
    fn a_forced_key_restarts_the_schedule() {
        let mut untimed = KeyClock::new(NOMINAL_US);
        for i in 0..=40 {
            untimed.coded(input(i, None), PERIOD);
        }
        untimed.restart(input(40, None));
        assert!(!untimed.is_due(input(60, None), PERIOD));
        assert!(untimed.is_due(input(70, None), PERIOD));
        assert_eq!(untimed.frames_to_next(input(45, None), PERIOD), 25);
        // Timed: a key requested at frame 40 moves the next one to frame 70.
        let mut timed = KeyClock::new(NOMINAL_US);
        let at = |i: i64| input(i as u64, Some(i * NOMINAL_US));
        for i in 0..=40 {
            timed.coded(at(i), PERIOD);
        }
        timed.restart(at(40));
        assert!(!timed.is_due(at(60), PERIOD));
        assert!(timed.is_due(at(70), PERIOD));
        assert_eq!(timed.frames_to_next(at(45), PERIOD), 25);
    }
}
