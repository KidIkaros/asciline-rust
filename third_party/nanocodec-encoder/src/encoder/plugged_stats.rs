//! Rate statistics read the same way under any rate controller
//! (`plugged_rate.rs`): what the encoder itself knows of the stream
//! ([`PluggedStats`]), not what a controller reports of itself: the public
//! statistics (`Encoder::rate_control_stats`), the misprediction verdict and
//! `rate.fail_on_misprediction` (`Encoder::rate_misprediction_summary`,
//! `FrameMetadata::rate_misprediction`), the WASM buffer getters and the
//! label dump's rate features all read them.
//!
//! The counters are kept on every plugged stream, whether or not anything
//! reads them, so they are a handful of adds and compares per picture: no
//! trace row, no allocation. What only a controller knows (its key loan) is
//! asked for only when the statistics are read.

use super::Encoder;
use super::plugged_rate::PluggedRate;
use super::plugged_spatial::KeptCount;
use crate::backend::CodecBackend;
use crate::params::RateParams;
use crate::rate_control::api::{KEY_LOAN_STATE, RateControl};
use crate::rate_control::{
    MispredictionSummary, MispredictionWatch, RateControlStats, RateMisprediction,
};

/// Whether a statistics read asks the controller for what only it knows:
/// its key loan (`debug_state`) and its own counts and plan
/// (`RateControl::statistics`), a few hundred instructions: not for a
/// per-frame read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Loan {
    /// Ask: the statistics carry them.
    Read,
    /// Do not: `key_loan_bits`, the controller's counts and its plan stay 0.
    Skipped,
}

/// The encoder's own counts of a plugged controller's stream.
#[derive(Clone, Debug)]
pub(super) struct PluggedStats {
    /// Each coded picture's first coding against the forecast its decision
    /// gave (`CodeDecision::forecast_bits`): the misprediction watch.
    watch: MispredictionWatch,
    /// The first coding of the picture being coded, bits.
    first_bits: Option<u64>,
    /// Whether the picture being coded was coded more than once.
    recoded: bool,
    /// Coded pictures, their bits and the largest.
    frames: u64,
    total_bits: u64,
    max_frame_bits: u64,
    /// The last coded picture's planned quantizer.
    quantizer: u32,
    /// The peak bucket: bits queued, drained at the peak
    /// rate and clamped to the buffer, and the drain of the input in hand not
    /// yet taken (a kept picture's bits and its interval's drain are judged
    /// together, as `LevelEngine::feedback` does).
    occupancy: f64,
    pending_drain: f64,
    /// The interval of the input in hand and the sum of every input's,
    /// held and dropped ones included, seconds: the statistics' clock
    /// (`actual_bps`, the watch's smallest miss).
    interval: f64,
    elapsed: f64,
    /// Kept pictures that overflowed the peak bucket
    /// (`RateControlStats::buffer_overflows`), and those over the encoder's
    /// strict queue's room on a strict stream (`strict_overruns`).
    overflows: u64,
    strict_overruns: u64,
    /// The room the last kept picture was judged against, bits.
    room_bits: f64,
    /// Inputs the controller dropped, and pictures coded more than once.
    dropped: u64,
    recoded_frames: u64,
}

impl PluggedStats {
    /// Counts of a stream coded with `params` (the watch's band and
    /// `rate.fail_on_misprediction`), starting at `quantizer`.
    pub(super) fn of(params: &RateParams, quantizer: u32) -> Self {
        Self {
            watch: MispredictionWatch::of(params),
            first_bits: None,
            recoded: false,
            frames: 0,
            total_bits: 0,
            max_frame_bits: 0,
            quantizer,
            occupancy: 0.,
            pending_drain: 0.,
            interval: 0.,
            elapsed: 0.,
            overflows: 0,
            strict_overruns: 0,
            room_bits: 0.,
            dropped: 0,
            recoded_frames: 0,
        }
    }

    /// Coding number `codings` (1 the first) of the picture took `bits`.
    /// The first codings of a spatial unit's pictures add up: the unit is
    /// counted as one picture.
    pub(super) fn coded(&mut self, bits: u64, codings: u32) {
        if codings <= 1 {
            self.first_bits = Some(self.first_bits.unwrap_or(0) + bits);
        } else {
            self.recoded = true;
        }
    }

    /// An input of `seconds` passed: its interval drains the peak bucket at
    /// `peak_bps`.
    pub(super) fn advance(&mut self, seconds: f64, peak_bps: f64) {
        let drain = peak_bps * seconds;
        self.occupancy =
            (self.occupancy - std::mem::replace(&mut self.pending_drain, drain)).max(0.);
        self.interval = seconds;
        self.elapsed += seconds;
    }

    /// Kept bits per second of input time so far.
    pub(super) fn actual_bps(&self) -> f64 {
        if self.elapsed > 0. {
            self.total_bits as f64 / self.elapsed
        } else {
            0.
        }
    }

    /// The peak bucket's share of the buffer `capacity` queued (0 to 1).
    pub(super) fn fullness(&self, capacity: f64) -> f64 {
        ((self.occupancy - self.pending_drain) / capacity.max(1.)).clamp(0., 1.)
    }

    /// The picture was kept: `bits` at planned `quantizer`, in a buffer of
    /// `capacity` bits, where the encoder's strict queue had `room` bits
    /// before it (`strict` when that room is a hard bound), its decision
    /// forecast its first coding at `forecast` bits, at a target of
    /// `target_bps` (the watch's smallest miss is in the input's drains of
    /// it, so a miss is judged against the channel's time, not frames).
    pub(super) fn kept(
        &mut self,
        (bits, quantizer): (u64, u32),
        (capacity, room, strict): (f64, u64, bool),
        forecast: Option<f64>,
        target_bps: f64,
    ) {
        let first = self.first_bits.take().unwrap_or(bits);
        match forecast {
            Some(forecast) => {
                let frame_bits = target_bps * self.interval;
                self.watch
                    .observe(self.frames, (forecast, first), bits, frame_bits);
            }
            // No forecast (a repeat, a forced quantizer, a controller that
            // gives none): nothing to judge.
            None => self.watch.clear_latest(),
        }
        self.occupancy += bits as f64 - std::mem::take(&mut self.pending_drain);
        self.overflows += u64::from(self.occupancy > capacity);
        self.occupancy = self.occupancy.clamp(0., capacity);
        // Judged before the packet's interval drains, as the strict buffer
        // judges it (`LevelEngine::charge_strict`).
        self.strict_overruns += u64::from(strict && bits > room);
        self.room_bits = room as f64;
        self.recoded_frames += u64::from(std::mem::take(&mut self.recoded));
        self.frames += 1;
        self.total_bits = self.total_bits.saturating_add(bits);
        self.max_frame_bits = self.max_frame_bits.max(bits);
        self.quantizer = quantizer;
    }

    /// The controller dropped an input.
    pub(super) fn dropped(&mut self) {
        self.dropped += 1;
        (self.first_bits, self.recoded) = (None, false);
    }
}

/// The key loan a controller's state reports ([`KEY_LOAN_STATE`]), if any.
fn key_loan_of(state: &[(&'static str, f64)]) -> Option<f64> {
    state
        .iter()
        .find_map(|&(name, value)| (name == KEY_LOAN_STATE).then_some(value))
}

/// The forecast of the picture in hand's first coding, bits.
fn forecast_bits(plugged: &PluggedRate) -> Option<f64> {
    plugged.forecast_bits
}

impl<B: CodecBackend> Encoder<B> {
    /// The bits of the last key's planned loan not yet repaid by the
    /// pictures after it, as the controller in force reports it; `None` in
    /// fixed-QP mode and for a controller that keeps no key loan (it
    /// reports none under [`KEY_LOAN_STATE`]). Read on demand: a plugged
    /// controller's state is asked for only here.
    #[must_use]
    pub fn rate_key_loan_bits(&self) -> Option<f64> {
        match self.plugged.as_ref() {
            Some(_) => key_loan_of(&self.rate_controller_state()),
            None => self.rate_control_stats().map(|stats| stats.key_loan_bits),
        }
    }

    /// A plugged controller's own state now (`RateControl::debug_state`;
    /// empty in fixed-QP mode). Read on
    /// demand, for logs.
    #[must_use]
    pub fn rate_controller_state(&self) -> Vec<(&'static str, f64)> {
        self.plugged
            .as_ref()
            .map_or_else(Vec::new, |plugged| plugged.control.debug_state())
    }

    /// The controller's statistics, field by field: the encoder's own counts
    /// and queue (`current_quantizer`, `buffer_fullness`, `actual_bps`,
    /// `total_bits`, `frames`, `target_bps`, `buffer_overflows`,
    /// `max_frame_bits`, `dropped_frames`, `recoded_frames`,
    /// `strict_overruns`, `mispredicted_frames`, `plan.strict_room_bits`),
    /// the key loan the controller reports (`key_loan_bits`, read as `loan`
    /// says), and what the controller counts and plans itself
    /// (`RateControl::statistics`: `peak_overflows`,
    /// `target_unreachable_frames` and the rest of `plan`; 0 for a
    /// controller that keeps none). Review 2026-12-07: the controller's part
    /// read 0 under the default controller, which computes it.
    pub(super) fn plugged_rate_stats(&self, loan: Loan) -> Option<RateControlStats> {
        let plugged = self.plugged.as_ref()?;
        let counts = &plugged.stats;
        let target_bps = plugged.config.target_bps;
        let mut stats = RateControlStats::start(counts.quantizer, target_bps);
        stats.buffer_fullness = counts.fullness(plugged.queue.capacity_bits());
        stats.actual_bps = counts.actual_bps();
        stats.total_bits = counts.total_bits;
        stats.frames = counts.frames;
        stats.buffer_overflows = counts.overflows;
        stats.max_frame_bits = counts.max_frame_bits;
        stats.dropped_frames = counts.dropped;
        stats.recoded_frames = counts.recoded_frames;
        stats.strict_overruns = counts.strict_overruns;
        stats.mispredicted_frames = counts.watch.summary().count;
        if loan == Loan::Read {
            stats.key_loan_bits = self.rate_key_loan_bits().unwrap_or(0.);
            if let Some(own) = plugged.control.statistics() {
                stats.peak_overflows = own.peak_overflows;
                stats.target_unreachable_frames = own.target_unreachable_frames;
                stats.plan = own.plan;
            }
        }
        stats.plan.strict_room_bits = counts.room_bits;
        Some(stats)
    }

    /// A plugged controller's misprediction verdict over the stream so far.
    pub(super) fn plugged_misprediction_summary(&self) -> Option<MispredictionSummary> {
        Some(self.plugged.as_ref()?.stats.watch.summary().clone())
    }

    /// The picture just kept's gross misprediction under a plugged
    /// controller.
    pub(super) fn plugged_last_misprediction(&self) -> Option<RateMisprediction> {
        self.plugged.as_ref()?.stats.watch.latest()
    }

    /// The label dump's rate features (buffer fullness, budget, level and
    /// cadence offset): the encoder's queue fullness, the decision's target
    /// bits, the
    /// inter level the encoder follows (`plugged_inter_level`) and the
    /// picture's planned quantizer's offset from it; NaN where unknown.
    pub(super) fn plugged_label_rate(&self, quantizer: u32) -> Option<[f32; 4]> {
        let plugged = self.plugged.as_ref()?;
        let level = self.plugged_inter_level();
        Some([
            plugged.stats.fullness(plugged.queue.capacity_bits()) as f32,
            plugged.target_bits.map_or(f32::NAN, |bits| bits as f32),
            level.map_or(f32::NAN, |level| level as f32),
            level.map_or(f32::NAN, |level| quantizer as f32 - level as f32),
        ])
    }

    /// Count the coding (`codings`, 1 the first) of the picture in hand.
    pub(super) fn note_plugged_coding(&mut self, bits: u64, codings: u32) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.stats.coded(bits, codings);
        }
    }

    /// Count the picture in hand kept at `bits` (native quantizer `coded`),
    /// before the encoder's queue is charged with it and the controller hears
    /// of it, as `count` says (a spatial unit is counted at its last
    /// picture, with its totals). A picture the encoder coded at a step
    /// other than the decision priced (a forced `--qp-replay` quantizer, a
    /// coded repeat at the last picture's) has its forecast judged by neither
    /// the watch nor the trace, and a repeat is recorded at the quantizer it
    /// was coded at.
    pub(super) fn note_plugged_kept(&mut self, bits: u64, coded: u32, count: KeptCount) {
        let repeating = self.repeating;
        let Some(plugged) = self.plugged.as_mut() else {
            return;
        };
        let overridden = repeating || plugged.forced.is_some();
        if overridden {
            plugged.control.note_step_overridden();
        }
        let quantizer = if repeating {
            coded
        } else {
            plugged.quantizer.unwrap_or(coded)
        };
        let forecast = forecast_bits(plugged).filter(|_| !overridden);
        let (bits, room, forecast) = match count {
            KeptCount::Picture => (bits, plugged.queue.room_bits(), forecast),
            KeptCount::InUnit => return,
            KeptCount::Unit(unit) => (unit.bits, unit.room_before, unit.forecast),
        };
        let room = (plugged.queue.capacity_bits(), room, plugged.strict);
        let target_bps = plugged.config.target_bps as f64;
        plugged
            .stats
            .kept((bits, quantizer), room, forecast, target_bps);
    }

    /// The input in hand's interval passes, the interval the controller's
    /// `advance` was given (the first input, which has no interval of its
    /// own, at the nominal rate).
    pub(super) fn drain_plugged_stats(&mut self) {
        let nominal = 1. / self.nominal_fps().max(f64::MIN_POSITIVE);
        let Some(plugged) = self.plugged.as_mut() else {
            return;
        };
        let seconds = if plugged.elapsed.is_zero() {
            nominal
        } else {
            plugged.elapsed.as_secs_f64()
        };
        let peak_bps = plugged.config.peak_rate_bps() as f64;
        plugged.stats.advance(seconds, peak_bps);
    }

    /// Count an input the plugged controller dropped.
    pub(super) fn note_plugged_drop(&mut self) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.stats.dropped();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The target, bits per second: one 0.1 s interval drains 10,000 bits.
    const TARGET_BPS: f64 = 100_000.;
    /// The interval of each input in the tests, seconds.
    const INTERVAL: f64 = 0.1;

    fn stats() -> PluggedStats {
        PluggedStats::of(&RateParams::default(), 30)
    }

    /// A buffer of this many bits.
    const CAPACITY: f64 = 8_000.;

    #[test]
    fn the_peak_bucket_overflows_with_its_drain_and_a_strict_room_overruns() {
        let mut stats = stats();
        // 5,000 bits after a 2,000-bit drain: 3,000 queued.
        stats.advance(INTERVAL, 20_000.);
        stats.kept((5_000, 30), (CAPACITY, 4_000, false), None, TARGET_BPS);
        assert!((stats.fullness(CAPACITY) - 3_000. / CAPACITY).abs() < 1e-9);
        // 3,000 + 7,000 - 2,000 = 8,000: full, not over; then 2,000 more is.
        stats.advance(INTERVAL, 20_000.);
        stats.kept((7_000, 30), (CAPACITY, 4_000, false), None, TARGET_BPS);
        stats.advance(INTERVAL, 20_000.);
        stats.kept((4_000, 30), (CAPACITY, 4_000, true), None, TARGET_BPS);
        assert_eq!((stats.overflows, stats.strict_overruns), (1, 0));
        // Over the strict room on a strict stream.
        stats.advance(INTERVAL, 20_000.);
        stats.kept((4_001, 30), (CAPACITY, 4_000, true), None, TARGET_BPS);
        assert_eq!(stats.strict_overruns, 1);
        // A held interval drains without a picture.
        stats.advance(INTERVAL, 20_000.);
        stats.advance(INTERVAL, 20_000.);
        assert!(stats.fullness(CAPACITY) < 1.);
        assert_eq!((stats.frames, stats.max_frame_bits), (4, 7_000));
    }

    #[test]
    fn the_first_coding_is_judged_against_the_forecast_and_re_codes_are_counted() {
        let mut stats = stats();
        stats.advance(INTERVAL, 2. * TARGET_BPS);
        // First coding at ten times its forecast, re-coded to fit.
        stats.coded(100_000, 1);
        stats.coded(20_000, 2);
        stats.kept(
            (20_000, 34),
            (CAPACITY, 1_000_000, false),
            Some(10_000.),
            TARGET_BPS,
        );
        let flagged = stats.watch.latest().expect("a tenfold miss is flagged");
        assert_eq!((flagged.coded_bits, flagged.kept_bits), (100_000, 20_000));
        assert_eq!(stats.recoded_frames, 1);
        // Within the band, and a picture without a forecast: not flagged.
        stats.coded(11_000, 1);
        stats.kept(
            (11_000, 34),
            (CAPACITY, 1_000_000, false),
            Some(10_000.),
            TARGET_BPS,
        );
        assert!(stats.watch.latest().is_none());
        stats.kept((90_000, 34), (CAPACITY, 1_000_000, false), None, TARGET_BPS);
        assert!(stats.watch.latest().is_none());
        assert_eq!((stats.watch.summary().count, stats.recoded_frames), (1, 1));
        assert_eq!(stats.max_frame_bits, 90_000);
        // 121,000 bits kept over one 0.1 s interval.
        assert!((stats.actual_bps() - 1_210_000.).abs() < 1e-6);
    }
}
