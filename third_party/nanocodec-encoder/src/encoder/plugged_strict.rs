//! The encoder's own strict buffer under a plugged rate controller
//! (`plugged_rate.rs`): with `RateControlConfig::strict_buffer` the encoder,
//! not the controller, owns the hard bound (`FrameParams::hard_room_bits`,
//! "the encoder enforces it whatever the controller answers").
//! The queue is kept on every plugged stream: frame hold's spare-budget
//! refinement reads its fullness (`hold.refine_fullness`).
//!
//! The bucket is the strict one of `LevelEngine::charge_strict` and
//! `nceval.cbr_stats.replay_buffer`: one
//! buffer drained at the target rate, a kept packet judged against the room
//! before its interval drains. Its room is what a single-layer strict
//! stream must keep (`frame_plan.rs` `recode_quantizer`:
//! capacity less the queue, no floor of one drain), and, as there, a
//! picture over it is re-coded past the usual re-code limit until it fits
//! or reaches the coarsest quantizer.

use super::Encoder;
use crate::backend::CodecBackend;
use crate::rate_control::api::{Attempt, Feedback, RateConfig, RateControl};
use std::time::Duration;

/// The strict buffer's queue, bits.
#[derive(Clone, Copy, Debug)]
pub(super) struct StrictQueue {
    /// The buffer, bits (`RateConfig::buffer_bits`).
    capacity: f64,
    /// The target drain, bits per second.
    drain_bps: f64,
    /// The drain of the interval running now, bits per second: the target
    /// in force at the input that started it. A rate change made after an
    /// input takes effect from the next interval, as the benchmark's
    /// replay (`nceval.rc_stability` `Run::overruns`, each frame drained at
    /// its own target) and the legacy engine's bucket
    /// (`LevelEngine::charge_strict`, drained when the frame is charged)
    /// count it. Drained at the new rate instead, the room at a rate cut
    /// was one interval's difference smaller than the controller's: the
    /// key at a 124 to 15 kbit/s cut (`rc_stability` `videos283`
    /// dip15for1s, H.264 medium flat) had a controller room of 11,032 bits
    /// against the encoder's 7,399 and was coded four times.
    interval_bps: f64,
    /// Bits queued now.
    queued: f64,
}

impl StrictQueue {
    /// A queue for `config`, starting at its `initial_queued_bits`.
    pub(super) fn new(config: &RateConfig) -> Self {
        Self {
            capacity: config.buffer_bits as f64,
            drain_bps: config.target_bps as f64,
            interval_bps: config.target_bps as f64,
            queued: (config.initial_queued_bits as f64).min(config.buffer_bits as f64),
        }
    }

    /// Take a new rate or buffer, keeping the queue whole: bits already sent
    /// stay queued and drain at the new rate, and the room is 0 until they
    /// have (as the engine keeps its occupancy, `LevelEngine::reconfigure`).
    /// Clipped to a smaller buffer, the next drain made room the channel did
    /// not have: a rate cut hid the overruns after it (review 2026-12-07:
    /// H.264, 300 ms strict, 900 to 30 kbit/s, five overruns reported as
    /// none).
    ///
    /// The queue has two readers, and both see the whole queue after a cut:
    /// the strict bound's room (any controller with `strict_buffer`), and
    /// frame hold's spare-budget gate (`hold.refine_fullness`) for a
    /// controller without a hold view of its own (`FixedShare`, RTC; the
    /// default controllers give their own). So a cut that leaves more
    /// queued than the new buffer also changes such a non-strict stream
    /// with hold on: [`Self::fullness`] reads 1 until the excess drains,
    /// and hold refines nothing meanwhile, as a full channel warrants.
    pub(super) fn reconfigure(&mut self, config: &RateConfig) {
        self.capacity = config.buffer_bits as f64;
        self.drain_bps = config.target_bps as f64;
    }

    /// The channel drained the queue for `elapsed`, the interval that ends
    /// at the input now starting; the next interval drains at the target
    /// in force now.
    pub(super) fn drain(&mut self, elapsed: Duration) {
        self.queued = (self.queued - self.interval_bps * elapsed.as_secs_f64()).max(0.);
        self.interval_bps = self.drain_bps;
    }

    /// The buffer, bits.
    pub(super) fn capacity_bits(&self) -> f64 {
        self.capacity
    }

    /// The most bits the next packet may take without overrunning.
    pub(super) fn room_bits(&self) -> u64 {
        (self.capacity - self.queued).max(0.) as u64
    }

    /// The share of the buffer queued (0 to 1): frame hold's
    /// `refine_fullness` gate, reported as
    /// `RateControlStats::buffer_fullness`.
    pub(super) fn fullness(&self) -> f64 {
        (self.queued / self.capacity.max(1.)).clamp(0., 1.)
    }

    /// A kept packet of `bits` arrived.
    pub(super) fn charge(&mut self, bits: u64) {
        self.queued += bits as f64;
    }
}

/// The planned step to code a picture again at when its coding at
/// `current_step` took `bits` over its hard `room`: scaled as if its size
/// were inversely proportional to the step (steeper than most measured
/// slopes, so one re-code usually fits; the caller re-codes again while it
/// does not).
pub(super) fn step_to_fit(current_step: f64, bits: u64, room: u64) -> f64 {
    current_step * bits as f64 / room.max(1) as f64
}

/// Whether a picture over the hard room at the coarsest quantizer, whose
/// coding realised `effective_step` against the `signalled` frame step, is
/// coded once more with every block at the frame step: only when some block
/// was finer, and only once (`flat`: the coding was already that one).
fn codes_flat(flat: bool, effective_step: f64, signalled: f64) -> bool {
    !flat && effective_step < signalled
}

impl<B: CodecBackend> Encoder<B> {
    /// The re-code of a picture already at the coarsest quantizer `current`
    /// and still over the hard room: once, at the same quantizer with every
    /// block at the frame's step (no map lent, no steering), where the
    /// coding refined any block finer than the frame. No offset can make a
    /// picture at the coarsest quantizer smaller, so a finer block there
    /// only spends bits the buffer does not have: T0 pictures of the
    /// `rc_stability` `videos283` VP9 medium L1T2 124k-dip15for1s dip, kept
    /// at qindex 255 with finer block-AQ leaves (effective step 212-222
    /// against 228.5) over a hard room of 0, overran the strict buffer
    /// (15,368 bits in the 1 s after the cut against 15,000). A picture that
    /// still does not fit is kept and counted as an overrun
    /// (`PluggedStats`, the CLI's warning), as before: the encoder's last
    /// resort, there being no coarser coding of it. The discarded coding,
    /// `attempt`, is reported to the controller (and its trace) as a trial,
    /// whose answer cannot apply (there is no coarser step); the kept flat
    /// coding reports itself as such (`KeptStats::flat_coding`).
    pub(super) fn flat_strict_retry(&mut self, current: u32, attempt: Attempt) -> Option<u32> {
        let plugged = self.plugged.as_mut()?;
        if !codes_flat(plugged.steering.flat, attempt.effective_step, attempt.step) {
            return None;
        }
        let _ = plugged.control.feedback(Feedback::Trial(attempt));
        plugged.steering.flat = true;
        plugged.steering.retried(None);
        Some(current)
    }

    /// Whether the coding being made is [`Self::flat_strict_retry`]'s.
    pub(super) fn coding_flat(&self) -> bool {
        self.plugged
            .as_ref()
            .is_some_and(|plugged| plugged.steering.flat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrameRate;

    fn config(buffer_bits: u64, initial_queued_bits: u64) -> RateConfig {
        RateConfig {
            target_bps: 100_000,
            peak_bps: None,
            buffer_bits,
            initial_queued_bits,
            optimal_queued_bits: None,
            frame_rate: FrameRate { num: 10, den: 1 },
            step_range: (1., 100.),
            max_step_change: None,
            max_frame_bits: None,
            drop: None,
            key_period: None,
            strict_buffer: false,
            requested: None,
            layers: Vec::new(),
        }
    }

    #[test]
    fn the_room_is_the_buffer_less_the_queue_after_the_drain() {
        let mut queue = StrictQueue::new(&config(50_000, 10_000));
        assert_eq!(queue.room_bits(), 40_000);
        queue.charge(30_000);
        assert_eq!(queue.room_bits(), 10_000);
        // A tenth of a second at 100 kbit/s drains 10,000 bits.
        queue.drain(Duration::from_millis(100));
        assert_eq!(queue.room_bits(), 20_000);
        queue.drain(Duration::from_secs(5));
        assert_eq!(queue.room_bits(), 50_000);
    }

    #[test]
    fn a_smaller_buffer_keeps_its_bits_queued() {
        let mut queue = StrictQueue::new(&config(50_000, 0));
        queue.charge(45_000);
        queue.reconfigure(&config(20_000, 0));
        assert_eq!(queue.room_bits(), 0);
        // A drain at the new rate makes no room while the queue is still
        // over the smaller buffer: 10,000 bits drained of 45,000.
        queue.drain(Duration::from_millis(100));
        assert_eq!(queue.room_bits(), 0);
        // Restored: the bits still queued, none lost to the cut.
        queue.reconfigure(&config(50_000, 0));
        assert_eq!(queue.room_bits(), 15_000);
    }

    #[test]
    fn only_a_coding_with_finer_blocks_is_coded_flat_and_only_once() {
        // Finer blocks at the coarsest quantizer: coded again flat.
        assert!(codes_flat(false, 212.6, 228.5));
        // Every block at the frame step: nothing a re-code could save.
        assert!(!codes_flat(false, 228.5, 228.5));
        // The flat coding itself: kept, over or not (the last resort).
        assert!(!codes_flat(true, 228.5, 228.5));
        assert!(!codes_flat(true, 212.6, 228.5));
    }

    #[test]
    fn the_interval_before_a_rate_change_drains_at_the_old_rate() {
        let mut queue = StrictQueue::new(&config(50_000, 0));
        queue.drain(Duration::ZERO);
        queue.charge(30_000);
        // Cut to a tenth of the rate after the packet: the tenth of a
        // second it was sent in still drains at 100 kbit/s.
        queue.reconfigure(&RateConfig {
            target_bps: 10_000,
            ..config(50_000, 0)
        });
        queue.drain(Duration::from_millis(100));
        assert_eq!(queue.room_bits(), 30_000);
        // The interval started after the cut drains at the new rate.
        queue.drain(Duration::from_millis(100));
        assert_eq!(queue.room_bits(), 31_000);
    }
}
