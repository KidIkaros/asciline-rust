//! Frame budgets and buffer room: the uniform and phased inter budgets, the
//! channel drain, debt and debit, the strict, window and ledger rooms, and the
//! recode ceiling.

use super::{DEBIT_MAX_BUFFERS, LevelEngine, MAX_BUDGET_CORRECTION, MIN_BUDGET_CORRECTION};

/// Scale a scheduled picture allocation by the excess bits as a share of
/// buffer capacity. The strict packet room is an independent hard limit.
pub(super) fn debt_adjusted(scheduled: f64, excess: f64, capacity: f64) -> f64 {
    scheduled * (1. - excess / capacity).clamp(MIN_BUDGET_CORRECTION, MAX_BUDGET_CORRECTION)
}

impl LevelEngine {
    /// The frame budget the stream aims at on average: the target's bits
    /// per frame. Budgets, key loans and the debt all read it, so the stream
    /// converges to the target; the buffer bounds keep its bursts inside the
    /// buffer, so no margin under the target is needed (owner, 2026-12-09).
    pub(super) fn uniform_budget(&self) -> f64 {
        self.channel_drain()
    }

    /// The target's bits per frame interval: what a strict-CBR channel
    /// drains from a receiver's buffer.
    pub(super) fn channel_drain(&self) -> f64 {
        self.settings.config.target_bps as f64 / self.frame_fps
    }

    /// The skip-aware budget scale of the next frame: 1 for keys.
    pub(super) fn skip_scale(&self, key: bool) -> f64 {
        if key {
            1.
        } else {
            self.skip_budget.scale(self.bits_per_pixel())
        }
    }

    /// The target's bits per frame per luma sample (`bpp_curve.rs`).
    pub(super) fn bits_per_pixel(&self) -> f64 {
        self.channel_drain() / self.pixels.max(1.)
    }

    /// Inter-frame budget of the repayment phase of a key at `boost` times
    /// it: the key plus `repay_frames - 1` inter frames at it spend exactly
    /// the uniform budget over the phase.
    pub(super) fn phase_inter_budget(&self, boost: f64) -> f64 {
        let frames = f64::from(self.repay_frames());
        self.uniform_budget() * frames / (frames - 1. + boost)
    }

    /// Inter-frame budget of the current key's repayment phase.
    pub(super) fn loan_inter_budget(&self) -> f64 {
        self.phase_inter_budget(self.loan_boost)
    }

    /// The held frames' budget each coded inter frame spends.
    pub(super) fn held_budget(&self) -> f64 {
        self.held_per_frame
    }

    /// Budget of the next inter frame: the repayment-phase budget, then the
    /// uniform budget once the phase is over.
    pub(super) fn inter_budget(&self) -> f64 {
        if self.frames_since_key >= self.repay_frames() {
            self.uniform_budget()
        } else {
            self.loan_inter_budget()
        }
    }

    pub(super) fn budget(&self, key: bool) -> f64 {
        self.budget_at(key, self.frame_skip_scale)
    }

    /// [`Self::budget`] at skip-budget scale `skip_scale`.
    pub(super) fn budget_at(&self, key: bool, skip_scale: f64) -> f64 {
        let s = self.settings;
        let mut scheduled = if key {
            let boost = self.key_boost();
            self.phase_inter_budget(boost) * boost
        } else {
            self.inter_budget() * self.share.budget_scale * skip_scale + self.held_budget()
        };
        if !key && self.share.reallocated_bits > 0. {
            scheduled += self.share.reallocated_bits;
        }
        if !key {
            scheduled += self.loss.inter_refine_bonus();
        }
        let excess = self.excess() + self.debit;
        let external_cap = if key {
            self.share.room_bits
        } else {
            self.share
                .room_bits
                .max(self.uniform_budget() + self.share.reallocated_bits)
        };
        let adjusted = debt_adjusted(scheduled, excess, s.capacity);
        let adjusted = if key {
            adjusted
        } else {
            self.headroom_bounded(scheduled, adjusted)
        };
        adjusted
            .min(s.peak / self.frame_fps + (s.capacity - self.occupancy))
            .min(self.strict_room(key))
            .min(external_cap)
            .min(self.loss.budget_cap(key, self.uniform_budget()))
            .max(1.)
    }

    /// An inter frame's `adjusted` budget with the undershoot credit it
    /// draws beyond `scheduled` bounded by the strict buffer's headroom
    /// (`rate.credit_headroom` H): the credited budget never plans the strict
    /// bucket past H buffers after the frame's drain, and never falls below
    /// `scheduled`, so the credit tapers to nothing as the bucket nears the
    /// line rather than switching off at it. Credit not drawn stays banked
    /// for a frame with room. Why: drawn whatever the bucket, the credit a
    /// start-up undershoot banks held H.264's steady strict bucket at
    /// 0.9-1.0 buffers (fixed L1T2, static-recovery test), leaving a
    /// starved key's next base frame no burst room. Inert at H >= 1 and
    /// without a strict buffer; a debt (budget under `scheduled`) is never
    /// bounded.
    fn headroom_bounded(&self, scheduled: f64, adjusted: f64) -> f64 {
        if adjusted <= scheduled || self.credit_headroom >= 1. || self.recode_ceiling() <= 0. {
            return adjusted;
        }
        let line = self.credit_headroom * self.settings.capacity - self.strict_occupancy
            + self.channel_drain();
        adjusted.min(scheduled.max(line))
    }

    /// Debt beyond the scheduled key loan: what the correction repays.
    pub(super) fn excess(&self) -> f64 {
        self.fullness - self.settings.capacity / 2. - self.scheduled_debt()
    }

    /// Debt repaid on schedule: the key's loan.
    fn scheduled_debt(&self) -> f64 {
        self.scheduled_key_debt
    }

    /// The debit term, after a frame interval: the debt correction alone
    /// is proportional, and on content whose bits come in one-sided bursts
    /// (static refinement: 0.5-1.1 buffers every 1-3 s, each repaid over
    /// about 1 s) its excess settles at a positive mean, so the stream runs
    /// above the target line (`long_static_chirla_s024c2` AV1 400 kbps:
    /// +0.4 buffer on average over 30 s). The term integrates the excess
    /// over the repay horizon and adds it to the correction both ways, so a
    /// lasting excess is repaid and a lasting undershoot is spent: the
    /// stream aims at the target, not under it (owner, 2026-12-09: aiming
    /// under is unjustified while the buffer is respected). The integral
    /// holds at most [`DEBIT_MAX_BUFFERS`] of excess, and the debt and the
    /// integral together at most `rate.debit_credit` buffers of undershoot,
    /// so cheap stretches do not fund unbounded later bursts.
    pub(super) fn debit(&mut self) {
        let integral = self.debit;
        let floor = self.settings.capacity / 2. + self.scheduled_debt()
            - self.debit_credit * self.settings.capacity;
        self.fullness = self.fullness.max(floor);
        let horizon = (self.key_repay_seconds * self.frame_fps).max(1.);
        let most = DEBIT_MAX_BUFFERS * self.settings.capacity;
        // The debt and the integral together bank at most the credit limit.
        let credit = (self.debit_credit * self.settings.capacity + self.excess()).max(0.);
        self.debit = (integral + self.excess() / horizon).clamp(-credit, most);
    }

    /// Bits the next frame may take, with `rate.recode_overflow`, before the
    /// buffer drained at the target rate (what a strict-CBR receiver holds)
    /// would pass the frame's ceiling (`recode_ceiling`) times its capacity;
    /// unbounded otherwise. The frame budget
    /// stays within it too, so a planned frame never aims past the room that
    /// a re-code would enforce.
    ///
    /// An inter frame may always take the drain of its interval: one that
    /// small does not raise the bucket, so a buffer a planned key left above
    /// the ceiling drains at the key's repayment pace instead of starving the
    /// frames after it (AV2 `static_cam22` at 300 kbps, key at 1.18 buffers
    /// under a former 1.1 inter ceiling: worst-1% PSNR-Y BD +22%).
    pub(super) fn strict_room(&self, key: bool) -> f64 {
        let ceiling = self.recode_ceiling();
        let buffer = if ceiling <= 0. {
            f64::INFINITY
        } else {
            let room = ceiling * self.settings.capacity - self.strict_occupancy;
            if key && self.holds_still_key() {
                // A still scene's key may take `rate.key_hold_still` buffers whatever the
                // debt: the frames after it repay it.
                room.max(self.settings.capacity * self.still.key_hold_buffers)
            } else if key {
                room
            } else {
                room.max(self.channel_drain())
            }
        };
        buffer
            .min(self.ledger_room(key))
            .min(self.reserve_room(key))
            .min(self.loss.recode_room(key, self.uniform_budget()))
    }

    /// The room an inter frame leaves the later frame that needs it: the
    /// next base-layer frame, for a frame off the base chain, and the next
    /// scheduled key. Unbounded for keys.
    ///
    /// A frame nothing on the base chain inherits (a T1 or top-layer frame
    /// of a layered mini-GOP, `LayerPosition::refreshes_base_chain`) leaves
    /// the next base frame all of the strict buffer's burst room: it takes at
    /// most the interval's drain, the floor every inter frame keeps, so it
    /// never raises the strict bucket. A burst there buys a picture the base
    /// chain never inherits: a disposable top-layer picture, or a referenced
    /// L1T3 middle picture, whose refinement only its T2 pictures read, never
    /// the next T0. The room it spends is the base frame's, whose refinement
    /// the whole chain inherits: after a starved key with the strict
    /// bucket at 0.9 buffers (H.264 Default, fixed L1T2, static-recovery
    /// test), the T1 frame after the key took 7.5 of the 7.6 kbit room (5.7
    /// kbit planned against a 1.7 kbit budget), and the next T0 frame was
    /// re-coded from QP 39 to 50 within one drain: static half 26.0 against
    /// 43.4 dB undisturbed (36.8 dB with this bound). Without a strict
    /// buffer (`rate.recode_overflow` 0) there is no burst room to keep.
    fn reserve_room(&self, key: bool) -> f64 {
        if !key && !self.current_inherited && self.recode_ceiling() > 0. {
            // The key's reserve never bounds a frame under one drain, so
            // this is the tighter of the two.
            return self.channel_drain();
        }
        self.key_reserve_room(key)
    }

    /// The room an inter frame leaves the next scheduled key
    /// (`rate.key_reserve`; unbounded for keys, without periodic keys and
    /// when off): the most it may take so that, after the frames up to the
    /// key drain at their channel rates (and take nothing), the key still
    /// has `rate.key_reserve` of the room it would have with empty buffers
    /// in both the peak bucket (`occupancy`) and the strict one
    /// (`strict_occupancy`). A frame `k` frames before the key leaves the
    /// key a bucket's room less what it adds beyond `k` drains, so its room
    /// is the bucket's room now plus `k` drains less the reserve.
    ///
    /// Why: a key's quantizer is capped by `key_allowance`, which reads the
    /// buckets' occupancy at the key; a burst in the second before it (a
    /// still scene refining, an event) cannot be drained in time, and the
    /// key the next period inherits is starved (AV1 Fast base-only,
    /// `pool_external_meva_admin_720p_536p` 194k: a 125 kbit inter frame
    /// four frames before the key left the peak bucket 131 kbit of the
    /// key's 207 kbit, key 93 kbit and 2.6 dB below Fast's). The key may
    /// not borrow past the physical buffer instead, so the frames before
    /// it keep its room. At least the interval's drain, like any inter
    /// frame: a frame that small does not raise the buckets.
    fn key_reserve_room(&self, key: bool) -> f64 {
        let Some(frames) = self
            .key_schedule
            .frames_to_key
            .filter(|_| !key && self.key_reserve > 0.)
        else {
            return f64::INFINITY;
        };
        let frames = frames as f64;
        let s = self.settings;
        let reserve = self.key_reserve * self.empty_key_allowance();
        if !reserve.is_finite() {
            return f64::INFINITY;
        }
        let peak_drain = s.peak / self.frame_fps;
        let peak = peak_drain + s.capacity - self.occupancy + peak_drain * frames;
        let ceiling = self.recode_ceiling();
        let strict = if ceiling > 0. {
            ceiling * s.capacity - self.strict_occupancy + self.channel_drain() * frames
        } else {
            f64::INFINITY
        };
        (peak.min(strict) - reserve).max(self.channel_drain())
    }

    /// Length of a key-period ledger period: the key period's duration, or
    /// the key repay horizon without periodic keys.
    pub(super) fn ledger_seconds(&self) -> f64 {
        if self.period == 0 || self.period == u32::MAX {
            self.key_repay_seconds
        } else {
            f64::from(self.period) / self.frame_fps
        }
    }

    /// The key-period ledger's room for an inter frame (`rate.period_ceiling`;
    /// unbounded for keys and when off): what the rest of the key period can
    /// repay of the spend above the target line.
    pub(super) fn ledger_room(&self, key: bool) -> f64 {
        if key {
            return f64::INFINITY;
        }
        let target = self.settings.config.target_bps as f64;
        let mut debt = self.stats.total_bits as f64 - target * self.elapsed;
        let bonus = self.share.reallocated_bits.max(0.);
        if self.ledger_transferred_bits != 0. || bonus > 0. {
            debt += self.ledger_transferred_bits - bonus;
        }
        let ceiling = self.recode_ceiling();
        let strict = if ceiling > 0. {
            let mut s = ceiling * self.settings.capacity - self.strict_occupancy;
            if bonus > 0. {
                s += bonus;
            }
            s
        } else {
            f64::INFINITY
        };
        let room = (strict, self.still_share);
        self.still.ledger_room(target / self.frame_fps, debt, room)
    }

    /// The re-code ceiling (0 = off).
    pub(super) fn recode_ceiling(&self) -> f64 {
        self.recode.ceiling(self.settings.config.strict_buffer)
    }

    /// Nominal scheduled inter-frame budget (before any layer share).
    pub(crate) fn inter_frame_budget(&self) -> f64 {
        self.inter_budget()
    }

    /// Forfeit `unspent_bits` that `S0` handed to `S1` on an inter temporal
    /// unit so `S0` does not bank them as negative debt credit to force a
    /// finer `S0` quantizer on subsequent frames.
    pub(crate) fn forfeit_unspent_inter_bits(&mut self, unspent_bits: f64) {
        if unspent_bits <= 0.0 {
            return;
        }
        self.fullness += unspent_bits;
        self.ledger_transferred_bits += unspent_bits;
        self.target_occupancy =
            (self.target_occupancy + unspent_bits).clamp(0.0, self.settings.capacity);
        self.strict_occupancy = (self.strict_occupancy + unspent_bits).max(0.0);
    }

    /// A held frame's interval that sends `bits` (0: nothing).
    pub(super) fn held_interval(&mut self, bits: f64) {
        let budget = self.inter_budget();
        self.held_pending += budget;
        self.fullness += bits - (self.uniform_budget() - budget);
        self.drain_interval(bits);
        self.debit();
    }

    /// The current frame's interval passes with no bits coded.
    pub(super) fn pass_interval(&mut self) {
        self.fullness -= self.uniform_budget();
        self.drain_interval(0.);
        self.debit();
    }

    /// The current frame's interval, carrying `bits`, drains the buffers
    /// and the key's loan schedule (`pass_interval` without the debt
    /// credit).
    fn drain_interval(&mut self, bits: f64) {
        let uniform = self.uniform_budget();
        let drain = self.channel_drain();
        let capacity = self.settings.capacity;
        self.scheduled_key_debt =
            (self.scheduled_key_debt - (uniform - self.inter_budget())).max(0.);
        self.frames_since_key = self.frames_since_key.saturating_add(1);
        self.occupancy =
            (self.occupancy + bits - self.settings.peak / self.frame_fps).clamp(0., capacity);
        self.target_occupancy = (self.target_occupancy + bits - drain).clamp(0., capacity);
        self.charge_strict(bits, drain);
        self.elapsed += 1. / self.frame_fps;
        self.stats.key_loan_bits = self.scheduled_key_debt;
        self.stats.buffer_fullness = (self.occupancy / self.settings.capacity).clamp(0., 1.);
        self.stats.actual_bps = self.stats.total_bits as f64 / self.elapsed;
    }
}
