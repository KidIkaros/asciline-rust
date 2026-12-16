//! Each frame's plan: the quantizer selection at frame start, forced and
//! traced plans, in-frame bounds and recodes, frame drops and holds, and the
//! bit predictions they rest on.

use super::size_model::PICTURE;
use super::{
    Complexity, ForcedQuantizer, FrameCoding, HELD_TIME_FRAMES, INTER_MODEL, KEY_MODEL, LayerShare,
    LevelEngine, MODEL_CLASSES, RECODE_EXPONENT_RANGE, RatePlanTrace,
};
use crate::layer::LayerPosition;
use crate::qp_cadence::{MotionHint, nearest_quantizer, step_ratio};

/// How much finer than the picture shown a spare-budget refinement is
/// planned at least, in H.264 QP (one quantizer step).
const REFINE_STEP_QP: f64 = 1.;
/// How far past its cap the stream's first key may land before it is coded
/// again (`LevelEngine::first_key_bound`): the learned model's forecast miss
/// on real first keys, at most 1.27x (64 keys at cap 12: 8 clips x 6 codecs
/// at medium, benchmark CBR, 2026-12-09), so a key it forecast within that
/// keeps its one coding and only a miss past it pays a re-code.
const FIRST_KEY_BOUND_SLACK: f64 = 1.3;

impl LevelEngine {
    /// Sync `last_inter_quantizer` to `current` after an inter-frame recode so
    /// subsequent inter frames step from the post-recode quantizer rather than
    /// the discarded trial's.
    pub(crate) fn sync_inter_level_after_recode(&mut self) {
        if !self.last_key {
            self.last_inter_quantizer = Some(self.current);
        }
    }

    /// Record a recode triggered by the combined temporal-unit CBR buffer
    /// (`CombinedCbrBuffer`) so the layer controller learns from the discarded
    /// trial and updates its active quantizer to `new_q`. The trial is learnt
    /// and stored at the step its blocks realised, `self.current`'s step times
    /// `realised_ratio`, the coordinate [`Self::recode_quantizer`] measures a
    /// later coding's slope in.
    pub(crate) fn record_external_recode(
        &mut self,
        new_q: u32,
        discarded_bits: u64,
        realised_ratio: f64,
    ) {
        let realised_ratio = self.valid_ratio(realised_ratio);
        let effective_step = self.steps[self.current as usize] * realised_ratio;
        let size = discarded_bits as f64;
        // The combined buffer reports no signalled step: the trial was
        // coded at the planned one.
        let step = self.sample_step(self.current);
        self.observe_coding(step, step * realised_ratio, discarded_bits);
        if self.coding.recodes == 0 {
            self.stats.recoded_frames += 1;
            self.coding.first_bits = Some(discarded_bits);
        }
        self.coding.recodes += 1;
        self.coding.trial = Some((effective_step, size));
        self.current = new_q.clamp(self.settings.min, self.settings.max);
        if !self.last_key {
            self.last_inter_quantizer = Some(self.current);
        }
    }

    /// Start planning a frame with its `share` of a combined buffer: the
    /// key-period ledger counts the frames left in its period.
    pub(super) fn begin_frame(&mut self, index: u64, share: &LayerShare) {
        let period = u64::from(self.period);
        let to_key = self.to_key(index);
        let periodic = period > 0 && self.period != u32::MAX;
        self.still
            .set_loan_spans_period(periodic && self.repay_frames() >= self.period);
        self.still
            .plan_period(self.elapsed, self.ledger_seconds(), self.frame_fps, to_key);
        self.key_schedule.frames_to_key = to_key;
        self.share = *share;
    }

    /// [`Self::select_within`] with no room of the encoder's own (tests).
    #[cfg(test)]
    pub(crate) fn select(
        &mut self,
        key: bool,
        index: u64,
        hint: Complexity,
        layer: LayerPosition,
        share: &LayerShare,
    ) -> u32 {
        self.select_within(key, index, hint, layer, share, None)
    }

    /// Choose the quantizer of the next frame, at temporal-layer position
    /// `layer` (layered structures apply the per-layer ladder offsets around
    /// the level quantizer, like the flat pseudo-layer cadence).
    /// `share` is the frame's share of a buffer it shares with other frames
    /// of the same instant ([`LayerShare::WHOLE`]: none). `hard_room`: the
    /// most bits the encoder accepts for the picture
    /// (`FrameParams::hard_room_bits`), which the first coding is fitted to
    /// with the controller's own room ([`Self::fit_to_room`]).
    #[expect(
        clippy::too_many_lines,
        reason = "the quantizer decision follows coding order"
    )]
    pub(crate) fn select_within(
        &mut self,
        key: bool,
        index: u64,
        hint: Complexity,
        layer: LayerPosition,
        share: &LayerShare,
        hard_room: Option<u64>,
    ) -> u32 {
        self.begin_frame(index, share);
        self.current_inherited = layer.refreshes_base_chain();
        if key {
            self.begin_key(index);
        } else if let Some(still) = hint.static_fraction {
            self.track_stillness(still);
        }
        let held = std::mem::take(&mut self.held_pending);
        self.held_per_frame += (held - self.held_per_frame) / HELD_TIME_FRAMES;
        self.held_spent = if key { 0. } else { self.held_budget() };
        self.frame_skip_scale = self.skip_scale(key);
        let budget = self.budget(key);
        self.unscaled_budget = self.budget_at(key, 1.);
        let slot = self.model_slot(key, index, layer);
        let strength = self.cadence_strength(&hint);
        // The learned model's plan: each forecast is planned with its own
        // uncertainty's margin (`LearnedSizeModel::margin`), so a role that
        // has not yet learnt the stream (the network alone under-forecast
        // AV1 medium `ducks_take_off_pristine`'s first inter pictures 12x)
        // aims under its share and the solve does not dive to fine steps.
        let (level_step, margin) = if key {
            let margin = self.learned.key_margin();
            let step = self.learned.key_step(budget / margin.exp());
            let learned = step / self.calibration.sample_step_scale;
            let prior = self.first_key_prior_step(&hint, budget);
            (prior.map_or(learned, |prior| learned.max(prior)), margin)
        } else {
            let distance = self.cadence_distance(layer, index);
            let block_ratio = step_ratio(hint.block_qp_offset);
            let step = self.learned_level_step(budget, strength, layer, distance, block_ratio);
            (step, self.learned.margin(PICTURE))
        };
        self.learned_margin = margin;
        // Block-level offsets change the frame's effective step: the frame
        // quantizer is chosen so that the effective step meets the budget,
        // and the bits of finer blocks are budgeted, not read as complexity.
        self.block_ratio = step_ratio(hint.block_qp_offset);
        let level_step = level_step / self.block_ratio;
        let goal = self.quantizer_for(if key {
            self.key_step(level_step)
        } else {
            level_step
        });
        // Smooth comparable frames, not the deliberately different I/P budget.
        // Cross-class limits otherwise force a low-QP key's following P frames
        // to overspend for several frames and then visibly over-correct.
        let level = if let Some(previous) = self.last_inter_quantizer.filter(|_| !key) {
            let step = self.level_step();
            goal.clamp(previous.saturating_sub(step), previous.saturating_add(step))
        } else {
            goal
        }
        .clamp(self.settings.min, self.settings.max);
        let floor = self.quality_floor();
        let (level, share_capped) = self.share_bounded_level(key, level, floor, share);
        let offset = self.frame_offset(key, layer, index, strength);
        let q = if offset == 0. {
            level
        } else {
            let step = self.steps[level as usize] * step_ratio(offset);
            nearest_quantizer(&self.steps, (self.settings.min, self.settings.max), step)
        };
        self.quality_capped = q < floor || goal < floor || share_capped;
        let mut frame_min_q = floor;
        if let Some(min_q) = share.min_inter_quantizer.filter(|_| !key) {
            frame_min_q = frame_min_q.max(min_q.clamp(self.settings.min, self.settings.max));
        }
        self.frame_min_quantizer = frame_min_q;
        let q = q.max(frame_min_q);
        self.last_refine_applied = false;
        self.last_refine_mean_qp = 0.;
        if self.loss.is_enabled() {
            let uncapped_key_bits = key.then(|| self.uncapped_key_plan()).flatten();
            self.loss.on_plan(key, uncapped_key_bits);
        }
        if key {
            self.startup_max_cam = 0.;
            let base_boost = self.key_boost();
            self.loan_boost = if self.stats.frames == 0 && self.first_key_keep_loan > 0. {
                let uncapped_cap = self.key_bits_cap_with(self.key_caps.buffer(false), 0.);
                let uncapped_boost = self.key_boost_for_cap(uncapped_cap).max(base_boost);
                base_boost + (uncapped_boost - base_boost) * self.first_key_keep_loan
            } else {
                base_boost
            };
            self.key_still_applied = self.key_still_offset();
            if let Some(seed_offset) = share.key_anchor.and_then(|a| a.seed_inter_offset)
                && self.last_inter_quantizer.is_none()
            {
                self.last_inter_quantizer =
                    Some(q.saturating_add(seed_offset).min(self.settings.max));
            }
        } else {
            if self.first_key_refine_due() {
                self.startup_max_cam = self
                    .startup_max_cam
                    .max(hint.motion.map_or(0., |m| m.camera_motion));
            }
            self.last_inter_quantizer = Some(level);
            self.last_level_mean_offset = self.level_mean_offset(layer);
        }
        self.coding = FrameCoding::default();
        if key {
            self.coding.picture_limit = self.first_key_bound();
        }
        // The encoder's own room (`FrameParams::hard_room_bits`) is known
        // before the plan, so the first coding is fitted to it too.
        self.set_hard_room(hard_room);
        self.current_slot = slot;
        self.last_index = index;
        self.last_key = key;
        let refine_cap = self.refine_cap.take();
        let q = if key {
            q
        } else {
            self.fit_to_room(self.refined(q, refine_cap))
        };
        self.current = q;
        self.last_peak =
            self.settings.peak / self.frame_fps + (self.settings.capacity - self.occupancy);
        self.last_predicted = self.predicted_bits(q);
        self.last_budget = budget;
        let cadence_offset = if key || !layer.is_flat() {
            0.
        } else {
            self.cadence_offset(layer, index, strength)
        };
        self.trace_plan(level, cadence_offset, &hint);
        q
    }

    /// The most bits the stream's first key may keep before it is coded
    /// again (`None` for any other key, or with no first-key cap in mean
    /// frames): its cap (`rate.key_cap_frames_first`, [`Self::key_bits_cap`])
    /// times [`FIRST_KEY_BOUND_SLACK`]. The cap sizes the key's plan; without
    /// this bound a forecast miss was kept up to the whole buffer (a noise
    /// picture at 250 kbit/s, cap 12 = 100 kbit: 200-220 kbit kept in every
    /// codec, on main and on the learned model alike), so the owner's first
    /// key-size bound held only where the forecast did (2026-12-09,
    /// docs/handoff/key-frame-size.md).
    fn first_key_bound(&self) -> Option<f64> {
        (self.stats.frames == 0 && self.first_frames_cap() > 0.)
            .then(|| self.key_bits_cap() * FIRST_KEY_BOUND_SLACK)
    }

    /// Frame hold codes the next input as a spare-budget refinement of a
    /// picture shown at sample step `shown`: its plan is at least one step
    /// finer (`hold.rs`, "Spare-budget refinement").
    pub(crate) fn set_refine_cap(&mut self, shown: f64) {
        self.refine_cap = Some(shown);
    }

    /// The planned `q` of a refinement of a picture shown at sample step
    /// `shown`: no coarser than one H.264 QP finer than it (one step in every
    /// codec), so the refinement refines. Planned at the ordinary level it
    /// was often coarser than the picture shown and coded as a skip
    /// (`meva_hospital_g301` H.264 300k: QP 29-33 over a picture at 23-24,
    /// 17 bytes each). The room still bounds it ([`Self::fit_to_room`]).
    fn refined(&self, q: u32, shown: Option<f64>) -> u32 {
        let Some(shown) = shown else {
            return q;
        };
        let at = shown / self.calibration.sample_step_scale;
        let finer = self.quantizer_for(at * step_ratio(-REFINE_STEP_QP));
        q.min(finer.min(self.quantizer_for(at).saturating_sub(1)))
            .max(self.settings.min)
    }

    /// The finest quantizer at or coarser than the planned `q` whose forecast,
    /// with the learned model's margin, fits the picture's room
    /// ([`Self::retry_room`]: the controller's and the encoder's, the smaller):
    /// the plan never aims past what the picture may take before it is coded
    /// again. Fitted to the controller's room alone, a first coding whose
    /// forecast lay between the two rooms was coded only to be re-coded
    /// (pre-review of the 2026-12-09 stack, finding 3). Without this, banked credit (the
    /// two-sided debit term) moved the level finer than the room allowed:
    /// H.264 medium, 5 clips x 2 rungs, inter pictures planned over their
    /// room 3.2 -> 9.5 % and re-coded frames 3.3 -> 6.1 % (`drone_rounda`
    /// c001 800k: 36 -> 79 re-codes, +22 % instructions).
    fn fit_to_room(&self, q: u32) -> u32 {
        let room = self.retry_room();
        if !room.is_finite() {
            return q;
        }
        let allowed = room / self.learned_margin.exp();
        (q..=self.settings.max)
            .find(|&q| self.predicted_bits(q) <= allowed)
            .unwrap_or(self.settings.max)
    }

    /// Fit an ordinary inter to its burst allowance using the selected
    /// picture's own price. Keep the underlying level and loan schedule
    /// so a single expensive picture does not coarsen later pictures.
    pub(super) fn fit_inter_packet(
        &mut self,
        price: Option<f64>,
        exponent: f64,
        reference_static_share: f64,
    ) -> Option<f64> {
        debug_assert!(!self.last_key && !self.coding.forced);
        let ordinary_room = self.channel_drain() * super::rtc::MAX_INTER_DRAINS;
        // Unspent scheduled bits are already in the controller's ledger.
        // Spend them on the part of a reference that can be reused, with
        // the physical room and one further burst allowance as limits.
        let pressure = self.excess() + self.debit;
        let credit = ((-pressure).max(0.) * reference_static_share).min(ordinary_room);
        self.coding.picture_limit = Some(ordinary_room + credit);
        let room = self.recode_room();
        let price = price?;
        if room <= 0. || price <= room {
            return Some(price);
        }
        let step = self.steps[self.current as usize];
        let fit = step * (price / room).powf(exponent.recip());
        self.current = self.quantizer_for(fit).max(self.current);
        let fitted = price * (step / self.steps[self.current as usize]).powf(exponent);
        self.last_predicted = fitted;
        Some(fitted)
    }

    /// Record the plan of the frame just selected in the rate-log trace.
    fn trace_plan(&mut self, level: u32, cadence_offset: f64, hint: &Complexity) {
        let motion = hint.motion.unwrap_or(MotionHint {
            camera_motion: 0.,
            compensable: None,
        });
        self.stats.plan = RatePlanTrace {
            budget_bits: self.last_budget,
            predicted_bits: self.last_predicted,
            level_quantizer: level,
            cadence_offset,
            // The rate log shows an unmeasured value as 0.
            static_fraction: hint.static_fraction.unwrap_or(0.),
            spatial_hint: hint.spatial.unwrap_or(0.),
            temporal_hint: hint.temporal.unwrap_or(0.),
            camera_motion: motion.camera_motion,
            compensable: motion.compensable.unwrap_or(0.),
            ..self.stats.plan
        };
    }

    /// Code the frame just selected at `forced` instead of its plan, and
    /// return the quantizer: the budget, buffers and models carry on as
    /// planned, so only the quantizer sequence differs from the
    /// controller's own.
    pub(crate) fn force(&mut self, forced: ForcedQuantizer) -> u32 {
        let (min, max) = (self.settings.min, self.settings.max);
        let q = forced.quantizer.clamp(min, max);
        if !self.last_key {
            self.last_inter_quantizer = Some(forced.level.unwrap_or(q).clamp(min, max));
        }
        self.current = q;
        self.coding.forced = true;
        self.last_predicted = self.predicted_bits(q);
        self.stats.plan.predicted_bits = self.last_predicted;
        q
    }

    /// With `rate.recode_overflow`, the coarser quantizer to code the
    /// current frame again at when its `bits` would overflow the buffer
    /// drained at the target rate (what a strict-CBR receiver holds), or
    /// `None` to keep it. On static content a frame finer than its
    /// predecessors refines everything they left and can cost 30-100x its
    /// prediction (VP9 `static_chirla_s000c3_360p`: qindex 177 -> 92, 74 ->
    /// 12075 bytes); no model saw those bursts coming, and they caused most
    /// strict-CBR overruns, but they also buy real quality, so the frame is
    /// re-coded only when the buffer cannot absorb it, and only as much
    /// coarser as it needs: the first re-code assumes the steep slope of
    /// such bursts (`rate.recode_first_exponent`), a later one (rare) the slope
    /// measured between the last two codings. At most `rate.recode_max` per frame.
    ///
    /// `realised_ratio` is the coding's effective step over its base step
    /// (dimensionless, `Attempt::effective_step / Attempt::step`): what its
    /// block offsets, in-frame steering included, realised. The coding is
    /// learnt and the retry solved at the engine's step for the current
    /// quantizer times that ratio, one coordinate whatever units the
    /// encoder reports steps in. `steered`: in-frame steering coded blocks
    /// of the trial coarser (`Attempt::steered`), so part of the realised
    /// ratio need not repeat on the retry.
    pub fn recode_quantizer(
        &mut self,
        bits: u64,
        realised_ratio: f64,
        steered: bool,
    ) -> Option<u32> {
        let room = self.retry_room();
        let size = bits as f64;
        if self.coding.forced
            || size <= room
            || self.current >= self.settings.max
            || !self.recodes_left(size)
        {
            return None;
        }
        let realised_ratio = self.valid_ratio(realised_ratio);
        let planned_step = self.steps[self.current as usize];
        let effective_step = planned_step * realised_ratio;
        // The slope measured between the last two codings, where they measure one: the
        // effective step rose and the size fell. Two codings at equal steps (a step table
        // with repeated entries) measure none, and their 0/0 slope would send the frame to
        // the largest quantizer; a size that stayed or grew as the step rose (VP9
        // `videos283` dip frame 293: step 73.9 -> 84.3, 672 -> 704 bits) would clamp to the
        // gentlest slope and over-coarsen the retry, so it takes the first re-code's slope.
        let exponent = self
            .coding
            .trial
            .filter(|&(step, trial_bits)| effective_step > step && trial_bits > size)
            .map(|(step, trial_bits)| (trial_bits / size).ln() / (effective_step / step).ln())
            .filter(|slope| !slope.is_nan())
            .map_or(self.recode.first_exponent, |slope| {
                slope.clamp(RECODE_EXPONENT_RANGE.0, RECODE_EXPONENT_RANGE.1)
            });
        // The extra picture limit protects burst allocation. Aim near it
        // rather than using the strict buffer's additional margin twice.
        let goal = (self.recode.fill * self.buffer_recode_room())
            .min(room)
            .max(1.);
        let step = planned_step
            * self.retry_realisation(realised_ratio, steered)
            * (size / goal).powf(1. / exponent);
        let quantizer = self
            .model_retry(size, goal, (realised_ratio, steered))
            .unwrap_or_else(|| self.quantizer_for(step))
            .max(self.current + 1);
        if self.coding.recodes == 0 {
            self.stats.recoded_frames += 1;
            self.coding.first_bits = Some(bits);
        }
        self.coding.recodes += 1;
        self.coding.trial = Some((effective_step, size));
        self.current = quantizer;
        self.last_predicted = goal;
        Some(quantizer)
    }

    /// A coding's realised block ratio, or the planned one where the
    /// encoder reported none it could measure (not finite or not positive).
    fn valid_ratio(&self, realised_ratio: f64) -> f64 {
        if realised_ratio.is_finite() && realised_ratio > 0. {
            realised_ratio
        } else {
            self.block_ratio
        }
    }

    /// The factor on a retry's planned step for a trial whose blocks
    /// realised `realised_ratio`. A map realises the same ratio on every
    /// coding (8 stability clips: VP9 1.030 on all three codings of a
    /// picture), so without steering the retry realises the trial's ratio
    /// and is solved from the planned step (a factor of 1): assuming the
    /// planned ratio there coarsened the retry by the map's own miss,
    /// re-coding H.264's `static_recovery` layered recovery frame one QP
    /// coarser (0.4139 realised vs 0.4012 planned: q 31 vs 30, static half
    /// 42.65 vs 43.77 dB). Steering (`steered`) that coarsened the trial
    /// need not act on the retry, which is then assumed to realise its
    /// planned ratio, or the trial's where that is finer.
    pub(crate) fn retry_realisation(&self, realised_ratio: f64, steered: bool) -> f64 {
        if steered {
            (self.valid_ratio(realised_ratio) / self.block_ratio).max(1.)
        } else {
            1.
        }
    }

    /// The retry quantizer of a picture whose
    /// last coding, at the current quantizer with blocks realising
    /// `realised_ratio` (`steered`: in-frame steering coarsened some), took
    /// `size` bits: the finest coarser quantizer whose forecast, scaled by
    /// that coding's actual over its forecast, meets `goal`. The model's own
    /// step response, scaled through the trial, forecast inter second
    /// codings best offline (median |ln error| 0.143 against the fixed first
    /// exponent's 0.18, bias within +-0.05). A key planned by the learned
    /// key model retries on that model's response rather than the
    /// refinement bursts' steep first exponent, which re-codes a key in
    /// steps of a quarter of the step each: VVC medium
    /// `pool_drone_rounda_roundabouthd_c004` 566k, a key planned at step
    /// 10.0 took 762 kbit and was coded again at 12.6 (589 kbit) and 15.9
    /// (452 kbit).
    ///
    /// Review 2026-12-09, finding 2:
    /// - The trial is anchored at the effective step its blocks realised,
    ///   not its planned step. A candidate is priced at the ratio the retry
    ///   will realise ([`Self::retry_realisation`]: the trial's map, or the
    ///   planned map where steering coarsened the trial). Anchored at the
    ///   planned step, a steered trial at base 20, effective 30, twice its
    ///   goal asked for 40 under a 1/step model where about 60 is needed.
    /// - The signalled step and lambda are the model's own
    ///   (`LearnedSizeModel::bits`).
    /// - The picture's forecast context stays as planned through its
    ///   retries (`LearnedSizeModel::learn`).
    /// - Where the learned response stops falling over the candidates (the
    ///   key model is flat outside its fitted step range) and is still over
    ///   goal, it says nothing: the retry takes the realised-step slope rule
    ///   (`None`) rather than the coarsest quantizer.
    ///
    /// `None` also for a refined picture, whose forecast the model does not
    /// learn (`LevelEngine::observe_coding`).
    fn model_retry(
        &self,
        size: f64,
        goal: f64,
        (realised_ratio, steered): (f64, bool),
    ) -> Option<u32> {
        if self.last_refine_applied {
            return None;
        }
        let key = self.current_slot == KEY_MODEL;
        let model = &self.learned;
        // A coding at signalled effective step `step` with lambda raised by
        // the step ratio `lambda_ratio` (the key model reads no lambda).
        let forecast = |step: f64, lambda_ratio: f64| {
            if key {
                model.key_bits(step)
            } else {
                model.bits_coded(PICTURE, step, lambda_ratio)
            }
        };
        // A coding planned at base step `base` realising `block_ratio`: the
        // base is clamped to the signalled range first, lambda follows the
        // base, the blocks scale the signalled step.
        let planned = |base: f64, block_ratio: f64| {
            let signalled = model.signalled_step(base);
            forecast(signalled * block_ratio, base / signalled)
        };
        let realised_ratio = self.valid_ratio(realised_ratio);
        let retry_ratio = realised_ratio / self.retry_realisation(realised_ratio, steered);
        // The trial at the effective step and lambda it was coded at, as
        // the encoder reported them; else its base clamped to the signalled
        // range, lambda from that base, then its realised block ratio, as
        // each candidate is priced (review 2026-12-09, re-review: a block
        // ratio is not lambda headroom, nor the reverse).
        let trial = match self.coding.trial_coded {
            Some((effective, lambda_ratio)) => forecast(effective, lambda_ratio),
            None => planned(self.sample_step(self.current), realised_ratio),
        };
        let scale = size / trial;
        let mut previous = f64::INFINITY;
        for q in self.current + 1..=self.settings.max {
            let bits = planned(self.sample_step(q), retry_ratio);
            if bits * scale <= goal {
                return Some(q);
            }
            if bits >= previous {
                return None;
            }
            previous = bits;
        }
        Some(self.settings.max)
    }

    /// The trial about to be decided was coded at effective step
    /// `effective_step` (sample levels, `Attempt::effective_step`) with the
    /// lambda multiplier `lambda_scale` (`Attempt::lambda_scale`): what a
    /// learned retry is anchored at ([`Self::model_retry`]).
    pub(crate) fn note_trial(&mut self, effective_step: f64, lambda_scale: f64) {
        self.coding.trial_coded = (effective_step.is_finite() && effective_step > 0.)
            .then(|| (effective_step, lambda_scale.max(1.).sqrt()));
    }

    /// Whether the frame coded at `size` bits may be coded again: within
    /// `rate.recode_max` codings, and past it while it would overrun a strict
    /// buffer ([`RateControlConfig::strict_buffer`]) itself, which a strict
    /// stream must never do (each re-code is at least one quantizer coarser,
    /// so this ends at the maximum quantizer). Main 6aafa3184 kept the third
    /// coding of VP9 medium L1T3 `nohsngithiang_falls` frame 8 at 195 kbps
    /// 2,000 bits over its room: the buffer peaked at 1.010 buffers.
    pub(super) fn recodes_left(&self, size: f64) -> bool {
        self.coding.recodes < self.recode.max
            || (self.strict_single_layer() && size > self.settings.capacity - self.strict_occupancy)
    }

    /// Whether the strict buffer is this controller's own: a strict stream
    /// without spatial layers. A spatial layer's controller holds only its
    /// share of the stream's buffer; the units it codes are judged by the
    /// combined buffer (`default_controller/spatial/rate_split.rs`), whose rules are its own.
    fn strict_single_layer(&self) -> bool {
        self.settings.config.strict_buffer && !self.spatial_layer
    }

    /// Mark this controller as one spatial layer's (`strict_single_layer`):
    /// the combined buffer's strict rules are its own. Its pictures are
    /// planned by the learned size model as a single layer's are, from
    /// their own pre-coding facts.
    pub(crate) fn mark_spatial_layer(&mut self) {
        self.spatial_layer = true;
    }

    /// Whether the next inter frame should be skipped: frame dropping is on
    /// and, even at the maximum quantizer, the frame plus the `protected`
    /// frames that must follow it before the next droppable one (lower
    /// temporal layers) would overflow the buffer after their drain, in
    /// either the peak-rate bucket or the target-rate one (the tighter
    /// bound: with the default peak of twice the target, a sustained
    /// overshoot would otherwise stall a strict-CBR receiver long before
    /// the peak bucket fills). Each
    /// is predicted with the costliest observed inter model and the last
    /// inter frame's complexity: underestimating would let a frame through
    /// that overflows, and an overflow forgets bits, so the stream would
    /// exceed the target. Below the maximum quantizer rate control itself
    /// can still shrink frames, so nothing is dropped there.
    pub fn should_drop(&self, protected: u32) -> bool {
        if !self.settings.config.frame_drop {
            return false;
        }
        let Some(smallest) = self.smallest_inter_bits() else {
            return false;
        };
        let s = self.settings;
        let frames = f64::from(protected + 1);
        let overflows = |occupancy: f64, drain_bps: f64| {
            occupancy + frames * (smallest - drain_bps / self.frame_fps) > s.capacity
        };
        overflows(self.occupancy, s.peak)
            || overflows(self.target_occupancy, s.config.target_bps as f64)
    }

    /// The bits the current frame may take before [`Self::recode_quantizer`]
    /// codes it again: the room before its re-code ceiling, and under a
    /// strict buffer no more than the buffer holds.
    pub(super) fn recode_room(&self) -> f64 {
        let room = self.buffer_recode_room();
        self.coding
            .picture_limit
            .map_or(room, |limit| room.min(limit))
    }

    /// The room [`Self::recode_quantizer`] codes the picture again past:
    /// [`Self::recode_room`], and no more than the encoder's hard room where
    /// that is tighter. Otherwise the encoder
    /// re-codes a picture the controller would keep at its own fit, one
    /// quantizer at a time past the codec's coarsest (VP9 veryfast L1T3
    /// `videos283`, 15 kbit/s dip, input 80: room 4,389 bits, hard room
    /// 756, the first coding 4,000 bits; 15 retries, each signalling step
    /// 228.5).
    fn retry_room(&self) -> f64 {
        let room = self.recode_room();
        self.coding.hard_room.map_or(room, |hard| room.min(hard))
    }

    /// The most bits the encoder accepts for the picture being selected
    /// (`FrameParams::hard_room_bits`), passed to [`Self::select_within`].
    pub(super) fn set_hard_room(&mut self, bits: Option<u64>) {
        self.coding.hard_room = bits.map(|bits| bits as f64);
    }

    pub(super) fn buffer_recode_room(&self) -> f64 {
        let room = self.strict_room(self.last_key);
        if self.strict_single_layer() {
            // No floor past what the buffer holds (`strict_room` grants an
            // inter frame at least one drain, which can overrun it).
            room.min(self.settings.capacity - self.strict_occupancy)
        } else {
            room
        }
    }

    /// Whether [`RateControlConfig::frame_drop`] is on.
    pub(crate) fn frame_drop_enabled(&self) -> bool {
        self.settings.config.frame_drop
    }

    /// The bits of the next inter frame at the maximum quantizer: the
    /// costliest cadence role's forecast there, and at least the fewest bits
    /// a kept inter picture has taken (the floor [`Self::should_drop`]
    /// tests). `None` before the learned model has planned an inter picture
    /// from measured motion facts: its forecast then reads no content, and a
    /// floor from it dropped the first inter picture of a 320x192 H.264
    /// stripe pan at 2 kbit/s that codes in 104 bits.
    pub(crate) fn smallest_inter_bits(&self) -> Option<f64> {
        let model = &self.learned;
        if !model.has_inter_facts() {
            return None;
        }
        let step = self.sample_step(self.settings.max);
        let forecast = (INTER_MODEL..MODEL_CLASSES)
            .map(|slot| model.bits(slot - INTER_MODEL, step))
            .reduce(f64::max);
        forecast.map(|bits| model.least_bits().map_or(bits, |least| bits.max(least)))
    }

    /// The learned model's forecast of the current picture at quantizer `q`.
    pub(super) fn predicted_bits(&self, q: u32) -> f64 {
        if self.current_slot == KEY_MODEL {
            self.learned
                .key_bits(self.sample_step(q) * self.block_ratio)
        } else {
            self.learned.bits(PICTURE, self.sample_step(q))
        }
    }

    /// Replace the planned block offset with the one the frame realised
    /// (what the blocks were actually coded with), before `feedback`.
    pub fn set_realised_block_offset(&mut self, offset_qp: f64) {
        self.block_ratio = step_ratio(offset_qp);
    }

    /// Account for a dropped frame: its interval passes with no bits, so the
    /// buffer drains and the target debt falls by an under-spent inter
    /// budget. The models are untouched (nothing was coded).
    pub fn drop_frame(&mut self) {
        self.pass_interval();
        self.stats.dropped_frames += 1;
    }

    /// Account for a held frame (`hold.rs`): as for a dropped one, its
    /// interval passes with no bits, drains the buffers and repays its share
    /// of a key's loan. Its own inter budget is not credited to the debt at
    /// once (the correction would then spend it on top of everything): the
    /// inter frames that follow spend it over [`HELD_TIME_FRAMES`]
    /// (`held_budget`), each counting what it took against the debt
    /// (`held_spent`), instead of the next frame alone (whose interval
    /// covered the held frame's at first: on
    /// `bodycam_antare_0815`, an exact repeat after the first key coded the
    /// next frame at QP 27 instead of 30, `J_real` +2.5% H.264, +4.4% AV1).
    pub fn hold_frame(&mut self) {
        self.held_interval(0.);
    }

    /// Account for a repeat frame (`hold.rs` "Repeat frames"): a held
    /// frame's interval ([`Self::hold_frame`]) that also sends `bits`,
    /// charged to every buffer and to the debt as any coded frame's are.
    /// The models learn nothing from it: its bits measure the codec's skip
    /// syntax, not what the content costs.
    pub fn repeat_frame(&mut self, bits: u64) {
        self.held_interval(bits as f64);
        self.stats.total_bits = self.stats.total_bits.saturating_add(bits);
        self.stats.max_frame_bits = self.stats.max_frame_bits.max(bits);
        self.stats.actual_bps = self.stats.total_bits as f64 / self.elapsed;
    }
}
