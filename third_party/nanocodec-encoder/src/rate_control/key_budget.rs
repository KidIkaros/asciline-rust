//! Key-frame budgets: the key's bit cap and boost, its allowance and quality
//! step, the loan the following inter frames repay, still-scene keys, and the
//! first key's planning.

use super::{
    Complexity, DB_PER_STEP_OCTAVE, HELD_KEY_MIN_PHASE_SHARE, LayerShare, LevelEngine,
    MIN_BUDGET_CORRECTION, RATE_EXPONENT,
};
use crate::params::RateParams;
use crate::period_ledger::fixed_camera;
use crate::qp_cadence::step_ratio;

/// The spatial activity at which the first-key prior holds: a cell's
/// `1 + sqrt(sum of squared deviations)` of 128 (form 0's bootstrap).
const PRIOR_ACTIVITY_UNIT: f64 = 128.;
/// The range the prior's activity is held to (form 0's bootstrap).
const PRIOR_ACTIVITY_RANGE: (f64, f64) = (0.25, 4.);
/// The intra/inter complexity ratio the prior's key assumes (form 0's
/// `RateControlConfig::initial_key_complexity`).
const PRIOR_KEY_COMPLEXITY: f64 = 8.;

impl LevelEngine {
    /// Frames over which a key's loan is repaid: the key period,
    /// capped at `rate.key_repay_seconds` so very long or infinite periods
    /// (single-key streams, intra refresh) still repay the first key.
    pub(super) fn repay_frames(&self) -> u32 {
        let horizon = (self.key_repay_seconds * self.frame_fps).ceil().max(1.);
        self.period.max(1).min(horizon as u32)
    }

    /// The buffer share the key being planned may take: the first key's
    /// (`rate.key_cap_buffer_first`) before any frame, every later key's
    /// (`rate.key_cap_buffer`) after.
    pub(super) fn key_cap_buffer(&self) -> f64 {
        if self.stats.frames == 0 {
            self.key_caps.buffer(true)
        } else {
            let base = self.key_caps.buffer(false);
            if base > 0. && self.key_cap_buffer_still > base && self.still_frames > 0 {
                base + (self.key_cap_buffer_still - base) * fixed_camera(self.still_share)
            } else {
                base
            }
        }
    }

    /// Most bits a key may take (`rate.key_cap_buffer`: a share of the
    /// buffer; the first key's `rate.key_cap_buffer_first` and
    /// `rate.key_cap_frames_first`); unbounded when they are off; within loss-aware CBR's key cap
    /// (`rate.loss_aware`). Keys plan within it (`key_boost`), and
    /// the key-level floor may not push a key past it (`key_step_floor`).
    pub(super) fn key_bits_cap(&self) -> f64 {
        self.key_bits_cap_with(self.key_cap_buffer(), self.first_frames_cap())
            .min(self.loss.budget_cap(true, self.uniform_budget()))
    }

    /// The first-key cap in mean frames (`rate.key_cap_frames_first`) of
    /// the key being planned: 0 (none) after the stream's first key.
    pub(super) fn first_frames_cap(&self) -> f64 {
        if self.stats.frames == 0 {
            self.key_caps.first_frames
        } else {
            0.
        }
    }

    /// Most bits a key may take within `cap_buffer` (a buffer share), the
    /// lookahead's cap and `first_frames` mean frames (each 0: none).
    pub(super) fn key_bits_cap_with(&self, cap_buffer: f64, first_frames: f64) -> f64 {
        // The stream's first key is planned within the decoder buffer's
        // initial fullness (`RateControlConfig::buffer_initial_ms`), all
        // that a receiver holds before it drains anything: the loan and its
        // repayment then follow the key it can send.
        let initial = self
            .settings
            .initial_fullness()
            .filter(|_| self.stats.frames == 0)
            .map_or((0., 0.), |full| (1., full));
        let first_frames = (first_frames, self.uniform_budget());
        [(cap_buffer, self.settings.capacity), first_frames, initial]
            .into_iter()
            .filter(|&(share, _)| share > 0.)
            .map(|(share, whole)| share * whole)
            .fold(self.share.room_bits, f64::min)
    }

    pub(super) fn key_boost(&self) -> f64 {
        self.key_boost_for_cap(self.key_bits_cap())
    }

    pub(super) fn key_boost_for_cap(&self, cap: f64) -> f64 {
        let phase_frames = f64::from(self.repay_frames());
        let phase = phase_frames * self.uniform_budget();
        let boost = if self.stats.frames == 0 {
            self.first_key_boost
        } else {
            self.settings.config.keyframe_boost
        };
        if cap >= phase {
            return boost;
        }
        boost.min(cap * (phase_frames - 1.) / (phase - cap)).max(1.)
    }

    /// The step of a key frame: the finer of what its budget affords (the
    /// configured key boost, repaid on schedule) and what the quality
    /// around it requires, coarsened only where its bits would not fit
    /// `key_allowance`. The quality requirement is the inter level's step
    /// (moved `rate.key_level_mean` of the way to its mini-GOP's mean,
    /// `level_mean_offset`, and with `rate.key_quality_match` toward the
    /// step that matches the inter frames' measured quality,
    /// `quality_matched_ratio`), the λ of the
    /// frames that will predict from the key, made finer
    /// where later frames reuse it by the reuse term (`reuse.rs`, per block),
    /// so a key never re-codes persistent content coarser than the frames
    /// before it held it. The first key has no level, so
    /// its budget (the first-key boost) alone sizes it. Requested,
    /// periodic and resolution-change keys all take this one path.
    ///
    /// Ignoring the budget (the level alone) lost 0.14 dB AV1 / 0.03 dB
    /// H.264 whole-frame PSNR-Y on the looped waterfall (360p15, 300 kbps,
    /// key every 100 f) against this rule: a budget-sized key's finer
    /// moving content pays off in the frames that predict from it. This
    /// rule replaces the former `rate.key_level_offset` floor (inter level
    /// minus 6 QP times the static share) and per-codec periodic boosts.
    pub(super) fn key_step(&self, budget_step: f64) -> f64 {
        let finer = step_ratio(-self.key_still_offset());
        let Some(level_step) = self.key_quality_step() else {
            return budget_step * finer;
        };
        let allowance_step = self.key_allowance_step() / self.block_ratio;
        if self.holds_still_key() {
            // The held quality, within the buffers alone: the frames after
            // the key repay what it borrows.
            return level_step.max(allowance_step);
        }
        (level_step.min(budget_step) * finer).max(allowance_step)
    }

    /// The step the stream's first key is planned no finer than under
    /// `rate.first_key_prior` (`None` otherwise, for any later key, or for a
    /// codec with no prior): the step at which its bits-per-pixel prior
    /// (`RateModel::first_key_bits_per_pixel` at the seed quantizer, scaled
    /// by the picture's spatial activity, the mean over its 8x8 cells of
    /// `1 + sqrt(sum of squared deviations)` over [`PRIOR_ACTIVITY_UNIT`])
    /// forecasts `budget`. This is how the first key was sized before the
    /// learned size model (main 67d702579, `feedback.rs::bootstrap_step`),
    /// the setup R2's 12-frame cap was tuned with. Both forecasts read the
    /// same frame-0 fact; the prior's linear map over-forecasts dark, noisy
    /// pictures (a video call: AV1 medium darklight 2.7 frames' worth
    /// against the learned model's 10.5-12), so taking the coarser of the
    /// two keeps those keys small and leaves the learned forecast and the
    /// hard bound (`first_key_bound`) holding the rest at the cap
    /// (docs/handoff/key-frame-size.md, 2026-12-10).
    pub(super) fn first_key_prior_step(&self, hint: &Complexity, budget: f64) -> Option<f64> {
        let bpp = self.calibration.first_key_bits_per_pixel;
        if !self.first_key_prior || self.stats.frames != 0 || bpp <= 0. {
            return None;
        }
        let (low, high) = PRIOR_ACTIVITY_RANGE;
        let cells = (self.pixels / 64.).max(1.);
        let activity = (hint.spatial? / cells / PRIOR_ACTIVITY_UNIT).clamp(low, high);
        let reference_bits = self.pixels * bpp * activity * PRIOR_KEY_COMPLEXITY;
        Some(self.steps[self.seed as usize] * (reference_bits / budget).powf(RATE_EXPONENT.recip()))
    }

    /// The step at which the key being planned codes as well as the inter
    /// frames before it: the last inter level's, moved by the quality match
    /// (`None` before any inter frame).
    fn key_quality_step(&self) -> Option<f64> {
        let level = self.last_inter_quantizer?;
        let level_step = self.steps[level as usize]
            * step_ratio(self.key_level_mean * self.last_level_mean_offset - self.key_level_finer);
        Some(
            level_step
                * self
                    .quality_matched_ratio(level_step)
                    .powf(self.key_quality_match),
        )
    }

    /// The finest step the planned key may take within `key_allowance`,
    /// with no block offsets: the learned key model's step for that many
    /// bits, with the margin its plan is made with (`select`). Within the
    /// key fit's step range, as the plan's own step: past it the model is
    /// flat and the re-code bounds the key.
    fn key_allowance_step(&self) -> f64 {
        let margin = self.learned.key_margin().exp();
        self.learned.key_step(self.key_allowance() / margin) / self.calibration.sample_step_scale
    }

    /// Whether key `index` (buffer share `share`, planned by the learned key
    /// model), coded at one quantizer, would be bounded by what the buffers allow
    /// (`key_allowance`) rather than planned at the quality its inter
    /// frames hold. Such a key's bits are fixed: block offsets only move
    /// them between blocks, and the frame quantizer rises to pay for finer
    /// ones (`ReuseFrame::key_offsets`).
    pub(crate) fn key_bound_by_allowance(&mut self, index: u64, share: &LayerShare) -> bool {
        self.begin_frame(index, share);
        self.begin_key(index);
        let Some(level_step) = self.key_quality_step() else {
            return false;
        };
        let quality_step = if self.holds_still_key() {
            level_step
        } else {
            level_step * step_ratio(-self.key_still_offset())
        };
        self.key_allowance_step() > quality_step
    }

    /// Start planning key `index`: the first key's buffer cap ends with the
    /// first frame, and the key's repayment phase starts. Called twice for
    /// one key (`key_bound_by_allowance`, then `select`), it sets the same
    /// state.
    pub(super) fn begin_key(&mut self, index: u64) {
        self.last_key_index = index;
        self.cadence_origin = index;
    }

    /// Ratio (at most 1) from `level_step` to the step at which the key
    /// being planned would code as well as the inter frames before it: the
    /// last key's step moved by the dB they stand above (or below) it, at
    /// [`DB_PER_STEP_OCTAVE`] (the last key calibrates the content's intra
    /// quality per step). Never coarser than the level. The match is taken
    /// in the running unchanged-block share (`still_share`), log-linearly:
    /// - Unchanged blocks are not coded at the level: they hold the quality
    ///   of the frame that last refined them, and a key re-codes them. On a
    ///   still picture the level is only where the debt correction stands
    ///   after the last refinement burst, so a key planned from it moved
    ///   with every small upstream change: HEVC Fast,
    ///   `pool_otw_homes_00004` 150 kbps, keys every 2 s, frame 540: level
    ///   43 against 49 under `hevc.tu16_chroma_concentration` 0.5 / 0 (the
    ///   inter frames at 29.36 / 29.37 dB in both), key 94 / 33 kbit, 26.8
    ///   / 24.7 dB; HEVC Default `pool_chad_3_086` 1200k, keys every 300,
    ///   `rate.still_level_damping` 0 / 0.5: key q41 / q37, 24.7 / 27.5 dB
    ///   with the inter frames at 32.3 / 32.4 dB.
    /// - Changed blocks are coded at the level, where the match is bounded
    ///   to move by the gain itself and only finer: a last key coded far
    ///   from the level (the first key's start-up boost) calibrates badly,
    ///   since real PSNR falls well under 6 dB per octave at low rates
    ///   (H.264 Default, `external_uvg_volleyball_720p` 300k, keys every
    ///   2 s: the first key q38 33.65 dB, the second at q50 28.77 dB, 2.4 dB
    ///   per octave; unbounded, a key at q40 with its P frames at 27.9 dB).
    ///
    /// 1 before a key and its inter frames are measured (every frame with
    /// the quiet run-up, else the keys and the run-up to a scheduled key,
    /// `wants_distortion`). AV1 Faster base-only,
    /// `pool_static_london_bus_540p` 389k, 600 f: the first key q154 32.48
    /// dB, the inter frames 34.76 dB, so q139 against the inter level's
    /// q153 (Faster: 145 against 146, its key at 146 coded 33.71 against
    /// 33.88 aimed).
    pub(super) fn quality_matched_ratio(&self, level_step: f64) -> f64 {
        let (Some(key_step), Some(gain)) = (self.last_key_step, self.key_quality.inter_gain_db())
        else {
            return 1.;
        };
        let move_ratio = (-gain / DB_PER_STEP_OCTAVE).exp2();
        let matched = (key_step * move_ratio / level_step).min(1.);
        let coded = if gain > 0. {
            matched.max(move_ratio)
        } else {
            1.
        };
        let held = self.still_share.clamp(0., 1.);
        coded.powf(1. - held) * matched.powf(held)
    }

    /// QP units finer the key being planned is coded on a fixed camera
    /// (`rate.key_still_boost` times `period_ledger::fixed_camera` of the
    /// running unchanged-block share: none before any inter frame). A still scene's later frames inherit the key: at
    /// 150 frames with one key, replaying CBR with fixed QP's key-to-level
    /// ratio (much finer) instead of CBR's own key gained AV1 static clips
    /// 65% BD-J and cost pan 4% (`docs/analysis/rc-cost-decomposition-2026-11-14.md`).
    pub(super) fn key_still_offset(&self) -> f64 {
        if self.key_still_boost <= 0. {
            return 0.;
        }
        self.key_still_boost * fixed_camera(self.still_share)
    }

    /// The repayment-phase boost whose phase repays a key of `bits`: a held
    /// still key (`rate.key_hold_still`) is sized by the quality it holds,
    /// not by its plan, so its whole size is scheduled as its loan and the
    /// inter frames of its phase (within the key period) repay it, rather
    /// than the excess falling to the proportional correction, which on
    /// still scenes left it partly unpaid at the next key (AV1 chirla
    /// 187 kbps, 600 f, N 1.5: 1.053 of target). With F phase frames at
    /// uniform budget U, the key at boost b and F - 1 frames at
    /// U·F/(F-1+b) spend F·U when b = bits·(F-1)/(F·U - bits); a key of a
    /// whole phase or more leaves the phase's frames almost nothing.
    pub(super) fn boost_repaying(&self, bits: f64) -> f64 {
        let frames = f64::from(self.repay_frames());
        let phase = frames * self.uniform_budget();
        let left = (phase - bits).max(self.uniform_budget() * HELD_KEY_MIN_PHASE_SHARE);
        bits * (frames - 1.) / left
    }

    /// The repayment-phase boost of a key just coded whose phase also
    /// repays `carried` bits of the previous key's loan: the key's planned
    /// bits and the carried loan are scheduled together, as if the key had
    /// taken both (`boost_repaying`; a phase too short to hold them leaves
    /// the rest to the debt correction).
    ///
    /// Why: a periodic key's phase ends before the next periodic key, so
    /// only keys that come early (requested, scene cuts) find a loan
    /// unpaid. Turning that remainder into ordinary debt made it due at
    /// once: in `static_recovery` the first key's still-scene loan had 0.79 s
    /// of channel left at the requested key, its excess went from -0.66 to
    /// +0.56 buffers after the refinement that followed, and AV1
    /// Veryfast's inter level climbed to qindex 126 and was still 43-66
    /// at frame 39, against 9-19 undisturbed (the static half 2.55 dB
    /// short at frame 28; carried, 0.51 dB, the level at 31-41 by frame
    /// 39 and the excess at -0.64 buffers, undisturbed -0.84).
    pub(super) fn carried_loan_boost(&self, carried: f64) -> f64 {
        let planned = self.loan_inter_budget() * self.loan_boost;
        self.boost_repaying(planned + carried)
    }

    /// Whether the key being planned is a periodic key of a still scene
    /// planned at the quality its inter frames hold (`rate.key_hold_still`).
    pub(super) fn holds_still_key(&self) -> bool {
        self.still.key_hold_buffers > 0.
            && self.stats.frames > 0
            && self.still_share >= self.key_repay_still_from
    }

    /// Most bits a key may take: what the peak channel and the physical
    /// buffer can hold, the re-code ceiling's room, `key_bits_cap`, and the
    /// largest loan its repayment phase can repay while leaving its inter
    /// frames the debt correction's floor ([`MIN_BUDGET_CORRECTION`] of the
    /// uniform budget): without the last, a static scene's key at the fine inter
    /// level took a whole 1 s GOP's bits (VP9 `static_chirla_s000c3_360p`
    /// 150 kbps, key every 30 frames: keys of 141-150 kbit against a budget
    /// of 32 kbit, every GOP 13-23% over).
    ///
    /// A still scene's key with `rate.key_hold_still` is bounded by the
    /// strict buffer's room alone (at least that many buffers): its loan is
    /// repaid by the frames after it.
    fn key_allowance(&self) -> f64 {
        if self.holds_still_key() {
            return self.strict_room(true).max(1.);
        }
        (self.settings.peak / self.frame_fps + (self.settings.capacity - self.occupancy))
            .min(self.strict_room(true))
            .min(self.key_bits_cap())
            .min(self.repayable_key_bits())
            .max(1.)
    }

    /// The largest loan a key's repayment phase can repay while leaving its
    /// inter frames the debt correction's floor (`key_allowance`).
    fn repayable_key_bits(&self) -> f64 {
        let frames = f64::from(self.repay_frames());
        self.uniform_budget() * (frames - (frames - 1.) * MIN_BUDGET_CORRECTION)
    }

    /// [`Self::key_allowance`] with both buckets empty: the room a key
    /// planned now would have if nothing before it were still in the
    /// buffers (`key_reserve_room` keeps a share of it free).
    pub(super) fn empty_key_allowance(&self) -> f64 {
        let s = self.settings;
        let ceiling = self.recode_ceiling();
        let strict = if ceiling <= 0. {
            f64::INFINITY
        } else if self.holds_still_key() {
            (ceiling * s.capacity).max(s.capacity * self.still.key_hold_buffers)
        } else {
            ceiling * s.capacity
        };
        if self.holds_still_key() {
            return strict;
        }
        (s.peak / self.frame_fps + s.capacity)
            .min(strict)
            .min(self.key_bits_cap())
            .min(self.repayable_key_bits())
    }

    /// Start without the initial keyframe loan: a layer whose first picture
    /// predicts from another layer (spatial SVC `S1` with
    /// `spatial.inter_layer = 1`) codes no intra key to repay.
    pub(crate) fn clear_key_loan(&mut self) {
        self.loan_boost = 1.0;
        self.scheduled_key_debt = 0.0;
    }

    /// Spread the key loan left (`scheduled_key_debt`) over the rest of the
    /// key's repayment phase, when its frames can still repay it.
    pub(super) fn reschedule_key_loan(&mut self, uniform: f64) {
        let frames = f64::from(self.repay_frames());
        let remaining = (frames - f64::from(self.frames_since_key)).max(1.);
        let repayment = self.scheduled_key_debt / remaining;
        if repayment < uniform {
            self.loan_boost = (uniform + repayment * (frames - 1.)) / (uniform - repayment);
        }
    }

    /// The key budget the loss cap took from the key being planned, or
    /// `None` when no loss cap applies: what loss-aware CBR reinvests.
    pub(super) fn uncapped_key_plan(&self) -> Option<f64> {
        self.loss.key_cap_bits(self.uniform_budget())?;
        let cap = self.key_bits_cap_with(self.key_cap_buffer(), self.first_frames_cap());
        Some(self.key_plan_for_cap(cap))
    }

    /// The bits a key is planned at within `cap` bits.
    fn key_plan_for_cap(&self, cap: f64) -> f64 {
        let boost = self.key_boost_for_cap(cap);
        (self.phase_inter_budget(boost) * boost).min(self.settings.capacity)
    }
}

/// The caps on a key's bits (`key_bits_cap`).
#[derive(Debug, Clone, Copy)]
pub(super) struct KeyCaps {
    /// `rate.key_cap_buffer`: most buffers any key may take (0 = none).
    buffer: f64,
    /// `rate.key_cap_buffer_first`: the first key's (0 = `buffer`).
    first: f64,
    /// `rate.key_cap_frames_first`: first key cap in mean frames (0 = none).
    pub(super) first_frames: f64,
}

impl KeyCaps {
    pub(super) fn of(params: &RateParams) -> Self {
        Self {
            buffer: f64::from(params.key_cap_buffer),
            first: f64::from(params.key_cap_buffer_first),
            first_frames: f64::from(params.key_cap_frames_first),
        }
    }

    /// The buffer cap of the stream's first key (`first`) or a later one.
    pub(super) fn buffer(self, first: bool) -> f64 {
        if first && self.first > 0. {
            self.first
        } else {
            self.buffer
        }
    }
}

/// Where the frame being planned stands against the key schedule.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct KeySchedule {
    /// The encoder's frames to the next scheduled key for the next frame
    /// (`LevelEngine::set_frames_to_key`).
    pub(super) told: ToldToKey,
    /// Frames from the frame being planned to the next scheduled periodic
    /// key (1: the next frame is the key); `None` without periodic keys.
    pub(super) frames_to_key: Option<u64>,
}

/// What the encoder told rate control of its key schedule.
#[derive(Debug, Clone, Copy, Default)]
pub(super) enum ToldToKey {
    /// Nothing (rate control on its own, as in its unit tests, and spatial
    /// layers): frames are counted from the last key.
    #[default]
    Nothing,
    /// Frames from the next frame to the next scheduled key (`None`: none
    /// scheduled).
    Frames(Option<u64>),
}
