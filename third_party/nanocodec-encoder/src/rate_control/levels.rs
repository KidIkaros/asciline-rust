//! Quantizer levels: the inter level and its steps, per-role and cadence
//! offsets, quality and stillness floors, pre-key quieting, and the noise and
//! distortion signals that move them.

use super::key_budget::ToldToKey;
use super::{Complexity, INTER_MODEL, KEY_MODEL, LayerShare, LevelEngine, STILL_AVERAGE_SECONDS};
use crate::layer::LayerPosition;
use crate::qp_cadence::{CadenceRole, step_ratio};
use crate::still_refine::KEY_RUN_UP_FRAMES;

/// Running static share below which a duplicate counts as inside motion
/// (`LevelEngine::in_motion`): a source duplicating frames of a moving
/// scene (vlog 720p: 0.34 mean, its duplicates 1.0) against still CCTV
/// (shooting053 0.97, UCF 877 0.98), where a repeat's boost still pays.
const NEAR_REPEAT_STILL_SHARE: f64 = 0.5;

/// The weight of the `frames`th inter frame's static share in the running
/// share at `fps`: a plain mean at first, then an average over about
/// `STILL_AVERAGE_SECONDS`.
fn still_weight(frames: u32, fps: f64) -> f64 {
    (1. / f64::from(frames))
        .max(1. / (STILL_AVERAGE_SECONDS * fps))
        .min(1.)
}

/// The running static share and its motion test, for an encoder whose rate
/// control is plugged (`encoder/plugged_rate.rs`): the duplicate-in-motion
/// test reads it as the legacy path reads [`LevelEngine::in_motion`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RunningStillness {
    share: f64,
    frames: u32,
}

impl RunningStillness {
    /// Count an inter frame's share of unchanged blocks at `fps`.
    pub(crate) fn observe(&mut self, static_fraction: f64, fps: f64) {
        self.frames = self.frames.saturating_add(1);
        self.share += (static_fraction - self.share) * still_weight(self.frames, fps);
    }

    /// Whether the recent frames move ([`LevelEngine::in_motion`]).
    pub(crate) fn in_motion(&self) -> bool {
        self.share < NEAR_REPEAT_STILL_SHARE
    }
}

impl LevelEngine {
    /// Count an inter frame's share of unchanged blocks into `still_share`.
    pub(super) fn track_stillness(&mut self, static_fraction: f64) {
        self.still_frames = self.still_frames.saturating_add(1);
        let weight = still_weight(self.still_frames, self.frame_fps);
        self.still_share += (static_fraction - self.still_share) * weight;
    }

    /// Model slot of a frame: one for keys; one per temporal-layer role in
    /// a layered structure; one per cadence role for flat inter frames, or a
    /// single shared one when the cadence is flat.
    pub(super) fn model_slot(&self, key: bool, index: u64, layer: LayerPosition) -> usize {
        if key {
            KEY_MODEL
        } else if !layer.is_flat() {
            INTER_MODEL + CadenceRole::of_layer(layer).index()
        } else if self.cadence.is_flat() {
            INTER_MODEL
        } else {
            INTER_MODEL
                + self
                    .cadence
                    .role(self.cadence_distance(layer, index))
                    .index()
        }
    }

    /// The inter level step that spends `budget` per frame on average over the cycle
    /// [`Self::cycle_slots`] gives: a local solve for the table step whose
    /// cycle total of learned forecasts fits, by bisection over the whole
    /// planning table (past the fitted step range the forecasts fall at the
    /// edge's slope), then verified forward: the network need not fall with
    /// the step everywhere, so where the bisection's step does not fit, the
    /// next coarser one that does, or the table's coarsest; then the
    /// quantizer one finer where its total is nearer the goal. It is local:
    /// in a response that does not fall monotonically, a finer step that
    /// also fits may lie on an island the bisection passed (review
    /// 2026-12-09). Each role's forecast is
    /// taken with its uncertainty's margin (`LearnedSizeModel::margin`). Scaled by the
    /// picture's `block_ratio`, as the closed form's level step is an
    /// effective step.
    ///
    /// Each role is forecast against its own reference in the cycle at the
    /// candidate level ([`cycle_references`]), not against the planned
    /// picture's reference: with the planned picture's, a cycle planned
    /// from the picture after the boosted one read every role as
    /// referencing a fine step, and one planned from the boosted picture
    /// every role as referencing a coarse one, so the level swung with the
    /// picture being planned (AV1 medium `pool_in_to_tree_pristine` 730k:
    /// up to 20 levels finer through the cycle, the boosted picture back
    /// at the top), the ordinary pictures came out 22 % finer than the
    /// source-change model's against the boosted one's step, and the encode
    /// took 15 % more instructions.
    pub(super) fn learned_level_step(
        &self,
        budget: f64,
        strength: f64,
        layer: LayerPosition,
        distance: u64,
        block_ratio: f64,
    ) -> f64 {
        let model = &self.learned;
        let slots = self.cycle_slots(strength, layer, distance);
        let references = cycle_references(&self.cycle_layers(layer, distance, slots.len()));
        let goal = slots.len() as f64 * budget.max(1.);
        let margins: Vec<f64> = slots
            .iter()
            .map(|&(slot, _)| model.margin(slot - INTER_MODEL).exp())
            .collect();
        let total = |q: u32| -> f64 {
            let step = self.sample_step(q);
            slots
                .iter()
                .zip(&references)
                .zip(&margins)
                .map(|((&(slot, ratio), &reference), margin)| {
                    let reference = step * slots[reference].1;
                    margin * model.bits_referenced(slot - INTER_MODEL, step * ratio, reference)
                })
                .sum()
        };
        let fits = |q: u32| total(q) <= goal;
        let (mut finest, mut coarsest) = (self.settings.min, self.settings.max);
        while finest < coarsest {
            let middle = finest + (coarsest - finest) / 2;
            if fits(middle) {
                coarsest = middle;
            } else {
                finest = middle + 1;
            }
        }
        let q = (finest..=self.settings.max)
            .find(|&q| fits(q))
            .unwrap_or(self.settings.max);
        // The finest quantizer that fits sits under the goal by up to one
        // table step's bits (H.264/HEVC/VVC: 12 % of the step a quantizer);
        // the one finer than it, past the goal, is taken where it is nearer
        // the goal in ratio, so the plan lands on its budget on average
        // rather than under it. Always taking the coarser one left the
        // learned plan's pictures at 0.927 (H.264) and 0.945 (VVC) of their
        // targets, the streams at 0.974 and 0.975 of the rate (medium, 16
        // draw clips x the 500/800 rungs); nearest: 1.018 and 1.053, 0.987
        // and 0.988.
        let nearer = q
            .checked_sub(1)
            .filter(|&finer| finer >= self.settings.min)
            .filter(|&finer| total(finer) * total(q) < goal * goal);
        let q = nearer.unwrap_or(q);
        self.steps[q as usize] * block_ratio
    }

    /// Quantizer `q`'s step in sample levels (what the learned size model
    /// and `Attempt::step` read).
    pub(super) fn sample_step(&self, q: u32) -> f64 {
        self.steps[q as usize] * self.calibration.sample_step_scale
    }

    /// The temporal layer of each of the `count` pictures
    /// [`Self::cycle_slots`] lists, in its order.
    fn cycle_layers(&self, layer: LayerPosition, distance: u64, count: usize) -> Vec<u8> {
        if layer.is_flat() {
            return vec![0; count];
        }
        let positions = layer.cycle();
        let period = positions.len() as u64;
        // `cycle_slots` lists the mini-GOP from position 0, or a cadence
        // cycle from its first frame at the mini-GOP position it falls on.
        let first = if self.ladder.base_cadence() == 0. || self.cadence.is_flat() {
            0
        } else {
            let first_frame = *self.cadence.cycle(distance).start();
            (u64::from(layer.position) + first_frame % period + period - distance % period) % period
        };
        (0..count as u64)
            .map(|n| positions[((first + n) % period) as usize].layer)
            .collect()
    }

    /// The model slots and step ratios of the cadence cycle (or layered
    /// mini-GOP) holding the frame `distance` frames after the key.
    pub(super) fn cycle_slots(
        &self,
        strength: f64,
        layer: LayerPosition,
        distance: u64,
    ) -> Vec<(usize, f64)> {
        if layer.is_flat() && self.cadence.is_flat() {
            return vec![(INTER_MODEL, 1.)];
        }
        let role =
            |role: CadenceRole, offset: f64| (INTER_MODEL + role.index(), step_ratio(offset));
        if layer.is_flat() {
            self.cadence
                .cycle(distance)
                .map(|d| role(self.cadence.role(d), self.cadence_role_offset(d, strength)))
                .collect()
        } else {
            let positions = layer.cycle();
            if self.ladder.base_cadence() == 0. || self.cadence.is_flat() {
                positions
                    .into_iter()
                    .map(|position| {
                        role(
                            CadenceRole::of_layer(position),
                            self.ladder_offset(position),
                        )
                    })
                    .collect()
            } else {
                // The cadence cycle holding this frame, each frame at its
                // mini-GOP position and, on T0, its cadence share.
                let period = u64::from(layer.period);
                let at = |d: u64| {
                    let position =
                        (u64::from(layer.position) + d + period - distance % period) % period;
                    positions[position as usize]
                };
                let base = self.ladder.base_cadence();
                self.cadence
                    .cycle(distance)
                    .map(|d| {
                        let position = at(d);
                        let cadence = if position.layer == 0 {
                            base * self.cadence_role_offset(d, strength)
                        } else {
                            0.
                        };
                        role(
                            CadenceRole::of_layer(position),
                            self.ladder_offset(position) + cadence,
                        )
                    })
                    .collect()
            }
        }
    }

    /// The inter level quantizer of the latest inter frame (`None` before
    /// the first): the quantizer the frames around a key are coded at.
    pub fn inter_level(&self) -> Option<u32> {
        self.last_inter_quantizer
    }

    /// The QP cadence's strength on the frame `hint` describes: the
    /// cadence's own, or the structure's depth where that is stronger.
    pub(super) fn cadence_strength(&self, hint: &Complexity) -> f64 {
        // A repeated input refines nothing its successors inherit that its
        // predecessor did not (`cadence_origin`).
        if hint.repeat {
            return 0.;
        }
        self.cadence_strength_at(hint, self.cadence_depth)
    }

    /// The QP cadence's strength on the frame `hint` describes with the
    /// structure's depth `depth` (the encoder's `cadence_depth`), whatever
    /// depth the controller holds.
    ///
    /// One owner of the base-to-leaf contrast: the measured inheritance is
    /// the depth where nothing chooses one; where a force or a learned
    /// option chose the depth (`depth_chosen`), that depth is the depth and
    /// the inheritance does not raise the strength under it. Compounded,
    /// a chosen depth 1.5 or 2 came on top of an inherited strength of up
    /// to `structure.depth_max` (1.35 on AV1 medium): AV1 medium CBR, 18
    /// clips, each forced depth against its own flat, depth 1.5 +2.63 and 2
    /// +11.87 with the inheritance on, -0.56 and +3.14 with it off
    /// (structure-model depth check, 2026-12-09).
    pub(super) fn cadence_strength_at(&self, hint: &Complexity, depth: Option<f64>) -> f64 {
        // An unmeasured share reads as no static blocks, as on a frame
        // without a reference (step 7 of the source-history removal).
        let static_fraction = hint.static_fraction.unwrap_or(0.);
        let own = self.cadence.strength(static_fraction, hint.motion);
        depth
            .filter(|_| !self.depth_chosen)
            .map_or(own, |depth| own.max(depth))
    }

    /// The least QP cadence strength (0..1) on the frames that follow,
    /// when the structure sets one from the measured inheritance
    /// (`inheritance.rs`, `structure.inherited_depth`); `None` leaves the
    /// strength to the cadence alone (static share and motion gate).
    pub fn set_cadence_depth(&mut self, depth: Option<f64>) {
        self.cadence_depth = depth;
    }

    /// Whether the encoder should report the luma distortion of the frame
    /// just coded (`observe_distortion`): every frame for the quiet
    /// run-up; else, for `rate.key_quality_match`, keys
    /// and the [`KEY_RUN_UP_FRAMES`] before a scheduled key, all its match
    /// reads. Without that the presets that turn the quiet run-up off
    /// planned their keys at the last inter level alone, which on a still
    /// picture moves with every refinement burst (AV2 Faster's cheaper key
    /// modes, b9c7a6382, `pool_chad_1_093` 298k, keys every 300: the same
    /// inter frames to frame 291, then a burst at 292 of 150 against 74
    /// kbit, level 182 against 174 at the key, key 78 against 108 kbit,
    /// 24.98 against 25.68 dB).
    pub fn wants_distortion(&self) -> bool {
        let run_up = self.key_quality_match > 0.
            && (self.last_key
                || self
                    .key_schedule
                    .frames_to_key
                    .is_some_and(|frames| frames <= KEY_RUN_UP_FRAMES));
        self.still.quiets() || run_up
    }

    /// The share (0..=1) of the frame just coded that the noise skip took,
    /// for the skip-aware budget of the next inter frame; a key resets it.
    pub fn observe_noise_skip(&mut self, skipped_share: f64) {
        if self.last_key {
            self.skip_budget.reset();
        } else {
            self.skip_budget.observe(skipped_share);
        }
    }

    /// The luma mean squared error of the frame just coded, for the key's
    /// quality match.
    pub fn observe_distortion(&mut self, mse: f64) {
        self.key_quality.observe(self.last_key, mse);
    }

    /// Finest quantizer the quality cap allows the next frame
    /// (`quality_cap.rs`).
    pub(super) fn quality_floor(&self) -> u32 {
        self.quantizer_for(self.quality_floor.step())
    }

    /// The QP offset of the next frame from the inter level: its layer's
    /// ladder offset, its cadence offset, or 0 (keys and flat streams).
    pub(super) fn frame_offset(
        &self,
        key: bool,
        layer: LayerPosition,
        index: u64,
        strength: f64,
    ) -> f64 {
        if key || (layer.is_flat() && self.cadence.is_flat()) {
            0.
        } else if !layer.is_flat() {
            self.ladder_offset(layer) + self.base_cadence_offset(layer, index, strength)
        } else {
            self.cadence_offset(layer, index, strength)
        }
    }

    /// The QP cadence's share on a T0 frame of a layered mini-GOP
    /// (`layers.base_cadence`), at its distance from the key: every
    /// cadence-period-th frame's T0 is coded finer, so content the T0 chain
    /// passes on is refined less often but finer, as on flat streams.
    fn base_cadence_offset(&self, layer: LayerPosition, index: u64, strength: f64) -> f64 {
        if layer.layer != 0 || self.ladder.base_cadence() == 0. {
            return 0.;
        }
        self.ladder.base_cadence() * self.cadence_offset(layer, index, strength)
    }

    /// QP offset from the inter level to the mean step of the mini-GOP
    /// holding `layer`, the level a key is planned against (`key_step`). A
    /// flat cadence's level is its middle frames' quantizer (base finer,
    /// leaves coarser: 0 here), but the layer ladder anchors the level at
    /// T0, its finest frame, so a key held to that level was planned like a
    /// T0 frame instead of like its inter frames. AV1 Veryfast with fixed
    /// L1T3 (`pool_crowd_mot_mot17_04`, 97 kbit/s, keys every 2 s): keys at
    /// qindex 180 against 203 unlayered, 1.8x the bytes, 2.8 dB above the P
    /// frames before them; planned against the mean (`rate.key_level_mean`
    /// 1), qindex 216 and 0.64 dB. L1T3 at the CBR ladder (0.35 / 0.7) puts
    /// the mean 6 QP above T0.
    pub(super) fn level_mean_offset(&self, layer: LayerPosition) -> f64 {
        if layer.is_flat() {
            return 0.;
        }
        let cycle = layer.cycle();
        let sum: f64 = cycle.iter().map(|&p| self.ladder_offset(p)).sum();
        sum / cycle.len() as f64
    }

    /// The QP offset inter frame `index` at `layer` gets from the inter
    /// level by its role at cadence `strength` (`frame_offset`), for
    /// planning that precedes [`Self::select_within`].
    pub fn role_offset(&self, layer: LayerPosition, index: u64, strength: f64) -> f64 {
        self.frame_offset(false, layer, index, strength)
    }

    /// QP units from the base to the leaf frames of the cadence cycle
    /// holding flat inter frame `index` at `strength` ([`QpCadence::span`],
    /// at this controller's scaled cadence).
    pub fn cadence_span(&self, index: u64, strength: f64) -> f64 {
        self.cadence
            .span(self.cadence_distance(LayerPosition::FLAT, index), strength)
    }

    /// On a layered stream whose base layer takes a share of the QP cadence
    /// (`layers.base_cadence`): whether inter picture `index` at `position`
    /// is a cadence base, the base-layer picture on the cadence's base place
    /// that the cadence boosts. `None` where the base layer takes no cadence,
    /// no cadence period is in force at the picture (a start-up cadence that
    /// has ended into none) or the stream is flat: its base-layer pictures
    /// are all coded alike.
    pub fn layered_cadence_base(&self, position: LayerPosition, index: u64) -> Option<bool> {
        if position.is_flat() || self.ladder.base_cadence() == 0. || self.cadence.is_flat() {
            return None;
        }
        let distance = self.cadence_distance(position, index);
        self.cadence.place(distance)?;
        Some(position.layer == 0 && self.cadence.role(distance) == CadenceRole::Base)
    }

    /// QP units from layered cadence base `index` at `position`
    /// ([`Self::layered_cadence_base`]) to the top layer of its period at
    /// cadence `strength`: the ladder's top-layer offset and the base
    /// layer's share of the cadence boost, unscaled as
    /// [`Self::cadence_span`] is for a flat cycle.
    pub fn layered_cadence_span(&self, position: LayerPosition, index: u64, strength: f64) -> f64 {
        let distance = self.cadence_distance(position, index);
        let (base, _) = self.cadence.flat_offsets(distance, strength);
        self.ladder.top_offset(position) - self.ladder.base_cadence() * base
    }

    /// Frame `index`'s place in the QP cadence at structure position
    /// `layer`. A flat stream counts coded pictures since the last key, a
    /// repeat frame taking none (`cadence_origin`). A temporal ladder keeps
    /// its pattern's phase from the key: a repeat frame takes its place in
    /// the reference pattern (a disposable T2 does), so counting past it
    /// would put every later T0 on a leaf place and give it the leaf
    /// penalty instead of the base boost (review 2026-12-05, round 6: one T2
    /// repeat at frame 5 of L1T3, period 4, left every later T0 one QP
    /// coarser than the level instead of four finer).
    pub(super) fn cadence_distance(&self, layer: LayerPosition, index: u64) -> u64 {
        let origin = if layer.is_flat() {
            self.cadence_origin
        } else {
            self.last_key_index
        };
        index.saturating_sub(origin)
    }

    /// Whether the recent frames move: the running static-block share
    /// (`track_stillness`, over `STILL_AVERAGE_SECONDS`) below
    /// [`NEAR_REPEAT_STILL_SHARE`]. A duplicate inside motion takes no
    /// cadence place (`Encoder` `input_repeats`).
    #[must_use]
    pub fn in_motion(&self) -> bool {
        self.still_share < NEAR_REPEAT_STILL_SHARE
    }

    /// Whether flat inter frame `index` falls on a base place of the QP
    /// cadence (the place a duplicate inside motion passes on).
    #[must_use]
    pub fn is_cadence_base(&self, index: u64) -> bool {
        !self.cadence.is_flat()
            && self
                .cadence
                .role(self.cadence_distance(LayerPosition::FLAT, index))
                == CadenceRole::Base
    }

    /// The frame just planned takes no flat cadence place (a repeat frame,
    /// or a duplicate inside motion: `Complexity::repeat`), so the next
    /// frame takes the place it fell on.
    pub fn pass_cadence_place(&mut self) {
        self.cadence_origin += 1;
    }

    /// The cadence offset of inter frame `index` at structure position
    /// `layer` and `strength`, quieted before a key.
    pub(super) fn cadence_offset(&self, layer: LayerPosition, index: u64, strength: f64) -> f64 {
        self.quieted(
            index,
            self.cadence_role_offset(self.cadence_distance(layer, index), strength),
        )
    }

    /// The QP cadence's offset `distance` frames after the key at
    /// `strength`, scaled by `rate.cadence_depth_scale`: what both the
    /// cycle solve and the picture plan read.
    fn cadence_role_offset(&self, distance: u64, strength: f64) -> f64 {
        self.depth_scale * self.cadence.offset(distance, strength)
    }

    /// The layer ladder's offset of `position` from its base layer, scaled
    /// by `rate.cadence_depth_scale` as [`Self::cadence_role_offset`] is.
    fn ladder_offset(&self, position: LayerPosition) -> f64 {
        self.depth_scale * self.ladder.offset(position)
    }

    /// `offset` with no base boost in the last `rate.prekey_quiet` before a
    /// scheduled periodic key: whatever a finer frame refines there the key
    /// codes again (AV1 Default, 600 f still points: 8-20% of the base
    /// bursts' bits fell in the second before a key).
    fn quieted(&self, index: u64, offset: f64) -> f64 {
        self.still.quieted(
            self.to_key(index),
            offset,
            self.key_quality.quiet_strength(),
        )
    }

    /// Frames from frame `index` to the next scheduled key (`None`: none
    /// scheduled): the encoder's schedule when it told us, else counted from
    /// the last key (every key restarts the schedule, `key_clock.rs`).
    pub(super) fn to_key(&self, index: u64) -> Option<u64> {
        if let ToldToKey::Frames(told) = self.key_schedule.told {
            return told;
        }
        let period = u64::from(self.period);
        (period > 0 && self.period != u32::MAX)
            .then(|| period - index.saturating_sub(self.last_key_index) % period)
    }

    /// How far the quiet run-up to a key applies (`KeyQuality::quiet_strength`).
    pub fn prekey_quiet_strength(&self) -> f64 {
        self.key_quality.quiet_strength()
    }

    /// Largest change of the inter level from one frame to the next: the
    /// codec's step limit times `rate.level_step_scale`. The level re-solves
    /// every frame from noisy complexity hints, and on steady content that
    /// jitter alone is visible flicker (AV1 `lowlight_pp22_004` at 500 kbps,
    /// cadence off: mean |dPSNR| 0.115 dB with the 20-qindex limit, 0.063
    /// with 2). On the CBR flicker set (3 lowlight, bodycam, crowd, pan; 150
    /// f) 0.5 gave AV1 `J_real` -0.1%, mean |dPSNR| -0.04 dB (bodycam -0.10)
    /// and bodycam worst-1% -31%; 0.25 reacted too slowly (`J_real` +1.1%).
    ///
    /// The limit is scaled down by `rate.still_level_damping` times
    /// the running unchanged-block share. On a still picture an inter
    /// frame's bits barely respond to its level until the level passes the
    /// quality the picture holds, then jump 100-500x (a refinement: H.264
    /// `fit_static_otw283` 150 kbps, 35-byte frames at QP 45-65, then 12-26
    /// kB at QP 32-35). The level, solved from a budget those frames
    /// cannot spend, descends at its full step limit and overshoots that
    /// cliff by however far the last step carried it, so a near-no-op
    /// decision change (0.25 -> 0.26 lambdas of the winner walk) moved the
    /// 150-frame bytes by -6.7 %. Descending slower makes each crossing
    /// shallower and its refinement smaller and more regular.
    pub(super) fn level_step(&self) -> u32 {
        let damped = 1. - self.still_level_damping * self.still_share;
        ((f64::from(self.settings.step) * self.level_step_scale * damped).round() as u32).max(1)
    }

    /// `level`, raised to `floor`, within the bounds `share` sets the frame
    /// (an inter frame's finest quantizer, a key's anchor), and whether the
    /// share capped it (its budget scale or its quantizer floor). The frame's
    /// plan caps end here: recode rooms after the plan see only its
    /// reallocated drain.
    pub(super) fn share_bounded_level(
        &mut self,
        key: bool,
        level: u32,
        floor: u32,
        share: &LayerShare,
    ) -> (u32, bool) {
        let (min, max) = (self.settings.min, self.settings.max);
        let min_inter_q = share.min_inter_quantizer.filter(|_| !key);
        let capped =
            !key && (share.budget_scale < 1.0 || min_inter_q.is_some_and(|min_q| level < min_q));
        self.share = LayerShare {
            reallocated_bits: share.reallocated_bits,
            ..LayerShare::WHOLE
        };
        let mut level = level.max(floor);
        if let Some(min_q) = min_inter_q {
            level = level.max(min_q.clamp(min, max));
        }
        if let Some(anchor) = share.key_anchor.filter(|_| key) {
            let lo = anchor.min.clamp(min, max);
            level = level.clamp(lo, anchor.max.clamp(lo, max));
        }
        (level, capped)
    }
}

/// The reference of each picture of a cycle whose pictures sit on temporal
/// `layers` (in coding order), as an index into it: the nearest earlier
/// picture of a lower layer, or of the base layer for a base picture,
/// counting back round the cycle (the cycle repeats: its first pictures
/// reference the last cycle's). A flat cycle's picture references the one
/// before it.
pub(super) fn cycle_references(layers: &[u8]) -> Vec<usize> {
    let count = layers.len();
    (0..count)
        .map(|picture| {
            (1..=count)
                .map(|back| (picture + count - back) % count)
                .find(|&earlier| {
                    layers[earlier] < layers[picture]
                        || (layers[picture] == 0 && layers[earlier] == 0)
                })
                .unwrap_or(picture)
        })
        .collect()
}
