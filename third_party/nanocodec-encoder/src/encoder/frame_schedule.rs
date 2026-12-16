//! Frame decisions on structure: the frame type (periodic or requested
//! keys), its place in the key schedule, long-term and second
//! references, and the motion signals the temporal structure adapts to.

use super::Encoder;
use super::{FrameDecision, FrameSchedule, FrameStart};
use crate::backend::{CodecBackend, FrameType};
use crate::layer::LayerPosition;
use crate::ltr::LtrAction;
use crate::qp_cadence::{CadenceRole, MotionHint};
use crate::rate_control::api::Restart;
use crate::structure::{FrameReferences, MotionSignal};
use nc_analysis::global::GlobalMotion;
use nc_analysis::{Analyzer, FrameAnalysis, Scene};

impl<B: CodecBackend> Encoder<B> {
    /// The structure planned before analysis: the scheduled type, the
    /// long-term reference's action, and the references the motion search
    /// measures against.
    pub(super) fn schedule_frame(&mut self, start: &FrameStart) -> FrameSchedule {
        let index = start.index;
        let (scheduled, ltr_action) = self.ltr_plan(index);
        let on_schedule = self.periodic_key();
        let key_horizon = self.key_horizon(scheduled == FrameType::Key && !on_schedule);
        // A recovery frame restarts the layer pattern, as a key frame does.
        let recovery = ltr_action == LtrAction::Recover;
        // A plugged controller chooses the stretch's structure before it is
        // planned (`plugged_structure.rs`).
        let restart = match (scheduled, recovery) {
            (FrameType::Key, _) => Restart::Key,
            (_, true) => Restart::LongTermRecovery,
            _ => Restart::Continue,
        };
        self.plan_plugged_structure(index, restart, key_horizon);
        let planned = self.with_ltr(
            ltr_action,
            index,
            self.structure
                .peek(index, scheduled == FrameType::Key || recovery),
        );
        let planned = self.with_second(index, planned, (scheduled == FrameType::Key, None));
        // A held frame is coded as a copy of the frame just before it, the
        // picture the receiver shows (`hold.rs` "Repeat frames").
        let repeat = start.held
            && scheduled != FrameType::Key
            && !recovery
            && planned.reference.distance == 1
            && self.refresh.is_none();
        FrameSchedule {
            scheduled,
            ltr_action,
            on_schedule,
            recovery,
            planned,
            repeat,
            key_horizon,
        }
    }

    /// The frame's structure once analysed: the temporal structure gives its
    /// references, and the long-term and second
    /// references and receiver feedback record it as coded.
    pub(super) fn decide_structure(
        &mut self,
        start: &FrameStart,
        schedule: &FrameSchedule,
        analyzer: Option<&Analyzer>,
    ) -> FrameDecision {
        let index = start.index;
        let FrameSchedule {
            scheduled,
            ltr_action,
            on_schedule,
            recovery,
            planned,
            repeat,
            key_horizon,
        } = *schedule;
        let frame_type = scheduled;
        let key = frame_type == FrameType::Key;
        if key {
            self.layer.last_key_index = index;
            self.layer.cadence_origin = index;
        }
        // The picture takes its place: a plugged controller's staged cadence
        // is committed with it (`plugged_structure.rs`).
        self.commit_plugged_structure();
        self.key_schedule_coded(key, on_schedule);
        if let Some(inheritance) = self.layer.inheritance.as_ref() {
            self.structure
                .observe_inheritance(inheritance.loss().map(|loss| loss as f32));
        }
        let references = self.structure.next(index, key || recovery);
        let ltr_action = if key { LtrAction::None } else { ltr_action };
        let references = self.with_ltr(ltr_action, index, references);
        // The motion was measured against the planned reference.
        if let Some(a) = analyzer.and_then(Analyzer::analysis)
            // Scene: how does the picture move, and how much of it is static?
            && let Some(hint) =
                cadence_motion_hint(a.scene(), planned.reference.distance, self.layer.width)
        {
            self.moving_camera.observe(
                hint.camera_motion,
                f64::from(a.scene().static_share().unwrap_or(0.0)),
            );
        }
        if let Some(second) = self.layer.second.as_mut() {
            second.camera_moving(self.moving_camera.moving());
        }
        let depth = analyzer
            .and_then(Analyzer::analysis)
            .map(|a| self.cadence_depth(a, &references));
        let references = self.with_second(index, references, (key, depth));
        let references = self.with_context_chain(index, key, references);
        // The planned repeat, where the structure kept its reference (else
        // the frame is coded as usual, without an analysis).
        self.repeating = repeat && !key && references.reference.distance == 1;
        if let Some(ltr) = self.ltr.as_mut() {
            ltr.coded(index, key, ltr_action);
        }
        if let Some(second) = self.layer.second.as_mut() {
            second.coded(index, &references);
        }
        let since_key = index - self.layer.last_key_index;
        let size = (self.layer.coded_width, self.layer.coded_height);
        if let Some(chain) = self.layer.context_chain.as_mut() {
            chain.coded((index, since_key), key || recovery, size, &references);
        }
        let referenced = self.feedback.coded(index, (key, recovery), &references);
        FrameDecision {
            frame_type,
            key,
            recovery,
            references,
            depth,
            referenced,
            key_horizon,
        }
    }

    /// The temporal structure adapts to the motion the analysis measured
    /// against the scheduled frame's planned reference; a repeat frame,
    /// which is not analysed, is observed as the still repeat it is.
    pub(super) fn observe_frame_motion(
        &mut self,
        analysis: Option<&FrameAnalysis>,
        schedule: &FrameSchedule,
    ) {
        if schedule.repeat {
            self.structure.observe(MotionSignal::REPEAT_FRAME);
            return;
        }
        let distance = schedule.planned.reference.distance;
        if let Some(signal) = analysis.and_then(|a| motion_signal(a, distance, self.layer.width)) {
            self.structure.observe(signal);
        }
    }

    /// The staged input's type: a key frame every `intra_period` frames, on
    /// request, or always if the backend has no inter frames.
    pub(super) fn frame_type(&mut self) -> FrameType {
        let forced = std::mem::take(&mut self.force_keyframe);
        if !forced && self.backend.supports_inter() && !self.periodic_key() {
            FrameType::Inter
        } else {
            FrameType::Key
        }
    }

    /// Whether the input being staged (dated `frame_time`, coded or not) is
    /// a scheduled key: the first at or past each period boundary from the
    /// last key, or only the first input while intra refresh replaces
    /// periodic keys (`key_clock.rs`). Untimed inputs count one interval
    /// each, timestamped ones follow capture time; inputs held or dropped
    /// count as well, so they never move a key.
    pub(super) fn periodic_key(&self) -> bool {
        self.key_clock.is_due(self.frame_time, self.key_period())
    }

    /// The input being coded is coded (a key when `key`, on the schedule
    /// when `on_schedule`): the key schedule records it, and restarts from an
    /// unscheduled key (`key_clock.rs`).
    pub(super) fn key_schedule_coded(&mut self, key: bool, on_schedule: bool) {
        self.key_clock.coded(self.frame_time, self.key_period());
        if key && !on_schedule {
            self.key_clock.restart(self.frame_time);
        }
    }

    /// The horizon of the input being staged ([`KeyClock::horizon`]): nominal
    /// frames from it to the next scheduled key once it is coded, a key
    /// that `restarts` the schedule (one it did not ask for) serving a whole
    /// period. Computed once per input, before anything is committed
    /// ([`Self::schedule_frame`]), and read by every user of it: the legacy
    /// controller's planning, a plugged controller's frame facts and
    /// structure choice, and the block terms. Once the input is recorded
    /// ([`Self::key_schedule_coded`]) no key restarts the schedule any more,
    /// so `restarts` is false.
    ///
    /// [`KeyClock::horizon`]: crate::key_clock::KeyClock::horizon
    pub(super) fn key_horizon(&self, restarts: bool) -> Option<u64> {
        self.key_clock
            .horizon(self.frame_time, self.key_period(), restarts)
    }

    /// The key interval feature of key-frame settings (`key_interval.rs`):
    /// every key restarts the schedule (`key_clock.rs`), so each serves the
    /// key period.
    pub(super) fn key_ln_interval(&self) -> f64 {
        crate::key_interval::ln_interval(self.key_period(), self.nominal_fps())
    }

    /// Frames per second of the nominal rate in force (`nominal_rate`).
    pub(super) fn nominal_fps(&self) -> f64 {
        f64::from(self.nominal_rate.num) / f64::from(self.nominal_rate.den)
    }

    /// Frames between scheduled key frames (effectively never with intra
    /// refresh, whose sweeps replace them).
    pub(super) fn key_period(&self) -> u64 {
        if self.refresh.is_some() {
            u64::MAX
        } else {
            u64::from(self.config.intra_period)
        }
    }

    /// [`Self::key_period`] as rate control's configured interval
    /// (`RateConfig::key_period`): `None` while intra refresh replaces
    /// periodic keys.
    pub(super) fn periodic_key_interval(&self) -> Option<u32> {
        self.refresh.is_none().then_some(self.config.intra_period)
    }

    /// Whether frame `index` at `position` is a base frame of SVT's
    /// flat-IPP pseudo-layer cadence: every `base_period`th frame, or with
    /// real temporal layers the T0 frames.
    pub(super) fn is_cadence_base(&self, index: u64, position: LayerPosition) -> bool {
        let period = (self.decision_params.base_period.round() as u64).max(1);
        if position.layers > 1 {
            position.layer == 0
        } else {
            index.is_multiple_of(period)
        }
    }

    /// Frame `index`'s scheduled type and what the long-term reference
    /// policy does to it (`ltr.rs`): a loss without a usable LTR forces a
    /// key frame.
    pub(super) fn ltr_plan(&mut self, index: u64) -> (FrameType, LtrAction) {
        let scheduled = self.frame_type();
        let base = self.structure.peek(index, false).position.layer == 0;
        match (self.ltr.as_ref(), scheduled) {
            (Some(ltr), FrameType::Inter) => match ltr.action(index, base) {
                LtrAction::Key => (FrameType::Key, LtrAction::None),
                action => (FrameType::Inter, action),
            },
            _ => (scheduled, LtrAction::None),
        }
    }

    /// `references` changed by the LTR policy's `action` for frame `index`.
    pub(super) fn with_ltr(
        &self,
        action: LtrAction,
        index: u64,
        references: FrameReferences,
    ) -> FrameReferences {
        match self.ltr.as_ref() {
            Some(ltr) => ltr.apply(action, index, references),
            None => references,
        }
    }

    pub(crate) fn with_second(
        &self,
        index: u64,
        references: FrameReferences,
        (key, depth): (bool, Option<f64>),
    ) -> FrameReferences {
        match self.layer.second.as_ref() {
            Some(second) => {
                let high_quality = key || self.holds_second_reference(index, references.position);
                let applied = second.apply(index, high_quality, references);
                second.planned(applied, high_quality, depth)
            }
            None => references,
        }
    }

    /// `references` of frame `index` with the upper layers' context chain
    /// (`context_chain.rs`), when the stream keeps one.
    fn with_context_chain(
        &self,
        index: u64,
        key: bool,
        references: FrameReferences,
    ) -> FrameReferences {
        let since_key = index - self.layer.last_key_index;
        let size = (self.layer.coded_width, self.layer.coded_height);
        match self.layer.context_chain.as_ref() {
            Some(chain) => chain.apply((index, since_key), key, size, references),
            None => references,
        }
    }

    /// Whether inter frame `index` is coded finer than its neighbours: a
    /// base-layer frame of a layered structure, or a base frame of the QP
    /// cadence (`qp_cadence.rs`, or the one a plugged controller chose,
    /// `plugged_structure.rs`) in a flat one.
    pub(super) fn is_high_quality(&self, index: u64, position: LayerPosition) -> bool {
        if position.layers > 1 {
            position.layer == 0
        } else {
            self.at_cadence_base(index)
        }
    }

    /// Whether frame `index` falls on a base place of the QP cadence (the
    /// one a plugged controller chose, or the encoder's own).
    fn at_cadence_base(&self, index: u64) -> bool {
        if let Some((place, period)) = self.chosen_cadence_place(index) {
            place == 0 && period > 1
        } else {
            self.layer
                .cadence
                .role(index.saturating_sub(self.layer.cadence_origin))
                == CadenceRole::Base
        }
    }

    /// Whether inter frame `index` is the second reference's high-quality
    /// frame (`second_reference.rs`): it refreshes the long-term slot and,
    /// as the plan allows, predicts from the one held there. One rule with
    /// or without temporal layers: the QP cadence's base picture, on the
    /// base layer beside layers. Taking every base-layer frame instead
    /// broke the chain: each one refreshed the slot, so the next one's
    /// primary reference (the previous T0) was the held frame itself and
    /// none carried a second reference; the cadence-boosted T0 then
    /// predicted only from the coarser T0 two frames back (AV1 medium,
    /// forced L1T2 with the base-layer cadence, half pool: second
    /// reference on 1.4 % of T0 frames against 32 % of flat even frames,
    /// T0 +13 % bits for +0.04 dB, docs: av1-medium-layers-20261209.md).
    ///
    /// Where no cadence period is in force on a layered stream (no cadence,
    /// or a start-up cadence that has ended into none) every base-layer
    /// frame holds it, as before the rule: with no cadence base the slot was
    /// never renewed, and the key aged past the reach.
    pub(super) fn holds_second_reference(&self, index: u64, position: LayerPosition) -> bool {
        if position.is_flat() {
            return self.at_cadence_base(index);
        }
        position.layer == 0 && self.layered_cadence_place(index).is_none_or(|base| base)
    }

    /// On a layered stream: whether base-layer frame `index` falls on a base
    /// place of the QP cadence; `None` where no cadence period is in force.
    /// The distance counts from the last key, as the level engine counts a
    /// layered picture's (`LevelEngine::cadence_distance`): the flat cadence
    /// origin moves on with repeat frames, the temporal pattern's phase does
    /// not.
    fn layered_cadence_place(&self, index: u64) -> Option<bool> {
        let distance = index.saturating_sub(self.layer.last_key_index);
        self.layer.cadence.place(distance)?;
        Some(self.layer.cadence.role(distance) == CadenceRole::Base)
    }
}

/// The camera's displacement against the frame's reference (luma samples):
/// the global motion fit's translation plus its zoom at the picture edge.
pub(super) fn camera_displacement(global: GlobalMotion, width: usize) -> f32 {
    global.tx.hypot(global.ty) + global.zoom.abs() * width as f32 / 2.0
}

/// What the adaptive temporal structure reads from one frame's motion:
/// camera motion per frame (global translation plus zoom at the picture
/// edge, over the reference distance), for distance-1 frames the
/// compensable share of the frame difference, the static-block fraction
/// and the motion-compensated residual, and from the frame's analysis (`frame`, when there is one) the
/// still-block fraction and whether the input repeats the previous one.
pub(super) fn motion_signal(
    frame: &FrameAnalysis,
    distance: u32,
    width: usize,
) -> Option<MotionSignal> {
    let adjacent = distance == 1;
    // Scene: how did the camera and the picture move, and how much of the
    // picture is static, still, or noise that no motion removes?
    let scene = frame.scene();
    let camera = scene.camera_motion()?;
    Some(MotionSignal {
        camera_motion: camera_displacement(camera, width) / distance.max(1) as f32,
        compensable: adjacent.then(|| scene.compensable_share()).flatten(),
        still_fraction: scene.still().map(|still| still.fraction),
        repeat: frame.repeat,
        static_fraction: adjacent.then(|| scene.static_share()).flatten(),
    })
}

/// The motion the QP cadence and the camera-motion readers take from a
/// frame analysed against a reference `distance` pictures back: the camera
/// motion wherever the motion fit exists, at any distance (per picture;
/// over two or more pictures the fit measures the net displacement, so
/// jitter that reverses within the interval cancels), and the compensable
/// share only against the immediate predecessor (not comparable over longer
/// distances).
pub(super) fn cadence_motion_hint(
    scene: Scene<'_>,
    distance: u32,
    width: usize,
) -> Option<MotionHint> {
    let camera = scene.camera_motion()?;
    Some(MotionHint {
        camera_motion: f64::from(camera_displacement(camera, width) / distance.max(1) as f32),
        compensable: (distance == 1)
            .then(|| scene.compensable_share())
            .flatten()
            .map(f64::from),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nc_analysis::SourceChain;
    use nc_common::{Picture, PlaneIndex};

    /// Wide enough for the global motion fit's minimum number of points.
    const WIDTH: usize = 384;
    const HEIGHT: usize = 256;

    /// A textured picture shifted `dx` samples to the left.
    fn panned(dx: f64) -> Picture {
        let mut picture = Picture::new(WIDTH, HEIGHT, 128).unwrap();
        let mut luma = picture.plane_mut(PlaneIndex::Y).view_mut();
        for y in 0..HEIGHT {
            for (x, sample) in luma.row_mut(y).iter_mut().enumerate() {
                let (x, y) = (x as f64 + dx, y as f64);
                let value = 128.
                    + 40. * (0.131 * x + 0.071 * y).sin()
                    + 30. * (0.053 * x - 0.113 * y + 1.).sin()
                    + 25. * (0.217 * x + 0.171 * y + 2.).sin();
                *sample = value.round().clamp(0., 255.) as u8;
            }
        }
        picture
    }

    /// The camera motion is the fit's over the reference distance at any
    /// distance; the compensable share only against the previous picture
    /// (a base-layer picture two back keeps its camera motion).
    #[test]
    fn camera_motion_survives_a_longer_reference_distance() {
        let mut chain = SourceChain::new(Analyzer::new(WIDTH, HEIGHT, nc_dsp::Dsp::new()).unwrap());
        let _ = chain.analyze(&panned(0.)).unwrap();
        let analysis = chain.analyze(&panned(8.)).unwrap().clone();
        let scene = analysis.scene();
        let camera = scene.camera_motion().expect("a motion fit");
        let displacement = f64::from(camera_displacement(camera, WIDTH));
        assert!(displacement > 4., "{camera:?}");

        let adjacent = cadence_motion_hint(scene, 1, WIDTH).expect("distance 1");
        assert_eq!(adjacent.camera_motion, displacement);
        assert_eq!(
            adjacent.compensable,
            scene.compensable_share().map(f64::from)
        );
        assert!(adjacent.compensable.is_some());

        let two_back = cadence_motion_hint(scene, 2, WIDTH).expect("distance 2");
        assert_eq!(
            two_back.camera_motion,
            f64::from(camera_displacement(camera, WIDTH) / 2.)
        );
        assert_eq!(two_back.compensable, None);
    }
}
