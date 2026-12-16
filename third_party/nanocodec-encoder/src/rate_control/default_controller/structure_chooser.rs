//! How a default controller chooses the temporal structure
//! (`RateControl::plan_structure`): the learned structure choice
//! (`structure_model.rs`, reading `structure_features.rs`) at the encoder's
//! section boundaries, with the measurement force (`structure_force.rs`)
//! over it where one is set. One chooser serves the single-layer controller
//! and the spatial one (which reads its base layer's engine), so every
//! stream under rate control chooses its structure the same way.
//!
//! The boundary's answer and its allocation (cadence depth, base-layer
//! cadence share, flat leaf penalty) are decided together and hold until the next boundary: a
//! forced pattern (the span's or the rest's) with the force's allocation
//! where the boundary admitted it, else the configured one, never the
//! learned option's; a learned answer with its option's allocation, unless
//! an allocation-only span forces one.

use super::structure_features::{self, StructureFeatures};
use super::structure_force::StructureForce;
use super::structure_model::StructureModel;
use crate::params::RateParams;
use crate::rate_control::api::{FrameParams, StructureChoice, StructureOptions};
use crate::rate_control::{LevelEngine, RateControlError};

/// The structure choice of one default controller.
#[derive(Debug)]
pub(crate) struct StructureChooser {
    /// A forced structure choice (`rate.structure_force`, measurement).
    force: Option<StructureForce>,
    /// The cadence depth and the ladder's base cadence share as configured.
    configured: (f64, f64),
    /// The preset's exchange rate (`rate.compute_weight`), in force where the
    /// caller sets none (`RateControlConfig::compute_weight`).
    preset_weight: f32,
    /// The allocation the last boundary's answer carries.
    allocation: (f64, f64),
    /// Whether the allocation's depth was chosen (forced, or a learned
    /// option's) rather than configured (`LevelEngine::set_depth_scale`).
    depth_chosen: bool,
    /// The flat cadence's leaf penalty as configured, and the one the last
    /// boundary's answer carries (a forced span's or a learned option's).
    configured_leaf: f64,
    leaf: f64,
    model: StructureModel,
    features: Box<StructureFeatures>,
}

impl StructureChooser {
    /// The chooser `params` set up, for a controller whose engine is `rc`.
    ///
    /// # Errors
    ///
    /// A fold set (`rate.structure_model_fold`) the build's table does not
    /// hold: a held-out measurement must not silently score the shipped set.
    pub(crate) fn new(params: &RateParams, rc: &LevelEngine) -> Result<Self, RateControlError> {
        // Rounded: the parameters are small set indices and counts.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (set, allowed, dwell) = (
            params.structure_model_fold.round() as usize,
            params.structure_model_options.round() as u32,
            params.structure_model_dwell.round() as u64,
        );
        let model = StructureModel::new(set, allowed, dwell, params.compute_weight).ok_or(
            RateControlError("rate.structure_model_fold names a tree set this build does not hold"),
        )?;
        let configured = (rc.depth_scale, rc.base_cadence());
        Ok(Self {
            force: StructureForce::of(params),
            configured,
            preset_weight: params.compute_weight,
            allocation: configured,
            depth_chosen: false,
            configured_leaf: rc.leaf_penalty(),
            leaf: rc.leaf_penalty(),
            model,
            features: Box::new(StructureFeatures::new(params)),
        })
    }

    /// The caller's exchange rate (`RateControlConfig::compute_weight`;
    /// `None`: the preset's), from the next decision point on.
    pub(crate) fn set_compute_weight(&mut self, weight: Option<f64>) {
        #[expect(clippy::cast_possible_truncation, reason = "a small rate")]
        let k = weight.map_or(self.preset_weight, |w| w as f32);
        self.model.set_compute_weight(k);
    }

    /// Plan the picture about to be planned on `rc` at the allocation the last
    /// boundary's answer carries.
    pub(crate) fn apply_allocation(&self, rc: &mut LevelEngine) {
        rc.set_depth_scale(self.allocation.0, self.depth_chosen);
        rc.set_base_cadence(self.allocation.1);
        rc.set_leaf_penalty(self.leaf);
    }

    /// An input advanced by `interval` seconds (none known: zero); the one
    /// before it was `held` (none of its pictures was computed).
    pub(crate) fn input_advanced(&mut self, held: bool, interval: f64) {
        self.features.input_advanced(held, interval);
    }

    /// The picture `frame` is planned: `picture` on the clock the structure
    /// offers count in, `distance` its primary reference's distance on it.
    pub(crate) fn computed(
        &mut self,
        frame: &FrameParams<'_>,
        picture: u64,
        distance: Option<u64>,
    ) {
        self.features.computed(frame, picture, distance);
    }

    /// The picture planned last on `rc` is kept at `bits`.
    pub(crate) fn kept(&mut self, bits: u64, rc: &LevelEngine) {
        self.features
            .kept(bits, rc.stats().plan.predicted_bits, rc.learned_inputs());
    }

    /// The coded picture size changed without a key: a learned choice does
    /// not carry across it (the encoder's choice at the configured allocation
    /// holds until the next decision point); the inputs' averages carry, as
    /// the size model's do, being per sample.
    pub(crate) fn resized(&mut self) {
        self.model.reset();
        self.allocation = self.forced_allocation().unwrap_or(self.configured);
        self.depth_chosen = self.forced_depth();
        self.leaf = self.forced_leaf().unwrap_or(self.configured_leaf);
    }

    /// The force's allocation where the last boundary admitted its span.
    fn forced_allocation(&self) -> Option<(f64, f64)> {
        let (depth, share) = self.configured;
        self.force
            .and_then(|force| force.allocation())
            .map(|(d, s, _)| (d.unwrap_or(depth), s.unwrap_or(share)))
    }

    /// The leaf penalty the force's admitted span sets, if any.
    fn forced_leaf(&self) -> Option<f64> {
        self.force
            .and_then(|force| force.allocation())
            .and_then(|(_, _, leaf)| leaf)
    }

    /// Whether the force's admitted span sets the depth.
    fn forced_depth(&self) -> bool {
        self.force
            .and_then(|force| force.allocation())
            .is_some_and(|(depth, _, _)| depth.is_some())
    }

    /// The answer at the boundary `options` describes, with `rc` the engine
    /// whose budget the inputs read.
    pub(crate) fn plan(
        &mut self,
        options: &StructureOptions<'_>,
        rc: &LevelEngine,
    ) -> StructureChoice {
        // Read only where a decision is taken (the encoder's own section
        // boundaries): a flat stream offers a choice at every picture.
        let x = self
            .features
            .decision_point(options)
            .then(|| self.features.read(options, rc.last_budget / rc.pixels));
        let answer_learned = self.model.choose(options, x.as_ref());
        let forced = self.force.as_mut().map(|force| force.choose(options));
        let forced_allocation = self.forced_allocation();
        let forced_depth = self.forced_depth();
        let forced_pattern = matches!(forced, Some(StructureChoice::Pattern { .. }));
        let learned = self.model.allocation();
        // A negative depth is the engine's own (configured, with its inherited
        // depth on still scenes), not a chosen one.
        let learned_allocation = learned
            .map(|(depth, share, _)| (if depth < 0. { self.configured.0 } else { depth }, share));
        let learned_depth_chosen = learned.is_some_and(|(depth, _, _)| depth >= 0.);
        let learned_leaf = learned.and_then(|(_, _, leaf)| leaf);
        let (answer, allocation, depth_chosen) = match forced {
            Some(forced @ StructureChoice::Pattern { .. }) => (
                forced,
                forced_allocation.unwrap_or(self.configured),
                forced_depth,
            ),
            _ => (
                answer_learned,
                forced_allocation
                    .or(learned_allocation)
                    .unwrap_or(self.configured),
                if forced_allocation.is_some() {
                    forced_depth
                } else {
                    learned_depth_chosen
                },
            ),
        };
        self.allocation = allocation;
        self.depth_chosen = depth_chosen;
        // The leaf follows the allocation it belongs to: a forced span's,
        // else a learned option's, else the configured one.
        self.leaf = if forced_pattern || forced_allocation.is_some() {
            self.forced_leaf()
        } else {
            learned_leaf
        }
        .unwrap_or(self.configured_leaf);
        answer
    }

    /// The rate log's columns: the decision picture, the option chosen and
    /// the inputs read there.
    pub(crate) fn debug_state(&self, state: &mut Vec<(&'static str, f64)>) {
        let (picture, vector) = self
            .features
            .last()
            .unwrap_or((u64::MAX, [f32::NAN; structure_features::INPUTS]));
        #[expect(clippy::cast_precision_loss, reason = "a frame index")]
        state.push(("sf_picture", picture as f64));
        #[expect(clippy::cast_precision_loss, reason = "a small option index")]
        let choice = self.model.chosen_index().map_or(-1., |index| index as f64);
        state.push(("sf_choice", choice));
        state.extend(
            structure_features::NAMES
                .iter()
                .zip(vector)
                .map(|(&name, value)| (name, f64::from(value))),
        );
    }

    /// The allocation the last boundary's answer carries (tests).
    #[cfg(test)]
    pub(crate) fn allocation(&self) -> (f64, f64) {
        self.allocation
    }

    /// The configured allocation (tests).
    #[cfg(test)]
    pub(crate) fn configured(&self) -> (f64, f64) {
        self.configured
    }

    /// The learned option's allocation in force (tests).
    #[cfg(test)]
    pub(crate) fn model_allocation(&self) -> Option<(f64, f64, Option<f64>)> {
        self.model.allocation()
    }
}
