//! The decision-time inputs of the learned structure choice
//! (`structure_chooser.rs`, docs/handoff/structure-model.md): what the
//! default controller holds when `plan_structure` asks, from earlier
//! pictures only. Each is a running average over kept pictures, `NaN` until
//! first observed.
//!
//! All come from statistics the controller already computes, read once:
//! the learned size model's planned inputs (step-normalised prediction error
//! by reference distance: distances 2 and 4 are measured wherever a layered
//! base picture predicts across them, at no cost), the encoder's structure
//! facts, the controller's own forecast misses and the analysis' running
//! sensor-noise sigma to normalise the error by, and the preset's
//! layering-cost facts (its cadence boosts, leaf penalty and depth, the
//! stream's layers), the share of recent inputs frame hold held and the
//! running input interval (ln seconds: how far back in time a reference two or
//! four pictures away lies, 67 ms at 30 fps but 133 ms at 15), and the
//! preset's codec (one-hot) and rung on the shared speed ladder
//! (`rate.preset_codec`, `rate.preset_speed`: one table learns where an
//! option pays, owner 2026-12-09). Excluded
//! (layer-decision-model.md "Feature study"): the noisy-still test's moving
//! share, measured only while flat, so it reveals the running structure.
//! Measured and dropped (docs/handoff/structure-model.md "Inputs"): the kept
//! leaves' small-vector, copy and secondary shares and the size model's
//! per-option cycle solves added nothing held out and cost about 2 % of
//! H.264 veryfast's instructions.

use super::structure_model::is_decision_point;
use crate::rate_control::api::{
    FrameKind, FrameParams, Restart, StructureOptions, TemporalPattern,
};
use crate::rate_control::size_model::PlannedInputs;

/// Weight of the newest picture in every running average (about an
/// eight-picture window: two decision sections).
const WEIGHT: f32 = 0.125;
/// Weight of the fast running average the error trend compares with.
const FAST_WEIGHT: f32 = 0.5;
/// Pictures of one decision section and of the cadence cycle.
const SECTION: u64 = 4;
const CYCLE: u64 = 8;
/// Frames to the next key past which the horizon reads as unbounded.
const KEY_HORIZON: f32 = 600.;

/// The inputs' names, in vector order: the rate log's controller-state keys
/// and the trained model's input order.
pub(super) const NAMES: [&str; INPUTS] = [
    "sf_budget_bpp",
    "sf_since_key",
    "sf_cycle_phase",
    "sf_to_key",
    "sf_current",
    "sf_held",
    "sf_switch_rate",
    "sf_camera_motion",
    "sf_compensable",
    "sf_static_share",
    "sf_still_share",
    "sf_repeat_share",
    "sf_camera_jitter",
    "sf_inheritance_loss",
    "sf_err_d1",
    "sf_err_d2",
    "sf_err_d4",
    "sf_zero_d1",
    "sf_zero_d2",
    "sf_zero_d4",
    "sf_err_trend",
    "sf_err_noise",
    "sf_noise_step",
    "sf_growth_d2",
    "sf_growth_d4",
    "sf_source_change",
    "sf_intra_variance",
    "sf_near_zero",
    "sf_forecast_miss",
    "sf_cadence_boost",
    "sf_startup_boost",
    "sf_leaf_penalty",
    "sf_depth",
    "sf_stream_layers",
    "sf_held_inputs",
    "sf_ln_interval",
    "sf_speed",
    "sf_codec_h264",
    "sf_codec_hevc",
    "sf_codec_av1",
    "sf_codec_vp9",
    "sf_codec_av2",
    "sf_codec_vvc",
];
pub(super) const INPUTS: usize = 43;
/// Codecs of the one-hot `sf_codec_*` inputs, in `rate.preset_codec` order.
const CODECS: usize = 6;

/// `rate.preset_codec` as a one-hot over [`CODECS`], every entry `NaN` when
/// it names none (-1: not from a preset).
fn codec_one_hot(codec: f32) -> [f32; CODECS] {
    let mut out = [0.; CODECS];
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a small non-negative index, checked below"
    )]
    match (codec >= 0.)
        .then_some(codec as usize)
        .filter(|&i| i < CODECS)
    {
        Some(index) => out[index] = 1.,
        None => out = [f32::NAN; CODECS],
    }
    out
}

/// A running average, `None` until its first observation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Average(Option<f32>);

impl Average {
    fn add(&mut self, value: f32, weight: f32) {
        self.0 = Some(self.0.map_or(value, |old| old + weight * (value - old)));
    }

    fn value(self) -> f32 {
        self.0.unwrap_or(f32::NAN)
    }
}

/// Reference distances the error averages are kept for (1, 2, 4).
fn distance_bucket(distance: u64) -> Option<usize> {
    match distance {
        1 => Some(0),
        2 => Some(1),
        3 | 4 => Some(2),
        _ => None,
    }
}

/// The picture computed and not yet kept.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pending {
    distance: Option<u64>,
    key: bool,
    /// ln of the luma noise sigma (`Complexity::noise_sigma`, doubled from
    /// its half-level sample's).
    ln_noise: Option<f32>,
}

/// The running inputs and the vector last read.
/// The preset's layering-cost facts: what one option costs on this codec
/// and preset (QP units of the flat cadence's base boosts and leaf penalty,
/// and the configured depth), so that one table serves presets whose
/// response to an allocation differs, without a codec id.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PresetFacts {
    cadence_boost: f32,
    startup_boost: f32,
    leaf_penalty: f32,
    depth: f32,
    /// The ladder rung (`NaN`: not from a preset) and the codec's one-hot
    /// (all `NaN`: not from a preset).
    speed: f32,
    codec: [f32; CODECS],
}

#[derive(Clone, Debug, Default)]
pub(super) struct StructureFeatures {
    preset: PresetFacts,
    /// The cadence distance of the last decision point since the last key
    /// or long-term recovery ([`is_decision_point`]).
    last_decision: Option<u64>,
    /// Whether the decision point last counted opened a new section (not the
    /// same one offered again).
    new_section: bool,
    pending: Option<Pending>,
    last_key: u64,
    /// ln per-sample motion-compensated and zero-vector SAD over the
    /// reference's ln step, by reference distance bucket.
    error: [Average; 3],
    zero: [Average; 3],
    error_fast: Average,
    /// Distance-1 ln error over ln noise sigma, and ln noise over ln step.
    error_noise: Average,
    noise_step: Average,
    source_change: Average,
    intra_variance: Average,
    near_zero: Average,
    forecast_miss: Average,
    /// Share of recent inputs frame hold held: coded as a copy of the picture
    /// before (`FrameParams::repeat`) or not coded at all. What hold does
    /// under the running structure, beside the repeats the analysis detects.
    held_inputs: Average,
    /// ln seconds between inputs, as the controller is advanced (an untimed
    /// input at the nominal interval).
    ln_interval: Average,
    /// The committed pattern last offered, and the picture it began at.
    current: Option<(TemporalPattern, u64)>,
    switch_rate: Average,
    /// The vector of the decision point last asked, and its picture.
    last: Option<(u64, [f32; INPUTS])>,
}

impl StructureFeatures {
    /// The inputs of a stream configured by `params`.
    pub(super) fn new(params: &crate::params::RateParams) -> Self {
        let startup = params.cadence_startup_base_boost;
        Self {
            preset: PresetFacts {
                cadence_boost: params.cadence_base_boost,
                // 0 there means "the ordinary boost" (`rate.cadence_startup_base_boost`).
                startup_boost: if startup > 0. {
                    startup
                } else {
                    params.cadence_base_boost
                },
                leaf_penalty: params.cadence_leaf_penalty,
                depth: params.cadence_depth_scale,
                speed: if params.preset_speed < 0. {
                    f32::NAN
                } else {
                    params.preset_speed
                },
                codec: codec_one_hot(params.preset_codec),
            },
            ..Self::default()
        }
    }

    /// An input advanced by `interval` seconds (none known: zero); the one
    /// before it was `held` (no picture of it was computed).
    pub(super) fn input_advanced(&mut self, held: bool, interval: f64) {
        if held {
            self.held_inputs.add(1., WEIGHT);
        }
        if interval > 0. {
            #[expect(clippy::cast_possible_truncation, reason = "an input's ln seconds")]
            self.ln_interval.add(interval.ln() as f32, WEIGHT);
        }
    }

    /// The picture `frame` is planned. A coded repeat counts only as a held
    /// input: it is not planned (`Layer::compute`), so the size model's
    /// prediction and inputs it is kept against are the picture before's.
    /// `picture` is the picture's number on the clock the structure offers
    /// count in (`StructureOptions::picture`: a single-layer stream's
    /// picture ids, a spatial stream's base-layer pictures), `distance` the
    /// pictures on that clock back to its primary reference.
    pub(super) fn computed(
        &mut self,
        frame: &FrameParams<'_>,
        picture: u64,
        distance: Option<u64>,
    ) {
        let key = frame.kind == FrameKind::Key;
        self.held_inputs
            .add(f32::from(u8::from(frame.repeat)), WEIGHT);
        if key {
            self.last_key = picture;
        }
        if frame.repeat {
            self.pending = None;
            return;
        }
        self.pending = Some(Pending {
            distance,
            key,
            ln_noise: frame
                .complexity
                .noise_sigma()
                .filter(|&sigma| sigma > 0.)
                .map(|sigma| (2. * sigma).ln()),
        });
    }

    /// The picture planned last is kept at `bits` against the plan's
    /// `predicted` bits, with the size model's inputs `inputs`.
    pub(super) fn kept(&mut self, bits: u64, predicted: f64, inputs: PlannedInputs) {
        let Some(pending) = self.pending.take().filter(|p| !p.key) else {
            return;
        };
        if predicted > 0. && bits > 0 {
            self.forecast_miss
                .add((bits as f64 / predicted).ln() as f32, WEIGHT);
        }
        self.observe_inputs(&inputs, pending.distance.and_then(distance_bucket));
        if let Some(noise) = pending.ln_noise {
            if let (Some(1), Some(error)) = (pending.distance, inputs.ln_mc_sad) {
                self.error_noise.add(error - noise, WEIGHT);
            }
            if let Some(step) = inputs.ln_reference_step {
                self.noise_step.add(noise - step, WEIGHT);
            }
        }
    }

    fn observe_inputs(&mut self, inputs: &PlannedInputs, bucket: Option<usize>) {
        if let (Some(bucket), Some(step)) = (bucket, inputs.ln_reference_step) {
            if let Some(error) = inputs.ln_mc_sad {
                self.error[bucket].add(error - step, WEIGHT);
                if bucket == 0 {
                    self.error_fast.add(error - step, FAST_WEIGHT);
                }
            }
            if let Some(zero) = inputs.ln_zero_sad {
                self.zero[bucket].add(zero - step, WEIGHT);
            }
        }
        if let Some(change) = inputs.ln_source_change {
            self.source_change.add(change, WEIGHT);
        }
        self.intra_variance.add(inputs.ln_intra_variance, WEIGHT);
        if let Some(share) = inputs.near_zero_share {
            self.near_zero.add(share, WEIGHT);
        }
    }

    /// Whether the boundary `options` describes is a decision point
    /// ([`is_decision_point`]), counting it as the last one where it is.
    pub(super) fn decision_point(&mut self, options: &StructureOptions<'_>) -> bool {
        if options.restart != Restart::Continue {
            self.last_decision = None;
            return false;
        }
        let at = is_decision_point(options, self.last_decision);
        if at {
            self.new_section = self.last_decision != Some(options.cadence_distance);
            self.last_decision = Some(options.cadence_distance);
        }
        at
    }

    /// The vector at the decision point `options` describes, with
    /// `budget_bpp` the last picture's budget per luma sample. The same
    /// section offered again counts no switch.
    pub(super) fn read(
        &mut self,
        options: &StructureOptions<'_>,
        budget_bpp: f64,
    ) -> [f32; INPUTS] {
        let picture = options.picture;
        match self.current {
            Some((pattern, _)) if pattern == options.current => {}
            previous => {
                if previous.is_some() && self.new_section {
                    self.switch_rate.add(1., WEIGHT);
                }
                self.current = Some((options.current, picture));
            }
        }
        let since_key = picture.saturating_sub(self.last_key);
        let held = self
            .current
            .map_or(0, |(_, from)| picture.saturating_sub(from) / SECTION);
        let facts = &options.facts;
        let fact = |value: Option<f32>| value.unwrap_or(f32::NAN);
        let growth = |bucket: usize| self.error[bucket].value() - self.error[0].value();
        #[expect(clippy::cast_precision_loss, reason = "small frame counts")]
        let vector = [
            budget_bpp.max(f64::MIN_POSITIVE).ln() as f32,
            (since_key as f32).ln_1p(),
            // The encoder's place on its cadence cycle, not the key's: a
            // coded repeat on a base place shifts it.
            ((options.cadence_distance % CYCLE) / SECTION) as f32,
            options
                .frames_to_next_key
                .map_or(1., |frames| (frames as f32 / KEY_HORIZON).min(1.)),
            f32::from(options.current.layers()),
            (held as f32).ln_1p(),
            self.switch_rate.value(),
            fact(facts.camera_motion),
            fact(facts.compensable_share),
            fact(facts.static_share),
            fact(facts.still_share),
            fact(facts.repeat_share),
            fact(facts.camera_jitter),
            fact(facts.inheritance_loss),
            self.error[0].value(),
            self.error[1].value(),
            self.error[2].value(),
            self.zero[0].value(),
            self.zero[1].value(),
            self.zero[2].value(),
            self.error_fast.value() - self.error[0].value(),
            self.error_noise.value(),
            self.noise_step.value(),
            growth(1),
            growth(2),
            self.source_change.value(),
            self.intra_variance.value(),
            self.near_zero.value(),
            self.forecast_miss.value(),
            self.preset.cadence_boost,
            self.preset.startup_boost,
            self.preset.leaf_penalty,
            self.preset.depth,
            f32::from(options.stream_layers),
            self.held_inputs.value(),
            self.ln_interval.value(),
            self.preset.speed,
            self.preset.codec[0],
            self.preset.codec[1],
            self.preset.codec[2],
            self.preset.codec[3],
            self.preset.codec[4],
            self.preset.codec[5],
        ];
        // Switches decay per section, as they count.
        if self.new_section {
            self.switch_rate.add(0., WEIGHT);
        }
        self.last = Some((picture, vector));
        vector
    }

    /// The vector last read, and the picture it was read for: the rate
    /// log's columns.
    pub(super) fn last(&self) -> Option<(u64, [f32; INPUTS])> {
        self.last
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PictureIds;
    use crate::params::RateParams;

    fn inter(picture: u64, repeat: bool) -> FrameParams<'static> {
        FrameParams {
            kind: FrameKind::Inter,
            repeat,
            ids: PictureIds {
                picture,
                primary: Some(picture - 1),
                secondary: None,
            },
            ..FrameParams::default()
        }
    }

    const INPUTS_SEEN: PlannedInputs = PlannedInputs {
        ln_mc_sad: Some(1.),
        ln_zero_sad: Some(2.),
        ln_source_change: Some(0.5),
        ln_intra_variance: 3.,
        ln_reference_step: Some(0.),
        near_zero_share: Some(0.25),
    };

    #[test]
    fn a_coded_repeat_counts_as_held_and_observes_nothing() {
        let mut features = StructureFeatures::new(&RateParams::from_overrides(
            &crate::ParamOverrides::default(),
        ));
        features.computed(&inter(1, false), 1, Some(1));
        features.kept(4_000, 2_000., INPUTS_SEEN);
        let (miss, error) = (features.forecast_miss, features.error[0]);
        // The repeat is kept against the picture before's plan and inputs.
        features.computed(&inter(2, true), 2, Some(1));
        features.kept(112, 2_000., INPUTS_SEEN);
        assert_eq!(features.forecast_miss, miss);
        assert_eq!(features.error[0], error);
        assert!(features.held_inputs.value() > 0.);
    }
}
