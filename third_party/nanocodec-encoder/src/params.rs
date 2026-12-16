//! Tunable heuristic parameters.
//!
//! The encoder's thresholds and multipliers interact, so tuning them one at a
//! time misses the joint optimum, and different speed/quality trade-offs want
//! different sets of values. Every such constant is therefore a named,
//! range-checked parameter:
//!
//! - each area declares a typed group with [`param_group!`] (its fields are
//!   plain `f32`s read once per encoder, so a lookup never sits in a hot
//!   loop);
//! - [`ParamOverrides`] holds the values a user (CLI, preset file, tuner)
//!   changed; everything else keeps its default, and the defaults are the
//!   values the encoder was tuned with by hand;
//! - [`engine_specs`] (plus a backend's own [`CodecBackend::PARAM_SPECS`],
//!   declared with the same exported macro)
//!   lists every parameter with its default, range and what it trades, for
//!   `nanocodec params` and the tuner (`eval/nceval/tune.py`).
//!
//! [`CodecBackend::PARAM_SPECS`]: crate::backend::CodecBackend::PARAM_SPECS

use std::collections::BTreeMap;
use std::fmt;

/// One tunable parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamSpec {
    /// Dotted name, `area.parameter`.
    pub name: &'static str,
    /// The hand-tuned value.
    pub default: f32,
    /// Smallest accepted value.
    pub min: f32,
    /// Largest accepted value.
    pub max: f32,
    /// What raising the value trades, in one line.
    pub doc: &'static str,
}

/// Values set away from their defaults, by parameter name.
#[derive(Debug, Clone, Default)]
pub struct ParamOverrides(BTreeMap<String, f32>);

impl PartialEq for ParamOverrides {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(&other.0)
                .all(|((a, x), (b, y))| a == b && x.to_bits() == y.to_bits())
    }
}

impl Eq for ParamOverrides {}

/// A parameter override that does not fit the registry.
#[derive(Debug, Clone)]
pub enum ParamError {
    /// No parameter has this name.
    Unknown(String),
    /// A non-base frame setting (`nonbase.<name>`, `frame_role.rs`) names a
    /// parameter that is not re-read per frame, or one that defines the
    /// base cadence itself.
    NotPerFrame(String),
    /// The value is outside the parameter's range.
    OutOfRange {
        /// Parameter name.
        name: String,
        /// Requested value.
        value: f32,
        /// Accepted range.
        min: f32,
        /// Accepted range.
        max: f32,
    },
}

impl fmt::Display for ParamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(name) => write!(f, "unknown parameter '{name}' (see `nanocodec params`)"),
            Self::NotPerFrame(name) => write!(
                f,
                "parameter '{name}' cannot take a per-role (non-base or key) frame value: it is not re-read per frame"
            ),
            Self::OutOfRange {
                name,
                value,
                min,
                max,
            } => write!(f, "parameter {name} = {value} outside {min}..={max}"),
        }
    }
}

impl PartialEq for ParamError {
    fn eq(&self, other: &Self) -> bool {
        // Compare values bit for bit, so the type can be `Eq` (configs are).
        self.to_string() == other.to_string()
    }
}

impl Eq for ParamError {}

impl std::error::Error for ParamError {}

impl ParamOverrides {
    /// Set `name` to `value` (checked against the registry later, by
    /// [`ParamOverrides::validate`]).
    pub fn set(&mut self, name: &str, value: f32) {
        self.0.insert(name.to_owned(), value);
    }

    /// Drop the override of `name`, if any: `name` takes its default again.
    pub fn remove(&mut self, name: &str) {
        self.0.remove(name);
    }

    /// Whether `name` has an explicit override in this map.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// The explicit override of `name`, if this map has one.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<f32> {
        self.0.get(name).copied()
    }

    /// These overrides with every input frame coded (`hold.enable` = 0):
    /// for tests that encode a repeated picture to exercise coding itself.
    #[must_use]
    pub fn coding_every_frame(mut self) -> Self {
        self.set("hold.enable", 0.);
        self
    }

    /// The value of `spec`: its override if set, else its default.
    #[must_use]
    pub fn value(&self, spec: &ParamSpec) -> f32 {
        self.0.get(spec.name).copied().unwrap_or(spec.default)
    }

    /// `base` settings with every override in `self` taking precedence: how a
    /// codec's own defaults for shared engine parameters
    /// ([`CodecBackend::DEFAULT_PARAMS`](crate::CodecBackend::DEFAULT_PARAMS))
    /// sit beneath the caller's presets and `--param` settings.
    #[must_use]
    pub fn layered_over(&self, base: &[(&str, f32)]) -> Self {
        let mut merged: BTreeMap<String, f32> = base
            .iter()
            .map(|&(name, value)| (name.to_owned(), value))
            .collect();
        merged.extend(self.0.iter().map(|(name, &value)| (name.clone(), value)));
        Self(merged)
    }

    /// The overrides whose names start with `prefix`, with the prefix
    /// removed, and the rest: how the non-base frame settings
    /// (`nonbase.<name>`) are separated from the ordinary ones.
    #[must_use]
    pub fn split_prefix(&self, prefix: &str) -> (Self, Self) {
        let (prefixed, rest): (BTreeMap<_, _>, BTreeMap<_, _>) = self
            .0
            .iter()
            .map(|(name, &value)| (name.clone(), value))
            .partition(|(name, _)| name.starts_with(prefix));
        let stripped = prefixed
            .into_iter()
            .map(|(name, value)| (name[prefix.len()..].to_owned(), value))
            .collect();
        (Self(stripped), Self(rest))
    }

    /// `self` with every override in `top` taking precedence.
    #[must_use]
    pub fn overlaid_with(&self, top: &Self) -> Self {
        let mut merged = self.0.clone();
        merged.extend(top.0.iter().map(|(name, &value)| (name.clone(), value)));
        Self(merged)
    }

    /// The names of the overridden parameters, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    /// Whether no parameter is overridden.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Every override must name a parameter in `specs` and lie in its range.
    ///
    /// # Errors
    /// The first override that does not.
    pub fn validate(&self, specs: &[&[ParamSpec]]) -> Result<(), ParamError> {
        for (name, &value) in &self.0 {
            let spec = specs
                .iter()
                .flat_map(|group| group.iter())
                .find(|s| s.name == name)
                .ok_or_else(|| ParamError::Unknown(name.clone()))?;
            if !(spec.min..=spec.max).contains(&value) {
                return Err(ParamError::OutOfRange {
                    name: name.clone(),
                    value,
                    min: spec.min,
                    max: spec.max,
                });
            }
        }
        Ok(())
    }
}

/// Declare a group of tunable parameters: a struct of `f32` fields, its
/// [`ParamSpec`]s (`SPECS`, named `prefix.field`) and a constructor that
/// reads overrides. Each field is `name: default, [min, max], "doc"`.
#[macro_export]
macro_rules! param_group {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident ($prefix:literal) {
            $( $(#[$fmeta:meta])* $field:ident : $default:expr, [$min:expr, $max:expr], $doc:literal ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq)]
        $vis struct $name {
            $( $(#[$fmeta])* #[doc = $doc] pub $field: f32, )*
        }

        impl $name {
            /// The group's parameters, in declaration order.
            pub const SPECS: &'static [$crate::params::ParamSpec] = &[
                $( $crate::params::ParamSpec {
                    name: concat!($prefix, ".", stringify!($field)),
                    default: $default,
                    min: $min,
                    max: $max,
                    doc: $doc,
                }, )*
            ];

            /// The group's values: overrides where set, defaults elsewhere.
            #[must_use]
            pub fn from_overrides(overrides: &$crate::params::ParamOverrides) -> Self {
                let mut specs = Self::SPECS.iter();
                Self {
                    $( $field: overrides.value(specs.next().expect("one spec per field")), )*
                }
            }

            /// These values with `overrides` on top: only the parameters it
            /// names change.
            #[must_use]
            pub fn with_overrides(self, overrides: &$crate::params::ParamOverrides) -> Self {
                let mut specs = Self::SPECS.iter();
                Self {
                    $( $field: overrides
                        .get(specs.next().expect("one spec per field").name)
                        .unwrap_or(self.$field), )*
                }
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::from_overrides(&$crate::params::ParamOverrides::default())
            }
        }
    };
}

// The groups, by area; each is declared with `param_group!` above (textual macro scope),
// so these come after it.
mod analysis;
mod coding_tools;
mod decision;
mod planner;
mod rate;

pub use analysis::{AnalysisParams, PersistParams, StillParams};
pub use coding_tools::{AdaptParams, ChromaParams, EffortParams, FilterParams, QuantParams};
pub use decision::DecisionParams;
pub use planner::PlannerParams;
pub use rate::RateParams;

param_group! {
    /// Per-layer fixed-QP ladder of hierarchical-P structures
    /// (`structure.rs`; only read when `temporal_layers` > 1 and rate
    /// control is off; rate control applies its own `cbr_*` ladder around
    /// its level). Expressed as quantizer-step
    /// ratios to the top layer's step so one setting serves every codec. T0
    /// keeps the configured quantizer and upper layers are coarser
    /// (`qp_cadence.rs::LayerLadder`). The starting point was SVT-AV1's
    /// layered CQP ladder (`docs/reference/svt-av1-m12-rtc.md` §6: TL0
    /// x0.40, TL1 x0.70 of the top layer); fixed QP and rate control are
    /// tuned separately since they prefer different T0 boosts.
    pub struct LayerParams ("layers") {
        // SVT's 0.40. Fixed-QP screens (adaptive 3 layers): 0.3 is worse in
        // all three codecs (4 TRAIN clips x 60 frames). 0.5 looked better
        // at 60 frames (H.264 -0.75% PSNR / -1.55% VMAF), but loses in
        // full-length single-key runs (H.264 meva + crowd_pp22_027: +0.88% /
        // +0.34%; crowd +2.9%): over long GOPs a finer T0 pays back. 0.6 is
        // worse still.
        base_step_ratio: 0.40, [0.1, 1.0],
            "fixed QP: T0 quantizer step as a fraction of the top layer's: lower codes the upper layers coarser relative to T0, spending fewer bits on frames nothing references",
        middle_step_ratio: 0.70, [0.1, 1.0],
            "fixed QP: T1 quantizer step as a fraction of the top layer's in 3-layer structures: lower spends more bits on the frames the top layer predicts from",
        // CBR, L1T3, single key, 240 frames, staged proxy-6 vs 0.40 (PSNR /
        // VMAF BD, worst-1% PSNR / VMAF): AV1 -2.2% / -1.7% (+0.1% / +0.6%),
        // H.264 -2.1% / -1.6% (-0.3% / +1.7%), HEVC -3.4% / -2.1% (-0.2% /
        // +0.3%). 0.30 gains more on the mean
        // (AV1 -3.5% / -2.3%) but costs worst-1% VMAF up to +5.5% (flicker).
        cbr_base_step_ratio: 0.35, [0.1, 1.0],
            "rate control: T0 step fraction of the top layer's around the controller's level in three-layer mini-GOPs (CBR prefers more T0 boost than fixed QP)",
        // Two-layer mini-GOPs (L1T2 streams and the L1T2 mini-GOPs of an
        // adaptive stream): forced L1T2, H.264 Veryfast, 4 clips x 2 rates
        // (2026-12-01): 0.5 beat 0.35 by +0.03 to +0.10 dB luma on every
        // clip at equal rate (`qp_cadence::LayerLadder`).
        cbr_base_step_ratio_two: 0.5, [0.1, 1.0],
            "rate control: T0 step fraction of the top layer's in two-layer mini-GOPs (L1T2, alone or inside an adaptive 3-layer stream)",
        cbr_middle_step_ratio: 0.70, [0.1, 1.0],
            "rate control: T1 step fraction of the top layer's in 3-layer structures",
        // The upper layers' entropy-context chain (`context_chain.rs`): off
        // until measured per preset; the encoder takes a new value at run time
        // (`Encoder::set_context_chain_period`).
        context_chain: 0.0, [0.0, 4096.0],
            "upper-layer entropy-context chain, in four-frame sections: top-layer pictures pass their adapted coding context to the next one (codecs that load a reference slot's context: AV1), restarting from the base layer every this many sections from the key, so a lost top-layer picture spoils at most the rest of its period (0 = off: every top-layer picture starts from its base-layer reference's context; 4096 is in effect until the next key)",
        // The QP cadence on the base layer of fixed structures
        // (`qp_cadence::LayerLadder::base_cadence`; docs/handoff/hierarchical-p.md
        // "Layered rate control fixes"). Forced L1T2 vs flat, H.264 CBR, 6 clips x
        // 2 rates: medium -0.4 -> -3.7 %, veryfast -0.35 -> -3.5 %, every clip
        // better. Adaptive structures (`layers.adaptive`) keep it off: their gates
        // keep the still scenes where it pays flat, and the local screens were
        // neutral (H.264 medium -0.23 [ub -0.02], veryfast +0.35 [+0.06, +0.64]).
        // Up to 2 (2026-12-09): the share is the biggest lever the
        // structure allocation sweep found (L1T2 on AV1 medium +9.5 -> +4.7
        // at 1); its optimum should not sit on a range limit. The offsets
        // scale linearly with it (`levels.rs` cycle solve).
        base_cadence: 1.0, [0.0, 2.0],
            "rate control, fixed temporal structures (`layers.adaptive` off): share of the flat QP cadence's offsets (`rate.cadence_*`, at the frame's distance from the key) the base layer (T0) takes on top of the ladder (0 = none): higher refines inherited content less often but finer, as flat streams do",
        // VAL-150 (staged, full gate) vs flat: H.264 -11.5% PSNR / -9.0%
        // VMAF, HEVC -6.9% / -10.9%, AV1 -5.3% / -2.2%
        // (docs/handoff/hierarchical-p.md); only read with --temporal-layers > 1.
        adaptive: 1.0, [0.0, 1.0],
            "1: the rate controller chooses each mini-GOP's pattern up to the layer count (switching at T0 frames; flat without rate control); 0 keeps the configured structure",
        // A parameter so that presets can turn layering on; the stream
        // setting (`EncoderConfig::temporal_layers`) applies only while this
        // is not set (`Encoder::new`). Front ends turn an explicit layer
        // count (`--temporal-layers`, the C API's field) into this and
        // `layers.adaptive = 0` (`requested_temporal_layers`).
        count: 1.0, [1.0, crate::structure::MAX_TEMPORAL_LAYERS as f32],
            "temporal layers when set (a preset, --temporal-layers N or --param): 1 flat, 2 L1T2, 3 L1T3; a --param setting wins over --temporal-layers",
        // Layer propagation (`block_terms/propagation.rs`, 2026-11-18; screened
        // in docs/handoff/block-aq.md "Layer propagation retry").
        propagation: 0.0, [0.0, 1.0],
            "layered streams (and flat ones with `layers.propagation_flat`): how far towards the top layer's quantizer a T0 block goes when the last period's frames carried none of it (the carried share the coded frames measured, one period late, `block_terms/propagation.rs`; 0 = off): higher codes unreferenced base blocks coarser",
        // Off: identical streams. The flat-stream form of the term
        // (temporal-lambda, 2026-11-21; docs/handoff/temporal-lambda.md).
        propagation_flat: 0.0, [0.0, 1.0],
            "layer propagation on flat streams too, under rate control (with `layers.propagation` above 0): the QP cadence's base frames take the T0 role and its base-to-leaf span the top layer's offset, over each cadence cycle; 0 = layered mini-GOPs only",
        propagation_memory: 0.5, [0.0, 0.95],
            "layer propagation: weight of the history in each base block's forecast carried share, per period: higher reacts slower (0.5 fitted, `reuse_calibration.py forecast`)",
        propagation_grid: 1.0, [0.0, 8.0],
            "layer propagation: QP-unit grid its pooled offsets are rounded to (0 = none): coarser makes neighbouring quantizer squares share a delta, cheaper to signal",
        propagation_prekey: 0.0, [0.0, 1.0],
            "layer propagation: 1 plans no offsets in the last `rate.prekey_quiet` seconds before a scheduled periodic key, so the inter level the key is planned from is the ladder's own (with them the key was planned finer: long-window key pulse +0.40 dB on AV1 Faster); 0 keeps them to the key",
        propagation_gate: 0.0, [0.0, 8.0],
            "layer propagation: forecast error (QP units, moving average of the offsets planned against those the measured propagation implies) at which the offsets fade to 0 (0 = no gate): lower falls back to the static ladder sooner on unpredictable content",
    }
}

param_group! {
    /// Deprecated compatibility inputs (2026-12-04): v0.12.0's scene-cut
    /// detector is retired (live camera content; it was off in every preset).
    /// The names still load, with any value in range, and change nothing:
    /// a cut is coded as an inter frame and a key comes only on schedule or
    /// on request. Nothing reads these fields.
    pub struct SceneParams ("scene") {
        detect: 0.0, [0.0, 1.0],
            "deprecated (v0.12.0 scene-cut detector, retired): accepted, no effect; cuts are coded as inter frames",
        cut_ratio: 1.8, [0.2, 8.0],
            "deprecated (v0.12.0 scene-cut detector, retired): accepted, no effect",
        history_ratio: 3.0, [1.0, 20.0],
            "deprecated (v0.12.0 scene-cut detector, retired): accepted, no effect",
        min_key_interval: 8.0, [1.0, 300.0],
            "deprecated (v0.12.0 scene-cut detector, retired): accepted, no effect",
    }
}

param_group! {
    /// Frame hold (`hold.rs`): an input frame that would not change the
    /// picture is not coded and takes no place in the stream.
    pub struct HoldParams ("hold") {
        enable: 1.0, [0.0, 1.0],
            "1 holds the last picture instead of coding a frame that repeats the picture shown, exactly or within `hold.near_*` (nothing is sent; rate control, layers, key period and analysis skip it); 0 codes every input frame",
        recur_frames: 8.0, [0.0, 64.0],
            "a repeat is held only if another repeat came at most this many input frames before it (a repeat source); an isolated repeat (a duplicated first frame, one stall) is coded: it costs a near-empty frame, while holding it shifts rate control (held-out AV1 `J_real` -0.6..-6.3% when coded); 0 holds no frame",
        refine_octaves: 1.0, [0.0, 8.0],
            "octaves the last coded frame's step may exceed the current inter level's for a hold: a coarser last frame (a starved key) is coded so the encoder can refine it",
        refine_after_cadence: 0.0, [0.0, 1.0],
            "wait until a still run exceeds both of the last two repeat runs before spending spare bits on it",
        refine_fullness: 0.5, [0.0, 1.0],
            "rate control: a repeat that would be held is coded as a refinement frame while the receiver's buffer is below this share of its capacity, until a refinement frame takes under a tenth of an inter budget (`hold.rs` \"Spare-budget refinement\"; 0 = off): higher spends more of a still scene's unspent budget on its quality",
        near_step_share: 0.125, [0.0, 1.0],
            "a near-repeat is held when no 8x8 luma block's half-level mean change from the picture shown, nor its full-resolution SAD growth against the reconstruction shown per sample, exceeds this share of the current inter level's sample step (`hold.rs` \"Near repeats\"; 0 = exact repeats only): higher holds more re-encoded camera repeats, and more small real changes",
        near_veto: 3.0, [0.0, 64.0],
            "the most an 8x8 luma block's half-level mean may change for a near-repeat to be held, however coarse the step (`hold.rs` \"Near repeats\"): a cursor, a clock digit or a changed row moves its blocks by more",
        near_chroma: 2.0, [0.0, 64.0],
            "the most an 8x8 chroma cell's SAD against the reconstruction shown may grow, per sample, over the picture shown's for a near-repeat to be held (`hold.rs` \"Position-sensitive check\"): a colour step or colour moving in a cell grows it by more",
        code_skip: 0.0, [0.0, 1.0],
            "1 codes a held frame as a repeat frame instead of sending nothing: an inter frame whose every block copies its reference (each codec's skip at the zero vector, no residual, in-loop filters off), so the decoder outputs one picture per input frame and rate control charges its bits (`hold.rs` \"Repeat frames\"; benchmark parity with encoders that code every frame); 0 sends nothing",
    }
}

param_group! {
    /// Intra refresh (`refresh.rs`) from the parameter registry, so presets
    /// and the evaluation harness can select it; `Encoder::set_intra_refresh`
    /// changes it at run time.
    pub struct RefreshParams ("refresh") {
        period: 0.0, [0.0, 600.0],
            "frames per intra-refresh sweep instead of periodic key frames (0 = off): higher spreads the refresh thinner but recovers from loss later",
    }
}

param_group! {
    /// Long-term reference with receiver feedback (`ltr.rs`); flat
    /// structures, codecs that support it.
    pub struct LtrParams ("ltr") {
        interval: 0.0, [0.0, 600.0],
            "frames between long-term reference marks (0 = off): lower keeps a more recent recovery point, at more marks awaiting acknowledgement",
    }
}

param_group! {
    /// The unified frame structure (`docs/handoff/unified-structure.md`): one
    /// plan gives each frame its tier, its references and whether it is
    /// kept. So far the plan covers the references (`second_reference.rs`,
    /// `TierPlan`).
    pub struct StructureParams ("structure") {
        // 1 for every codec and rung since 2026-12-09 (uniform settings, owner order; was 0
        // here with five codecs setting 1 in DEFAULT_PARAMS and their fast rungs pinning 0).
        // Codecs that cannot carry a second reference beside temporal layers
        // (`CodecBackend::SECOND_REFERENCE_WITH_LAYERS` false: HEVC, VVC, VP9, AV2) code
        // without it wherever their structure is layered, until that support lands.
        unified: 1.0, [0.0, 1.0],
            "1 lets the structure plan each frame's references from its tier: high-quality frames (key, cadence base) also predict from the high-quality frame before them, held in the long-term slot, where the cadence makes them clearly finer (`structure.secondary_min_depth`); works beside temporal layers where the codec allows; steps aside where `refs.second` asks for every frame",
        secondary_min_depth: 0.75, [0.0, 1.0],
            "with `structure.unified`: least cadence strength (0..1, how much finer the high-quality frames are coded) at which a high-quality frame carries the second reference: higher is faster, 0 gives it to every high-quality frame",
        // 1 since 2026-12-03 (uniform settings), every codec and rung since 2026-12-09.
        inherited_depth: 1.0, [0.0, 1.0],
            "rate control: 1 makes the QP cadence at least as strong as the measured inheritance loss allows (`inheritance.rs`), beside the static share: full while the frames between keep the high-quality frame's quality, less as they lose it; never at a fixed quantizer",
        depth_full_loss: 0.25, [0.0, 4.0],
            "with `structure.inherited_depth`: inheritance loss (luma dB per QP unit) up to which the cadence has full strength: higher keeps the full cadence on noisier scenes",
        depth_zero_loss: 0.75, [0.0, 4.0],
            "with `structure.inherited_depth`: inheritance loss at which the cadence strength reaches its floor (a quarter, so the loss stays measurable): lower removes the cadence from noisy scenes sooner",
        // The deep extension, AV1 medium's values on main (1.35, noise 0.375) for every codec
        // and rung since 2026-12-09: the uniform cadence is AV1 medium's (`rate.rs`).
        depth_max: 1.35, [1.0, 2.0],
            "with `structure.inherited_depth`: maximum cadence strength on fully inherited scenes (1.0 = no extension; 1.35 allows 1.35x cadence offsets on still, low-noise, long-GOP scenes)",
        depth_deep_loss: 0.10, [0.0, 0.5],
            "with `structure.depth_max > 1`: inheritance loss (luma dB per QP unit) at which the cadence strength reaches `structure.depth_max`",
        depth_deep_min_period: 150.0, [0.0, 600.0],
            "with `structure.depth_max > 1`: shortest key period (frames) at which the cadence strength may exceed 1.0",
        depth_deep_max_motion: 1.0, [0.0, 16.0],
            "with `structure.depth_max > 1`: camera displacement (luma samples per frame) at which the depth above 1.0 backs off to 0 (ramps down from half this value; 0 disables the motion gate)",
        depth_deep_max_noise: 0.375, [0.0, 16.0],
            "with `structure.depth_max > 1`: sensor noise sigma (of a half-level sample: half the luma sigma) at which the depth above 1.0 backs off to 0 (ramps down from half this value; 0 disables the noise gate)",
    }
}

param_group! {
    /// A second reference beside the structure's (`second_reference.rs`):
    /// the last high-quality frame, kept in the long-term slot.
    pub struct RefParams ("refs") {
        second: 0.0, [0.0, 2.0],
            "1 lets inter blocks also predict from the last high-quality frame (key or cadence base), held in the long-term slot, refused where the stream cannot carry it (temporal layers in some codecs, intra refresh, a long-term reference, spatial layers); 2 the same where it can, coding the stream without it elsewhere (presets): helps where that frame is coded finer than the previous one, at a second mode decision per block",
        second_refine_margin: 0.3, [0.0, 4.0],
            "cheap ranking: refine the second reference's best vector to sub-sample precision only when it costs within this fraction above the primary choice (0 refines only outright winners): higher is slower",
        second_full: 0.0, [0.0, 1.0],
            "1 runs the full mode decision (sub-sample refinement, intra trial) against the second reference; 0 ranks its zero, predicted and scaled-seed vectors only: 0 is faster",
        second_compound_margin: 0.15, [0.0, 4.0],
            "compound inter trial gate: try the equal-weight average of primary and secondary inter winners only when the worse single-reference cost is within this fraction of the better one (0 = off when neither ties; higher tries compound on more blocks). Acts only where the backend codes compound: AV1 (HEVC only in B slices, which no preset enables); inert for H.264, VVC, VP9 and AV2",
        second_hold: 0.0, [0.0, 10.0],
            "seconds a high-quality frame stays the second reference before the next one replaces it (0: every high-quality frame replaces it): a long-lived reference keeps the background a passing object has since covered, at the cost of older detail; the reference distance limit refreshes it sooner",
        second_hold_rearm: 0.0, [0.0, 1.0],
            "with `refs.second_hold`: 1 releases the held frame when a later high-quality frame is coded at least as well (luma error), so the next one replaces it: the hold follows a still scene's refinement instead of keeping a coarser key",
        second_hold_moving: 0.0, [0.0, 1.0],
            "with `refs.second_hold`: 1 releases the held frame while the camera moves (the running camera motion of `rate.fixed_qp_moving_key`'s test), so a pan refreshes the second reference with every high-quality frame",
        second_hold_min_share: 0.0, [0.0, 1.0],
            "with `refs.second_hold`: share of a frame's coded area predicted from the held reference below which the next high-quality frame replaces it before the hold ends (0: never early): a held frame the scene has moved away from (camera motion, lighting) is given up for a current one",
    }
}

param_group! {
    /// Adaptive coded resolution (`resolution.rs`): half size per dimension
    /// while rate control plans past the codec's largest quantizer and the
    /// measured error says the half size wins, for codecs with scaled
    /// references (AV1), switched without key frames.
    pub struct ResolutionParams ("resolution") {
        adaptive: 0.0, [0.0, 1.0],
            "1 codes at half size per dimension (no key frame; players still display the stream size) while rate control's level plans past the largest quantizer and the measured luma error says the half size shows a better picture, and back at full size when the rate allows or it no longer does; codecs with scaled references only (AV1)",
        down_step_ratio: 1.25, [1.0, 8.0],
            "switch down when the full-size level's planned step averages this multiple of the largest quantizer's step",
        up_step_ratio: 0.8, [0.25, 1.0],
            "switch up when the half-size level's step times `half_step_gain` averages below this multiple of the largest step",
        half_step_gain: 2.0, [1.0, 8.0],
            "ratio of the full-size to the half-size planned step at the same rate (moves the average at a switch, and maps half-size levels for switching up)",
        window_seconds: 1.0, [0.1, 10.0],
            "time constant of the moving average of the planned step",
        dwell_seconds: 2.0, [0.0, 30.0],
            "shortest time at one size before switching again",
        down_floor_ratio: 0.3, [0.0, 2.0],
            "switch down only when the half size's floor (the source halved and shown upscaled) averages at most this fraction of the full size's displayed luma error: lower switches on less content",
        up_floor_ratio: 0.4, [0.0, 2.0],
            "switch back up when the half size's floor averages at least this fraction of its own displayed luma error (the half size is no longer winning): higher keeps the half size longer",
    }
}

param_group! {
    /// Spatial scalability (`spatial.rs`): a scaled base layer (`spatial_id = 0`)
    /// plus up to two enhancement layers (`spatial_id = 1, 2`) in one stream,
    /// for codecs that support it (AV1 and VP9: up to 3 layers).
    pub struct SpatialParams ("spatial") {
        layers: 1.0, [1.0, 3.0],
            "number of spatial layers (1 = single layer; 2 = S0 + full-size S1; 3 = quarter S0 + half S1 + full-size S2 on AV1 and VP9)",
        base_scale: 0.5, [0.25, 1.0],
            "two-layer base spatial layer size relative to the stream dimensions (0.5 = 2:1; e.g. 0.6667 = 720p->480p via polyphase Lanczos-3)",
        s0_scale: 0.25, [0.0625, 1.0],
            "three-layer S0 spatial layer size relative to the stream dimensions (0.25 with `s1_scale=0.5` = cascaded 2:1 steps, 1280x720->640x360->320x180)",
        s1_scale: 0.5, [0.125, 1.0],
            "three-layer S1 spatial layer size relative to the stream dimensions (0.5 = 2:1 step from full-size S2, 1280x720->640x360)",
        base_rate_share: 0.35, [0.1, 0.8],
            "two-layer fraction of the total CBR target capped to the base spatial layer S0: higher strengthens the base operating point, lower leaves more bits for S1",
        s0_rate_share: 0.08, [0.05, 0.6],
            "three-layer fraction of the total CBR target capped to the lowest spatial layer S0 (180p); unspent inter bits flow upward to S1 and S2",
        s1_rate_share: 0.26, [0.1, 0.7],
            "three-layer fraction of the total CBR target capped to the middle spatial layer S1 (360p); unspent inter bits flow upward to S2",
        // K-SVC nominal rate shares (`spatial.inter_layer = 2`, 3-clip J_real
        // screen on static_otw_homes390, pan_jaad_0101, crowd_pp22_051):
        // - 2-layer `0.32` (vs `0.35` / `0.28`): 720p view +5.50% (+5.90% / +5.23%),
        //   360p view -13.44% (-13.32% / -12.11%), total vs simulcast -18.58%
        //   (-18.18% / -19.01%).
        // - 3-layer `(0.08, 0.24)` (vs `(0.08, 0.26)` / `(0.07, 0.22)`): 720p view
        //   +4.21% (+3.76% / +6.76%), 360p view -8.43% (-7.53% / -7.00%), 180p view
        //   -1.62% (-1.77% / +0.93%), total vs simulcast3 -11.59% (-10.50% / -11.55%).
        key_base_rate_share: 0.32, [0.1, 0.8],
            "two-layer K-SVC (`inter_layer = 2`) fraction of the total CBR target capped to S0: without P-frame inter-layer prediction S1 does not amortise S0 inter bits, so a slightly lower cap than full SVC balances the 360p and 720p views",
        key_s0_rate_share: 0.08, [0.05, 0.6],
            "three-layer K-SVC (`inter_layer = 2`) fraction of the total CBR target capped to S0 (180p); unspent static inter bits flow upward to S1 and S2",
        key_s1_rate_share: 0.24, [0.1, 0.7],
            "three-layer K-SVC (`inter_layer = 2`) fraction of the total CBR target capped to S1 (360p), which a 360p K-SVC viewer receives without S0 on non-key units",
        inter_layer: 1.0, [0.0, 2.0],
            "inter-layer prediction mode: 1 = full SVC (every TU, AV1 §7.11.3.3); 2 = KEY / K-SVC (key TUs only, single-layer temporal on P-frames); 0 = independent layers",
        // Speed lever (svc-fast, 2026-11-12): the proxy is a search aid only
        // (the backend predicts from the base picture by AV1 §7.11.3.3), and
        // the Lanczos-3 upscale was ~10% of an AV1 L2 Fast encode's instructions.
        // Speed lever (svc-fast, 2026-11-12): the Lanczos-3 base downscale was
        // ~14% of an AV1 L2 Fast encode's instructions; the 2x2 mean is the
        // analysis pyramid's SIMD kernel.
        base_box_downscale: 0.0, [0.0, 1.0],
            "1 makes the base layer's source with the 2x2 mean instead of Lanczos-3 (exact 2:1 base only): much cheaper, softer and more aliased base pictures",
        proxy_bilinear: 0.0, [0.0, 1.0],
            "1 builds the enhancement layer's search proxy of the upscaled base picture with a [1 3]/4 bilinear 2:1 upscale instead of Lanczos-3 (exact 2:1 base only): cheaper, slightly blurrier proxy for motion and mode search",
        enhancement_interval: 1.0, [1.0, 30.0],
            "code the enhancement spatial layer in every Nth temporal unit only (1 = every unit; 6 with a 30 fps base = a 5 fps enhancement): higher concentrates enhancement bits into fewer full-size frames",
        // Speed / quality heuristic of VP9 spatial SVC (VP9 L2 Medium, 2026-11-12;
        // on by default for VP9 only, through its DEFAULT_PARAMS): the
        // enhancement layer's inter frames predict from the upscaled base
        // picture, which already carries the low frequencies an intra block
        // would add, so the DC intra test is skipped and intra is gated by
        // at least the engine's default variance. Not separately screened:
        // VP9 SVC's measured results (docs/handoff/spatial-svc.md §7.5)
        // include it.
        enhancement_intra_gate: 0.0, [0.0, 1.0],
            "1 skips the DC intra test on enhancement-layer inter frames and gates their intra by at least the engine default variance: faster, fewer intra blocks where the upscaled base predicts well",
    }
}

param_group! {
    /// Informative stream content (`encoder_info.rs`): never changes the
    /// decoded pictures.
    pub struct StreamParams ("stream") {
        encoder_info: 1.0, [0.0, 1.0],
            "1 writes the encoder information message (name, release and settings: H.264/HEVC/VVC `user_data_unregistered` SEI, AV1/AV2 metadata OBU; VP9 has no syntax for it) with the sequence headers of every key frame; 0 writes none",
    }
}

param_group! {
    /// Test-only modes (`random_decisions.rs`); never set in real encodes.
    pub struct DebugParams ("debug") {
        random_decisions: 0.0, [0.0, 16_777_215.0],
            "nonzero: seed for random legal partition/mode/vector/block-QP choices (syntax-coverage stress test; compression is meaningless); 0 = normal decisions",
        recode_identity: 0.0, [0.0, 1.0],
            "1 codes every frame of a backend that supports re-coding twice, first at the other end of the quantizer range, keeping the second (the recode contract's test: the stream must be byte-identical to 0)",
        stop_identity: 0.0, [0.0, 1.0],
            "1 stops the first coding of every frame of a backend that supports re-coding halfway and codes it again at the same plan (the stopped coding's contract test: the stream must be byte-identical to 0)",
        replay_identity: 0.0, [0.0, 1.0],
            "1 codes every frame of a backend that supports re-coding twice, the second coding replaying the first's decisions at the same plan (`rate.recode_replay`'s test: the stream must be byte-identical to 0)",
    }
}

/// Every engine parameter group's specs.
#[must_use]
pub fn engine_specs() -> Vec<&'static [ParamSpec]> {
    vec![
        DecisionParams::SPECS,
        PlannerParams::SPECS,
        AnalysisParams::SPECS,
        StillParams::SPECS,
        RateParams::SPECS,
        PersistParams::SPECS,
        LayerParams::SPECS,
        SceneParams::SPECS,
        HoldParams::SPECS,
        RefreshParams::SPECS,
        LtrParams::SPECS,
        RefParams::SPECS,
        StructureParams::SPECS,
        QuantParams::SPECS,
        EffortParams::SPECS,
        FilterParams::SPECS,
        AdaptParams::SPECS,
        crate::work_gate::GateParams::SPECS,
        crate::psy_rd::PsyParams::SPECS,
        ChromaParams::SPECS,
        ResolutionParams::SPECS,
        SpatialParams::SPECS,
        StreamParams::SPECS,
        DebugParams::SPECS,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_in_range_and_names_unique() {
        let specs: Vec<&ParamSpec> = engine_specs().into_iter().flatten().collect();
        for s in &specs {
            assert!((s.min..=s.max).contains(&s.default), "{}", s.name);
        }
        let mut names: Vec<&str> = specs.iter().map(|s| s.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), specs.len());
    }

    #[test]
    fn overrides_apply_and_validate() {
        let mut o = ParamOverrides::default();
        o.set("planner.lambda_scale", 3.0);
        assert_eq!(PlannerParams::from_overrides(&o).lambda_scale, 3.0);
        assert!(o.validate(&engine_specs()).is_ok());
        o.set("planner.lambda_scale", 100.0);
        assert!(matches!(
            o.validate(&engine_specs()),
            Err(ParamError::OutOfRange { .. })
        ));
        let mut u = ParamOverrides::default();
        u.set("planner.nope", 1.0);
        assert!(matches!(
            u.validate(&engine_specs()),
            Err(ParamError::Unknown(_))
        ));
    }

    #[test]
    fn prefix_split_and_overlay() {
        let mut o = ParamOverrides::default();
        o.set("planner.lambda_scale", 3.0);
        o.set("nonbase.planner.lambda_scale", 4.0);
        o.set("nonbase.decision.lambda_scale", 1.5);
        let (nonbase, rest) = o.split_prefix("nonbase.");
        assert_eq!(rest.names().collect::<Vec<_>>(), ["planner.lambda_scale"]);
        assert_eq!(
            nonbase.names().collect::<Vec<_>>(),
            ["decision.lambda_scale", "planner.lambda_scale"]
        );
        let overlay = rest.overlaid_with(&nonbase);
        assert_eq!(PlannerParams::from_overrides(&overlay).lambda_scale, 4.0);
        assert_eq!(DecisionParams::from_overrides(&overlay).lambda_scale, 1.5);
        assert_eq!(PlannerParams::from_overrides(&rest).lambda_scale, 3.0);
    }
}
