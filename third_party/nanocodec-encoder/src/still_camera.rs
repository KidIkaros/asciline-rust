//! The still-camera noise handling: one named setting (CLI `--still-camera`,
//! C `nc_encoder_config.still_camera`, nc-web `BrowserEncoder` `still_camera`)
//! for a camera that stands still and sees sensor noise. It turns on, over
//! the preset:
//!
//! - the noise skip (`decision.noise_skip`, `noise_skip.rs`) with chroma held
//!   to twice the luma noise (`decision.noise_skip_chroma_ratio`): still blocks
//!   whose change is the camera's noise are skipped instead of coded;
//! - the skip-aware budget (`rate.skip_budget`, `skip_budget.rs`, strength by
//!   bits per pixel): frames the noise skip mostly skipped get a smaller budget
//!   and the unspent part is forgiven, so a still noisy scene lowers the bitrate;
//! - the noise split (`planner.noise_split`, `partition_plan.rs`): large still
//!   leaves that fail the noise test split so their quiet quarters can skip.
//!   Measured on AV1 only; every codec takes it since 2026-12-09 (uniform
//!   settings, owner order: one setting, no per-codec switch in shared code).
//!
//! Evidence: docs/analysis/static-noise-2026-11-14.md §§7-9. It is off in every
//! preset: on benchmark content the tuner's screens found it roughly neutral,
//! at +1.4-2.6% CPU. Known risk: on AV1 the pair can run a long still stream
//! slightly over target (chirla cam 7, 600 frames: 1.048 of target against the
//! Default's 1.032); periodic-key planning is being reworked to address it.
//!
//! This module is the one place that lists the parameters; every front end
//! asks it.

use crate::params::ParamOverrides;

/// The parameters of the setting, and their values (every codec).
const SETTINGS: &[(&str, f32)] = &[
    ("decision.noise_skip", 4.0),
    ("decision.noise_skip_chroma_ratio", 2.0),
    ("rate.skip_budget", 1.0),
    ("planner.noise_split", 1.0),
];

/// The still-camera setting's parameters, to lay over a preset (explicit
/// parameter overrides then still win).
#[must_use]
pub fn still_camera_params() -> ParamOverrides {
    let mut params = ParamOverrides::default();
    for &(name, value) in SETTINGS {
        params.set(name, value);
    }
    params
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::engine_specs;

    #[test]
    fn every_parameter_is_registered_and_in_range() {
        still_camera_params().validate(&engine_specs()).unwrap();
    }

    #[test]
    fn every_codec_takes_the_noise_split() {
        let params = still_camera_params();
        assert_eq!(params.get("planner.noise_split"), Some(1.0));
        assert_eq!(params.get("rate.skip_budget"), Some(1.0));
    }
}
