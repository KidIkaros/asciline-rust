//! The caller's quantizer limits as a plugged rate controller sees them
//! (`plugged_rate.rs`), and what each means:
//! - the quality ceiling `rate.max_quality_qp` (`quality_cap.rs`): the
//!   finest quantizer any picture may use, the first whose step reaches the
//!   ceiling's (`LevelEngine::quality_floor`), folded into the lower
//!   bound the encoder clamps every step to;
//! - `--max-qp-step` (`RateControlConfig::max_step`): the most the inter
//!   level may move from one inter picture to the next, in native units,
//!   sent as octaves of step (`RateConfig::max_step_change`). Only the
//!   controller knows which step is its level and which are its boosts, so
//!   it, not the encoder, applies it.

use super::Encoder;
use crate::backend::CodecBackend;
use crate::encoder_info::preset_speed;
use crate::layer::LayerPosition;
use crate::rate_control::api::{CadencePlace, ControllerTuning, PictureRole};
use crate::rate_control::max_step::SpanBasis;
use crate::rate_control::{RateControlConfig, quantizer_for_step};

impl<B: CodecBackend> Encoder<B> {
    /// Inter picture `index` at `position`'s place in the cadence in force
    /// (the encoder's own, or the controller's chosen period,
    /// `plugged_structure.rs`; `FrameParams::cadence`): its role is
    /// `is_high_quality`, the one the encoder's tools read.
    pub(super) fn plugged_cadence(
        &self,
        index: u64,
        position: LayerPosition,
    ) -> Option<CadencePlace> {
        let (place, length) = if position.layers > 1 {
            (u64::from(position.position), u64::from(position.period))
        } else if let Some(chosen) = self.chosen_cadence_place(index) {
            // A chosen period of 1 boosts nothing: no cadence.
            Some(chosen).filter(|&(_, period)| period > 1)?
        } else {
            let distance = index.saturating_sub(self.layer.cadence_origin);
            self.layer.cadence.place(distance)?
        };
        Some(CadencePlace {
            flat_offsets: None,
            role: if self.is_high_quality(index, position) {
                PictureRole::Base
            } else {
                PictureRole::Ordinary
            },
            position: u32::try_from(place).unwrap_or(u32::MAX),
            length: u32::try_from(length).unwrap_or(u32::MAX),
        })
    }

    /// The stream facts a controller `rate.controller` selects is built
    /// with (single-layer: a plugged controller refuses spatial layers).
    pub(super) fn controller_tuning(&self) -> ControllerTuning {
        ControllerTuning {
            codec: self.config.codec,
            pixels: self.layer.width * self.layer.height,
            speed: preset_speed(self.config.codec, 1, &self.config.params),
        }
    }

    /// The finest quantizer the quality ceiling allows, within `bounds`
    /// (the codec's or the caller's: a caller's maximum wins).
    pub(super) fn plugged_quality_floor(&self, bounds: (u32, u32)) -> u32 {
        let floor = self.quality_ceiling_step;
        if floor > 0. {
            quantizer_for_step(&self.rate_steps, bounds, floor)
        } else {
            bounds.0
        }
    }

    /// The caller's `--max-qp-step` in octaves of step, measured across that
    /// many native quantizers centred on the stream's seed quantizer (exact
    /// for H.264/HEVC's 6 QP per octave; the AV1/VP9 qindex table's octaves
    /// per index vary with the index). `None` when the caller set none: the
    /// controller's own tuning decides (a per-codec default, if any).
    pub(super) fn plugged_max_step_change(&self, config: &RateControlConfig) -> Option<f64> {
        Some(self.max_step_basis().octaves(config.max_step?))
    }

    /// What `--max-qp-step` is measured on (`rate_control/max_step.rs`).
    pub(super) fn max_step_basis(&self) -> SpanBasis<'_> {
        SpanBasis {
            steps: &self.rate_steps,
            bounds: self.quantizer_bounds(),
            seed: self.config.quantizer,
        }
    }
}
