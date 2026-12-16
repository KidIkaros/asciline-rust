//! Quality ceiling of rate control: the finest quantizer step any frame
//! may use.
//!
//! The target bitrate is a ceiling, not a rate to hit (owner decision, 2026-11-08:
//! "a max quality is appropriate, we don't want to waste bits encoding
//! noise"). This absolute floor stops spending:
//! `rate.max_quality_qp` (the H.264 QP of the same pixel-domain step, so one
//! setting serves every codec). Frames it holds underspend; `LevelEngine`
//! forgives that underspend beyond one buffer so it is never banked for a
//! later burst.

use crate::params::RateParams;
use crate::qp_cadence::step_ratio;

/// H.264 quantizer step at QP 0 (H.264 §8.5.12.1: Qstep doubles every 6
/// QP from 0.625); HEVC uses the same scale.
const H264_STEP_AT_QP0: f64 = 0.625;
/// `rate.max_quality_qp` value that disables the floor.
const DISABLED: f64 = 0.;

/// The quality ceiling of rate control: the absolute floor
/// (`rate.max_quality_qp`), which every frame keeps.
#[derive(Debug, Clone)]
pub(crate) struct QualityFloor {
    /// [`max_quality_step`], in rate-control step units; 0 when off.
    absolute: f64,
}

impl QualityFloor {
    /// `sample_step_scale`: the codec's `RateModel::sample_step_scale`,
    /// the sample-domain step of one rate-control step unit.
    pub(crate) fn new(params: &RateParams, sample_step_scale: f64) -> Self {
        Self {
            absolute: max_quality_step(params, sample_step_scale),
        }
    }

    /// Finest step any frame may use, in rate-control step units (0: no
    /// floor).
    pub(crate) fn step(&self) -> f64 {
        self.absolute
    }
}

/// Finest step any frame may use (`rate.max_quality_qp`), in the
/// backend's rate-control step units (`sample_step_scale` samples each);
/// 0 when off.
pub(crate) fn max_quality_step(params: &RateParams, sample_step_scale: f64) -> f64 {
    let qp = f64::from(params.max_quality_qp);
    if qp > DISABLED {
        H264_STEP_AT_QP0 * step_ratio(qp) / sample_step_scale
    } else {
        0.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::RateModel;

    const H26X: f64 = RateModel::QP.sample_step_scale;
    const AC_LOOKUP: f64 = RateModel::AC_LOOKUP_QINDEX.sample_step_scale;

    fn step(qp: f32, sample_step_scale: f64) -> f64 {
        let mut params = crate::ParamOverrides::default();
        params.set("rate.max_quality_qp", qp);
        max_quality_step(&RateParams::from_overrides(&params), sample_step_scale)
    }

    #[test]
    fn absolute_floor_is_the_h264_step_in_every_codec() {
        // H.264 QP 24: 2^(24/6) = 16 rate-control units, a 10-sample step;
        // 80 units of an eighth of a sample in AV1, VP9 and AV2 (whose
        // models share the AC lookup's scale; AV2 once used 1 and set the
        // ceiling 8x too fine).
        assert!((step(24., H26X) - 16.).abs() < 1e-9);
        assert!((step(24., AC_LOOKUP) - 80.).abs() < 1e-9);
        assert_eq!(step(0., H26X), 0.);
    }
}
