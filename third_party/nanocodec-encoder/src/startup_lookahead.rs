//! One-frame start-up lookahead: the camera motion and the share of
//! unchanged blocks between the first two source frames, measured before the
//! first is coded, so a fixed-QP stream can offset its first key for a
//! moving camera (`moving_camera.rs`, `rate.fixed_qp_moving_key`).
//!
//! The caller hands the second frame over early ([`crate::Encoder::look_ahead`])
//! and still encodes it in turn. Only its 2x2-mean levels are kept
//! ([`StartupLookahead::hold`]); the first frame's own analysis supplies
//! the other side, so the cost is one frame of start-up latency in the
//! caller, one pass over the second frame's luma to build its levels and one
//! quarter-level search, once per stream.
//! `rate.startup_lookahead` 0 turns it off in every codec and rate mode: the
//! first frame is then coded as it arrives, as encoders without lookahead
//! do (benchmark parity).

use nc_analysis::Analyzer;
use nc_analysis::pyramid::Pyramid;
use nc_common::PlaneView;
use nc_dsp::Dsp;

use crate::config::EncoderConfig;
use crate::params::{AnalysisParams, RateParams};

/// The start-up lookahead's state: off (`rate.startup_lookahead` 0), or on,
/// with the levels of the second source frame once the caller has handed
/// it over.
#[derive(Debug)]
pub(crate) enum StartupLookahead {
    Off,
    On(Option<Box<Pyramid>>),
}

impl StartupLookahead {
    /// The lookahead `params` ask for, holding no frame yet.
    pub(crate) fn new(params: &RateParams) -> Self {
        if params.startup_lookahead >= 0.5 {
            Self::On(None)
        } else {
            Self::Off
        }
    }

    /// Whether the encoder may ask for the second frame at all.
    pub(crate) fn is_on(&self) -> bool {
        matches!(self, Self::On(_))
    }

    /// Keep the levels of `luma`, the second source frame's luma at the
    /// size the first frame will be analysed at, read in place: its 2x2-mean
    /// half level and the quarter level under it, all that is ever kept of
    /// the frame. Ignored when off, or where the picture is too small for
    /// the levels (no analysis runs on it either).
    pub(crate) fn hold(&mut self, dsp: &Dsp, luma: &PlaneView<'_>) {
        if let Self::On(held) = self {
            *held = Pyramid::new(luma.width(), luma.height())
                .ok()
                .map(|mut levels| {
                    levels.build_view(dsp, luma);
                    Box::new(levels)
                });
        }
    }

    /// Heap bytes of the levels held (0 once the first frame took them).
    pub(crate) fn allocated_bytes(&self) -> usize {
        match self {
            Self::On(Some(levels)) => levels.allocated_bytes(),
            Self::On(None) | Self::Off => 0,
        }
    }

    /// The second source frame's levels, if it was handed over and not yet
    /// taken.
    pub(crate) fn take(&mut self) -> Option<Pyramid> {
        match self {
            Self::Off => None,
            Self::On(held) => held.take().map(|levels| *levels),
        }
    }
}

/// Peak camera displacement (luma samples of the analysed size) and
/// stationary block fraction (`[0.0, 1.0]`) between the first frame, which
/// `analyzer` has just analysed, and the frame whose levels are `next`
/// (`Analyzer::startup_profile`: both measured on the two frames' levels).
/// `None` where they cannot be compared.
pub(crate) fn startup_scene_profile(
    config: &EncoderConfig,
    analyzer: &mut Analyzer,
    next: &mut Pyramid,
) -> Option<(f64, f32)> {
    let search = AnalysisParams::from_overrides(&config.params).search_config();
    let profile = analyzer.startup_profile(next, search)?;
    Some((f64::from(profile.peak_displacement), profile.static_share))
}
