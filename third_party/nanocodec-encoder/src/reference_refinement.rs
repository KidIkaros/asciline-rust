//! The frame-level coding tools of a picture that refines a reference later
//! pictures build on: the first key's refinement frame of the legacy
//! controller (`rate.first_key_refine_frame`), or a picture a plugged
//! controller codes for `CodingIntent::RefineReference`
//! (`rate_control/api.rs`). One set of settings for both, so the two code
//! such a picture alike (`encoder/frame_tools.rs` applies them).

use crate::params::RateParams;

/// The tools a reference-refining picture is coded with
/// (`rate.first_key_refine_inter_8x8`, `_rd_split`, `_lambda_scale`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RefineTools {
    /// Inter partitions down to 8x8 (the planner's `inter_min_log2` 3).
    pub inter_8x8: bool,
    /// Rate-distortion partition search (the planner's `rd_split`).
    pub rd_split: bool,
    /// Multiplier on the decision and planner lambdas; 0 keeps them.
    pub lambda_scale: f64,
}

impl RefineTools {
    /// The configured tools, or `None` when every one is off (a refining
    /// picture is then coded as any other).
    pub(crate) fn of(params: &RateParams) -> Option<Self> {
        let tools = Self {
            inter_8x8: params.first_key_refine_inter_8x8 >= 0.5,
            rd_split: params.first_key_refine_rd_split >= 0.5,
            lambda_scale: f64::from(params.first_key_refine_lambda_scale),
        };
        (tools.inter_8x8 || tools.rd_split || tools.lambda_scale > 0.).then_some(tools)
    }
}
