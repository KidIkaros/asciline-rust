//! The engine's per-frame decisions a backend codes a frame with, handed
//! over in one piece ([`CodecBackend::set_frame_context`]) before
//! [`CodecBackend::begin_frame`]: the texture-energy term, the loop-filter
//! effort, the first-key refinement flag, the sensor-noise estimate and the
//! intra-refresh window. A backend reads the fields its tools use and
//! ignores the rest.
//!
//! [`CodecBackend::set_frame_context`]: crate::CodecBackend::set_frame_context
//! [`CodecBackend::begin_frame`]: crate::CodecBackend::begin_frame

use crate::{FilterEffort, PsyRd, RefreshWindow};

/// What the engine decided for the frame about to be coded.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameContext {
    /// The texture-energy term (`psy.rd_strength`, [`PsyRd`]), `None` while
    /// it is off: a backend whose `CodecBackend::final_coded_cost`
    /// reconstructs candidates adds its [`PsyRd::view_penalty`] to their
    /// luma distortion.
    pub psy_rd: Option<PsyRd>,
    /// The loop-filter decision (`filter_effort.rs`): whether to deblock,
    /// whether to search CDEF strengths, and which units skip their filter
    /// statistics. Backends without such a mapping keep their own filters.
    pub filter_effort: FilterEffort,
    /// Whether this frame refines a reference (`reference_refinement.rs`:
    /// the legacy first-key refinement frame, `rate.first_key_refine_frame`,
    /// or a plugged controller's `CodingIntent::RefineReference`): backends
    /// may disable aggressive
    /// pre-transform and biased skips on this one reference-building frame.
    pub first_key_refine: bool,
    /// The analyzer's running sensor-noise estimate: a half-level sample's
    /// sigma (`nc_analysis::noise`), half the luma sigma for sensor noise.
    pub noise_sigma: f32,
    /// The intra-refresh window, or `None` (no refresh, or a key frame).
    /// Backends that choose vectors or intra modes themselves keep them
    /// inside its rules (`refresh.rs`): no above-right samples for intra
    /// blocks on the dirty edge, clean-block vectors allowed by
    /// [`RefreshWindow::allows_area`], and no motion predicted from the
    /// reference's motion field.
    pub refresh: Option<RefreshWindow>,
}

impl Default for FrameContext {
    /// A frame with every tool at rest: the backend's own filters, no
    /// texture term, no noise, no refresh.
    fn default() -> Self {
        Self {
            psy_rd: None,
            filter_effort: FilterEffort::FULL,
            first_key_refine: false,
            noise_sigma: 0.0,
            refresh: None,
        }
    }
}
