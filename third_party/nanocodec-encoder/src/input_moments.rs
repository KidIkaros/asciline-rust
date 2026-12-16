//! The one factor between a scene SAD and the input's own moments.
//!
//! The scene's change is measured at the half level and handed out as a
//! level SAD (`nc_analysis::scene_change`: the level is the unit). The
//! input's own moments (a block's sum and sum of squared deviations) are
//! still measured on the full-resolution luma. Three readers weigh the one
//! against the other: rate control's temporal hint against its spatial
//! hint (`rate_control.rs`), the AQ refinements' match error
//! against the block's standard deviation (`aq.rs`), and the scene-cut
//! test's inter cost against its intra activity (`scene.rs`). Each reads a
//! level SAD as a luma SAD through [`LUMA_SAD_PER_LEVEL_SAD`], and nothing
//! else does.
//!
//! The factor exists only because those moments are at full resolution:
//! no single value is right (a level SAD is a quarter of the luma SAD
//! where the change is correlated, an eighth where it is noise), so it is
//! one stated number: 4, the plain bound (a level sample is the mean of
//! four luma samples, so by the triangle inequality the luma SAD is at
//! least four times the level SAD; owner's ruling, 2026-12-03). Moving the input's moments to the level (the owner's
//! follow-up, docs/handoff/static-detect.md "The level is the unit")
//! removes it.

/// The luma 8x8 SAD a reader of the input's full-resolution moments takes
/// a block's level SAD as.
pub(crate) const LUMA_SAD_PER_LEVEL_SAD: f32 = 4.0;
