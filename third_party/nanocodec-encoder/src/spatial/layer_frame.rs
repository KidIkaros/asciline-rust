//! The spatial-layer context of one picture ([`SpatialLayerFrame`]): what the
//! engine tells a backend about the layer it is about to code
//! (`spatial_encode/upper_layers.rs` builds it).

/// Per-picture spatial-layer context passed to [`crate::CodecBackend::prepare_spatial_layer`]
/// immediately before [`crate::CodecBackend::begin_frame`] when `spatial.layers > 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialLayerFrame {
    /// Spatial layer (`0` = scaled base, `1` = full-size enhancement; `AV1 §5.3.3`).
    pub spatial_id: u8,
    /// Temporal layer (`0..=2`; `AV1 §5.3.3`).
    pub temporal_id: u8,
    /// True when this temporal unit starts a random-access GOP (`SequenceHeader`
    /// emitted before `S0`'s frame OBU).
    pub key_unit: bool,
    /// True when a `FrameType::Key` picture is an `INTRA_ONLY_FRAME`
    /// (`frame_type = 2`, refreshing only `references.refresh`, `AV1 §5.9.2`).
    pub intra_only: bool,
    /// An enhancement-layer inter picture predicted only from the same
    /// instant's upscaled base (a key or repair unit's `S1`): its residual is
    /// the detail the base lacks, all high frequencies.
    pub from_base_only: bool,
    /// Visible width of this spatial layer's picture.
    pub width: usize,
    /// Visible height of this spatial layer's picture.
    pub height: usize,
    /// Configured stream peak/target bitrate (`bps`) for Annex A.3 `MaxBitrate`
    /// and `MinCompRatio` level selection (`None` on fixed-QP streams).
    pub max_bitrate_bps: Option<u64>,
}
