//! [`SourceReach`]: how far around a superblock the coding of it reads the
//! source, so the engine fetches each superblock from the caller's frame
//! with what its readers need (`nc_common::SourceFetch`,
//! docs/handoff/zero-copy-input.md).

/// The luma lines and columns of the source past a superblock that coding
/// it reads ([`CodecBackend::source_reach`]). Chroma is read only `before`
/// the superblock (intra estimates' row above and column left), so only
/// that much chroma is fetched (and, from NV12, converted).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceReach {
    /// Above and left, luma and chroma.
    pub before: usize,
    /// Right, luma.
    pub right: usize,
    /// Below, luma.
    pub below: usize,
}

impl SourceReach {
    /// Two lines above and columns left: intra estimates read the row above
    /// and the column left (a 4:2:0 chroma line is two luma lines).
    pub const DEFAULT: Self = Self {
        before: 2,
        right: 0,
        below: 0,
    };

    /// With the engine's directional intra estimate's reach right: its
    /// sub-blocks' edges continue the row above up to one largest sub-block
    /// past the block (`intra_estimate`).
    #[must_use]
    pub fn with_intra_estimate(self) -> Self {
        Self {
            right: self.right.max(nc_dsp::ESTIMATE_MAX_SIDE),
            ..self
        }
    }
}
