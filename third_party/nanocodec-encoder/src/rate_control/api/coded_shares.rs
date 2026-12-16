//! The kept coding's skip share and block-data bits, as the rate control
//! interface reports them ([`super::KeptStats::coded`]).

/// What a size model needs to price a kept picture's headers, skipped area
/// and the rest apart ([`super::KeptStats::coded`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CodedShares {
    /// Share (0..=1) of the picture's area coded with no residual in any
    /// plane, from the codec's final block record
    /// (`CodecBackend::coded_skip_share`).
    pub skip_share: f32,
    /// Bits of the coding's block data (`CodecBackend::coded_bits` at the
    /// last block: exact, or a deferred coder's estimate, a few percent on
    /// VP9, capped at the picture's bits).
    /// [`super::Attempt::bits`] less this is the picture's headers, filter side
    /// information and framing. An f32 holds a picture's bits to well
    /// under a byte up to 2^24 bits, enough for a model.
    pub block_bits: f32,
}
