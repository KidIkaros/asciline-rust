//! The encoder's own account of the sample buffers it keeps between
//! frames ([`Encoder::retained_samples`]): reconstructions, downscaled
//! levels of the input, a resampled input where pictures are coded smaller
//! than the stream, and work buffers; no input at its own resolution.
//!
//! The rule it states (owner, 2026-12-02, docs/handoff/zero-copy-input.md):
//! the caller's frame is read in place during the encode call and nothing
//! of it is kept at full resolution. Every owner of a picture, plane or
//! level in the engine (`nc-encoder`) and the analysis (`nc-analysis`) adds
//! its allocated bytes to one category here; a buffer added to either
//! crate belongs in one of them. Codec backends keep their own buffers
//! (mode grids, filter scratch, reconstructions held across a size switch)
//! outside this account: the heap census of docs/handoff/zero-copy-input.md
//! ("Proof") lists the whole heap, backends included, and `nc-cli`'s
//! `retained_samples.rs` checks each category against its formula.

use std::ops::AddAssign;

use super::{Encoder, LayerState};
use crate::backend::CodecBackend;

/// Heap bytes of the sample buffers an encoder holds between frames, by
/// what they hold. Allocated sizes: borders, stride rounding and alignment
/// slack included.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetainedSamples {
    /// The reference pool: one reconstruction per reference slot and the
    /// picture being reconstructed, bordered, at the coded size (per
    /// spatial layer).
    pub reference_reconstructions: usize,
    /// Reconstructions outside the pool: the visible crop of a padded coded
    /// size, the last picture kept across a coded-size switch, each spatial
    /// layer's visible picture, and the work rows of the upscalers that
    /// make a lower layer's reconstruction the search proxy of the next.
    pub other_reconstructions: usize,
    /// Downscaled levels of inputs (2x2-mean half levels and the quarter
    /// levels under them): the analyzer's (the input's, one pair per
    /// reference slot and one for the next refresh) and the start-up
    /// look-ahead's pair of the second
    /// frame, held until the first is coded.
    pub input_levels: usize,
    /// The caller's frame resampled to a smaller coded size (a source
    /// scaler's or a lower spatial layer's own picture, a new downscaled
    /// picture) and the resamplers' work rows.
    pub resampled_input: usize,
    /// The fetch's work buffers (`nc_common::SourceBuffers`): areas of the
    /// frame being coded that cannot be read in place (NV12 chroma bands,
    /// edge blocks of a padded coded size).
    pub fetch_buffers: usize,
    /// The adaptive-resolution probe's halved source (a half-size luma
    /// plane, rewritten every frame) and the band of rows a half-size
    /// picture is displayed into while it is measured
    /// ([`PROBE_BAND_ROWS`](crate::PROBE_BAND_ROWS) rows of the stream's
    /// width; no stream-size plane).
    pub resolution_probe: usize,
    /// A picture of the caller's frame at the stream's size. Nothing
    /// allocates one: this is where a layer's own input picture is counted
    /// when it is not smaller than the stream, so it must always be 0.
    pub full_resolution_input: usize,
}

impl RetainedSamples {
    /// All categories together.
    #[must_use]
    pub fn total(&self) -> usize {
        self.reference_reconstructions
            + self.other_reconstructions
            + self.input_levels
            + self.resampled_input
            + self.fetch_buffers
            + self.resolution_probe
            + self.full_resolution_input
    }
}

impl AddAssign for RetainedSamples {
    fn add_assign(&mut self, other: Self) {
        self.reference_reconstructions += other.reference_reconstructions;
        self.other_reconstructions += other.other_reconstructions;
        self.input_levels += other.input_levels;
        self.resampled_input += other.resampled_input;
        self.fetch_buffers += other.fetch_buffers;
        self.resolution_probe += other.resolution_probe;
        self.full_resolution_input += other.full_resolution_input;
    }
}

impl LayerState {
    /// What this layer keeps, in a stream of `stream`-size frames.
    pub(super) fn retained_samples(&self, stream: (usize, usize)) -> RetainedSamples {
        let mut kept = RetainedSamples::default();
        if let Some(pool) = self.references.as_ref() {
            kept.reference_reconstructions = pool.allocated_bytes();
        }
        if let Some(padding) = self.padding.as_ref() {
            kept.other_reconstructions = padding.allocated_bytes();
        }
        if let Some(analyzer) = self.analyzer.as_ref() {
            kept.input_levels = analyzer.level_bytes();
        }
        if let Some(input) = self.input.as_ref() {
            let smaller = input.width() < stream.0 || input.height() < stream.1;
            if smaller {
                kept.resampled_input = input.allocated_bytes();
            } else {
                kept.full_resolution_input = input.allocated_bytes();
            }
        }
        kept
    }
}

impl<B: CodecBackend> Encoder<B> {
    /// The sample buffers the engine and its analysis hold now, between
    /// frames, by category ([`RetainedSamples`]); spatial layers are summed.
    /// Computed from the buffers themselves on each call (no counters).
    #[must_use]
    pub fn retained_samples(&self) -> RetainedSamples {
        let stream = (self.config.width, self.config.height);
        let mut kept = self.layer.retained_samples(stream);
        if let Some(spatial) = self.spatial.as_deref() {
            kept += spatial.retained_samples(stream);
        }
        if let Some(scaler) = self.scaler.as_ref() {
            kept.resampled_input += scaler.scratch_bytes();
        }
        if let Some(switched) = self.switched_recon.as_ref() {
            kept.other_reconstructions += switched.allocated_bytes();
        }
        kept.input_levels += self.lookahead.allocated_bytes();
        kept.fetch_buffers += self.source_buffers.allocated_bytes();
        if let Some(probe) = self.resolution_probe.as_ref() {
            kept.resolution_probe += probe.allocated_bytes();
        }
        kept
    }

    /// The samples the fetch's work buffers have written since the encoder
    /// was made: edge blocks padded, NV12 chroma split
    /// (`nc_common::SourceCopies`; tests and diagnostics, e.g. how often
    /// each NV12 chroma sample is converted).
    #[must_use]
    pub fn source_copies(&self) -> nc_common::SourceCopies {
        self.source_buffers.copies()
    }
}
