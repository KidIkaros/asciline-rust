//! Forced skips: chosen blocks coded as the codec's skip at its skip
//! vector, whatever the skip test or the mode decision would have made of
//! them.
//!
//! Diagnostic: an oracle for measuring the true cost of a skip in the
//! closed loop, never an encoding mode. A per-block replay of the skip
//! test prices each skip in the frame it is made in; what the skip does to
//! the frames that predict from it, and what rate control does with the
//! bits it saves, is only seen by coding the stream. So a caller forces a
//! sparse random sample of blocks (`nanocodec encode --forced-skips`,
//! `tools/dev/forced_skip.py`) and measures the whole stream's change
//! against the unforced encode.
//!
//! A forced block goes through the engine's skip path
//! (`encoder/static_skip.rs`: [`crate::CodecBackend::skip_vector`],
//! `predict_at` where the vector is not a whole-sample copy, `arm_skip`),
//! the same mechanism the skip test uses, so it is coded exactly as an
//! accepted skip would be. The unit is a 16x16 leaf. H.264 codes every
//! macroblock as one; the codecs with larger superblocks reach a 16x16
//! leaf only where the partition plan splits to it, so a forced block of
//! those is applied only there (not yet used). Where the codec does not
//! take the skip (no skip vector, an intra-refresh window, `arm_skip`
//! refusing) the block is
//! decided as usual and is not logged as applied.
//!
//! A forced block is a skip whatever its block quantizer would have been
//! (a skip codes no residual, so none applies), so blocks the temporal-reuse
//! term would refine (`reuse.rs`) can be forced too: the question the
//! experiment asks of them is what not refining them costs.
//!
//! With no forced blocks (the default) nothing here is consulted and every
//! stream is unchanged.

use std::collections::HashMap;

use crate::mv::Mv;
use crate::partition::Block;

/// Side of a forced block, log2 (16x16: the skip test's unit).
pub const FORCED_SKIP_LOG2: u8 = 4;

/// The blocks to force, by input frame: each the luma position of a
/// 16x16 block's top-left sample.
pub type ForcedSkipMap = HashMap<u64, Vec<(u32, u32)>>;

/// One forced block the kept coding of its frame coded as a skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppliedSkip {
    /// Input frame index.
    pub frame: u64,
    /// Luma column of the block's top-left sample.
    pub x: u32,
    /// Luma row of the block's top-left sample.
    pub y: u32,
    /// The skip vector it was coded at, in the codec's vector units.
    pub mv: (i16, i16),
}

/// The forced blocks of an encode and the log of those applied.
#[derive(Debug, Default)]
pub(crate) struct ForcedSkips {
    /// Every frame's blocks.
    wanted: ForcedSkipMap,
    /// The blocks of the frame being coded, sorted.
    frame: Vec<(u32, u32)>,
    /// Index of the frame being coded.
    index: u64,
    /// Applied skips of every frame's kept coding so far.
    applied: Vec<AppliedSkip>,
}

impl ForcedSkips {
    pub(crate) fn new(wanted: ForcedSkipMap) -> Self {
        Self {
            wanted,
            ..Self::default()
        }
    }

    /// Start a coding of input frame `index`: its blocks, and the log of
    /// any earlier coding of it forgotten (the last coding is the kept one).
    pub(crate) fn begin_coding(&mut self, index: u64) {
        self.frame.clear();
        if self.wanted.is_empty() {
            return;
        }
        self.index = index;
        self.applied.retain(|skip| skip.frame != index);
        if let Some(blocks) = self.wanted.get(&index) {
            self.frame.extend_from_slice(blocks);
            self.frame.sort_unstable();
        }
    }

    /// Whether the frame being coded forces any block.
    pub(crate) fn active(&self) -> bool {
        !self.frame.is_empty()
    }

    /// Whether `node` is a forced block of the frame being coded.
    pub(crate) fn wants(&self, node: &Block) -> bool {
        self.active()
            && node.is_square()
            && node.log2_size() == FORCED_SKIP_LOG2
            && u32::try_from(node.x)
                .ok()
                .zip(u32::try_from(node.y).ok())
                .is_some_and(|at| self.frame.binary_search(&at).is_ok())
    }

    /// Log `node` as coded as a skip at `mv`.
    pub(crate) fn applied(&mut self, node: &Block, mv: Mv) {
        self.applied.push(AppliedSkip {
            frame: self.index,
            x: node.x as u32,
            y: node.y as u32,
            mv: (mv.x, mv.y),
        });
    }

    /// The applied skips so far, in coding order, ending the log.
    pub(crate) fn take_applied(&mut self) -> Vec<AppliedSkip> {
        std::mem::take(&mut self.applied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(x: usize, y: usize, log2: u8) -> Block {
        Block::square(x, y, log2)
    }

    #[test]
    fn wants_only_the_frame_s_16x16_blocks() {
        let mut forced = ForcedSkips::new(ForcedSkipMap::from([(3, vec![(32, 16), (0, 0)])]));
        forced.begin_coding(2);
        assert!(!forced.active());
        assert!(!forced.wants(&block(32, 16, 4)));
        forced.begin_coding(3);
        assert!(forced.wants(&block(32, 16, 4)));
        assert!(forced.wants(&block(0, 0, 4)));
        assert!(!forced.wants(&block(16, 16, 4)));
        assert!(!forced.wants(&block(32, 16, 3)));
    }

    #[test]
    fn a_recode_forgets_the_earlier_coding_s_log() {
        let mut forced = ForcedSkips::new(ForcedSkipMap::from([(5, vec![(0, 0)])]));
        forced.begin_coding(5);
        forced.applied(&block(0, 0, 4), Mv::ZERO);
        forced.begin_coding(5);
        assert_eq!(forced.take_applied(), Vec::<AppliedSkip>::new());
        forced.applied(&block(0, 0, 4), Mv { x: 4, y: -2 });
        assert_eq!(
            forced.take_applied(),
            vec![AppliedSkip {
                frame: 5,
                x: 0,
                y: 0,
                mv: (4, -2)
            }]
        );
    }
}
