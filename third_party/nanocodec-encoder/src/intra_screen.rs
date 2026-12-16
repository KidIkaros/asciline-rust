//! The final decision stage's intra screen, for a codec that tries a short
//! list of whole-block luma predictions and keeps the one of least squared
//! error (`CodecBackend::final_intra_screen`): the loop over the modes, the
//! measure, the scratch and the hand-off of the winner's prediction to the
//! pricing (`CodecBackend::final_coded_cost`) are here. The codec supplies
//! what is syntax: its mode list (as a count), a predictor and the winner's
//! mode bits.
//!
//! AV1 and AV2 use it. The other four screens are not this loop, each for
//! the reason its `final_cost.rs` module doc gives: H.264 prices DC in
//! closed form and keeps the neighbours, not a prediction; HEVC chooses on
//! the first transform unit; VP9 asks its intra mode chooser; VVC predicts
//! every mode from one gathering of the references.

use nc_common::{PlaneIndex, PlaneView, Source};
use nc_dsp::{BlockSize, Dsp};

use crate::partition::Block;

/// The last intra screen of a codec: the block, the winning mode's index in
/// the codec's list and its luma prediction (row-major), with the scratch
/// the next screen predicts into.
#[derive(Debug, Clone, Default)]
pub struct IntraScreen {
    block: Option<Block>,
    mode: usize,
    prediction: Vec<u8>,
    trial: Vec<u8>,
}

impl IntraScreen {
    /// Screen `modes` modes of square `block`: `predict(mode, out)` writes
    /// mode `mode`'s luma prediction of the block, row-major. Returns the
    /// mode of least squared error against `source` (the first of equals,
    /// so a codec lists its cheapest mode first) and that error; its
    /// prediction is kept for [`Self::winner`].
    pub fn screen(
        &mut self,
        dsp: &Dsp,
        source: &Source<'_>,
        block: &Block,
        modes: usize,
        mut predict: impl FnMut(usize, &mut [u8]),
    ) -> (usize, u64) {
        let area = block.area();
        self.prediction.resize(area, 0);
        self.trial.resize(area, 0);
        let mut best = u64::MAX;
        for mode in 0..modes {
            predict(mode, &mut self.trial);
            let sse = luma_sse(dsp, source, block, &self.trial);
            if sse < best {
                best = sse;
                self.mode = mode;
                std::mem::swap(&mut self.prediction, &mut self.trial);
            }
        }
        self.block = Some(*block);
        (self.mode, best)
    }

    /// The winning mode and its prediction, if the last screen was of
    /// `block`.
    #[must_use]
    pub fn winner(&self, block: &Block) -> Option<(usize, &[u8])> {
        (self.block == Some(*block)).then_some((self.mode, self.prediction.as_slice()))
    }

    /// Forget the screened block: the block at its place may since have
    /// other neighbours.
    pub fn forget(&mut self) {
        self.block = None;
    }
}

/// Squared error of square `block`'s luma against `prediction` (row-major).
fn luma_sse(dsp: &Dsp, source: &Source<'_>, block: &Block, prediction: &[u8]) -> u64 {
    let n = block.size();
    let size = BlockSize::new(n, n).expect("square blocks are kernel sizes");
    let src = source.plane(PlaneIndex::Y).block(block.x, block.y, n, n);
    let pred = PlaneView::new(prediction, n, n, n).expect("prediction covers the block");
    u64::from(dsp.variance(size, &src, &pred).sse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nc_common::Picture;

    const LOG2: u8 = 3;
    const SIDE: usize = 1 << LOG2;

    fn screen_of(values: &[u8]) -> (IntraScreen, Block, (usize, u64)) {
        let mut picture = Picture::new(2 * SIDE, SIDE, 0).expect("small picture");
        picture.plane_mut(PlaneIndex::Y).view_mut().fill(10);
        let block = Block::square(0, 0, LOG2);
        let mut screen = IntraScreen::default();
        let result = screen.screen(
            &Dsp::new(),
            &Source::from(&picture),
            &block,
            values.len(),
            |mode, out| out.fill(values[mode]),
        );
        (screen, block, result)
    }

    #[test]
    fn keeps_the_least_error_and_its_prediction() {
        let (screen, block, result) = screen_of(&[13, 11, 12]);
        assert_eq!(result, (1, (SIDE * SIDE) as u64));
        let (mode, prediction) = screen.winner(&block).expect("screened block");
        assert_eq!(mode, 1);
        assert!(prediction.iter().all(|&sample| sample == 11));
    }

    #[test]
    fn the_first_of_equal_modes_wins() {
        let (_, _, result) = screen_of(&[12, 8, 12]);
        assert_eq!(result.0, 0);
    }

    #[test]
    fn another_or_a_forgotten_block_has_no_winner() {
        let (mut screen, block, _) = screen_of(&[10]);
        assert!(screen.winner(&Block::square(SIDE, 0, LOG2)).is_none());
        screen.forget();
        assert!(screen.winner(&block).is_none());
    }
}
