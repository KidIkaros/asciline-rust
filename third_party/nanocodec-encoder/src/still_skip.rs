//! What the engine's skip test found of a block it accepts
//! ([`AcceptedSkip`]), and the reconstruction of one accepted at a
//! whole-sample vector: a copy of the reference samples at the
//! displacement, no interpolation. The test itself is
//! `encoder/static_skip.rs` on `static_test.rs`.

use nc_common::{Picture, PlaneIndex};
use nc_dsp::Dsp;

use crate::mv::Mv;
use crate::partition::Block;
use crate::static_test::Displacement;

/// A block the engine's skip test accepts: coded next as an inter block
/// at `vector` with no residual ([`crate::CodecBackend::arm_skip`]).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct AcceptedSkip {
    /// The vector the block is coded at: the codec's skip candidate where
    /// the test passed it there; zero for a block within the camera's
    /// noise or of a repeat frame.
    pub vector: Mv,
    /// The block's reconstruction is already written: the codec's
    /// prediction at `vector` the test read
    /// ([`crate::CodecBackend::predict_at`]). Otherwise it is a copy of
    /// the reference at the displacement ([`copy_skip_prediction`]).
    pub predicted: bool,
    /// The block's zero-vector residual is within what the camera's noise
    /// explains (`decision.noise_skip`), counted for rate control's
    /// skip-aware budget.
    pub within_noise: bool,
}

/// Write the prediction of `block` at whole-sample displacement `at` (the
/// `reference` samples there, every plane; the co-located ones at zero)
/// into `recon`: the reconstruction of a block coded with no residual.
///
/// # Panics
///
/// If the reference does not hold the displaced block (the skip test read
/// the same samples).
pub(crate) fn copy_skip_prediction(
    dsp: &Dsp,
    block: &Block,
    at: Displacement,
    reference: &Picture,
    recon: &mut Picture,
) {
    for plane in PlaneIndex::ALL {
        let shift = usize::from(plane != PlaneIndex::Y);
        let n = block.size() >> shift;
        let (x, y) = at.corner(block, shift);
        let from = reference
            .plane(plane)
            .region(x, y, n, n)
            .expect("the displaced block is inside the reference");
        let mut dst = recon
            .plane_mut(plane)
            .region_mut(
                (block.x >> shift) as isize,
                (block.y >> shift) as isize,
                n,
                n,
            )
            .expect("block inside the reconstruction");
        dsp.copy_plane(&from, &mut dst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prediction_is_copied_in_every_plane() {
        let dsp = Dsp::new();
        let mut reference = Picture::new(64, 64, 0).unwrap();
        for plane in PlaneIndex::ALL {
            reference.plane_mut(plane).view_mut().fill(100);
        }
        let mut recon = Picture::new(64, 64, 0).unwrap();
        let block = Block::square(16, 16, 4);
        copy_skip_prediction(&dsp, &block, Displacement::ZERO, &reference, &mut recon);
        assert_eq!(recon.plane(PlaneIndex::Y).view().row(16)[16], 100);
        assert_eq!(recon.plane(PlaneIndex::U).view().row(8)[8], 100);
        assert_eq!(recon.plane(PlaneIndex::Y).view().row(15)[16], 0);
    }

    #[test]
    fn a_displaced_prediction_is_the_reference_at_the_vector_in_every_plane() {
        let dsp = Dsp::new();
        let mut reference = Picture::new(64, 64, 16).unwrap();
        for plane in PlaneIndex::ALL {
            let mut view = reference.plane_mut(plane).view_mut();
            for y in 0..view.height() {
                for (x, sample) in view.row_mut(y).iter_mut().enumerate() {
                    *sample = (3 * x + 5 * y) as u8;
                }
            }
        }
        reference.extend_borders();
        let mut recon = Picture::new(64, 64, 16).unwrap();
        let block = Block::square(16, 32, 4);
        // Four luma samples right and two up: two and one in chroma.
        let at = Displacement::of(Mv::from_full_pel(4, -2)).unwrap();
        copy_skip_prediction(&dsp, &block, at, &reference, &mut recon);
        let sample = |x: usize, y: usize| (3 * x + 5 * y) as u8;
        assert_eq!(
            recon.plane(PlaneIndex::Y).view().row(32)[16],
            sample(20, 30)
        );
        assert_eq!(
            recon.plane(PlaneIndex::Y).view().row(47)[31],
            sample(35, 45)
        );
        assert_eq!(recon.plane(PlaneIndex::V).view().row(16)[8], sample(10, 15));
        // A fractional or odd vector is not a copy.
        assert!(Displacement::of(Mv::from_full_pel(1, 0)).is_none());
        assert!(Displacement::of(Mv { x: 2, y: 0 }).is_none());
    }
}
