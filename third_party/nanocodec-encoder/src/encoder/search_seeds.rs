//! Motion search seeds from the frame's analysis: the vector of a
//! block (or of the squares tiling it), and a vector scaled to a reference at
//! another distance, held within the picture and the codec's reach.

use crate::backend::CodecBackend;
use crate::decision::{PRE_ANALYSIS_BLOCK_LOG2, leaf_log2_min_side};
use crate::mv::{MV_UNITS_PER_SAMPLE, Mv};
use crate::partition::Block;
use nc_analysis::preanalysis::PreAnalysis;
use nc_analysis::{MotionAnalysis, Residual};

/// The motion search's whole-sample vector for `block`: the field matching
/// the block size (8x8 fine field, or the 16/32/64 aggregated fields); for a
/// rectangle, that of its top-left square of the shorter side. Zero where no
/// search result exists (no analysis, or a block in the padded area outside
/// the visible picture).
pub(crate) fn search_vector<B: CodecBackend>(motion: Option<&MotionAnalysis>, block: &Block) -> Mv {
    square_search_vector(motion, block.x, block.y, leaf_log2_min_side::<B>(block))
}

/// The distinct motion-search vectors of the squares of `block`'s shorter
/// side that tile it (one for a square; the first is [`search_vector`]),
/// written to the front of `out`; returns how many.
pub(crate) fn search_vectors(
    motion: Option<&MotionAnalysis>,
    block: &Block,
    out: &mut [Mv; MAX_TILING_SQUARES],
) -> usize {
    let side = 1usize << block.log2_min_side();
    let tiles = block.area() / (side * side);
    let mut count = 0;
    for tile in 0..tiles.min(MAX_TILING_SQUARES) {
        let (x, y) = if block.log2_width > block.log2_height {
            (block.x + tile * side, block.y)
        } else {
            (block.x, block.y + tile * side)
        };
        let mv = square_search_vector(motion, x, y, block.log2_min_side());
        if !out[..count].contains(&mv) {
            out[count] = mv;
            count += 1;
        }
    }
    count
}

/// Most squares of a block's shorter side that tile one engine block (a
/// quarter-high ternary leaf).
pub(crate) const MAX_TILING_SQUARES: usize = 4;

/// [`search_vector`] of the square of side `1 << log2` at (`x`, `y`).
pub(super) fn square_search_vector(
    motion: Option<&MotionAnalysis>,
    x: usize,
    y: usize,
    log2: u8,
) -> Mv {
    let Some(motion) = motion else {
        return Mv::ZERO;
    };
    // Residual: the search's vector for this square, as a seed.
    let seeds = motion.residual();
    let mv = seeds.vector(log2, (x >> log2) as isize, (y >> log2) as isize);
    mv.map_or(Mv::ZERO, |v| {
        Mv::from_full_pel(i32::from(v.x), i32::from(v.y))
    })
}

/// The analysis motion field's luma SAD of the square of side `1 << log2`
/// at (`x`, `y`) at its [`square_search_vector`], from the frame's motion
/// and block statistics (`analysis`); `None` where the field has no block
/// of that size there.
pub(super) fn square_search_sad(
    analysis: Option<(&MotionAnalysis, &PreAnalysis)>,
    x: usize,
    y: usize,
    log2: u8,
) -> Option<u32> {
    let (motion, pre) = analysis?;
    // Residual: the search's match SAD against the reconstruction.
    let found = motion.residual_with(pre);
    square_sad(found, log2, (x >> log2) as isize, (y >> log2) as isize)
}

/// The motion field's luma SAD of the square of side `1 << log2` at
/// (`col`, `row`) on that size's grid: the 8x8 field's match, or a larger
/// field's whole-block SAD.
pub(super) fn square_sad(found: Residual<'_>, log2: u8, col: isize, row: isize) -> Option<u32> {
    if log2 == PRE_ANALYSIS_BLOCK_LOG2 {
        return found.block(col, row).map(|b| b.sad().luma());
    }
    let block = found.aggregated_block(log2, col, row)?;
    Some(block.whole_sad().luma())
}

/// `mv` scaled by `ratio` (to another reference distance), rounded to the
/// nearest whole sample: it seeds a search that refines it.
pub(super) fn scaled_vector(mv: Mv, ratio: f32) -> Mv {
    let unit = MV_UNITS_PER_SAMPLE as f32;
    let scale = |v: i16| {
        let samples = (f32::from(v) * ratio / unit).round() * unit;
        samples.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
    };
    Mv {
        x: scale(mv.x),
        y: scale(mv.y),
    }
}

/// `mv` limited in each direction to the picture's size and to `reach`
/// whole samples ([`CodecBackend::VECTOR_REACH`]): a scaled seed beyond the
/// picture (a long-held second reference scales by its distance, up to 255)
/// points wholly into the padding, and on a picture wider than the codec's
/// vector range (AV1 and VP9: 2048 samples) past what the codec can code.
pub(super) fn within_reach(mv: Mv, (width, height): (usize, usize), reach: usize) -> Mv {
    let clamp = |v: i16, size: usize| {
        let limit = i32::try_from(size.min(reach))
            .unwrap_or(i32::MAX)
            .saturating_mul(MV_UNITS_PER_SAMPLE);
        let limit = i16::try_from(limit).unwrap_or(i16::MAX);
        v.clamp(-limit, limit)
    };
    Mv {
        x: clamp(mv.x, width),
        y: clamp(mv.y, height),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scaled_seed_past_the_picture_is_held_at_its_edge() {
        // A 40-sample vector to a second reference 255 frames back.
        let seed = scaled_vector(Mv { x: 160, y: -40 }, 255.0);
        let held = within_reach(seed, (1280, 720), usize::MAX);
        assert_eq!(
            held,
            Mv {
                x: 1280 * 4,
                y: -720 * 4
            }
        );
        let small = Mv { x: 12, y: -8 };
        assert_eq!(within_reach(small, (64, 64), usize::MAX), small);
    }
    #[test]
    fn a_scaled_seed_stays_within_the_codec_reach_on_a_wider_picture() {
        // AV1 and VP9 code components below 2048 samples; the picture is wider.
        let seed = scaled_vector(Mv { x: 160, y: -40 }, 255.0);
        let held = within_reach(seed, (2560, 360), 2047);
        assert_eq!(
            held,
            Mv {
                x: 2047 * 4,
                y: -360 * 4
            }
        );
    }
}
