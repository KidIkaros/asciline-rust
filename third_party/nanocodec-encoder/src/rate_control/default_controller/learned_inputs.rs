//! The learned size model's inputs
//! (`rate_control/size_model/learned.rs`) from a picture's `FrameParams`: its
//! pre-coding facts from a sample of its cells, and each cadence role's
//! structural inputs.

use crate::qp_cadence::CadenceRole;
use crate::rate_control::api::{FrameParams, PictureCells, PictureRole};
use crate::rate_control::size_model::{PictureFacts, RoleInputs, ZERO_SAD_BINS};

/// Luma samples of an 8x8 cell.
const CELL_SAMPLES: f64 = 64.;
/// The learned size model reads every 2nd cell each way (a quarter of the
/// cells): offline, a quarter raised the median first-coding |ln error|
/// 0.168 -> 0.175, a sixteenth (every 4th each way) to 0.191 (0.180 ->
/// 0.217 at 360p).
const LEARNED_SAMPLE_STRIDE: usize = 2;
/// Below this many cells the learned size model reads every cell: a
/// sample of a small picture's few cells is too noisy a histogram.
const LEARNED_SAMPLE_ALL_BELOW: usize = 1_500;
/// Samples of a cell on the half-resolution luma its source change is
/// measured on (`PictureCells::source_change_sad`).
const HALF_RESOLUTION_CELL_SAMPLES: f64 = 16.;

/// The learned size model's structural inputs of each cadence role
/// (`CadenceRole` order) in a stream (`layered`, with `stream_layers`
/// layers): a layered stream's base, middle and top layers; a flat
/// stream's pictures all on layer 0, its base role a base picture where
/// the stream has a cadence.
pub(super) fn role_inputs(
    frame: &FrameParams<'_>,
    layered: bool,
    stream_layers: u8,
) -> [RoleInputs; CadenceRole::COUNT] {
    let top = if layered {
        stream_layers.saturating_sub(1)
    } else {
        0
    };
    let role = |temporal: u8, base: bool, referenced: bool| RoleInputs {
        temporal,
        base,
        referenced,
    };
    [
        role(0, frame.cadence.is_some(), true),
        role(u8::from(layered), false, true),
        role(top, false, !layered || top == 0),
    ]
}

/// The structural inputs of the picture `frame` itself: its temporal layer,
/// whether its cadence place is a base one, whether it is referenced.
pub(super) fn picture_inputs(frame: &FrameParams<'_>) -> RoleInputs {
    RoleInputs {
        temporal: frame.temporal,
        base: frame.cadence.is_some_and(|c| c.role == PictureRole::Base),
        referenced: frame.referenced,
    }
}

/// The learned size model's pre-coding facts of `frame`. The zero-vector
/// SAD, the source change and the variance are means over the sampled cells
/// ([`sampled_cells`]), and the motion-compensated SAD the search's total
/// clamped at that mean, so no fact walks every cell of a large picture (the
/// exact means cost a pass of about 78k instructions a 720p picture).
pub(super) fn picture_facts(frame: &FrameParams<'_>) -> PictureFacts {
    let c = &frame.complexity;
    let sampled = frame.blocks.as_ref().and_then(sampled_cells);
    let zero_motion_sad = sampled.map(|s| s.zero_motion_sad);
    PictureFacts {
        mc_sad: c
            .unclamped_mc_sad()
            .map(|mc| zero_motion_sad.map_or(mc, |zero| mc.min(zero))),
        zero_motion_sad,
        // Without a reference no fact walks every cell either: the source
        // change is unmeasured (the model's substitute, 0) and the variance
        // is the sampled cells' alone.
        source_change_sad: sampled.and_then(|s| s.source_change_sad),
        intra_variance: sampled.map_or_else(
            || sampled_variance(frame).unwrap_or(0.),
            |s| s.intra_variance,
        ),
        reference_step: frame.reference_step,
        zero_sad_bins: sampled.map(|s| s.zero_sad_bins),
    }
}

/// The learned size model's facts from the cells [`sample`] reads.
#[derive(Clone, Copy)]
struct SampledCells {
    /// Cells by per-sample zero-motion SAD bin (`ZERO_SAD_BINS`: under 0.5,
    /// 1, 2, ..., 32 and the rest).
    zero_sad_bins: [u32; ZERO_SAD_BINS],
    /// Mean per-sample zero-motion SAD, sample levels.
    zero_motion_sad: f32,
    /// Mean per-sample luma variance, squared sample levels.
    intra_variance: f32,
    /// Mean per-sample change against the reference's source on the
    /// half-resolution luma (`None` where any sampled cell has none).
    source_change_sad: Option<f32>,
}

/// The cells the learned size model reads: every [`LEARNED_SAMPLE_STRIDE`]-th
/// each way, or every cell of a picture under [`LEARNED_SAMPLE_ALL_BELOW`].
fn sample(cells: &PictureCells<'_>) -> impl Iterator<Item = usize> {
    let grid = cells.grid;
    let stride = if grid.len() < LEARNED_SAMPLE_ALL_BELOW {
        1
    } else {
        LEARNED_SAMPLE_STRIDE
    };
    (0..grid.rows).step_by(stride).flat_map(move |row| {
        (0..grid.cols)
            .step_by(stride)
            .map(move |col| row * grid.cols + col)
    })
}

/// [`SampledCells`] of `cells`; `None` without a reference.
fn sampled_cells(cells: &PictureCells<'_>) -> Option<SampledCells> {
    let mut bins = [0_u32; ZERO_SAD_BINS];
    let (mut sad_sum, mut variance_sum) = (0_u64, 0_u64);
    let mut change_sum = Some(0_u64);
    for cell in sample(cells) {
        let sad = u32::from(cells.cells.zero_motion_sad(cell)?);
        // Bin b holds 2^(b-1) <= sad / 64 < 2^b, bin 0 below a half.
        let doubled = 2 * sad / CELL_SAMPLES as u32;
        let bin = (u32::BITS - doubled.leading_zeros()) as usize;
        bins[bin.min(ZERO_SAD_BINS - 1)] += 1;
        sad_sum += u64::from(sad);
        variance_sum += u64::from(cells.cells.variance_sum(cell));
        change_sum = change_sum
            .zip(cells.cells.source_change_sad(cell))
            .map(|(sum, sad)| sum + u64::from(sad));
    }
    let cells_read = f64::from(bins.iter().sum::<u32>().max(1));
    let samples = cells_read * CELL_SAMPLES;
    Some(SampledCells {
        zero_sad_bins: bins,
        zero_motion_sad: (sad_sum as f64 / samples) as f32,
        intra_variance: (variance_sum as f64 / samples) as f32,
        source_change_sad: change_sum
            .map(|sum| (sum as f64 / (cells_read * HALF_RESOLUTION_CELL_SAMPLES)) as f32),
    })
}

/// A picture's mean per-sample luma variance over the same cells as
/// [`picture_facts`], for an inter picture without a reference: the exact
/// mean reads the analysis' totals, a pass over every cell
/// (`intra_variance`) no other reader of an inter picture makes. `None`
/// without cells.
fn sampled_variance(frame: &FrameParams<'_>) -> Option<f32> {
    let cells = frame.blocks.as_ref()?;
    let (mut sum, mut read) = (0_u64, 0_u64);
    for cell in sample(cells) {
        sum += u64::from(cells.cells.variance_sum(cell));
        read += 1;
    }
    Some((sum as f64 / (read.max(1) as f64 * CELL_SAMPLES)) as f32)
}
