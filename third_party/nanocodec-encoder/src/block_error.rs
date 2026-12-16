//! Squared error of a block, and how it spreads over the block's
//! quadrants: the distortion terms every backend's RD trials and
//! transform-split gates use (shared `Dsp::variance` kernels); and a coded
//! frame's luma mean squared error (the inheritance measure and key quality
//! match read it).

use nc_common::{Picture, PlaneIndex, PlaneView, Source, SourceFetch};
use nc_dsp::{BlockSize, Dsp};

/// Square block over which [`luma_mse`] sums squared errors.
const MSE_BLOCK: usize = 8;

/// Squared error between `source` and `recon` over the `n`-square block of
/// `plane` at `(x, y)` (inside both pictures).
#[must_use]
pub fn block_sse(
    dsp: &Dsp,
    pictures: (&Source<'_>, &Picture),
    plane: PlaneIndex,
    (x, y, side): (usize, usize, usize),
) -> u64 {
    block_sse_rect(dsp, pictures, plane, (x, y, side, side))
}

/// Squared error between `source` and `recon` over the `w` x `h` block of
/// `plane` at `(x, y)` (inside both pictures; kernel sizes).
#[must_use]
pub fn block_sse_rect(
    dsp: &Dsp,
    (source, recon): (&Source<'_>, &Picture),
    plane: PlaneIndex,
    (x, y, w, h): (usize, usize, usize, usize),
) -> u64 {
    let size = BlockSize::new(w, h).expect("block sizes are kernel sizes");
    let source = source.plane(plane).block(x, y, w, h);
    let recon = recon
        .plane(plane)
        .view()
        .sub_view(x, y, w, h)
        .expect("block inside the picture");
    u64::from(dsp.variance(size, &source, &recon).sse)
}

/// Squared error between `a` and `b` (`n`-square, `n` ≥ 8) in each of their
/// four quadrants, in raster order: what a transform-split gate compares
/// (a residual concentrated in one quadrant pays for smaller transforms).
#[must_use]
pub fn quadrant_sse(dsp: &Dsp, a: &PlaneView<'_>, b: &PlaneView<'_>, n: usize) -> [u64; 4] {
    let half = n / 2;
    let size = BlockSize::new(half, half).expect("square quadrant sizes are kernel sizes");
    std::array::from_fn(|i| {
        let (qx, qy) = ((i % 2) * half, (i / 2) * half);
        let a = a
            .sub_view(qx, qy, half, half)
            .expect("quadrant inside the block");
        let b = b
            .sub_view(qx, qy, half, half)
            .expect("quadrant inside the block");
        u64::from(dsp.variance(size, &a, &b).sse)
    })
}

/// Luma mean squared error over the whole 8×8 cells of the coded area.
pub(crate) fn luma_mse(
    dsp: &Dsp,
    source: &mut SourceFetch<'_>,
    recon: &Picture,
    width: usize,
    height: usize,
) -> f64 {
    let (width, height) = (
        width / MSE_BLOCK * MSE_BLOCK,
        height / MSE_BLOCK * MSE_BLOCK,
    );
    if width == 0 || height == 0 {
        return 0.;
    }
    let recon = recon.plane(PlaneIndex::Y).view();
    // In the parts the source lies in (integer sums, the whole area's).
    let mut sse = 0;
    for part in source
        .fetch_luma(0..width, 0..height)
        .parts(0..width, 0..height)
    {
        let rec = recon
            .sub_view(part.x, part.y, part.view.width(), part.view.height())
            .expect("inside the recon");
        sse += dsp.sse(&part.view, &rec);
    }
    sse as f64 / (width * height) as f64
}
