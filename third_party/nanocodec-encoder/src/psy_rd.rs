//! Psychovisual RD: texture-energy preservation in coded-cost decisions
//! (`psy.rd_strength`, the opt-in switch `--psy-rd STRENGTH`): a candidate whose
//! reconstruction holds less (or more) texture energy than the source pays
//! for the gap, on top of its squared error.
//!
//! Why: squared error prefers a smooth reconstruction of noisy texture
//! (grain, foliage, fabric) to a textured one that does not match sample
//! for sample, so at low rates mode decision blurs texture away. The term
//! charges the loss of texture energy, which the eye sees, whatever the
//! samples are. It adds plausible but not real texture, so it lowers PSNR,
//! VMAF and MS-SSIM (fidelity metrics) and is judged by eye; it is never on
//! in a preset (CCTV and machine analysis want fidelity).
//!
//! What: SVT-AV1's `--ac-bias` (`Source/Lib/Codec/ac_bias.c`, BSD 2-Clause
//! plus the AOM patent licence, Copyright (c) 2024-2025 Psychovisual
//! Experts Group; `THIRD_PARTY.md`), reimplemented here. The energy of a tile
//! is its "SATD minus SAD": the sum of the absolute Hadamard coefficients
//! of the source samples without the DC one, on 8x8 tiles (4x4 tiles where
//! a block edge is below 8). The penalty of a block is
//! `strength · Σ_tiles |E(source) − E(recon)|`, in squared-error units, as
//! SVT-AV1 adds it to a candidate's full distortion. The strength falls on
//! frames others predict from as SVT-AV1's `get_effective_ac_bias`: key
//! frames 0.3, temporal layer 0 0.6, layer 1 0.8, layer 2 0.9, deeper 1.
//!
//! Two differences from SVT-AV1, both on its 4x4 tiles: the energy uses
//! the engine's normalised SATD (`(Σ|H| + 1) >> 1`, the HEVC reference
//! software's scale, so 4x4 and 8x8 tiles are comparable per sample) minus
//! the DC coefficient on that scale; SVT-AV1's 4x4 form (`2 · SATD − DC` of
//! its halved transform) keeps a quarter of the DC in the energy, which
//! this does not copy.
//!
//! Where: every decision the engine makes from a coded reconstruction:
//! whole-CU pricing (`cu_pricing.rs`), the RD partition search
//! (`rd_split.rs`), luma only (as
//! SVT-AV1 applies it to luma in mode decision). Decisions a codec prices
//! inside its backend (`CodecBackend::final_coded_cost`) see it through
//! `FrameContext::psy_rd`: every codec adds [`PsyRd::view_penalty`] of
//! its sample reconstruction (H.264, VVC, AV2) or
//! [`PsyRd::coefficient_penalty`] of its transform-domain pricing (HEVC,
//! AV1, VP9). The cheap inter ranking does not (its own prediction-energy
//! term is `decision.psy_strength`, `psy.rs`), and the term does not turn
//! the final stage on: it scores only the candidates a rung already prices,
//! which keeps it cheap. Off (strength 0, the default) nothing is measured
//! and every stream is unchanged.
//!
//! Cost, only while on: the source's tile energies once per block (kept
//! across its candidates where a caller passes [`SourceEnergies`]) and the
//! reconstruction's per candidate, each one `Dsp::ac_energy_8x8_tiles`
//! kernel call per 64x64 region (SATD and SAD against zero in one pass, SIMD
//! on every tier); 4x4 tiles take the SATD and SAD kernels per tile. The
//! transform-domain pricings reuse the coefficients they already have.

use nc_common::{Picture, PlaneIndex, PlaneView, Source};
use nc_dsp::{BlockSize, Dsp};

use crate::param_group;
use crate::partition::Block;

param_group! {
    /// The psychovisual RD term (`psy_rd.rs`): off by default and in every
    /// preset; `--psy-rd STRENGTH` (CLI), `nc_encoder_config.psy_rd` (C API)
    /// and `psy_rd` (web encoder) set it, through
    /// [`crate::SessionSwitches`].
    pub struct PsyParams ("psy") {
        rd_strength: 0.0, [0.0, 8.0],
            "psychovisual RD (texture-energy preservation, SVT-AV1 `--ac-bias` / x264 psy-rd style; 0 = off): coded-cost decisions (CU pricing, RD partition search, key leaf RD, each codec's final-stage pricing) pay this multiple of the luma |AC energy of source - of reconstruction|, scaled down on key and base-layer frames: higher keeps texture and grain, lowers PSNR/VMAF/MS-SSIM",
    }
}

/// The normalised Hadamard AC sum of a tile over the AC magnitude sum of its
/// orthonormal transform: the unnormalised 8x8 (4x4) Walsh-Hadamard
/// transform is 8 (4) times the orthonormal one, and the SATD kernel divides
/// by 4 (2).
const HADAMARD_TO_ORTHONORMAL: f32 = 2.0;

/// Edge of the larger energy tile (blocks are split into tiles no larger
/// than this).
const TILE: usize = 8;
/// Edge of the energy tile where a block edge is below [`TILE`].
const SMALL_TILE: usize = 4;
/// The 4x4 SATD kernel's normalisation, `(Σ|H| + 1) >> 1`, applied to the
/// DC coefficient (the tile's sum) so it can be taken off the SATD.
const SMALL_TILE_NORM_SHIFT: u32 = 1;

/// SVT-AV1's `get_effective_ac_bias` factors: key frames, then temporal
/// layers 0, 1 and 2; deeper layers take the full strength. Frames more
/// frames predict from keep more fidelity.
const KEY_FACTOR: f32 = 0.3;
const LAYER_FACTORS: [f32; 3] = [0.6, 0.8, 0.9];

/// A zero block for the SATD and SAD kernels to measure a 4x4 tile's own
/// coefficients against.
static ZEROS: [u8; SMALL_TILE * SMALL_TILE] = [0; SMALL_TILE * SMALL_TILE];

/// The texture-energy term of one frame: its strength after the frame's
/// factor. `None` from [`Self::for_frame`] while `psy.rd_strength` is 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsyRd {
    strength: f32,
}

impl PsyRd {
    /// The term for a key frame (`key`) or a frame of temporal layer
    /// `layer`, if `params` turn it on.
    #[must_use]
    pub fn for_frame(params: &PsyParams, key: bool, layer: u8) -> Option<Self> {
        let factor = if key {
            KEY_FACTOR
        } else {
            LAYER_FACTORS
                .get(usize::from(layer))
                .copied()
                .unwrap_or(1.0)
        };
        (params.rd_strength > 0.0).then_some(Self {
            strength: params.rd_strength * factor,
        })
    }

    /// The penalty, in squared-error units, of the reconstruction of
    /// `block` in `recon` against `source` (luma; the part inside both
    /// pictures).
    #[must_use]
    pub fn penalty(
        &self,
        dsp: &Dsp,
        (source, recon): (&Source<'_>, &Picture),
        block: &Block,
        cache: &mut SourceEnergies,
    ) -> f32 {
        let (source, recon) = (
            source.plane(PlaneIndex::Y),
            recon.plane(PlaneIndex::Y).view(),
        );
        let width = block
            .width()
            .min(source.width().saturating_sub(block.x))
            .min(recon.width().saturating_sub(block.x));
        let height = block
            .height()
            .min(source.height().saturating_sub(block.y))
            .min(recon.height().saturating_sub(block.y));
        let (Some(source), Some(recon)) = (
            source.region(block.x, block.y, width, height),
            recon.sub_view(block.x, block.y, width, height),
        ) else {
            return 0.0;
        };
        // The tile follows the block's shape, as SVT-AV1's (and the SATD
        // kernel's own) rule: 8x8 unless an edge of the block is below 8.
        let tile = if block.width() >= TILE && block.height() >= TILE {
            TILE
        } else {
            SMALL_TILE
        };
        self.cached_view_penalty(dsp, tile, (block.x, block.y), (&source, &recon), cache)
    }

    /// [`Self::view_penalty`] of the reconstruction `recon` of the source
    /// block at `origin`, with the source's tile energies taken from `cache`
    /// (computed on the first candidate priced against this block, kept for
    /// the rest: every candidate of a block shares its source). The caller
    /// clears the cache when the source picture changes (each frame).
    #[must_use]
    pub fn cached_view_penalty(
        &self,
        dsp: &Dsp,
        tile: usize,
        origin: (usize, usize),
        (source, recon): (&PlaneView<'_>, &PlaneView<'_>),
        cache: &mut SourceEnergies,
    ) -> f32 {
        let key = (origin.0, origin.1, source.width(), source.height(), tile);
        if cache.key != Some(key) {
            cache.key = Some(key);
            tile_energies(dsp, tile, source, &mut cache.energies);
        }
        self.strength * gap_against(dsp, tile, &cache.energies, recon) as f32
    }

    /// The penalty of a transform block's reconstruction measured on its
    /// coefficients, for a backend that prices candidates in its transform
    /// domain (`CodecBackend::final_coded_cost` without a sample
    /// reconstruction): `source_ac` and `recon_ac` are the summed magnitudes
    /// of the block's AC coefficients ([`ac_magnitude`]) of the source
    /// residual's transform and of its dequantised levels, and `amplitude`
    /// the sample amplitude of one coefficient unit (the square root of the
    /// codec's factor from squared coefficient error to sample SSE).
    ///
    /// Why it matches [`Self::penalty`]: for an orthonormal transform the
    /// tile energy there (normalised Hadamard AC sum) is
    /// [`HADAMARD_TO_ORTHONORMAL`] times the orthonormal coefficients' AC
    /// magnitude sum, on 8x8 and 4x4 tiles alike; the codec's DCT stands in
    /// for the Hadamard transform, and the prediction is the same on both
    /// sides, so the source residual's and the reconstruction's coefficients
    /// differ exactly as source and reconstruction do. One gap per transform
    /// block, where [`Self::penalty`] takes one per 8x8 tile.
    #[must_use]
    pub fn coefficient_penalty(&self, source_ac: u64, recon_ac: u64, amplitude: f32) -> f32 {
        self.strength * HADAMARD_TO_ORTHONORMAL * amplitude * source_ac.abs_diff(recon_ac) as f32
    }

    /// The penalty of the reconstruction `recon` of the `source` block
    /// (equal sizes) on `tile`-square tiles (8, or 4 where a block edge is
    /// below 8): for a backend that prices a candidate from its own
    /// reconstruction buffer (`CodecBackend::final_coded_cost`).
    #[must_use]
    pub fn view_penalty(
        &self,
        dsp: &Dsp,
        tile: usize,
        source: &PlaneView<'_>,
        recon: &PlaneView<'_>,
    ) -> f32 {
        self.strength * energy_gap(dsp, tile, source, recon) as f32
    }
}

/// The summed magnitudes of `coefficients` without the DC one at `dc`
/// (raster index): a transform block's AC energy for
/// [`PsyRd::coefficient_penalty`].
#[must_use]
pub fn ac_magnitude<C: Copy + Into<i64>>(coefficients: &[C], dc: usize) -> u64 {
    let total: u64 = coefficients.iter().map(|&c| c.into().unsigned_abs()).sum();
    total - coefficients.get(dc).map_or(0, |&c| c.into().unsigned_abs())
}

/// The source tile energies of the block last priced, for
/// [`PsyRd::cached_view_penalty`]. Empty by default; [`Self::clear`] at each
/// new source picture.
#[derive(Debug, Clone, Default)]
pub struct SourceEnergies {
    /// Origin, size and tile edge of the block the energies belong to.
    key: Option<(usize, usize, usize, usize, usize)>,
    /// Its tiles' energies, row by row.
    energies: Vec<u32>,
}

impl SourceEnergies {
    /// Forget the cached block (a new source picture).
    pub fn clear(&mut self) {
        self.key = None;
    }
}

/// Tiles per edge of the largest region one energy pass measures: 64 tiles,
/// a 64x64 region of 8x8 tiles (one AC energy kernel call) or 32x32 of 4x4.
const REGION_TILES_PER_EDGE: usize = 8;
/// The energies of one region's tiles.
type RegionEnergies = [u32; REGION_TILES_PER_EDGE * REGION_TILES_PER_EDGE];

/// The regions (origin and size, whole tiles) that cover the whole
/// `tile`-square tiles of a `width` x `height` view (a picture-edge remainder
/// smaller than a tile is left out). Source and reconstruction of a block
/// visit the same regions, and each region's tiles in raster order, so
/// their energies pair up tile by tile.
fn regions(tile: usize, (width, height): (usize, usize)) -> impl Iterator<Item = [usize; 4]> {
    let edge = tile * REGION_TILES_PER_EDGE;
    let (w, h) = (width / tile * tile, height / tile * tile);
    (0..h).step_by(edge).flat_map(move |y| {
        (0..w)
            .step_by(edge)
            .map(move |x| [x, y, edge.min(w - x), edge.min(h - y)])
    })
}

/// The energies of the tiles of `region` of `view`, in raster order: one AC
/// energy kernel call on 8x8 tiles, the SATD and SAD kernels per 4x4 tile.
fn region_energies<'e>(
    dsp: &Dsp,
    tile: usize,
    view: &PlaneView<'_>,
    [x, y, w, h]: [usize; 4],
    out: &'e mut RegionEnergies,
) -> &'e [u32] {
    let region = view
        .sub_view(x, y, w, h)
        .expect("regions lie inside the view");
    let count = (w / tile) * (h / tile);
    let out = &mut out[..count];
    if tile == TILE {
        dsp.ac_energy_8x8_tiles(&region, out);
    } else {
        let columns = w / tile;
        for (i, energy) in out.iter_mut().enumerate() {
            let small = region
                .sub_view((i % columns) * tile, (i / columns) * tile, tile, tile)
                .expect("whole tiles lie inside the region");
            *energy = small_tile_energy(dsp, &small);
        }
    }
    out
}

/// `Σ |a_i − b_i|` over paired tile energies.
fn summed_gap(a: &[u32], b: &[u32]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| u64::from(a.abs_diff(b)))
        .sum()
}

/// The tile energies of `view` into `out` (replaced), region by region.
fn tile_energies(dsp: &Dsp, tile: usize, view: &PlaneView<'_>, out: &mut Vec<u32>) {
    let mut energies: RegionEnergies = [0; _];
    out.clear();
    for region in regions(tile, (view.width(), view.height())) {
        out.extend_from_slice(region_energies(dsp, tile, view, region, &mut energies));
    }
}

/// `Σ_tiles |E_source − E(recon)|` with the source's tile energies given
/// ([`tile_energies`] of a view of the same size).
fn gap_against(dsp: &Dsp, tile: usize, source: &[u32], recon: &PlaneView<'_>) -> u64 {
    let mut energies: RegionEnergies = [0; _];
    let mut start = 0;
    let mut gap = 0;
    for region in regions(tile, (recon.width(), recon.height())) {
        let recon = region_energies(dsp, tile, recon, region, &mut energies);
        gap += summed_gap(&source[start..], recon);
        start += recon.len();
    }
    gap
}

/// `Σ_tiles |E(a) − E(b)|` over the whole `tile`-square tiles of `a` and
/// `b` (equal sizes), region by region with nothing kept.
fn energy_gap(dsp: &Dsp, tile: usize, a: &PlaneView<'_>, b: &PlaneView<'_>) -> u64 {
    let mut energies: [RegionEnergies; 2] = [[0; _]; 2];
    let [first, second] = &mut energies;
    regions(tile, (a.width(), a.height()))
        .map(|region| {
            summed_gap(
                region_energies(dsp, tile, a, region, first),
                region_energies(dsp, tile, b, region, second),
            )
        })
        .sum()
}

/// A 4x4 tile's texture energy: its normalised SATD against zero (the sum
/// of its absolute Hadamard coefficients) less its DC coefficient (its sum,
/// the SAD against zero) on the same scale, rounded as the SATD is. (The
/// 8x8 tiles' is one kernel, `Dsp::ac_energy_8x8_tiles`.)
fn small_tile_energy(dsp: &Dsp, tile: &PlaneView<'_>) -> u32 {
    let size = BlockSize::new(SMALL_TILE, SMALL_TILE).expect("4x4 is a kernel size");
    let zeros = PlaneView::new(&ZEROS, SMALL_TILE, SMALL_TILE, SMALL_TILE)
        .expect("the zero block covers a tile");
    let dc =
        (dsp.sad(size, tile, &zeros) + (1 << (SMALL_TILE_NORM_SHIFT - 1))) >> SMALL_TILE_NORM_SHIFT;
    dsp.satd(size, tile, &zeros).saturating_sub(dc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(samples: &[u8], side: usize) -> PlaneView<'_> {
        PlaneView::new(samples, side, side, side).unwrap()
    }

    #[test]
    fn a_flat_block_has_no_energy() {
        let dsp = Dsp::new();
        let flat = [90u8; 24 * 24];
        let mut energies = Vec::new();
        for tile in [TILE, SMALL_TILE] {
            tile_energies(&dsp, tile, &view(&flat, 24), &mut energies);
            assert_eq!(energies.len(), (24 / tile) * (24 / tile));
            assert!(energies.iter().all(|&e| e == 0));
        }
    }

    #[test]
    fn energies_pair_up_across_regions() {
        // A 72x72 view: one 64x64 region, its right and bottom strips and
        // the corner, so the gap pairs source and reconstruction tiles
        // across several kernel calls.
        let dsp = Dsp::new();
        let texture: Vec<u8> = (0..72 * 72).map(|i| (i * 37 % 199) as u8).collect();
        let flat = [128u8; 72 * 72];
        let mut energies = Vec::new();
        tile_energies(&dsp, TILE, &view(&texture, 72), &mut energies);
        assert_eq!(energies.len(), 81);
        let total: u64 = energies.iter().map(|&e| u64::from(e)).sum();
        assert_eq!(gap_against(&dsp, TILE, &energies, &view(&flat, 72)), total);
        assert_eq!(
            energy_gap(&dsp, TILE, &view(&texture, 72), &view(&flat, 72)),
            total
        );
        assert_eq!(gap_against(&dsp, TILE, &energies, &view(&texture, 72)), 0);
    }

    #[test]
    fn the_gap_counts_lost_texture_but_not_brightness() {
        let dsp = Dsp::new();
        // A checkerboard of 100/120 against flat 110: same mean, texture
        // lost; against flat 200, the brightness change adds nothing.
        let checker: Vec<u8> = (0..256)
            .map(|i| if (i + i / 16) % 2 == 0 { 100 } else { 120 })
            .collect();
        let flat = [110u8; 256];
        let bright = [200u8; 256];
        let lost = energy_gap(&dsp, 8, &view(&checker, 16), &view(&flat, 16));
        assert!(lost > 0);
        assert_eq!(
            energy_gap(&dsp, 8, &view(&checker, 16), &view(&bright, 16)),
            lost
        );
        assert_eq!(
            energy_gap(&dsp, 8, &view(&checker, 16), &view(&checker, 16)),
            0
        );
    }

    #[test]
    fn coefficient_energy_leaves_out_the_dc() {
        assert_eq!(ac_magnitude(&[100i16, -3, 4, 0], 0), 7);
        let psy = PsyRd { strength: 1.0 };
        assert_eq!(psy.coefficient_penalty(7, 3, 0.5), 4.0);
    }

    #[test]
    fn strength_falls_on_frames_others_predict_from() {
        let mut params = PsyParams::default();
        assert_eq!(PsyRd::for_frame(&params, false, 3), None);
        params.rd_strength = 1.0;
        assert_eq!(
            PsyRd::for_frame(&params, true, 0).unwrap().strength,
            KEY_FACTOR
        );
        assert_eq!(PsyRd::for_frame(&params, false, 0).unwrap().strength, 0.6);
        assert_eq!(PsyRd::for_frame(&params, false, 5).unwrap().strength, 1.0);
    }
}
