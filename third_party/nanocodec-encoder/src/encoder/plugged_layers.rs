//! The layer rows a plugged rate controller is configured with
//! (`RateConfig::layers`): one row per (spatial, temporal) operating point
//! in use, at the encoder's intended split of the rate. Pure functions of
//! the stream's layout, so the rows of every structure (flat, L1T2, L1T3,
//! and each spatial layer's temporal layers) are built and tested in one
//! place (`plugged_rate.rs` calls them).

use super::Encoder;
use crate::backend::CodecBackend;
use crate::rate_control::api::LayerBudget;
use crate::spatial::{MAX_SPATIAL_LAYERS, decimated_enhancement_temporal_id};

/// Bits per picture of each temporal layer, relative to the top layer's:
/// the rate controller's measured means on main (bytes per picture T0 :
/// T1 : T2 about 8.5 : 2 : 1 in L1T3, cumulative about 68 / 84 / 100 %;
/// T0 : T1 about 8.4 : 1 in L1T2, cumulative about 89 / 100 %). An even
/// split per picture left the base layer coarser than the top (T0 4 QP
/// coarser than T2, 1.8-2.7 dB lost on layered streams).
const L1T2_PICTURE_WEIGHTS: [f64; 2] = [8.4, 1.];
const L1T3_PICTURE_WEIGHTS: [f64; 3] = [8.5, 2., 1.];
/// A flat stream: its one layer.
const FLAT_PICTURE_WEIGHTS: [f64; 1] = [1.];

/// The per-picture weights of each temporal layer of a `layers`-layer
/// structure (`structure::MAX_TEMPORAL_LAYERS` is 3).
fn picture_weights(layers: u8) -> &'static [f64] {
    match layers {
        2 => &L1T2_PICTURE_WEIGHTS,
        3 => &L1T3_PICTURE_WEIGHTS,
        _ => &FLAT_PICTURE_WEIGHTS,
    }
}

/// One spatial layer's (or a single-layer stream's) temporal structure, as
/// its rows describe it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TemporalRows {
    /// The spatial layer id.
    pub(super) spatial: u8,
    /// Its coded picture width and height, luma samples.
    pub(super) size: (usize, usize),
    /// Its share of the rate, bits per second (all its temporal layers).
    pub(super) bps: u64,
    /// Its pictures per second (all its temporal layers).
    pub(super) fps: f64,
    /// Its temporal layers (1 to 3, dyadic).
    pub(super) layers: u8,
    /// The temporal id its top layer's pictures are signalled with (an
    /// L1T2 mini-GOP of a three-layer stream codes its leaf as T2; a
    /// decimated enhancement layer takes the id of the base pictures it
    /// is coded beside).
    pub(super) top_id: u8,
}

impl TemporalRows {
    /// One row per temporal layer, cumulative in temporal id: the bits at
    /// the [`picture_weights`] split, the pictures at the dyadic fractions
    /// (each layer below the top at half the rate of the layers above it
    /// together: 7.5 / 15 / 30 at 30 fps in L1T3).
    pub(super) fn rows(self) -> impl Iterator<Item = LayerBudget> {
        let weights = picture_weights(self.layers);
        // Pictures of each layer per dyadic period: one T0, then 2^(t-1).
        let pictures = |t: u8| {
            if t == 0 {
                1.
            } else {
                f64::from(1u32 << (t - 1))
            }
        };
        let period: f64 = (0..self.layers).map(pictures).sum();
        let bytes = move |t: u8| weights[usize::from(t)] * pictures(t);
        let total: f64 = (0..self.layers).map(bytes).sum();
        let mut cumulative = (0., 0.);
        (0..self.layers).map(move |temporal| {
            cumulative.0 += bytes(temporal) / total;
            cumulative.1 += pictures(temporal) / period;
            LayerBudget {
                spatial: self.spatial,
                temporal: if temporal + 1 == self.layers {
                    self.top_id
                } else {
                    temporal
                },
                width: self.size.0,
                height: self.size.1,
                cumulative_temporal_bps: (self.bps as f64 * cumulative.0).round() as u64,
                cumulative_fps: self.fps * cumulative.1,
                step_range: None,
            }
        })
    }
}

/// A spatial stream's layout, as its rows describe it (`spatial.rs`
/// `SpatialConfig`).
#[derive(Clone, Copy, Debug)]
pub(super) struct SpatialLayout<'a> {
    /// Each spatial layer's share of the rate (lower layers capped, the top
    /// the rest: `SpatialConfig::layer_rate_shares`).
    pub(super) shares: &'a [f64],
    /// Each spatial layer's coded picture width and height, luma samples.
    pub(super) sizes: &'a [(usize, usize)],
    /// Temporal layers of the pattern each spatial layer is coding (its
    /// own: an adaptive structure decides each layer's pattern apart), and
    /// of the stream as signalled: a pattern of fewer layers than the stream
    /// codes its top as the stream's top id, as a single-layer stream's
    /// ([`TemporalRows::top_id`]).
    pub(super) temporal_layers: &'a [u8],
    pub(super) stream_temporal_layers: u8,
    /// `S1` of a two-layer stream is coded on every `enhancement_interval`-th
    /// input, with one temporal layer, signalled as `decimated_temporal_id`.
    pub(super) enhancement_interval: u32,
    pub(super) decimated_temporal_id: u8,
}

/// Each spatial layer's bits per second of `target_bps`, exclusive: the
/// lower layers `round(target * share)` (at least 1, leaving 1 for each
/// layer above), the top layer the exact remainder, so they sum to the
/// target (`spatial::split_rate_control`'s split).
pub(super) fn exclusive_layer_bps(target_bps: u64, shares: &[f64]) -> Vec<u64> {
    let mut remaining = target_bps;
    let top = shares.len().saturating_sub(1);
    shares
        .iter()
        .enumerate()
        .map(|(s, &share)| {
            let layers_above = (top - s) as u64;
            let bps = if layers_above == 0 {
                remaining
            } else {
                ((target_bps as f64 * share).round() as u64)
                    .clamp(1, remaining.saturating_sub(layers_above).max(1))
            };
            remaining = remaining.saturating_sub(bps);
            bps
        })
        .collect()
}

/// The rows of a spatial stream coded at `target_bps` and `fps` inputs per
/// second: each spatial layer's exclusive share ([`exclusive_layer_bps`]),
/// its picture rate (a decimated `S1` at `fps / interval`, applied before
/// the temporal fractions), and its temporal layers' cumulative rows
/// ([`TemporalRows::rows`]). The top temporal rows of all spatial layers
/// sum to the target.
pub(super) fn spatial_rows(
    target_bps: u64,
    fps: f64,
    layout: &SpatialLayout<'_>,
) -> Vec<LayerBudget> {
    let bps = exclusive_layer_bps(target_bps, layout.shares);
    let two_layer = layout.shares.len() == 2;
    bps.into_iter()
        .zip(layout.sizes)
        .enumerate()
        .flat_map(|(s, (bps, &size))| {
            let decimated = s == 1 && two_layer && layout.enhancement_interval > 1;
            let (fps, layers, top_id) = if decimated {
                let interval = f64::from(layout.enhancement_interval);
                (fps / interval, 1, layout.decimated_temporal_id)
            } else {
                let layers = layout.temporal_layers[s].max(1);
                let top_id = if layers > 1 {
                    layout.stream_temporal_layers.max(layers) - 1
                } else {
                    0
                };
                (fps, layers, top_id)
            };
            TemporalRows {
                spatial: s as u8,
                size,
                bps,
                fps,
                layers,
                top_id,
            }
            .rows()
        })
        .collect()
}

impl<B: CodecBackend> Encoder<B> {
    /// The rows of the stream's spatial layers at `target_bps`, each coding
    /// the pattern of `patterns` temporal layers (`None`: the stream's
    /// configured count) ([`spatial_rows`]); `None` for a single-layer
    /// stream.
    pub(super) fn plugged_spatial_rows(
        &self,
        target_bps: u64,
        patterns: Option<[u8; MAX_SPATIAL_LAYERS]>,
    ) -> Option<Vec<LayerBudget>> {
        let config = &self.spatial.as_ref()?.config;
        let patterns = patterns.unwrap_or([config.temporal_layers; MAX_SPATIAL_LAYERS]);
        let layout = SpatialLayout {
            shares: &config.layer_rate_shares,
            sizes: &config.layer_sizes,
            temporal_layers: &patterns,
            stream_temporal_layers: config.temporal_layers,
            enhancement_interval: config.enhancement_interval,
            decimated_temporal_id: decimated_enhancement_temporal_id(
                config.temporal_layers,
                config.enhancement_interval,
                config.inter_layer.active_on_inter_unit(),
            ),
        };
        Some(spatial_rows(target_bps, self.nominal_fps(), &layout))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FPS: f64 = 30.;
    const TARGET: u64 = 1_000_000;

    /// Temporal layers of every spatial layer's pattern, by count.
    const PATTERNS: [[u8; 3]; 4] = [[0; 3], [1; 3], [2; 3], [3; 3]];

    fn layout(shares: &[f64], temporal_layers: u8, interval: u32) -> SpatialLayout<'_> {
        const SIZES: [(usize, usize); 3] = [(320, 180), (640, 360), (1280, 720)];
        SpatialLayout {
            shares,
            sizes: &SIZES[3 - shares.len()..],
            temporal_layers: &PATTERNS[usize::from(temporal_layers)],
            stream_temporal_layers: temporal_layers,
            enhancement_interval: interval,
            decimated_temporal_id: 0,
        }
    }

    /// (spatial, temporal, bps, fps) of each row.
    fn summary(rows: &[LayerBudget]) -> Vec<(u8, u8, u64, f64)> {
        rows.iter()
            .map(|r| {
                (
                    r.spatial,
                    r.temporal,
                    r.cumulative_temporal_bps,
                    r.cumulative_fps,
                )
            })
            .collect()
    }

    /// The top row of each spatial layer, which together sum to the target.
    fn tops(rows: &[LayerBudget]) -> u64 {
        rows.iter()
            .filter(|r| {
                !rows
                    .iter()
                    .any(|o| o.spatial == r.spatial && o.temporal > r.temporal)
            })
            .map(|r| r.cumulative_temporal_bps)
            .sum()
    }

    #[test]
    fn l2t1_splits_the_target_by_share_one_row_per_layer() {
        let rows = spatial_rows(TARGET, FPS, &layout(&[0.3, 0.7], 1, 1));
        assert_eq!(summary(&rows), [(0, 0, 300_000, FPS), (1, 0, 700_000, FPS)]);
        assert_eq!(rows[1].size(), (1280, 720));
    }

    #[test]
    fn l2t3_rows_are_cumulative_in_temporal_id_within_each_spatial_layer() {
        let rows = spatial_rows(TARGET, FPS, &layout(&[0.3, 0.7], 3, 1));
        let fps: Vec<f64> = rows.iter().map(|r| r.cumulative_fps).collect();
        assert_eq!(fps, [7.5, 15., 30., 7.5, 15., 30.]);
        assert_eq!(tops(&rows), TARGET);
        // Every temporal layer of every spatial layer has positive
        // exclusive bits and pictures (what a controller budgets from).
        for pair in rows.windows(2).filter(|p| p[0].spatial == p[1].spatial) {
            assert!(pair[1].cumulative_temporal_bps > pair[0].cumulative_temporal_bps);
            assert!(pair[1].cumulative_fps > pair[0].cumulative_fps);
        }
    }

    #[test]
    fn l3t3_rows_cover_every_operating_point_and_sum_to_the_target() {
        let rows = spatial_rows(TARGET, FPS, &layout(&[0.15, 0.3, 0.55], 3, 1));
        assert_eq!(rows.len(), 9);
        let ids: Vec<(u8, u8)> = rows.iter().map(|r| (r.spatial, r.temporal)).collect();
        assert_eq!(
            ids,
            [
                (0, 0),
                (0, 1),
                (0, 2),
                (1, 0),
                (1, 1),
                (1, 2),
                (2, 0),
                (2, 1),
                (2, 2)
            ]
        );
        let fps: Vec<f64> = rows.iter().map(|r| r.cumulative_fps).collect();
        assert_eq!(fps, [7.5, 15., 30., 7.5, 15., 30., 7.5, 15., 30.]);
        assert_eq!(tops(&rows), TARGET);
        // The L1T3 split within a layer: T0 68 % of the layer's bits.
        let base = rows[0].cumulative_temporal_bps as f64 / rows[2].cumulative_temporal_bps as f64;
        assert!((base - 8.5 / 12.5).abs() < 1e-3, "{base}");
    }

    #[test]
    fn a_decimated_enhancement_has_one_row_at_its_own_picture_rate() {
        let layout = SpatialLayout {
            decimated_temporal_id: 1,
            ..layout(&[0.5, 0.5], 3, 2)
        };
        let rows = spatial_rows(TARGET, FPS, &layout);
        // The decimation applies before the temporal fractions: the base
        // keeps its three rows, S1 one row at 15 fps, signalled as T1.
        assert_eq!(summary(&rows)[3..], [(1, 1, 500_000, FPS / 2.)]);
        assert_eq!(rows.len(), 4);
        assert_eq!(tops(&rows), TARGET);
    }

    #[test]
    fn each_layer_takes_its_own_patterns_rows_at_the_streams_top_id() {
        // An L2T3 stream whose S0 codes an L1T2 stretch while S1 stays
        // flat: S0 two rows (the top signalled as T2, at the full rate), S1
        // one row at its own full picture rate.
        let rows = spatial_rows(
            TARGET,
            FPS,
            &SpatialLayout {
                temporal_layers: &[2, 1],
                ..layout(&[0.3, 0.7], 3, 1)
            },
        );
        let summary: Vec<(u8, u8, f64)> = rows
            .iter()
            .map(|r| (r.spatial, r.temporal, r.cumulative_fps))
            .collect();
        assert_eq!(summary, [(0, 0, FPS / 2.), (0, 2, FPS), (1, 0, FPS)]);
    }

    #[test]
    fn the_exclusive_split_leaves_each_layer_at_least_one_bit_per_second() {
        assert_eq!(exclusive_layer_bps(3, &[0.9, 0.05, 0.05]), [1, 1, 1]);
        assert_eq!(
            exclusive_layer_bps(1000, &[0.25, 0.25, 0.5]),
            [250, 250, 500]
        );
    }
}
