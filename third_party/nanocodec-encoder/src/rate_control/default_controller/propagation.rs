//! Layer propagation composed into the default controller's block map
//! (`rate_control/block_terms/propagation.rs`): planned on every analysed
//! picture from the interface's facts (its id, temporal id, cadence place,
//! the key schedule and the controller's ladder and cadence span), fed the
//! kept coding's leaves with their survival shares
//! (`Measurements::leaf_survival`), and composed with the reuse offsets as
//! the block planner composes them (`aq.rs` `BlockAq::plan`: each term
//! pooled on the codec's squares on its own, the propagation's rounded to
//! `layers.propagation_grid`, then summed). It keeps the order and inputs
//! the encoder's own block planning used (`Encoder::plan_blocks`, its frame
//! end), so that it codes what selector 0 coded before the old rate-control
//! path was deleted (2026-12-08).
//!
//! One intended difference: on a RE-CODED picture the old path read each
//! leaf's carry as the DISCARDED first coding measured it (the replay
//! keeps the recorded share, `decision_replay.rs`), the interface the kept
//! coding's survival (a residual the re-code quantized away survives
//! whole; a residual where the first coding had none is unmeasured and
//! carries nothing). Parity is therefore exact except from the first
//! period measured over a re-coded picture on.
//!
//! Measured (2026-12-07; selector 4 against 0, reuse, first-key refinement
//! and this term on both, in-frame steering, key AQ, base-MC and the
//! start-up look-ahead off on both; 3 clips x CBR 300 kbps/key 300 and
//! 1200/20 x flat and L1T3): 1 s buffer, 90 pictures, 72/72 streams
//! identical over the six codecs; 300 ms buffer, 150 pictures, AV1/AV2/VVC
//! 29/36, five of the seven first differing at the first cadence base after
//! a re-coded picture, two (AV2, key 20, also with this term off) after a
//! prekey hold, whose picture the old path planned without its offsets and
//! whose realised offsets the encoder's inheritance then does not read;
//! with both read alike in selector 0 (a scratch build) 36/36.

use crate::rate_control::api::{FrameKind, FrameParams, KeptStats, PictureCells, PictureRole};
use crate::rate_control::block_terms::pool::{add_pooled_term, add_term};
use crate::rate_control::block_terms::propagation::{
    CarriedLeaf, Period, Propagation, PropagationFrame,
};

/// log2 of a cell's side, luma samples (a codec without block quantizers
/// pools nothing).
const CELL_LOG2: u8 = 3;

/// The port's propagation term and the facts it is planned from that the
/// interface does not carry per picture.
#[derive(Debug, Clone)]
pub(crate) struct DefaultPropagation {
    term: Propagation,
    /// QP-unit grid the pooled offsets are rounded to
    /// (`layers.propagation_grid`, 0: none).
    grid: f64,
    /// Seconds before a scheduled key in which no offsets are planned
    /// (`rate.prekey_quiet`; the term applies it with
    /// `layers.propagation_prekey`).
    prekey_quiet: f64,
    /// Pooling scratch, one sum per square of a band.
    sums: Vec<f64>,
}

/// Where a picture sits for the term, as the controller places it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Place {
    /// Which pictures open a period.
    pub opens: Opens,
    /// The room above the period's base quantizer: on a picture that opens a
    /// period, QP units from it to the coarsest picture of its period (the
    /// ladder's top-layer offset, plus the base layer's cadence boost on a
    /// layered cadence base; the cadence's base-to-leaf span on a flat
    /// stream, `Encoder::propagation_role`).
    pub top_offset: f64,
    /// The input's frame rate at this picture: the inverse of its interval
    /// (`LevelEngine::set_frame_interval`), the nominal rate when untimed.
    pub fps: f64,
}

/// Which pictures open a propagation period: those the quantizer pattern
/// codes finest, so that a period runs from one boosted picture to the next
/// and counts every picture between that predicts, directly or through
/// others, from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Opens {
    /// A flat stream: the QP cadence's base pictures
    /// (`FrameParams::cadence`).
    FlatCadence,
    /// A layered stream whose base layer takes no cadence
    /// (`layers.base_cadence` 0): every base-layer picture, all coded alike.
    BaseLayer,
    /// A layered stream whose base layer takes the cadence: its cadence
    /// bases (the boosted anchors; `true` on one). The base-layer pictures
    /// between are chained through, as a flat cycle's pictures are, and the
    /// upper layers' carries counted (they refresh no slot, so nothing
    /// chains through them). Opening a period at every base-layer picture
    /// instead closed it after the one disposable picture that followed:
    /// the share measured what a picture nothing predicts from carried,
    /// never what the next base-layer pictures carried, and the boosted
    /// anchor was priced like the others (AV1 medium, forced L1T2: the term
    /// gave flat 1.7 % and the layered stream 0.4 %,
    /// docs/handoff/unified-structure.md).
    LayeredCadence(bool),
}

impl DefaultPropagation {
    /// `term` with its pooled offsets rounded to `grid` QP units and the
    /// prekey run-up `prekey_quiet` seconds.
    pub(crate) fn new(term: Propagation, grid: f64, prekey_quiet: f64) -> Self {
        Self {
            term,
            grid,
            prekey_quiet,
            sums: Vec::new(),
        }
    }

    /// Plan analysed picture `frame` (one with the analysis' still map: the
    /// term reads it, so plans only those) at `place`.
    pub(crate) fn plan(&mut self, frame: &FrameParams<'_>, place: Place) {
        let Some(cells) = frame.blocks.filter(|cells| cells.still_runs.is_some()) else {
            return;
        };
        let (period, layer) = match place.opens {
            Opens::BaseLayer => (Period::Layered, frame.temporal),
            Opens::LayeredCadence(anchor) => (Period::Layered, u8::from(!anchor)),
            Opens::FlatCadence => match frame.cadence {
                Some(cadence) => (Period::Cadence, u8::from(cadence.role != PictureRole::Base)),
                None => (Period::None, 1),
            },
        };
        let window = self.prekey_quiet * place.fps;
        let before_key = window > 0.
            && frame
                .frames_to_next_key
                .is_some_and(|frames| f64::from(frames) <= window);
        self.term.plan(&PropagationFrame {
            picture: frame.ids.picture,
            key: frame.kind == FrameKind::Key,
            period,
            layer,
            top_offset: place.top_offset,
            before_key,
            grid: (cells.grid.cols, cells.grid.rows),
            refreshes: frame.referenced,
        });
    }

    /// Compose the picture's map as the block planner does (`BlockAq::plan`) when the
    /// term has offsets on `cells`' grid: into `composed` (holding the
    /// variance map, or empty), the reuse offsets `reuse` (if any is not 0)
    /// pooled on the codec's squares, then the term's pooled and rounded.
    /// False (and `composed` untouched) where the term has none.
    pub(crate) fn compose(
        &mut self,
        cells: &PictureCells<'_>,
        reuse: &[f64],
        (composed, scratch): (&mut Vec<f64>, &mut Vec<f64>),
    ) -> bool {
        let n = cells.grid.len();
        let Some(layer) = self
            .term
            .offsets()
            .filter(|layer| layer.len() == n && layer.iter().any(|&offset| offset != 0.))
        else {
            return false;
        };
        let unit_log2 = cells
            .block_quantizers
            .map_or(CELL_LOG2, |grid| grid.side_log2);
        let grid = (cells.grid.cols, unit_log2);
        if reuse.len() == n && reuse.iter().any(|&offset| offset != 0.) {
            add_term((composed, scratch), reuse, grid, 0.);
        }
        add_pooled_term((composed, &mut self.sums), layer, grid, self.grid);
        true
    }

    /// Fold in the kept picture `stats` describes: its leaves' carries as
    /// the interface reports them.
    pub(crate) fn kept(&mut self, stats: &KeptStats<'_>) {
        if let Some(leaves) = stats.prediction {
            let carried = leaves.iter().filter_map(|leaf| CarriedLeaf::of_kept(&leaf));
            self.term.observe(leaves.ids, carried);
        }
    }
}
