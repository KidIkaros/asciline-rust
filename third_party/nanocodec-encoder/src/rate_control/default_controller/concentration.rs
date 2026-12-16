//! Base-MC concentration and key AQ composed into the default controller's block
//! map (`rate_control/block_terms/base_mc.rs`, `key_aq.rs`). Base-MC is planned from the interface's
//! facts (each cell's variance sum and scene motion, the picture's camera
//! motion), on inter cadence base pictures after the first-key
//! refinement's, its centred map added to the map planned so far, as the
//! shared core composes it (`block_terms/concentration.rs`),
//! before the step is selected; its effect on the level is read from the
//! composed map. Key AQ is planned the same way on keys
//! after the first (`Encoder::plan_blocks`, `BlockAq::apply_periodic_key_aq`),
//! from each cell's variance sum, zero-vector SAD against the reference's
//! reconstruction and still run, and the camera motion of the picture
//! before the key, which the port keeps.
//!
//! Known gap: which pictures are the encoder's tool-cadence base pictures
//! (`Encoder::is_cadence_base`: temporal layer 0 on a layered stream, every
//! `decision.base_period`th picture on a flat one) is an encoder fact the
//! interface does not carry per picture (`FrameParams::cadence` is the rate
//! cadence, with its own period and origin); today only the port knows it,
//! from its construction arguments. A general controller needs to be told.

use super::layer::{Layer, MapSource};
use crate::rate_control::Complexity;
use crate::rate_control::api::{FrameKind, FrameParams, Grid8, PictureCells};
use crate::rate_control::block_terms::base_mc::{BASE_MC_FIRST_FRAME, BaseMcConcentration};
use crate::rate_control::block_terms::concentration::Bounds;
use crate::rate_control::block_terms::first_key::RefineCell;
use crate::rate_control::block_terms::key_aq::{KeyAq, MAX_COARSER_QP, PersistenceCell};
use crate::rate_control::block_terms::pool::pool_squares;
use crate::rate_control::block_terms::price::effective_block_offset;

/// The port's concentration terms and the settings they are planned with
/// that the interface does not carry.
#[derive(Debug, Clone)]
pub(crate) struct DefaultConcentration {
    /// `rate.base_mc_aq_qp` and `rate.key_aq_qp`, QP units (0: off).
    base_mc_qp: f64,
    key_aq_qp: f64,
    /// `rate.aq_max_offset`, QP units: the most a cell goes either way.
    max_offset: f64,
    /// The grid the offsets are rounded to on a codec with few offsets a
    /// picture (`aq.rs` `heuristic_offset_step`).
    offset_step: Option<f64>,
    /// `decision.base_period`: a flat stream's tool-cadence base period.
    base_period: u64,
    base_mc: BaseMcConcentration,
    key_aq: KeyAq,
    /// The camera motion of the last picture that measured one (px/frame).
    last_camera_motion: f64,
    /// The cells the reuse offsets pooled onto (scratch).
    pooled_cells: Vec<usize>,
}

impl DefaultConcentration {
    /// The terms at `base_mc_qp` and `key_aq_qp` within `max_offset` on the codec's offset
    /// grid `offset_step`, on a stream whose flat base pictures are every
    /// `base_period`th; `None` where every term is off.
    pub(crate) fn new(
        (base_mc_qp, key_aq_qp): (f64, f64),
        (max_offset, offset_step): (f64, Option<f64>),
        base_period: u64,
    ) -> Option<Self> {
        (base_mc_qp > 0. || key_aq_qp > 0.).then(|| Self {
            base_mc_qp,
            key_aq_qp,
            max_offset,
            offset_step,
            base_period: base_period.max(1),
            base_mc: BaseMcConcentration::default(),
            key_aq: KeyAq::default(),
            last_camera_motion: 0.,
            pooled_cells: Vec::new(),
        })
    }

    /// Whether the picture at `index` with temporal id `temporal` is a
    /// tool-cadence base picture (`Encoder::is_cadence_base`).
    fn is_base(&self, index: u64, temporal: u8, layered: bool) -> bool {
        if layered {
            temporal == 0
        } else {
            index.is_multiple_of(self.base_period)
        }
    }

    /// The centred map of the terms planned on picture `frame` (`index`,
    /// `layered`), at the camera motion of `hint`; `None` where none plans.
    fn plan<'a>(
        &'a mut self,
        frame: &FrameParams<'_>,
        (index, layered): (u64, bool),
        cells: &PictureCells<'_>,
        hint: &Complexity,
    ) -> Option<&'a [f64]> {
        // Key AQ reads the camera motion of the picture before the key:
        // reset on the first picture, else each measured picture's.
        let previous_camera = self.last_camera_motion;
        if index == 0 {
            self.last_camera_motion = 0.;
        } else if let Some(motion) = hint.motion {
            self.last_camera_motion = motion.camera_motion;
        }
        // An imposed step plans neither term: a forced picture is coded at
        // the caller's step, which the terms' planning does not account for.
        if frame.forced.is_some() {
            return None;
        }
        let unit_log2 = cells
            .block_quantizers
            .map_or(Grid8::CELL.trailing_zeros() as u8, |grid| grid.side_log2);
        let shape = (cells.grid.len(), cells.grid.cols, unit_log2);
        let bounds = |coarser: f64| Bounds {
            finer: self.max_offset,
            coarser,
            step: self.offset_step,
        };
        if frame.kind == FrameKind::Key {
            if index == 0 || self.key_aq_qp <= 0. {
                return None;
            }
            let runs = cells
                .still_runs
                .filter(|runs| runs.len() == cells.grid.len())?;
            cells.cells.zero_motion_sad(0)?;
            let facts = |cell: usize| PersistenceCell {
                variance_sum: cells.cells.variance_sum(cell),
                zero_sad: cells.cells.zero_motion_sad(cell).map_or(0, u32::from),
                still_run: runs[cell],
            };
            let strength = (self.key_aq_qp, bounds(self.max_offset.min(MAX_COARSER_QP)));
            return self.key_aq.plan(strength, previous_camera, shape, facts);
        }
        let base = self.base_mc_qp > 0.
            && index > BASE_MC_FIRST_FRAME
            && self.is_base(index, frame.temporal, layered);
        if !base {
            return None;
        }
        let scene = cells
            .scene_motion
            .filter(|scene| scene.len() == cells.grid.len())?;
        let facts = |cell: usize| {
            let motion = scene.get(cell);
            RefineCell {
                variance_sum: cells.cells.variance_sum(cell),
                vector: motion.vector,
                sad: u64::from(motion.sad),
            }
        };
        let camera = hint.motion.map_or(0., |m| m.camera_motion);
        let strength = (self.base_mc_qp, bounds(self.max_offset));
        self.base_mc.plan(strength, camera, shape, facts)
    }
}

impl Layer {
    /// Add the concentration terms planned on picture `frame` to its map
    /// and return the composed map's effect on the level (none on a
    /// picture holding its still cells); `None` where
    /// no term plans.
    pub(super) fn concentrate(
        &mut self,
        frame: &FrameParams<'_>,
        hint: &Complexity,
    ) -> Option<f64> {
        let cells = frame.blocks.as_ref()?;
        let mut terms = self.concentration.take()?;
        let place = (self.index, self.layered);
        let mut pooled_cells = std::mem::take(&mut terms.pooled_cells);
        let planned = terms.plan(frame, place, cells, hint).map(|centred| {
            self.compose_centred(cells, centred, &mut pooled_cells);
        });
        terms.pooled_cells = pooled_cells;
        self.concentration = Some(terms);
        planned.map(|()| self.composed_offset(cells))
    }

    /// The map planned so far, as the encoder's planner holds it (the
    /// composed map, or the reuse offsets pooled on the codec's squares),
    /// plus `centred`, as the picture's map and the port's composed
    /// offsets (which the first-key refinement adds to); `pooled_cells` is
    /// scratch.
    fn compose_centred(
        &mut self,
        cells: &PictureCells<'_>,
        centred: &[f64],
        pooled_cells: &mut Vec<usize>,
    ) {
        // The centred terms and pooled reuse offsets are on the codec's
        // squares; offsets planned before them are as they were lent.
        let pooled = self.offsets.is_empty() || self.map.pooled();
        if self.offsets.is_empty() {
            self.offsets.resize(centred.len(), 0.);
            let planned = self
                .reuse
                .as_ref()
                .map_or(&[][..], super::DefaultReuse::offsets);
            if planned.len() == centred.len() {
                let unit_log2 = cells
                    .block_quantizers
                    .map_or(Grid8::CELL.trailing_zeros() as u8, |grid| grid.side_log2);
                let side = 1usize << unit_log2.saturating_sub(Grid8::CELL.trailing_zeros() as u8);
                pooled_cells.clear();
                let nonzero = (0..planned.len()).filter(|&cell| planned[cell] != 0.);
                pool_squares(
                    planned,
                    nonzero,
                    (cells.grid.cols, side),
                    (&mut self.offsets, pooled_cells),
                );
            }
        }
        for (offset, &add) in self.offsets.iter_mut().zip(centred) {
            if add != 0. {
                *offset += add;
            }
        }
        self.map.lend(MapSource::Offsets, pooled);
    }

    /// The composed map's effect on the level: its offset cells weighed by
    /// the planner's weights against the picture's whole weight; none on a
    /// picture holding its still cells.
    fn composed_offset(&self, cells: &PictureCells<'_>) -> f64 {
        if self.reuse.as_ref().is_some_and(super::DefaultReuse::holds) {
            return 0.;
        }
        let offsets = &self.offsets;
        let weighed = (0..offsets.len())
            .filter(|&cell| offsets[cell] != 0.)
            .map(|cell| (f64::from(cells.cells.bit_weight(cell)), offsets[cell]));
        effective_block_offset(cells.cells.total_bit_weight(), weighed)
    }
}
