//! The label dump's static trials (`LabelConfig::static_trials`): beside
//! each inter leaf the shared static test covers, the test's evidence and
//! what the leaf's coding cost, for the offline fit of the test's bounds
//! (`tools/dev/fit_gate.py`, decision `static`). Measures only: the leaf is
//! decided and coded as the preset does.

use super::search_seeds::{square_search_sad, square_search_vector};
use super::{Encoder, FrameInputs};
use crate::backend::{BlockDecision, CodecBackend, SkipPlanes};
use crate::decision::PRE_ANALYSIS_BLOCK_LOG2;
use crate::labels::{NO_SKIP_VECTOR, SkipVectorEvidence, StaticTrialLabel};
use crate::mv::Mv;
use crate::partition::Block;
use crate::static_test::{self, Displacement};
use nc_common::{Picture, Source};

/// A static trial begun before its leaf is decided: the evidence, and the
/// backend's bit count then.
pub(super) type OpenStaticTrial = (StaticTrialLabel, Option<f64>);

impl<B: CodecBackend> Encoder<B> {
    /// Whether the dump records static trials.
    #[inline]
    pub(super) fn records_static_trials(&self) -> bool {
        self.labels.as_ref().is_some_and(|l| l.config.static_trials)
    }

    /// The static test's evidence for inter leaf `node` against
    /// `reference`, before the leaf is decided; `None` with the trials off
    /// or for a leaf the test does not cover. `recon` may be left holding
    /// the codec's prediction of the leaf at its skip vector (the leaf's
    /// coding overwrites it).
    #[inline]
    pub(super) fn open_static_trial(
        &mut self,
        node: &Block,
        frame: &FrameInputs<'_>,
        pictures: (&Source<'_>, &Picture, &mut Picture),
    ) -> Option<OpenStaticTrial> {
        if !self.records_static_trials() {
            return None;
        }
        self.measure_static_trial(node, frame, pictures)
    }

    /// [`Self::open_static_trial`] with the trials on: out of line, away
    /// from every plain encode's leaf walk.
    #[cold]
    #[inline(never)]
    fn measure_static_trial(
        &mut self,
        node: &Block,
        frame: &FrameInputs<'_>,
        (source, reference, recon): (&Source<'_>, &Picture, &mut Picture),
    ) -> Option<OpenStaticTrial> {
        if !static_test::covers(node) {
            return None;
        }
        let dsp = self.dsp;
        let evidence = |prediction: &Picture, at| {
            let sads = static_test::zero_sads(&dsp, node, source, prediction, at)?;
            let low = static_test::low_frequencies(&dsp, node, source, prediction, at)?;
            let copy_error = static_test::block_error(&dsp, node, source, prediction, at)?;
            Some((sads, low, copy_error as f32))
        };
        let (sads, low, copy_error) = evidence(reference, Displacement::ZERO)?;
        let skip_mv = self.backend.skip_vector(node, 0);
        // At a moving skip vector: against the reference displaced by it
        // where that is a copy, else against the codec's own prediction.
        let moving = skip_mv.filter(|&mv| mv != Mv::ZERO);
        let (at_skip, skip_predicted) = match moving.map(|mv| (mv, Displacement::of(mv))) {
            None => (None, false),
            Some((_, Some(at))) => (evidence(reference, at), false),
            Some((mv, None)) => {
                let predicted = [SkipPlanes::Luma, SkipPlanes::Chroma]
                    .into_iter()
                    .all(|planes| self.backend.predict_at(node, mv, reference, planes, recon));
                let found = predicted
                    .then(|| evidence(recon, Displacement::ZERO))
                    .flatten();
                (found, found.is_some())
            }
        };
        let at_skip = at_skip.map(|(sads, low, copy_error)| SkipVectorEvidence {
            sads,
            low,
            copy_error,
            predicted: skip_predicted,
        });
        let square = node.is_square();
        let analysis_mv = if square {
            square_search_vector(frame.motion, node.x, node.y, node.log2_size())
        } else {
            Mv::ZERO
        };
        // Only where the analysis measured the reference the frame predicts
        // from, as `analysis_zero_sad`.
        let analysis_best_sad = (square && frame.on_reference)
            .then(|| {
                let analysis = frame.motion.zip(frame.pre);
                square_search_sad(analysis, node.x, node.y, node.log2_size())
            })
            .flatten();
        let label = StaticTrialLabel {
            sads,
            low,
            limits: self.backend.static_sad_limits().unwrap_or([0; 3]),
            dead_zones: self.backend.dead_zones().unwrap_or([f32::NAN; 2]),
            step: self.sample_step(self.frame_quantizer) as f32,
            lambda: self.backend.lambda(),
            copy_error,
            coded_error: f32::NAN,
            coded_bits: f32::NAN,
            analysis_sad: analysis_zero_sad(frame, node).unwrap_or(u32::MAX),
            skip_mv: skip_mv.map_or(NO_SKIP_VECTOR, |mv| [mv.x, mv.y]),
            analysis_mv: [analysis_mv.x, analysis_mv.y],
            analysis_best_sad: analysis_best_sad.unwrap_or(u32::MAX),
            at_skip,
        };
        Some((label, self.backend.coded_bits()))
    }

    /// The dump's record of leaf `node`, just coded as `decision` at
    /// `qp_offset` (its decision began at search position count
    /// `positions`), with its static trial closed.
    pub(super) fn label_coded_leaf(
        &mut self,
        node: &Block,
        (decision, qp_offset, positions): (&BlockDecision, i16, u64),
        inter: Option<&FrameInputs<'_>>,
        trial: Option<OpenStaticTrial>,
        pictures: (&Source<'_>, &Picture),
    ) {
        let trial = trial.map(|open| self.close_static_trial(open, node, pictures));
        self.record_leaf_label(node, Some(decision), inter, (qp_offset, positions), trial);
    }

    /// `trial` with what coding its leaf `node` into `recon` cost.
    fn close_static_trial(
        &mut self,
        (mut label, bits_before): OpenStaticTrial,
        node: &Block,
        (source, recon): (&Source<'_>, &Picture),
    ) -> StaticTrialLabel {
        if let Some(error) =
            static_test::block_error(&self.dsp, node, source, recon, Displacement::ZERO)
        {
            label.coded_error = error as f32;
        }
        if let Some((before, after)) = bits_before.zip(self.backend.coded_bits()) {
            label.coded_bits = (after - before) as f32;
        }
        label
    }
}

/// The pre-analysis' zero-vector SAD of `node`'s 8x8 cells, where it
/// measured the reference the frame predicts from.
fn analysis_zero_sad(frame: &FrameInputs<'_>, node: &Block) -> Option<u32> {
    let pre = frame.pre.filter(|_| frame.on_reference)?;
    let (col0, row0) = (
        node.x >> PRE_ANALYSIS_BLOCK_LOG2,
        node.y >> PRE_ANALYSIS_BLOCK_LOG2,
    );
    let (cols, rows) = (
        node.width() >> PRE_ANALYSIS_BLOCK_LOG2,
        node.height() >> PRE_ANALYSIS_BLOCK_LOG2,
    );
    let grid_columns = pre.cols();
    if col0 + cols > grid_columns {
        return None;
    }
    // Residual: the node's summed zero-vector SAD.
    let zeros = pre.residual();
    let mut total = 0;
    for row in row0..row0 + rows {
        for col in col0..col0 + cols {
            total += zeros.zero_sad(row * grid_columns + col)?.luma();
        }
    }
    Some(total)
}
