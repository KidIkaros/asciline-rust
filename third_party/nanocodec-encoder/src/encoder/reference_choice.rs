//! Which reference an inter leaf predicts from: the primary, the second
//! reference (`refs.second`) or a compound pair, and whether the pair pays for
//! its signalling.

use super::Encoder;
use super::search_seeds::{scaled_vector, within_reach};
use crate::backend::{CodecBackend, FinalCandidate, PredictionMode, ReferenceChoice};
use crate::decision::AnalysisSads;
use crate::decision::{
    Choice, choose_compound_mode, choose_inter_mode, choose_pair_merge, choose_primary_pair,
    choose_secondary_mode,
};
use crate::mv::Mv;
use crate::partition::Block;
use crate::refresh::RefreshWindow;
use nc_analysis::preanalysis::PreAnalysis;
use nc_common::{Picture, Source};

impl<B: CodecBackend> Encoder<B> {
    /// `primary`, the choice of `node` against the primary reference, the
    /// `secondary` reference's (with its distance ratio to the primary's), or
    /// their equal-weight compound average where that costs less; `search_mv`
    /// seeds the secondary's vectors. The backend's reference selection is
    /// left on the returned choice.
    pub(super) fn with_secondary(
        &mut self,
        node: &Block,
        source: &Source<'_>,
        primary_reference: &Picture,
        secondary: Option<(&Picture, f32)>,
        (search_mv, primary): (Mv, Choice),
        analysis: (Option<&PreAnalysis>, bool, Option<AnalysisSads>),
        refresh: Option<&RefreshWindow>,
    ) -> (Choice, ReferenceChoice) {
        // What it skips: the second reference's mode decision (and the
        // compound trial) where `decision.second_reference` is 0, as on
        // light superblocks. Why safe: the primary reference is the closer
        // one and always tried; the choice only narrows. Effect:
        // `docs/handoff/light-pipeline.md`.
        let tried = self.frame_decision_params.second_reference >= 0.5;
        let Some((secondary, ratio)) = secondary.filter(|_| tried) else {
            return (primary, ReferenceChoice::Primary);
        };
        // Against an older temporal secondary reference (`ratio > 0`), an
        // intra primary choice already beat the closer primary inter reference
        // with the residual's DC error counted (`decision.intra_test_dc`),
        // which the cheap secondary ranking omits (bodycam_bc1 J_real +16%).
        // A co-located same-instant secondary reference (`ratio == 0`) can
        // still predict disoccluded or fast-moving blocks that forced the
        // temporal primary reference into intra, counting DC error when
        // `!primary.mode.is_inter()`.
        // A cached planner choice (cost `-inf`) was accepted as good
        // without ranking: there is no cost for the secondary to beat.
        let ranked = primary.cost > 0.0;
        if (!primary.mode.is_inter() && ratio > 0.0) || !ranked {
            return (primary, ReferenceChoice::Primary);
        }
        let seed = within_reach(
            scaled_vector(search_mv, ratio),
            (self.layer.coded_width, self.layer.coded_height),
            B::VECTOR_REACH,
        );
        let include_dc = !primary.mode.is_inter();
        let Some(second) = self.secondary_choice(
            node,
            source,
            secondary,
            (seed, primary.cost, include_dc),
            analysis,
            refresh,
        ) else {
            self.backend
                .select_reference(node, ReferenceChoice::Primary);
            return (primary, ReferenceChoice::Primary);
        };
        let (best, chosen) = if second.cost < primary.cost {
            (second, ReferenceChoice::Secondary)
        } else {
            self.backend
                .select_reference(node, ReferenceChoice::Primary);
            (primary, ReferenceChoice::Primary)
        };
        if B::COMPOUND.provided()
            && self.backend.supports_compound_reference()
            && let (PredictionMode::Inter(primary_mv), PredictionMode::Inter(secondary_mv)) =
                (primary.mode.prediction(), second.mode.prediction())
        {
            let compound_margin = self
                .layer
                .second
                .as_ref()
                .map_or(0.0, |s| s.compound_margin);
            let worst_single = primary.cost.max(second.cost);
            let best_single = primary.cost.min(second.cost);
            if worst_single.is_finite()
                && best_single.is_finite()
                && worst_single <= best_single * (1.0 + compound_margin)
                && let Some(compound) = choose_compound_mode(
                    &self.dsp,
                    &mut self.backend,
                    node,
                    source,
                    primary_reference,
                    secondary,
                    (primary_mv, secondary_mv, include_dc),
                    &mut self.decision_scratch,
                    (&self.frame_decision_params, analysis.0),
                    refresh,
                )
                && compound.cost < best.cost
            {
                return (compound, ReferenceChoice::Compound { secondary_mv });
            }
            self.backend.select_reference(node, chosen);
        }
        (best, chosen)
    }

    /// The reference choice of `node` from its `primary` choice: the
    /// secondary reference or compound ([`Self::with_secondary`]), then the
    /// primary pair ([`Self::with_primary_pair`]).
    pub(super) fn choose_reference(
        &mut self,
        node: &Block,
        (source, reference): (&Source<'_>, &Picture),
        secondary: Option<(&Picture, f32)>,
        (search_mv, primary): (Mv, Choice),
        analysis: (Option<&PreAnalysis>, bool, Option<AnalysisSads>),
        refresh: Option<&RefreshWindow>,
    ) -> (Choice, ReferenceChoice) {
        let best = self.with_secondary(
            node,
            source,
            reference,
            secondary,
            (search_mv, primary),
            analysis,
            refresh,
        );
        self.with_primary_pair(
            node,
            source,
            (reference, secondary.map(|(picture, _)| picture)),
            best,
            analysis,
            refresh,
        )
    }

    /// `best`, or low-delay bi-prediction from the primary reference at
    /// `best`'s vector and a searched second one where that costs less
    /// (`decision.bi_pair`, [`ReferenceChoice::PrimaryPair`]).
    pub(super) fn with_primary_pair(
        &mut self,
        node: &Block,
        source: &Source<'_>,
        (reference, secondary): (&Picture, Option<&Picture>),
        best: (Choice, ReferenceChoice),
        analysis: (Option<&PreAnalysis>, bool, Option<AnalysisSads>),
        refresh: Option<&RefreshWindow>,
    ) -> (Choice, ReferenceChoice) {
        let (choice, chosen) = best;
        // What it skips: the pair trials on static blocks, on blocks whose
        // single-reference winner is intra, the secondary reference or an
        // unranked cached planner choice. Why safe: a static block's zero
        // vector already predicts it, and the pair extends the primary
        // winner only. Effect: not yet measured (off by default).
        let (static_block, tried) = (
            analysis.1,
            self.frame_decision_params.bi_pair >= 0.5
                && B::PRIMARY_PAIR.provided()
                && self.backend.supports_primary_pair(),
        );
        let PredictionMode::Inter(first_mv) = choice.mode.prediction() else {
            return best;
        };
        if !tried || static_block || chosen != ReferenceChoice::Primary || choice.cost <= 0.0 {
            return best;
        }
        let searched = choose_primary_pair(
            &self.dsp,
            &mut self.backend,
            node,
            source,
            reference,
            (first_mv, false),
            &mut self.decision_scratch,
            (&self.frame_decision_params, analysis.0),
            refresh,
        )
        .map(|(pair, second_mv, blurred)| {
            (pair, ReferenceChoice::PrimaryPair { second_mv }, blurred)
        });
        let secondary = secondary
            .filter(|_| B::COMPOUND.provided() && self.backend.supports_compound_reference());
        let merged = choose_pair_merge(
            &self.dsp,
            &mut self.backend,
            node,
            source,
            (reference, secondary),
            first_mv,
            &mut self.decision_scratch,
            (&self.frame_decision_params, analysis.0),
            refresh,
        );
        let Some((pair, second, blurred)) = [searched, merged]
            .into_iter()
            .flatten()
            .filter(|(pair, ..)| pair.cost < choice.cost)
            .min_by(|a, b| a.0.cost.total_cmp(&b.0.cost))
        else {
            return best;
        };
        if let PredictionMode::Inter(pair_mv) = pair.mode.prediction()
            && self.frame_decision_params.bi_pair_rd >= 0.5
            && !self.pair_pays_when_coded(
                node,
                source,
                (reference, secondary),
                (first_mv, pair_mv, second, blurred),
            )
        {
            return best;
        }
        (pair, second)
    }

    /// `decision.bi_pair_rd`: whether the two-hypothesis winner (first
    /// vector `pair_mv`, second half `second`) costs less than the
    /// single-reference choice at `single_mv` when both are coded (luma
    /// transform, quantisation and bits; the pair also pays its ranking's
    /// blur term `blurred`); `true` where the backend cannot price either
    /// (the ranking stands).
    pub(super) fn pair_pays_when_coded(
        &mut self,
        node: &Block,
        source: &Source<'_>,
        (reference, secondary): (&Picture, Option<&Picture>),
        (single_mv, pair_mv, second, blurred): (Mv, Mv, ReferenceChoice, f32),
    ) -> bool {
        let second_reference = match second {
            ReferenceChoice::Compound { .. } => secondary.unwrap_or(reference),
            _ => reference,
        };
        let paired = self.backend.pair_coded_cost(
            source,
            [reference, second_reference],
            node,
            (pair_mv, second),
        );
        let single = self.backend.final_coded_cost(
            source,
            reference,
            node,
            FinalCandidate::Inter(single_mv),
        );
        match (paired, single) {
            (Some(paired), Some(single)) => paired + blurred < single,
            _ => true,
        }
    }

    /// The best inter mode of `node` predicted from the `secondary`
    /// reference, from the codec's predicted vectors and `seed` (the
    /// primary search vector scaled to the secondary's distance), to beat
    /// `primary_cost`: the cheap
    /// ranking (`decision::choose_secondary_mode`), or with
    /// `refs.second_full` the full decision. `None` when intra beats it.
    /// Leaves the backend's reference selected as
    /// [`ReferenceChoice::Secondary`].
    ///
    /// The secondary reference gets no motion search of its own: its best
    /// vectors are near zero where it pays most (the HQ frame's still and
    /// slowly moving detail), and the scaled primary vector covers steady
    /// motion.
    pub(super) fn secondary_choice(
        &mut self,
        node: &Block,
        source: &Source<'_>,
        secondary: &Picture,
        (seed, primary_cost, include_dc): (Mv, f32, bool),
        analysis: (Option<&PreAnalysis>, bool, Option<AnalysisSads>),
        refresh: Option<&RefreshWindow>,
    ) -> Option<Choice> {
        self.backend
            .select_reference(node, ReferenceChoice::Secondary);
        if !self.layer.second.as_ref().is_some_and(|s| s.full_decision) {
            let refine_margin = self.layer.second.as_ref().map_or(0.0, |s| s.refine_margin);
            return choose_secondary_mode(
                &self.dsp,
                &mut self.backend,
                node,
                source,
                secondary,
                seed,
                (primary_cost, refine_margin, include_dc),
                &mut self.decision_scratch,
                (&self.frame_decision_params, analysis.0),
                refresh,
            );
        }
        let choice = choose_inter_mode(
            &self.dsp,
            &mut self.backend,
            node,
            (source, secondary, None),
            seed,
            None,
            &mut self.decision_scratch,
            (analysis.0, analysis.1, None), // SADs of the primary reference
            &self.frame_decision_params,
            refresh,
        );
        choice.mode.is_inter().then_some(choice)
    }
}
