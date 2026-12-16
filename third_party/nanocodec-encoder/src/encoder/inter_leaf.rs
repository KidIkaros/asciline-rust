//! Mode decision of one inter leaf: the candidate vectors and modes
//! priced against the frame's references, or a random legal choice under
//! `debug.random_decisions`.

use super::block_walk::{
    MAX_SUB_BLOCKS, SUB_BLOCK_LOG2, forbid_sub_block_vectors, sub_block_vectors,
};
use super::recon_analysis::analysis_sads;
use super::search_seeds::search_vector;
use super::static_skip::SceneStatic;
use super::{Encoder, FrameInputs, FramePictures};
use crate::backend::{CodecBackend, PredictionMode, ReferenceChoice};
use crate::decision::{PricingHint, choose_inter_mode, is_square_leaf, is_still, leaf_extent};
use crate::mv::Mv;
use crate::partition::Block;
use crate::partition_plan::LeafStats;
use crate::random_decisions::RandomDecisions;
use crate::refresh::RefreshWindow;

impl<B: CodecBackend> Encoder<B> {
    /// The mode of inter-frame leaf `node` and the reference it predicts
    /// from, or
    /// `None` when the backend accepted it as a static skip and has already
    /// coded it. `clean`: the node is in the intra-refresh clean region,
    /// whose vectors the window constrains.
    pub(super) fn decide_inter_leaf(
        &mut self,
        node: &Block,
        planned: Option<&LeafStats>,
        frame: &FrameInputs<'_>,
        pictures: FramePictures<'_>,
        clean: bool,
        refined: bool,
    ) -> Option<LeafChoice> {
        let FramePictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        let window = self.window.take();
        let refresh = window.as_ref().filter(|_| clean);
        if self.random.is_some() {
            let inter_layer = self
                .spatial
                .as_ref()
                .is_some_and(|s| s.coding_inter_layer_step.is_some());
            let mode = self.random_leaf_choice(node, inter_layer && secondary.is_some(), refresh);
            self.window = window;
            return Some((mode.0, mode.1, None, PricingHint::NONE));
        }
        if self.repeating && self.code_repeat_leaf(node, (source, reference), recon) {
            self.window = window;
            return None;
        }
        // The skip test proves a zero residual at the frame quantizer; a
        // block coded finer than the frame (`refined`) may well code one.
        // Skip testing, motion ranking and pricing share one analysis
        // verdict, read where first needed: a refined fast-path accept
        // never reads it.
        let mut scene = SceneStatic::default();
        // A forced skip (`forced_skip.rs`, a diagnostic) is coded whatever
        // the block's quantizer: the skip carries no residual.
        let static_skip = (!refined || self.forced_skips.wants(node))
            .then(|| {
                let offer = (&mut scene, refresh);
                self.try_static_skip(node, frame, (source, reference), recon, offer)
            })
            .flatten();
        let mode = if let Some(skip) = static_skip {
            self.code_static_skip(node, skip, (source, reference), recon);
            None
        } else if self.frame_decision_params.static_zero_vector >= 0.5
            && frame.still.is_some_and(|still| is_still::<B>(still, node))
            && refresh.is_none_or(|w| w.allows(node, Mv::ZERO))
        {
            // A reliably still block (static for several frames, away from
            // motion; `still.*`): the zero vector, with no candidate or
            // intra trials.
            Some(ZERO_VECTOR_LEAF)
        } else {
            let static_block = scene.of::<B>(frame, node);
            let search_mv =
                planned.map_or_else(|| search_vector::<B>(frame.motion, node), |p| p.search_mv);
            // The pre-analysis moments give the source block's energy
            // exactly, saving a variance pass, where its 8x8 cells hold only
            // picture samples (not replicated border).
            let (width, height) = leaf_extent::<B>(node);
            let inside = node.x + width <= self.layer.width && node.y + height <= self.layer.height;
            let sads = analysis_sads::<B>(frame, node, inside, &self.frame_decision_params);
            let analysis = (frame.pre.filter(|_| inside), inside && static_block, sads);
            let primary = choose_inter_mode(
                &self.dsp,
                &mut self.backend,
                node,
                (source, reference, Some(&*recon)),
                search_mv,
                planned,
                &mut self.decision_scratch,
                analysis,
                &self.frame_decision_params,
                refresh,
            );
            let (choice, chosen) = self.choose_reference(
                node,
                (source, reference),
                secondary.zip(frame.secondary_ratio),
                (search_mv, primary),
                analysis,
                refresh,
            );
            if self.backend.wants_sub_block_motion()
                && is_square_leaf::<B>(node)
                && node.log2_size() > SUB_BLOCK_LOG2
            {
                let mut vectors = [Mv::ZERO; MAX_SUB_BLOCKS];
                // The motion search measured the primary reference only.
                let count = if chosen == ReferenceChoice::Primary {
                    sub_block_vectors(frame.motion, node, &mut vectors)
                } else {
                    0
                };
                if let Some(window) = refresh {
                    forbid_sub_block_vectors(window, node, &mut vectors[..count]);
                }
                self.sub_block_syntax(*node, &vectors[..count]);
            }
            // No pricing against the secondary reference (no hint), nor on
            // blocks pre-analysis marks static: there an intra leaf
            // refreshes what later frames copy, which the coded cost of
            // one CU does not see (pool L3, CBR: still-camera clips lost up
            // to +10 % J with it).
            let pricing = if chosen == ReferenceChoice::Primary && !static_block {
                choice.pricing
            } else {
                PricingHint::NONE
            };
            Some((
                choice.mode.prediction(),
                chosen,
                choice.mode.intra_fallback(),
                pricing,
            ))
        };
        self.window = window;
        mode
    }

    /// The syntax stress test's random leaf choice (`debug.random_decisions`):
    /// out of line, away from every real encode's leaf decision.
    #[cold]
    #[inline(never)]
    pub(super) fn random_leaf_choice(
        &mut self,
        node: &Block,
        allow_secondary: bool,
        refresh: Option<&RefreshWindow>,
    ) -> (PredictionMode, ReferenceChoice) {
        let allow_compound =
            allow_secondary && B::COMPOUND.provided() && self.backend.supports_compound_reference();
        let allow_pair = B::PRIMARY_PAIR.provided() && self.backend.supports_primary_pair();
        let random = self.random.as_mut().expect("random mode checked");
        let mut chosen = if allow_compound && random.compound_reference() {
            ReferenceChoice::Compound {
                secondary_mv: Mv::ZERO,
            }
        } else if allow_pair && random.compound_reference() {
            ReferenceChoice::PrimaryPair {
                second_mv: Mv::ZERO,
            }
        } else if allow_secondary && random.secondary_reference() {
            ReferenceChoice::Secondary
        } else {
            ReferenceChoice::Primary
        };
        if chosen == ReferenceChoice::Secondary {
            self.backend.select_reference(node, chosen);
        }
        // Far vectors go as far as the scaled seed does (`within_reach`).
        let reach = |size: usize| size.min(B::VECTOR_REACH) as i32;
        let mode = random_inter_leaf(
            &mut self.backend,
            random,
            node,
            self.decision_scratch.candidates_mut(),
            (
                reach(self.layer.coded_width),
                reach(self.layer.coded_height),
            ),
            refresh,
        );
        if let ReferenceChoice::Compound { .. } | ReferenceChoice::PrimaryPair { .. } = chosen {
            chosen = if matches!(mode, PredictionMode::IntraDc) {
                ReferenceChoice::Primary
            } else {
                let candidate = self.random.as_mut().expect("random mode checked").vector();
                let second = if refresh.is_none_or(|w| w.allows(node, candidate)) {
                    candidate
                } else {
                    Mv::ZERO
                };
                let PredictionMode::Inter(first) = mode else {
                    unreachable!("intra was handled above")
                };
                // A pair the codec cannot signal (a far first vector whose
                // difference has no code in the pair's syntax) stays single.
                match chosen {
                    ReferenceChoice::Compound { .. }
                        if self
                            .backend
                            .compound_mode_bits(node, first, second)
                            .is_finite() =>
                    {
                        ReferenceChoice::Compound {
                            secondary_mv: second,
                        }
                    }
                    ReferenceChoice::PrimaryPair { .. }
                        if self
                            .backend
                            .primary_pair_mode_bits(node, first, second)
                            .is_finite() =>
                    {
                        ReferenceChoice::PrimaryPair { second_mv: second }
                    }
                    _ => ReferenceChoice::Primary,
                }
            };
        } else if chosen == ReferenceChoice::Secondary && matches!(mode, PredictionMode::IntraDc) {
            self.backend
                .select_reference(node, ReferenceChoice::Primary);
            chosen = ReferenceChoice::Primary;
        }
        self.random
            .as_mut()
            .expect("random mode checked")
            .record_leaf(mode, chosen);
        (mode, chosen)
    }
}

/// A random legal mode for inter-frame leaf `node`
/// (`debug.random_decisions`). The backend sees the same calls as in a normal
/// decision (`mv_candidates`, `sub_block_motion`) so its per-block state is
/// prepared exactly as for a real encode.
pub(super) fn random_inter_leaf<B: CodecBackend>(
    backend: &mut B,
    random: &mut RandomDecisions,
    node: &Block,
    candidates: &mut Vec<Mv>,
    reach: (i32, i32),
    refresh: Option<&RefreshWindow>,
) -> PredictionMode {
    candidates.clear();
    candidates.push(Mv::ZERO);
    backend.mv_candidates(node, candidates);
    // Legal: allowed by the refresh window, and a vector the codec can
    // signal for this block (infinite bits otherwise, as mode decision reads
    // them: a vector range, a difference with no code).
    let mode = match random.inter_mode(candidates, reach, |mv| {
        refresh.is_none_or(|w| w.allows(node, mv))
            && backend
                .mode_bits(node, &PredictionMode::Inter(mv))
                .is_finite()
    }) {
        // Rectangular leaves are inter only (`CodecBackend::partition_shapes`);
        // shapes are never planned under refresh, so zero is allowed.
        PredictionMode::IntraDc if !is_square_leaf::<B>(node) => PredictionMode::Inter(Mv::ZERO),
        mode => mode,
    };
    if is_square_leaf::<B>(node) && node.log2_size() > SUB_BLOCK_LOG2 {
        let mut vectors = [Mv::ZERO; MAX_SUB_BLOCKS];
        let count = (node.size() >> SUB_BLOCK_LOG2).pow(2);
        random.sub_block_vectors(&mut vectors[..count]);
        if let Some(window) = refresh {
            forbid_sub_block_vectors(window, node, &mut vectors[..count]);
        }
        backend.sub_block_motion(node, &vectors[..count]);
    }
    mode
}

/// Whether the reuse term (`reuse.rs`) sees a frame: keys and base-layer
/// frames. Its state describes the picture later frames copy from; in a
/// layered mini-GOP that is the T0 chain (each T0 predicts from the one
/// before), while T1 and T2 frames are reused by at most the rest of their
/// mini-GOP: refining there is spent where nothing keeps it, and the T0
/// after them would find the term believing it done (a starved key left
/// static content 7.5 dB down, `crates/nc-cli/tests/static_recovery.rs`).
/// An inter-frame leaf's decided mode, the reference it predicts from and,
/// for intra that won only through the directional estimate, the inter
/// vector it beat (`BlockDecision::intra_fallback`).
pub(super) type LeafChoice = (PredictionMode, ReferenceChoice, Option<Mv>, PricingHint);

/// The zero vector on the primary reference, with no search.
pub(super) const ZERO_VECTOR_LEAF: LeafChoice = (
    PredictionMode::Inter(Mv::ZERO),
    ReferenceChoice::Primary,
    None,
    PricingHint::NONE,
);
