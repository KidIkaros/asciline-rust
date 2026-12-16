//! Whole-CU pricing of an inter-frame leaf (`decision.cu_price_*`): where
//! the ranking's choice is in doubt, the codec codes the leaf both ways, in
//! all planes with its real coder, and the cheaper coded CU is kept.
//!
//! Why: the ranking (`decision.rs`) and its DC intra test compare uncoded
//! luma costs. A shadow log of HEVC Default that re-coded every P-frame CU
//! every way (docs/handoff/hevc.md "VC-1K: shadow RD ceiling") found the
//! choice the full coder prefers saves 5.9 % of the coded cost (all planes,
//! CABAC bits) at our partition on the six worst VC-1K clips, spread over
//! many transitions: inter -> intra 2.0 points, intra -> inter 1.2,
//! other vectors 0.9, other transform trees 0.6. Chroma carries about a
//! third of it, so the pricing is in all three planes, unlike the luma-only
//! final stage (`final_stage.rs`).
//!
//! Which leaves are priced: an intra leaf that beat inter by less than
//! `cu_price_intra_lambdas` λ per sample is also coded at the codec's skip
//! vector (with residual where it pays): 69 % of the log's intra -> inter
//! gain is within 0.05 λ.
//!
//! The alternative is coded first and undone, then the ranking's choice is
//! coded and kept if it is the cheaper (so the common case codes one extra
//! CU); otherwise it is undone and the alternative coded again. Costs come
//! from the codec ([`CodecBackend::cu_trial_cost`]), which also restores
//! its own state ([`CodecBackend::undo_cu_trial`]).

use nc_common::{Picture, Source};
use nc_dsp::Dsp;

use crate::backend::{BlockDecision, CodecBackend, PredictionMode, ReferenceChoice};
use crate::decision::{PricingHint, leaf_area};
use crate::params::DecisionParams;
use crate::partition::Block;
use crate::psy_rd::{PsyRd, SourceEnergies};

/// The alternative to price against `decision`, if its hint passes the
/// gate: an intra leaf close to inter, at the codec's skip vector.
fn alternative<B: CodecBackend>(
    backend: &mut B,
    block: &Block,
    decision: &BlockDecision,
    hint: PricingHint,
    params: &DecisionParams,
) -> Option<BlockDecision> {
    let per_sample = backend.lambda() * leaf_area::<B>(block) as f32;
    let close = decision.mode == PredictionMode::IntraDc
        && params.cu_price_intra_lambdas > 0.0
        && hint.intra_margin < params.cu_price_intra_lambdas * per_sample;
    if !close {
        return None;
    }
    let skip = backend.cu_trial_skip_vector(block)?;
    Some(BlockDecision {
        mode: PredictionMode::Inter(skip),
        reference: ReferenceChoice::Primary,
        intra_fallback: None,
        ..*decision
    })
}

/// Code leaf `block` as `decision`, or as its priced alternative where that
/// codes cheaper; returns what was coded. `reference` is the picture
/// `decision` predicts from, `primary` the primary reference (the
/// alternatives' inter reference).
pub(crate) fn code_leaf<B: CodecBackend>(
    backend: &mut B,
    block: &Block,
    decision: BlockDecision,
    hint: PricingHint,
    (params, mut psy): (&DecisionParams, Option<(PsyRd, &Dsp, &mut SourceEnergies)>),
    (source, reference, primary): (&Source<'_>, Option<&Picture>, &Picture),
    recon: &mut Picture,
) -> BlockDecision {
    // The coded cost with the texture-energy term (`psy_rd.rs`) while on.
    let mut trial_cost = |backend: &mut B, recon: &Picture| {
        let cost = backend.cu_trial_cost(block, source, recon);
        psy.as_mut().map_or(cost, |(psy, dsp, cache)| {
            cost + psy.penalty(dsp, (source, recon), block, cache)
        })
    };
    let alternative = alternative(backend, block, &decision, hint, params)
        .filter(|_| backend.begin_cu_trial(block, recon));
    let Some(alternative) = alternative else {
        backend.encode_block(block, &decision, source, reference, recon);
        return decision;
    };
    backend.encode_block(block, &alternative, source, Some(primary), recon);
    let alternative_cost = trial_cost(backend, recon);
    backend.undo_cu_trial(recon);
    backend.encode_block(block, &decision, source, reference, recon);
    let coded = if trial_cost(backend, recon) <= alternative_cost {
        decision
    } else {
        backend.undo_cu_trial(recon);
        backend.encode_block(block, &alternative, source, Some(primary), recon);
        alternative
    };
    backend.end_cu_trial();
    coded
}
