//! Intra against inter: the DC and directional intra estimates, the gates that
//! decide when intra is tried, and the psycho-visual term of the ranking.

use super::measurer::{Measurer, is_square_leaf, leaf_area, leaf_extent, n_variance};
use super::{Choice, DecidedMode, PricingHint};
use crate::backend::{CodecBackend, PredictionMode};
use crate::intra_estimate;
use crate::intra_gate::IntraGate;
use crate::labels::IntraTrialLabel;
use crate::mv::Mv;
use crate::params::DecisionParams;
use crate::partition::Block;
use crate::psy::psy_penalty;
use nc_common::{PlaneIndex, Source};
use nc_dsp::{Dsp, Variance};

/// The psychovisual term of the inter ranking for one block
/// (`decision.psy_strength`, [`crate::psy`]).
#[derive(Debug, Clone, Copy)]
pub(super) struct Psy {
    strength: f32,
    source_energy: u64,
}

impl Psy {
    /// The term for the measurer's block, or `None` when it is off.
    pub(super) fn of(params: &DecisionParams, measurer: &Measurer<'_>) -> Option<Self> {
        (params.psy_strength > 0.0).then(|| Self {
            strength: params.psy_strength,
            source_energy: measurer.source_energy(),
        })
    }

    /// The penalty of a prediction with energy `prediction_energy`.
    pub(super) fn penalty(self, prediction_energy: u64) -> f32 {
        psy_penalty(self.strength, self.source_energy, prediction_energy)
    }
}

/// The best inter candidate, as intra is compared against it.
#[derive(Debug, Clone, Copy)]
pub(super) struct InterChoice {
    /// Distortion + λ · bits.
    pub(super) cost: f32,
    /// Mean-removed residual distortion (`n_variance`).
    pub(super) distortion: f32,
    /// The residual's mean (DC) error, `sse - n_variance`, when
    /// `decision.intra_test_dc` is on (else 0).
    pub(super) dc: f32,
    pub(super) mv: Mv,
}

/// The ranking distortion of inter vectors: mean-removed variance plus
/// `dc_weight` (`decision.rank_dc_weight`) of the residual's DC error.
/// Variance alone is right between vectors that differ in texture, but on
/// a moving smooth gradient the zero vector's residual is mostly DC, so it
/// ranks nearly as well as the true motion; where the codec pays for that DC
/// (H.264: one DC per 4x4 or 8x8 block), the encoder then codes it.
pub(super) fn ranking_distortion<B: CodecBackend>(
    stats: Variance,
    block: &Block,
    dc_weight: f32,
) -> f32 {
    let variance = n_variance::<B>(stats, block);
    variance as f32 + dc_weight * (u64::from(stats.sse) - variance) as f32
}

/// The residual DC error of `stats` over `block` (`sse - n_variance`, the
/// part mean-removed ranking ignores), or 0 unless `decision.intra_test_dc`.
pub(super) fn dc_error<B: CodecBackend>(
    params: &DecisionParams,
    stats: Variance,
    block: &Block,
) -> f32 {
    if params.intra_test_dc >= 0.5 {
        (u64::from(stats.sse) - n_variance::<B>(stats, block)) as f32
    } else {
        0.0
    }
}

/// DC intra when the best inter vector predicts badly and intra costs less,
/// otherwise that vector.
///
/// Inter candidates are ranked by mean-removed variance, which is right
/// between inter vectors but blind to a brightness change (exposure jump,
/// flash, fade): the residual is then mostly DC, so its variance stays small
/// and intra is never tried. With `decision.intra_test_dc` the gate and the
/// comparison add the winner's DC error. On `bodycam_antare_0815` (exposure
/// jumps; SVT codes 40-64% intra on those frames) HEVC Fast Q41 rate -5.8% at
/// +0.35dB PSNR-YUV; crowd09 Q47 -1.2% rate at +0.20dB.
#[inline]
pub(super) fn intra_or_inter<B: CodecBackend>(
    backend: &B,
    (measurer, source): (&Measurer<'_>, &Source<'_>),
    block: &Block,
    lambda: f32,
    params: &DecisionParams,
    inter: InterChoice,
) -> Choice {
    let area = leaf_area::<B>(block) as f32;
    // Rectangular leaves are inter only (`CodecBackend::partition_shapes`).
    let square = is_square_leaf::<B>(block);
    let residual = inter.distortion + inter.dc;
    let gate_open = square && intra_gate(params).admits_above(residual, area, lambda);
    if square && measurer.records_intra_trials() {
        record_intra_trial(
            backend,
            (measurer, source),
            block,
            lambda,
            params,
            inter,
            gate_open,
        );
    }
    if gate_open {
        let (dc_cost, mode_bits) = dc_intra_cost(backend, measurer, block, lambda, params);
        let inter_cost = inter.cost + inter.dc;
        if dc_cost < inter_cost {
            return Choice {
                mode: DecidedMode::INTRA,
                cost: dc_cost,
                pricing: PricingHint {
                    intra_margin: inter_cost - dc_cost,
                },
            };
        }
        // The directional estimate only matters where DC intra loses.
        let directional = (params.intra_directional >= 0.5)
            .then(|| {
                directional_intra_cost(
                    backend,
                    (measurer.dsp, source),
                    block,
                    (lambda, mode_bits),
                    params,
                    (dc_cost, inter_cost),
                )
            })
            .flatten();
        if let Some(cost) = directional.filter(|&cost| cost < inter_cost) {
            // The estimate is open loop (source neighbours): the backend's
            // own intra search may still find inter cheaper.
            return Choice {
                mode: DecidedMode::intra_over(inter.mv),
                cost,
                pricing: PricingHint {
                    intra_margin: inter_cost - cost,
                },
            };
        }
    }
    Choice {
        mode: DecidedMode::inter(inter.mv),
        cost: inter.cost,
        pricing: PricingHint::NONE,
    }
}

/// DC intra's cost and its mode bits. The DC prediction's residual is the
/// source about its mean: its distortion is the source's AC energy, and as it
/// keeps none of that energy, its whole energy is the psy penalty
/// ([`crate::psy`]).
fn dc_intra_cost<B: CodecBackend>(
    backend: &B,
    measurer: &Measurer<'_>,
    block: &Block,
    lambda: f32,
    params: &DecisionParams,
) -> (f32, f32) {
    let intra_distortion = measurer.source_energy() as f32;
    let mode_bits = backend.mode_bits(block, &PredictionMode::IntraDc);
    (
        intra_distortion * (1. + params.psy_strength) + lambda * mode_bits,
        mode_bits,
    )
}

/// Price `block`'s intra trial in full, whether or not the gate opened it, for
/// the label dump ([`crate::labels::IntraTrialLabel`]): the decision itself
/// is unchanged (the source energy it caches is the value the trial reads).
#[cold]
#[inline(never)]
fn record_intra_trial<B: CodecBackend>(
    backend: &B,
    (measurer, source): (&Measurer<'_>, &Source<'_>),
    block: &Block,
    lambda: f32,
    params: &DecisionParams,
    inter: InterChoice,
    gate_open: bool,
) {
    let (dc_cost, mode_bits) = dc_intra_cost(backend, measurer, block, lambda, params);
    let inter_cost = inter.cost + inter.dc;
    let directional = (params.intra_directional >= 0.5)
        .then(|| {
            directional_intra_cost(
                backend,
                (measurer.dsp, source),
                block,
                (lambda, mode_bits),
                params,
                (dc_cost, inter_cost),
            )
        })
        .flatten();
    let intra_cost = directional.map_or(dc_cost, |cost| cost.min(dc_cost));
    let (source_mae, inter_sad) = measurer.intra_trial_sums(inter.mv);
    measurer.record_intra_trial(IntraTrialLabel {
        x: block.x as u32,
        y: block.y as u32,
        log2: block.log2_width,
        source_energy: measurer.source_energy() as f32,
        source_mae,
        inter_sad,
        residual: inter.distortion + inter.dc,
        lambda,
        dc_cost,
        directional_cost: directional.unwrap_or(f32::NAN),
        inter_cost,
        gate_open,
        loss: (inter_cost - intra_cost).max(0.0),
    });
}

/// The ranking's DC-intra gate ([`IntraGate`]): `decision.intra_gate_lambdas`
/// λ of inter residual variance per luma sample where set, else the fixed
/// `decision.intra_gate_variance`.
pub(super) fn intra_gate(params: &DecisionParams) -> IntraGate {
    IntraGate::new(params.intra_gate_lambdas, params.intra_gate_variance)
}

/// The final stage's intra gate: `decision.final_intra_gate_lambdas` λ per
/// luma sample where set, else the ranking's [`intra_gate`].
pub(super) fn final_intra_gate(params: &DecisionParams) -> IntraGate {
    if params.final_intra_gate_lambdas > 0.0 {
        IntraGate::Lambdas(params.final_intra_gate_lambdas)
    } else {
        intra_gate(params)
    }
}

/// The directional intra estimate's cost of square leaf `block`
/// ([`crate::intra_estimate`], from `source`): distortion, psy term and λ times the
/// intra mode's `mode_bits` plus `decision.intra_direction_bits` per
/// sub-block direction. `None` where it cannot or rarely would beat
/// `inter_cost`: where DC intra costs `decision.intra_directional_dc_ratio`
/// times inter or more, and where the signalling alone (a lower bound on
/// the cost) reaches inter's cost.
// Out of line, so `intra_or_inter` keeps its cost with the estimate off.
#[inline(never)]
fn directional_intra_cost<B: CodecBackend>(
    backend: &B,
    (dsp, source): (&Dsp, &Source<'_>),
    block: &Block,
    (lambda, mode_bits): (f32, f32),
    params: &DecisionParams,
    (dc_cost, inter_cost): (f32, f32),
) -> Option<f32> {
    if dc_cost >= params.intra_directional_dc_ratio * inter_cost {
        return None;
    }
    let log2 = backend.intra_estimate_log2();
    let sub_blocks = directional_sub_blocks::<B>(block, log2);
    let signalling = lambda * (mode_bits + params.intra_direction_bits * sub_blocks);
    if signalling >= inter_cost {
        return None;
    }
    let estimate = intra_estimate::estimate(
        dsp,
        source.plane(PlaneIndex::Y),
        (block.x, block.y),
        block.width(),
        log2,
    )?;
    Some(estimate.distortion as f32 + params.psy_strength * estimate.energy_gap as f32 + signalling)
}

/// Sub-blocks of `1 << log2` (at most the leaf) in square leaf `block`: the
/// directions the directional intra estimate signals.
fn directional_sub_blocks<B: CodecBackend>(block: &Block, log2: u8) -> f32 {
    let side = leaf_extent::<B>(block).0;
    let sub = (1usize << log2).min(side);
    ((side / sub) * (side / sub)) as f32
}
