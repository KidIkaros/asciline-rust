//! Tests for the re-code of a trial coding: what the model learns from the
//! discarded coding and where the retry is solved.

use super::*;

/// A planned frame at quantizer 20, ready for a trial past its room, on the
/// realised-step slope rule: the retry of a first-key refinement, whose
/// forecast the learned model does not make (`LevelEngine::model_retry`),
/// and of a picture whose learned response is flat. These tests check its
/// power-law arithmetic, under which a map's ratio cancels exactly; the
/// learned retry is tested in `size_model.rs`.
fn trial_controller() -> LevelEngine {
    let mut controller = controller_with(300_000, &[("rate.recode_overflow", 1.4)]);
    controller.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    controller.current = 20;
    controller.last_refine_applied = true;
    controller
}

#[test]
fn a_coarser_effective_trial_requires_a_coarser_retry() {
    let mut r = trial_controller();
    let mut steered = trial_controller();
    let bits = (1.25 * r.recode_room()) as u64;
    let ordinary_retry = r
        .recode_quantizer(bits, 1., true)
        .expect("trial exceeds the room");
    let steered_retry = steered
        .recode_quantizer(bits, 1.5, true)
        .expect("steered trial exceeds the same room");
    // At least as coarse as the 1.5x effective step demands, less one
    // table entry's rounding.
    let coarser = steered.steps[steered_retry as usize + 1] / r.steps[ordinary_retry as usize];
    assert!(coarser >= 1.5, "{coarser}");
}

#[test]
fn a_trial_realised_as_planned_or_finer_retries_from_the_planned_step() {
    let mut nominal = trial_controller();
    let bits = (1.5 * nominal.recode_room()) as u64;
    let step = nominal.steps[nominal.current as usize];
    let expected = nominal.recode_quantizer(bits, 1., true).unwrap();
    assert!(expected > 21);
    assert_eq!(nominal.coding.trial, Some((step, bits as f64)));
    // A finer realisation is not assumed to repeat on the retry.
    let mut finer = trial_controller();
    assert_eq!(finer.recode_quantizer(bits, 0.5, true), Some(expected));
    assert_eq!(finer.coding.trial, Some((step * 0.5, bits as f64)));
}

#[test]
fn a_map_realised_as_planned_retries_as_an_unmapped_picture_does() {
    let mut plain = trial_controller();
    let mut mapped = trial_controller();
    mapped.block_ratio = 1.5;
    let bits = (1.5 * plain.recode_room()) as u64;
    assert_eq!(
        mapped.recode_quantizer(bits, 1.5, true),
        plain.recode_quantizer(bits, 1., true)
    );
}

#[test]
fn a_retry_that_did_not_shrink_measures_no_slope() {
    // Two codings whose size did not fall as the step rose measure no
    // slope: the second retry is solved at the first re-code's exponent,
    // exactly as a picture's first retry from the same step and size is.
    let mut twice = trial_controller();
    let bits = (1.5 * twice.recode_room()) as u64;
    let first = twice.recode_quantizer(bits, 1., true).expect("first retry");
    let grown = bits + bits / 20;
    let second = twice
        .recode_quantizer(grown, 1., true)
        .expect("second retry");
    let mut once = trial_controller();
    once.current = first;
    assert_eq!(once.recode_quantizer(grown, 1., true), Some(second));
}

#[test]
fn an_unsteered_map_realised_coarser_retries_from_the_planned_step() {
    // A map realises the same ratio on the retry as on the trial, so
    // without steering its miss does not coarsen the retry (H.264
    // static_recovery: one QP coarser on the layered recovery frame).
    let mut plain = trial_controller();
    let mut mapped = trial_controller();
    let bits = (1.5 * plain.recode_room()) as u64;
    assert_eq!(
        mapped.recode_quantizer(bits, 1.5, false),
        plain.recode_quantizer(bits, 1., false)
    );
    assert_eq!(
        mapped.coding.trial.map(|t| t.0),
        plain.coding.trial.map(|t| 1.5 * t.0)
    );
}

#[test]
fn a_combined_recode_stores_its_trial_in_the_retry_coordinate() {
    // A spatial unit's combined re-code is learnt and stored where a
    // layer's own re-code of the same coding would be, so a later coding
    // measures its slope against the step the trial realised.
    let mut own = trial_controller();
    let mut combined = trial_controller();
    let bits = (1.5 * own.recode_room()) as u64;
    let next = own.recode_quantizer(bits, 1.5, true).expect("re-coded");
    combined.record_external_recode(next, bits, 1.5);
    assert_eq!(combined.coding.trial, own.coding.trial);
}
