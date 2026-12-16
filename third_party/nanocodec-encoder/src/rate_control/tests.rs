//! Unit tests of the rate controller (`rate_control.rs` and its modules).

use super::*;
use crate::LayerPosition;
use crate::qp_cadence::step_ratio;
use crate::rate_control::size_model::{PictureFacts, RoleInputs};

mod chosen_depth;
mod first_key;
mod layered_cadence;
mod rate_change;
mod recode_trial;
mod selector5;
mod size_model;

/// A controller whose first key gets the normal key budget, so the
/// key-loan tests see one boost (`rate.first_key_boost_scale` 1), and
/// whose budgets are not bounded by the strict-buffer ceiling
/// (`rate.recode_overflow` 0) or the key cap (`rate.key_cap_buffer` 0,
/// the engine's 0.8 since 0.6.1), so they test the loan and the debt
/// correction.
fn controller(target: u64) -> LevelEngine {
    controller_with(target, &[])
}
/// `controller` with extra parameter overrides.
fn controller_with(target: u64, overrides: &[(&str, f32)]) -> LevelEngine {
    let mut params = settled_engine();
    params.set("rate.first_key_boost_scale", 1.);
    params.set("rate.recode_overflow", 0.);
    params.set("rate.key_cap_buffer", 0.);
    params.set("rate.key_cap_buffer_first", 0.);
    for &(name, value) in overrides {
        params.set(name, value);
    }
    LevelEngine::new(
        RateControlConfig::new(target),
        RateModel::QP,
        FrameRate { num: 30, den: 1 },
        30,
        32,
        (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
        640 * 360,
        &RateParams::from_overrides(&params),
        crate::LayerParams::default().rate_control_ladder(1, false),
    )
    .unwrap()
}
/// The engine's defaults with the four rate rows every codec used to set (engine defaults
/// since 2026-12-02: start-up cadence, motion gate, still key cap, period ceiling) off, as
/// these tests were written: they test the controller's mechanisms one at a time.
///
/// Most tests drive the level engine without the encoder's pre-coding facts: the learned
/// size model then forecasts from no content, which the budget, loan and buffer rules do
/// not read. Tests of what the forecast moves plan facts ([`plan_key`], [`plan_inter`])
/// and teach it each coding ([`code`]), as the encoder does.
fn settled_engine() -> crate::ParamOverrides {
    let mut params = crate::ParamOverrides::default();
    for name in [
        "rate.cadence_startup_period",
        "rate.cadence_motion_gate",
        "rate.key_cap_buffer_still",
        "rate.period_ceiling",
    ] {
        params.set(name, 0.);
    }
    params
}
/// A controller with the engine's default parameters (`settled_engine`) for `config`.
fn controller_for(config: RateControlConfig) -> Result<LevelEngine, RateControlError> {
    LevelEngine::new(
        config,
        RateModel::QP,
        FrameRate { num: 30, den: 1 },
        30,
        32,
        (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
        640 * 360,
        &RateParams::from_overrides(&settled_engine()),
        crate::LayerParams::default().rate_control_ladder(1, false),
    )
}
#[test]
fn a_strict_buffer_holds_one_buffer_or_a_tighter_configured_ceiling() {
    assert_eq!(effective_recode_ceiling(1.15, false), 1.15);
    assert_eq!(effective_recode_ceiling(1.15, true), STRICT_RECODE_CEILING);
    assert_eq!(effective_recode_ceiling(0., true), STRICT_RECODE_CEILING);
    assert_eq!(effective_recode_ceiling(0.9, true), 0.9);
}
#[test]
fn initial_fullness_starts_the_buckets_with_the_rest_of_the_buffer_taken() {
    let mut config = RateControlConfig::new(500_000);
    config.strict_buffer = true;
    let full = controller_for(config).unwrap();
    assert_eq!(full.strict_occupancy, 0., "unset: the buffer starts full");
    config.buffer_initial_ms = Some(200);
    let r = controller_for(config).unwrap();
    let capacity = r.settings.capacity;
    for occupancy in [r.occupancy, r.target_occupancy, r.strict_occupancy] {
        assert!((occupancy - 0.8 * capacity).abs() < 1e-6);
    }
    // The first key is planned within the initial fullness, and the
    // budget a strict buffer allows it is no more.
    assert!(r.key_bits_cap() <= 0.2 * capacity + 1e-6);
    assert!(r.budget(true) <= 0.2 * capacity + 1e-6);
    assert!(full.key_bits_cap() > 0.2 * capacity);
}
#[test]
fn initial_fullness_must_lie_within_the_buffer() {
    let mut config = RateControlConfig::new(500_000);
    for (ms, valid) in [(0, false), (1, true), (1000, true), (1001, false)] {
        config.buffer_initial_ms = Some(ms);
        assert_eq!(controller_for(config).is_ok(), valid, "{ms} ms");
    }
}
const HINT: Complexity = Complexity {
    spatial: Some(460_800.),
    temporal: Some(460_800.),
    static_fraction: Some(0.),
    block_qp_offset: 0.,
    motion: None,
    repeat: false,
};
/// The pre-coding facts of the tests' inter pictures, as the encoder
/// measures them (`default_controller/learned_inputs.rs`).
const FACTS: PictureFacts = PictureFacts {
    mc_sad: Some(3.),
    zero_motion_sad: Some(6.),
    source_change_sad: Some(5.),
    intra_variance: 300.,
    reference_step: None,
    zero_sad_bins: Some([10, 20, 40, 80, 80, 40, 20, 10]),
};
/// A key's mean 8x8 luma cell sd, sample levels: moderate camera texture.
const CELL_SD: f32 = 12.;
/// Plan and select key `index` with the learned key model's input `cell_sd`.
fn plan_key(r: &mut LevelEngine, index: u64, cell_sd: f32) -> u32 {
    r.plan_learned_key(cell_sd);
    r.select(true, index, HINT, LayerPosition::FLAT, &LayerShare::WHOLE)
}
/// Plan and select flat inter picture `index` with pre-coding `facts`.
fn plan_inter(r: &mut LevelEngine, index: u64, facts: &PictureFacts) -> u32 {
    let role = RoleInputs {
        temporal: 0,
        base: false,
        referenced: true,
    };
    r.plan_learned(facts, &[role; CadenceRole::COUNT], role);
    r.select(false, index, HINT, LayerPosition::FLAT, &LayerShare::WHOLE)
}
/// Code the selected picture once, taking `bits`, and keep it: the learned
/// model learns the coding, the buffers charge it.
fn code(r: &mut LevelEngine, bits: u64) {
    let step = r.sample_step(r.current);
    r.observe_coding(step, step * r.block_ratio, bits);
    r.observe_kept_coding(bits, None);
    r.feedback(bits);
}
#[test]
fn rate_log_plan_reports_the_frame_and_the_state_after_it() {
    // Without the quiet run-up: frame 4 falls inside the second before
    // the test's next key, where the base boost is quieted.
    let mut r = controller_with(200_000, &[("rate.prekey_quiet", 0.)]);
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(40_000);
    let still = Complexity {
        static_fraction: Some(1.),
        ..HINT
    };
    let q = r.select(false, 4, still, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(5_000);
    let plan = r.stats().plan;
    assert_eq!(plan.budget_bits, r.last_budget);
    assert!(plan.predicted_bits > 0.);
    // Frame 4 is a base frame of the default four-frame cadence: its
    // quantizer is finer than the level by the full boost.
    assert!(plan.cadence_offset < 0. && q < plan.level_quantizer);
    assert_eq!(plan.static_fraction, 1.);
    assert_eq!(plan.excess_bits, r.excess());
}
/// A repeat (a repeat frame under `hold.code_skip`, or a coded duplicate
/// inside motion) takes no QP cadence place: the base place it fell on goes
/// to the next coded frame, as it would were the held frame dropped, and a
/// coded duplicate gets no boost (shooting053, AV2 Slow: repeats on base
/// places spent the boosts on pictures nothing was coded for, J +20.8 % at
/// one rate; vlog 720p, H.264 Medium: a full boost on a coded near repeat in
/// a moving scene, paid back at QP +6..8 over the next 15 frames).
/// A duplicate counts as inside motion only while the recent frames
/// move: in a still scene its boost still refines what later frames inherit
/// (shooting053, AV2 Slow: dropping it there cost 0.3 dB).
#[test]
fn in_motion_follows_the_recent_static_share() {
    let mut r = controller(200_000);
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(40_000);
    let frames = |r: &mut LevelEngine, from: u64, static_fraction: f64| {
        let hint = Complexity {
            static_fraction: Some(static_fraction),
            ..HINT
        };
        for index in from..from + 30 {
            r.select(false, index, hint, LayerPosition::FLAT, &LayerShare::WHOLE);
            r.feedback(5_000);
        }
    };
    frames(&mut r, 1, 0.2);
    assert!(r.in_motion(), "a moving scene");
    frames(&mut r, 31, 1.);
    assert!(!r.in_motion(), "a still scene");
}

#[test]
fn a_repeat_takes_no_cadence_place() {
    let still = Complexity {
        static_fraction: Some(1.),
        ..HINT
    };
    // `Some((index, coded))`: frame `index` repeats, coded as a repeat
    // frame or (`coded`) as an ordinary one.
    let offsets = |repeat_at: Option<(u64, bool)>| {
        let mut r = controller_with(200_000, &[("rate.prekey_quiet", 0.)]);
        r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(40_000);
        (1..=5)
            .map(|index| {
                let repeat = repeat_at.filter(|&(at, _)| at == index);
                let hint = Complexity {
                    repeat: repeat.is_some_and(|(_, coded)| coded),
                    ..still
                };
                r.select(false, index, hint, LayerPosition::FLAT, &LayerShare::WHOLE);
                match repeat {
                    Some((_, false)) => r.repeat_frame(100),
                    _ => r.feedback(5_000),
                }
                let offset = r.stats().plan.cadence_offset;
                if repeat.is_some() {
                    r.pass_cadence_place();
                }
                offset
            })
            .collect::<Vec<_>>()
    };
    // Frame 4 is the default cadence's base place.
    let plain = offsets(None);
    assert!(plain[3] < 0. && plain[4] >= 0.);
    // A repeat frame there passes the place to frame 5.
    let held = offsets(Some((4, false)));
    assert!(held[4] < 0., "{held:?}");
    // A coded repeated input gets no boost and passes the place too.
    let coded = offsets(Some((4, true)));
    assert!(coded[3] == 0. && coded[4] < 0., "{coded:?}");
}

#[test]
fn tiny_buffer_large_key_loan_does_not_invent_credit() {
    let mut r = controller(200_000);
    let mut cfg = RateControlConfig::new(200_000);
    cfg.buffer_ms = 1;
    cfg.keyframe_boost = 64.;
    r.period = 300;
    r.reconfigure(cfg).unwrap();
    let key = r.inter_budget() * 64.;
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(key.round() as u64);
    assert!(r.scheduled_key_debt > r.settings.capacity * 100.);
    // A nominally sized key has no excess: it must not double P budgets
    // just because its actual target debt exceeds the buffer-size clamp.
    assert!((r.budget(false) / r.inter_budget() - 1.).abs() < 0.01);
    for i in 1..900 {
        r.select(
            i % 300 == 0,
            i,
            HINT,
            LayerPosition::FLAT,
            &LayerShare::WHOLE,
        );
        r.feedback(r.last_budget.round() as u64);
    }
    assert!(r.stats.actual_bps / 200_000. < 1.01);
    let before = r.fullness - r.settings.capacity / 2.;
    cfg.target_bps = 100_000;
    r.reconfigure(cfg).unwrap();
    // The debt follows the halved target.
    assert!((r.fullness - r.settings.capacity / 2. - before / 2.).abs() < 0.001);
}

#[test]
fn reserved_key_cycle_does_not_penalize_following_frames() {
    let mut r = controller(500_000);
    for i in 0..90 {
        let key = i % 30 == 0;
        let nominal = if key {
            r.loan_inter_budget() * 8.
        } else {
            r.inter_budget()
        };
        // Rounded packet lengths accumulate less than one bit per frame.
        assert!((r.budget(key) / nominal - 1.).abs() < 0.001, "frame{i}");
        r.select(key, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(nominal.round() as u64);
        if key {
            assert!(r.scheduled_key_debt > r.uniform_budget() * 5.);
        }
    }
    assert!(r.scheduled_key_debt < 0.001);
}

#[test]
fn every_key_borrows_its_plan_and_a_new_key_carries_the_rest() {
    let mut r = controller(500_000);
    let p = r.inter_budget();
    let planned = p * 8.;
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    let overspend = 10_000.;
    r.feedback((planned + overspend).round() as u64);
    // The plan is the loan; the overspend is corrected as debt.
    assert!((r.scheduled_key_debt - (planned - r.uniform_budget())).abs() < 1.);
    let corrected = 1. - overspend / r.settings.capacity;
    assert!((r.budget(false) / p - corrected).abs() < 0.001);
    r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(p.round() as u64);
    let unpaid = r.scheduled_key_debt;
    let before = r.fullness - r.settings.capacity / 2. - unpaid;
    // A requested key borrows its plan too, and its phase repays what
    // was left of the old loan with it: the excess moves by the key's
    // own overspend only (none here).
    r.select(true, 2, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    let planned = r.loan_inter_budget() * r.loan_boost;
    r.feedback(planned.round() as u64);
    let loan = r.loan_inter_budget() * r.loan_boost - r.uniform_budget();
    assert!((r.scheduled_key_debt - loan).abs() < 1.);
    assert!((r.scheduled_key_debt - (planned + unpaid - r.uniform_budget())).abs() < 1.);
    let after = r.fullness - r.settings.capacity / 2. - r.scheduled_key_debt;
    assert!((after - before).abs() < 1.);
}

#[test]
fn period_one_has_no_key_loan_or_phase_correction() {
    let mut r = controller(500_000);
    r.period = 1;
    for i in 0..12 {
        let nominal = r.uniform_budget();
        assert!((r.budget(true) / nominal - 1.).abs() < 0.001);
        r.select(true, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(nominal.round() as u64);
        assert!(r.scheduled_key_debt < 0.001);
    }
}

#[test]
fn live_target_change_scales_the_debt_with_the_target() {
    let mut r = controller(500_000);
    let p = r.inter_budget();
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback((p * 8.).round() as u64);
    for i in 1..5 {
        r.select(false, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(p.round() as u64);
    }
    let share = |r: &LevelEngine| {
        let s = r.settings;
        (r.fullness - s.capacity / 2. - r.scheduled_key_debt) / s.capacity
    };
    let (debt_share, correction) = (share(&r), r.budget(false) / r.inter_budget());
    let actual_debt = r.fullness - r.settings.capacity / 2.;
    r.reconfigure(RateControlConfig::new(250_000)).unwrap();
    assert!((r.fullness - r.settings.capacity / 2. - actual_debt / 2.).abs() < 0.001);
    assert!((share(&r) - debt_share).abs() < 1e-9);
    // The same relative correction, not a doubled one.
    assert!((r.budget(false) / r.inter_budget() - correction).abs() < 1e-6);
    assert!(r.budget(false) < r.inter_budget());
    r.reconfigure(RateControlConfig::new(1_000_000)).unwrap();
    // No fabricated key credit: the excess keeps its share.
    assert!((share(&r) - debt_share).abs() < 1e-9);
}

#[test]
fn enabling_mid_gop_does_not_invent_a_previous_key_reservation() {
    let mut r = controller(500_000);
    r.select(false, 15, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(r.inter_budget().round() as u64);
    assert_eq!(r.scheduled_key_debt, 0.);
}

#[test]
fn tracks_budget_scene_spikes_and_bounded_quantizer_changes() {
    let mut r = controller(500_000);
    let mut previous = [None, None];
    let mut bits = 0u64;
    for i in 0..300 {
        let key = i % 30 == 0;
        let multiplier = if i >= 150 { 3. } else { 1. };
        let busy = multiplier as f32;
        let q = if key {
            plan_key(&mut r, i, CELL_SD * busy)
        } else {
            let facts = PictureFacts {
                mc_sad: FACTS.mc_sad.map(|sad| sad * busy),
                source_change_sad: FACTS.source_change_sad.map(|sad| sad * busy),
                ..FACTS
            };
            plan_inter(&mut r, i, &facts)
        };
        let class = usize::from(key);
        if !key && let Some(old) = previous[class] {
            assert!(q.abs_diff(old) <= 4);
        }
        previous[class] = Some(q);
        let step = 2f64.powf(f64::from(q) / 6.);
        let reference = 2f64.powf(32. / 6.);
        let actual = (500_000. / 30.
            * (reference / step).powf(1.1)
            * multiplier
            * if key { 4. } else { 1. }) as u64;
        code(&mut r, actual);
        if i >= 210 {
            bits += actual;
        }
    }
    let rate = bits as f64 / 3.;
    assert!((rate / 500_000. - 1.).abs() < 0.12, "{rate}");
    assert!(r.stats().buffer_fullness.is_finite());
}
/// The quantizer of the periodic key after 59 inter frames whose
/// unchanged-block share is `still`, at `rate.key_still_boost` `boost`.
fn periodic_key_quantizer(boost: f32, still: f64) -> u32 {
    let mut r = controller_with(500_000, &[("rate.key_still_boost", boost)]);
    let hint = Complexity {
        static_fraction: Some(still),
        ..HINT
    };
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(100_000);
    for i in 1..30 {
        r.select(false, i, hint, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(16_000);
    }
    r.select(true, 30, HINT, LayerPosition::FLAT, &LayerShare::WHOLE)
}
#[test]
fn a_still_scenes_key_is_coded_finer_with_the_still_boost() {
    let plain = periodic_key_quantizer(0., 1.);
    assert!(periodic_key_quantizer(6., 1.) < plain);
    // Moving content (a third of the blocks unchanged) keeps its key.
    assert_eq!(
        periodic_key_quantizer(6., 0.3),
        periodic_key_quantizer(0., 0.3)
    );
}
#[test]
fn a_forced_quantizer_is_coded_as_given_and_never_recoded() {
    let mut r = controller_with(200_000, &[("rate.recode_overflow", 1.)]);
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(40_000);
    r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    let forced = ForcedQuantizer {
        quantizer: 20,
        level: Some(22),
    };
    assert_eq!(r.force(forced), 20);
    assert_eq!(r.recode_quantizer(10_000_000, 1., true), None);
    assert_eq!(r.inter_level(), Some(22));
    r.feedback(10_000_000);
    r.select(false, 2, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    assert!(r.recode_quantizer(10_000_000, 1., true).is_some());
}
#[test]
fn peak_headroom_is_physical_and_live_reconfigure_keeps_history() {
    let mut r = controller(500_000);
    r.fullness = -r.settings.capacity;
    r.occupancy = 0.;
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    assert!(r.last_peak <= r.settings.capacity + r.settings.peak / r.fps);
    r.feedback(20_000);
    let old = r.stats();
    let model = r.learned.clone();
    let mut cfg = RateControlConfig::new(250_000);
    cfg.buffer_ms = 200;
    r.reconfigure(cfg).unwrap();
    assert_eq!(r.stats().total_bits, old.total_bits);
    assert_eq!(r.stats().frames, old.frames);
    assert_eq!(r.learned, model);
    assert_eq!(r.stats().target_bps, 250_000);
    let before = r.stats();
    cfg.target_bps = 0;
    assert!(r.reconfigure(cfg).is_err());
    assert_eq!(r.stats(), before);
}
#[test]
fn key_budget_does_not_drag_following_inter_quantizer() {
    let mut r = controller(500_000);
    r.last_inter_quantizer = Some(40);
    r.current = 20;
    let inter = plan_inter(&mut r, 1, &FACTS);
    let limit = r.level_step();
    assert!(inter.abs_diff(40) <= limit, "{inter}");
    // A flat, cheap key's budget affords a step far finer than the inter
    // level's limit allows an inter frame to move.
    let key = plan_key(&mut r, 30, 0.5);
    assert!(
        key + 2 * limit < inter,
        "key budget must not wait for inter-QP ramps: {key} vs {inter}"
    );
    assert_eq!(r.last_inter_quantizer, Some(inter));
}

#[test]
fn keys_are_never_coarser_than_the_inter_level() {
    // A deep buffer, so the physical allowance does not bind.
    let mut config = RateControlConfig::new(500_000);
    config.buffer_ms = 10_000;
    let mut r = controller(500_000);
    r.reconfigure(config).unwrap();
    // A long repayment phase, so the repayable loan does not bind either.
    r.period = 300;
    plan_key(&mut r, 0, CELL_SD);
    code(&mut r, 100_000);
    // A key whose budget alone would code it coarser than the level is
    // coded at the level.
    r.last_inter_quantizer = Some(20);
    assert_eq!(plan_key(&mut r, 30, 8. * CELL_SD), 20);
    // A budget finer than the level is spent.
    r.last_inter_quantizer = Some(45);
    assert!(plan_key(&mut r, 90, 0.5) < 45);
}

/// A key planned at the inter level's quality is coarsened where the
/// learned key model forecasts it past what the buffers allow.
#[test]
fn a_key_past_its_allowance_is_coarsened_to_it() {
    let mut r = controller(200_000);
    plan_key(&mut r, 0, CELL_SD);
    code(&mut r, 20_000);
    r.last_inter_quantizer = Some(5);
    let q = plan_key(&mut r, 30, CELL_SD);
    let room = r.settings.peak / r.frame_fps + r.settings.capacity - r.occupancy;
    assert!(q > 5, "{q}");
    let forecast = r.learned.key_bits(r.sample_step(q));
    assert!(forecast <= room, "{forecast} over {room}");
}

#[test]
fn an_infinite_key_period_repays_the_key_within_the_horizon() {
    let mut r = controller(500_000);
    r.period = u32::MAX;
    let horizon = r.repay_frames();
    assert_eq!(horizon, 150); // rate.key_repay_seconds 5 at 30 fps
    let key = r.loan_inter_budget() * 8.;
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(key.round() as u64);
    assert!(r.scheduled_key_debt > r.uniform_budget() * 5.);
    for i in 1..u64::from(horizon) {
        let p = r.inter_budget();
        r.select(false, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(p.round() as u64);
    }
    assert!(r.scheduled_key_debt < 1.);
    // After the phase, inter frames get the uniform budget again.
    assert!((r.inter_budget() / r.uniform_budget() - 1.).abs() < 1e-9);
}

#[test]
fn the_first_key_gets_a_larger_budget_by_default() {
    let r = LevelEngine::new(
        RateControlConfig::new(500_000),
        RateModel::QP,
        FrameRate { num: 30, den: 1 },
        30,
        32,
        (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
        640 * 360,
        &RateParams::default(),
        crate::LayerParams::default().rate_control_ladder(1, false),
    )
    .unwrap();
    assert!((r.first_key_boost / r.settings.config.keyframe_boost - 2.5).abs() < 1e-9);
}

#[test]
fn saturation_is_reported_instead_of_fake_padding_or_dropping() {
    let mut cfg = RateControlConfig::new(1000);
    cfg.min_quantizer = Some(51);
    cfg.max_quantizer = Some(51);
    let mut r = LevelEngine::new(
        cfg,
        RateModel::QP,
        FrameRate { num: 30, den: 1 },
        30,
        51,
        (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
        640 * 360,
        &RateParams::default(),
        crate::LayerParams::default().rate_control_ladder(1, false),
    )
    .unwrap();
    for i in 0..5 {
        assert_eq!(
            r.select(i == 0, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE),
            51
        );
        r.feedback(100_000);
    }
    assert_eq!(r.stats().frames, 5);
    assert_eq!(r.stats().total_bits, 500_000);
    assert!(r.stats().buffer_overflows > 0);
    assert!(r.stats().target_unreachable_frames > 0);
}

#[test]
fn layered_structure_gives_base_frames_finer_quantizers() {
    let mut r = controller(3_000_000);
    r.ladder = crate::LayerParams::default().rate_control_ladder(3, false);
    let structure = LayerPosition {
        layer: 0,
        layers: 3,
        position: 0,
        period: 4,
    };
    let positions = structure.cycle();
    r.select(true, 0, HINT, structure, &LayerShare::WHOLE);
    r.feedback(60_000);
    let mut last = Vec::new();
    for i in 1..=40u64 {
        let position = positions[(i % 4) as usize];
        let q = r.select(false, i, HINT, position, &LayerShare::WHOLE);
        r.feedback(if position.layer == 0 { 20_000 } else { 8_000 });
        last.push((position.layer, q));
    }
    let mean = |layer| {
        let qs: Vec<u32> = last[20..]
            .iter()
            .filter(|e| e.0 == layer)
            .map(|e| e.1)
            .collect();
        f64::from(qs.iter().sum::<u32>()) / qs.len() as f64
    };
    assert!(mean(0) < mean(1) && mean(1) < mean(2), "{last:?}");
}

#[test]
fn a_layered_key_is_planned_against_its_mini_gops_mean_not_t0() {
    let mut r = controller(3_000_000);
    r.ladder = crate::LayerParams::default().rate_control_ladder(3, false);
    let structure = LayerPosition {
        layer: 0,
        layers: 3,
        position: 0,
        period: 4,
    };
    // T0 0, T1 +6, T2 +9.09 QP (0.35 / 0.7 / 1): a mean of 6.05 over T0 T2 T1 T2,
    // times `rate.cadence_depth_scale`.
    let depth = f64::from(crate::params::RateParams::default().cadence_depth_scale);
    let mean = r.level_mean_offset(structure);
    assert!((mean - 6.05 * depth).abs() < 0.01, "{mean}");
    assert_eq!(r.level_mean_offset(LayerPosition::FLAT), 0.);
    r.last_inter_quantizer = Some(30);
    let coarse_budget = r.steps[51];
    let flat = r.key_step(coarse_budget);
    r.last_level_mean_offset = mean;
    assert_eq!(r.key_step(coarse_budget), flat);
    r.key_level_mean = 1.;
    let layered = r.key_step(coarse_budget);
    assert!(
        (layered / flat - step_ratio(mean)).abs() < 1e-9,
        "{flat} {layered}"
    );
}

#[test]
fn key_quality_match_plans_a_key_at_its_inter_frames_quality() {
    let mut r = controller(300_000);
    let level = r.steps[40];
    assert_eq!(r.quality_matched_ratio(level), 1., "nothing measured");
    // The last key at step 20 coded MSE 64; its inter frames since
    // reach a quarter of that (6.02 dB): a key at step 10 would match.
    r.last_key_step = Some(20.);
    r.key_quality.observe(true, 64.);
    r.key_quality.observe(false, 16.);
    let bound = (-10. * 4f64.log10() / DB_PER_STEP_OCTAVE).exp2();
    let matched = 20. * bound;
    assert!((r.quality_matched_ratio(18.) - matched / 18.).abs() < 1e-9);
    // Only ever finer: an inter level already finer is kept.
    assert_eq!(r.quality_matched_ratio(5.), 1.);
    // Never further from the level than the gain: a level far coarser
    // than the last key moves by the gain alone.
    assert!((r.quality_matched_ratio(400.) - bound).abs() < 1e-9);
    // Inter frames below the key: no move.
    r.key_quality.observe(true, 16.);
    r.key_quality.observe(false, 64.);
    assert_eq!(r.quality_matched_ratio(18.), 1.);
    // On a still picture the unchanged blocks hold the inter frames'
    // quality whatever the level: their share of the key matches it in
    // full, also where it stands below the last key (step 20 made
    // 6.02 dB coarser: 40).
    r.still_share = 0.5;
    assert!((r.quality_matched_ratio(160.) - (40f64 / 160.).sqrt()).abs() < 1e-3);
    assert_eq!(r.quality_matched_ratio(30.), 1.);
    r.key_quality.observe(true, 64.);
    r.key_quality.observe(false, 16.);
    let coded = bound;
    assert!((r.quality_matched_ratio(400.) - (coded * 10. / 400.).sqrt()).abs() < 1e-3);
    r.still_share = 0.;
    r.key_quality.observe(true, 64.);
    r.key_quality.observe(false, 16.);
    // Off, the key's level step is the inter level's.
    r.last_key_step = Some(r.steps[40]);
    r.last_inter_quantizer = Some(40);
    let coarse_budget = r.steps[51];
    r.key_quality_match = 0.;
    let off = r.key_step(coarse_budget);
    r.key_quality_match = 1.;
    let on = r.key_step(coarse_budget);
    assert!(on < off, "{on} {off}");
}

#[test]
fn frame_intervals_budget_by_time() {
    let mut r = controller(300_000);
    let nominal = r.uniform_budget();
    assert!((nominal - 10_000.).abs() < 1e-9);
    // A frame covering two nominal intervals (half rate, or one dropped
    // camera frame) gets twice the budget and drains twice the buffer.
    r.set_frame_interval(Some(2. / 30.));
    assert!((r.uniform_budget() - 2. * nominal).abs() < 1e-6);
    // The channel drain the flat price and the propagation term read too.
    assert!((r.channel_drain() - 2. * nominal).abs() < 1e-6);
    assert!((r.frame_fps - 15.).abs() < 1e-9);
    r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(20_000);
    assert!((r.stats().actual_bps - 300_000.).abs() < 1e-6);
    r.set_frame_interval(None);
    assert_eq!(r.uniform_budget().to_bits(), nominal.to_bits());
}

#[test]
fn drops_only_when_the_maximum_quantizer_overflows() {
    let mut cfg = RateControlConfig::new(30_000);
    cfg.peak_bps = Some(30_000);
    let mut r = controller(30_000);
    r.reconfigure(cfg).unwrap();
    plan_inter(&mut r, 1, &FACTS);
    code(&mut r, 200_000); // far above the 1000-bit drain, even at max QP
    assert!(!r.should_drop(0), "frame dropping is off by default");
    cfg.frame_drop = true;
    r.reconfigure(cfg).unwrap();
    assert!(r.should_drop(0));
    let occupancy = r.occupancy;
    r.drop_frame();
    assert!((occupancy - r.occupancy - 1_000.).abs() < 1e-6);
    assert_eq!((r.stats().dropped_frames, r.stats().frames), (1, 1));
}

#[test]
fn drops_hold_the_target_rate_bucket_under_a_higher_peak() {
    let mut cfg = RateControlConfig::new(30_000);
    cfg.frame_drop = true; // default peak: twice the target
    let mut r = controller(30_000);
    r.reconfigure(cfg).unwrap();
    plan_inter(&mut r, 1, &FACTS);
    code(&mut r, 1_500); // 1.5x the target per frame, under the peak
    let mut index = 2;
    while !r.should_drop(0) {
        plan_inter(&mut r, index, &FACTS);
        code(&mut r, 1_500);
        index += 1;
        assert!(index < 100, "never dropped");
    }
    assert_eq!(
        r.stats().buffer_overflows,
        0,
        "the peak bucket never filled"
    );
}

#[test]
fn a_second_recode_at_a_repeated_step_is_not_sent_to_the_largest_quantizer() {
    let mut r = controller_with(300_000, &[("rate.recode_overflow", 1.4)]);
    r.period = 300;
    let capacity = r.settings.capacity;
    // A key at 1.2 buffers; then a burst half again past the inter frame's room.
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback((1.2 * capacity) as u64);
    r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    // Planned mid-range, so that both re-codes have coarser quantizers to go to.
    r.current = 20;
    let burst = (1.5 * r.strict_room(false)) as u64;
    let first = r
        .recode_quantizer(burst, 1., true)
        .expect("a burst is re-coded");
    // A step table that repeats the first re-code's step (as AV1's DC table does at low
    // qindex), and a second coding of the same size: no slope is measured.
    let (_, trial_bits) = r.coding.trial.expect("the first coding is the trial");
    let repeated = r.steps[first as usize - 1];
    for step in &mut r.steps[first as usize..=first as usize + 1] {
        *step = repeated;
    }
    r.coding.trial = Some((repeated, trial_bits));
    let second = r
        .recode_quantizer(burst, 1., true)
        .expect("still over: re-coded again");
    assert!(second < r.settings.max, "{second}");
}
#[test]
fn a_burst_just_before_a_key_is_recoded_to_keep_the_keys_room() {
    let mut r = controller_with(300_000, &[("rate.key_reserve", 1.)]);
    r.period = 30;
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(r.uniform_budget() as u64);
    // Far from the key the reserve leaves a burst alone.
    r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    assert_eq!(
        r.recode_quantizer((0.9 * r.settings.capacity) as u64, 1., true),
        None
    );
    r.feedback(r.uniform_budget() as u64);
    for index in 2..26 {
        r.select(false, index, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(r.uniform_budget() as u64);
    }
    // Four frames before the key, 0.9 buffers would leave the key less
    // than its empty-buffer room: re-coded. The room is the peak
    // bucket's now plus four drains, less the key's empty-buffer room.
    r.select(false, 26, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    let room = r.strict_room(false);
    let drain = r.settings.peak / r.frame_fps;
    let peak_room = drain + r.settings.capacity - r.occupancy;
    let expected = peak_room + 4. * drain - r.empty_key_allowance();
    assert!((room - expected.max(r.channel_drain())).abs() < 1.);
    assert!(room < 0.9 * r.settings.capacity);
    let q = r.current;
    let recoded = r.recode_quantizer((0.9 * r.settings.capacity) as u64, 1., true);
    assert!(recoded.is_some_and(|coarser| coarser > q));
    // Off, the same burst stays.
    r.key_reserve = 0.;
    r.current = q;
    r.coding = FrameCoding::default();
    assert_eq!(
        r.recode_quantizer((0.9 * r.settings.capacity) as u64, 1., true),
        None
    );
}
/// Under the strict buffer, a frame off the base chain (L1T2's T1) leaves the
/// next base frame the burst room: its room is one drain, so a burst there is
/// re-coded, while the base frame after it keeps the bucket's room; without a
/// strict buffer the T1 frame is not bounded.
#[test]
fn a_frame_off_the_base_chain_leaves_the_next_base_frame_the_burst_room() {
    let l1t2 = |index: u64| LayerPosition {
        layer: (index % 2) as u8,
        layers: 2,
        position: (index % 2) as u8,
        period: 2,
    };
    let engine = |ceiling: f32| {
        let mut params = settled_engine();
        params.set("rate.recode_overflow", ceiling);
        LevelEngine::new(
            RateControlConfig::new(300_000),
            RateModel::QP,
            FrameRate { num: 30, den: 1 },
            30,
            32,
            (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
            640 * 360,
            &RateParams::from_overrides(&params),
            crate::LayerParams::default().rate_control_ladder(2, false),
        )
        .unwrap()
    };
    let mut r = engine(1.15);
    r.select(true, 0, HINT, l1t2(0), &LayerShare::WHOLE);
    r.feedback(r.uniform_budget() as u64);
    // The T1 frame: a burst of half a buffer fits the bucket but is re-coded.
    r.select(false, 1, HINT, l1t2(1), &LayerShare::WHOLE);
    assert!((r.strict_room(false) - r.channel_drain()).abs() < 1e-9);
    let burst = (0.5 * r.settings.capacity) as u64;
    let q = r.current;
    assert!(
        r.recode_quantizer(burst, 1., false)
            .is_some_and(|coarser| coarser > q)
    );
    r.feedback(r.channel_drain() as u64);
    // The T0 frame after it keeps the bucket's room for the same burst.
    r.select(false, 2, HINT, l1t2(2), &LayerShare::WHOLE);
    assert!(r.strict_room(false) > 0.5 * r.settings.capacity);
    assert_eq!(r.recode_quantizer(burst, 1., false), None);
    // Without the strict buffer, nothing bounds the T1 frame.
    let mut free = engine(0.);
    free.select(true, 0, HINT, l1t2(0), &LayerShare::WHOLE);
    free.feedback(free.uniform_budget() as u64);
    free.select(false, 1, HINT, l1t2(1), &LayerShare::WHOLE);
    assert_eq!(free.recode_quantizer(burst, 1., false), None);
}
#[test]
fn capped_underspend_is_banked_for_at_most_one_buffer() {
    let mut r = controller_with(300_000, &[("rate.max_quality_qp", 30.)]);
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(20_000);
    for i in 1..300 {
        r.select(false, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(50);
    }
    let limit = r.settings.capacity / 2. + r.scheduled_key_debt - r.settings.capacity;
    assert!(r.fullness >= limit - 1e-6, "{} < {limit}", r.fullness);
}

#[test]
fn no_frame_is_finer_than_the_max_quality_qp() {
    // HEVC steps: H.264 QP 24 is quantizer 24 here.
    let mut r = controller_with(3_000_000, &[("rate.max_quality_qp", 24.)]);
    assert!(r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE) >= 24);
    r.feedback(1_000);
    for i in 1..30 {
        assert!(r.select(false, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE) >= 24);
        r.feedback(100);
    }
}

#[test]
fn debit_term_repays_a_lasting_overshoot() {
    // Every inter frame comes in 10% over its budget: a proportional
    // correction alone would settle at a positive debt (the stream above
    // the target line); with the debit term the excess returns to about
    // zero.
    let run = || {
        let mut r = controller(300_000);
        r.period = 300;
        r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback((r.loan_inter_budget() * r.loan_boost).round() as u64);
        for i in 1..900 {
            r.select(false, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
            r.feedback((r.last_budget * 1.1).round() as u64);
        }
        r.excess() / r.settings.capacity
    };
    let debit = run();
    assert!(debit.abs() < 0.01, "{debit}");
}

#[test]
fn debit_term_banks_little_undershoot() {
    let mut r = controller_with(300_000, &[("rate.debit", 1.), ("rate.debit_credit", 0.25)]);
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(20_000);
    for i in 1..300 {
        r.select(false, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(50);
    }
    assert!(r.excess() >= -0.25 * r.settings.capacity - 1e-6);
    assert!(r.budget(false) <= r.inter_budget() * 1.25 + 1e-6);
}

#[test]
fn debit_credit_follows_a_reconfigured_buffer() {
    let mut r = controller_with(300_000, &[("rate.debit", 1.), ("rate.debit_credit", 0.25)]);
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(20_000);
    r.reconfigure(RateControlConfig::new(100_000)).unwrap();
    for i in 1..300 {
        r.select(false, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(50);
    }
    // A quarter of the new (smaller) buffer, not of the old one.
    assert!(r.excess() >= -0.25 * r.settings.capacity - 1e-6);
}

/// Undershoot credit is drawn only under the strict buffer's headroom line
/// (`rate.credit_headroom`): far under it the credited budget is the one
/// drawn without the line, nearer it the budget plans the bucket exactly to
/// the line, and past it the frame plans no credit at all. Without a
/// strict buffer (no re-code ceiling) the line is inert.
#[test]
fn credit_is_drawn_only_under_the_headroom_line() {
    let bank = |credit: f32, headroom: f32, ceiling: f32| {
        let mut r = controller_with(
            300_000,
            &[
                ("rate.debit", 1.),
                ("rate.debit_credit", credit),
                ("rate.credit_headroom", headroom),
                ("rate.recode_overflow", ceiling),
                // The next key's reserve bounds the budget too as the
                // bucket fills; the line alone is under test.
                ("rate.key_reserve", 0.),
            ],
        );
        r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(20_000);
        for i in 1..60 {
            r.select(false, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
            r.feedback(50);
        }
        r
    };
    let mut free = bank(1., 1., 1.15);
    let mut held = bank(1., 0.5, 1.15);
    let mut none = bank(0., 0.5, 1.15);
    let mut inert = bank(1., 0.5, 0.);
    let budgets = |fill: f64, arms: [&mut LevelEngine; 4]| {
        arms.map(|r| {
            r.strict_occupancy = fill * r.settings.capacity;
            r.budget(false)
        })
    };
    let [f, h, n, _] = budgets(0., [&mut free, &mut held, &mut none, &mut inert]);
    assert!(f > n * 1.5, "credit banked: {f} against {n}");
    assert!((h - f).abs() < 1e-6, "far under the line: {h} against {f}");
    // The fill whose line falls midway between the budgets with and
    // without credit.
    let line = f64::midpoint(n, f);
    let fill = 0.5 - (line - held.channel_drain()) / held.settings.capacity;
    let [f, h, n, _] = budgets(fill, [&mut free, &mut held, &mut none, &mut inert]);
    assert!(n < line && line < f, "line {line} between {n} and {f}");
    assert!((h - line).abs() < 1e-6, "to the line: {h} against {line}");
    let [f, h, n, i] = budgets(0.8, [&mut free, &mut held, &mut none, &mut inert]);
    assert!((h - n).abs() < 1e-6, "past the line: {h} against {n}");
    assert!(
        (i - f).abs() < 1e-6,
        "inert without a ceiling: {i} against {f}"
    );
}

#[test]
fn a_refined_frames_extra_is_repaid_by_the_frames_after_it() {
    let mut r = controller_with(300_000, &[]);
    r.period = 30;
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(r.uniform_budget() as u64 * 4);
    r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.last_refine_applied = true;
    r.feedback(r.uniform_budget() as u64 * 6);
    // The loan left, spread evenly over the phase's frames still to code.
    let frames = f64::from(r.repay_frames() - r.frames_since_key);
    let repayment = r.uniform_budget() - r.loan_inter_budget();
    assert!(
        (repayment * frames - r.scheduled_key_debt).abs() < 1e-6 * r.scheduled_key_debt,
        "{repayment} x {frames} against {}",
        r.scheduled_key_debt
    );
}

#[test]
fn cross_layer_reallocated_bits_preserve_period_ledger_room() {
    let mut lower = controller_with(100_000, &[("rate.period_ceiling", 1.)]);
    let mut upper = controller_with(400_000, &[("rate.period_ceiling", 1.)]);
    lower.period = 60;
    upper.period = 60;
    lower.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    lower.feedback(3_000);
    upper.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    upper.feedback(12_000);
    for i in 1..59 {
        lower.select(false, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        lower.feedback(333);
        lower.forfeit_unspent_inter_bits(3_000.);
        let share = LayerShare {
            reallocated_bits: 3_000.,
            ..LayerShare::WHOLE
        };
        upper.select(false, i, HINT, LayerPosition::FLAT, &share);
        upper.feedback(13_333 + 3_000);
    }
    // On frame 59 (1 frame left in the 2 s period), upper spent its exact
    // 400 kbps target plus the 3 kbit/frame forfeited by lower, so its
    // cross-layer-adjusted ledger debt is ~0 rather than +174 kbit.
    let share = LayerShare {
        reallocated_bits: 3_000.,
        ..LayerShare::WHOLE
    };
    upper.select(false, 59, HINT, LayerPosition::FLAT, &share);
    let room = upper.ledger_room(false);
    assert!(room > 12_000., "expected uncrushed ledger room, got {room}");
}

/// The first-key cap and causal R2 refinement on (their defaults are off at the
/// 11-23 baseline).
const R2_ON: &[(&str, f32)] = &[
    ("rate.key_cap_frames_first", 12.0),
    ("rate.first_key_keep_loan", 1.0),
    ("rate.first_key_refine_qp", 9.0),
    ("rate.first_key_refine_frame", 2.0),
    ("rate.first_key_refine_mv_shoulder", 1.0),
    ("rate.first_key_refine_cam_shoulder", 1.0),
    ("rate.first_key_refine_cam_scale", 2.0),
    ("rate.first_key_error_damp", 0.7),
    ("rate.first_key_refine_inter_8x8", 1.0),
    ("rate.first_key_refine_rd_split", 1.0),
    ("rate.first_key_refine_lambda_scale", 0.7),
];

#[test]
fn r2_respects_spatial_min_inter_quantizer_and_skips_recode_learning() {
    let mut r = controller_with(500_000, R2_ON);
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(120_000);
    r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(15_000);

    // Spatial layer floor above the refined target must not be bypassed.
    let share = LayerShare {
        min_inter_quantizer: Some(36),
        ..LayerShare::WHOLE
    };
    let q2 = r.select(false, 2, HINT, LayerPosition::FLAT, &share);
    assert!(q2 >= 36);
    if r.first_key_mc_block_refine(q2).is_some() {
        let shifted = r.apply_first_key_mc_frame_shift(9.0);
        assert!(shifted >= 36, "R2 bypassed min_inter_quantizer: {shifted}");
    }

    // Neither a discarded overflow recode of an R2 frame nor its kept coding
    // teaches the learned model (a refinement is a deliberate investment).
    let mut r2 = controller_with(500_000, R2_ON);
    r2.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r2.feedback(120_000);
    r2.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r2.feedback(15_000);
    let model_before = r2.learned.clone();
    let q = r2.select(false, 2, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    assert!(r2.first_key_mc_block_refine(q).is_some());
    r2.apply_first_key_mc_frame_shift(6.0);
    r2.record_external_recode(q + 4, 400_000, 1.);
    assert_eq!(r2.learned, model_before, "R2 recode polluted the model");
    code(&mut r2, 100_000);
    assert_eq!(r2.learned, model_before, "R2 coding polluted the model");
}

/// The refinement pass each frame is offered, frame `i` coded at
/// `positions[i]`, a key where `keys` holds its index (frame 0 always), with
/// `rate.first_key_refine_frame` at `frame`.
fn refine_passes(frame: f32, keys: &[u64], positions: &[LayerPosition]) -> Vec<Option<u8>> {
    let mut params = R2_ON.to_vec();
    params.push(("rate.first_key_refine_frame", frame));
    let mut r = controller_with(500_000, &params);
    (0..positions.len() as u64)
        .map(|index| {
            let key = index == 0 || keys.contains(&index);
            r.select(
                key,
                index,
                HINT,
                positions[index as usize],
                &LayerShare::WHOLE,
            );
            let pass = r.first_key_refine_pass().filter(|_| !key);
            r.feedback(if key { 120_000 } else { 15_000 });
            pass
        })
        .collect()
}

/// `frames` positions of a structure repeating `cycle` from the key.
fn repeating(cycle: &[LayerPosition], frames: usize) -> Vec<LayerPosition> {
    cycle.iter().copied().cycle().take(frames).collect()
}

/// The frame indices offered a pass, with the pass.
fn offered(passes: &[Option<u8>]) -> Vec<(usize, u8)> {
    passes
        .iter()
        .enumerate()
        .filter_map(|(index, pass)| pass.map(|pass| (index, pass)))
        .collect()
}

fn l1t3() -> Vec<LayerPosition> {
    LayerPosition {
        layer: 0,
        layers: 3,
        position: 0,
        period: 4,
    }
    .cycle()
}

#[test]
fn the_first_key_is_refined_on_a_frame_that_refreshes_the_base_chain() {
    let flat = repeating(&[LayerPosition::FLAT], 10);
    assert_eq!(offered(&refine_passes(2., &[], &flat)), [(2, 0)]);
    // L1T3 from the key: frames 1-3 are T2, T1, T2; the T0 frame 4 refines.
    assert_eq!(
        offered(&refine_passes(2., &[], &repeating(&l1t3(), 10))),
        [(4, 0)]
    );
    // Split: the two passes on the first two base-chain frames.
    assert_eq!(offered(&refine_passes(3., &[], &flat)), [(1, 1), (2, 2)]);
    assert_eq!(
        offered(&refine_passes(3., &[], &repeating(&l1t3(), 10))),
        [(4, 1), (8, 2)]
    );
}

#[test]
fn a_later_key_expires_the_passes_already_due() {
    let flat = repeating(&[LayerPosition::FLAT], 10);
    // Flat, as index-based scheduling did: a key at the due frame leaves
    // nothing to refine; a key before it leaves the pass scheduled; a key
    // after it changes nothing.
    assert_eq!(offered(&refine_passes(2., &[2], &flat)), []);
    assert_eq!(offered(&refine_passes(2., &[1], &flat)), [(2, 0)]);
    for key in [3, 4] {
        assert_eq!(offered(&refine_passes(2., &[key], &flat)), [(2, 0)]);
    }
    // Split, a key between the passes: the second pass expires with it.
    assert_eq!(offered(&refine_passes(3., &[2], &flat)), [(1, 1)]);
    // L1T3, the deferred pass expires on a key before the T0 frame.
    let mut layered = repeating(&l1t3(), 3);
    layered.extend(repeating(&l1t3(), 7));
    assert_eq!(offered(&refine_passes(2., &[3], &layered)), []);
    // Split under L1T3: a key between frame 4's pass and frame 8's.
    let mut layered = repeating(&l1t3(), 6);
    layered.extend(repeating(&l1t3(), 8));
    assert_eq!(offered(&refine_passes(3., &[6], &layered)), [(4, 1)]);
}

#[test]
fn a_decimated_enhancement_layer_refines_on_its_flat_chain() {
    use crate::spatial::{InterLayerMode, SpatialStructure};
    // Two spatial layers, L1T3, S1 every second unit, predicting from S0:
    // S1 is a flat chain signalled at temporal ID 1 or more
    // (`decimated_enhancement_temporal_id`), every picture of it refreshing
    // the chain later S1 pictures predict from.
    let mut plan = SpatialStructure::with_layers(2, 3, 2, InterLayerMode::On, false);
    let mut s0 = Vec::new();
    let mut s1 = Vec::new();
    for unit in 0..16 {
        for layer in plan.next_temporal_unit_layers(unit == 0, 2).layer_plans() {
            let chain = if layer.spatial_id == 0 {
                &mut s0
            } else {
                &mut s1
            };
            chain.push(layer.references.position);
            if layer.spatial_id == 1 && layer.layer_frame_index > 0 {
                assert!(layer.temporal_id >= 1, "S1 not decimated: {layer:?}");
                assert!(!layer.references.refresh.is_empty());
            }
        }
    }
    assert!(s1.iter().all(|position| position.refreshes_base_chain()));
    assert_eq!(offered(&refine_passes(2., &[], &s1)), [(2, 0)]);
    // S0 keeps its own L1T3 chain: T1 and T2 pictures do not refresh it.
    assert_eq!(offered(&refine_passes(2., &[], &s0)), [(4, 0)]);
}

#[test]
fn periodic_key_cap_lifts_on_fixed_camera() {
    let mut r = controller_with(
        500_000,
        &[
            ("rate.key_cap_buffer", 0.4),
            ("rate.key_cap_buffer_first", 1.0),
            ("rate.key_cap_buffer_still", 1.0),
        ],
    );
    // Frame 0 uses key_cap_buffer_first (1.0), unaffected by periodic cap.
    assert!((r.key_cap_buffer() - 1.0).abs() < 1e-6);
    r.stats.frames = 100;
    r.still_frames = 100;
    // Moving / crowd scene (still_share <= 0.80) keeps the tight 0.40 cap.
    r.still_share = 0.50;
    assert!((r.key_cap_buffer() - 0.4).abs() < 1e-6);
    r.still_share = 0.80;
    assert!((r.key_cap_buffer() - 0.4).abs() < 1e-6);
    // Seated talking head (still_share = 0.85 -> fixed_camera = 0.25) lifts to 0.55.
    r.still_share = 0.85;
    assert!((r.key_cap_buffer() - 0.55).abs() < 1e-6);
    // Frozen static camera (still_share = 1.0 -> fixed_camera = 1.0) lifts to 1.0.
    r.still_share = 1.0;
    assert!((r.key_cap_buffer() - 1.0).abs() < 1e-6);
}

/// A controller with the engine's defaults and `overrides`, at `target`.
fn engine_controller(target: u64, overrides: &[(&str, f32)]) -> LevelEngine {
    let mut params = crate::ParamOverrides::default();
    for &(name, value) in overrides {
        params.set(name, value);
    }
    LevelEngine::new(
        RateControlConfig::new(target),
        RateModel::QP,
        FrameRate { num: 30, den: 1 },
        30,
        32,
        (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
        640 * 360,
        &RateParams::from_overrides(&params),
        crate::LayerParams::default().rate_control_ladder(1, false),
    )
    .unwrap()
}
/// Code `frames` frames of a synthetic source (bits inversely
/// proportional to the quantizer step, keys eight times an inter frame)
/// with keys at `keys`, acknowledging each frame; per frame, the
/// quantizer, the planned budget and the bits.
fn synthetic_run(r: &mut LevelEngine, frames: u64, keys: &[u64]) -> Vec<(u32, f64, u64)> {
    const INTER_BITS_AT_UNIT_STEP: f64 = 1.0e6;
    const KEY_TO_INTER: f64 = 8.;
    (0..frames)
        .map(|i| {
            let key = keys.contains(&i);
            let q = r.select(key, i, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
            let planned = r.last_budget;
            let scale = if key { KEY_TO_INTER } else { 1. };
            let bits = (INTER_BITS_AT_UNIT_STEP * scale / r.steps[q as usize]).round() as u64;
            r.feedback(bits);
            r.acknowledge_frame(i);
            (q, planned, bits)
        })
        .collect()
}
#[test]
fn loss_aware_without_loss_codes_as_off() {
    let keys = [0, 300, 301, 450];
    let off = synthetic_run(&mut engine_controller(1_000_000, &[]), 600, &keys);
    let mut on = engine_controller(1_000_000, &[("rate.loss_aware", 1.)]);
    let on = synthetic_run(&mut on, 600, &keys);
    assert_eq!(off, on);
}
#[test]
fn loss_aware_caps_keys_and_holds_the_rate_over_a_long_run() {
    const TARGET: u64 = 1_000_000;
    const FRAMES: u64 = 900;
    let keys = [0, 450];
    let mut off = engine_controller(TARGET, &[]);
    let off_bits: u64 = synthetic_run(&mut off, FRAMES, &keys)
        .iter()
        .map(|f| f.2)
        .sum();
    let mut on = engine_controller(TARGET, &[("rate.loss_aware", 1.), ("rate.loss_rate", 0.1)]);
    let run = synthetic_run(&mut on, FRAMES, &keys);
    let cap = on
        .loss
        .key_cap_bits(on.uniform_budget())
        .expect("capped at 10% loss");
    for &k in &keys {
        assert!(
            run[k as usize].1 <= cap + 1.,
            "key {k} planned {} over {cap}",
            run[k as usize].1
        );
    }
    let on_bits: u64 = run.iter().map(|f| f.2).sum();
    let seconds = FRAMES as f64 / 30.;
    let on_kbps = on_bits as f64 / seconds / 1000.;
    let off_kbps = off_bits as f64 / seconds / 1000.;
    // The capped keys' savings are spent, not lost; nothing is overspent.
    assert!(on_kbps <= TARGET as f64 / 1000. * 1.02, "{on_kbps} kbps");
    assert!(
        (on_kbps / off_kbps - 1.).abs() < 0.03,
        "{on_kbps} vs {off_kbps} kbps"
    );
    // The key loans are repaid by the end of the run.
    assert!(
        on.scheduled_key_debt < on.uniform_budget(),
        "{}",
        on.scheduled_key_debt
    );
}

/// The realised block offset of a frame is a mean of its blocks' offsets,
/// so it never passes the largest of them: the planner's total weight is
/// the same measure as the offset squares' and holds them. (Read against the
/// temporal hint, a smaller measure, AV1 medium `fit_static_otw283` with the
/// early skip realised +39 QP from +3 QP squares and its level ran away.)
#[test]
fn realised_block_offset_stays_within_its_blocks_offsets() {
    use nc_analysis::grid::Grid;
    use nc_analysis::preanalysis::{BlockStats, PreAnalysis};
    const SIDE: usize = 4;
    const REFINED_OFFSET: f64 = 3.;
    let mut overrides = crate::ParamOverrides::default();
    overrides.set("rate.aq_strength", 0.);
    overrides.set("persist.reuse", 1.);
    let mut aq = crate::aq::BlockAq::new(&overrides, 3, usize::MAX).unwrap();
    // Every cell has a residual; three quarters of them get the offset.
    let pre = PreAnalysis::from_blocks(
        Grid::from_cells(
            SIDE,
            SIDE,
            vec![BlockStats::new(0, 100 * 64, Some(2_000), false); SIDE * SIDE],
        ),
        0.,
    );
    let reuse: Vec<f64> = (0..SIDE * SIDE)
        .map(|cell| {
            if cell < 3 * SIDE * SIDE / 4 {
                REFINED_OFFSET
            } else {
                0.
            }
        })
        .collect();
    aq.plan(&pre, Some(&reuse));
    assert!(aq.active());
    aq.complete_weights(&pre, false);
    // Every 8x8 cell's weight and offset, as the realised leaves give them.
    let cells: Vec<(f64, f64)> = (0..SIDE * SIDE)
        .map(|cell| crate::partition::Block::square(8 * (cell % SIDE), 8 * (cell / SIDE), 3))
        .map(|block| (aq.block_weight(&block), aq.offset_qp(&block)))
        .filter(|&(_, offset)| offset != 0.)
        .collect();
    let part: f64 = cells.iter().map(|(weight, _)| weight).sum();
    assert!(part <= aq.total_weight(), "{part} > {}", aq.total_weight());
    let realised = crate::rate_control::block_terms::price::effective_block_offset(
        aq.total_weight(),
        cells.into_iter(),
    );
    assert!(realised > 0. && realised <= REFINED_OFFSET, "{realised}");
}

/// An inter frame whose motion was not measured (a reference without its
/// source's levels) is charged its bits as a measured one is, and does not
/// feed the running stillness.
#[test]
fn an_unmeasured_inter_frame_is_charged_and_does_not_move_the_stillness() {
    let unmeasured = Complexity {
        temporal: None,
        static_fraction: None,
        ..HINT
    };
    let run = |third: Complexity| {
        let mut r = controller(500_000);
        r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(100_000);
        r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(10_000);
        let before = r.still_share;
        r.select(false, 3, third, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(30_000);
        (before, r.still_share, r.fullness)
    };
    let measured = run(Complexity {
        static_fraction: Some(1.),
        ..HINT
    });
    let (before, still, fullness) = run(unmeasured);
    assert_eq!(before, measured.0);
    assert_eq!(still, before);
    assert_ne!(measured.1, before);
    assert_eq!(fullness, measured.2);
}

#[test]
fn the_refinement_shift_leaves_the_plans_forecast() {
    let mut r = controller(500_000);
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(200_000);
    let q = r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    let planned = r.last_predicted;
    let shifted = r.apply_first_key_mc_frame_shift(6.);
    assert!(shifted < q);
    assert_eq!(
        r.last_predicted, planned,
        "the plan's forecast is untouched"
    );
}

#[test]
fn a_frame_overrunning_a_strict_buffer_is_recoded_past_the_recode_limit() {
    let mut config = RateControlConfig::new(500_000);
    config.strict_buffer = true;
    let mut strict = controller_for(config).unwrap();
    config.strict_buffer = false;
    let mut lax = controller_for(config).unwrap();
    for r in [&mut strict, &mut lax] {
        r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r.feedback(100_000);
        r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        // The buffer holds 1,000 bits more; the frame's codings are spent.
        r.strict_occupancy = r.settings.capacity - 1_000.;
        r.coding.recodes = r.recode.max;
    }
    let current = strict.current;
    let recoded = strict.recode_quantizer(5_000, 1., true);
    assert!(recoded.is_some_and(|q| q > current), "{recoded:?}");
    assert_eq!(
        lax.recode_quantizer(5_000, 1., true),
        None,
        "the limit holds without a strict buffer"
    );
    // Within the buffer's own room nothing is re-coded past the limit.
    assert_eq!(strict.recode_quantizer(500, 1., true), None);
}
