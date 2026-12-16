//! The learned size model (`size_model/learned.rs`) inside the level
//! engine.

use super::*;

/// The learned size model's level solve returns, of
/// the two table steps whose forecasts bracket the budget (the finest that
/// fits, and the one finer), the one nearer the budget in ratio, or the
/// table's coarsest, over the whole planning table: past the fitted step
/// range the forecast falls on at the edge's slope, so a budget only a step
/// past it meets is met there.
#[test]
fn learned_level_step_fits_the_budget_over_the_whole_table() {
    let mut r = learned_controller(&[]);
    // A planning table running past the fitted range (ends near 570).
    r.steps = (0..=80).map(|q| 2f64.powf(f64::from(q) / 6.)).collect();
    r.settings.max = 80;
    let model = r.learned.clone();
    // Each forecast with its margin (cold: the model has learnt nothing).
    let total = |q: u32| model.bits(0, r.sample_step(q)) * model.margin(0).exp();
    let mut past_the_range = false;
    for budget in [2., 200., 2_000., 20_000., 200_000.] {
        let step = r.learned_level_step(budget, 0., LayerPosition::FLAT, 1, 1.);
        let q = r.quantizer_for(step);
        if total(q) <= budget {
            // The finest that fits, kept where the one finer is further off.
            assert!(
                q == r.settings.min
                    || (total(q - 1) > budget && total(q - 1) * total(q) >= budget * budget),
                "{budget}: q {q}"
            );
        } else {
            // The table's coarsest, where nothing fits; else the one finer
            // than the finest that fits, nearer the budget.
            assert!(
                q == r.settings.max
                    || (total(q + 1) <= budget && total(q) * total(q + 1) < budget * budget),
                "{budget}: q {q}"
            );
        }
        past_the_range |= r.sample_step(q) > 570.;
    }
    assert!(past_the_range);
}

/// A level engine on the learned size model with an AV1 inter picture
/// planned and selected.
fn learned_controller(overrides: &[(&str, f32)]) -> LevelEngine {
    use crate::config::Codec;
    let mut all = vec![("rate.cadence_period", 1.)];
    all.extend_from_slice(overrides);
    let mut r = controller_with(500_000, &all);
    r.set_codec(Codec::Av1);
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(40_000);
    plan_inter(&mut r, 1, &FACTS);
    r
}

/// The learned model learns a picture's first coding at the step the
/// encoder signalled, not the planned one: past the codec's coarsest
/// quantizer the planned index only raises lambda (H.264 planned QP 57,
/// step 452.5, against signalled QP 51, 226.3), which the forecast takes
/// off at the codec's headroom elasticity, learning and planning alike.
#[test]
fn the_learned_model_learns_the_signalled_step() {
    let mut r = learned_controller(&[]);
    let role = crate::rate_control::size_model::PICTURE;
    let planned = r.sample_step(r.current);
    let signalled = planned / 2.;
    r.set_max_signalled_step(signalled);
    let bits = 3_000;
    r.observe_coding(signalled, signalled, bits);
    r.observe_kept_coding(bits, None);
    let model = r.learned;
    // The planned step's forecast is the coding learnt.
    let forecast = model.bits(role, planned);
    assert!((forecast / bits as f64 - 1.).abs() < 1e-3, "{forecast}");
    // Lambda headroom: past the signalled step the forecast falls at the
    // codec's elasticity (AV1 0.64), not the network's step response.
    let at_signalled = model.bits(role, signalled);
    assert!((at_signalled / forecast - 2_f64.powf(0.64)).abs() < 1e-3);
    assert!((model.bits(role, 2. * planned) / forecast - 2_f64.powf(-0.64)).abs() < 1e-3);
}

/// Of a picture the encoder re-coded under its tighter hard room, the
/// learned model learns the first coding alone (the trial), not the kept
/// one; and with the hard room known the controller solves the retry
/// itself rather than keeping a trial inside its own room.
#[test]
fn the_learned_model_learns_the_first_trial_and_retries_under_the_hard_room() {
    let mut r = learned_controller(&[("rate.recode_overflow", 1.4)]);
    let role = crate::rate_control::size_model::PICTURE;
    let step = r.sample_step(r.current);
    let room = r.recode_room();
    let bits = (0.5 * room) as u64;
    r.set_hard_room(Some((0.1 * room) as u64));
    let planned = r.current;
    r.observe_coding(step, step, bits);
    let retry = r
        .recode_quantizer(bits, 1., false)
        .expect("over the hard room");
    assert!(retry > planned);
    // The kept coding at the coarser retry teaches nothing more.
    r.observe_coding(r.sample_step(retry), r.sample_step(retry), bits / 5);
    r.observe_kept_coding(bits / 5, None);
    let learnt = r.learned.bits(role, step);
    r.observe_coding(r.sample_step(retry), r.sample_step(retry), bits / 5);
    assert!((r.learned.bits(role, step) / learnt - 1.).abs() < 1e-9);
    assert!((learnt / bits as f64 - 1.).abs() < 1e-3);
}

/// Each inter picture is planned with its role's margin: the cold one
/// before the role has learnt, then smaller with each first coding.
#[test]
fn an_inter_picture_plans_with_its_roles_margin() {
    let facts = FACTS;
    let mut r = learned_controller(&[]);
    let mut held = r.learned_margin();
    assert!(held > 0.);
    for index in 1..6 {
        let forecast = r.learned.bits(0, r.sample_step(r.current));
        code(&mut r, (forecast * 2.).round() as u64);
        plan_inter(&mut r, index + 1, &facts);
        assert!(r.learned_margin() < held, "{index}");
        held = r.learned_margin();
    }
}

/// The learned model gives no drop floor before it has planned an inter
/// picture from measured motion facts: its forecast then reads no content
/// (review 2026-12-08, finding 4: as a floor it dropped the first inter
/// picture of a 320x192 H.264 stripe pan at 2 kbit/s that form 0 codes).
#[test]
fn the_learned_drop_floor_waits_for_inter_facts() {
    use crate::config::Codec;
    let mut r = controller(2_000);
    r.set_codec(Codec::H264);
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(3_000);
    assert_eq!(r.smallest_inter_bits(), None);
    let role = RoleInputs {
        temporal: 0,
        base: false,
        referenced: true,
    };
    // A picture without motion facts (no reference analysed) gives none.
    r.plan_learned(&PictureFacts::default(), &[role; CadenceRole::COUNT], role);
    assert_eq!(r.smallest_inter_bits(), None);
    let facts = PictureFacts {
        mc_sad: Some(3.),
        zero_motion_sad: Some(6.),
        ..PictureFacts::default()
    };
    r.plan_learned(&facts, &[role; CadenceRole::COUNT], role);
    assert!(r.smallest_inter_bits().is_some());
}

/// An inter picture's re-code is solved from the learned model's step
/// response scaled through the trial, warm or cold: the trial is itself
/// the observation the cold forecast lacked.
#[test]
fn an_inter_picture_retries_from_the_learned_step_response() {
    use crate::rate_control::size_model::PICTURE;
    let facts = FACTS;
    let mut r = learned_controller(&[("rate.recode_overflow", 1.4)]);
    let cold = learned_controller(&[("rate.recode_overflow", 1.4)]);
    for index in 1..4 {
        if index > 1 {
            plan_inter(&mut r, index, &facts);
        }
        let forecast = r.learned.bits(PICTURE, r.sample_step(r.current));
        code(&mut r, forecast.round() as u64);
    }
    plan_inter(&mut r, 4, &facts);
    let retry = |mut r: LevelEngine| {
        let (planned, step) = (r.current, r.sample_step(r.current));
        let bits = (3. * r.recode_room()) as u64;
        r.observe_coding(step, step, bits);
        let goal = (r.recode.fill * r.buffer_recode_room()).min(r.recode_room());
        let model = r.learned.clone();
        let scale = bits as f64 / model.bits(PICTURE, step);
        let fit = (planned + 1..=r.settings.max)
            .find(|&q| model.bits(PICTURE, r.sample_step(q)) * scale <= goal)
            .unwrap_or(r.settings.max);
        (r.recode_quantizer(bits, 1., false).unwrap(), fit)
    };
    let (q, fit) = retry(r);
    assert_eq!(q, fit);
    let (q, fit) = retry(cold);
    assert_eq!(q, fit);
}

/// A learned inter picture's re-code (review 2026-12-09, finding 2): its
/// forecast context stays as planned through the retry (the trial is
/// published only when the picture is kept), and a steered trial is
/// anchored at the effective step its blocks realised, the retry priced at
/// the planned map it will carry.
#[test]
fn a_learned_retry_reads_its_planned_context_and_its_realised_step() {
    use crate::rate_control::size_model::PICTURE;
    let facts = FACTS;
    let mut r = learned_controller(&[("rate.recode_overflow", 1.4)]);
    for index in 1..4 {
        if index > 1 {
            plan_inter(&mut r, index, &facts);
        }
        let forecast = r.learned.bits(PICTURE, r.sample_step(r.current));
        code(&mut r, forecast.round() as u64);
    }
    plan_inter(&mut r, 4, &facts);
    let (planned, step) = (r.current, r.sample_step(r.current));
    let before = r.learned.bits(PICTURE, step);
    let bits = (3. * r.recode_room()) as u64;
    r.observe_coding(step, step, bits);
    let model = r.learned.clone();
    assert_eq!(
        model.bits(PICTURE, step),
        before,
        "the context stays as planned"
    );
    let realised = 1.5;
    let goal = (r.recode.fill * r.buffer_recode_room()).min(r.recode_room());
    let retry_ratio = r.block_ratio;
    let scale = bits as f64 / model.bits(PICTURE, step * realised);
    let fit = (planned + 1..=r.settings.max)
        .find(|&q| model.bits(PICTURE, r.sample_step(q) * retry_ratio) * scale <= goal)
        .unwrap_or(r.settings.max);
    let at_planned = bits as f64 / model.bits(PICTURE, step);
    let unanchored = (planned + 1..=r.settings.max)
        .find(|&q| model.bits(PICTURE, r.sample_step(q)) * at_planned <= goal)
        .unwrap_or(r.settings.max);
    assert!(fit > unanchored, "{fit} vs {unanchored}");
    assert_eq!(r.recode_quantizer(bits, realised, true), Some(fit));
    // Kept: published for the pictures after it.
    r.observe_kept_coding(bits, Some(0.5));
    assert_ne!(r.learned.bits(PICTURE, step), before);
}

/// A first key planned by the learned key model and steered coarser on its
/// trial retries from the key model's response, anchored at its realised
/// step; where that response is flat (past the key fit's step range) and
/// still over goal, it takes the realised-step slope rule, not the
/// coarsest quantizer (review 2026-12-09, finding 2).
#[test]
fn a_steered_first_key_retries_on_the_key_model_or_the_slope_rule() {
    let key = || {
        let mut r = controller_with(500_000, &[("rate.recode_overflow", 1.4)]);
        r.set_codec(crate::config::Codec::Av1);
        r.plan_learned_key(12.);
        r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
        r
    };
    let mut r = key();
    let model = r.learned.clone();
    let (planned, step) = (r.current, r.sample_step(r.current));
    let bits = (3. * r.recode_room()) as u64;
    let goal = (r.recode.fill * r.buffer_recode_room()).min(r.recode_room());
    let realised = 1.2;
    let scale = bits as f64 / model.key_bits(step * realised);
    let fit = (planned + 1..=r.settings.max)
        .find(|&q| model.key_bits(r.sample_step(q) * r.block_ratio) * scale <= goal);
    assert_eq!(key().recode_quantizer(bits, realised, true), fit);
    // Past the fitted range the key model is flat: the slope rule decides.
    // The last quantizer inside the key fit's step range (ln step 5.10):
    // every coarser candidate reads the range's edge.
    let top = (planned..r.settings.max)
        .take_while(|&q| r.sample_step(q).ln() < 5.09)
        .last()
        .expect("a quantizer inside the key fit's step range");
    r.current = top;
    let retry = r
        .recode_quantizer((1.5 * r.recode_room()) as u64, 1., false)
        .unwrap();
    assert!(retry > top && retry < r.settings.max, "{top} -> {retry}");
}

/// A learned inter retry, set up as [`a_learned_retry_reads_its_planned_context_and_its_realised_step`]
/// with the signalled ceiling at `ceiling` x the planned base step: the
/// controller, the trial's bits and the retry goal.
fn retry_in_headroom(ceiling: f64) -> (LevelEngine, u64, f64) {
    let facts = FACTS;
    let mut r = learned_controller(&[("rate.recode_overflow", 1.4)]);
    plan_inter(&mut r, 2, &facts);
    let base = r.sample_step(r.current);
    r.set_max_signalled_step(ceiling * base);
    let bits = (3. * r.recode_room()) as u64;
    r.observe_coding(base.min(ceiling * base), base.min(ceiling * base), bits);
    let goal = (r.recode.fill * r.buffer_recode_room()).min(r.recode_room());
    (r, bits, goal)
}

/// The retry quantizer the learned model fits for a trial of `bits` priced
/// at `trial` bits, candidates priced by `candidate` (review 2026-12-09,
/// re-review: each candidate's base clamped first, lambda from the base,
/// the block ratio on the signalled step).
fn fitted(r: &LevelEngine, bits: u64, goal: f64, trial: f64, retry_ratio: f64) -> u32 {
    use crate::rate_control::size_model::PICTURE;
    let model = &r.learned;
    let scale = bits as f64 / trial;
    (r.current + 1..=r.settings.max)
        .find(|&q| {
            let base = r.sample_step(q);
            let signalled = model.signalled_step(base);
            model.bits_coded(PICTURE, signalled * retry_ratio, base / signalled) * scale <= goal
        })
        .unwrap_or(r.settings.max)
}

/// A trial planned in lambda headroom (base 1.2x the signalled ceiling)
/// with a fine map (realised ratio 0.65): the encoder codes it at the
/// ceiling x 0.65 with lambda x 1.44. The retry is anchored there, not at
/// base x 0.65 = 0.78 of the ceiling read as a native step, and its
/// coarser candidates go further into headroom at that map, rather than
/// reading native steps up to the ceiling first.
#[test]
fn a_fine_map_in_headroom_retries_from_its_coded_step_and_lambda() {
    use crate::rate_control::size_model::PICTURE;
    let (mut r, bits, goal) = retry_in_headroom(1. / 1.2);
    let model = r.learned.clone();
    let base = r.sample_step(r.current);
    let ceiling = model.signalled_step(base);
    let (effective, lambda_scale) = (ceiling * 0.65, (base / ceiling).powi(2));
    let trial = model.bits_coded(PICTURE, effective, base / ceiling);
    let fit = fitted(&r, bits, goal, trial, 0.65);
    let as_headroom = model.bits(PICTURE, base * 0.65);
    assert!(
        (trial / as_headroom - 1.).abs() > 0.05,
        "{trial} vs {as_headroom}"
    );
    r.note_trial(effective, lambda_scale);
    assert_eq!(r.recode_quantizer(bits, 0.65, false), Some(fit));
}

/// A steered trial whose blocks cross the signalled ceiling while its base
/// is native (base 0.9 of the ceiling, realised ratio 1.2): lambda is the
/// native one, the coarse blocks are not headroom; the retry assumes the
/// planned map.
#[test]
fn a_steered_trial_past_the_ceiling_with_a_native_base_keeps_native_lambda() {
    use crate::rate_control::size_model::PICTURE;
    let (mut r, bits, goal) = retry_in_headroom(1. / 0.9);
    let model = r.learned.clone();
    let base = r.sample_step(r.current);
    let effective = base * 1.2;
    assert!(
        effective > model.signalled_step(effective),
        "the blocks cross the ceiling"
    );
    let trial = model.bits_coded(PICTURE, effective, 1.);
    let as_headroom = model.bits(PICTURE, effective);
    assert!(
        (trial / as_headroom - 1.).abs() > 0.01,
        "{trial} vs {as_headroom}"
    );
    let fit = fitted(&r, bits, goal, trial, r.block_ratio);
    r.note_trial(effective, 1.);
    assert_eq!(r.recode_quantizer(bits, 1.2, true), Some(fit));
}

/// A plan never aims past its own room: with credit banked (the two-sided
/// debit term spends undershoot) and the strict buffer nearly full, every
/// inter picture's forecast at its planned quantizer, with the learned
/// margin, fits the room it may take before a re-code (or the plan is
/// already at the coarsest quantizer).
#[test]
fn a_credited_plan_never_forecasts_past_its_room() {
    let mut r = learned_controller(&[("rate.recode_overflow", 1.15)]);
    for index in 2..40 {
        let forecast = r.predicted_bits(r.current);
        code(&mut r, forecast.round() as u64);
        r.drop_frame();
        plan_inter(&mut r, index, &FACTS);
    }
    assert!(r.debit < 0., "no credit banked: {}", r.debit);
    for fill in [0.5, 0.8, 0.9, 0.95, 1.0] {
        r.strict_occupancy = fill * r.settings.capacity;
        plan_inter(&mut r, 40, &FACTS);
        let room = r.recode_room();
        let planned = r.predicted_bits(r.current) * r.learned_margin().exp();
        assert!(
            r.current == r.settings.max || planned <= room,
            "fill {fill}: forecast {planned:.0} over room {room:.0} at q {}",
            r.current
        );
    }
}

/// A spare-budget refinement of a picture shown finer than the level is
/// planned at least one step finer than that picture, not at the coarser
/// ordinary level, where it would code as a skip that refines nothing.
#[test]
fn a_refinement_is_planned_finer_than_the_picture_shown() {
    let mut r = learned_controller(&[]);
    plan_inter(&mut r, 2, &FACTS);
    let level = r.current;
    let shown_q = level - 6;
    r.set_refine_cap(r.sample_step(shown_q));
    plan_inter(&mut r, 3, &FACTS);
    assert!(
        r.current < shown_q,
        "q {} over a picture shown at {shown_q}",
        r.current
    );
    // Only the refinement: the next picture plans as before.
    plan_inter(&mut r, 4, &FACTS);
    assert!(r.current > shown_q);
}

/// An ordinary inter's first coding is fitted to the smaller of the
/// controller's room and the encoder's (`FrameParams::hard_room_bits`), passed
/// into `select`: with the forecast at the controller's choice between the
/// two rooms, the plan takes the finest coarser step that fits the encoder's
/// room rather than a first coding the encoder must code again. Pinned after
/// a rate cut on a single-layer stream and on a later spatial layer (a share
/// of the unit's budget, its room net of the layers before it).
#[test]
fn the_first_inter_coding_fits_the_smaller_of_the_two_rooms() {
    let later_layer = LayerShare {
        budget_scale: 0.4,
        ..LayerShare::WHOLE
    };
    for (case, share) in [
        ("rate cut", LayerShare::WHOLE),
        ("later spatial layer", later_layer),
    ] {
        let engine = || {
            let mut r = learned_controller(&[]);
            code(&mut r, 6_000);
            let mut config = r.settings.config;
            config.target_bps /= 3;
            config.peak_bps = None;
            r.reconfigure(config).unwrap();
            let role = RoleInputs {
                temporal: 0,
                base: false,
                referenced: true,
            };
            r.plan_learned(&FACTS, &[role; CadenceRole::COUNT], role);
            r
        };
        let mut free = engine();
        let q_free = free.select(false, 2, HINT, LayerPosition::FLAT, &share);
        let margin = free.learned_margin.exp();
        let forecast = free.predicted_bits(q_free) * margin;
        let room = free.recode_room();
        assert!(forecast <= room, "{case}: the controller's own fit");
        let hard = 0.6 * forecast;
        assert!(
            free.predicted_bits(free.settings.max) * margin < hard,
            "{case}: a coarser step fits the encoder's room"
        );
        let mut bound = engine();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "bits"
        )]
        let q = bound.select_within(
            false,
            2,
            HINT,
            LayerPosition::FLAT,
            &share,
            Some(hard as u64),
        );
        assert!(q > q_free, "{case}: {q} against {q_free}");
        assert!(
            bound.predicted_bits(q) * margin <= hard,
            "{case}: fits the encoder's room"
        );
        assert!(
            bound.predicted_bits(q - 1) * margin > hard,
            "{case}: the finest step that fits"
        );
    }
}
