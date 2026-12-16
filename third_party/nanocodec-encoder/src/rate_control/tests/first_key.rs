//! The stream's first key in the level engine: its plan follows the target
//! and the picture, and `rate.first_key_prior` only ever coarsens it.

use super::*;

#[test]
fn first_key_responds_to_target_and_current_complexity() {
    let key = |target: u64, cell_sd: f32| plan_key(&mut controller(target), 0, cell_sd);
    assert!(key(100_000, CELL_SD) > key(2_000_000, CELL_SD));
    assert!(key(500_000, 4. * CELL_SD) > key(500_000, CELL_SD));
}

/// A controller as [`controller_with`] whose codec has a first-key prior
/// (H.264's, `RateModel::first_key_bits_per_pixel`).
fn controller_with_prior(target: u64, overrides: &[(&str, f32)]) -> LevelEngine {
    let mut params = settled_engine();
    params.set("rate.first_key_boost_scale", 1.);
    for &(name, value) in overrides {
        params.set(name, value);
    }
    LevelEngine::new(
        RateControlConfig::new(target),
        RateModel {
            first_key_bits_per_pixel: 0.0664,
            ..RateModel::QP
        },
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

#[test]
fn the_first_key_prior_only_coarsens_the_stream_s_first_key() {
    // Spatial activity 4 (the prior's dearest) over a learned input of a
    // smooth picture: the prior forecasts far more bits, so its step binds.
    let dear = Complexity {
        spatial: Some(4. * HINT.spatial.unwrap()),
        ..HINT
    };
    let key = |prior: f32, hint: Complexity, cell_sd: f32| {
        let mut r = controller_with_prior(500_000, &[("rate.first_key_prior", prior)]);
        r.plan_learned_key(cell_sd);
        r.select(true, 0, hint, LayerPosition::FLAT, &LayerShare::WHOLE)
    };
    assert!(key(1., dear, 2.) > key(0., dear, 2.));
    // Never finer than the learned plan.
    for (hint, cell_sd) in [(HINT, CELL_SD), (dear, 2.), (HINT, 4. * CELL_SD)] {
        assert!(key(1., hint, cell_sd) >= key(0., hint, cell_sd));
    }
    // Off, or past the stream's first frame, it plans nothing.
    let off = controller_with_prior(500_000, &[("rate.first_key_prior", 0.)]);
    assert!(off.first_key_prior_step(&dear, 1e5).is_none());
    let mut r = controller_with_prior(500_000, &[("rate.first_key_prior", 1.)]);
    assert!(r.first_key_prior_step(&dear, 1e5).is_some());
    plan_key(&mut r, 0, CELL_SD);
    code(&mut r, 100_000);
    assert!(r.first_key_prior_step(&dear, 1e5).is_none());
}
