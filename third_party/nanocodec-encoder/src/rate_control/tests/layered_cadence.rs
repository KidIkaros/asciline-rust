//! Unit tests of the level engine's layered cadence base: which base-layer
//! picture the cadence boosts, and the room layer propagation prices it in.

use super::*;

/// L1T2 with the base layer on the cadence: only the base-layer picture on
/// the cadence's base place opens a propagation period, its room the
/// ladder's top-layer offset plus its boost; without the base-layer cadence
/// every base-layer picture is alike.
#[test]
fn a_layered_cadence_base_is_the_boosted_base_layer_picture() {
    let l1t2 = |position: u8| LayerPosition {
        layer: position % 2,
        layers: 2,
        position,
        period: 2,
    };
    let engine = |share: f32| {
        let ladder = crate::LayerParams::default()
            .rate_control_ladder(2, false)
            .with_base_cadence(share);
        LevelEngine::new(
            RateControlConfig::new(200_000),
            RateModel::QP,
            FrameRate { num: 30, den: 1 },
            30,
            32,
            (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
            640 * 360,
            &RateParams::from_overrides(&settled_engine()),
            ladder,
        )
        .unwrap()
    };
    let r = engine(1.);
    // Frame 4 is the default cadence's base place.
    let anchors: Vec<_> = (1..=8)
        .map(|index| r.layered_cadence_base(l1t2((index % 2) as u8), index))
        .collect();
    assert_eq!(anchors[3], Some(true), "{anchors:?}");
    assert_eq!(anchors[1], Some(false), "an ordinary base-layer picture");
    assert_eq!(anchors[4], Some(false), "an upper-layer picture");
    assert_eq!(r.layered_cadence_base(LayerPosition::FLAT, 4), None);
    let top = r.ladder.top_offset(l1t2(0));
    assert!(r.layered_cadence_span(l1t2(0), 4, 1.) > top);
    assert!((r.layered_cadence_span(l1t2(0), 4, 0.) - top).abs() < 1e-9);
    assert_eq!(engine(0.).layered_cadence_base(l1t2(0), 4), None);
}

/// A start-up cadence that ends into none (period 1): after it, no
/// base-layer picture is a cadence base, so none is told it continues a
/// period that no base will close.
#[test]
fn no_layered_cadence_base_after_a_startup_that_ends_into_none() {
    let l1t2 = |position: u8| LayerPosition {
        layer: position % 2,
        layers: 2,
        position,
        period: 2,
    };
    let mut params = settled_engine();
    params.set("rate.cadence_startup_period", 4.);
    params.set("rate.cadence_startup_frames", 8.);
    params.set("rate.cadence_period", 1.);
    let ladder = crate::LayerParams::default()
        .rate_control_ladder(2, false)
        .with_base_cadence(1.);
    let r = LevelEngine::new(
        RateControlConfig::new(200_000),
        RateModel::QP,
        FrameRate { num: 30, den: 1 },
        30,
        32,
        (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
        640 * 360,
        &RateParams::from_overrides(&params),
        ladder,
    )
    .unwrap();
    assert_eq!(r.layered_cadence_base(l1t2(0), 4), Some(true));
    for index in (10..40).step_by(2) {
        assert_eq!(r.layered_cadence_base(l1t2(0), index), None, "{index}");
    }
}

/// The anchor answer follows the allocation in force picture by picture
/// (the share a force or a learned option sets, `set_base_cadence`), and a
/// cadence scaled to nothing boosts no anchor: the encoder's inheritance
/// reads this answer (`CodeDecision::cadence_anchor`), never a flag fixed at
/// construction.
#[test]
fn the_layered_cadence_base_follows_the_allocation_in_force() {
    let t0 = LayerPosition {
        layer: 0,
        layers: 2,
        position: 0,
        period: 2,
    };
    let engine = |overrides: &[(&str, f32)]| {
        let mut params = settled_engine();
        for &(name, value) in overrides {
            params.set(name, value);
        }
        LevelEngine::new(
            RateControlConfig::new(200_000),
            RateModel::QP,
            FrameRate { num: 30, den: 1 },
            30,
            32,
            (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
            640 * 360,
            &RateParams::from_overrides(&params),
            crate::LayerParams::default().rate_control_ladder(2, true),
        )
        .unwrap()
    };
    // The adaptive ladder takes no share: every base-layer picture alike.
    let mut r = engine(&[]);
    assert_eq!(r.layered_cadence_base(t0, 6), None);
    // A forced or learned share from here on: anchors and the rest.
    r.set_base_cadence(1.);
    assert_eq!(r.layered_cadence_base(t0, 6), Some(false));
    assert_eq!(r.layered_cadence_base(t0, 8), Some(true));
    // Back to the configured share.
    r.set_base_cadence(0.);
    assert_eq!(r.layered_cadence_base(t0, 6), None);
    // A cadence with no offsets (`rate.cadence_scale` 0 before the scale
    // was folded into the boosts and the penalty).
    let mut flat = engine(&[
        ("rate.cadence_base_boost", 0.),
        ("rate.cadence_startup_base_boost", 0.),
        ("rate.cadence_leaf_penalty", 0.),
    ]);
    flat.set_base_cadence(1.);
    assert_eq!(flat.layered_cadence_base(t0, 6), None);
}
