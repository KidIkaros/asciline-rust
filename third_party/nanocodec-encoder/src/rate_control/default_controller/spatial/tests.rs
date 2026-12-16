//! Unit tests of the spatial rate split (`spatial/rate_split.rs`) and
//! unit drop rule (`spatial/unit_drop.rs`).

use super::rate_split::KEY_MAX_FINER_THAN_BASE;
use super::*;
use crate::params::SpatialParams;
use crate::rate_control::LayerShare;
use crate::spatial::InterLayerMode;
use crate::{FrameRate, RateControlConfig};

#[test]
fn rate_split_and_combined_cbr_buffer_handle_720p5_bursts() {
    let mut total = RateControlConfig::new(500_000);
    total.buffer_ms = 1000;
    let [base, enh] = split_rate_control(
        total,
        &[0.40, 0.60],
        FrameRate { num: 30, den: 1 },
        300,
        6,
        InterLayerMode::On,
    )
    .unwrap()[..] else {
        panic!("two layer budgets");
    };
    assert_eq!(base.config.target_bps, 200_000);
    assert_eq!(enh.config.target_bps, 300_000);
    assert_eq!(base.frame_rate, FrameRate { num: 30, den: 1 });
    assert_eq!(enh.frame_rate, FrameRate { num: 30, den: 6 });
    assert_eq!((base.intra_period, enh.intra_period), (300, 50));
    assert_eq!(enh.config.keyframe_boost, 1.0);

    let mut cbr =
        CombinedCbrBuffer::with_share_caps(total, FrameRate { num: 30, den: 1 }, &[0.35, 0.65]);
    for tu in 0..150 {
        let s0_bits = 6_666;
        let s1_bits = if tu % 6 == 0 { 60_000 } else { 0 };
        cbr.observe_tu(s0_bits + s1_bits, None, true);
    }
    assert_eq!(cbr.buffer_overflows(), 0);
    assert_eq!(cbr.peak_tu_bits(), 66_666);
    assert!((cbr.actual_bps() - 500_000.0).abs() < 100.0);
}

#[test]
fn combined_buffer_drains_untimed_units_at_the_changed_frame_rate() {
    let mut cbr = CombinedCbrBuffer::with_share_caps(
        RateControlConfig::new(500_000),
        FrameRate { num: 30, den: 1 },
        &[0.35, 0.65],
    );
    cbr.set_frame_rate(FrameRate { num: 15, den: 1 });
    for _ in 0..15 {
        cbr.observe_tu(10_000, None, true);
    }
    // 15 units of 1/15 s: one second, 150 kbit.
    assert!((cbr.actual_bps() - 150_000.0).abs() < 1.0);
}

#[test]
fn three_layer_rate_split_and_upward_bit_flow_conserve_total_budget() {
    let mut total = RateControlConfig::new(600_000);
    total.buffer_ms = 1000;
    total.peak_bps = Some(1_200_000);
    let shares = [0.12, 0.25, 0.63];
    let [s0, s1, s2] = split_rate_control(
        total,
        &shares,
        FrameRate { num: 30, den: 1 },
        300,
        1,
        InterLayerMode::On,
    )
    .unwrap()[..] else {
        panic!("three layer budgets");
    };
    assert_eq!(
        s0.config.target_bps + s1.config.target_bps + s2.config.target_bps,
        600_000
    );
    assert_eq!(s0.config.target_bps, 72_000);
    assert_eq!(s1.config.target_bps, 150_000);
    assert_eq!(s2.config.target_bps, 378_000);

    let mut cbr = CombinedCbrBuffer::with_share_caps(total, FrameRate { num: 30, den: 1 }, &shares);
    for _ in 0..8 {
        cbr.observe_step_inter_layer_hit_rate(0, 4, 100);
        cbr.observe_step_inter_layer_hit_rate(1, 4, 100);
    }
    // Static scene: both S0 (180p) and S1 (360p) undershoot, flowing unspent bits to S2 (720p):
    let u0_nom = 72_000.0 / 30.0; // 2400 bits
    let u1_nom = 150_000.0 / 30.0; // 5000 bits
    let u2_nom = 378_000.0 / 30.0; // 12600 bits
    let u0 = cbr.reallocate_unspent_lower_bits(0, u0_nom, 0.0, 400);
    assert!(u0 > 1_000.0);
    let (r1, carry_s2) = cbr.split_s0_reallocation_for_s1(u0, 0.95, 640 * 360, Some(150));
    let f1 = cbr.reallocate_unspent_lower_bits(1, u1_nom, r1, 1_200);
    let to_s2 = carry_s2 + f1;
    assert!(
        to_s2 > 2_500.0,
        "S2 must receive unspent S0 + S1 bits ({to_s2})"
    );
    let drain_sum = (u0_nom - u0) + (u1_nom + r1 - f1) + (u2_nom + to_s2);
    assert!((drain_sum - 600_000.0 / 30.0).abs() < 1e-6);
}

#[test]
fn layer_peaks_split_in_proportion_to_their_targets() {
    let mut total = RateControlConfig::new(600_000);
    total.peak_bps = Some(1_200_000);
    for interval in [1, 6] {
        let [base, enh] = split_rate_control(
            total,
            &[0.35, 0.65],
            FrameRate { num: 30, den: 1 },
            300,
            interval,
            InterLayerMode::On,
        )
        .unwrap()[..] else {
            panic!("two layer budgets");
        };
        assert_eq!(base.config.peak_bps, Some(420_000));
        assert_eq!(enh.config.peak_bps, Some(780_000));
    }
}

fn facts(droppable: bool, controller_drop: bool, floor: f64) -> LayerDropFacts {
    LayerDropFacts {
        droppable,
        controller_drop,
        floor_bits: Some(floor),
    }
}

#[test]
fn unit_drop_drops_s2_then_s1_before_s0() {
    let room = |limit: f64| move |bits: f64| bits > limit;
    let calm = (facts(true, false, 1_000.0), facts(true, false, 4_000.0));
    assert_eq!(
        decide_unit_drop_layers(false, false, &[true, true], &[calm.0, calm.1], room(0.0)),
        SpatialUnitDrop::KeepLayers(2)
    );
    assert_eq!(
        decide_unit_drop_layers(true, true, &[true, true], &[calm.0, calm.1], room(0.0)),
        SpatialUnitDrop::KeepLayers(2)
    );
    assert_eq!(
        decide_unit_drop_layers(
            true,
            false,
            &[true, true],
            &[calm.0, calm.1],
            room(10_000.0)
        ),
        SpatialUnitDrop::KeepLayers(2)
    );
    assert_eq!(
        decide_unit_drop_layers(true, false, &[true, true], &[calm.0, calm.1], room(2_000.0)),
        SpatialUnitDrop::KeepLayers(1)
    );
    assert_eq!(
        decide_unit_drop_layers(true, false, &[true, true], &[calm.0, calm.1], room(500.0)),
        SpatialUnitDrop::Unit
    );
    let base_wants = (facts(true, true, 1_000.0), facts(true, false, 4_000.0));
    assert_eq!(
        decide_unit_drop_layers(
            true,
            false,
            &[true, true],
            &[base_wants.0, base_wants.1],
            room(10_000.0)
        ),
        SpatialUnitDrop::KeepLayers(2)
    );
    assert_eq!(
        decide_unit_drop_layers(
            true,
            false,
            &[true, false],
            &[base_wants.0, base_wants.1],
            room(10_000.0)
        ),
        SpatialUnitDrop::Unit
    );
    let pinned = (facts(true, true, 1_000.0), facts(false, true, 4_000.0));
    assert_eq!(
        decide_unit_drop_layers(true, false, &[true, true], &[pinned.0, pinned.1], room(0.0)),
        SpatialUnitDrop::KeepLayers(2)
    );
    let enh_wants = (facts(true, false, 1_000.0), facts(true, true, 4_000.0));
    assert_eq!(
        decide_unit_drop_layers(
            true,
            false,
            &[true, true],
            &[enh_wants.0, enh_wants.1],
            room(10_000.0)
        ),
        SpatialUnitDrop::KeepLayers(1)
    );

    // 3-layer top-down dropping: S0=800, S1=2200, S2=6000 (total 9000):
    let l3_due = [true, true, true];
    let l3_calm = [
        facts(true, false, 800.0),
        facts(true, false, 2_200.0),
        facts(true, false, 6_000.0),
    ];
    // Room 10_000: keep all 3 layers.
    assert_eq!(
        decide_unit_drop_layers(true, false, &l3_due, &l3_calm, room(10_000.0)),
        SpatialUnitDrop::KeepLayers(3)
    );
    // Room 4_000: S0+S1+S2 (9000) overflows, S0+S1 (3000) fits -> drop S2 only!
    assert_eq!(
        decide_unit_drop_layers(true, false, &l3_due, &l3_calm, room(4_000.0)),
        SpatialUnitDrop::KeepLayers(2)
    );
    // Room 1_500: S0+S1 (3000) also overflows, S0 (800) fits -> drop S2 and S1, keep S0!
    assert_eq!(
        decide_unit_drop_layers(true, false, &l3_due, &l3_calm, room(1_500.0)),
        SpatialUnitDrop::KeepLayers(1)
    );
    // Room 400: even S0 overflows -> drop Unit!
    assert_eq!(
        decide_unit_drop_layers(true, false, &l3_due, &l3_calm, room(400.0)),
        SpatialUnitDrop::Unit
    );
    // S1 wants to drop on its own while S2 does NOT: S2 stays so S1 must stay too!
    let s1_only_wants = [
        facts(true, false, 800.0),
        facts(true, true, 2_200.0),
        facts(true, false, 6_000.0),
    ];
    assert_eq!(
        decide_unit_drop_layers(true, false, &l3_due, &s1_only_wants, room(10_000.0)),
        SpatialUnitDrop::KeepLayers(3)
    );
}

#[test]
fn enhancement_clock_reports_explicit_intervals_only_off_cadence() {
    let nominal = 1.0 / 30.0;
    let mut clock = EnhancementClock::default();
    for _ in 0..6 {
        clock.advance(None, nominal);
    }
    assert_eq!(clock.take(6), None);
    for _ in 0..7 {
        clock.advance(None, nominal);
    }
    let seven = clock.take(6).expect("off cadence");
    assert!((seven - 7.0 * nominal).abs() < 1e-12);
    clock.advance(Some(0.1), nominal);
    assert_eq!(clock.take(1), Some(0.1));
}

fn share_request(spatial_id: u8, key: bool) -> ShareRequest {
    ShareRequest {
        spatial_id,
        key,
        from_lower_key: spatial_id > 0 && key,
        has_coded_upper_layer: spatial_id == 0,
        inter_layer: InterLayerMode::On,
        enhancement_interval: 1,
        interval: None,
        ceiling: 1.0,
        prior_layer_bits: 0,
        lower_quantizer: 100,
        reallocated_bits: 0.0,
        static_fraction: 0.0,
        layer_pixels: 640 * 360,
        upper_inter_level: None,
    }
}

#[test]
fn layer_shares_follow_the_combined_buffer_plan() {
    let cbr = CombinedCbrBuffer::with_share_caps(
        RateControlConfig::new(500_000),
        FrameRate { num: 30, den: 1 },
        &[0.35, 0.65],
    );
    assert_eq!(cbr.plan_share(&share_request(0, true)), LayerShare::WHOLE);

    let inter_s1 = ShareRequest {
        prior_layer_bits: 4_000,
        reallocated_bits: 1_500.0,
        ..share_request(1, false)
    };
    let share = cbr.plan_share(&inter_s1);
    assert_eq!(share.reallocated_bits, 1_500.0);
    assert_eq!(share.room_bits, cbr.remaining_tu_room(None, 1.0, 4_000));
    assert_eq!(share.key_anchor, None);

    let share = cbr.plan_share(&share_request(1, true));
    assert_eq!(
        share.key_anchor.map(|a| a.min),
        Some(100 - KEY_MAX_FINER_THAN_BASE)
    );
}

#[test]
fn static_aware_rate_split_caps_s0_and_reallocates_unspent_bits_to_s1() {
    let mut total = RateControlConfig::new(500_000);
    total.buffer_ms = 1000;
    let mut cbr =
        CombinedCbrBuffer::with_share_caps(total, FrameRate { num: 30, den: 1 }, &[0.35, 0.65]);
    for _ in 0..10 {
        cbr.observe_step_inter_layer_hit_rate(0, 5, 100);
    }
    let base_pixels = 640 * 360;
    let (static_share, static_scale, min_q) =
        cbr.plan_lower_layer_inter_constraints(0, 0.95, base_pixels, Some(160));
    assert!(
        (0.15..=0.21).contains(&static_share),
        "static share should drop near the 0.15 floor, got {static_share}"
    );
    assert!(static_scale < 0.60);
    assert!(
        min_q.unwrap() >= 156,
        "static S0 quantizer should be floored near S1 (160), got {min_q:?}"
    );

    let s0_nominal = 500_000.0 * 0.35 / 30.0;
    let s1_nominal = 500_000.0 * 0.65 / 30.0;
    let s0_actual = 2_000u64;
    let reallocated = cbr.reallocate_unspent_lower_bits(0, s0_nominal, 0.0, s0_actual);
    assert!(reallocated > 2_500.0);
    let combined_drain = (s0_nominal - reallocated) + (s1_nominal + reallocated);
    assert!((combined_drain - 500_000.0 / 30.0).abs() < 1e-6);

    let low_cbr = CombinedCbrBuffer::with_share_caps(
        RateControlConfig::new(150_000),
        FrameRate { num: 30, den: 1 },
        &[0.35, 0.65],
    );
    let (low_share, _, low_min_q) =
        low_cbr.plan_lower_layer_inter_constraints(0, 0.95, base_pixels, Some(160));
    assert!(
        low_share > static_share,
        "low-bitrate guard should raise S0 floor ({low_share} vs {static_share})"
    );
    assert!(low_min_q.unwrap() < min_q.unwrap());

    for _ in 0..10 {
        cbr.observe_step_inter_layer_hit_rate(0, 40, 100);
    }
    let (active_share, active_scale, active_min_q) =
        cbr.plan_lower_layer_inter_constraints(0, 0.05, base_pixels, Some(160));
    assert!((active_share - 0.35).abs() < 1e-6);
    assert!((active_scale - 1.0).abs() < 1e-6);
    assert_eq!(active_min_q, None);
}

#[test]
fn key_only_combined_buffer_reallocation() {
    let s0_share = f64::from(SpatialParams::default().key_base_rate_share);
    let cbr = CombinedCbrBuffer::with_share_caps(
        RateControlConfig::new(500_000),
        FrameRate { num: 30, den: 1 },
        &[s0_share, 1.0 - s0_share],
    )
    .with_inter_layer(InterLayerMode::KeyOnly);
    let static_s0 = ShareRequest {
        inter_layer: InterLayerMode::KeyOnly,
        static_fraction: 0.95,
        upper_inter_level: Some(160),
        ..share_request(0, false)
    };
    let s0_share = cbr.plan_share(&static_s0);
    assert!(s0_share.budget_scale < 0.70);
    assert!(s0_share.min_inter_quantizer.is_some());

    let key = ShareRequest {
        inter_layer: InterLayerMode::KeyOnly,
        ..share_request(1, true)
    };
    let key_share = cbr.plan_share(&key);
    assert_eq!(
        key_share.key_anchor.map(|a| a.min),
        Some(100 - KEY_MAX_FINER_THAN_BASE)
    );
}
