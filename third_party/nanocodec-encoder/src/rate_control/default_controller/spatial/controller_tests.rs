//! Unit tests of `DefaultController`'s spatial mode (`default_controller/spatial.rs`): the
//! unit's accounts the trait's calls replay. Its decisions were checked end
//! to end against the spatial path deleted on 2026-12-08
//! (`tools/dev/rc_feature_identity.py`, the spatial features).

use super::*;
use crate::params::RateParams;
use crate::rate_control::RateModel;
use crate::rate_control::api::{
    Complexity as Measured, ComplexityValues as MeasuredValues, PictureIds,
};

const TARGET_BPS: u64 = 600_000;
const FPS: FrameRate = FrameRate { num: 30, den: 1 };
const BASE_SIZE: (usize, usize) = (640, 360);
const TOP_SIZE: (usize, usize) = (1280, 720);

/// A two-layer port at `TARGET_BPS`, its layer controllers built as the
/// encoder builds them ([`SpatialSetup::layer_controllers`]).
fn port() -> DefaultSpatialController {
    let params = RateParams::from_overrides(&crate::ParamOverrides::default());
    let setup = SpatialSetup {
        shares: vec![0.4, 0.6],
        enhancement_interval: 1,
        inter_layer: InterLayerMode::On,
        layer_sizes: vec![BASE_SIZE, TOP_SIZE],
        recode: RecodeRule::of(&params),
        intra_period: 300,
        fixed_quantizer: 32,
        native_max: 51,
        codec: crate::config::Codec::H264,
        model: RateModel::QP,
        steps: (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
        params,
        ladders: vec![crate::LayerParams::default().rate_control_ladder(1, false); 2],
    };
    let stream = RateControlConfig::new(TARGET_BPS);
    let layers = setup
        .layer_controllers(stream, FPS)
        .unwrap()
        .into_iter()
        .map(|rc| Layer::new(rc, None).in_spatial_stream())
        .collect();
    let mut port = DefaultSpatialController::new(layers, stream, FPS, setup);
    port.configure(&RateConfig {
        target_bps: TARGET_BPS,
        peak_bps: None,
        buffer_bits: TARGET_BPS,
        initial_queued_bits: 0,
        optimal_queued_bits: None,
        frame_rate: FPS,
        step_range: (1., 200.),
        max_step_change: None,
        max_frame_bits: None,
        drop: None,
        key_period: None,
        strict_buffer: false,
        requested: None,
        layers: Vec::new(),
    });
    port
}

/// Layer `spatial`'s picture `picture` of a key unit (`key`) or an inter one.
fn picture(spatial: u8, picture: u64, key: bool) -> FrameParams<'static> {
    FrameParams {
        kind: if key {
            FrameKind::Key
        } else {
            FrameKind::Inter
        },
        spatial,
        referenced: true,
        frames_to_next_key: Some(300),
        complexity: Measured::from_values(MeasuredValues {
            intra_variance: 100.,
            ..MeasuredValues::default()
        }),
        // An enhancement key restarts from the base picture of its unit.
        ids: PictureIds {
            picture,
            primary: (spatial > 0 || !key).then(|| picture.saturating_sub(1)),
            secondary: None,
        },
        ..FrameParams::default()
    }
}

fn due(droppable: bool) -> [LayerDue; 2] {
    [0, 1].map(|spatial| LayerDue {
        spatial,
        droppable,
        protected_after: 0,
    })
}

/// Code a two-layer unit whose pictures take `bits` and whose container
/// adds `container_bits`.
fn code_unit(
    port: &mut DefaultSpatialController,
    first: u64,
    key: bool,
    bits: [u64; 2],
    container: u64,
) {
    port.advance(Duration::ZERO);
    assert_eq!(port.plan_unit(&due(false)), 2);
    for (spatial, bits) in [0u8, 1].into_iter().zip(bits) {
        let step = match port.compute(&picture(spatial, first + u64::from(spatial), key)) {
            Decision::Code(CodeDecision { step, .. }) => step,
            Decision::Drop => panic!("a spatial picture is never dropped"),
        };
        let attempt = Attempt::at(bits, step);
        let stats = KeptStats {
            container_bits: if spatial == 1 { container } else { 0 },
            ..KeptStats::default()
        };
        port.feedback(Feedback::Kept(attempt, stats));
    }
}

#[test]
fn a_unit_with_no_droppable_layer_keeps_every_due_layer() {
    let mut port = port();
    port.advance(Duration::ZERO);
    assert_eq!(port.plan_unit(&due(false)), 2);
}

#[test]
fn the_container_bits_close_the_combined_buffer_and_the_layers_learn_their_payload() {
    let mut port = port();
    code_unit(&mut port, 0, true, [20_000, 30_000], 800);
    assert_eq!(port.cbr.coded_tus(), 1);
    assert_eq!(port.cbr.total_bits(), 50_800);
    assert_eq!(port.layers[0].rc.stats().total_bits, 20_000);
    assert_eq!(port.layers[1].rc.stats().total_bits, 30_000);
    assert_eq!(port.output, 1);
}

#[test]
fn an_input_never_planned_is_held_at_the_next_advance() {
    let mut port = port();
    code_unit(&mut port, 0, true, [20_000, 30_000], 0);
    let fullness = port.cbr.buffer_fullness();
    // The next input is held: it advances and is never planned.
    port.advance(port.nominal);
    assert_eq!(port.layers[0].rc.held_pending, 0.);
    port.advance(port.nominal);
    assert!(port.layers[0].rc.held_pending > 0.);
    assert!(port.layers[1].rc.held_pending > 0.);
    // The held unit drained the combined buffer and coded nothing.
    assert_eq!(port.cbr.coded_tus(), 1);
    assert!(port.cbr.buffer_fullness() < fullness);
}

#[test]
fn the_hold_view_of_a_layer_is_its_level_with_every_layers_budget() {
    let mut port = port();
    code_unit(&mut port, 0, true, [20_000, 30_000], 0);
    code_unit(&mut port, 2, false, [3_000, 6_000], 0);
    let budget: f64 = port.layers.iter().map(|l| l.rc.inter_frame_budget()).sum();
    for spatial in [0u8, 1] {
        let view = port.hold_view_of(spatial).expect("a view");
        assert!((view.inter_bits - budget).abs() < 1e-9);
        assert_eq!(view.queue_share, port.cbr.buffer_fullness());
        assert_eq!(
            view.inter_step,
            port.layers[usize::from(spatial)].hold_view().inter_step
        );
    }
    assert!(port.hold_view_of(2).is_none());
}

#[test]
fn a_receiver_report_resolves_to_the_layer_that_coded_the_picture() {
    let mut port = port();
    code_unit(&mut port, 0, true, [20_000, 30_000], 0);
    code_unit(&mut port, 2, false, [3_000, 6_000], 0);
    // Pictures 0 and 2 are the base layer's first and second, 1 and 3 the
    // enhancement's, each at its own controller's index.
    assert_eq!(port.sent_picture(0), Some((0, 0)));
    assert_eq!(port.sent_picture(2), Some((0, 1)));
    assert_eq!(port.sent_picture(3), Some((1, 1)));
    assert_eq!(port.sent_picture(4), None);
}

#[test]
fn picture_ids_that_restart_leave_no_older_picture_to_report_on() {
    let mut port = port();
    code_unit(&mut port, 0, true, [20_000, 30_000], 0);
    code_unit(&mut port, 2, false, [3_000, 6_000], 0);
    // A new structure (a resize) numbers its pictures from 0 again: an
    // acknowledgement of its key reaches that key, not the first one.
    code_unit(&mut port, 0, true, [20_000, 30_000], 0);
    assert_eq!(port.sent_picture(0), Some((0, 2)));
    assert_eq!(port.sent_picture(1), Some((1, 2)));
    assert_eq!(port.sent_picture(2), None);
}

/// A two-layer port as [`port`] builds it, configured with layer rows at
/// `sizes` (the encoder's geometry, so the port does not restart).
fn port_at(sizes: [(usize, usize); 2]) -> DefaultSpatialController {
    let params = RateParams::from_overrides(&crate::ParamOverrides::default());
    let setup = SpatialSetup {
        shares: vec![0.4, 0.6],
        enhancement_interval: 1,
        inter_layer: InterLayerMode::On,
        layer_sizes: sizes.to_vec(),
        recode: RecodeRule::of(&params),
        intra_period: 300,
        fixed_quantizer: 32,
        native_max: 51,
        codec: crate::config::Codec::H264,
        model: RateModel::QP,
        steps: (0..=51).map(|q| 2f64.powf(f64::from(q) / 6.)).collect(),
        params,
        ladders: vec![crate::LayerParams::default().rate_control_ladder(1, false); 2],
    };
    let stream = RateControlConfig::new(TARGET_BPS);
    let layers = setup
        .layer_controllers(stream, FPS)
        .unwrap()
        .into_iter()
        .map(|rc| Layer::new(rc, None).in_spatial_stream())
        .collect();
    let mut port = DefaultSpatialController::new(layers, stream, FPS, setup);
    port.configure(&rate_config_at(sizes));
    port
}

/// The stream's rate settings with layer rows at `sizes`.
fn rate_config_at(sizes: [(usize, usize); 2]) -> RateConfig {
    let shares = [0.4, 1.];
    RateConfig {
        target_bps: TARGET_BPS,
        peak_bps: None,
        buffer_bits: TARGET_BPS,
        initial_queued_bits: 0,
        optimal_queued_bits: None,
        frame_rate: FPS,
        step_range: (1., 200.),
        max_step_change: None,
        max_frame_bits: None,
        drop: None,
        key_period: None,
        strict_buffer: false,
        requested: None,
        layers: (0..2)
            .map(|sid| LayerBudget {
                spatial: sid as u8,
                temporal: 0,
                width: sizes[sid].0,
                height: sizes[sid].1,
                cumulative_temporal_bps: (TARGET_BPS as f64 * shares[sid]) as u64,
                cumulative_fps: 30.,
                step_range: None,
            })
            .collect(),
    }
}

/// Each layer's forecast of the first inter unit after a key unit.
fn first_inter_forecasts(port: &mut DefaultSpatialController) -> [f64; 2] {
    code_unit(port, 0, true, [20_000, 30_000], 0);
    port.advance(port.nominal);
    assert_eq!(port.plan_unit(&due(false)), 2);
    [0u8, 1].map(|spatial| {
        let forecast = match port.compute(&picture(spatial, 2 + u64::from(spatial), false)) {
            Decision::Code(CodeDecision { forecast_bits, .. }) => {
                forecast_bits.expect("a forecast")
            }
            Decision::Drop => panic!("a spatial picture is never dropped"),
        };
        port.feedback(Feedback::Kept(
            Attempt::at(1_000, 10.),
            KeptStats::default(),
        ));
        forecast
    })
}

/// Half [`BASE_SIZE`] and [`TOP_SIZE`]: the size a resize switches to.
const RESIZED: [(usize, usize); 2] = [(320, 180), (640, 360)];

/// A resize rebuilds each spatial layer's engine and its learned size model
/// (`LevelEngine::mark_spatial_layer`): resized, each layer forecasts its
/// first inter picture as a port built at the new sizes does.
#[test]
fn a_resize_rebuilds_each_layers_engine() {
    let mut resized = port_at([BASE_SIZE, TOP_SIZE]);
    resized.configure(&rate_config_at(RESIZED));
    assert_eq!(resized.setup.layer_sizes, RESIZED.to_vec());
    let resized = first_inter_forecasts(&mut resized);
    let fresh = first_inter_forecasts(&mut port_at(RESIZED));
    assert_eq!(resized, fresh);
}
