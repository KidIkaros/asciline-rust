//! Exercise the stream contract with timestamped inputs and quantized feedback.

use super::*;
use crate::FrameRate;
use crate::rate_control::api::{
    Attempt, Complexity, ComplexityValues, ControllerKind, DropPolicy, KeptStats, MaxFrameBits,
};

const SIZE: (usize, usize) = (640, 360);
const QUARTER: (usize, usize) = (SIZE.0 / 2, SIZE.1 / 2);
const PIXELS: usize = SIZE.0 * SIZE.1;
const FPS: u32 = 30;

fn registered_rtc() -> Box<dyn RateControl> {
    ControllerKind::Rtc
        .build(&crate::ControllerTuning {
            codec: crate::Codec::H264,
            speed: crate::Speed::Medium,
            pixels: PIXELS,
        })
        .unwrap()
}

fn layer(spatial: u8, temporal: u8, size: (usize, usize), bps: u64, fps: f64) -> LayerBudget {
    LayerBudget {
        spatial,
        temporal,
        width: size.0,
        height: size.1,
        cumulative_temporal_bps: bps,
        cumulative_fps: fps,
        step_range: None,
    }
}

fn config() -> RateConfig {
    RateConfig {
        target_bps: 300_000,
        peak_bps: Some(600_000),
        buffer_bits: 200_000,
        initial_queued_bits: 0,
        optimal_queued_bits: None,
        frame_rate: FrameRate { num: FPS, den: 1 },
        step_range: (0.25, 256.),
        max_frame_bits: None,
        max_step_change: None,
        drop: None,
        key_period: None,
        strict_buffer: false,
        requested: None,
        layers: vec![layer(0, 0, SIZE, 300_000, f64::from(FPS))],
    }
}

fn inter(spatial: u8, temporal: u8) -> FrameParams<'static> {
    FrameParams {
        spatial,
        temporal,
        referenced: true,
        ..FrameParams::default()
    }
}

fn coding(decision: Decision) -> (f64, u64) {
    let Decision::Code(CodeDecision {
        step,
        max_bits: Some(room),
        ..
    }) = decision
    else {
        panic!("expected a coding with a packet limit");
    };
    (step, room as u64)
}

fn keep(rc: &mut dyn RateControl, frame: &FrameParams, cost: impl Fn(f64) -> u64) -> u64 {
    let (mut step, room) = coding(rc.compute(frame));
    for _ in 0..4 {
        // An actual encoder reports its native quantizer, not the requested step.
        let actual = (step * 4.).round().max(1.) / 4.;
        let attempt = Attempt::at(cost(actual), actual);
        if attempt.bits > room
            && let Some(retry) = rc.feedback(Feedback::Trial(attempt)).map(|r| r.step)
            && (retry * 4.).round() > (actual * 4.).round()
        {
            step = retry;
            continue;
        }
        assert!(
            rc.feedback(Feedback::Kept(attempt, KeptStats::default()))
                .is_none()
        );
        return attempt.bits;
    }
    panic!("the test plant must settle within the coding limit");
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs {expected}, tolerance {tolerance}"
    );
}

#[test]
fn selector_and_bootstrap_read_available_evidence() {
    assert_eq!(
        ControllerKind::from_param(0.),
        Some(ControllerKind::DefaultController)
    );
    assert_eq!(
        ControllerKind::from_param(4.),
        Some(ControllerKind::DefaultController)
    );
    assert_eq!(
        ControllerKind::from_param(1.),
        Some(ControllerKind::FixedShare)
    );
    assert_eq!(ControllerKind::from_param(2.), Some(ControllerKind::Rtc));
    let c = config();
    let first = |frame: &FrameParams| {
        let mut rc = registered_rtc();
        rc.configure(&c);
        rc.advance(Duration::ZERO);
        coding(rc.compute(frame)).0
    };
    let mut f = inter(0, 0);
    let without_sad = first(&f);
    assert!(without_sad.is_finite());
    f.complexity = Complexity::from_values(ComplexityValues {
        source_change_sad: Some(0.),
        ..f.complexity.values()
    });
    let smooth = first(&f);
    f.complexity = Complexity::from_values(ComplexityValues {
        zero_motion_sad: Some(35.),
        ..f.complexity.values()
    });
    assert!(first(&f) > without_sad && without_sad > smooth);
    f.kind = FrameKind::Key;
    let smooth_key = first(&f);
    f.complexity = Complexity::from_values(ComplexityValues {
        intra_variance: 625.,
        ..f.complexity.values()
    });
    assert!(first(&f) > smooth_key);
}

#[test]
fn trial_is_local_and_kept_native_step_trains() {
    let mut c = config();
    c.max_frame_bits = Some(MaxFrameBits {
        inter: 8_000,
        key: 20_000,
    });
    let mut rc = RtcRateControl::default();
    rc.configure(&c);
    rc.advance(Duration::ZERO);
    let mut f = inter(0, 0);
    f.hard_room_bits = Some(4_000);
    let (proposal, room) = coding(rc.compute(&f));
    assert_eq!(room, 4_000);
    let mut control = rc.clone();
    let actual = proposal * 1.2;
    let retry = rc
        .feedback(Feedback::Trial(Attempt::at(8_500, actual)))
        .unwrap()
        .step;
    assert!(retry > actual);
    assert!(
        rc.feedback(Feedback::Trial(Attempt::at(6_000, c.step_range.1)))
            .is_none()
    );
    assert!(
        rc.feedback(Feedback::Trial(Attempt::at(room, actual)))
            .is_none()
    );
    assert_eq!(rc.queued, 0.);
    let packet = Attempt {
        effective_step: retry * 0.9,
        ..Attempt::at(4_000, retry)
    };
    rc.feedback(Feedback::Kept(packet, KeptStats::default()));
    control.feedback(Feedback::Kept(packet, KeptStats::default()));
    assert_eq!(rc.queued, 4_000.);
    // A fresh decision from the retried controller must equal one which saw
    // the same kept packet only. Exact model inversion uses the *kept* step.
    let dt = Duration::from_secs(1) / FPS;
    rc.advance(dt);
    control.advance(dt);
    let next = rc.compute(&f);
    assert_eq!(next, control.compute(&f));
    close(coding(next).0, packet.effective_step, 1e-8);
}

#[test]
fn queue_survives_reconfiguration_and_held_time() {
    let mut c = config();
    c.initial_queued_bits = 140_000;
    let mut rc = RtcRateControl::default();
    rc.configure(&c);
    rc.advance(Duration::ZERO);
    let f = inter(0, 0);
    keep(&mut rc, &f, |_| 5_000);
    c.target_bps /= 2;
    c.peak_bps = Some(200_000);
    c.layers[0].cumulative_temporal_bps = c.target_bps;
    c.buffer_bits = 80_000;
    c.initial_queued_bits = 0;
    c.step_range = (2., 12.);
    c.layers[0].step_range = Some((3., 9.));
    rc.configure(&c);
    rc.advance(Duration::from_millis(100)); // held
    assert_eq!(rc.queued, 125_000.);
    rc.advance(Duration::from_millis(50));
    let (step, room) = coding(rc.compute(&f));
    assert_eq!((step, room), (9., 0));
    rc.feedback(Feedback::Kept(Attempt::at(400, step), KeptStats::default()));
    rc.advance(Duration::from_secs(2));
    assert_eq!(rc.queued, 0.);
    assert!(coding(rc.compute(&f)).1 > 0);
}

#[test]
fn drop_limit_counts_input_times_including_spatial_and_holds() {
    let mut c = config();
    c.drop = Some(DropPolicy {
        below_queue_share: 0.1,
        max_consecutive: 1,
    });
    c.initial_queued_bits = c.buffer_bits;
    c.layers = vec![
        layer(0, 0, QUARTER, 100_000, 30.),
        layer(1, 0, SIZE, 200_000, 30.),
    ];
    let mut rc = RtcRateControl::default();
    rc.configure(&c);
    let mut base = inter(0, 0);
    base.droppable = true;
    base.referenced = false;
    let upper = FrameParams { spatial: 1, ..base };
    rc.advance(Duration::ZERO);
    assert_eq!(rc.compute(&base), Decision::Drop);
    assert_eq!(rc.compute(&upper), Decision::Drop);
    rc.advance(Duration::from_millis(1));
    keep(&mut rc, &base, |_| 100);
    keep(&mut rc, &upper, |_| 100);
    rc.advance(Duration::from_millis(1));
    assert_eq!(rc.compute(&upper), Decision::Drop);
    rc.advance(Duration::from_millis(1)); // held
    rc.advance(Duration::from_millis(1));
    let key = FrameParams {
        kind: FrameKind::Key,
        ..base
    };
    keep(&mut rc, &key, |_| 100);
    assert_eq!(rc.compute(&upper), Decision::Drop);
}

#[test]
fn svc_meets_each_exclusive_rate_through_reallocation() {
    let mut c = config();
    c.layers = vec![
        layer(0, 0, QUARTER, 35_000, 7.5),
        layer(0, 1, QUARTER, 60_000, 15.),
        layer(0, 2, QUARTER, 100_000, 30.),
        layer(1, 0, SIZE, 90_000, 7.5),
        layer(1, 1, SIZE, 120_000, 15.),
        layer(1, 2, SIZE, 200_000, 30.),
    ];
    let mut rc = registered_rtc();
    rc.configure(&c);
    for phase in 0..2 {
        if phase == 1 {
            // Redistribute at the same total stream rate.
            for (l, new_rate) in c
                .layers
                .iter_mut()
                .zip([60_000, 90_000, 150_000, 45_000, 85_000, 150_000])
            {
                l.cumulative_temporal_bps = new_rate;
            }
            rc.configure(&c);
        }
        let mut counted = [0_u64; 6];
        for i in 0..360 {
            let tid = [0, 2, 1, 2][i % 4];
            rc.advance(if phase == 0 && i == 0 {
                Duration::ZERO
            } else {
                Duration::from_secs(1) / FPS
            });
            for sid in 0..2 {
                let index = usize::from(sid) * 3 + usize::from(tid);
                let f = inter(sid, tid);
                let pixels = c.layers[index].pixels() as f64;
                let bits = keep(rc.as_mut(), &f, |s| {
                    (80. + 1.7 * pixels / s.powf(1.3)) as u64
                });
                if i >= 120 {
                    counted[index] += bits;
                }
            }
        }
        for (i, layer) in c.layers.iter().enumerate() {
            let lower = if layer.temporal == 0 {
                0
            } else {
                c.layers[i - 1].cumulative_temporal_bps
            };
            let expected = (layer.cumulative_temporal_bps - lower) as f64;
            close(counted[i] as f64 / 8., expected, expected * 0.025);
        }
    }
}

#[test]
fn rate_cut_content_jump_and_variable_input_intervals() {
    let mut c = config();
    let mut rc = registered_rtc();
    rc.configure(&c);
    let mut f = inter(0, 0);
    for phase in 0..3 {
        if phase == 1 {
            c.target_bps /= 2;
            c.layers[0].cumulative_temporal_bps = c.target_bps;
            rc.configure(&c);
        }
        let mut bits = 0;
        let mut seconds = 0.;
        for i in 0..240 {
            let dt = if phase == 2 {
                Duration::from_millis(if i % 2 == 0 { 40 } else { 60 })
            } else {
                Duration::from_secs(1) / FPS
            };
            rc.advance(if i == 0 && phase == 0 {
                Duration::ZERO
            } else {
                dt
            });
            // The response includes fixed syntax and a slope unlike the model's.
            // The return from a near-all-skip scene is both abrupt and unannounced.
            let frozen = phase == 2 && i < 60;
            let cost = if frozen {
                0.
            } else if phase == 0 {
                260_000.
            } else {
                370_000.
            };
            f.complexity = Complexity::from_values(ComplexityValues {
                zero_motion_sad: Some(if frozen { 0. } else { 6. }),
                ..f.complexity.values()
            });
            let kept = keep(rc.as_mut(), &f, |step| {
                (120. + cost / step.powf(1.25)) as u64
            });
            if i >= 150 {
                bits += kept;
                seconds += dt.as_secs_f64();
            }
        }
        let expected = c.target_bps as f64;
        close(bits as f64 / seconds, expected, expected * 0.025);
    }
}

#[test]
fn layered_flat_layered_spends_the_target_in_each_structure() {
    const INPUTS_PER_PHASE: usize = 240;
    let mut rc = registered_rtc();
    let mut c = config();
    let flat = c.layers.clone();
    let layered = vec![
        layer(0, 0, SIZE, 204_000, 7.5),
        layer(0, 1, SIZE, 252_000, 15.),
        layer(0, 2, SIZE, 300_000, 30.),
    ];

    for (phase, rows) in [&layered, &flat, &layered].iter().enumerate() {
        c.layers.clone_from(rows);
        rc.configure(&c);
        let mut bits = 0_u64;
        for input in 0..INPUTS_PER_PHASE {
            let first = phase == 0 && input == 0;
            rc.advance(if first {
                Duration::ZERO
            } else {
                Duration::from_secs(1) / FPS
            });
            let temporal = if phase == 1 {
                0
            } else {
                [0, 2, 1, 2][input % 4]
            };
            let mut frame = inter(0, temporal);
            if first {
                frame.kind = FrameKind::Key;
            }
            frame.referenced = temporal != 2;
            bits += keep(rc.as_mut(), &frame, |step| {
                let work = if first { 1_200_000. } else { 300_000. };
                (100. + work / step.powf(1.25)) as u64
            });
        }
        // Count every picture, including startup and the first after each switch.
        // Looking only at the whole run could hide offsetting phase errors.
        let expected = c.target_bps as f64 * INPUTS_PER_PHASE as f64 / f64::from(FPS);
        close(bits as f64, expected, expected * 0.02);
    }
}

#[test]
fn first_key_spends_a_repayable_loan_once_per_spatial_stream() {
    let mut rc = RtcRateControl::default();
    let mut c = config();
    rc.configure(&c);
    let key = FrameParams {
        kind: FrameKind::Key,
        ..inter(0, 0)
    };
    let target_room = |rc: &mut RtcRateControl, frame: &FrameParams| {
        let Decision::Code(CodeDecision {
            target_bits: Some(target),
            max_bits: Some(room),
            ..
        }) = rc.compute(frame)
        else {
            panic!("expected key budget")
        };
        (target as u64, room as u64)
    };
    rc.advance(Duration::ZERO);
    let (first, room) = target_room(&mut rc, &key);
    assert_eq!(first, 100_000);
    assert_eq!(room, 200_000);
    let attempt = Attempt::at(180_000, 8.);
    rc.feedback(Feedback::Kept(attempt, KeptStats::default()));
    close(rc.layers[0].credit, -170_000., 0.);
    rc.configure(&c);
    close(rc.layers[0].credit, -170_000., 0.);
    close(rc.layers[0].key_loan, 170_000., 0.);
    rc.advance(Duration::from_secs(1) / FPS);
    close(rc.layers[0].debit, 0., 0.);
    assert!(rc.layers[0].key_loan < 170_000.);
    rc.configure(&c);
    assert!(target_room(&mut rc, &key).0 < first / 2);

    // Startup caps the actual room at both the physical and caller limit.
    c.initial_queued_bits = 190_000;
    let mut rc = RtcRateControl::default();
    rc.configure(&c);
    rc.advance(Duration::ZERO);
    let capped = FrameParams {
        hard_room_bits: Some(7_000),
        ..key
    };
    assert_eq!(target_room(&mut rc, &capped), (5_000, 7_000));
}

#[test]
fn reported_key_loan_sums_spatial_balances_and_repays_over_held_time() {
    let mut rc = registered_rtc();
    let mut c = config();
    c.layers = vec![
        layer(0, 0, QUARTER, 150_000, f64::from(FPS)),
        layer(1, 0, SIZE, 150_000, f64::from(FPS)),
    ];
    rc.configure(&c);
    let loan = |rc: &dyn RateControl| {
        rc.debug_state()
            .into_iter()
            .find(|&(name, _)| name == KEY_LOAN_STATE)
            .unwrap()
            .1
    };
    rc.advance(Duration::ZERO);
    close(loan(&*rc), 0., 0.);
    for spatial in [0, 1] {
        let key = FrameParams {
            kind: FrameKind::Key,
            ..inter(spatial, 0)
        };
        keep(&mut *rc, &key, |_| 30_000);
    }
    // The first key can plan 50k bits on S0, then 85k on S1 after the 30k
    // kept packet. Each layer funds 5k normally; the rest is scheduled debt.
    let outstanding = (50_000. - 5_000.) + (85_000. - 5_000.);
    close(loan(&*rc), outstanding, 0.);
    rc.advance(Duration::from_secs(1));
    close(loan(&*rc), outstanding * 4. / 5., 0.);
    rc.advance(Duration::from_secs(4));
    close(loan(&*rc), 0., 0.);
}

#[test]
fn unobserved_inter_uses_the_kept_keys_step_and_size() {
    let mut c = config();
    c.layers = vec![
        layer(0, 0, SIZE, 200_000, 15.),
        layer(0, 1, SIZE, 300_000, 30.),
    ];
    let mut rc = RtcRateControl::default();
    rc.configure(&c);
    rc.advance(Duration::ZERO);
    let key = FrameParams {
        kind: FrameKind::Key,
        ..inter(0, 0)
    };
    let _decision = rc.compute(&key);
    let kept = Attempt::at(60_000, 8.);
    rc.feedback(Feedback::Kept(kept, KeptStats::default()));
    rc.advance(Duration::from_secs(1) / FPS);
    let Decision::Code(CodeDecision {
        step,
        target_bits: Some(target),
        ..
    }) = rc.compute(&inter(0, 1))
    else {
        panic!("expected first inter");
    };
    assert!(step > kept.step);
    close(
        40_000. * (kept.step / step).powf(Curve::prior_slope(Class::Inter)),
        target,
        1.,
    );
}

use crate::rate_control::api::{Grid8, PictureCells, StepView};
fn map(rc: &mut RtcRateControl, f: &FrameParams) -> Option<Vec<f32>> {
    let Decision::Code(CodeDecision {
        block_offsets,
        max_bits: Some(room),
        target_bits: Some(target),
        ..
    }) = rc.compute(f)
    else {
        panic!("code the anchor")
    };
    assert!(target <= room);
    // The controller's f32 octaves, back from the interface's QP units.
    block_offsets.map(|map| {
        map.qp_offsets
            .iter()
            .map(|&qp| (qp / crate::qp_cadence::QP_UNITS_PER_OCTAVE) as f32)
            .collect()
    })
}

const PACKET: Attempt = Attempt {
    effective_step: 16.,
    ..Attempt::at(10_000, 20.)
};
fn kept(rc: &mut RtcRateControl, mask: &[bool]) {
    rc.feedback(Feedback::Kept(
        PACKET,
        KeptStats {
            refreshed_cells: Some(mask),
            ..KeptStats::default()
        },
    ));
}
/// A still and a moving cell with the same reconstruction SAD. Only the
/// reference source, supplied independently, distinguishes their reuse.
fn with_anchor(check: impl FnOnce(&mut RtcRateControl, FrameParams)) {
    use crate::rate_control::api::CellView;
    use nc_analysis::{
        Grid,
        preanalysis::{BlockStats as AnalysisBlock, PreAnalysis},
    };
    let pre = |sad: [u16; 2], stable: [bool; 2]| {
        let cells = (0..2)
            .map(|i| AnalysisBlock::new(0, 640, Some(sad[i]), stable[i]))
            .collect();
        PreAnalysis::from_blocks(Grid::from_cells(2, 1, cells), 0.5)
    };
    let source = pre([0, 128], [true, false]);
    let recon = pre([640, 640], [true, false]);
    let blocks = PictureCells {
        grid: Grid8 {
            cols: 2,
            rows: 1,
            width: 16,
            height: 8,
        },
        cells: CellView::new(&source, source.scene(), recon.residual()),
        reference_steps: None,
        static_runs: None,
        still_runs: None,
        scene_motion: None,
        block_quantizers: None,
    };
    let c = config();
    let mut rc = RtcRateControl::default();
    rc.configure(&c);
    let frame = FrameParams {
        reference_step: Some(18.),
        blocks: Some(blocks),
        ..inter(0, 0)
    };
    // Seed a persistent source without changing the controller's rate model.
    let history = rc.refinement.entry(0).or_default();
    for _ in 0..15 {
        history.plan(
            blocks,
            20.,
            1.,
            refinement::Allowance {
                earned: 2.,
                total: 2.,
            },
            1.,
            None,
        );
        history.kept(None);
    }
    rc.layers[0].credit = rc.layers[0].credit_limit();
    check(&mut rc, frame);
}

#[test]
fn reuse_targets_stable_error_and_obeys_retained_refresh() {
    with_anchor(|rc, frame| {
        let blocks = frame.blocks.unwrap();
        rc.advance(Duration::ZERO);
        assert_eq!(map(rc, &frame).unwrap(), [-2., 0.]);
        rc.feedback(Feedback::Trial(Attempt {
            bits: 100_000,
            ..PACKET
        }));
        kept(rc, &[false, false]); // skipped or projected away
        rc.advance(Duration::from_secs(1) / FPS);
        let offered = map(rc, &frame).unwrap();
        // Half of the equally weighted cells receive the boost. The
        // warmed inter curve prices the harmonic step at exponent 2.4.
        let harmonic_ratio = f64::midpoint(1., (-f64::from(offered[0])).exp2());
        close(
            harmonic_ratio.powf(Curve::prior_slope(Class::Inter)),
            3.,
            1e-5,
        );
        close(f64::from(offered[1]), 0., 0.);
        kept(rc, &[true, false]);
        rc.advance(Duration::from_secs(1)); // held, no kept refresh
        rc.advance(Duration::from_secs(1) / FPS);
        assert!(map(rc, &frame).is_none());
        kept(rc, &[false, false]);

        let key = FrameParams {
            kind: FrameKind::Key,
            ..frame
        };
        rc.advance(Duration::from_secs(1) / FPS);
        assert!(map(rc, &key).is_none());
        kept(rc, &[false, false]);
        rc.advance(Duration::from_secs(1) / FPS);
        assert!(map(rc, &frame).is_none()); // the new key starts a new source history
        kept(rc, &[true, false]);
        let new_grid = PictureCells {
            grid: Grid8 {
                width: 15,
                ..blocks.grid
            },
            ..blocks
        };
        rc.advance(Duration::from_secs(1) / FPS);
        assert!(
            map(
                rc,
                &FrameParams {
                    blocks: Some(new_grid),
                    ..frame
                }
            )
            .is_none()
        );
        kept(rc, &[false, false]);
    });
}

#[test]
fn reuse_requires_a_referenced_picture_and_room_to_improve_it() {
    with_anchor(|rc, frame| {
        let blocks = frame.blocks.unwrap();
        // An unreferenced output, absent prediction evidence, a precision that
        // cannot beat the actual predictor, and exhausted room get no extra bits.
        let steps = [0.25_f32, f32::NAN];
        let fine = PictureCells {
            reference_steps: Some(StepView { steps: &steps }),
            ..blocks
        };
        for f in [
            FrameParams {
                referenced: false,
                ..frame
            },
            FrameParams {
                reference_step: None,
                ..frame
            },
            FrameParams {
                blocks: Some(fine),
                ..frame
            },
            FrameParams {
                hard_room_bits: Some(0),
                ..frame
            },
            FrameParams {
                scene_change: true,
                ..frame
            },
        ] {
            rc.advance(Duration::from_secs(1) / FPS);
            assert!(map(rc, &f).is_none());
            kept(rc, &[false, false]);
        }
    });
}

#[test]
fn refinement_prices_only_observed_reuse_before_the_next_key() {
    with_anchor(|_, frame| {
        let blocks = frame.blocks.unwrap();
        let mut history = refinement::Refinement::default();
        let price = |history: &mut refinement::Refinement, horizon| {
            history.plan(
                blocks,
                20.,
                1.,
                refinement::Allowance {
                    earned: 2.,
                    total: 2.,
                },
                1.,
                horizon,
            );
            history.offsets.first().copied()
        };
        assert_eq!(price(&mut history, None), None);
        assert_eq!(price(&mut history, None), None); // a trial has earned no reuse
        history.kept(None);
        assert_eq!(price(&mut history, None), Some(-0.5));
        history.kept(Some(&[true, false]));
        assert_eq!(price(&mut history, None), None);
        history.kept(None);
        assert_eq!(price(&mut history, Some(1)), None);
        assert_eq!(price(&mut history, Some(2)), Some(-0.5));
        assert_eq!(price(&mut history, None), Some(-1.));
    });
}

#[test]
fn extra_precision_on_an_undamaged_cell_requires_earned_bits() {
    with_anchor(|rc, frame| {
        let blocks = frame.blocks.unwrap();
        let history = rc.refinement.get_mut(&0).unwrap();
        let available = |earned| refinement::Allowance { earned, total: 2. };
        assert_eq!(history.plan(blocks, 20., 1., available(0.), 1., None), 0.);
        assert_eq!(history.offsets, [] as [f32; 0]);
        let paid = history.plan(blocks, 20., 1., available(0.1), 1., None);
        assert!(paid > 0. && paid <= 0.100_001);
    });
}

#[test]
fn reuse_scales_the_map_to_the_remaining_packet_room() {
    with_anchor(|rc, frame| {
        // The ordinary allocation fits the packet, but the full map does not.
        rc.layers[0].credit = 2. * rc.layers[0].nominal_bits;
        rc.advance(Duration::ZERO);
        let limited = FrameParams {
            hard_room_bits: Some(12_000),
            ..frame
        };
        let Decision::Code(CodeDecision {
            target_bits: Some(target),
            max_bits: Some(room),
            forecast_bits: Some(forecast),
            block_offsets: Some(map),
            ..
        }) = rc.compute(&limited)
        else {
            panic!("a fraction of the original refinement should fit")
        };
        assert_eq!(room, 12_000.);
        assert_eq!(target, 12_000.);
        assert!(forecast <= room);
        let octave = map.qp_offsets[0] / crate::qp_cadence::QP_UNITS_PER_OCTAVE;
        assert!((-2.0..0.).contains(&octave) && octave < 0.);
        close(map.qp_offsets[1], 0., 0.);
        assert_eq!(map.cells, Some(&[0][..]));
    });
}

#[test]
fn paired_residual_codings_fit_slope_while_skip_only_codings_preserve_the_anchor() {
    let first = Attempt::at(16_000, 8.);
    let kept = Attempt::at(2_000, 16.);
    let curve = Curve::observe(None, Class::Inter, 2_000., 100., Some(first), kept);
    close(curve.slope, 2.7, 1e-9);
    close(curve.step_for(100., 2_000.), 16., 1e-9);
    let skip = Attempt { bits: 88, ..kept };
    let after_skip = Curve::observe(Some(curve), Class::Inter, 2_000., 100., None, skip);
    close(after_skip.step_for(100., 2_000.), 16., 1e-9);
    let skip_after_trial = Curve::observe(None, Class::Inter, 2_000., 100., Some(first), skip);
    close(skip_after_trial.predict(100., 8.), 16_000., 1e-8);
    close(
        skip_after_trial.slope,
        Curve::prior_slope(Class::Inter),
        1e-9,
    );
}

#[test]
fn explicit_step_limit_starts_from_the_kept_inter_base_step() {
    let mut config = config();
    config.max_step_change = Some(0.);
    let mut rc = RtcRateControl::default();
    rc.configure(&config);
    let mut frame = inter(0, 0);
    let _ = rc.compute(&frame);
    let kept = Attempt {
        effective_step: 4.,
        ..Attempt::at(8_000, 8.)
    };
    rc.feedback(Feedback::Kept(kept, KeptStats::default()));
    rc.advance(Duration::from_secs(1) / FPS);
    frame.complexity = Complexity::from_values(ComplexityValues {
        zero_motion_sad: Some(64.),
        ..frame.complexity.values()
    });
    close(coding(rc.compute(&frame)).0, kept.step, f64::EPSILON);
}

#[test]
fn coded_copy_bits_are_charged_and_price_the_next_copy() {
    let mut rc = RtcRateControl::default();
    rc.configure(&config());
    let frame = FrameParams {
        repeat: true,
        ..inter(0, 0)
    };
    let _ = rc.compute(&frame);
    rc.feedback(Feedback::Kept(
        Attempt {
            bits: 112,
            ..PACKET
        },
        KeptStats::default(),
    ));
    assert!(rc.layers[0].correction[Class::Inter as usize].is_none());
    assert_eq!(rc.queued as u64, 112);
    assert!(matches!(
        rc.compute(&frame),
        Decision::Code(CodeDecision {
            forecast_bits: Some(112.),
            ..
        })
    ));
}

#[test]
fn a_key_instalment_reduces_the_next_layer_allocation_once() {
    let c = config();
    let mut layer = Layer::new(c.layers[0], &c, 1., None);
    layer.key_loan = 60_000.;
    layer.credit = -60_000.;
    layer.key_repay_bps = 12_000.;
    layer.elapsed = Some(0.);
    layer.advance(Duration::from_secs(1).as_secs_f64() / 30., RECOVERY_SECONDS);
    close(layer.key_payment, 400., 1e-8);
    close(
        layer.target(),
        layer.nominal_bits * (1. - DEBIT_MARGIN) - 400.,
        1e-8,
    );
}

#[test]
fn accounting_first_key_loan_matures_by_the_next_key() {
    for (period, horizon) in [
        (Some(60), 2),
        (Some(30), 1),
        (Some(150), 5),
        (Some(300), 5),
        (None, 5),
    ] {
        let mut rc = RtcRateControl::cycle_level();
        rc.configure(&config());
        rc.advance(Duration::ZERO);
        let key = FrameParams {
            kind: FrameKind::Key,
            frames_to_next_key: period,
            ..inter(0, 0)
        };
        let (_, room) = coding(rc.compute(&key));
        assert!(room >= 100_000);
        rc.feedback(Feedback::Kept(
            Attempt {
                bits: 100_000,
                ..PACKET
            },
            KeptStats::default(),
        ));
        let loan = rc.layers[0].key_loan;
        assert!(loan > 0.);
        let half = Duration::from_secs(horizon) / 2;
        rc.advance(half);
        close(rc.layers[0].key_loan, loan / 2., 1e-6);
        rc.advance(half);
        close(rc.layers[0].key_loan, 0., 1e-6);
    }
}

#[test]
fn accounting_cycle_charges_each_interval_and_key_instalment_once() {
    for millis in [20, 60] {
        for debt in [0., 6_000.] {
            for reprice in [false, true] {
                let mut rc = RtcRateControl::cycle_level();
                let mut c = config();
                rc.configure(&c);
                rc.advance(Duration::ZERO);
                let key = FrameParams {
                    kind: FrameKind::Key,
                    ..inter(0, 0)
                };
                let _ = rc.compute(&key);
                rc.feedback(Feedback::Kept(
                    Attempt {
                        bits: 100_000 + debt as u64,
                        ..PACKET
                    },
                    KeptStats::default(),
                ));
                let dt = Duration::from_millis(millis);
                rc.advance(dt);
                if reprice {
                    c.target_bps *= 2;
                    c.layers[0].cumulative_temporal_bps *= 2;
                    rc.configure(&c);
                }
                // The prior overspend accrues debit for dt. Earnings before
                // the rate change and this instalment are each counted once.
                let seconds = dt.as_secs_f64();
                let payment = 90_000. * seconds / KEY_REPAY_SECONDS;
                close(
                    rc.layers[0].credit,
                    -90_000. - debt + 300_000. * seconds * (1. - DEBIT_MARGIN),
                    1e-6,
                );
                let planned = c.target_bps as f64 * seconds * (1. - DEBIT_MARGIN) - payment;
                let integrated = debt * seconds / KEY_REPAY_SECONDS;
                let expected = planned * (1. - (debt + integrated) / c.buffer_bits as f64);
                let frame = FrameParams {
                    hard_room_bits: Some(c.buffer_bits),
                    ..inter(0, 0)
                };
                let Decision::Code(CodeDecision {
                    target_bits: Some(actual),
                    ..
                }) = rc.compute(&frame)
                else {
                    panic!("expected inter plan")
                };
                assert_eq!(
                    actual,
                    expected.round(),
                    "dt={millis}ms debt={debt} reprice={reprice}"
                );
            }
        }
    }
}

#[test]
fn repricing_keeps_earned_credit_and_caps_savings_after_a_hold() {
    let c = config();
    let mut l = Layer::new(c.layers[0], &c, 1., None);
    l.set_picture_allocation(12_000.);
    assert_eq!((l.credit, l.interval_credit), (12_000., 12_000.));
    l.elapsed = Some(0.);
    l.credit = -6_000.;
    l.interval_credit = 0.;
    l.advance(0.02, KEY_REPAY_SECONDS);
    let carried = (l.credit, l.interval_credit);
    l.set_picture_allocation(8_000.);
    assert_eq!((l.credit, l.interval_credit), carried);
    l.advance(2., KEY_REPAY_SECONDS);
    l.set_picture_allocation(4_000.);
    close(l.credit, l.credit_limit(), 1e-8);
    close(l.interval_credit - l.credit, 6_000., 1e-8);
}

#[test]
fn returning_upper_layer_uses_a_measured_packet_as_its_size_anchor() {
    for (upper_id, prior, retry) in [(1, true, false), (2, false, false), (2, true, true)] {
        let mut rc = RtcRateControl::cycle_level();
        let flat = config();
        let mut layered = flat.clone();
        layered.layers = vec![
            layer(0, 0, SIZE, 210_000, 15.),
            layer(0, upper_id, SIZE, 300_000, 30.),
        ];
        rc.configure(&layered);
        rc.advance(Duration::ZERO);
        let key = FrameParams {
            kind: FrameKind::Key,
            ..inter(0, 0)
        };
        keep(&mut rc, &key, |_| 90_000);
        let key_anchor = rc.key_anchor(0).unwrap();
        let upper = inter(0, upper_id);
        let dt = Duration::from_secs(1) / FPS;
        let mut anchor = None;
        if prior {
            rc.advance(dt);
            keep(&mut rc, &upper, |_| 4_000);
            anchor = Some(rc.upper_samples[&(0, upper_id)].1);
        }
        rc.advance(dt);
        let (mut step, room) = coding(rc.compute(&upper));
        if retry {
            let trial = Attempt::at(room + 10_000, step);
            step = rc.feedback(Feedback::Trial(trial)).unwrap().step;
            anchor = Some(trial);
        }
        let tiny = Attempt::at(112, step);
        let queued = rc.queued;
        rc.feedback(Feedback::Kept(tiny, KeptStats::default()));
        assert_eq!(rc.queued, queued + 112.);
        rc.configure(&flat);
        rc.advance(dt);
        keep(&mut rc, &inter(0, 0), |_| 5_000);
        rc.configure(&layered);
        rc.advance(dt);
        assert!(rc.layers[1].correction[Class::Inter as usize].is_none());
        let Decision::Code(CodeDecision {
            step,
            forecast_bits: Some(forecast),
            ..
        }) = rc.compute(&upper)
        else {
            panic!("expected a forecast for the returning upper layer");
        };
        let seed = Curve::inter_from_key(key_anchor, 1.);
        let expected = anchor.map_or(seed, |a| seed.with_previous_inter(a, 1.));
        assert_eq!(forecast, expected.predict(1., step).round());
    }
}

#[test]
fn a_costly_top_layer_borrows_only_within_the_same_picture_pair() {
    let price_pair = |top_id| {
        let mut c = config();
        c.layers = vec![
            layer(0, 0, SIZE, 270_000, 15.),
            layer(0, top_id, SIZE, 300_000, 30.),
        ];
        let mut rc = RtcRateControl::default();
        rc.configure(&c);
        for temporal in [0, top_id] {
            rc.advance(Duration::from_secs(1) / FPS);
            let _ = rc.compute(&inter(0, temporal));
            rc.feedback(Feedback::Kept(PACKET, KeptStats::default()));
        }
        rc.price_temporal_group(&inter(0, 0));
        let total = c.target_bps as f64 / 15.;
        let base = rc.layers[0].nominal_bits;
        assert!(
            (0.5 * total..18_000.).contains(&base),
            "top ID {top_id}: {base}"
        );
        close(base + rc.layers[1].nominal_bits, total, 1e-8);
        base
    };
    assert_eq!(price_pair(1), price_pair(2));
}

#[test]
fn a_retry_above_native_q_starts_from_the_applied_rate_step() {
    let mut rc = RtcRateControl::default();
    rc.configure(&config());
    let mut frame = inter(0, 0);
    frame.hard_room_bits = Some(4_000);
    rc.compute(&frame);
    let mut ordinary = rc.clone();
    // Both codings used the mode-decision lambda for step 32. Only the
    // second could signal 32; the first hit its native ceiling at 16.
    let at_ceiling = Attempt {
        lambda_scale: 4.,
        ..Attempt::at(8_000, 16.)
    };
    let native = Attempt::at(at_ceiling.bits, 32.);
    let retry = rc.feedback(Feedback::Trial(at_ceiling)).unwrap().step;
    assert_eq!(
        Some(retry),
        ordinary.feedback(Feedback::Trial(native)).map(|r| r.step)
    );
    assert!(retry > 32.);
    rc.feedback(Feedback::Kept(at_ceiling, KeptStats::default()));
    ordinary.feedback(Feedback::Kept(native, KeptStats::default()));
    let dt = Duration::from_secs(1) / FPS;
    rc.advance(dt);
    ordinary.advance(dt);
    assert_eq!(rc.compute(&frame), ordinary.compute(&frame));
}

#[test]
fn a_zero_budget_key_updates_the_reference_and_queue_but_preserves_an_existing_key_curve() {
    let mut rc = RtcRateControl::default();
    rc.configure(&config());
    let key = FrameParams {
        kind: FrameKind::Key,
        ..inter(0, 0)
    };
    let _ = rc.compute(&key);
    rc.feedback(Feedback::Kept(PACKET, KeptStats::default()));
    let prior = rc.layers[0].correction[Class::Key as usize].unwrap();
    let available_credit = rc.layers[0].credit;
    let starved = FrameParams {
        hard_room_bits: Some(0),
        ..key
    };
    let Decision::Code(CodeDecision {
        target_bits: Some(0.),
        ..
    }) = rc.compute(&starved)
    else {
        panic!("zero hard room yields a zero key target")
    };
    let tiny = Attempt {
        lambda_scale: 64.,
        ..Attempt::at(128, 200.)
    };
    rc.feedback(Feedback::Kept(tiny, KeptStats::default()));
    let layer = &rc.layers[0];
    let next = layer.correction[Class::Key as usize].unwrap();
    assert_eq!(next.predict(100., 8.), prior.predict(100., 8.));
    assert_eq!(next.predict(100., 64.), prior.predict(100., 64.));
    assert_eq!(rc.queued, (PACKET.bits + tiny.bits) as f64);
    assert_eq!(layer.credit, available_credit - tiny.bits as f64);
    assert_eq!(
        layer.key_anchor,
        Some(Attempt {
            step: 1600.,
            effective_step: 1600.,
            ..tiny
        })
    );

    // With no earlier model this retained packet still supplies the seed.
    let mut cold = RtcRateControl::default();
    cold.configure(&config());
    let _ = cold.compute(&starved);
    cold.feedback(Feedback::Kept(tiny, KeptStats::default()));
    assert!(cold.layers[0].correction[Class::Key as usize].is_some());
}

#[test]
fn scheduled_key_prices_the_stable_base_it_replaces_within_available_room() {
    use crate::rate_control::api::KeyCause;
    let mut rc = RtcRateControl::default();
    rc.configure(&config());
    let mut frame = inter(0, 0);
    frame.kind = FrameKind::Key;
    frame.key_cause = Some(KeyCause::First);
    rc.advance(Duration::ZERO);
    keep(&mut rc, &frame, |_| 75_000);
    frame.kind = FrameKind::Inter;
    frame.key_cause = None;
    rc.advance(Duration::from_secs_f64(1. / f64::from(FPS)));
    let _ = rc.compute(&frame);
    let base = Attempt::at(10_000, 1.);
    rc.feedback(Feedback::Kept(base, KeptStats::default()));
    rc.advance(Duration::from_secs_f64(1. / f64::from(FPS)));

    let offer = |cause, stable, room| {
        let mut controller = rc.clone();
        let mut key = frame;
        key.kind = FrameKind::Key;
        key.key_cause = Some(cause);
        key.complexity = Complexity::from_values(ComplexityValues {
            low_motion_share: Some(stable),
            ..key.complexity.values()
        });
        key.hard_room_bits = room;
        let Decision::Code(CodeDecision {
            target_bits: Some(target),
            ..
        }) = controller.compute(&key)
        else {
            panic!("expected a priced key");
        };
        target as u64
    };
    let normal = offer(KeyCause::Periodic, 0., None);
    let reused = offer(KeyCause::Periodic, 1., None);
    assert!(
        reused > normal && reused <= config().buffer_bits / 2,
        "{reused} vs {normal}"
    );
    assert_eq!(offer(KeyCause::Requested, 1., None), normal);
    assert_eq!(offer(KeyCause::Periodic, 1., Some(3_000)), 3_000);
}

#[test]
fn refinement_resumes_after_an_ordinary_inter_leaves_quantizer_headroom() {
    with_anchor(|rc, frame| {
        rc.advance(Duration::ZERO);
        assert!(map(rc, &frame).is_some());
        rc.feedback(Feedback::Kept(
            Attempt {
                lambda_scale: 4.,
                ..PACKET
            },
            KeptStats::default(),
        ));
        rc.advance(Duration::from_secs(1) / FPS);
        assert!(map(rc, &frame).is_none());
        kept(rc, &[false, false]);
        rc.advance(Duration::from_secs(1) / FPS);
        assert!(map(rc, &frame).is_some());
    });
}

#[test]
fn three_layer_savings_preserve_the_group_and_fund_its_references() {
    let mut c = config();
    c.layers = vec![
        layer(0, 0, SIZE, 180_000, 7.5),
        layer(0, 1, SIZE, 240_000, 15.),
        layer(0, 2, SIZE, 300_000, 30.),
    ];
    let mut rc = RtcRateControl::default();
    rc.configure(&c);
    let mut frame = inter(0, 0);
    rc.price_temporal_group(&frame);
    assert_eq!(rc.layers[0].nominal_bits, 24_000.);
    for (layer, bits) in rc.layers.iter_mut().zip([24_000, 80_000, 2_000]) {
        layer.last_inter_work = Some(1.);
        layer.last_inter_step = Some(8.);
        let packet = Attempt::at(bits, 8.);
        layer.correction[Class::Inter as usize] = Some(Curve::observe(
            None,
            Class::Inter,
            layer.nominal_bits,
            1.,
            None,
            packet,
        ));
    }
    rc.price_temporal_group(&frame);
    assert_eq!(rc.layers[0].nominal_bits, 24_000.);
    frame.complexity = Complexity::from_values(ComplexityValues {
        low_motion_share: Some(1.),
        ..frame.complexity.values()
    });
    rc.price_temporal_group(&frame);
    let [base, middle, top] = rc.layers.as_slice() else {
        unreachable!()
    };
    assert!(base.nominal_bits > 24_000.);
    assert_eq!(middle.nominal_bits, 8_000.);
    assert!(top.nominal_bits > 0. && top.nominal_bits < 4_000.);
    close(
        base.nominal_bits + middle.nominal_bits + 2. * top.nominal_bits,
        40_000.,
        1e-12,
    );
}

#[test]
fn a_periodic_key_preserves_the_measured_quality_of_the_chain_it_replaces() {
    use crate::rate_control::api::KeyCause;
    let price = |inter_mse, hard_room_bits| {
        let mut rc = RtcRateControl::default();
        rc.configure(&config());
        let mut frame = inter(0, 0);
        let dt = Duration::from_secs_f64(1. / f64::from(FPS));
        for (kind, mse, bits) in [
            (FrameKind::Key, 64., 35_000),
            (FrameKind::Inter, inter_mse, 3_000),
        ] {
            rc.advance(dt);
            frame.kind = kind;
            let Decision::Code(CodeDecision { step, .. }) = rc.compute(&frame) else {
                panic!("coded anchor")
            };
            let attempt = Attempt::at(bits, step);
            rc.feedback(Feedback::Kept(
                attempt,
                KeptStats {
                    luma_mse: Some(mse),
                    ..Default::default()
                },
            ));
        }
        rc.advance(dt);
        frame.kind = FrameKind::Key;
        frame.key_cause = Some(KeyCause::Periodic);
        frame.complexity = Complexity::from_values(ComplexityValues {
            low_motion_share: Some(0.),
            ..frame.complexity.values()
        });
        frame.hard_room_bits = hard_room_bits;
        let Decision::Code(CodeDecision {
            target_bits: Some(target),
            ..
        }) = rc.compute(&frame)
        else {
            panic!("periodic key")
        };
        target as u64
    };
    assert!(price(4., None) > price(256., None));
    assert_eq!(price(4., Some(3_000)), 3_000);
}

#[test]
fn a_nonbinding_peak_queue_does_not_collect_the_inter_debt_twice() {
    // Replay the same kept prefix through two queues. Both can accommodate
    // the next target. Only a binding room limit should change its price.
    let mut cfg = config();
    cfg.target_bps = 178_000;
    cfg.peak_bps = Some(cfg.target_bps);
    cfg.buffer_bits = cfg.target_bps;
    cfg.frame_rate = FrameRate { num: 25, den: 1 };
    cfg.layers = vec![layer(0, 0, (960, 540), cfg.target_bps, 25.)];
    let mut controller = RtcRateControl::cycle_level();
    controller.configure(&cfg);
    let mut picture = inter(0, 0);
    picture.frames_to_next_key = Some(150);
    for (i, (bytes, step)) in [
        (8758, 28.284),
        (2893, 50.397),
        (2866, 63.496),
        (2191, 80.),
        (1701, 100.794),
    ]
    .into_iter()
    .enumerate()
    {
        picture.kind = if i == 0 {
            FrameKind::Key
        } else {
            FrameKind::Inter
        };
        controller.advance(Duration::from_millis(if i == 0 { 0 } else { 40 }));
        controller.compute(&picture);
        let kept = Attempt::at(bytes * 8, step);
        controller.feedback(Feedback::Kept(kept, KeptStats::default()));
    }
    controller.advance(Duration::from_millis(40));
    let mut empty_queue = controller.clone();
    empty_queue.queued = 0.;
    let target = |rc: &mut RtcRateControl| {
        let Decision::Code(CodeDecision {
            target_bits: Some(target),
            max_bits: Some(room),
            ..
        }) = rc.compute(&picture)
        else {
            panic!("a coded inter picture is due")
        };
        assert!(room > target);
        target
    };
    let price = target(&mut controller);
    assert_eq!(price, target(&mut empty_queue));
    // Independent replay: (7048.8 scheduled bits minus 655.04 key
    // repayment) times 1 - (32,696.96 carried overspend + 580.22528
    // integrated debit) / 178,000 bits of capacity.
    assert_eq!(price, 5198.);
}
