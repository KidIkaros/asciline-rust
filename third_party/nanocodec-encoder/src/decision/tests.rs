//! Unit tests of the inter mode decision (`decision.rs` and its modules).

use super::*;
use crate::decision::finalists::FinalistList;
use crate::decision::refine::QuarterSwitch;
use crate::mv::MV_UNITS_PER_SAMPLE;
use crate::threshold_control::Turn;
use nc_common::{PlaneIndex, Source};

#[test]
fn an_added_winner_keeps_the_finalists_sorted() {
    let mv = |x| Mv { x, y: 0 };
    let mut list = FinalistList::new(3);
    for (score, x) in [(10.0, 1), (20.0, 2), (30.0, 3)] {
        list.push(score, mv(x));
    }
    list.ensure_winner(mv(4), 15.0);
    let (scores, mvs) = list.entries();
    assert_eq!(scores, [10.0, 15.0, 20.0]);
    assert_eq!(mvs, [mv(1), mv(4), mv(2)]);
}

fn residual_variance(source: &Source<'_>, reference: &Picture, block: &Block, mv: Mv) -> u64 {
    n_variance::<RankingCacheBackend>(
        Measurer::new::<RankingCacheBackend>(&Dsp::new(), source, reference, block).measure(mv),
        block,
    )
}

fn picture_with(f: impl Fn(usize, usize) -> u8) -> Picture {
    let mut p = Picture::new(32, 32, 0).unwrap();
    let mut y = p.plane_mut(PlaneIndex::Y).view_mut();
    for r in 0..32 {
        for (c, v) in y.row_mut(r).iter_mut().enumerate() {
            *v = f(r, c);
        }
    }
    p
}

#[test]
fn integer_probe_variance_gate_preserves_disabled_and_strict_boundary() {
    let mut params = DecisionParams::default();
    assert_eq!(params.codec_fullpel_probe_min_lambdas, 0.0);
    assert!(integer_probe_worth_trying(0.0, 2.0, 200.0, &params));
    params.codec_fullpel_probe = 0.0;
    assert!(!integer_probe_worth_trying(1000.0, 2.0, 200.0, &params));
    params.codec_fullpel_probe = 1.0;
    params.codec_fullpel_probe_min_lambdas = 0.25;
    assert!(!integer_probe_worth_trying(99.0, 2.0, 200.0, &params));
    assert!(integer_probe_worth_trying(100.0, 2.0, 200.0, &params));
    assert!(integer_probe_worth_trying(101.0, 2.0, 200.0, &params));
    for (value, valid) in [
        (0.0, true),
        (0.0094, true),
        (64.0, true),
        (-0.1, false),
        (64.1, false),
        (f32::NAN, false),
        (f32::INFINITY, false),
    ] {
        let mut overrides = crate::ParamOverrides::default();
        overrides.set("decision.codec_fullpel_probe_min_lambdas", value);
        assert_eq!(overrides.validate(&[DecisionParams::SPECS]).is_ok(), valid);
    }
}

#[test]
fn integer_probe_skips_overflow_and_keeps_full_pel_coordinates() {
    let block = Block::square(0, 0, 4);
    let max_full_pel = i16::MAX - (MV_UNITS_PER_SAMPLE as i16 - 1);
    for edge in [i16::MIN, max_full_pel] {
        let mut calls = 0;
        let best = best_integer_neighbor::<RankingCacheBackend>(
            Mv { x: edge, y: edge },
            100.0,
            &block,
            |mv| {
                assert!(mv.is_full_pel());
                calls += 1;
                Variance { sum: 0, sse: 100 }
            },
        );
        assert_eq!(calls, 2);
        assert!(best.is_none());
    }
}

#[test]
fn integer_probe_stops_when_zero_variance_cannot_be_improved() {
    let block = Block::square(0, 0, 4);
    assert!(
        best_integer_neighbor::<RankingCacheBackend>(Mv::ZERO, 0.0, &block, |_| {
            panic!("zero-variance seed must not probe")
        })
        .is_none()
    );
    let mut calls = 0;
    let winner = best_integer_neighbor::<RankingCacheBackend>(Mv::ZERO, 100.0, &block, |_| {
        calls += 1;
        Variance { sse: 0, sum: 0 }
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(winner.0, Mv::from_full_pel(1, 0));
    assert_eq!(winner.1, Variance { sse: 0, sum: 0 });
}

#[test]
fn integer_probe_keeps_strict_ties_and_returns_measured_statistics() {
    let block = Block::square(0, 0, 4);
    let mut calls = Vec::new();
    let best = best_integer_neighbor::<RankingCacheBackend>(Mv::ZERO, 100.0, &block, |mv| {
        calls.push(mv);
        Variance {
            sum: 0,
            sse: if mv.x == MV_UNITS_PER_SAMPLE as i16 {
                50
            } else {
                100
            },
        }
    });
    assert_eq!(calls.len(), 4);
    assert_eq!(
        best,
        Some((
            Mv {
                x: MV_UNITS_PER_SAMPLE as i16,
                y: 0
            },
            Variance { sum: 0, sse: 50 }
        ))
    );
    assert!(
        best_integer_neighbor::<RankingCacheBackend>(Mv::ZERO, 100.0, &block, |_| Variance {
            sum: 0,
            sse: 100
        })
        .is_none()
    );
    let defaults = DecisionParams::default();
    assert_eq!(defaults.codec_fullpel_probe, 1.0);
    for (value, valid) in [
        (0.0, true),
        (1.0, true),
        (-0.1, false),
        (1.1, false),
        (f32::NAN, false),
        (f32::INFINITY, false),
    ] {
        let mut params = crate::ParamOverrides::default();
        params.set("decision.codec_fullpel_probe", value);
        assert_eq!(params.validate(&[DecisionParams::SPECS]).is_ok(), valid);
    }
}

#[test]
fn codec_seed_gate_preserves_disabled_and_threshold_boundary_search() {
    let mut params = DecisionParams::from_overrides(&crate::params::ParamOverrides::default());
    let start = (64.0, 64.0, Mv::ZERO);
    let mut calls = 0;
    let mut count = |_| {
        calls += 1;
        (100.0, 100.0)
    };
    refine_codec_seed(start, 1.0, 64.0, &params, &mut count, PresetQuarter);
    assert!(calls > 0);
    params.codec_subpel_seed_lambdas = 2.0;
    let bypassed = |_| panic!("seed should bypass search");
    let kept = refine_codec_seed(start, 1.0, 64.0, &params, bypassed, PresetQuarter);
    assert_eq!(kept, start);
    params.codec_subpel_seed_lambdas = 1.0;
    calls = 0;
    let mut count = |_| {
        calls += 1;
        (100.0, 100.0)
    };
    refine_codec_seed(start, 1.0, 64.0, &params, &mut count, PresetQuarter);
    assert!(calls > 0);
    let flat = |_| (100.0, 100.0);
    refine_codec_seed(start, 0.0, 64.0, &params, flat, PresetQuarter);
}

#[test]
fn quarter_walk_reaches_a_diagonal_from_an_updated_winner() {
    let mut params = DecisionParams::from_overrides(&crate::params::ParamOverrides::default());
    let cost = |mv: Mv| {
        let value = match (mv.x, mv.y) {
            (0, 0) => 100.0,
            (-1, 0) => 70.0,
            (-1, -1) => 20.0,
            _ => 200.0,
        };
        (value, value)
    };
    let start = (100.0, 100.0, Mv::ZERO);
    assert_eq!(
        refine_codec_subpel(start, &params, cost, PresetQuarter).2,
        Mv { x: -1, y: 0 }
    );
    params.subpel_walk = 1.0;
    assert_eq!(
        refine_codec_subpel(start, &params, cost, PresetQuarter).2,
        Mv { x: -1, y: -1 }
    );
}

#[test]
fn svt_bias_is_relative_to_the_initial_me_vector_and_only_the_first_move() {
    let mut params = DecisionParams::from_overrides(&crate::params::ParamOverrides::default());
    params.subpel_walk = 2.0;
    let mut calls = 0;
    let cost = |mv: Mv| {
        calls += 1;
        let value = match (mv.x, mv.y) {
            (6, 0) => 95.0,
            (2, 0) => 80.0,
            (4, 2) => 76.0,
            (5, 2) => 75.0,
            (5, 3) => 74.0,
            _ => 200.0,
        };
        (value, value)
    };
    let start = (100.0, 100.0, Mv { x: 4, y: 0 });
    let result = refine_codec_subpel(start, &params, cost, PresetQuarter);
    assert_eq!(result, (74.0, 74.0, Mv { x: 5, y: 3 }));
    assert_eq!(calls, 6);
}

/// A switch that always takes one turn, and keeps what it is told.
struct FixedTurn {
    turn: Turn,
    recorded: Vec<(f32, f32)>,
}

impl QuarterSwitch for &mut FixedTurn {
    fn turn(&mut self) -> Turn {
        self.turn
    }

    fn record(&mut self, before: f32, kept: f32) {
        self.recorded.push((before, kept));
    }
}

#[test]
fn a_switched_quarter_stage_is_measured_or_replaced_by_the_predicted_step() {
    let mut params = DecisionParams::from_overrides(&crate::params::ParamOverrides::default());
    params.subpel_walk = 1.0;
    params.subpel_move_bias = 1.0;
    // The half stage does not move; its costs lean towards -x, where the
    // quarter neighbour is the best vector.
    let value = |mv: Mv| match (mv.x, mv.y) {
        (0, 0) => 100.0,
        (-2, 0) => 120.0,
        (2, 0) => 300.0,
        (-1, 0) => 90.0,
        _ => 400.0,
    };
    let start = (100.0, 100.0, Mv::ZERO);
    let run = |params: &DecisionParams, turn: Turn| {
        let mut calls = 0;
        let mut switch = FixedTurn {
            turn,
            recorded: Vec::new(),
        };
        let cost = |mv: Mv| {
            calls += 1;
            (value(mv), value(mv))
        };
        let best = refine_codec_subpel(start, params, cost, &mut switch);
        (best.2, calls, switch.recorded)
    };
    let found = Mv { x: -1, y: 0 };
    // Measured with no prediction: the cheap alternative loses the gain.
    assert_eq!(run(&params, Turn::Measure), (found, 7, vec![(100.0, 90.0)]));
    // No step predicted: the cheap turn stops at the half stage.
    assert_eq!(run(&params, Turn::Cheap), (Mv::ZERO, 4, vec![]));
    // The parabola predicts the step: one probe finds it, and a
    // measured turn records that the alternative loses nothing.
    params.subpel_quarter_predict = 1.0;
    assert_eq!(run(&params, Turn::Cheap), (found, 5, vec![]));
    assert_eq!(
        run(&params, Turn::Measure),
        (found, 7, vec![(100.0, 100.0)])
    );
    assert_eq!(run(&params, Turn::Preset), (found, 7, vec![]));
}

#[test]
fn exact_shift_has_zero_residual_variance() {
    let reference = picture_with(|r, c| ((r * 7 + c * 13) % 251) as u8);
    // The source is the reference moved left by 3, up by 2.
    let source = picture_with(|r, c| (((r + 2) * 7 + (c + 3) * 13) % 251) as u8);
    let block = Block::square(8, 8, 3);
    assert_eq!(
        residual_variance(
            &Source::from(&source),
            &reference,
            &block,
            Mv::from_full_pel(3, 2)
        ),
        0
    );
    assert!(residual_variance(&Source::from(&source), &reference, &block, Mv::ZERO) > 0);
}

#[test]
fn out_of_picture_references_are_clamped() {
    let flat = picture_with(|_, _| 77);
    let block = Block::square(0, 0, 3);
    assert_eq!(
        residual_variance(
            &Source::from(&flat),
            &flat,
            &block,
            Mv::from_full_pel(-40, -40)
        ),
        0
    );
}
struct RankingCacheBackend {
    saved: Option<(Mv, Vec<u8>, Variance)>,
}
impl CodecBackend for RankingCacheBackend {
    const CONTEXT_CHAIN: bool = false;
    // A stub: no container.
    fn spatial_unit_overhead_bytes(&self, _: &[usize], _: Option<u8>) -> usize {
        0
    }

    type LeafChoices = ();

    crate::test_backend::inert_hooks!(
        families,
        square,
        filters,
        stream,
        frame,
        layout,
        static_skips,
        lambda,
        final_stage
    );

    const CACHE_EXACT_LUMA: bool = true;
    fn new(_: &crate::config::EncoderConfig) -> Result<Self, crate::config::ConfigError> {
        Ok(Self { saved: None })
    }
    fn superblock_log2(&self) -> u8 {
        6
    }
    fn min_block_log2(&self) -> u8 {
        3
    }
    fn luma_filter(&self) -> Option<Filter> {
        Some(Filter::Av1)
    }
    fn mv_candidates(&mut self, _: &Block, out: &mut Vec<Mv>) {
        out.push(Mv { x: -1, y: 0 });
    }
    fn mode_bits(&self, _: &Block, mode: &PredictionMode) -> f32 {
        if *mode == PredictionMode::Inter(Mv { x: -1, y: 0 }) {
            0.0
        } else {
            1e9
        }
    }
    fn cache_exact_luma(&mut self, _: &Block, mv: Mv, _: Filter, pixels: &[u8], stats: Variance) {
        self.saved = Some((mv, pixels.to_vec(), stats));
    }
    fn begin_frame(&mut self, _: &crate::backend::FramePlan) {}
    fn begin_superblock(&mut self, _: usize, _: usize) {}
    fn write_partition(&mut self, _: &Block, _: bool) {}
    fn encode_block(
        &mut self,
        _: &Block,
        _: &crate::backend::BlockDecision,
        _: &nc_common::Source<'_>,
        _: Option<&Picture>,
        _: &mut Picture,
    ) {
    }

    fn coded_bits(&mut self) -> Option<f64> {
        None
    }

    fn kept_leaf(&self, _: &Block) -> crate::backend::KeptLeaf {
        crate::backend::KeptLeaf::default()
    }
    fn end_frame(&mut self) -> Vec<u8> {
        Vec::new()
    }
}

#[test]
fn cached_prediction_tracks_rate_weighted_winner_not_lowest_distortion() {
    let reference = picture_with(|y, x| ((x * 13 + y * 7 + (x ^ y) * 3) % 251) as u8);
    let source = picture_with(|y, x| (((x + 1) * 13 + y * 7 + ((x + 1) ^ y) * 3) % 251) as u8);
    let dsp = Dsp::new();
    let block = Block::square(8, 8, 3);
    let source = Source::from(&source);
    let measurer = Measurer::new::<RankingCacheBackend>(&dsp, &source, &reference, &block);
    assert_eq!(measurer.measure(Mv { x: 4, y: 0 }).sse, 0);
    let mut backend = RankingCacheBackend { saved: None };
    let params = DecisionParams::from_overrides(&crate::params::ParamOverrides::default());
    let choice = choose_inter_mode(
        &dsp,
        &mut backend,
        &block,
        (&source, &reference, None),
        Mv { x: 4, y: 0 },
        None,
        &mut DecisionScratch::default(),
        (None, false, None),
        &params,
        None,
    );
    assert_eq!(
        choice.mode.prediction(),
        PredictionMode::Inter(Mv { x: -1, y: 0 })
    );
    let (mv, pixels, stats) = backend.saved.unwrap();
    assert_eq!(mv, Mv { x: -1, y: 0 });
    measurer.with_exact_prediction(mv, Filter::Av1, |expected_stats, expected_pixels, _| {
        assert_eq!(stats, expected_stats);
        assert_eq!(pixels, expected_pixels);
    });
}

#[test]
fn subpel_and_skip_shifts_are_exact_at_zero_and_linear_when_active() {
    let mut params = DecisionParams::from_overrides(&crate::params::ParamOverrides::default());
    params.codec_subpel_seed_lambdas = 0.03;
    params.skip_no_refine_lambdas = 0.25;
    assert_eq!(
        effective_subpel_seed_gate(256.0, 33.0, Mv::ZERO, &params),
        0.03
    );
    assert_eq!(effective_skip_no_refine(33.0, &params), 0.25);

    params.subpel_seed_shift_bias = 0.02;
    params.subpel_seed_shift_size = 0.04; // 32x32 (area=1024): (10 - 8)*0.25 = 0.5 -> +0.02
    params.subpel_seed_shift_zero_mv = 0.01;
    let g = effective_subpel_seed_gate(1024.0, 33.0, Mv::ZERO, &params);
    assert!((g - 0.08).abs() < 1e-6, "got {g}");
    let g_mov = effective_subpel_seed_gate(1024.0, 33.0, Mv { x: 4, y: 0 }, &params);
    assert!((g_mov - 0.07).abs() < 1e-6, "got {g_mov}");

    params.skip_no_refine_shift_bias = -0.5;
    assert_eq!(effective_skip_no_refine(33.0, &params), 0.0);
}
