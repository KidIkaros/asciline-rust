//! [`Traced`] against a scripted inner controller and synthetic sizes.

use super::*;
use crate::FrameRate;
use crate::rate_control::FixedShare;
use crate::rate_control::api::{BlockMap, Complexity, ComplexityValues, KeptStats, LayerBudget};

const FRAME: Duration = Duration::from_nanos(1_000_000_000 / 30);

fn config(target_bps: u64, buffer_bits: u64, initial: u64) -> RateConfig {
    RateConfig {
        target_bps,
        peak_bps: None,
        buffer_bits,
        initial_queued_bits: initial,
        optimal_queued_bits: None,
        frame_rate: FrameRate { num: 30, den: 1 },
        step_range: (1., 200.),
        max_frame_bits: None,
        max_step_change: None,
        drop: None,
        key_period: None,
        strict_buffer: false,
        requested: None,
        layers: vec![LayerBudget {
            spatial: 0,
            temporal: 0,
            width: 1280,
            height: 720,
            cumulative_temporal_bps: target_bps,
            cumulative_fps: 30.,
            step_range: None,
        }],
    }
}

fn picture(kind: FrameKind) -> FrameParams<'static> {
    FrameParams {
        kind,
        referenced: true,
        droppable: true,
        complexity: Complexity::from_values(ComplexityValues {
            intra_variance: 100.,
            zero_motion_sad: Some(2.),
            mc_sad: Some(1.),
            source_change_sad: Some(1.5),
            low_motion_share: Some(0.3),
            camera_motion: Some(0.5),
            compensable_share: Some(0.8),
            noise_sigma: None,
        }),
        ..FrameParams::default()
    }
}

fn code(step: f64, forecast_bits: Option<u64>) -> Decision<'static> {
    Decision::Code(CodeDecision {
        max_bits: Some(50_000.),
        target_bits: Some(10_000.),
        forecast_bits: forecast_bits.map(|bits| bits as f64),
        ..CodeDecision::at(step)
    })
}

fn kept(bits: u64, step: f64) -> Feedback<'static> {
    Feedback::Kept(Attempt::at(bits, step), KeptStats::default())
}

/// Answers from a script and logs every call it is given.
#[derive(Default)]
struct Script {
    decisions: VecDeque<Decision<'static>>,
    retries: VecDeque<Option<f64>>,
    calls: Vec<String>,
}

impl RateControl for Script {
    fn configure(&mut self, config: &RateConfig) {
        self.calls.push(format!("configure {config:?}"));
    }

    fn advance(&mut self, elapsed: Duration) {
        self.calls.push(format!("advance {elapsed:?}"));
    }

    fn compute(&mut self, frame: &FrameParams<'_>) -> Decision<'_> {
        self.calls.push(format!("compute {frame:?}"));
        self.decisions.pop_front().expect("a scripted decision")
    }

    fn feedback(&mut self, event: Feedback<'_>) -> Option<Retry> {
        self.calls.push(format!("feedback {event:?}"));
        match event {
            Feedback::Trial(_) => self.retries.pop_front().flatten().map(|step| Retry {
                step,
                forecast_bits: None,
            }),
            Feedback::Kept(..) => None,
        }
    }
}

/// Code one picture of a new input: its first attempt `bits`, kept.
fn coded(rc: &mut impl RateControl, kind: FrameKind, bits: u64) {
    rc.advance(FRAME);
    if let Decision::Code(CodeDecision { step, .. }) = rc.compute(&picture(kind)) {
        rc.feedback(kept(bits, step));
    }
}

fn traced(decisions: impl IntoIterator<Item = Decision<'static>>) -> Traced<Script> {
    Traced::new(Script {
        decisions: decisions.into_iter().collect(),
        ..Script::default()
    })
}

fn warnings(rc: &mut Traced<Script>) -> Vec<Warning> {
    std::iter::from_fn(|| rc.take_warning()).collect()
}

/// A steady stream at its target with honest forecasts.
fn clean_run() -> Traced<Script> {
    let mut rc = traced((0..200).map(|_| code(20., Some(10_000))));
    rc.configure(&config(300_000, 300_000, 100_000));
    for _ in 0..200 {
        coded(&mut rc, FrameKind::Inter, 10_000);
    }
    rc.finish();
    rc
}

#[test]
fn a_clean_run_raises_nothing() {
    let mut rc = clean_run();
    assert_eq!(warnings(&mut rc), []);
    assert_eq!(rc.counts(), TraceCounts::default());
    assert_eq!(rc.rows().count(), 200);
}

/// The replay against a hand-computed queue: a coded input, a hold, a drop,
/// a two-attempt picture, then a rate change (queue kept).
#[test]
fn the_replay_matches_a_hand_computed_queue() {
    let mut rc = traced([
        code(20., Some(20_000)),
        Decision::Drop,
        code(20., Some(30_000)),
        code(30., Some(10_000)),
    ]);
    rc.inner.retries.push_back(Some(30.));
    rc.configure(&config(300_000, 300_000, 100_000));
    // input 0: no time has passed; 20 000 kept
    rc.advance(Duration::ZERO);
    rc.compute(&picture(FrameKind::Key));
    rc.feedback(kept(20_000, 20.));
    // input 1: held (drains 10 000)
    rc.advance(FRAME);
    // input 2: dropped (drains 10 000)
    rc.advance(FRAME);
    rc.compute(&picture(FrameKind::Inter));
    // input 3: drains 10 000; 50 000 tried, 30 000 kept at a coarser step
    rc.advance(FRAME);
    rc.compute(&picture(FrameKind::Inter));
    assert_eq!(
        rc.feedback(Feedback::Trial(Attempt::at(50_000, 20.)))
            .map(|r| r.step),
        Some(30.)
    );
    rc.feedback(kept(30_000, 30.));
    // a rate cut keeps the queue; input 4 drains 5 000 and keeps 10 000
    rc.configure(&config(150_000, 150_000, 0));
    rc.advance(FRAME);
    rc.compute(&picture(FrameKind::Inter));
    rc.feedback(kept(10_000, 30.));
    rc.finish();

    let rows: Vec<_> = std::iter::from_fn(|| rc.take_row()).collect();
    let expected = [
        (InputKind::Key, 100_000., 120_000., 1, 0),
        (InputKind::Held, 110_000., 110_000., 0, 0),
        (InputKind::Dropped, 100_000., 100_000., 0, 0),
        (InputKind::Inter, 90_000., 120_000., 2, 1),
        (InputKind::Inter, 115_000., 125_000., 1, 1),
    ];
    assert_eq!(rows.len(), expected.len());
    for (row, (kind, before, after, codings, recoded)) in rows.iter().zip(expected) {
        let at = row.input;
        assert_eq!(row.kind(), kind, "input {at}");
        assert!(
            (row.queue_before - before).abs() < 0.01,
            "input {at}: {row:?}"
        );
        assert!(
            (row.queue_after - after).abs() < 0.01,
            "input {at}: {row:?}"
        );
        assert_eq!(row.codings(), codings, "input {at}");
        assert_eq!(row.recoded_inputs, recoded, "input {at}");
    }
    assert_eq!(rows[3].first_bits(), Some(50_000));
    assert_eq!(rows[3].bits(), 30_000);
    assert_eq!(rows[4].target_bps, 150_000);
    assert_eq!(rows[4].time, 4 * FRAME);
    // the forecast miss of input 3 is 50 000 against 30 000: no warning
    assert_eq!(rc.counts().forecast_miss, 0);
}

#[test]
fn an_accepted_trial_is_one_coding() {
    let mut rc = traced([code(20., Some(10_000))]);
    rc.inner.retries.push_back(None);
    rc.configure(&config(300_000, 300_000, 100_000));
    rc.advance(FRAME);
    rc.compute(&picture(FrameKind::Inter));
    assert_eq!(rc.feedback(Feedback::Trial(Attempt::at(60_000, 20.))), None);
    rc.feedback(kept(60_000, 20.));
    rc.finish();
    let row = rc.take_row().expect("one input");
    assert_eq!(
        (row.codings(), row.bits(), row.recoded_inputs),
        (1, 60_000, 0)
    );
}

/// A trial the controller asked to re-code but the encoder kept as it was
/// (no strictly coarser quantizer left) is still one coding.
#[test]
fn a_trial_kept_unchanged_is_one_coding() {
    let mut rc = traced([code(20., Some(10_000))]);
    rc.inner.retries.push_back(Some(20.5));
    rc.configure(&config(300_000, 300_000, 100_000));
    rc.advance(FRAME);
    rc.compute(&picture(FrameKind::Inter));
    rc.feedback(Feedback::Trial(Attempt::at(60_000, 20.)));
    rc.feedback(kept(60_000, 20.));
    rc.note_native_quantizer(51);
    rc.finish();
    let row = rc.take_row().expect("one input");
    assert_eq!((row.codings(), row.bits()), (1, 60_000));
    assert_eq!(row.native_quantizer, Some(51));
}

/// Counts the cells a controller measures on a kept picture.
struct Counting(std::cell::Cell<usize>);

impl super::super::api::MeasureCells for Counting {
    fn measure(&self, _row: usize, _first_col: usize, out: &mut [u32]) {
        self.0.set(self.0.get() + out.len());
        out.fill(0);
    }

    fn measured(&self) -> bool {
        self.0.get() > 0
    }

    fn cells(&self) -> usize {
        4
    }
}

/// The kept picture's errors cost nothing unless read: a controller that
/// reads none makes no measurement (and none is traced); one cell read is
/// one cell measured, traced as the grid measured on.
#[test]
fn kept_errors_are_measured_only_where_read() {
    use super::super::api::KeptErrors;
    let counting = Counting(std::cell::Cell::new(0));
    let stats = KeptStats {
        cell_errors: Some(KeptErrors::new(&counting)),
        ..KeptStats::default()
    };
    let mut rc = traced([code(20., Some(10_000))]);
    rc.configure(&config(300_000, 300_000, 0));
    rc.advance(FRAME);
    rc.compute(&picture(FrameKind::Inter));
    rc.feedback(Feedback::Kept(Attempt::at(9_000, 20.), stats));
    assert_eq!(
        counting.0.get(),
        0,
        "a controller that reads none measures none"
    );
    assert_eq!(KeptFacts::from(&stats).cell_sse, None);
    let mut one = [7];
    stats.cell_errors.expect("lent").measure(0, 1, &mut one);
    assert_eq!((counting.0.get(), one), (1, [0]));
    assert_eq!(KeptFacts::from(&stats).cell_sse, Some(4));
}

/// A returned block map and the cells the kept coding refreshed are
/// recorded (the map itself is the controller's, not copied).
#[test]
fn a_block_map_and_refreshed_cells_are_recorded() {
    static MAP: [f64; 4] = [0., -6., 0., 6.];
    static MAP_CELLS: [usize; 2] = [1, 3];
    static REFRESHED: [bool; 4] = [true, false, true, true];
    let mut rc = traced([Decision::Code(CodeDecision {
        forecast_bits: Some(10_000.),
        block_offsets: Some(BlockMap {
            qp_offsets: &MAP,
            cells: Some(&MAP_CELLS),
            squares: false,
        }),
        ..CodeDecision::at(20.)
    })]);
    rc.configure(&config(300_000, 300_000, 0));
    rc.advance(FRAME);
    rc.compute(&picture(FrameKind::Inter));
    let stats = KeptStats {
        refreshed_cells: Some(&REFRESHED),
        ..KeptStats::default()
    };
    let coding = Attempt {
        effective_step: 17.5,
        ..Attempt::at(9_000, 20.)
    };
    rc.feedback(Feedback::Kept(coding, stats));
    rc.finish();
    let row = rc.take_row().expect("one input");
    let picture = &row.pictures[0];
    assert!(matches!(
        picture.decision,
        DecisionRecord::Code {
            block_map: true,
            ..
        }
    ));
    assert_eq!(picture.refreshed_cells, Some(3));
    assert_eq!(picture.kept.map(|a| a.effective_step), Some(17.5));
}

#[test]
fn a_forecast_miss_fires_over_and_under() {
    let mut rc = traced([
        code(20., Some(1_000)),
        code(20., Some(40_000)),
        code(20., Some(10_000)),
    ]);
    rc.configure(&config(300_000, 1_000_000, 0));
    coded(&mut rc, FrameKind::Inter, 20_000); // 8x over (floor 2 500)
    coded(&mut rc, FrameKind::Inter, 5_000); // 1/8
    coded(&mut rc, FrameKind::Inter, 12_000); // within
    let found = warnings(&mut rc);
    assert_eq!(rc.counts().forecast_miss, 2, "{found:?}");
    assert!(matches!(found[0], Warning::ForecastMiss { ratio, .. } if (ratio - 8.).abs() < 1e-9));
    assert!(
        matches!(found[1], Warning::ForecastMiss { ratio, .. } if (ratio - 0.125).abs() < 1e-9)
    );
}

#[test]
fn a_missing_forecast_is_counted_and_raised_once() {
    let mut rc = traced([code(20., None), code(20., None)]);
    rc.configure(&config(300_000, 300_000, 0));
    coded(&mut rc, FrameKind::Inter, 10_000);
    coded(&mut rc, FrameKind::Inter, 90_000);
    assert_eq!(warnings(&mut rc), [Warning::NoForecast { input: 0 }]);
    assert_eq!(rc.counts().no_forecast, 2);
    assert_eq!(rc.counts().forecast_miss, 0);
}

#[test]
fn a_buffer_overrun_fires_on_the_picture_that_adds_it() {
    let mut rc = traced([code(20., Some(30_000)), code(20., Some(10_000))]);
    rc.configure(&config(300_000, 300_000, 290_000));
    // drains 10 000 to 280 000, adds 30 000: 310 000 over 300 000
    coded(&mut rc, FrameKind::Inter, 30_000);
    coded(&mut rc, FrameKind::Inter, 0);
    let found = warnings(&mut rc);
    assert_eq!(rc.counts().buffer_overrun, 1, "{found:?}");
    assert!(matches!(found[0], Warning::BufferOverrun { input: 0, .. }));
}

#[test]
fn bits_carried_over_a_capacity_cut_are_not_an_overrun() {
    let mut rc = traced([code(20., Some(30_000)), code(20., Some(1_000))]);
    rc.configure(&config(300_000, 300_000, 250_000));
    coded(&mut rc, FrameKind::Inter, 30_000); // 270 000 of 300 000
    rc.configure(&config(150_000, 150_000, 0));
    // the queue (265 000 after this drain) is over the new 150 000 by
    // carried bits only; 1 000 more is not this picture's overrun
    coded(&mut rc, FrameKind::Inter, 1_000);
    assert_eq!(rc.counts().buffer_overrun, 0);
}

#[test]
fn an_oversized_inter_picture_fires_and_a_key_does_not() {
    let mut rc = traced([code(20., Some(110_000)), code(20., Some(110_000))]);
    rc.configure(&config(300_000, 1_000_000, 0));
    coded(&mut rc, FrameKind::Key, 110_000);
    coded(&mut rc, FrameKind::Inter, 110_000); // 11 drains of 10 000
    let found = warnings(&mut rc);
    assert_eq!(rc.counts().oversized_picture, 1, "{found:?}");
    assert!(matches!(
        found[0],
        Warning::OversizedPicture { input: 1, .. }
    ));
}

#[test]
fn a_rate_off_target_fires_once_on_entering() {
    let mut rc = traced((0..200).map(|_| code(20., Some(20_000))));
    rc.configure(&config(300_000, 100_000_000, 0));
    for _ in 0..200 {
        coded(&mut rc, FrameKind::Inter, 20_000); // twice the target
    }
    rc.finish();
    let found = warnings(&mut rc);
    assert_eq!(rc.counts().rate_off_target, 1, "{found:?}");
    assert!(matches!(found[0], Warning::RateOffTarget { ratio, .. } if (ratio - 2.).abs() < 1e-3));
}

#[test]
fn retries_over_the_limit_fire() {
    let mut rc = traced([code(20., Some(10_000))]);
    rc.inner.retries.extend([Some(25.), Some(30.), Some(40.)]);
    rc.configure(&config(300_000, 300_000, 0));
    rc.advance(FRAME);
    rc.compute(&picture(FrameKind::Inter));
    for step in [20., 25., 30.] {
        rc.feedback(Feedback::Trial(Attempt::at(60_000, step)));
    }
    rc.feedback(kept(9_000, 40.));
    let found = warnings(&mut rc);
    assert_eq!(rc.counts().retries, 1, "{found:?}");
    assert!(matches!(
        found.last(),
        Some(Warning::Retries { codings: 4, .. })
    ));
}

/// The same calls with and without the decorator: identical answers, and
/// the inner controller sees identical calls.
#[test]
fn forwarding_is_transparent() {
    let script = || Script {
        decisions: [code(20., Some(10_000)), Decision::Drop, code(25., None)].into(),
        retries: [Some(30.), None].into(),
        calls: Vec::new(),
    };
    let drive = |rc: &mut dyn RateControl| {
        rc.configure(&config(300_000, 300_000, 0));
        rc.advance(FRAME);
        let mut answers = vec![format!("{:?}", rc.compute(&picture(FrameKind::Key)))];
        answers.push(format!(
            "{:?}",
            rc.feedback(Feedback::Trial(Attempt::at(9, 20.)))
        ));
        answers.push(format!("{:?}", rc.feedback(kept(8, 30.))));
        rc.advance(FRAME);
        rc.advance(FRAME);
        answers.push(format!("{:?}", rc.compute(&picture(FrameKind::Inter))));
        rc.configure(&config(200_000, 200_000, 0));
        rc.advance(FRAME);
        answers.push(format!("{:?}", rc.compute(&picture(FrameKind::Inter))));
        answers.push(format!(
            "{:?}",
            rc.feedback(Feedback::Trial(Attempt::at(7, 25.)))
        ));
        answers.push(format!("{:?}", rc.feedback(kept(7, 25.))));
        answers
    };
    let mut bare = script();
    let mut wrapped = Traced::new(script());
    assert_eq!(drive(&mut bare), drive(&mut wrapped));
    assert_eq!(bare.calls, wrapped.inner().calls);

    // and around a real controller, boxed as the encoder holds it
    let mut real = FixedShare::default();
    let mut boxed: Traced<Box<dyn RateControl>> = Traced::new(Box::new(FixedShare::default()));
    for rc in [&mut real as &mut dyn RateControl, &mut boxed] {
        rc.configure(&config(300_000, 300_000, 0));
    }
    for n in 0..50u64 {
        let size = 5_000 + 300 * (n % 7);
        real.advance(FRAME);
        boxed.advance(FRAME);
        let a = real.compute(&picture(FrameKind::Inter));
        let b = boxed.compute(&picture(FrameKind::Inter));
        assert_eq!(a, b);
        let Decision::Code(CodeDecision { step, .. }) = a else {
            panic!("drops are off")
        };
        real.feedback(kept(size, step));
        boxed.feedback(kept(size, step));
    }
}

/// The CSV carries the checker's columns by name, one line per input.
#[test]
fn the_csv_has_the_checker_columns() {
    let mut rc = clean_run();
    let mut out = Vec::new();
    write_csv_header(&mut out).unwrap();
    while let Some(row) = rc.take_row() {
        write_csv_row(&mut out, &row).unwrap();
    }
    let text = String::from_utf8(out).unwrap();
    let mut lines = text.lines();
    let header: Vec<_> = lines.next().unwrap().split(',').collect();
    for column in [
        "frame",
        "type",
        "bytes",
        "codings",
        "recoded_frames",
        "target_bps",
        "temporal_layer",
        "forecast_first_bits",
        "first_coding_bits",
    ] {
        assert!(header.contains(&column), "{column}");
    }
    let first: Vec<_> = lines.next().unwrap().split(',').collect();
    assert_eq!(first.len(), header.len());
    let field = |name: &str| first[header.iter().position(|h| *h == name).unwrap()];
    assert_eq!(
        (field("frame"), field("type"), field("bytes")),
        ("0", "Inter", "1250")
    );
    assert_eq!(
        (field("forecast_first_bits"), field("first_coding_bits")),
        ("10000", "10000")
    );
    assert_eq!(lines.count(), 199);
}

#[test]
fn the_trace_records_the_coding_intent() {
    let refine = Decision::Code(CodeDecision {
        forecast_bits: Some(9_000.),
        intent: CodingIntent::RefineReference,
        ..CodeDecision::at(20.)
    });
    let mut rc = traced([code(20., Some(9_000)), refine]);
    rc.configure(&config(300_000, 300_000, 0));
    coded(&mut rc, FrameKind::Key, 9_000);
    coded(&mut rc, FrameKind::Inter, 9_000);
    rc.finish();
    let intents: Vec<_> = std::iter::from_fn(|| rc.take_row())
        .flat_map(|row| row.pictures)
        .map(|picture| match picture.decision {
            DecisionRecord::Code { intent, .. } => Some(intent),
            DecisionRecord::Drop => None,
        })
        .collect();
    assert_eq!(
        intents,
        [
            Some(CodingIntent::Ordinary),
            Some(CodingIntent::RefineReference)
        ]
    );
}
