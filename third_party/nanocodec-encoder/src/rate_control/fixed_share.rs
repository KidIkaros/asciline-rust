//! The reference [`RateControl`] (`rate.controller=1`): the smallest
//! controller that holds a rate, to prove the trait's path end to end and to
//! show an implementation what it is given. Not tuned for quality.
//!
//! A leaky bucket: [`RateControl::advance`] drains the queue at the target
//! rate, a kept coding adds its bits. Each picture's target is its layer's
//! per-picture share of the rate (a key takes [`KEY_SHARE`] pictures'
//! worth), less the queue's excess over its optimal level spread over
//! [`CATCH_UP_PICTURES`]. The step comes from a one-coefficient size model
//! per (kind, spatial layer, temporal layer): `bits = coefficient * pixels /
//! step`, the coefficient re-measured from every coding's actual bits. On
//! a spatial stream a picture may fill only its layer's share of the free
//! room, the rest left for the layers above it in the same input
//! (`room_share`); it never leaves a layer out (`plan_unit`'s default).

use super::api::{
    Attempt, CodeDecision, Decision, Feedback, FrameKind, FrameParams, LayerBudget, LayerDue,
    RateConfig, RateControl, Retry, kept_prefix,
};
use std::collections::BTreeMap;
use std::time::Duration;

/// Pictures' worth of the layer's rate a key picture is aimed at.
const KEY_SHARE: f64 = 8.;
/// Pictures over which the queue's excess (or shortfall) is paid back.
const CATCH_UP_PICTURES: f64 = 10.;
/// The least share of a picture's budget it is aimed at, however full the
/// queue (a zero target would ask for an infinite step).
const MIN_SHARE: f64 = 0.1;
/// Weight of the newest measurement in a model coefficient.
const MODEL_SMOOTHING: f64 = 0.5;
/// Starting coefficients before any picture of the kind has been coded
/// (bits per pixel at step 1): a key near 1 bit per pixel at step 10, an
/// inter picture a twentieth of that. The first coding corrects them.
const INITIAL_KEY_COEFFICIENT: f64 = 10.;
const INITIAL_INTER_COEFFICIENT: f64 = 0.5;
/// A retry aims at this share of the picture's room, so it lands under it.
const RETRY_AIM: f64 = 0.9;
/// A retry must coarsen the step by at least this ratio to be worth it.
const MIN_RETRY_RATIO: f64 = 1.02;

/// A model slot: key picture, spatial layer, temporal layer.
type Slot = (bool, u8, u8);

/// The picture being coded.
#[derive(Clone, Copy, Debug)]
struct Pending {
    slot: Slot,
    pixels: usize,
    range: (f64, f64),
    max_bits: f64,
}

/// See the module doc.
#[derive(Clone, Debug, Default)]
pub struct FixedShare {
    config: Option<RateConfig>,
    /// `bits * step / pixels` per slot, once measured.
    coefficients: BTreeMap<Slot, f64>,
    /// Bits coded and not yet drained by the channel.
    queued: f64,
    /// The step each inter slot was last kept at, for
    /// [`RateConfig::max_step_change`].
    kept_steps: BTreeMap<Slot, f64>,
    /// Inputs dropped in a row.
    dropped_run: u32,
    /// The spatial layers the input in hand codes (`plan_unit`, clamped);
    /// `None` on a single-layer stream.
    unit_layers: Option<u8>,
    pending: Option<Pending>,
}

impl FixedShare {
    /// Bits coded and not yet drained by the channel.
    #[must_use]
    pub fn queued_bits(&self) -> f64 {
        self.queued
    }

    fn config(&self) -> &RateConfig {
        self.config
            .as_ref()
            .expect("the encoder configures rate control before its first input")
    }

    /// The operating point row of `(spatial, temporal)`, if configured.
    fn layer(&self, spatial: u8, temporal: u8) -> Option<&LayerBudget> {
        self.config()
            .layers
            .iter()
            .find(|l| (l.spatial, l.temporal) == (spatial, temporal))
    }

    /// One picture's share of the rate: its temporal layer's own rate over
    /// its own picture rate; the whole stream's per frame without a row.
    fn picture_bits(&self, frame: &FrameParams) -> f64 {
        let config = self.config();
        let stream = config.target_bps as f64 * f64::from(config.frame_rate.den)
            / f64::from(config.frame_rate.num.max(1));
        let Some(layer) = self.layer(frame.spatial, frame.temporal) else {
            return stream;
        };
        // The row below: the next lower temporal id configured (an L1T2
        // pattern of a three-layer stream has rows T0 and T2).
        let below = config
            .layers
            .iter()
            .filter(|l| l.spatial == frame.spatial && l.temporal < frame.temporal)
            .max_by_key(|l| l.temporal);
        let (bps, fps) = below.map_or((0, 0.), |b| (b.cumulative_temporal_bps, b.cumulative_fps));
        let own_bps = layer.cumulative_temporal_bps.saturating_sub(bps) as f64;
        let own_fps = layer.cumulative_fps - fps;
        if own_fps > 0. {
            own_bps / own_fps
        } else {
            stream
        }
    }

    /// The share of the queue's free room picture `frame` may take: on a
    /// spatial stream its spatial layer's rate over that of its layer and
    /// every layer above it the input still codes (`plan_unit`: a layer not
    /// due, or left out, takes none), so a lower layer leaves room for
    /// those above; 1 on a single-layer stream.
    fn room_share(&self, frame: &FrameParams) -> f64 {
        let layers = &self.config().layers;
        // A spatial layer's rate is its highest cumulative temporal row.
        let rate = |spatial: u8| {
            layers
                .iter()
                .filter(|l| l.spatial == spatial)
                .map(|l| l.cumulative_temporal_bps)
                .max()
                .unwrap_or(0) as f64
        };
        let coded = self.unit_layers.unwrap_or(0);
        let above: f64 = layers
            .iter()
            .map(|l| l.spatial)
            .filter(|&s| s > frame.spatial && s < coded)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(rate)
            .sum();
        let own = rate(frame.spatial);
        if own + above > 0. {
            own / (own + above)
        } else {
            1.
        }
    }

    fn coefficient(&self, slot: Slot) -> f64 {
        self.coefficients.get(&slot).copied().unwrap_or(if slot.0 {
            INITIAL_KEY_COEFFICIENT
        } else {
            INITIAL_INTER_COEFFICIENT
        })
    }

    /// The step at which the model codes `bits` in `range`.
    fn step_for(range: (f64, f64), coefficient: f64, pixels: usize, bits: f64) -> f64 {
        (coefficient * pixels as f64 / bits.max(1.)).clamp(range.0, range.1)
    }

    /// Learn from `attempt` of the pending picture.
    fn measure(&mut self, pending: Pending, attempt: Attempt) {
        let measured = attempt.bits as f64 * attempt.effective_step / pending.pixels.max(1) as f64;
        let entry = self.coefficients.entry(pending.slot).or_insert(measured);
        *entry += MODEL_SMOOTHING * (measured - *entry);
    }

    /// Whether the policy drops a droppable picture now.
    fn drops(&self, frame: &FrameParams) -> bool {
        let config = self.config();
        let Some(policy) = config.drop.filter(|_| frame.droppable) else {
            return false;
        };
        let buffer = config.buffer_bits as f64;
        let free = (buffer - self.queued) / buffer.max(1.);
        free < f64::from(policy.below_queue_share) && self.dropped_run < policy.max_consecutive
    }
}

impl RateControl for FixedShare {
    fn configure(&mut self, config: &RateConfig) {
        if self.config.is_none() {
            self.queued = config.initial_queued_bits as f64;
        }
        self.config = Some(config.clone());
    }

    fn plan_unit(&mut self, due: &[LayerDue]) -> u8 {
        let all = u8::try_from(due.len()).unwrap_or(u8::MAX);
        self.unit_layers = Some(kept_prefix(due, all));
        all
    }

    fn advance(&mut self, elapsed: Duration) {
        let config = self.config();
        // Its one bucket holds the rate, so it drains at the target, not at
        // the channel's peak (the encoder always sends the effective peak,
        // twice the target when the caller sets none).
        let drain = config.target_bps as f64 * elapsed.as_secs_f64();
        self.queued = (self.queued - drain).max(0.);
    }

    fn compute(&mut self, frame: &FrameParams<'_>) -> Decision<'_> {
        if self.drops(frame) {
            self.dropped_run += 1;
            self.pending = None;
            return Decision::Drop;
        }
        self.dropped_run = 0;
        let config = self.config();
        let key = frame.kind == FrameKind::Key;
        let picture = self.picture_bits(frame);
        let optimal = config
            .optimal_queued_bits
            .unwrap_or(config.initial_queued_bits) as f64;
        let share = if key { KEY_SHARE } else { 1. };
        let target = (picture * share - (self.queued - optimal) / CATCH_UP_PICTURES)
            .max(picture * MIN_SHARE);
        let cap = config
            .max_frame_bits
            .map_or(u64::MAX, |m| if key { m.key } else { m.inter });
        let room = ((config.buffer_bits as f64 - self.queued) * self.room_share(frame))
            .min(cap as f64)
            .min(frame.hard_room_bits.map_or(f64::MAX, |r| r as f64))
            .max(picture * MIN_SHARE);
        let layer = self.layer(frame.spatial, frame.temporal);
        let pixels = layer
            .or(config.layers.first())
            .map_or(1, LayerBudget::pixels);
        let range = layer
            .and_then(|l| l.step_range)
            .unwrap_or(config.step_range);
        let slot = (key, frame.spatial, frame.temporal);
        let aim = target.min(room);
        let coefficient = self.coefficient(slot);
        let step = Self::step_for(range, coefficient, pixels, aim);
        // The caller's limit on the level's move: each inter slot is its own
        // level here (this controller boosts no picture within a slot).
        let step = match (config.max_step_change, self.kept_steps.get(&slot)) {
            (Some(octaves), Some(&last)) if !key => {
                let ratio = octaves.exp2();
                step.clamp(last / ratio, last * ratio)
                    .clamp(range.0, range.1)
            }
            _ => step,
        };
        self.pending = Some(Pending {
            slot,
            pixels,
            range,
            max_bits: room,
        });
        Decision::Code(CodeDecision {
            max_bits: Some(room),
            target_bits: Some(aim),
            // The model at the step chosen (the range may have clamped it).
            forecast_bits: Some(coefficient * pixels as f64 / step),
            ..CodeDecision::at(step)
        })
    }

    fn feedback(&mut self, event: Feedback<'_>) -> Option<Retry> {
        match event {
            Feedback::Trial(attempt) => {
                let pending = self.pending?;
                self.measure(pending, attempt);
                let step = Self::step_for(
                    pending.range,
                    self.coefficient(pending.slot),
                    pending.pixels,
                    pending.max_bits * RETRY_AIM,
                );
                (step >= attempt.step * MIN_RETRY_RATIO).then_some(Retry {
                    step,
                    forecast_bits: None,
                })
            }
            Feedback::Kept(attempt, stats) => {
                if let Some(pending) = self.pending.take() {
                    self.measure(pending, attempt);
                    if !pending.slot.0 {
                        self.kept_steps.insert(pending.slot, attempt.step);
                    }
                }
                // The queue holds what is sent; the size model (`measure`)
                // learns from the picture's own payload.
                self.queued += (attempt.bits + stats.container_bits) as f64;
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrameRate;
    use crate::rate_control::api::{Complexity, ComplexityValues, KeptStats};

    const SIZE: (usize, usize) = (1280, 720);
    const QUARTER: (usize, usize) = (SIZE.0 / 2, SIZE.1 / 2);
    const PIXELS: usize = SIZE.0 * SIZE.1;

    fn layer(spatial: u8, (width, height): (usize, usize), bps: u64) -> LayerBudget {
        LayerBudget {
            spatial,
            temporal: 0,
            width,
            height,
            cumulative_temporal_bps: bps,
            cumulative_fps: 30.,
            step_range: None,
        }
    }

    fn config(layers: Vec<LayerBudget>) -> RateConfig {
        RateConfig {
            target_bps: 300_000,
            peak_bps: None,
            buffer_bits: 300_000,
            initial_queued_bits: 150_000,
            optimal_queued_bits: None,
            frame_rate: FrameRate { num: 30, den: 1 },
            step_range: (1., 200.),
            max_step_change: None,
            max_frame_bits: None,
            drop: None,
            key_period: None,
            strict_buffer: false,
            requested: None,
            layers,
        }
    }

    fn inter(spatial: u8) -> FrameParams<'static> {
        FrameParams {
            spatial,
            referenced: true,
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

    fn code_step(decision: Decision) -> f64 {
        match decision {
            Decision::Code(CodeDecision { step, .. }) => step,
            Decision::Drop => panic!("drops are off"),
        }
    }

    /// A stream whose pictures cost `c * pixels / step` settles on the step
    /// that meets the per-picture budget.
    #[test]
    fn settles_on_the_budget() {
        let mut rc = FixedShare::default();
        rc.configure(&config(vec![layer(0, SIZE, 300_000)]));
        let truth = 0.3;
        let size = |step: f64| (truth * PIXELS as f64 / step) as u64;
        let mut step = 0.;
        for _ in 0..200 {
            rc.advance(Duration::from_secs(1) / 30);
            step = code_step(rc.compute(&inter(0)));
            rc.feedback(Feedback::Kept(
                Attempt::at(size(step), step),
                KeptStats::default(),
            ));
        }
        let bits = size(step) as f64;
        assert!((bits / 10_000. - 1.).abs() < 0.05, "bits {bits}");
    }

    /// With a caller's `max_step_change`, an inter picture's step moves
    /// from the last kept one by at most that many octaves, however far the
    /// model would go.
    #[test]
    fn the_step_moves_at_most_the_callers_limit() {
        let mut rc = FixedShare::default();
        let mut limited = config(vec![layer(0, SIZE, 300_000)]);
        limited.max_step_change = Some(1.);
        rc.configure(&limited);
        let first = code_step(rc.compute(&inter(0)));
        // A picture a thousand times its prediction: the model jumps.
        let attempt = Attempt::at(1000 * 10_000, first);
        rc.feedback(Feedback::Kept(attempt, KeptStats::default()));
        let next = code_step(rc.compute(&inter(0)));
        assert!(next <= 2. * first + 1e-9, "{first} -> {next}");
        assert!(next > first, "{first} -> {next}");
    }

    /// The reviewer's smallest trace: a held input, then an input of two
    /// spatial pictures whose upper one takes two attempts. Two advances,
    /// two kept packets, and the queue charged with exactly their bits.
    /// A base picture leaves the free room's share of only the layers its
    /// input still codes: none when the enhancement is not due.
    #[test]
    fn the_base_reserves_room_only_for_an_enhancement_the_input_codes() {
        let room_with = |due: usize| {
            let mut rc = FixedShare::default();
            rc.configure(&config(vec![
                layer(0, QUARTER, 100_000),
                layer(1, SIZE, 200_000),
            ]));
            rc.advance(Duration::ZERO);
            let layers: Vec<LayerDue> = (0..due)
                .map(|spatial| LayerDue {
                    spatial: spatial as u8,
                    droppable: false,
                    protected_after: 0,
                })
                .collect();
            rc.plan_unit(&layers);
            match rc.compute(&inter(0)) {
                Decision::Code(CodeDecision {
                    max_bits: Some(room),
                    ..
                }) => room,
                decision => panic!("{decision:?}"),
            }
        };
        let free = 300_000. - 150_000.;
        // S0 alone: the whole free room; with S1 due: S0's third of it.
        assert_eq!(room_with(1), free);
        assert!((room_with(2) - free / 3.).abs() < 1e-6);
    }

    #[test]
    fn a_hold_and_a_retried_spatial_picture_are_charged_once() {
        let mut rc = FixedShare::default();
        rc.configure(&config(vec![
            layer(0, QUARTER, 100_000),
            layer(1, SIZE, 200_000),
        ]));
        let start = rc.queued_bits();
        let interval = Duration::from_secs(1) / 30;
        // The held input: time passes, nothing else.
        rc.advance(interval);
        // The next input: its base picture, kept at once.
        rc.advance(interval);
        let drained = start - rc.queued_bits();
        let base = code_step(rc.compute(&inter(0)));
        rc.feedback(Feedback::Kept(
            Attempt::at(3_000, base),
            KeptStats::default(),
        ));
        // The upper picture: its first attempt overflows its room.
        let Decision::Code(CodeDecision {
            step,
            max_bits: Some(room),
            ..
        }) = rc.compute(&inter(1))
        else {
            panic!("an upper picture is coded with a room");
        };
        let retry = rc.feedback(Feedback::Trial(Attempt::at((room * 2.) as u64, step)));
        let coarser = retry.expect("an attempt at twice the room is retried").step;
        assert!(coarser > step);
        rc.feedback(Feedback::Kept(
            Attempt::at(7_000, coarser),
            KeptStats::default(),
        ));
        let expected = start - drained + 3_000. + 7_000.;
        assert!(
            (rc.queued_bits() - expected).abs() < 1e-6,
            "{} against {expected}",
            rc.queued_bits()
        );
        // Two intervals at the target rate (a `Duration` holds whole nanoseconds).
        assert!(
            (drained - 2. * 300_000. / 30.).abs() < 0.01,
            "drained {drained}"
        );
    }
}
