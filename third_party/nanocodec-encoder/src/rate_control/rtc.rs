//! A codec-neutral one-pass RTC controller. The `WebM` Project's libvpx v1.16.0
//! (BSD-3-Clause), `vp9_ratectrl.c` and `vp9_svc_layercontext.c`, guide the
//! buffer-dependent picture target, distinct size corrections by picture
//! class, and conversion from cumulative layer rates to per-picture budgets.
//! This implementation uses nanocodec's measured activity and sample-step
//! units. It has no native Q-index tables or codec dependencies.
//!
//! Only kept packets debit the channel and their layer's average-rate credit.
//! The two accounts serve different rates when the channel permits bursts.

mod curve;
mod packet_forecast;
pub(super) use packet_forecast::PacketForecast;
mod cycle;
mod group_cost;
use curve::Curve;
mod refinement;
use refinement::Refinement;

use super::api::{
    Attempt, BlockMap, CodeDecision, Decision, Feedback, FrameKind, FrameParams, KEY_LOAN_STATE,
    LayerBudget, Measurements, RateConfig, RateControl, Retry,
};
use crate::still_refine::KeyQuality;
use std::collections::BTreeMap;
use std::time::Duration;

/// Time over which to return from an overshoot to the layer's average rate.
const RECOVERY_SECONDS: f64 = 0.5;
/// Give a refresh picture more bits and debit them to its own layer.
const KEY_PICTURES: f64 = 4.;
/// Bound the change in a picture target due to accumulated layer credit.
const MIN_TARGET_SHARE: f64 = 0.25;
const MAX_TARGET_SHARE: f64 = 1.5;
/// A few missed inputs may fund extra bits, a long hold cannot fund a huge key.
const MAX_INTERVALS: f64 = 4.;
/// Tolerate size variation before spending time on a second coding attempt.
const BURST_RATIO: f64 = 2.;
/// The gross inter-picture size in the CBR stability specification (C4).
pub(super) const MAX_INTER_DRAINS: f64 = 10.;
/// The share of the channel this controller reserves (the default controller
/// dropped its own 1 % aim under the target on 2026-12-09).
const DEBIT_MARGIN: f64 = 0.01;
/// Default key repayment horizon in the shared encoder.
const KEY_REPAY_SECONDS: f64 = 5.;
/// A retry should leave some room for a discrete quantizer and fixed syntax.
const RETRY_AIM: f64 = 0.9;
/// At least one typical native QP step, even for a small overshoot.
const MIN_RETRY_RATIO: f64 = 1.15;
/// Bound one sample's influence on an already trained size estimate.
const MAX_SAMPLE_RATIO: f64 = 4.;

#[derive(Clone, Copy, Debug)]
enum Class {
    Key,
    Inter,
    CutInter,
}

impl Class {
    fn of(frame: &FrameParams) -> Self {
        match (frame.kind, frame.scene_change) {
            (FrameKind::Key, _) => Self::Key,
            (FrameKind::Inter, true) => Self::CutInter,
            (FrameKind::Inter, false) => Self::Inter,
        }
    }

    // A seed for bits * step per luma pixel. A floor covers smooth pictures
    // and headers. Variance has squared sample units; both SADs are already
    // amplitudes. The first kept packet calibrates the codec's scale.
    fn work_per_pixel(self, frame: &FrameParams) -> f64 {
        const KEY_SCALE: f64 = 0.5;
        const INTER_SCALE: f64 = 0.125;
        const UNKNOWN_SAD: f32 = 8.;
        let evidence = frame.complexity;
        match self {
            Self::Key => KEY_SCALE * (1. + f64::from(evidence.intra_variance()).max(0.).sqrt()),
            Self::Inter | Self::CutInter => {
                let sad = evidence
                    .zero_motion_sad()
                    .or_else(|| evidence.source_change_sad());
                INTER_SCALE * (1. + f64::from(sad.unwrap_or(UNKNOWN_SAD)).max(0.))
            }
        }
    }
}

/// One exclusive temporal layer in one spatial stream.
#[derive(Clone, Debug)]
struct Layer {
    cycle: cycle::Cycle,
    row: LayerBudget,
    bps: f64,
    fps: f64,
    nominal_bits: f64,
    /// Bits earned by elapsed capture time, less bits kept.
    credit: f64,
    /// Credit actually added since the last plan, at the rates then in force.
    interval_credit: f64,
    /// Integrated overspend, as in the default controller’s budget debit.
    debit: f64,
    key_loan: f64,
    key_repay_bps: f64,
    /// Instalments due since this layer last planned a picture, in bits.
    key_payment: f64,
    /// Time since this layer last had a picture, including held inputs.
    elapsed: Option<f64>,
    /// Calibrated rate versus actual step, separated by picture class.
    correction: [Option<Curve>; 3],
    /// A kept key establishes the starting step for unseen inter layers.
    key_anchor: Option<Attempt>,
    quality: KeyQuality,
    /// Kept inter base step used for an explicit caller limit on level changes.
    last_inter_step: Option<f64>,
    last_inter_work: Option<f64>,
    /// Last inter picture needed pruning above the native quantizer ceiling.
    inter_in_headroom: bool,
    repeat_bits: Option<u64>,
    /// This spatial stream's share of the room left for it and higher streams.
    room_share: f64,
}

impl Layer {
    fn new(row: LayerBudget, config: &RateConfig, room_share: f64, old: Option<&Self>) -> Self {
        let lower = config
            .layers
            .iter()
            .filter(|l| l.spatial == row.spatial && l.temporal < row.temporal)
            .max_by_key(|l| l.temporal);
        let (lower_bps, lower_fps) =
            lower.map_or((0, 0.), |l| (l.cumulative_temporal_bps, l.cumulative_fps));
        let bps = row.cumulative_temporal_bps.saturating_sub(lower_bps) as f64;
        let fps = row.cumulative_fps - lower_fps;
        let nominal_bits = if fps > 0. { bps / fps } else { 0. };
        let mut layer = Self {
            cycle: cycle::Cycle::default(),
            row,
            bps,
            fps,
            nominal_bits,
            credit: nominal_bits,
            interval_credit: nominal_bits,
            debit: 0.,
            key_loan: 0.,
            key_repay_bps: 0.,
            key_payment: 0.,
            elapsed: None,
            correction: [None; 3],
            key_anchor: None,
            quality: KeyQuality::default(),
            last_inter_step: None,
            last_inter_work: None,
            inter_in_headroom: false,
            repeat_bits: None,
            room_share,
        };
        if let Some(old) = old {
            layer.cycle = old.cycle.clone();
            layer.elapsed = old.elapsed;
            layer.credit = old.credit;
            layer.interval_credit = old.interval_credit;
            layer.carry_credit(old.nominal_bits);
            layer.debit = old.debit.min(layer.credit_limit());
            layer.key_loan = old.key_loan;
            layer.key_repay_bps = old.key_repay_bps;
            layer.key_payment = old.key_payment;
            layer.correction = old.correction;
            layer.key_anchor = old.key_anchor;
            layer.quality = old.quality;
            layer.last_inter_step = old.last_inter_step;
            layer.last_inter_work = old.last_inter_work;
            layer.inter_in_headroom = old.inter_in_headroom;
            layer.repeat_bits = old.repeat_bits;
        }
        layer
    }

    fn step_range(&self, limits: (f64, f64)) -> (f64, f64) {
        let (low, high) = self.row.step_range.unwrap_or(limits);
        (
            low.clamp(limits.0, limits.1),
            high.clamp(limits.0, limits.1),
        )
    }

    // Limit the normal inter level. An enforced retry or zero-room picture
    // still has access to the ceiling.
    fn limit_step(&self, step: f64, range: (f64, f64), inter: bool, limit: Option<f64>) -> f64 {
        match (limit, self.last_inter_step) {
            (Some(octaves), Some(last)) if inter => {
                let ratio = octaves.exp2();
                step.clamp(last / ratio, last * ratio)
                    .clamp(range.0, range.1)
            }
            _ => step,
        }
    }

    fn picture_target(
        &self,
        config: &RateConfig,
        queued: f64,
        free: f64,
        budget: f64,
        key: bool,
        first_key: bool,
    ) -> f64 {
        let optimal = config.optimal_queued_bits.unwrap_or(config.buffer_bits / 2) as f64;
        // An empty peak-rate queue is not permission to exceed the average.
        let pressure =
            (queued - optimal).max(0.) / (config.target_bps as f64 * RECOVERY_SECONDS).max(1.);
        // libvpx one-pass CBR spends half the starting buffer credit on the
        // first key. Reserve room for the other spatial layers as usual.
        if first_key {
            free * self.room_share / 2.
        } else {
            budget * (1. - pressure).max(MIN_TARGET_SHARE) * if key { KEY_PICTURES } else { 1. }
        }
    }

    /// A periodic key replaces the base reference. Stable regions can keep
    /// its precision by spending on the key instead of the next residuals.
    fn periodic_key_target(
        &self,
        frame: &FrameParams,
        curve: Option<Curve>,
        work: f64,
        free: f64,
        target: f64,
    ) -> f64 {
        if frame.key_cause == Some(super::api::KeyCause::Periodic)
            && let (Some(model), Some(base)) = (curve, self.last_inter_step)
        {
            let reuse = f64::from(frame.complexity.low_motion_share().unwrap_or(0.)).clamp(0., 1.);
            let wanted = model.predict(work, base).min(free * self.room_share / 2.);
            let normal = target + reuse * (wanted - target).max(0.);
            // A periodic key replaces the reference for the entire chain. Price
            // it at the underlying inter level even when the camera moves.
            // The encoder still imposes both the actual receiver room and cap.
            let normal = self.cycle.inter_level().map_or(normal, |level| {
                normal.max(model.predict(work, level).min(free * self.room_share))
            });
            if let (Some(anchor), Some(gain)) = (self.key_anchor, self.quality.inter_gain_db()) {
                // Reconstruct the independently coded replacement at the measured
                // quality of the retained inter chain. Charge its actual size below.
                let matched = anchor.step * (-gain / super::DB_PER_STEP_OCTAVE).exp2();
                let priced = model.predict(work, matched).min(free * self.room_share);
                return normal.max(priced);
            }
            return normal;
        }
        target
    }

    fn inter_bits_at(&self, step: f64) -> Option<f64> {
        Some(self.correction[Class::Inter as usize]?.predict(self.last_inter_work?, step))
    }

    fn set_picture_allocation(&mut self, budget: f64) {
        let old_budget = self.nominal_bits;
        self.nominal_bits = budget;
        self.bps = self.fps * budget;
        self.carry_credit(old_budget);
    }

    fn carry_credit(&mut self, old_budget: f64) {
        // Only the unused initial allowance changes with the picture price.
        // Past earnings retain their value up to the new savings limit.
        if self.elapsed.is_none() {
            let change = self.nominal_bits - old_budget;
            self.credit += change;
            self.interval_credit += change;
        }
        let forfeited = (self.credit - self.credit_limit()).max(0.);
        self.credit -= forfeited;
        self.interval_credit = (self.interval_credit - forfeited).max(0.);
    }

    fn credit_limit(&self) -> f64 {
        (self.bps * RECOVERY_SECONDS).max(self.nominal_bits)
    }

    fn advance(&mut self, seconds: f64, debit_horizon: f64) {
        // Proportional repayment alone holds a persistent debt whenever
        // actual packets systematically exceed their plans. Integrate the
        // post-picture balance over the same recovery horizon.
        self.debit = (self.debit - (self.credit + self.key_loan) * seconds / debit_horizon)
            .clamp(0., self.credit_limit());
        let payment = self.key_loan.min(seconds * self.key_repay_bps);
        self.key_loan -= payment;
        self.key_payment += payment;
        let earned = (seconds * self.bps * (1. - DEBIT_MARGIN))
            .min((self.credit_limit() - self.credit).max(0.));
        self.credit += earned;
        self.interval_credit += earned;
        if let Some(elapsed) = &mut self.elapsed {
            *elapsed += seconds;
        }
    }

    fn interval_bits(&self) -> f64 {
        self.elapsed.map_or(self.nominal_bits, |s| {
            (s * self.bps).clamp(
                self.nominal_bits * MIN_TARGET_SHARE,
                self.nominal_bits * MAX_INTERVALS,
            )
        })
    }

    fn period_target(&self, share: f64) -> f64 {
        let target = self.target();
        if share < 1. {
            target.min(self.interval_bits() * share)
        } else {
            target
        }
    }

    fn target(&self) -> f64 {
        let interval_bits = self.interval_bits();
        let pictures = (self.fps * RECOVERY_SECONDS).max(1.);
        let scheduled = interval_bits * (1. - DEBIT_MARGIN) - self.key_payment;
        (scheduled + (self.credit + self.key_loan - scheduled - self.debit) / pictures).clamp(
            interval_bits * MIN_TARGET_SHARE,
            interval_bits * MAX_TARGET_SHARE,
        )
    }
}

#[derive(Clone, Copy, Debug)]
struct Pending {
    layer: usize,
    class: Class,
    observation: Option<cycle::Observation>,
    work: f64,
    room: u64,
    coarsest: f64,
    period_limited: bool,
    step_before_period_cap: Option<f64>,
    target: f64,
    first_retry_target: f64,
    repeat: bool,
    first_trial: Option<Attempt>,
}

/// A low-delay CBR controller with per-layer budgets and content-adaptive
/// size prediction. Construct it directly or with [`super::api::ControllerKind::Rtc`].
#[derive(Clone, Debug, Default)]
pub struct RtcRateControl {
    use_cycle: bool,
    group_cost: group_cost::GroupCost,
    config: Option<RateConfig>,
    layers: Vec<Layer>,
    /// Latest usable upper-layer size observation in this GOP, retained across flat stretches.
    upper_samples: BTreeMap<(u8, u8), (usize, Attempt)>,
    queued: f64,
    // Signed bits spent above the average-rate line; the peak queue can
    // already be empty while this period still owes bits.
    period_debt: f64,
    elapsed_seconds: f64,
    period_seconds: Option<f64>,
    ledger: crate::period_ledger::PeriodLedger,
    prior_dropped_inputs: u32,
    dropped_this_input: bool,
    pending: Option<Pending>,
    /// Source-stability and kept-refresh history per spatial anchor chain.
    refinement: BTreeMap<u8, Refinement>,
    /// The planned picture's refinement offsets in the interface's QP
    /// units (each `f32` octave widened exactly, then times six, as the
    /// encoder converted the octaves this controller once lent), and their
    /// non-zero cells.
    map: Vec<f64>,
    map_cells: Vec<usize>,
}

impl RtcRateControl {
    pub(super) fn cycle_level() -> Self {
        Self {
            use_cycle: true,
            ..Self::default()
        }
    }

    /// The remaining average-rate allowance, shared by this input's spatial pictures.
    fn period_allowance(&mut self, frame: &FrameParams) -> (f64, f64) {
        let config = self.config.as_ref().expect("configure before compute");
        let key = frame.kind == FrameKind::Key;
        let fps = f64::from(config.frame_rate.num) / f64::from(config.frame_rate.den);
        if key && frame.spatial == 0 {
            self.period_seconds = frame
                .frames_to_next_key
                .filter(|&n| n > 0)
                .map(|n| f64::from(n) / fps);
        }
        let period = self.period_seconds.unwrap_or(KEY_REPAY_SECONDS);
        self.ledger
            .set_loan_spans_period(period <= KEY_REPAY_SECONDS);
        self.ledger.plan(
            self.elapsed_seconds,
            period,
            fps,
            frame.frames_to_next_key.map(u64::from),
        );
        let uniform = config.target_bps as f64 / fps;
        if key {
            return (f64::INFINITY, 1.);
        }
        let room = self.ledger.room_with_key_limit(
            uniform,
            self.period_debt,
            (
                frame
                    .hard_room_bits
                    .map_or(f64::INFINITY, |bits| bits as f64),
                f64::from(frame.complexity.low_motion_share().unwrap_or(0.)),
            ),
            config
                .max_frame_bits
                .map_or(config.buffer_bits, |cap| cap.key.min(config.buffer_bits))
                as f64,
        );
        (
            room,
            self.ledger.affordable_share(uniform, self.period_debt),
        )
    }

    // Divide the next dyadic group using observed picture costs at its reference
    // quality offsets, preserving the configured total bits per group.
    fn price_temporal_group(&mut self, frame: &FrameParams) {
        if frame.kind != FrameKind::Inter || frame.temporal != 0 || frame.repeat {
            return;
        }
        if let [base, middle, top] = self.layers.as_mut_slice() {
            if base.row.spatial != middle.row.spatial
                || base.row.spatial != top.row.spatial
                || (base.row.temporal, middle.row.temporal, top.row.temporal) != (0, 1, 2)
                || base.fps <= 0.
                || (base.fps - middle.fps).abs() > f64::EPSILON * middle.fps
                || (2. * base.fps - top.fps).abs() > f64::EPSILON * top.fps
            {
                return;
            }
            let Some(step) = base.last_inter_step else {
                return;
            };
            // Price one T0, one T1 and two disposable T2s at the
            // configured hierarchy's usual +6/+9 QP offsets. The group
            // still spends the same total; a skipped leaf costs little.
            let (Some(b), Some(m), Some(t)) = (
                base.inter_bits_at(step),
                middle.inter_bits_at(2. * step),
                top.inter_bits_at(2. * std::f64::consts::SQRT_2 * step),
            ) else {
                return;
            };
            let group = top.row.cumulative_temporal_bps as f64 / base.fps;
            let scale = group / (b + m + 2. * t).max(1.);
            // Only transfer savings from enhancements to the base chain.
            // A ceiling-limited residual can bias a size estimate far
            // upward; it cannot justify starving the reference it uses.
            let middle_limit = middle
                .row
                .cumulative_temporal_bps
                .saturating_sub(base.row.cumulative_temporal_bps)
                as f64
                / middle.fps;
            let top_limit =
                top.row
                    .cumulative_temporal_bps
                    .saturating_sub(middle.row.cumulative_temporal_bps) as f64
                    / top.fps;
            // Enhancement savings pay for the reference only in regions
            // shared with it. Retain the ordinary layer budgets when there
            // is no measured reuse: a fine base in motion causes flicker.
            let evidence = &frame.complexity;
            let static_share = evidence.low_motion_share().unwrap_or(0.);
            // Moving detail can also reuse its reference. Measure the fraction of
            // zero-vector prediction error removed by motion compensation.
            let motion_gain = match (evidence.mc_sad(), evidence.zero_motion_sad()) {
                (Some(mc), Some(zero)) if zero > 0. => 1. - mc / zero,
                _ => 0.,
            };
            let reuse = f64::from(static_share.max(motion_gain).clamp(0., 1.));
            let middle_bits = middle_limit - reuse * (middle_limit - scale * m).max(0.);
            let top_bits = top_limit - reuse * (top_limit - scale * t).max(0.);
            // The prior group's kept costs provide an independent estimate of
            // enhancement demand, including both disposable pictures. Give
            // that estimate equal weight once the entire group was observed.
            let (middle_bits, top_bits) = if let Some(shares) = self.group_cost.shares() {
                (
                    f64::midpoint(middle_bits, group * shares[1]),
                    f64::midpoint(top_bits, group * shares[2] / 2.),
                )
            } else {
                (middle_bits, top_bits)
            };
            base.set_picture_allocation(group - middle_bits - 2. * top_bits);
            middle.set_picture_allocation(middle_bits);
            top.set_picture_allocation(top_bits);
            return;
        }
        let [base, leaf] = self.layers.as_mut_slice() else {
            return;
        };
        // A shallow pair uses the stream's top temporal ID, including T2 in a three-ID stream.
        if base.row.spatial != leaf.row.spatial
            || base.row.temporal != 0
            || leaf.row.temporal == 0
            || (base.fps - leaf.fps).abs() > f64::EPSILON * leaf.fps
            || base.fps <= 0.
        {
            return;
        }
        let Some(step) = base.last_inter_step else {
            return;
        };
        let (Some(b), Some(l)) = (base.inter_bits_at(step), leaf.inter_bits_at(2. * step)) else {
            return;
        };
        let pair = leaf.row.cumulative_temporal_bps as f64 / base.fps;
        let base_limit = base.row.cumulative_temporal_bps as f64 / base.fps;
        let base_bits = (pair * b / (b + l).max(1.)).max(pair * 0.5).min(base_limit);
        base.set_picture_allocation(base_bits);
        leaf.set_picture_allocation(pair - base_bits);
    }

    fn key_anchor(&self, spatial: u8) -> Option<Attempt> {
        self.layers
            .iter()
            .filter(|l| l.row.spatial == spatial)
            .find_map(|l| l.key_anchor)
    }
}

/// A soft picture target can be exceeded. Retry only at the actual channel,
/// caller, or gross picture-size limit.
fn packet_room(
    config: &RateConfig,
    key: bool,
    target: f64,
    free: f64,
    room_share: f64,
    caller_room: Option<u64>,
) -> u64 {
    let cap = config
        .max_frame_bits
        .map_or(u64::MAX, |cap| if key { cap.key } else { cap.inter });
    let hard_room = ((free * room_share) as u64)
        .min(cap)
        .min(caller_room.unwrap_or(u64::MAX));
    let gross_limit = if key {
        (target * BURST_RATIO).ceil() as u64
    } else {
        (MAX_INTER_DRAINS * config.target_bps as f64 * f64::from(config.frame_rate.den)
            / f64::from(config.frame_rate.num)) as u64
    };
    hard_room.min(gross_limit)
}

impl RateControl for RtcRateControl {
    fn measurements(&self) -> Measurements {
        Measurements {
            kept_leaves: false,
            refreshed_cells: true,
            leaf_survival: false,
            coded_shares: false,
        }
    }

    fn debug_state(&self) -> Vec<(&'static str, f64)> {
        // Each layer repays its own loan. The scorer accounts for the whole stream.
        vec![(
            KEY_LOAN_STATE,
            self.layers.iter().map(|layer| layer.key_loan).sum(),
        )]
    }

    fn returns_block_maps(&self) -> bool {
        true
    }

    fn configure(&mut self, config: &RateConfig) {
        self.group_cost = group_cost::GroupCost::default();
        if self.config.is_none() {
            self.queued = config.initial_queued_bits as f64;
        }
        // Reserve the higher spatial streams' share of scarce room. The
        // greatest cumulative temporal rate is a spatial stream's total.
        let mut spatial_rates = BTreeMap::<u8, u64>::new();
        for row in &config.layers {
            let total = spatial_rates.entry(row.spatial).or_default();
            *total = (*total).max(row.cumulative_temporal_bps);
        }
        let mut remaining = 0.;
        let shares: BTreeMap<_, _> = spatial_rates
            .into_iter()
            .rev()
            .map(|(id, rate)| {
                let rate = rate as f64;
                remaining += rate;
                (id, if remaining > 0. { rate / remaining } else { 1. })
            })
            .collect();
        self.layers = config
            .layers
            .iter()
            .map(|&row| {
                let old = self
                    .layers
                    .iter()
                    .find(|l| (l.row.spatial, l.row.temporal) == (row.spatial, row.temporal));
                Layer::new(row, config, shares[&row.spatial], old)
            })
            .collect();
        self.refinement
            .retain(|spatial, _| shares.contains_key(spatial));
        self.config = Some(config.clone());
    }

    fn advance(&mut self, elapsed: Duration) {
        let config = self.config.as_ref().expect("configure before advance");
        let seconds = elapsed.as_secs_f64();
        self.elapsed_seconds += seconds;
        self.period_debt -= config.target_bps as f64 * seconds;
        let drain = config.peak_bps.unwrap_or(config.target_bps) as f64 * seconds;
        self.queued = (self.queued - drain).max(0.);
        for layer in &mut self.layers {
            layer.advance(
                seconds,
                if self.use_cycle {
                    KEY_REPAY_SECONDS
                } else {
                    RECOVERY_SECONDS
                },
            );
        }
        self.prior_dropped_inputs = if self.dropped_this_input {
            self.prior_dropped_inputs.saturating_add(1)
        } else {
            0
        };
        self.dropped_this_input = false;
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one ordered picture plan over mutually dependent rate and layer state"
    )]
    fn compute(&mut self, frame: &FrameParams) -> Decision<'_> {
        self.price_temporal_group(frame);
        let (period_room, period_share) = self.period_allowance(frame);
        let config = self.config.as_ref().expect("configure before compute");
        let free = (config.buffer_bits as f64 - self.queued).max(0.);
        let index = self
            .layers
            .iter()
            .position(|l| (l.row.spatial, l.row.temporal) == (frame.spatial, frame.temporal))
            .expect("a configured layer for every picture");
        let key = frame.kind == FrameKind::Key;
        let key_anchor = self.key_anchor(frame.spatial);
        let first_key = key && key_anchor.is_none();
        let layer = &mut self.layers[index];
        let cycle_inter = self.use_cycle && !key;
        let budget = if cycle_inter {
            let interval = layer.interval_bits();
            let scheduled = (interval * (1. - DEBIT_MARGIN) - layer.key_payment).max(1.);
            // Correct only the balance carried into the interval. Its earnings
            // and key instalment are already in this picture's schedule.
            let excess = layer.interval_credit - layer.key_payment - layer.credit - layer.key_loan
                + layer.debit;
            let capacity = config.buffer_bits as f64 * layer.bps / config.target_bps as f64;
            let adjusted = super::budget::debt_adjusted(scheduled, excess, capacity.max(1.));
            if period_share < 1. {
                adjusted.min(interval * period_share)
            } else {
                adjusted
            }
        } else {
            layer.period_target(period_share)
        };
        layer.key_payment = 0.;
        layer.interval_credit = 0.;
        layer.elapsed = Some(0.);
        if frame.droppable
            && frame.kind == FrameKind::Inter
            && config.drop.is_some_and(|policy| {
                free < config.buffer_bits as f64 * f64::from(policy.below_queue_share)
                    && self.prior_dropped_inputs < policy.max_consecutive
            })
        {
            self.dropped_this_input = true;
            return Decision::Drop;
        }
        let class = Class::of(frame);
        let work = class.work_per_pixel(frame) * layer.row.pixels().max(1) as f64;
        let curve = layer.correction[class as usize].or_else(|| {
            if key {
                None
            } else {
                key_anchor.map(|anchor| {
                    let curve = Curve::inter_from_key(anchor, work);
                    if self.use_cycle
                        && matches!(class, Class::Inter)
                        && let Some(&(pixels, sample)) =
                            self.upper_samples.get(&(frame.spatial, frame.temporal))
                        && pixels == layer.row.pixels()
                    {
                        return curve.with_previous_inter(sample, work);
                    }
                    curve
                })
            }
        });
        let target = if cycle_inter {
            budget
        } else {
            layer.picture_target(config, self.queued, free, budget, key, first_key)
        };
        let target = layer.periodic_key_target(frame, curve, work, free, target);
        let room = packet_room(
            config,
            key,
            target,
            free,
            layer.room_share,
            frame.hard_room_bits,
        );
        // A peak-rate queue can drain twice as fast as the average-rate
        // debt. Without a strict channel, limit inter borrowing to the
        // operating queue depth, leaving at least a normal picture while
        // the opening key is being repaid.
        let room = if !key
            && frame.hard_room_bits.is_none()
            && config.peak_bps.is_some_and(|peak| peak > config.target_bps)
        {
            let operating = config.optimal_queued_bits.unwrap_or(config.buffer_bits / 2);
            let available =
                ((operating as f64 - self.period_debt) * layer.room_share).max(layer.nominal_bits);
            room.min(available as u64)
        } else {
            room
        };
        let period_cap = (period_room * layer.room_share) as u64;
        let period_limited = period_cap < room;
        let room = room.min(period_cap);
        let range = layer.step_range(config.step_range);
        let step = if room == 0 {
            range.1
        } else {
            let aim = target.min(room as f64).max(1.);
            curve
                .map_or_else(|| work / aim, |c| c.step_for(work, aim))
                .clamp(range.0, range.1)
        };
        let (step, observation) = if self.use_cycle && !key && !frame.repeat && room > 0 {
            let layered = config
                .layers
                .iter()
                .any(|r| r.spatial == frame.spatial && r.temporal > 0);
            let slew = config.max_step_change.unwrap_or(2. / 6.).exp2();
            let (s, sample) = layer.cycle.plan(
                frame,
                layered,
                work,
                target.min(room as f64).max(1.),
                step,
                slew,
            );
            (s.clamp(range.0, range.1), Some(sample))
        } else {
            (
                layer.limit_step(step, range, !key && room > 0, config.max_step_change),
                None,
            )
        };
        // The cadence solver prices the whole cycle. Its level can leave this
        // individual picture outside the known packet allowance. Use the
        // picture's own forecast to fit its first coding when that happens.
        let cycle_step = step;
        let step = if observation.is_some()
            && let Some(model) = curve
            && model.predict(work, step) > room as f64
        {
            model.step_for(work, room as f64).clamp(step, range.1)
        } else {
            step
        };
        let step_before_period_cap = (period_limited && step > cycle_step).then_some(cycle_step);
        let mut target = target.min(room as f64);
        let mut forecast = curve.map_or_else(|| work / step, |c| c.predict(work, step));
        let mut offsets = None;
        if key || frame.scene_change {
            self.refinement.remove(&frame.spatial);
        } else if !frame.repeat
            && !layer.inter_in_headroom
            && frame.referenced
            && frame.temporal == 0
            && frame.reference_step.is_some()
            && let Some(blocks) = frame.blocks
        {
            let refine = self.refinement.entry(frame.spatial).or_default();
            let ceiling = (layer.credit + layer.credit_limit()).min(room as f64);
            // At most two extra pictures' worth, repaid by this layer. Keep
            // the normal picture step for moving cells in mixed-motion scenes.
            let ordinary = forecast.max(target).max(1.);
            let allowance = refinement::Allowance {
                earned: (layer.credit / ordinary - 1.).clamp(0., 2.),
                total: (ceiling / ordinary - 1.).clamp(0., 2.),
            };
            let elasticity = curve.map_or(1., |c| c.slope);
            let extra = refine.plan(
                blocks,
                step,
                range.0,
                allowance,
                elasticity,
                frame.frames_to_next_key,
            );
            if extra > 0. {
                target *= 1. + extra;
                forecast *= 1. + extra;
                BlockMap::fill_from_octaves(
                    refine.offsets.iter().map(|&o| f64::from(o)),
                    &mut self.map,
                    &mut self.map_cells,
                );
                offsets = Some(BlockMap {
                    qp_offsets: &self.map,
                    cells: Some(&self.map_cells),
                    squares: false,
                });
            }
        }
        self.pending = Some(Pending {
            layer: index,
            class,
            observation,
            work,
            room,
            coarsest: range.1,
            period_limited,
            step_before_period_cap,
            target,
            // The cycle's average budget does not include the base boost.
            // Preserve its priced share on the first retry, within the same
            // packet and period caps; a second miss returns to the allocation.
            first_retry_target: if observation.is_some_and(cycle::Observation::is_boosted) {
                target.max(forecast)
            } else {
                target
            },
            repeat: frame.repeat,
            first_trial: None,
        });
        Decision::Code(CodeDecision {
            // Whole bits, as this controller has always given them.
            max_bits: Some(room as f64),
            target_bits: Some((target.min(room as f64).round() as u64) as f64),
            block_offsets: offsets,
            // The quality model reads every kept picture's MSE.
            picture_mse: true,
            forecast_bits: Some(if frame.repeat {
                layer.repeat_bits.unwrap_or(forecast.round() as u64)
            } else {
                forecast.round() as u64
            } as f64),
            ..CodeDecision::at(step)
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "trial and kept transitions share one immutable pending plan"
    )]
    fn feedback(&mut self, event: Feedback) -> Option<Retry> {
        let p = self.pending?;
        // Above the native ceiling the encoder keeps the signalled step and
        // increases mode-decision lambda. Learn and invert in the same
        // planning coordinates as compute(), including an encoder-forced retry.
        let rate_sample = |a: Attempt| {
            let ratio = a.lambda_scale.sqrt();
            Attempt {
                step: a.step * ratio,
                effective_step: a.effective_step * ratio,
                ..a
            }
        };
        match event {
            Feedback::Trial(a) => {
                let a = rate_sample(a);
                if a.bits <= p.room || a.step >= p.coarsest {
                    return None;
                }
                let prior = self.layers[p.layer].correction[p.class as usize]
                    .map_or(Curve::prior_slope(p.class), |c| c.slope);
                let slope = Curve::slope_from_pair(p.class, p.target, prior, p.first_trial, a);
                self.pending.as_mut()?.first_trial.get_or_insert(a);
                // Once a hard limit is exceeded, aim for the allocation this
                // picture was priced at. Retrying at the limit can spend
                // every remaining coding just outside it after a rate rise.
                let allocation = if p.first_trial.is_none() {
                    p.first_retry_target
                } else {
                    p.target
                };
                let aim = allocation.min(p.room as f64 * RETRY_AIM).max(1.);
                let ratio = a.bits as f64 / aim;
                Some(Retry {
                    step: (a.step * ratio.powf(slope.recip()).max(MIN_RETRY_RATIO)).min(p.coarsest),
                    forecast_bits: None,
                })
            }
            Feedback::Kept(a, stats) => {
                if self.use_cycle
                    && self.layers.len() == 3
                    && matches!(p.class, Class::Inter)
                    && !p.repeat
                    && a.lambda_scale <= 1.
                {
                    self.group_cost
                        .record(self.layers[p.layer].row.temporal, a.bits, a.step);
                } else {
                    self.group_cost = group_cost::GroupCost::default();
                }
                let in_headroom = a.lambda_scale > 1.;
                let a = rate_sample(a);
                self.pending = None;
                let queue_was_empty = self.queued == 0.;
                // The channel carries the container's bits too (a VP9
                // spatial unit's superframe index); the size models below
                // keep the picture's own payload.
                let sent = (a.bits + stats.container_bits) as f64;
                self.queued += sent;
                self.period_debt += sent;
                if matches!(p.class, Class::Key) && self.layers[p.layer].row.spatial == 0 {
                    self.ledger.observe_key(a.bits as f64);
                    for active in &mut self.layers {
                        active.cycle.start_period();
                    }
                }
                let layer = &mut self.layers[p.layer];
                let id = (layer.row.spatial, layer.row.temporal);
                if matches!(p.class, Class::Key | Class::CutInter) {
                    self.upper_samples
                        .retain(|&(spatial, _), _| spatial != id.0);
                } else if self.use_cycle
                    && id.1 > 0
                    && !p.repeat
                    && let Some(sample) =
                        Curve::residual_sample(p.class, p.target, p.first_trial, a)
                {
                    self.upper_samples.insert(id, (layer.row.pixels(), sample));
                }
                // Charge every bit actually kept, including a key larger
                // than its target. Debt survives reconfiguration and drains
                // at this layer's rate. Only positive savings are capped.
                layer.credit -= a.bits as f64;
                if let Some(sample) = p.observation {
                    if Curve::censored(p.class, a.bits, p.target) {
                        layer
                            .cycle
                            .censored(sample, a, queue_was_empty && in_headroom);
                    } else {
                        let before_cap = p.step_before_period_cap.or_else(|| {
                            p.first_trial
                                .filter(|_| p.period_limited)
                                .map(|trial| trial.step)
                        });
                        layer.cycle.kept(sample, a, before_cap);
                    }
                }
                if p.repeat {
                    layer.repeat_bits = Some(a.bits);
                    return None;
                }
                if let Some(refine) = self.refinement.get_mut(&layer.row.spatial) {
                    refine.kept(stats.refreshed_cells);
                }
                if let Some(mse) = stats.luma_mse {
                    layer.quality.observe(matches!(p.class, Class::Key), mse);
                }
                if matches!(p.class, Class::Key) {
                    // Ordinary budget correction acts on overspend beyond the
                    // scheduled loan, so early inters do not repay it twice.
                    if layer.key_anchor.is_none() {
                        layer.key_loan = if self.use_cycle {
                            (p.target - layer.nominal_bits).max(0.)
                        } else {
                            (-layer.credit).max(0.)
                        };
                    } else if p.target > 0. {
                        // A reference key is repaid over the following period,
                        // including any unpaid prior key when keys come early.
                        let extra = (a.bits as f64 - layer.nominal_bits).max(0.);
                        layer.key_loan = (layer.key_loan + extra).min((-layer.credit).max(0.));
                    }
                    // The ledger expects even the opening loan to mature by the
                    // next scheduled key, or at the usual horizon if sooner.
                    if layer.key_anchor.is_none() || p.target > 0. {
                        let horizon = self
                            .period_seconds
                            .unwrap_or(KEY_REPAY_SECONDS)
                            .min(KEY_REPAY_SECONDS);
                        layer.key_repay_bps = layer.key_loan / horizon;
                    }
                    layer.key_anchor = Some(a);
                } else {
                    layer.last_inter_step = Some(a.step);
                    layer.last_inter_work = Some(p.work);
                    layer.inter_in_headroom = in_headroom;
                }
                let slot = &mut layer.correction[p.class as usize];
                // A zero-budget key at forced pruning headroom can be all
                // headers and no ordinary residuals. Preserve an established
                // key curve across that censored coding. Its packet still
                // debits the channel and its actual reference remains valid.
                if !(matches!(p.class, Class::Key) && p.target == 0. && slot.is_some()) {
                    *slot = Some(Curve::observe(
                        *slot,
                        p.class,
                        p.target,
                        p.work,
                        p.first_trial,
                        a,
                    ));
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests;
