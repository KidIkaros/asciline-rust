//! Loss-aware CBR rate control (`rate.loss_aware`, default off): frame-size
//! caps that keep whole frames likely to arrive over a lossy packet link.
//!
//! It sits inside [`crate::rate_control::LevelEngine`] as one more bound on
//! the frame budget and the strict re-code room; it is shared engine logic
//! that sees only frame indices, sizes and receiver feedback, never codec
//! syntax.
//!
//! Under packet loss, large key frames (often 20–70 RTP packets at 600–1000
//! kbps) seldom arrive intact: for independent packet loss `p`, an `N`-packet
//! frame arrives with probability `(1 - p)^N`. A lost key brings repeated key
//! requests (key-frame storms), long startup and freeze stalls, and bitrate
//! overruns. When enabled, [`LossRateControl`]:
//!
//! 1. Estimates the per-packet loss rate from deduplicated
//!    `Encoder::acknowledge` / `Encoder::report_loss` feedback, taking the
//!    larger of that and any explicit transport hint
//!    (`Encoder::set_packet_loss_rate` or `rate.loss_rate`).
//! 2. Caps key frames so that they arrive whole with probability
//!    `rate.loss_key_prob` (`N_key = ln(P_key) / ln(1 - p)` packets) and
//!    inter / recovery frames at `rate.loss_inter_prob`.
//! 3. Backs off key-frame size on consecutive lost (unacknowledged) keys, so a
//!    storm ends before the estimator has converged.
//! 4. Reinvests most of the bits a capped key saved over the next
//!    `rate.loss_refine_frames` inter frames, so the stream does not
//!    undershoot its target and the picture recovers over small frames.
//!
//! With no loss reported and no hint, no cap applies and every budget is
//! main's; off, nothing here runs (387/387 preset streams identical).
//! Spatial-layer streams (`spatial_encode.rs`, one controller per layer) see
//! neither the feedback nor `set_packet_loss_rate`: there only the
//! `rate.loss_rate` parameter applies.
//!
//! Measured as a whole (Gemini, 2026-11-28, `nceval.losssim`, 1000 kbps, three
//! 720p clips, H.264/HEVC/AV1, `ltr.interval=15`; no constant below was
//! screened on its own): uniform 10 % loss at 200 ms RTT, feedback only,
//! VMAF +2.8, PSNR-YUV +1.8 dB, first picture 1.17 s sooner; uniform 10 % at
//! 50 ms RTT VMAF −1.2; burst loss within ±0.6 VMAF.

use std::collections::VecDeque;

use crate::params::RateParams;

/// Assumed RTP payload per packet: the `nc-rtp` default MTU payload and
/// `eval/nceval/lossnet.py`'s. A link with another MTU still gets caps in
/// proportion, only at a different arrival probability.
const RTP_PAYLOAD_BYTES: f64 = 1200.0;
/// [`RTP_PAYLOAD_BYTES`] in bits.
const RTP_PAYLOAD_BITS: f64 = RTP_PAYLOAD_BYTES * 8.0;
/// Recent coded frames remembered for deduplicated feedback: two seconds at
/// 30 fps, more than any feedback round trip the demo or `losssim` models.
pub(crate) const HISTORY_LEN: usize = 64;
/// EWMA decay per resolved (acknowledged or lost) frame: a half-life of about
/// 11 frames, so the estimate follows a change of link within half a second.
const EWMA_DECAY: f64 = 0.94;
/// Resolved packets (EWMA weight) before the estimate is trusted: one lost
/// frame among the first two packets would otherwise read as 50 % loss.
const MIN_RESOLVED_PACKETS: f64 = 2.0;
/// The largest loss rate the estimate or a hint may take (`rate.loss_rate`'s
/// range, `Encoder::set_packet_loss_rate`'s): past it no frame size arrives
/// reliably and caps only starve.
pub const MAX_PACKET_LOSS_RATE: f32 = 0.5;
/// [`MAX_PACKET_LOSS_RATE`] as the estimator's type.
const MAX_LOSS_RATE: f64 = MAX_PACKET_LOSS_RATE as f64;
/// Loss below which key frames are not capped by formula: at 0.3 % a
/// 50-packet key still arrives 86 % of the time.
const KEY_CAP_MIN_LOSS: f64 = 0.003;
/// Loss below which inter frames are not capped by formula: at 0.5 % a
/// 20-packet inter frame still arrives 90 % of the time.
const INTER_CAP_MIN_LOSS: f64 = 0.005;
/// The arrival-probability targets' range (`rate.loss_key_prob`,
/// `rate.loss_inter_prob`): outside it the formula caps at either one packet
/// or none.
const ARRIVAL_PROB_RANGE: (f64, f64) = (0.05, 0.95);
/// `rate.loss_min_key_packets`' range: one packet up to a size that still
/// arrives at 10 % loss one time in five.
const MIN_KEY_PACKETS_RANGE: (f64, f64) = (1.0, 16.0);
/// `rate.loss_refine_frames`' largest value: one second at 30 fps.
const MAX_REFINE_FRAMES: f32 = 30.0;
/// A formula key cap never goes below this many uniform frame budgets: at
/// high bitrates a 15-packet key would force a severe quantiser cliff on
/// every key, loss or not. Backoff on a lost key may still go below it.
const KEY_CAP_MIN_UNIFORM: f64 = 2.0;
/// An inter cap never goes below this many uniform frame budgets: ordinary
/// P frames and post-key refinement keep their budget; only the 20–40 packet
/// spikes the handoff measured are cut.
const INTER_CAP_MIN_UNIFORM: f64 = 2.5;
/// Packets an inter cap allows above the key floor
/// (`rate.loss_min_key_packets`): a recovery frame must not be squeezed
/// harder than the key it replaces.
const INTER_CAP_EXTRA_PACKETS: f64 = 2.0;
/// Key caps in packets after 1, 2 and 3 consecutive lost keys, before the
/// `rate.loss_min_key_packets` floor: each step about two-thirds of the last,
/// so a storm reaches the floor by the fourth retry. At 10 % loss these
/// arrive 23 %, 39 % and 53 % of the time.
const BACKOFF_KEY_PACKETS: [f64; 3] = [14.0, 9.0, 6.0];
/// A key retry after a lost key takes at most this share of the lost key's
/// size: a key already smaller than the backoff step still shrinks.
const BACKOFF_SHRINK: f64 = 0.65;
/// Frames after an unacknowledged key within which a bare key request (PLI,
/// with no loss report) counts as that key lost: half a second at 30 fps,
/// longer than the 200 ms round trips modelled. An application's own key
/// request inside this window also backs off, which only happens before
/// that key's acknowledgement arrives.
const PLI_RETRY_WINDOW_FRAMES: u64 = 15;
/// Share of a capped key's saved bits reinvested in the following inter
/// frames: the rest is left unspent, as a margin against the loan the
/// refinement frames then repay.
const REINVEST_SHARE: f64 = 0.80;
/// A capped key frame may overshoot its cap by this much before the strict
/// re-code pass codes it again coarser: the cap is a target, the re-code a
/// backstop against a misprediction.
const KEY_CAP_RECODE_SLACK: f64 = 1.15;
/// As [`KEY_CAP_RECODE_SLACK`] for inter frames: inter frames are predicted
/// less well, and a re-code costs a whole second coding.
const INTER_CAP_RECODE_SLACK: f64 = 1.20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameOutcome {
    Pending,
    Acked,
    Lost,
}

/// A coded frame awaiting (or holding) its receiver feedback.
#[derive(Debug, Clone, Copy)]
struct SentFrame {
    index: u64,
    packets: u32,
    outcome: FrameOutcome,
}

/// The key frame not yet acknowledged, for backoff.
#[derive(Debug, Clone, Copy)]
struct UnackedKey {
    index: u64,
    bits: f64,
    /// A loss at or after the key, or a key request soon after it, arrived
    /// before its acknowledgement.
    lost: bool,
}

/// Loss-aware CBR state owned by [`crate::rate_control::LevelEngine`].
#[derive(Debug, Clone)]
pub(crate) struct LossRateControl {
    enabled: bool,
    /// Explicit transport loss hint (`rate.loss_rate` or `set_packet_loss_rate`).
    hinted_loss_rate: f64,
    /// Target whole-key-frame arrival probability (`rate.loss_key_prob`).
    key_prob: f64,
    /// Target whole-inter-frame arrival probability (`rate.loss_inter_prob`).
    inter_prob: f64,
    /// Floor on the key-frame packet cap (`rate.loss_min_key_packets`).
    min_key_packets: f64,
    /// Inter frames over which saved key bits are reinvested.
    refine_frames: u8,
    /// EWMA of lost frames (1 per unique lost frame).
    ewma_lost_frames: f64,
    /// EWMA of packets across resolved (acknowledged or lost) frames.
    ewma_packets: f64,
    /// Recent coded frames, oldest first, indices increasing.
    history: VecDeque<SentFrame>,
    /// The latest key frame while it is not acknowledged.
    unacked_key: Option<UnackedKey>,
    /// Consecutive keys coded while the key before was lost.
    consecutive_lost_keys: u8,
    /// Index of the latest coded frame.
    last_coded_index: u64,
    /// The key budget before the loss cap, kept from `on_plan` for `on_coded`.
    pending_uncapped_key_bits: Option<f64>,
    /// Saved key-frame bits still to reinvest.
    refine_credit_bits: f64,
    /// Inter frames left over which `refine_credit_bits` is spread.
    refine_frames_left: u8,
    /// Bonus bits granted to the inter frame being coded.
    current_inter_bonus: f64,
}

impl LossRateControl {
    pub fn of(params: &RateParams) -> Self {
        Self {
            enabled: params.loss_aware >= 0.5,
            hinted_loss_rate: clamp_loss_rate(f64::from(params.loss_rate)),
            key_prob: f64::from(params.loss_key_prob)
                .clamp(ARRIVAL_PROB_RANGE.0, ARRIVAL_PROB_RANGE.1),
            inter_prob: f64::from(params.loss_inter_prob)
                .clamp(ARRIVAL_PROB_RANGE.0, ARRIVAL_PROB_RANGE.1),
            min_key_packets: f64::from(params.loss_min_key_packets)
                .clamp(MIN_KEY_PACKETS_RANGE.0, MIN_KEY_PACKETS_RANGE.1),
            // In range after the clamp, so the cast is exact.
            refine_frames: params
                .loss_refine_frames
                .round()
                .clamp(0.0, MAX_REFINE_FRAMES) as u8,
            ewma_lost_frames: 0.0,
            ewma_packets: 0.0,
            history: VecDeque::with_capacity(HISTORY_LEN),
            unacked_key: None,
            consecutive_lost_keys: 0,
            last_coded_index: 0,
            pending_uncapped_key_bits: None,
            refine_credit_bits: 0.0,
            refine_frames_left: 0,
            current_inter_bonus: 0.0,
        }
    }

    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Update the explicit transport packet-loss hint (`0..=0.5`; a value
    /// that is not finite clears it).
    pub fn set_hinted_loss_rate(&mut self, rate: f64) {
        self.hinted_loss_rate = clamp_loss_rate(rate);
    }

    /// Estimated per-packet loss rate from feedback, or 0 before enough
    /// observations. Lost frames per packet approximates the packet loss
    /// rate `p`: an `N`-packet frame is lost with probability about `N * p`.
    fn estimated_loss_rate(&self) -> f64 {
        if self.ewma_packets >= MIN_RESOLVED_PACKETS {
            (self.ewma_lost_frames / self.ewma_packets).min(MAX_LOSS_RATE)
        } else {
            0.0
        }
    }

    /// Effective per-packet loss rate used for capping.
    fn effective_loss_rate(&self) -> f64 {
        self.estimated_loss_rate().max(self.hinted_loss_rate)
    }

    /// The pending history entry of coded frame `index`, or `None` for a
    /// frame never coded, too old, or already resolved (the first report
    /// of a frame wins: a late ACK after a loss, or a repeated report, is
    /// ignored).
    fn pending_frame(&mut self, index: u64) -> Option<&mut SentFrame> {
        self.history
            .iter_mut()
            .find(|f| f.index == index)
            .filter(|f| f.outcome == FrameOutcome::Pending)
    }

    /// Record that the receiver decoded frame `index`.
    pub fn acknowledge(&mut self, index: u64) {
        if !self.enabled || !self.was_coded(index) {
            return;
        }
        if self.unacked_key.is_some_and(|key| index >= key.index) {
            // A frame at or after the key decoded: the key arrived.
            self.unacked_key = None;
            self.consecutive_lost_keys = 0;
        }
        if let Some(frame) = self.pending_frame(index) {
            frame.outcome = FrameOutcome::Acked;
            let packets = f64::from(frame.packets);
            self.resolve(packets, 0.0);
        }
    }

    /// Record that the receiver reported frame `index` lost.
    pub fn report_loss(&mut self, index: u64) {
        if !self.enabled || !self.was_coded(index) {
            return;
        }
        if let Some(key) = self.unacked_key.as_mut().filter(|key| index >= key.index) {
            key.lost = true;
        }
        if let Some(frame) = self.pending_frame(index) {
            frame.outcome = FrameOutcome::Lost;
            let packets = f64::from(frame.packets);
            self.resolve(packets, 1.0);
        }
    }

    /// Whether frame `index` has been coded: feedback for a later index is
    /// a receiver error and must not reset backoff.
    fn was_coded(&self, index: u64) -> bool {
        !self.history.is_empty() && index <= self.last_coded_index
    }

    /// One frame of `packets` resolved, `lost` (0 or 1) times lost. Both
    /// EWMAs are geometric sums, bounded over any run length.
    fn resolve(&mut self, packets: f64, lost: f64) {
        self.ewma_lost_frames = self.ewma_lost_frames * EWMA_DECAY + lost;
        self.ewma_packets = self.ewma_packets * EWMA_DECAY + packets;
    }

    /// Record a key-frame request (PLI) that may come with no loss report.
    pub fn note_keyframe_requested(&mut self) {
        if !self.enabled {
            return;
        }
        let last = self.last_coded_index;
        if let Some(key) = self
            .unacked_key
            .as_mut()
            .filter(|key| last.saturating_sub(key.index) <= PLI_RETRY_WINDOW_FRAMES)
        {
            key.lost = true;
        }
    }

    /// The most bits a key frame should take under the current loss and
    /// backoff, or `None` when no loss-aware cap applies.
    pub fn key_cap_bits(&self, uniform_budget: f64) -> Option<f64> {
        if !self.enabled {
            return None;
        }
        let p = self.effective_loss_rate();
        let formula = (p > KEY_CAP_MIN_LOSS).then(|| {
            let packets = packets_for_arrival(self.key_prob, p).max(self.min_key_packets);
            let floor =
                (KEY_CAP_MIN_UNIFORM * uniform_budget).max(self.min_key_packets * RTP_PAYLOAD_BITS);
            (packets * RTP_PAYLOAD_BITS).max(floor)
        });
        let backoff = self.unacked_key.filter(|key| key.lost).map(|key| {
            let step = usize::from(self.consecutive_lost_keys);
            let packets = BACKOFF_KEY_PACKETS
                .get(step)
                .copied()
                .unwrap_or(self.min_key_packets)
                .max(self.min_key_packets);
            let shrunk = (key.bits * BACKOFF_SHRINK).max(self.min_key_packets * RTP_PAYLOAD_BITS);
            (packets * RTP_PAYLOAD_BITS).min(shrunk)
        });
        min_cap(formula, backoff)
    }

    /// The most bits an inter or recovery frame should take under the
    /// current loss, or `None` when no loss-aware cap applies.
    pub fn inter_cap_bits(&self, uniform_budget: f64) -> Option<f64> {
        if !self.enabled {
            return None;
        }
        let p = self.effective_loss_rate();
        (p > INTER_CAP_MIN_LOSS).then(|| {
            let min_packets = self.min_key_packets + INTER_CAP_EXTRA_PACKETS;
            let floor =
                (INTER_CAP_MIN_UNIFORM * uniform_budget).max(min_packets * RTP_PAYLOAD_BITS);
            let packets = packets_for_arrival(self.inter_prob, p).max(min_packets);
            (packets * RTP_PAYLOAD_BITS).max(floor)
        })
    }

    /// The frame budget's loss cap (unbounded when none applies).
    pub fn budget_cap(&self, key: bool, uniform_budget: f64) -> f64 {
        let cap = if key {
            self.key_cap_bits(uniform_budget)
        } else {
            self.inter_cap_bits(uniform_budget)
        };
        cap.unwrap_or(f64::INFINITY)
    }

    /// The size past which a coded frame is re-coded coarser (unbounded when
    /// no cap applies).
    pub fn recode_room(&self, key: bool, uniform_budget: f64) -> f64 {
        if key {
            self.key_cap_bits(uniform_budget)
                .map_or(f64::INFINITY, |cap| cap * KEY_CAP_RECODE_SLACK)
        } else {
            self.inter_cap_bits(uniform_budget)
                .map_or(f64::INFINITY, |cap| cap * INTER_CAP_RECODE_SLACK)
        }
    }

    /// Bonus bits for the next inter frame from saved key-frame budget:
    /// what is left spread evenly over the frames left, so a frame that
    /// spends less hands its share on.
    pub fn inter_refine_bonus(&self) -> f64 {
        if !self.enabled || self.refine_frames_left == 0 || self.refine_credit_bits <= 0.0 {
            return 0.0;
        }
        self.refine_credit_bits / f64::from(self.refine_frames_left)
    }

    /// Called when a frame is planned: keeps a capped key's uncapped budget
    /// (for reinvestment) or the inter frame's reinvestment bonus.
    pub fn on_plan(&mut self, key: bool, uncapped_key_bits: Option<f64>) {
        if !self.enabled {
            return;
        }
        if key {
            self.pending_uncapped_key_bits = uncapped_key_bits;
            self.current_inter_bonus = 0.0;
        } else {
            self.pending_uncapped_key_bits = None;
            self.current_inter_bonus = self.inter_refine_bonus();
        }
    }

    /// Called once frame `index` is coded at `bits`. Returns the refinement
    /// bits it spent from saved key credit (beyond `uniform_budget`), which
    /// the rate controller schedules as part of the key's loan rather than
    /// clawing back as excess.
    pub fn on_coded(&mut self, index: u64, key: bool, bits: u64, uniform_budget: f64) -> f64 {
        if !self.enabled {
            return 0.0;
        }
        self.record_sent(index, bits);
        let bits = bits as f64;
        if key {
            self.on_key_coded(index, bits);
            0.0
        } else {
            self.spend_refine_credit(bits, uniform_budget)
        }
    }

    /// Remember a coded frame for its feedback.
    fn record_sent(&mut self, index: u64, bits: u64) {
        self.last_coded_index = index;
        // Whole packets, at least one; u32 holds any frame under 40 GB.
        let packets = u32::try_from(bits.div_ceil(8).div_ceil(RTP_PAYLOAD_BYTES as u64))
            .unwrap_or(u32::MAX)
            .max(1);
        if self.history.len() == HISTORY_LEN {
            self.history.pop_front();
        }
        self.history.push_back(SentFrame {
            index,
            packets,
            outcome: FrameOutcome::Pending,
        });
    }

    /// A key frame coded at `bits`: count the backoff streak and start
    /// reinvesting what the cap saved.
    fn on_key_coded(&mut self, index: u64, bits: f64) {
        if self.unacked_key.is_some_and(|key| key.lost) {
            self.consecutive_lost_keys = self.consecutive_lost_keys.saturating_add(1);
        }
        self.unacked_key = Some(UnackedKey {
            index,
            bits,
            lost: false,
        });
        self.refine_credit_bits = 0.0;
        self.refine_frames_left = 0;
        if let Some(uncapped) = self.pending_uncapped_key_bits.take() {
            let saved = (uncapped - bits).max(0.0);
            if saved > 0.0 && self.refine_frames > 0 {
                self.refine_credit_bits = saved * REINVEST_SHARE;
                self.refine_frames_left = self.refine_frames;
            }
        }
    }

    /// An inter frame coded at `bits`: the part of its bonus it spent.
    fn spend_refine_credit(&mut self, bits: f64, uniform_budget: f64) -> f64 {
        if self.refine_frames_left == 0 {
            return 0.0;
        }
        let bonus = std::mem::take(&mut self.current_inter_bonus);
        let spent = (bits - uniform_budget).max(0.0).min(bonus);
        self.refine_frames_left -= 1;
        self.refine_credit_bits = if self.refine_frames_left == 0 {
            0.0
        } else {
            (self.refine_credit_bits - spent).max(0.0)
        };
        spent
    }
}

/// A loss rate in `0..=MAX_LOSS_RATE`; 0 for a value that is not finite.
fn clamp_loss_rate(rate: f64) -> f64 {
    if rate.is_finite() {
        rate.clamp(0.0, MAX_LOSS_RATE)
    } else {
        0.0
    }
}

/// Packets `N` for which `(1 - p)^N = probability`.
fn packets_for_arrival(probability: f64, p: f64) -> f64 {
    probability.ln() / (1.0 - p).ln()
}

/// The tighter of two optional caps.
fn min_cap(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::ParamOverrides;

    const UNIFORM: f64 = 20_000.0;

    fn loss_rc(overrides: &[(&str, f32)]) -> LossRateControl {
        let mut p = ParamOverrides::default();
        p.set("rate.loss_aware", 1.0);
        for &(k, v) in overrides {
            p.set(k, v);
        }
        LossRateControl::of(&RateParams::from_overrides(&p))
    }

    #[test]
    fn off_by_default_and_inert() {
        let mut lrc = LossRateControl::of(&RateParams::from_overrides(&ParamOverrides::default()));
        assert!(!lrc.is_enabled());
        lrc.set_hinted_loss_rate(0.2);
        lrc.on_plan(true, Some(1e6));
        assert_eq!(lrc.on_coded(0, true, 400_000, UNIFORM), 0.0);
        lrc.report_loss(0);
        lrc.note_keyframe_requested();
        assert_eq!(lrc.key_cap_bits(UNIFORM), None);
        assert_eq!(lrc.inter_cap_bits(UNIFORM), None);
        assert_eq!(lrc.inter_refine_bonus(), 0.0);
        assert_eq!(lrc.recode_room(true, UNIFORM), f64::INFINITY);
    }

    #[test]
    fn clean_link_applies_no_caps() {
        let mut lrc = loss_rc(&[]);
        assert_eq!(lrc.key_cap_bits(UNIFORM), None);
        for i in 0..200 {
            lrc.on_plan(i % 50 == 0, None);
            assert_eq!(lrc.on_coded(i, i % 50 == 0, 20_000, UNIFORM), 0.0);
            lrc.acknowledge(i);
        }
        assert_eq!(lrc.effective_loss_rate(), 0.0);
        assert_eq!(lrc.key_cap_bits(UNIFORM), None);
        assert_eq!(lrc.inter_cap_bits(UNIFORM), None);
        assert_eq!(lrc.budget_cap(false, UNIFORM), f64::INFINITY);
        assert_eq!(lrc.inter_refine_bonus(), 0.0);
    }

    #[test]
    fn loss_rate_formula_caps_keys_and_inter() {
        let lrc = loss_rc(&[("rate.loss_rate", 0.10)]);
        // ln(0.20) / ln(0.90) = 15.28 packets, ~146.7 kbit.
        let key_cap = lrc.key_cap_bits(UNIFORM).expect("key cap at 10% loss");
        assert!(
            (key_cap - 15.28 * RTP_PAYLOAD_BITS).abs() < 200.0,
            "{key_cap}"
        );
        // ln(0.10) / ln(0.90) = 21.85 packets, ~209.8 kbit.
        let inter_cap = lrc.inter_cap_bits(UNIFORM).expect("inter cap at 10% loss");
        assert!(
            (inter_cap - 21.85 * RTP_PAYLOAD_BITS).abs() < 200.0,
            "{inter_cap}"
        );
        // High bitrates keep the uniform floors.
        let big = 200_000.0;
        assert_eq!(lrc.key_cap_bits(big), Some(KEY_CAP_MIN_UNIFORM * big));
        assert_eq!(lrc.inter_cap_bits(big), Some(INTER_CAP_MIN_UNIFORM * big));
    }

    #[test]
    fn duplicate_late_and_unknown_feedback_is_ignored() {
        let mut lrc = loss_rc(&[]);
        for i in 0..4 {
            lrc.on_coded(i, i == 0, 9_600 * 4, UNIFORM);
        }
        lrc.report_loss(1);
        let after_loss = lrc.estimated_loss_rate();
        // A repeated report, and a frame never coded, neither count nor
        // end the key's backoff.
        lrc.report_loss(1);
        lrc.report_loss(99);
        lrc.acknowledge(99);
        assert_eq!(lrc.estimated_loss_rate(), after_loss);
        assert!(lrc.unacked_key.is_some_and(|key| key.lost));
        // A late ACK of the lost frame: the first report wins for the
        // estimate (the frame after the key decoded, so the key arrived).
        lrc.acknowledge(1);
        assert_eq!(lrc.estimated_loss_rate(), after_loss);
        assert!(lrc.unacked_key.is_none());
        // Reordered: ACK of 3 before the loss of 2 still counts both once.
        lrc.acknowledge(3);
        lrc.report_loss(2);
        assert!(lrc.ewma_lost_frames > 1.0);
    }

    #[test]
    fn estimate_stays_bounded_over_long_runs() {
        let mut lrc = loss_rc(&[]);
        for i in 0..100_000u64 {
            lrc.on_coded(i, false, 9_600 * 3, UNIFORM);
            if i % 10 == 0 {
                lrc.report_loss(i);
            } else {
                lrc.acknowledge(i);
            }
        }
        // One 3-packet frame in ten lost: about 1/30 per packet.
        let p = lrc.estimated_loss_rate();
        assert!((0.02..0.05).contains(&p), "{p}");
        assert!(lrc.ewma_packets < 3.0 / (1.0 - EWMA_DECAY) + 1.0);
        assert_eq!(lrc.history.len(), HISTORY_LEN);
    }

    #[test]
    fn consecutive_lost_keys_back_off_and_reset_on_ack() {
        let mut lrc = loss_rc(&[]);
        // A 40-packet key lost.
        lrc.on_coded(0, true, 384_000, UNIFORM);
        lrc.report_loss(0);
        let mut index = 1;
        for packets in BACKOFF_KEY_PACKETS {
            let cap = lrc.key_cap_bits(UNIFORM).expect("backoff");
            assert!(
                cap <= packets * RTP_PAYLOAD_BITS,
                "{cap} > {packets} packets"
            );
            lrc.on_coded(index, true, cap as u64, UNIFORM);
            lrc.report_loss(index);
            index += 1;
        }
        let floor = lrc.key_cap_bits(UNIFORM).expect("floor");
        assert!(floor <= lrc.min_key_packets * RTP_PAYLOAD_BITS + 1.0);
        lrc.on_coded(index, true, floor as u64, UNIFORM);
        lrc.acknowledge(index);
        assert_eq!(lrc.consecutive_lost_keys, 0);
        assert!(lrc.unacked_key.is_none());
    }

    #[test]
    fn pli_soon_after_an_unacked_key_backs_off() {
        let mut lrc = loss_rc(&[]);
        lrc.on_coded(0, true, 384_000, UNIFORM);
        lrc.on_coded(1, false, 20_000, UNIFORM);
        lrc.note_keyframe_requested();
        assert!(lrc.key_cap_bits(UNIFORM).is_some());
        // Too late after the key, a request is the application's own.
        let mut late = loss_rc(&[]);
        late.on_coded(0, true, 384_000, UNIFORM);
        late.on_coded(PLI_RETRY_WINDOW_FRAMES + 1, false, 20_000, UNIFORM);
        late.note_keyframe_requested();
        assert_eq!(late.key_cap_bits(UNIFORM), None);
    }

    #[test]
    fn saved_key_bits_are_reinvested_into_following_inter_frames() {
        let mut lrc = loss_rc(&[("rate.loss_rate", 0.10), ("rate.loss_refine_frames", 4.0)]);
        lrc.on_plan(true, Some(200_000.0));
        lrc.on_coded(0, true, 40_000, UNIFORM);
        // Saved 160 kbit * 0.80 = 128 kbit over 4 frames = 32 kbit each.
        assert!((lrc.inter_refine_bonus() - 32_000.0).abs() < 1.0);
        lrc.on_plan(false, None);
        assert!((lrc.on_coded(1, false, 52_000, UNIFORM) - 32_000.0).abs() < 1.0);
        assert!((lrc.inter_refine_bonus() - 32_000.0).abs() < 1.0);
        // Nothing spent on frame 2: its share rolls over to the last two.
        lrc.on_plan(false, None);
        assert_eq!(lrc.on_coded(2, false, 20_000, UNIFORM), 0.0);
        assert!((lrc.inter_refine_bonus() - 48_000.0).abs() < 1.0);
        // Over the whole phase no more than the reinvested share is spent.
        let mut spent = 32_000.0;
        for i in 3..10 {
            lrc.on_plan(false, None);
            spent += lrc.on_coded(i, false, 1_000_000, UNIFORM);
        }
        assert!(spent <= 128_000.0 + 1.0, "{spent}");
        assert_eq!(lrc.inter_refine_bonus(), 0.0);
    }
}
