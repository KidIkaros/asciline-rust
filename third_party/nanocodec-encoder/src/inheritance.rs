//! Inheritance: how much of a high-quality frame's quality the frames after
//! it keep (`docs/handoff/unified-structure.md` §12).
//!
//! Both the QP cadence (`qp_cadence.rs`) and a layered mini-GOP
//! (`structure.rs`) code one frame in four finer and rely on the frames
//! between to inherit it: static background is copied, so the coarser frames
//! keep the finer frame's quality almost free. Where they do not inherit
//! (temporal noise, which no reference predicts), every bit a high-quality
//! frame spends above the level is lost within the mini-GOP, in a chain and
//! more so in layers.
//!
//! The measure is the luma PSNR the other frames of a mini-GOP lose against
//! its high-quality frame, per QP unit they are coded coarser: a running
//! average over mini-GOPs. It needs no extra analysis (the frame's squared
//! error after coding) and reads the same in both shapes: on the 31
//! long-window clips of draw 2026-11-14 (AV1 Default, 600 frames) the value
//! measured in a layered stream was 0.96 of the chain's (rank correlation
//! 0.96), so a shape switch does not move it.
//!
//! What it separates (same clips, forced L1T3 against flat, PSNR-YUV rate):
//! below 0.16 dB per QP unit layering won on 13 of 18 clips (mean -3.2%); at
//! or above it won on 3 of 13 (mean +6.8%, every low-light clip +5.6 to
//! +14.3%). The static share, which the cadence strength reads today, ranks
//! the same clips the wrong way (rank correlation -0.26 against +0.60).
//!
//! The depth reads it (off by default), and the structure's facts report it
//! (`StretchFacts::inheritance_loss`) where it is measured:
//!
//! - the depth (`structure.inherited_depth`, rate control only): the cadence
//!   is at least as strong as the loss allows, full while it is low and less
//!   as it grows, whatever the static share says. The static share stays as
//!   the other floor: it says how much of the picture is copied, and the
//!   loss, a whole-frame figure, is dominated by the part that is not (a
//!   half-still picture beside noise recovered 2 dB short after a starved
//!   key when the loss alone set the strength,
//!   `crates/nc-cli/tests/static_recovery.rs`). It supersedes the motion
//!   gate, a proxy for the same thing. At a fixed quantizer the depth never
//!   follows content.

use crate::params::StructureParams;

/// Peak 8-bit sample value squared, for PSNR.
const PEAK_SQUARED: f64 = 255. * 255.;
/// Least QP-unit gap to the high-quality frame for a frame to count: below
/// it the PSNR difference is noise over a near-zero divisor.
const MIN_QP_GAP: f64 = 1.;
/// Weight of the newest mini-GOP in the running average: about ten
/// mini-GOPs, the time constant of the structure's motion trend
/// (`structure.rs`, `TREND_WEIGHT` per frame is faster; a mini-GOP's loss is
/// one noisy sample of four frames).
const AVERAGE_WEIGHT: f64 = 0.1;
/// Least depth the measure allows: with no quantizer gap between the tiers
/// nothing more could be measured, and a scene that starts to inherit
/// again (the noise stops) would never get its cadence back. Unmeasured
/// content gets it too, as a probe: starting at the full depth instead
/// spent the first start-up base frame of a starved pan at -7.2 QP units
/// where nothing inherited it, and the 12 frames after it ran 1.5 to
/// 1.7 dB below the Default (HEVC, `pool_jaad_0110`, 150 kbps: the worst
/// 4-frame window 22.06 against 22.92 dB).
const MIN_DEPTH: f64 = 0.25;

/// The tier of a coded frame, as the measure reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tier {
    /// A key frame: intra coded, so its quality says nothing about what
    /// inter frames inherit. It ends the open mini-GOP.
    Key,
    /// The frame a mini-GOP starts at: a cadence base frame, or the base
    /// layer frame of a layered mini-GOP.
    HighQuality,
    /// A base-layer frame of a layered stream that is not a cadence base
    /// (`CodeDecision::cadence_anchor`): it starts a mini-GOP like
    /// [`Self::HighQuality`], unless the cadence codes it at least
    /// [`MIN_QP_GAP`] coarser than the open mini-GOP's high-quality frame,
    /// when it is measured as [`Self::Other`]. Under L1T2 the upper-layer
    /// frames are disposable and feed no distortion
    /// (`Encoder::observes_frame_distortion`), so with every base-layer
    /// frame high-quality nothing was ever measured and the depth sat at its
    /// probe floor ([`MIN_DEPTH`]); the boosted anchor against the base-layer
    /// frames after it is the same measure a flat cadence makes.
    BaseLayer,
    /// Every other inter frame.
    Other,
}

/// Fewest closed mini-GOPs before the cadence depth may exceed 1.0: avoids
/// amplifying offsets on a single noisy initial measurement.
const MIN_DEEP_SAMPLES: u32 = 2;
/// Linear backoff from `1.0` at `0.5 * limit` to `0.0` at `limit` (`1.0` when `limit <= 0`).
fn backoff(value: f64, limit: f64) -> f64 {
    if limit <= 0. {
        return 1.;
    }
    let half = 0.5 * limit;
    ((limit - value) / half).clamp(0., 1.)
}

/// The cadence depth as a function of the loss (`structure.inherited_depth`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct DepthRule {
    /// `structure.depth_full_loss`: full depth up to this loss.
    full_loss: f64,
    /// `structure.depth_zero_loss`: no depth from this loss on.
    zero_loss: f64,
    /// `structure.depth_max`: maximum depth on fully inherited scenes (1.0 = off).
    max_depth: f64,
    /// `structure.depth_deep_loss`: loss at which depth reaches `max_depth`.
    deep_loss: f64,
    /// `structure.depth_deep_min_period`: shortest key period (frames) for depth > 1.
    deep_min_period: u64,
    /// `structure.depth_deep_max_motion`: camera motion backoff limit (samples/frame).
    deep_max_motion: f64,
    /// `structure.depth_deep_max_noise`: sensor noise backoff limit (a
    /// half-level sample's sigma, as the analyzer's estimate is).
    deep_max_noise: f64,
}

impl DepthRule {
    fn depth(self, loss: f64) -> f64 {
        let span = (self.zero_loss - self.full_loss).max(f64::EPSILON);
        ((self.zero_loss - loss) / span).clamp(MIN_DEPTH, 1.)
    }

    fn depth_for(
        self,
        loss: f64,
        samples: u32,
        key_period: u64,
        camera_motion: Option<f64>,
        noise_sigma: f64,
    ) -> f64 {
        let base = self.depth(loss);
        if self.max_depth <= 1.
            || samples < MIN_DEEP_SAMPLES
            || loss >= self.full_loss
            || key_period < self.deep_min_period
        {
            return base;
        }
        let deep_span = (self.full_loss - self.deep_loss).max(f64::EPSILON);
        let t_loss = ((self.full_loss - loss) / deep_span).clamp(0., 1.);
        let t_motion = camera_motion.map_or(1., |m| backoff(m, self.deep_max_motion));
        let t_noise = backoff(noise_sigma, self.deep_max_noise);
        1. + (self.max_depth - 1.) * t_loss * t_motion * t_noise
    }
}

/// The running inheritance measure of one stream.
#[derive(Debug, Clone)]
pub(crate) struct Inheritance {
    depth_rule: Option<DepthRule>,
    /// QP units and luma PSNR of the open mini-GOP's high-quality frame.
    high_quality: Option<(f64, f64)>,
    /// Sum and count of the open mini-GOP's per-frame losses.
    open: (f64, u32),
    /// dB lost per QP unit, averaged over mini-GOPs; `None` until one has
    /// been measured.
    loss: Option<f64>,
    /// Number of closed mini-GOPs folded into `loss`.
    samples: u32,
    /// Latest frame's sensor noise estimate (a half-level sample's sigma).
    noise_sigma: f64,
}

impl Inheritance {
    /// The measure, if the depth reads it.
    pub(crate) fn new(structure: &StructureParams) -> Option<Self> {
        let depth_rule = (structure.inherited_depth >= 0.5).then(|| DepthRule {
            full_loss: f64::from(structure.depth_full_loss),
            zero_loss: f64::from(structure.depth_zero_loss),
            max_depth: f64::from(structure.depth_max),
            deep_loss: f64::from(structure.depth_deep_loss),
            deep_min_period: structure.depth_deep_min_period.round().max(0.) as u64,
            deep_max_motion: f64::from(structure.depth_deep_max_motion),
            deep_max_noise: f64::from(structure.depth_deep_max_noise),
        });
        depth_rule.is_some().then_some(Self {
            depth_rule,
            high_quality: None,
            open: (0., 0),
            loss: None,
            samples: 0,
            noise_sigma: 0.,
        })
    }

    /// Record the latest frame's estimated sensor noise sigma (for `structure.depth_deep_max_noise`).
    pub(crate) fn set_noise_sigma(&mut self, sigma: f64) {
        self.noise_sigma = sigma;
    }

    /// A frame of `tier` was coded at `qp_units` (6 log2 of its quantizer
    /// step) with luma mean squared error `mse`.
    pub(crate) fn observe(&mut self, tier: Tier, qp_units: f64, mse: f64) {
        let psnr = 10. * (PEAK_SQUARED / mse.max(1e-3)).log10();
        match tier {
            Tier::Key => {
                self.close();
                self.high_quality = None;
            }
            Tier::HighQuality => self.open_mini_gop(qp_units, psnr),
            Tier::BaseLayer => {
                if self.coarser_than_open(qp_units) {
                    self.add_other(qp_units, psnr);
                } else {
                    self.open_mini_gop(qp_units, psnr);
                }
            }
            Tier::Other => {
                if self.coarser_than_open(qp_units) {
                    self.add_other(qp_units, psnr);
                }
            }
        }
    }

    /// Close the open mini-GOP and open one at a high-quality frame.
    fn open_mini_gop(&mut self, qp_units: f64, psnr: f64) {
        self.close();
        self.high_quality = Some((qp_units, psnr));
    }

    /// Whether a frame at `qp_units` is coded at least [`MIN_QP_GAP`]
    /// coarser than the open mini-GOP's high-quality frame.
    fn coarser_than_open(&self, qp_units: f64) -> bool {
        self.high_quality
            .is_some_and(|(hq_qp, _)| qp_units - hq_qp >= MIN_QP_GAP)
    }

    /// Count a coarser frame's loss against the open high-quality frame
    /// (after [`Self::coarser_than_open`]).
    fn add_other(&mut self, qp_units: f64, psnr: f64) {
        if let Some((hq_qp, hq_psnr)) = self.high_quality {
            self.open.0 += (hq_psnr - psnr) / (qp_units - hq_qp);
            self.open.1 += 1;
        }
    }

    /// Fold the open mini-GOP into the average.
    fn close(&mut self) {
        let (sum, count) = std::mem::take(&mut self.open);
        if count > 0 {
            let sample = sum / f64::from(count);
            self.loss = Some(
                self.loss
                    .map_or(sample, |old| old + AVERAGE_WEIGHT * (sample - old)),
            );
            self.samples = self.samples.saturating_add(1);
        }
    }

    /// dB of luma PSNR lost per QP unit of offset from the high-quality
    /// frame; `None` until a mini-GOP has been measured.
    pub(crate) fn loss(&self) -> Option<f64> {
        self.loss
    }

    /// The least cadence strength (0..1) without the deep-scene extension.
    #[cfg(test)]
    pub(crate) fn depth(&self) -> Option<f64> {
        self.depth_for(0, None)
    }

    /// The least cadence strength (`0..=depth_max`) the loss asks for, or `None`
    /// when the depth does not follow it. Unmeasured content gets the probe
    /// depth ([`MIN_DEPTH`]): enough to set the tiers apart and measure it.
    pub(crate) fn depth_for(&self, key_period: u64, camera_motion: Option<f64>) -> Option<f64> {
        self.depth_rule.map(|rule| {
            self.loss.map_or(MIN_DEPTH, |loss| {
                rule.depth_for(
                    loss,
                    self.samples,
                    key_period,
                    camera_motion,
                    self.noise_sigma,
                )
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measure(depth: bool) -> Inheritance {
        Inheritance {
            depth_rule: depth.then_some(DepthRule {
                full_loss: 0.25,
                zero_loss: 0.75,
                max_depth: 1.0,
                deep_loss: 0.10,
                deep_min_period: 150,
                deep_max_motion: 1.0,
                deep_max_noise: 0.75,
            }),
            high_quality: None,
            open: (0., 0),
            loss: None,
            samples: 0,
            noise_sigma: 0.,
        }
    }

    #[test]
    fn deep_depth_rises_on_inherited_still_scenes_and_backs_off_on_motion_or_noise() {
        let mut m = Inheritance {
            depth_rule: Some(DepthRule {
                full_loss: 0.25,
                zero_loss: 0.75,
                max_depth: 1.5,
                deep_loss: 0.10,
                deep_min_period: 150,
                deep_max_motion: 1.0,
                deep_max_noise: 0.75,
            }),
            high_quality: None,
            open: (0., 0),
            loss: None,
            samples: 0,
            noise_sigma: 0.1,
        };
        // Fully inherited (0.05 dB/QP loss), 3 mini-GOPs.
        run(&mut m, 3, 0.2);
        // Long key period, still camera, low noise -> full 1.5 depth.
        assert!((m.depth_for(300, Some(0.1)).unwrap() - 1.5).abs() < 1e-6);
        // Short key period -> capped at 1.0.
        assert!((m.depth_for(60, Some(0.1)).unwrap() - 1.0).abs() < 1e-6);
        // Camera motion -> backs off to 1.0.
        assert!((m.depth_for(300, Some(1.5)).unwrap() - 1.0).abs() < 1e-6);
        // High sensor noise -> backs off to 1.0.
        m.set_noise_sigma(1.0);
        assert!((m.depth_for(300, Some(0.1)).unwrap() - 1.0).abs() < 1e-6);
    }

    /// Mean squared error of a frame at `psnr` dB.
    fn mse(psnr: f64) -> f64 {
        PEAK_SQUARED / 10f64.powf(psnr / 10.)
    }

    /// Code `mini_gops` mini-GOPs whose three other frames are 4 QP units
    /// coarser than the high-quality frame and `drop` dB below it.
    fn run(m: &mut Inheritance, mini_gops: u32, drop: f64) {
        for _ in 0..mini_gops {
            m.observe(Tier::HighQuality, 30., mse(40.));
            for _ in 0..3 {
                m.observe(Tier::Other, 34., mse(40. - drop));
            }
        }
        m.observe(Tier::HighQuality, 30., mse(40.));
    }

    /// L1T2 with the base layer on the cadence: an anchor, then base-layer
    /// frames 3 QP units coarser (the upper layer feeds nothing).
    #[test]
    fn coarser_base_layer_frames_measure_against_the_anchor() {
        let mut m = measure(true);
        for _ in 0..3 {
            m.observe(Tier::HighQuality, 30., mse(40.));
            for _ in 0..3 {
                m.observe(Tier::BaseLayer, 33., mse(39.7));
            }
        }
        m.observe(Tier::HighQuality, 30., mse(40.));
        assert!((m.loss().unwrap() - 0.1).abs() < 1e-9);
        assert_eq!(m.samples, 3);
    }

    /// Base-layer frames coded like the anchor (no base-layer cadence) each
    /// start a mini-GOP, as every base-layer frame did before.
    #[test]
    fn base_layer_frames_at_the_anchor_quantizer_start_mini_gops() {
        let mut m = measure(true);
        for _ in 0..4 {
            m.observe(Tier::HighQuality, 30., mse(40.));
            m.observe(Tier::BaseLayer, 30.5, mse(39.9));
        }
        assert_eq!(m.loss(), None);
        assert_eq!(m.depth(), Some(MIN_DEPTH));
    }

    #[test]
    fn the_loss_is_the_psnr_drop_per_qp_unit() {
        let mut m = measure(false);
        assert_eq!(m.loss(), None);
        run(&mut m, 1, 0.4);
        assert!((m.loss().unwrap() - 0.1).abs() < 1e-9);
        // The average follows a change of content over about ten mini-GOPs.
        run(&mut m, 30, 1.6);
        assert!((m.loss().unwrap() - 0.4).abs() < 0.02);
    }

    #[test]
    fn frames_without_a_quantizer_gap_and_keys_are_not_measured() {
        let mut m = measure(false);
        m.observe(Tier::HighQuality, 30., mse(40.));
        m.observe(Tier::Other, 30.5, mse(38.));
        m.observe(Tier::Key, 20., mse(45.));
        // The frames after a key have no high-quality inter frame to compare with.
        m.observe(Tier::Other, 34., mse(39.));
        m.observe(Tier::HighQuality, 30., mse(40.));
        assert_eq!(m.loss(), None);
    }

    #[test]
    fn depth_probes_until_measured_then_falls_with_the_loss() {
        let mut m = measure(true);
        assert_eq!(m.depth(), Some(MIN_DEPTH));
        run(&mut m, 1, 0.4);
        assert_eq!(m.depth(), Some(1.));
        let mut noisy = measure(true);
        run(&mut noisy, 1, 2.);
        assert!((noisy.depth().unwrap() - 0.5).abs() < 1e-9);
        let mut lost = measure(true);
        run(&mut lost, 1, 4.);
        assert_eq!(lost.depth(), Some(MIN_DEPTH));
        assert_eq!(measure(false).depth(), None);
    }
}
