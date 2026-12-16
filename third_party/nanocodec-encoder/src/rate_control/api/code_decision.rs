//! The decision to code a picture ([`super::Decision::Code`]): its step and
//! what the controller asks of the coding, built with [`CodeDecision::at`]
//! and struct update so that a field added here needs no edit where
//! decisions are made.

use super::{BlockMap, CodingIntent};
#[cfg(doc)]
use super::{Feedback, FrameParams, KeptStats, Measurements, RateControl};

/// Code the picture at quantizer step `step` (sample levels). A coding over
/// `max_bits` (when set) is reported as a [`Feedback::Trial`]. Its bits are
/// finite, non-negative real numbers; `None` is an absent estimate or
/// limit. Built with [`Self::at`] and struct update, so a field added here
/// needs no edit where decisions are made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CodeDecision<'a> {
    /// Quantizer step, sample levels.
    pub step: f64,
    /// The most bits the picture should take (a real number: the
    /// encoder compares whole coded bits with it and steers toward it
    /// unrounded).
    pub max_bits: Option<f64>,
    /// The bits the controller intends the picture to take: in-frame
    /// steering's predicted size where no `forecast_bits` is given;
    /// otherwise informative (a checker compares it with the coded
    /// size).
    pub target_bits: Option<f64>,
    /// The controller's predicted size at `step`, from its own model:
    /// what in-frame steering paces the coding's bits against (module
    /// doc); a checker also compares it with the coded size.
    pub forecast_bits: Option<f64>,
    /// The picture's block quantizer map ([`BlockMap`]), borrowed from
    /// the controller (which keeps its storage across pictures). `None`:
    /// every block at `step`. The map is the picture's only planned
    /// block offsets: the encoder's own quantizer-changing terms are off
    /// under a plugged controller, except in-frame steering (module
    /// doc), which may add to them as the picture is coded. The encoder
    /// projects it onto what the codec can signal (its quantizer groups,
    /// a superblock delta, at most a few segment quantizers), and on a
    /// retry applies the same offsets to the new step. Only on a picture given [`FrameParams::blocks`],
    /// and only from a controller that declared
    /// [`RateControl::returns_block_maps`]: a map from any other is a
    /// defect of the controller, and the encoder panics on it, as on a
    /// map of the wrong size.
    pub block_offsets: Option<BlockMap<'a>>,
    /// Whether the kept coding's leaves are to be reported for this
    /// picture ([`KeptStats::prediction`]; `None` on a picture where it
    /// was not asked). Only from a controller that declared it may ask
    /// ([`Measurements::kept_leaves`]); from any other, a defect the
    /// encoder panics on. A controller that reads a picture's leaves
    /// only on some pictures asks on those alone: recording every leaf
    /// of a picture no one reads was about 0.3 % of an H.264 encode
    /// (720p crowd, `DefaultController`, 2026-12-07).
    pub record_leaves: bool,
    /// Whether the kept coding's luma MSE is to be measured for this
    /// picture where nothing else measures it ([`KeptStats::luma_mse`]:
    /// a whole-picture luma SSE, about 1 % of H.264 faster's
    /// instructions); kept through re-codes. A disposable picture is
    /// never measured: it feeds no model. A controller that reads the
    /// MSE only on some pictures asks on those alone (`DefaultController`: while
    /// its key quality match wants it).
    pub picture_mse: bool,
    /// What the picture is coded for, beside its place in the cadence
    /// and its temporal layer; kept through re-codes.
    pub intent: CodingIntent,
    /// On a layered stream whose controller codes some base-layer pictures
    /// finer than the others (a QP cadence's anchors): whether this one is
    /// such an anchor (`Some(true)`) or a base-layer picture coded like the
    /// ones around it (`Some(false)`). `None` where every base-layer picture
    /// is coded alike, on a flat stream, an upper layer or a key. The
    /// encoder's inheritance measure reads it (`inheritance.rs`): the
    /// allocation in force is the controller's alone.
    pub cadence_anchor: Option<bool>,
}

impl CodeDecision<'_> {
    /// Code at `step` with no room, target, forecast or block map, asking
    /// for no measurement, for the picture's place alone.
    #[must_use]
    pub const fn at(step: f64) -> Self {
        Self {
            step,
            max_bits: None,
            target_bits: None,
            forecast_bits: None,
            block_offsets: None,
            record_leaves: false,
            picture_mse: false,
            intent: CodingIntent::Ordinary,
            cadence_anchor: None,
        }
    }
}
