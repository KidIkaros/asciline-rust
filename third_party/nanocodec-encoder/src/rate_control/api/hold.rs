//! What frame hold (`hold.rs`) and a rate controller tell each other through
//! the rate control interface: the controller's readings hold compares with
//! ([`HoldView`]) and hold's test of each input ([`HoldTrace`]).

/// What a controller tells the encoder's frame hold (`hold.rs`)
/// ([`super::RateControl::hold_view`]): the readings hold compares with, for a
/// controller that keeps an inter level and a queue of its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoldView {
    /// Bits of an ordinary inter picture now (the inter budget): what
    /// a kept picture's size is compared with (hold's refinement re-arms on
    /// cheap codings).
    pub inter_bits: f64,
    /// The step (sample levels) of the controller's inter level, before
    /// per-picture boosts; `None` before the first inter picture. The
    /// encoder's other readers of an inter level follow it too (hold's
    /// luma probe, the reuse error gate's step, adaptive coded resolution).
    pub inter_step: Option<f64>,
    /// Share of the buffer the controller's queue holds, 0..1 (hold's
    /// spare-budget refinement gate, `hold.refine_fullness`).
    pub queue_share: f64,
}

/// What frame hold's test of an input decided (`hold.rs`, module doc
/// "Decision"), for the rate log: why the input was held or coded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldVerdict {
    /// Held: it repeats the picture shown (exactly, or within the near bound).
    Held,
    /// Coded: the last key or high-quality picture is over
    /// `hold.refine_octaves` coarser than the inter level, so it is refined.
    Refine,
    /// Coded: its luma differs from the picture shown's source, with no near
    /// test measured.
    Changed,
    /// Coded: its luma differs from the picture shown's source by more than
    /// the near bound at the inter level's step (`hold.near.step_share`).
    NearExceededLuma,
    /// Coded: a near repeat's cells are worse against the reconstruction
    /// shown than the picture shown was.
    NearExceeded,
    /// Coded: near in luma, but the reconstruction shown is not at hand.
    NotComparable,
    /// Coded: it repeats, but not within the recurrence the hold expects.
    Recurrence,
    /// Coded as a spare-budget refinement of the picture shown: it repeats,
    /// and the spare buffer refines a still run. The controller plans it
    /// finer than the picture shown ([`super::FrameParams::hold`]).
    Refinement,
}

/// Frame hold's test of one input (`FrameParams::hold`), for the rate log.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoldTrace {
    /// What the test decided.
    pub verdict: HoldVerdict,
    /// The sample step of the inter level the test read.
    pub level_step: f64,
    /// The sample step of the last key or high-quality picture.
    pub last_step: f64,
}
