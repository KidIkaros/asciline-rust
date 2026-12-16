//! Frame hold: an input frame that would not change the picture is not
//! coded at all; the decoder keeps showing the last frame.
//!
//! Cameras and pipelines repeat frames (a 15 fps source sent at 30 fps, a
//! stalled capture, a frozen screen). Coding a repeat costs a frame header
//! and, worse, counts as a frame everywhere: rate control budgets it,
//! the temporal-layer pattern and key period advance on it, and in a layered
//! structure it can take a base-layer place. A held frame takes no place:
//! no coded unit, no frame index, and no state change except time. Rate
//! control drains the buffers for its interval and spreads the inter budget
//! it saved over the next coded frames (`LevelEngine::hold_frame`), so
//! the frame after a hold is budgeted like any other. At fixed QP the
//! stream is the one the input without the repeats would give; under rate
//! control it differs only in that spreading (the input without repeats
//! hands a long interval's whole budget to one frame). All codecs signal it
//! the same way, by sending nothing: a decoder shows a picture until the
//! next one arrives (H.264/HEVC/VVC carry no timing in the elementary
//! stream, containers carry timestamps; AV1/VP9/AV2 `show_existing_frame`
//! would need the last frame in a reference slot, which a top-layer frame
//! never is, and would still cost a unit).
//!
//! **Decision.** Holding a frame shows the last frame coded from its own
//! input instead (the picture shown), so the input is compared with that
//! frame's source (not the previous input, so slow change cannot creep
//! through a run of holds), per 8x8 luma block, from the frame's
//! pre-analysis, which its analysis reuses: the test adds no pass over the
//! luma. No pixels of an input are kept for it (owner, 2026-12-02). Its luma
//! repeats in one of two ways:
//!
//! - **Exactly**: every block's sum and spread equal the last coded frame's,
//!   a test that costs nothing and rejects almost every changed frame, and
//!   the marks of its marked luma rows (a 64-bit hash of the samples of one
//!   8-line block row in four, `nc_analysis::row_marks`) equal that frame's
//!   too, since the statistics alone keep any permutation within a block (an
//!   alternating pattern swapped every frame was held as a still picture:
//!   AV1 Medium, review 2026-12-02).
//! - **Nearly** (`hold.near_*`, "Near repeats" below): no block's change
//!   from the picture shown's source, the scene's change pre-analysis
//!   measures against the reference slot (`nc_analysis::scene_change`, the
//!   2x2-mean half level of both), exceeds what the coder would represent.
//!   That screen averages, so opposite changes cancel in it (one-sample
//!   stripes inverting phase pass it, review 2026-12-05).
//!
//! An exact repeat is then confirmed sample by sample: the marks of all of
//! its luma rows and of all of both chroma planes, as the input stores them,
//! equal the picture shown's (`row_marks::luma_mark`, `chroma_mark`). The
//! free test reads one block row in four, and stripes inverting phase
//! inside a block row pass it (held under L1T3 and AV1 L2T1, review
//! 2026-12-05, round 2); a frame whose luma repeated and whose U went
//! 128 -> 190 was held and its colour frozen (review 2026-12-04). This needs
//! nothing but the two marks, so it holds under any structure.
//!
//! **Position-sensitive check.** No near repeat is held without it. It
//! needs the reconstruction shown, which only the reference slot the input
//! is analysed against can hold (`Analyzer::slot_holds_shown_source`): an
//! input predicted from an older frame (a layer pattern's place after a
//! top-layer frame, which refreshes no slot) or coded as a spatial layer (no
//! reconstruction is passed) is held only as an exact repeat. Where it can
//! be made, the input's full-resolution SAD against the reconstruction shown is taken
//! per 8x8 cell of each plane (`nc_analysis::residual_cells`) and compared
//! with the SAD the picture shown had against it when it was coded: no
//! cell may grow by more than the near bound per sample (luma; chroma
//! `hold.near_chroma`). A SAD sums
//! every sample's difference at its position, so nothing cancels: it sees
//! stripes inverting phase and colour moving within a cell; where the
//! coder lost the detail (a coarse step) the input's SAD stays the shown
//! frame's, as coding it again would leave it.
//!
//! What is kept of the picture shown is measured once it is coded and kept
//! (a dropped unit is never shown), and only while the next input could be
//! held (a repeat within `hold.recur_frames`): its two marks and, where its
//! reconstruction is at hand, its cell SADs. An input is measured only once its luma passed: content that never
//! repeats (any camera's noise) measures nothing. A repeat whose picture
//! shown was not measured is not held; it still counts for recurrence, so
//! the next repeat is compared; so does one that cannot be compared.
//!
//! **Near repeats.** Cameras and re-encoded uploads repeat frames with the
//! repeat's coding noise on it, not the same samples: on the 12 dev clips
//! with repeats (2026-12-05, H.264 medium at the benchmark's 500 kbps
//! rung, 1,790 frames), 594 input repeats, of which 39 exact (one clip);
//! the UCF CCTV and UGC repeats change a median 4-44 samples at most, on
//! 1-27 % of the 8x8 blocks, a half-level block mean by a median 0.4-3.5
//! (90th percentile 0.8-4.8), at sample steps of 18-180; frames that are
//! not repeats change some block's mean by 2 or more (10th percentile of
//! the largest block change 2.0-110). Held where every block's half-level
//! mean changes by at most `near_step_share` (1/8) of the current inter
//! level's sample step, and never more than `near_veto` (3), with every
//! cell's full-resolution SAD within that per sample (chroma: `near_chroma`,
//! 2) of the picture shown's: 548 of the 1,790 frames
//! (31 %) against 28 for exact repeats only, 0-8 per clip of them frames the
//! repeat audit did not count as repeats (changes under the bound); 1/4 of
//! the step held 25 such frames on one clip. The veto was 4 until a look at
//! the held frames found one real change under it: an object at the edge of
//! a CCTV picture moving a 6x2 patch by about 40 levels (UCF Shooting053,
//! input 8 at QP 39), a block change of 3.8; at 3 the 12 clips hold 14 fewer
//! frames. A cursor, a clock digit or a changed row moves its blocks' means
//! by more than the veto. Because the
//! comparison is always with the picture shown, a slow fade accumulates
//! until a block passes the bound and the frame is coded.
//!
//! A frame is held whole or not at all.
//!
//! **Recurrence.** Only a repeat source is held: a repeat counts when another
//! came at most `hold.recur_frames` input frames before it, so the first
//! repeat of a run is coded and an isolated one always is. Coding a repeat
//! costs a near-empty frame; holding one shifts rate control (its interval's
//! budget moves to the frames after it). Clips often duplicate their first
//! frame: holding that repeat right after the first key lost 0.6-6.3%
//! `J_real` on five of six such held-out clips (AV1, `broad_independent_v1`:
//! `cevo_indoor_night` -6.3%, `nyc_crowd` -3.8%), while the gains on repeat
//! sources (every 2nd or 4th frame) need every repeat after the first.
//!
//! **Refinement.** When the last key or high-quality frame (base layer,
//! cadence base) was coded much coarser than the current inter level (a
//! starved key, a rate dip), a frame is coded even if nothing moved: the
//! reuse term (`reuse.rs`) refines still content only in coded frames, and
//! holding would freeze the poor picture. Upper-layer and cadence frames are
//! coarser by design and do not count.
//!
//! **Spare-budget refinement** (`hold.refine_fullness`, rate control only).
//! A scene that becomes exactly still after motion (a webcam whose subject
//! stops or leaves) is otherwise held at the quality it had while it moved,
//! with the budget of every held frame unspent: the inter level does not
//! move while nothing is coded, so the coarser-key test above never fires
//! (scene-sanity 2026-11-22, the demo's waving-hand scene, 854x480 CBR
//! 400 kbps: the still room stayed at 35-37 dB luma for its 2.5 s, against
//! 42-43 dB with every frame coded, at 348-354 against 400 kbps). With it, a
//! repeat that would be held, and that repeats a repeat (the source has
//! stopped; a repeat source alternates new and repeated frames and keeps
//! its holds), is coded instead, as an ordinary inter frame
//! that rate control budgets (the held time's budget included) and the reuse
//! term refines, while the receiver's buffer is below that share of its
//! capacity, so the bits stay under the CBR ceiling. The first refinement
//! frames cost little: rate control lowers the inter level only as cheap
//! frames leave budget unspent, and over several frames. So refinement ends
//! after [`REFINE_PATIENCE`] refinement frames in a row each take under
//! [`REFINE_DONE_SHARE`] of an inter budget without the inter level getting
//! finer than the run's finest (the level floor or the quality cap reached;
//! the run's finest, so a level oscillating with the cadence does not count):
//! the repeats after them are held until a frame that is not a repeat is
//! coded. A refinement is planned at least one step finer than the picture
//! shown (`LevelEngine::refine_cap`): planned at the controller's ordinary
//! level, it was often coarser than the picture shown and coded as a
//! 17-byte skip that refined nothing (H.264 `meva_hospital_g301` 300k: 113
//! of 149 inputs).
//!
//! **Repeat frames** (`hold.code_skip`). Encoders that code every input
//! frame (the reference encoders of the benchmark procedure) are compared
//! with streams that carry one picture per input frame. With it on, a held
//! frame is coded instead as a repeat frame: an ordinary inter frame in the
//! structure (it takes a frame index, a layer place and a key-period place,
//! refreshes its reference slots and rate control charges its bits), every
//! block of which the backend codes as its skip at the zero vector on the
//! primary reference, with no residual (H.264 `P_Skip`, HEVC/VVC skip CUs,
//! AV1/AV2/VP9 skip blocks), at the largest leaf size, with the in-loop
//! filters off, so its picture is a copy of the reference and it costs the
//! codec's frame header plus a few bits a block. It is not analysed (a
//! copy needs no search, and the analysis the next inputs are compared with
//! stays the picture shown's), the adaptive structure observes it as the
//! still repeat it is (`MotionSignal::REPEAT_FRAME`: it keeps its place,
//! and a structure that took it for motion layered 2:1 sources, whose
//! repeats on layer-1 places are coded as frames), and its reference slots take the
//! reference's source levels (`Analyzer::repeat_refreshed`): the picture
//! shown is still the reference's source. A frame is coded as a
//! repeat only where its reference is the frame just before it (a flat
//! chain, or a layered frame one frame on from its reference) and intra
//! refresh is off; elsewhere the held frame is coded as usual, so the
//! decoder never shows an older picture. A repeat frame is not a
//! refinement frame: it leaves spare-budget refinement where it was.

use core::ops::Range;
use nc_analysis::preanalysis::PreAnalysis;
use nc_analysis::residual_cells::{CellSads, Slack};
use nc_analysis::row_marks::{chroma_mark, luma_mark};
use nc_analysis::scene_change::LEVEL_SAMPLES;
use nc_common::{Picture, RawFrame};
use nc_dsp::Dsp;

use crate::config::{EncoderConfig, TimingSignal};
use crate::params::HoldParams;
use crate::rate_control::api::HoldVerdict;

/// Share of an inter budget under which a refinement frame counts as having
/// nothing left to refine (module doc, "Spare-budget refinement"): a still
/// frame coded at the level it was already refined to is little more than
/// its skip flags.
const REFINE_DONE_SHARE: f64 = 0.1;
/// Cheap refinement frames in a row at an unchanged level that end
/// refinement (module doc): rate control's level follows unspent budget over
/// a few frames, and a cheap frame costs little more than its skip flags.
const REFINE_PATIENCE: u32 = 8;

/// Whether an encoder for `config` holds frames: `hold.enable`, unless the
/// stream signals a constant frame rate ([`TimingSignal::Constant`]), which
/// a frame left out would contradict.
#[must_use]
pub fn holds_frames(config: &EncoderConfig) -> bool {
    HoldParams::from_overrides(&config.params).enable >= 0.5
        && config.signal.timing != TimingSignal::Constant
}

/// The timing `config`'s headers signal, [`TimingSignal::Nominal`] resolved:
/// a constant rate unless frames may be held, whose gaps a constant picture
/// interval would contradict. Backends only see the resolved value.
#[must_use]
pub fn signalled_timing(config: &EncoderConfig) -> TimingSignal {
    match config.signal.timing {
        TimingSignal::Nominal if holds_frames(config) => TimingSignal::Variable,
        TimingSignal::Nominal => TimingSignal::Constant,
        timing => timing,
    }
}

/// When frames are held (`hold.*` parameters), and the input frames since
/// the last repeat.
#[derive(Debug, Clone)]
pub(crate) struct FrameHold {
    /// Largest ratio of the last key or high-quality frame's step to the
    /// current one.
    coarser_ratio: f64,
    /// Most input frames from one repeat to the next for the second to be
    /// held.
    recur_frames: u32,
    /// Input frames since the last repeat (`None` before the first).
    since_repeat: Option<u32>,
    /// Buffer fullness below which a held repeat is coded as a refinement
    /// (`hold.refine_fullness`; 0: never).
    refine_fullness: f64,
    /// Whether the last refinement frame still gained (or none was coded
    /// since the last frame that was not a repeat).
    refine_gaining: bool,
    /// Whether the frame being coded is a held repeat coded as a refinement.
    refining: bool,
    /// Whether the last input repeated the one before it too (a still
    /// source, not a repeat source alternating new and repeated frames).
    still_run: bool,
    /// A camera can repeat twice or more between exposures. Keep recent
    /// repeat lengths to distinguish that cadence from a stopped picture.
    repeat_history: Option<RepeatHistory>,
    /// The finest inter level of the run's refinement frames (`None`: none
    /// yet): a refinement counts as gaining only past it, so a level that
    /// oscillates with the cadence does not re-arm refinement.
    refine_level: Option<u32>,
    /// Cheap refinement frames in a row without a new finest level.
    refine_idle: u32,
    /// What a held frame becomes (`hold.code_skip`).
    held_as: HeldAs,
    /// How far a near-repeat may differ (`hold.near_*`).
    near: NearBounds,
    /// What the inputs are compared with of the picture shown, where it was
    /// measured ([`FrameHold::shown_coded`]).
    shown: Option<Shown>,
}

/// What is kept of the picture shown (the last frame coded from its own
/// input) for the next inputs' comparison: no pixels (module doc,
/// "Decision").
#[derive(Debug, Clone)]
struct Shown {
    /// The marks of all of its luma and all of its chroma
    /// (`row_marks::luma_mark`, `row_marks::chroma_mark`): an exact repeat
    /// holds only with both equal.
    marks: (u64, u64),
    /// Its cell SADs against its own reconstruction, where near repeats are
    /// tested (`nc_analysis::residual_cells`).
    sads: Option<CellSads>,
}

/// How far a near-repeat may differ from the picture shown (module doc,
/// "Near repeats").
#[derive(Debug, Clone, Copy)]
struct NearBounds {
    /// Largest half-level block mean change, as a share of the sample step.
    step_share: f64,
    /// Largest half-level block mean change, at any step.
    veto: f64,
    /// Largest growth of a chroma cell's SAD against the reconstruction
    /// shown, per sample.
    chroma: f64,
}

/// What a held frame becomes in the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeldAs {
    /// Nothing is sent.
    Nothing,
    /// A repeat frame (module doc, "Repeat frames").
    Repeat,
}

#[derive(Clone, Debug, Default)]
struct RepeatHistory {
    current: u32,
    previous: [u32; 2],
}

impl RepeatHistory {
    fn update(&mut self, repeated: bool, recurrence_limit: u32) -> bool {
        if repeated {
            self.current = self.current.saturating_add(1);
        } else {
            // A long still is not a camera cadence. Keep the wait bounded
            // by the interval in which this hold policy recognises repeats.
            self.previous = [self.previous[1], self.current.min(recurrence_limit)];
            self.current = 0;
        }
        self.current > self.previous[0].max(self.previous[1])
    }
}

impl FrameHold {
    /// The hold policy of `config`, or `None` when it holds no frames.
    pub fn new(config: &EncoderConfig) -> Option<Self> {
        let params = HoldParams::from_overrides(&config.params);
        holds_frames(config).then(|| Self {
            coarser_ratio: f64::from(params.refine_octaves).exp2(),
            // The range [0, 64] makes the cast exact.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            recur_frames: params.recur_frames.round() as u32,
            since_repeat: None,
            refine_fullness: f64::from(params.refine_fullness),
            refine_gaining: true,
            refining: false,
            still_run: false,
            repeat_history: (params.refine_after_cadence >= 0.5).then(RepeatHistory::default),
            refine_level: None,
            refine_idle: 0,
            held_as: if params.code_skip >= 0.5 {
                HeldAs::Repeat
            } else {
                HeldAs::Nothing
            },
            near: NearBounds {
                step_share: f64::from(params.near_step_share),
                veto: f64::from(params.near_veto),
                chroma: f64::from(params.near_chroma),
            },
            shown: None,
        })
    }

    /// Whether a held frame is coded as a repeat frame instead of sending
    /// nothing (module doc, "Repeat frames").
    pub fn emits_repeats(&self) -> bool {
        self.held_as == HeldAs::Repeat
    }

    /// Whether a repeat that [`Self::holds`] is coded instead as a
    /// refinement frame, at the receiver's buffer `fullness` (share of its
    /// capacity; `None` without rate control): module doc, "Spare-budget
    /// refinement". Call once per held repeat, before it is coded or held.
    pub fn refine_instead(&mut self, fullness: Option<f64>) -> bool {
        self.refining = self.still_run
            && self.refine_gaining
            && fullness.is_some_and(|f| f < self.refine_fullness);
        self.refining
    }

    /// Note a coded frame: its bits as a share of an inter budget and rate
    /// control's inter level for it. A frame that is not a refinement
    /// re-arms refinement; [`REFINE_PATIENCE`] cheap refinements in a row at
    /// an unchanged level end it.
    pub fn coded(&mut self, budget_share: f64, level: Option<u32>) {
        if self.refining {
            let finer = match (level, self.refine_level) {
                (Some(now), Some(finest)) => now < finest,
                _ => true,
            };
            let idle = budget_share < REFINE_DONE_SHARE && !finer;
            self.refine_idle = if idle { self.refine_idle + 1 } else { 0 };
            self.refine_gaining = self.refine_idle < REFINE_PATIENCE;
            self.refine_level = match (level, self.refine_level) {
                (Some(now), Some(finest)) => Some(now.min(finest)),
                (now, finest) => now.or(finest),
            };
        } else {
            self.refine_gaining = true;
            self.refine_level = None;
            self.refine_idle = 0;
        }
        self.refining = false;
    }

    /// Whether to hold an input frame, given how it repeats the picture shown
    /// ([`decide`]): only a repeat that recurs (module doc, "Recurrence"); a
    /// repeat that was not compared counts for recurrence only. Call once per
    /// input frame.
    pub fn holds(&mut self, repeat: Repeat) -> bool {
        let repeated = repeat != Repeat::No;
        let since = self.since_repeat.map(|n| n.saturating_add(1));
        self.since_repeat = if repeated { Some(0) } else { since };
        // A repeat right after a repeat: the source has stopped (a repeat
        // source alternates new and repeated frames).
        let exceeds_cadence = self
            .repeat_history
            .as_mut()
            .is_none_or(|history| history.update(repeated, self.recur_frames));
        self.still_run = repeated && since == Some(1) && exceeds_cadence;
        repeat == Repeat::Same && since.is_some_and(|n| n <= self.recur_frames)
    }

    /// Whether a frame coded now needs measuring as the picture shown: the
    /// next input would be held if it repeats it ([`Self::holds`] after this
    /// input's call).
    #[must_use]
    pub fn next_may_hold(&self) -> bool {
        self.since_repeat
            .is_some_and(|n| n.saturating_add(1) <= self.recur_frames)
    }

    /// A frame coded from its own input (not a repeat frame), `frame`, has
    /// been coded and is shown: what the next inputs compare with is
    /// measured from it where they may be held: its chroma mark and its cell
    /// SADs against its reconstruction `recon` (`None`: none, and no input
    /// is held against it). Call only once its unit is kept (a dropped unit
    /// is never shown).
    pub fn shown_coded(&mut self, dsp: &Dsp, frame: RawFrame<'_>, recon: Option<&Picture>) {
        self.shown = self.next_may_hold().then(|| Shown {
            marks: marks(frame),
            sads: recon.map(|recon| CellSads::of(dsp, frame, recon)),
        });
    }

    /// The luma test of the next input, at the current inter level's and the
    /// last key or high-quality frame's quantizer `steps` (sample units),
    /// where the reference slot its pre-analysis measures against holds the
    /// picture shown's source (`near_measured`): fed the input's
    /// pre-analysis strip by strip ([`LumaProbe::rows`]).
    #[must_use]
    pub fn luma_probe(&self, steps: (f64, f64), near_measured: bool) -> LumaProbe {
        let may = self.may_repeat(steps);
        let near = (may && near_measured && self.near.step_share > 0.)
            .then(|| self.near_block_sad(steps.0));
        LumaProbe { exact: may, near }
    }

    /// The largest scene change (level SAD) of an 8x8 block of a near-repeat
    /// at sample step `step` (module doc, "Near repeats").
    fn near_block_sad(&self, step: f64) -> u64 {
        let mean = (step * self.near.step_share).min(self.near.veto);
        // Non-negative and at most 64 x 16: the cast is exact after floor.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let sad = (mean * f64::from(LEVEL_SAMPLES)).floor() as u64;
        sad
    }

    /// The quantizer steps' test alone: a last frame much coarser than the
    /// current level is refined, never held.
    #[must_use]
    pub fn may_repeat(&self, (step, last_step): (f64, f64)) -> bool {
        last_step <= step * self.coarser_ratio
    }

    /// The exact block test over block rows `rows` of `next` against the last
    /// coded frame's pre-analysis: equal block statistics and equal row marks
    /// (module doc, "Decision").
    pub fn rows_repeat(next: &PreAnalysis, last: &PreAnalysis, rows: Range<usize>) -> bool {
        // A picture of another shape repeats nothing, even one of the same
        // area.
        let shape = |pre: &PreAnalysis| (pre.cols(), pre.rows());
        shape(last) == shape(next)
            && next
                .row_moments(rows.clone())
                .zip(last.row_moments(rows.clone()))
                .all(|(ours, theirs)| ours == theirs)
            && next
                .row_marks
                .as_ref()
                .zip(last.row_marks.as_ref())
                .is_some_and(|(ours, theirs)| ours.equal_over(theirs, rows))
    }
}

/// Frame hold's luma test of one input ([`FrameHold::luma_probe`]): exact or
/// near, whichever still holds as its pre-analysis is measured. Frame hold
/// reads the pre-analysis as it is measured and stops at the first block
/// that rules out both (`Analyzer::pre_analyze_source_while`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LumaProbe {
    /// The rows so far repeat the last coded frame's exactly.
    exact: bool,
    /// The largest block change of a near-repeat, while the rows so far are
    /// within it (`None`: not, or not measured).
    near: Option<u64>,
}

impl LumaProbe {
    /// Note block rows `rows` of `next` (the last coded frame's pre-analysis
    /// is `last`): whether the luma may still repeat.
    pub fn rows(
        &mut self,
        next: &PreAnalysis,
        last: Option<&PreAnalysis>,
        rows: Range<usize>,
    ) -> bool {
        self.exact =
            self.exact && last.is_some_and(|pre| FrameHold::rows_repeat(next, pre, rows.clone()));
        self.near = self.near.filter(|&bound| {
            // Scene: did any block of these rows change from the picture
            // shown by more than the coder would represent?
            next.scene()
                .largest_change(rows)
                .is_some_and(|change| change.level() <= bound)
        });
        self.repeats()
    }

    /// Whether the near test is measured (before any rows: whether a luma
    /// that fails is outside the near bound, not merely not exact).
    #[must_use]
    pub fn tests_near(&self) -> bool {
        self.near.is_some()
    }

    /// Whether the luma repeats the picture shown, exactly or nearly.
    #[must_use]
    pub fn repeats(&self) -> bool {
        self.exact || self.near.is_some()
    }

    /// The most a full-resolution sample may differ for the near test
    /// ([`CellSads::exceeds`]): the half-level bound, per sample.
    fn near_per_sample(&self) -> Option<f64> {
        self.near.map(|sad| sad as f64 / f64::from(LEVEL_SAMPLES))
    }
}

/// How an input repeats the picture shown (module doc, "Decision").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Repeat {
    /// It differs.
    No,
    /// Its luma repeats; nothing else was compared (the picture shown was
    /// not measured).
    LumaOnly,
    /// Showing the picture shown instead changes nothing the coder would
    /// represent.
    Same,
}

/// The marks of all of `frame`'s luma and of all of its chroma.
fn marks(frame: RawFrame<'_>) -> (u64, u64) {
    (luma_mark(&frame.luma()), chroma_mark(frame.stored_chroma()))
}

/// Frame hold's decision on the begun input `frame`, whose luma test is
/// `probe` (`luma`: it passed over every row), with the reconstruction shown
/// `recon` (`None` where its reference slot does not hold it) and the
/// receiver's buffer at `fullness` (`None` without rate control): whether it
/// is held, and if not, which test coded it (module doc, "Decision"; the
/// quantizer steps' test is the caller's, [`FrameHold::may_repeat`]).
pub(crate) fn decide(
    (hold, dsp): (&mut FrameHold, &Dsp),
    frame: RawFrame<'_>,
    (probe, luma): (LumaProbe, bool),
    recon: Option<&Picture>,
    fullness: Option<f64>,
) -> HoldVerdict {
    let mut near_failed = false;
    let repeat = match hold.shown.as_ref() {
        _ if !luma => Repeat::No,
        None => Repeat::LumaOnly,
        Some(shown) => {
            // An exact repeat: every sample of the luma and the chroma
            // (marks of every row), whatever the reconstruction shown.
            let exact = probe.exact && marks(frame) == shown.marks;
            // A near one: each cell no worse against the reconstruction
            // shown than the picture shown was, within the near bound
            // (`None`: the reconstruction shown is not at hand).
            let near = probe.near_per_sample().and_then(|luma| {
                let (recon, sads) = recon.zip(shown.sads.as_ref())?;
                let slack = Slack {
                    luma,
                    chroma: hold.near.chroma,
                };
                Some(!CellSads::of(dsp, frame, recon).exceeds(sads, slack))
            });
            near_failed = near == Some(false);
            if exact || near == Some(true) {
                Repeat::Same
            } else if near.is_none() && probe.near.is_some() {
                // Luma near but not comparable: it counts for recurrence
                // only (no evidence, no hold).
                Repeat::LumaOnly
            } else {
                Repeat::No
            }
        }
    };
    // In this order: `refine_instead` updates its state only for a held input.
    if !hold.holds(repeat) {
        return match repeat {
            Repeat::Same => HoldVerdict::Recurrence,
            Repeat::LumaOnly => HoldVerdict::NotComparable,
            Repeat::No if near_failed => HoldVerdict::NearExceeded,
            Repeat::No => HoldVerdict::Changed,
        };
    }
    if hold.refine_instead(fullness) {
        HoldVerdict::Refinement
    } else {
        HoldVerdict::Held
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Codec, FrameRate, StreamSignal};
    use crate::params::ParamOverrides;
    use nc_analysis::grid::Grid;
    use nc_analysis::preanalysis::BlockStats;
    use nc_analysis::row_marks::RowMarks;
    use nc_common::PlaneIndex;

    fn config(timing: TimingSignal) -> EncoderConfig {
        EncoderConfig {
            codec: Codec::H264,
            width: 64,
            height: 64,
            frame_rate: FrameRate { num: 30, den: 1 },
            quantizer: 30,
            intra_period: 30,
            temporal_layers: 1,
            block_log2: 4,
            key_qp_offset: None,
            signal: StreamSignal {
                timing,
                ..StreamSignal::default()
            },
            params: ParamOverrides::default(),
        }
    }

    fn policy() -> FrameHold {
        FrameHold::new(&config(TimingSignal::Nominal)).unwrap()
    }

    /// A one-row pre-analysis of blocks with these SADs and sums.
    fn pre(blocks: &[(u16, u16)]) -> PreAnalysis {
        let cells = blocks
            .iter()
            .map(|&(sad, sum)| BlockStats::new(sum, 0, Some(sad), false))
            .collect();
        PreAnalysis::from_blocks(Grid::from_cells(blocks.len(), 1, cells), 0.)
    }

    #[test]
    fn a_constant_rate_stream_holds_nothing() {
        assert!(holds_frames(&config(TimingSignal::Variable)));
        assert!(!holds_frames(&config(TimingSignal::Constant)));
        let mut off = config(TimingSignal::Nominal);
        off.params = ParamOverrides::default().coding_every_frame();
        assert!(!holds_frames(&off));
    }

    #[test]
    fn nominal_timing_is_constant_unless_frames_are_held() {
        let mut off = config(TimingSignal::Nominal);
        off.params = ParamOverrides::default().coding_every_frame();
        assert_eq!(signalled_timing(&off), TimingSignal::Constant);
        let mut on = config(TimingSignal::Nominal);
        on.params.set("hold.enable", 1.0);
        assert_eq!(signalled_timing(&on), TimingSignal::Variable);
        on.signal.timing = TimingSignal::Constant;
        assert_eq!(signalled_timing(&on), TimingSignal::Constant);
    }

    /// The exact luma test of `next` against `last` at equal steps.
    fn exact(next: &PreAnalysis, last: &PreAnalysis) -> bool {
        let mut probe = policy().luma_probe((16., 16.), false);
        probe.rows(next, Some(last), 0..next.rows())
    }

    #[test]
    fn exact_luma_repeats_need_equal_statistics_and_marks() {
        let marked = |blocks: &[(u16, u16)], mark: Option<u64>| {
            let mut pre = pre(blocks);
            pre.row_marks = mark.map(|mark| RowMarks::new(vec![mark]));
            pre
        };
        let last = marked(&[(0, 100), (0, 200)], Some(7));
        assert!(exact(&marked(&[(500, 100), (500, 200)], Some(7)), &last));
        assert!(!exact(&marked(&[(0, 100), (0, 201)], Some(7)), &last));
        // Equal statistics with different samples (a permutation within
        // each block) are not a repeat.
        assert!(!exact(&marked(&[(500, 100), (500, 200)], Some(8)), &last));
        // Nor is a frame whose rows were not marked.
        assert!(!exact(&marked(&[(500, 100), (500, 200)], None), &last));
    }

    #[test]
    fn the_near_bound_follows_the_step_up_to_the_veto() {
        let hold = policy();
        // An eighth of the step in half-level mean, 16 level samples a block.
        assert_eq!(hold.near_block_sad(16.), 32);
        assert_eq!(hold.near_block_sad(24.), 48);
        assert_eq!(hold.near_block_sad(1000.), 48, "the veto: a mean of 3");
        // Off, or not measured against the picture shown: exact only.
        assert!(hold.luma_probe((16., 16.), true).near.is_some());
        assert!(hold.luma_probe((16., 16.), false).near.is_none());
        let mut off = config(TimingSignal::Nominal);
        off.params.set("hold.near_step_share", 0.);
        let off = FrameHold::new(&off).unwrap();
        assert!(off.luma_probe((16., 16.), true).near.is_none());
    }

    /// A 16x16 picture of mid-grey luma and chroma planes `u` and `v`.
    fn picture(u: u8, v: u8) -> Picture {
        let mut picture = Picture::new(16, 16, 0).unwrap();
        for (plane, value) in [(PlaneIndex::Y, 100), (PlaneIndex::U, u), (PlaneIndex::V, v)] {
            let mut view = picture.plane_mut(plane).view_mut();
            for y in 0..view.height() {
                view.row_mut(y).fill(value);
            }
        }
        picture
    }

    /// Whether an input `frame` whose luma passed `probe` is held after the
    /// picture `shown` was coded (with recurrence satisfied).
    fn held_after(shown: &Picture, frame: &Picture, probe: LumaProbe) -> bool {
        let mut hold = policy();
        hold.holds(Repeat::Same);
        let dsp = Dsp::new();
        hold.shown_coded(&dsp, RawFrame::from_picture(shown), Some(shown));
        decide(
            (&mut hold, &dsp),
            RawFrame::from_picture(frame),
            (probe, true),
            Some(shown),
            None,
        ) == HoldVerdict::Held
    }

    #[test]
    fn a_luma_repeat_holds_only_with_the_same_chroma() {
        let shown = picture(128, 128);
        let exact = LumaProbe {
            exact: true,
            near: None,
        };
        assert!(held_after(&shown, &picture(128, 128), exact));
        // An exact luma repeat needs the exact chroma.
        assert!(!held_after(&shown, &picture(129, 128), exact));
        // A near one may differ within the chroma slack (2 a sample).
        let near = LumaProbe {
            exact: false,
            near: Some(16),
        };
        assert!(held_after(&shown, &picture(129, 127), near));
        assert!(
            !held_after(&shown, &picture(190, 128), near),
            "a colour step"
        );
        // A picture shown that was not measured: the input is not compared;
        // it counts for recurrence, never holds, and asks for the coded
        // frame's measurement.
        let mut hold = policy();
        assert!(!hold.next_may_hold());
        assert!(!hold.holds(Repeat::LumaOnly));
        assert!(hold.next_may_hold());
        assert!(!hold.holds(Repeat::LumaOnly));
        assert!(hold.holds(Repeat::Same));
    }

    #[test]
    fn only_recurring_repeats_hold() {
        let mut hold = policy();
        // An isolated repeat (a duplicated first frame) is coded.
        assert!(!hold.holds(Repeat::Same));
        for _ in 0..8 {
            assert!(!hold.holds(Repeat::No));
        }
        assert!(!hold.holds(Repeat::Same));
        // A repeat within `recur_frames` inputs of the last one is held.
        for _ in 0..7 {
            assert!(!hold.holds(Repeat::No));
        }
        assert!(hold.holds(Repeat::Same));
        assert!(!hold.holds(Repeat::No));
        assert!(hold.holds(Repeat::Same));
    }

    #[test]
    fn ordinary_camera_repeats_do_not_spend_the_still_refinement() {
        let mut on = config(TimingSignal::Nominal);
        on.params.set("hold.refine_after_cadence", 1.);
        let mut hold = FrameHold::new(&on).unwrap();
        for length in [2, 1, 2, 1] {
            hold.holds(Repeat::No);
            for _ in 0..length {
                hold.holds(Repeat::Same);
            }
        }
        hold.holds(Repeat::No);
        for _ in 0..2 {
            assert!(hold.holds(Repeat::Same));
            assert!(!hold.refine_instead(Some(0.)));
        }
        assert!(hold.holds(Repeat::Same));
        assert!(hold.refine_instead(Some(0.)));
    }

    #[test]
    fn spare_budget_refinement_codes_repeats_until_they_stop_gaining() {
        assert!(!policy().refine_instead(Some(0.)), "off by default");
        let mut on = config(TimingSignal::Nominal);
        on.params.set("hold.refine_fullness", 0.5);
        let mut hold = FrameHold::new(&on).unwrap();
        // A repeat source (every other input) keeps its holds.
        hold.holds(Repeat::Same);
        hold.holds(Repeat::No);
        assert!(hold.holds(Repeat::Same));
        assert!(!hold.refine_instead(Some(0.2)), "a repeat source is held");
        // A still source: a repeat of a repeat.
        assert!(hold.holds(Repeat::Same));
        assert!(!hold.refine_instead(Some(0.5)), "the buffer has no room");
        assert!(
            !hold.refine_instead(None),
            "fixed QP has no budget to spend"
        );
        assert!(hold.refine_instead(Some(0.2)));
        hold.coded(0.05, Some(40));
        assert!(
            hold.refine_instead(Some(0.2)),
            "the first refinement starts a run"
        );
        hold.coded(0.05, Some(38));
        assert!(
            hold.refine_instead(Some(0.2)),
            "cheap, but the level got finer"
        );
        hold.coded(0.4, Some(38));
        assert!(hold.refine_instead(Some(0.2)), "still spending");
        for _ in 1..REFINE_PATIENCE {
            hold.coded(0.05, Some(38));
            assert!(
                hold.refine_instead(Some(0.2)),
                "patient while cheap at one level"
            );
        }
        hold.coded(0.05, Some(38));
        assert!(
            !hold.refine_instead(Some(0.2)),
            "cheap at an unchanged level: done"
        );
        hold.coded(0.05, Some(38));
        assert!(hold.refine_instead(Some(0.2)), "a coded change re-arms it");
    }

    /// A level oscillating with the cadence is no progress: cheap refinements
    /// end after [`REFINE_PATIENCE`] without a new finest level (H.264
    /// `meva_hospital_g301` 300k: 20.0 / 22.4 / 17.8 sample steps re-armed
    /// refinement on every dip).
    #[test]
    fn an_oscillating_level_does_not_re_arm_refinement() {
        let mut on = config(TimingSignal::Nominal);
        on.params.set("hold.refine_fullness", 0.5);
        let mut hold = FrameHold::new(&on).unwrap();
        hold.holds(Repeat::Same);
        hold.holds(Repeat::Same);
        assert!(hold.refine_instead(Some(0.2)));
        hold.coded(0.05, Some(36));
        let mut refinements = 0;
        for level in [38, 36]
            .into_iter()
            .cycle()
            .take(4 * REFINE_PATIENCE as usize)
        {
            if !hold.refine_instead(Some(0.2)) {
                break;
            }
            refinements += 1;
            hold.coded(0.05, Some(level));
        }
        assert_eq!(refinements, REFINE_PATIENCE);
    }

    #[test]
    fn a_much_coarser_last_frame_is_coded_to_be_refined() {
        let mut same = pre(&[(0, 100)]);
        same.row_marks = Some(RowMarks::new(vec![7]));
        let repeats = |steps| {
            let mut probe = policy().luma_probe(steps, true);
            probe.rows(&same, Some(&same), 0..1)
        };
        assert!(repeats((10., 20.)));
        assert!(!repeats((10., 20.5)));
    }
}
