//! The skip test: before any search or mode decision, a block is asked
//! whether the codec's skip candidate leaves a residual the frame
//! quantizer codes as nothing, and where it does it is coded as that skip.
//!
//! One test decides an offered block for every codec (`static_test.rs`),
//! at the vector of the codec's cheapest skip syntax
//! (`CodecBackend::skip_vector`), against bounds derived from the codec's
//! dead zones (`CodecBackend::static_sad_limits`). The codec supplies that
//! vector, its prediction where the candidate is not a whole-sample copy
//! (`CodecBackend::predict_at`), its dead zones and its skip syntax
//! (`CodecBackend::arm_skip`), nothing else: the acceptance and the
//! reconstruction are here. The static background is the zero candidate:
//! a block pre-analysis marks static, at the preset's scale
//! (`decision.static_skip`, 0 = off).
//!
//! # The early test
//!
//! With `decision.early_skip` the same test is offered before any
//! other work on a block, as real-time encoders test the skip first: to a
//! whole superblock before its partition plan and mode decision
//! (`settle_superblock`, the settled squares the planner reads), and to a
//! leaf before its decision (not where the refined fast path is on,
//! `decision.refined_skip`: its test replaces this one, `early_offer`).
//! The levels, cheapest first:
//!
//! 1. Free, from the analysis: pre-analysis marks every cell static, or
//!    the analysis motion search bypassed the block's superblock on its
//!    zero-vector SAD (`SbSearch::Static`) while the camera is still.
//!    Anything else is not offered and pays nothing.
//! 2. Free where the analysis measured the picture the block predicts
//!    from: a luma cell far over the bounds rejects the block, and luma
//!    cells all within the accept gate pass its luma
//!    (`static_test::cell_rejects`, `cell_accepts`).
//! 3. The frequencies: the block is accepted when the DC and AC of each
//!    cell's residual, downscaled 2:1 and Walsh-Hadamard transformed, are
//!    within `decision.early_skip` dead zones of the quantizer
//!    (`static_test::frequencies_within`), a row of cells per kernel call,
//!    stopping at the first row over it. No SAD decides an early offer;
//!    the static background's own test (`decision.static_skip`, with the
//!    early test off) is the 4x4 SADs of the residual against the codec's
//!    bounds (`static_test::within_limits`).
//!
//! An accepted superblock is settled (`settled_squares.rs`): the planner
//! makes it the codec's largest leaves with nothing measured, and each
//! takes the skip at the candidate, its reconstruction the prediction the
//! test read: no candidate ranking, no second prediction, transform or
//! quantisation.
//!
//! # The candidate
//!
//! The block is tested at the vector of the codec's cheapest skip syntax
//! ([`CodecBackend::skip_vector`]: HEVC and VVC merge candidate 0, AV1,
//! VP9 and AV2 the nearest vector), as openh264 tests `P_Skip` at its
//! predicted vector before its motion search (`WelsMdInterJudgePskip`,
//! `WelsMdPSkipEnc`; BSD-2-Clause, flow only, `THIRD_PARTY.md`): a test of
//! the zero vector where the candidate moves accepted blocks the full
//! decision codes as residual-free skips at the candidate, and those
//! carried nearly all the loss (offline replay, 2026-12-03: on a crowd
//! clip 0.32 % of the frames' J at the zero vector against 0.05 % at the
//! candidate). A whole-sample candidate is read in the reference at its
//! displacement (`static_test::Displacement`); any other is predicted by
//! the codec into the reconstruction ([`CodecBackend::predict_at`]), luma
//! first. The static case is the zero candidate: its free gate is the
//! scene's (static flag, search bypass on a still camera); a moving
//! candidate's is the analysis vector agreeing with it to within a sample.

use super::search_seeds::{square_search_sad, square_search_vector};
use super::{Encoder, FrameInputs};
use crate::backend::{BlockDecision, CodecBackend, PredictionMode, SkipPlanes};
use crate::coded_blocks::{Carry, CarrySource, CodedBlock, Survival};
use crate::decision::{
    PRE_ANALYSIS_BLOCK_LOG2, chroma_maxima, is_static, leaf_extent, luma_verdict, refined_static,
};
use crate::mv::{MV_UNITS_PER_SAMPLE, Mv};
use crate::noise_skip::camera_is_still;
use crate::partition::Block;
use crate::refresh::RefreshWindow;
use crate::static_test::{self, Displacement};
use crate::still_skip::{AcceptedSkip, copy_skip_prediction};
use nc_analysis::motion::{SB, SbSearch, SbStats};
use nc_analysis::{Residual, Scene};
use nc_common::{Picture, Source};

/// The scale of the codec's SAD bounds the early test's free levels read:
/// the codec's own bounds (the accept gate is on them).
const EARLY_SAD_SCALE: f32 = 1.0;

/// The 4x4 luma SAD past which the refined fast path leaves a block to the
/// ordinary offers, and up to which it accepts one: the early test's reject
/// bound (`EARLY_REJECT_SCALE` times the codec's 4x4 bound `luma`), past
/// which that test refuses a cell unread.
///
/// What is guaranteed: an accepted block is a true copy of the reference
/// (`P_Skip` at zero), every 8x8 cell is refined at the coding's step, and
/// no 4x4's residual SAD is over 3 bounds. What is not: that the ordinary
/// coder would code nothing there. A 4x4 between 1 and 3 bounds can hold a
/// coefficient the quantizer keeps (review, 2026-12-05: at H.264 QP 24,
/// bound 20, a row [+25, 0, 0, -25] has SAD 50 and an (1, 1) coefficient
/// that quantises to 2; a local contrast change can stay uncoded while the
/// cell stays refined; `tests`, `a_refined_copy_leaves_no_4x4_over_three_
/// bounds_and_may_leave_one_under`). Measured (fast loops, H.264 veryfast,
/// 16 clips, instructions, against this): at 1 bound (chroma at 1) dJ
/// +0.13 %, instructions +12.68 %, score +4.55 [+1.09, +8.08]; at 2 bounds
/// +0.05 %, +4.70 %, +1.68 [+0.27, +3.26]: the tighter bounds cost clearly
/// and gain nothing pooled. Follow-up: an exact check of the 4x4s between 1
/// and 3 bounds by the codec's own quantiser (a `CodecBackend` hook).
pub(super) fn hot_4x4_bound(luma: u32) -> u32 {
    (luma as f32 * EARLY_REJECT_SCALE) as u32
}

/// The scale of the codec's SAD bounds past which a luma cell rejects an
/// early offer unread (`static_test::cell_rejects`: four 4x4 bounds of
/// this scale a cell). Cost only: see [`Encoder::samples_within`].
const EARLY_REJECT_SCALE: f32 = 3.0;

/// What a block is tested against, in multiples of the codec's bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
struct StaticScales {
    /// `[luma, chroma]` scales of the SAD bounds: the SAD form's bounds,
    /// or the frequency form's accept gate.
    sad: [f32; 2],
    /// The frequency form (an early offer): the dead zones the block's
    /// low frequencies must lie within (`decision.early_skip`,
    /// `static_test::frequencies_within`). `None`: the SAD form.
    frequencies: Option<f32>,
}

/// The skip candidate a block is tested at ([`Encoder::skip_candidate`]).
#[derive(Debug, Clone, Copy)]
struct SkipCandidate {
    /// The vector of the codec's cheapest skip syntax for the block.
    vector: Mv,
    /// Where its prediction is read in the reference, for a whole-sample
    /// copy; `None`: the codec predicts it (`CodecBackend::predict_at`).
    at: Option<Displacement>,
    /// Whether the early test's gate offers the block.
    early: bool,
    /// For a moving candidate: the analysis search's luma SAD of the block
    /// at its own vector, which the candidate's must not exceed
    /// ([`Encoder::found_better`]).
    found_sad: Option<u32>,
}

/// The bounds a block is tested against ([`StaticScales`] of the codec's).
#[derive(Debug, Clone, Copy)]
struct StaticBounds {
    /// The SAD bounds (`[luma 4x4, chroma 4x4, chroma DC]`).
    sad: [u32; 3],
    /// The band: the SAD bounds of its reject level and the dead zones
    /// the block's low frequencies are held to.
    band: Option<static_test::Band>,
}

/// The early static test's state over one coding: the free level of the
/// frame, and the verdict on the superblock being coded.
#[derive(Debug, Default)]
pub(super) struct EarlyStatic {
    /// Per analysis superblock, raster order: whether the analysis motion
    /// search bypassed it on its zero-vector SAD (no search: the zero
    /// vector). Empty on a frame with no motion analysis or a moving
    /// camera.
    bypassed: Vec<bool>,
    /// Analysis superblock columns of `bypassed`.
    columns: usize,
    /// The superblock the test declined: the same block as one leaf is
    /// not tested a second time.
    declined: Option<Block>,
    /// The superblock a skip-run join (`skip_run.rs`) declined at a zero
    /// candidate, handed to its walk as [`Self::declined`] by
    /// [`Self::begin_superblock`], which the walk of that superblock
    /// always calls next.
    run_declined: Option<Block>,
    /// The bounds last derived for the SAD form and for the frequency
    /// form, with the scales and frame quantizer they are for: they change with the frame and the settings class, not
    /// with the block (derived per macroblock they were 0.24 M
    /// instructions of an H.264 veryfast base frame, callgrind).
    bounds: [Option<(StaticScales, u32, Option<StaticBounds>)>; 2],
    /// Whether the frame's camera is still: the refined fast path, like
    /// the early test, offers nothing on a moving camera.
    still_camera: bool,
    /// The refined skip's limits last derived, with the codec's bounds and
    /// the chroma scale they are for: they change with the block's
    /// quantizer, not per block, so they are not rebuilt on every call.
    refined_limits: Option<([u32; 3], f32, [u32; 3])>,
    /// The refined decision (`decision::refined_static`) of the superblock
    /// being coded, asked once as its offers begin and read again by its
    /// leaf (an H.264 macroblock is both): the neighbour reads cost a static
    /// clip's T0 frame 0.44 M instructions each time they were asked
    /// (`frame_cost`, H.264 veryfast, otw283, ce47a1301). Forgotten as a
    /// coding starts; a skip run's flush does not change it (its members
    /// already counted as copies, `decision::refined_static`).
    refined: Option<(Block, bool)>,
}

impl EarlyStatic {
    /// Remember superblock `sb`'s refined decision `refined`.
    #[inline]
    pub(super) fn note_refined(&mut self, sb: Block, refined: bool) {
        self.refined = Some((sb, refined));
    }

    /// Forget the remembered refined decision ([`Self::note_refined`]).
    #[inline]
    pub(super) fn forget_refined(&mut self) {
        self.refined = None;
    }

    /// The remembered refined decision of `node`, where it is the one noted.
    #[inline]
    fn refined_of(&self, node: &Block) -> Option<bool> {
        self.refined
            .filter(|(block, _)| block == node)
            .map(|(_, refined)| refined)
    }

    /// Forget the bounds derived from the codec's settings
    /// (`bounds`, `refined_limits`): a settings class switch
    /// can change the codec's dead zones and quantizers under keys that
    /// compare equal (correctness review, 2026-12-04: a light class's
    /// permissive bound inherited by a regular block copied a block its own
    /// settings would code).
    #[inline]
    fn forget_bounds(&mut self) {
        self.bounds = [None; 2];
        self.refined_limits = None;
    }

    /// Read the free level of a frame from its motion analysis (pictures
    /// of `dimensions`), once: asked per macroblock it cost H.264 veryfast
    /// 0.33 M instructions a frame (callgrind). A moving camera offers
    /// nothing: a flat area passes the zero-vector SAD gate while it
    /// moves, and a skip there keeps stale content (the noise skip's pan,
    /// `noise_skip::camera_is_still`).
    pub(super) fn begin_frame(
        &mut self,
        frame: Option<(Scene<'_>, Residual<'_>)>,
        dimensions: (usize, usize),
    ) {
        self.bypassed.clear();
        self.columns = 0;
        self.forget_bounds();
        self.still_camera = false;
        self.run_declined = None;
        let Some((scene, residual)) = frame else {
            return;
        };
        // Scene: is the camera still?
        if !scene
            .camera_motion()
            .is_some_and(|camera| camera_is_still(camera, dimensions, true))
        {
            return;
        }
        self.still_camera = true;
        // Residual: which superblocks did the search itself leave at the zero
        // vector (its path, whatever evidence its gate judged)?
        let Some(sb) = residual.superblocks() else {
            return;
        };
        self.columns = sb.cols();
        let bypassed = |stats: &SbStats| stats.search == SbSearch::Static;
        self.bypassed.extend(sb.cells().iter().map(bypassed));
    }

    /// Whether the frame's camera is still ([`Self::begin_frame`]).
    pub(super) fn still_camera(&self) -> bool {
        self.still_camera
    }

    /// Forget the verdict on the previous superblock; keep a skip-run
    /// join's decline of this one.
    fn begin_superblock(&mut self) {
        self.declined = self.run_declined.take();
    }

    /// Whether the analysis motion search bypassed every analysis
    /// superblock `node` lies in, on a frame whose camera is still.
    ///
    /// Asked of every block an early offer reaches (twice for a skip-run
    /// join): a block inside one analysis superblock, the common case
    /// (every H.264 macroblock), is one lookup. Measured (callgrind, H.264
    /// veryfast, 2026-12-04): the range walk was 0.36 M instructions of a
    /// T2 frame of 31 M.
    #[inline]
    fn search_bypassed(&self, node: &Block) -> bool {
        if self.bypassed.is_empty() {
            return false;
        }
        let (first_column, last_column) = (node.x / SB, (node.x + node.width() - 1) / SB);
        let (first_row, last_row) = (node.y / SB, (node.y + node.height() - 1) / SB);
        if last_column >= self.columns {
            return false;
        }
        let bypassed = |row: usize, column: usize| {
            self.bypassed
                .get(row * self.columns + column)
                .copied()
                .unwrap_or(false)
        };
        if first_column == last_column && first_row == last_row {
            return bypassed(first_row, first_column);
        }
        (first_row..=last_row)
            .all(|row| (first_column..=last_column).all(|column| bypassed(row, column)))
    }
}

/// The codec's skip vector of a block ([`CodecBackend::skip_vector`]),
/// carried from one offer of the block to the next so it is derived once:
/// for H.264 the `P_Skip` vector, read from its neighbours.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum SkipVector {
    /// Not derived yet.
    Unknown,
    /// Derived: `None` is no such skip here.
    Derived(Option<Mv>),
}

impl SkipVector {
    /// The vector, derived by `derive` where not known.
    fn or_derive(self, derive: impl FnOnce() -> Option<Mv>) -> Option<Mv> {
        match self {
            Self::Unknown => derive(),
            Self::Derived(vector) => vector,
        }
    }
}

/// The scene's static flag of a block (`decision::is_static`), computed on
/// its first read: a block the refined fast path accepts, or the noise skip
/// takes, never reads it (Astra's static-regression review, item 4: the
/// leaf scanned the scene before its refined accept).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SceneStatic(Option<bool>);

impl SceneStatic {
    /// A flag its caller has already read.
    pub(super) const fn known(static_block: bool) -> Self {
        Self(Some(static_block))
    }

    /// The flag of `node`, read from `frame`'s analysis on first use.
    #[inline]
    pub(super) fn of<B: CodecBackend>(&mut self, frame: &FrameInputs<'_>, node: &Block) -> bool {
        *self
            .0
            .get_or_insert_with(|| frame.pre.is_some_and(|pre| is_static::<B>(pre, node)))
    }
}

/// What the refined fast path's ask made of a block
/// ([`Encoder::refined_skip`]): one classification, so a later offer of the
/// same block (a skip run's two offers, the skip test after the ask) does
/// not repeat its tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum RefinedOffer {
    /// Coded as the codec's zero-vector skip.
    Accepted(AcceptedSkip),
    /// Not taken by the fast path: the other offers decide, reusing the
    /// codec's skip vector where the ask derived it.
    Declined { vector: SkipVector },
    /// Taken but for the sample tests it names, which no samples at hand
    /// let it run: nothing else is left to test.
    NeedsSamples(SampleTests),
}

/// The sample tests a refined offer has left ([`RefinedOffer::NeedsSamples`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SampleTests {
    /// The 4x4 luma SADs against the reject bound: a cell's SAD over the
    /// 4x4 bound could hide one past it.
    pub luma: bool,
    /// The luma frequencies (`static_test::frequencies_within`): a 4x4 past
    /// the codec's own bound, within the reject bound.
    pub luma_frequencies: bool,
    /// The chroma 4x4 test: the stored chroma cells did not settle it.
    pub chroma: bool,
}

impl<B: CodecBackend> Encoder<B> {
    /// Switch the codec to its light (`true`) or regular settings class
    /// ([`CodecBackend::use_light_params`]), forgetting the static bounds
    /// derived from the other class's settings.
    pub(super) fn use_light_params(&mut self, light: bool) {
        self.backend.use_light_params(light);
        self.early_static.forget_bounds();
    }

    /// The skip test of leaf `node`: tested (unless its superblock already
    /// was settled, [`Self::settle_superblock`]), and where it passes armed
    /// in the backend with its reconstruction written. Returns the vector
    /// it is accepted at. `refresh`: the intra-refresh window its vector
    /// must respect. A block a diagnostic caller forces
    /// (`forced_skip.rs`) is not tested: it is the skip at its candidate.
    pub(super) fn try_static_skip(
        &mut self,
        node: &Block,
        frame: &FrameInputs<'_>,
        (source, reference): (&Source<'_>, &Picture),
        recon: &mut Picture,
        (scene, refresh): (&mut SceneStatic, Option<&RefreshWindow>),
    ) -> Option<Mv> {
        let forced = self.forced_skips.wants(node);
        let skip = match self.settled.settled(node) {
            _ if forced => self.forced_skip(node, reference, recon)?,
            Some(skip) => skip,
            None if self.early_static.declined == Some(*node) => return None,
            None => {
                let pictures = (source, reference, Some(&mut *recon));
                self.static_skip_test(node, frame, pictures, (scene, 0), None)?
            }
        };
        if refresh.is_some_and(|window| !window.allows(node, skip.vector)) {
            return None;
        }
        let accepted = self.offer_static_skip(node, reference, recon, skip);
        if let Some(vector) = accepted {
            self.note_noise_skip(node, skip);
            if forced {
                self.forced_skips.applied(node, vector);
            }
        }
        accepted
    }

    /// Diagnostic (`forced_skip.rs`): `node` as the codec's skip at its
    /// skip vector, untested; a candidate that is not a whole-sample copy
    /// predicted into `recon` by the codec, as the test would. `None`
    /// where the codec has no skip vector here or does not predict it.
    fn forced_skip(
        &mut self,
        node: &Block,
        reference: &Picture,
        recon: &mut Picture,
    ) -> Option<AcceptedSkip> {
        let vector = self.backend.skip_vector(node, 0)?;
        let predicted = Displacement::of(vector).is_none();
        if predicted {
            for planes in [SkipPlanes::Luma, SkipPlanes::Chroma] {
                if !self
                    .backend
                    .predict_at(node, vector, reference, planes, recon)
                {
                    return None;
                }
            }
        }
        Some(AcceptedSkip {
            vector,
            predicted,
            within_noise: false,
        })
    }

    /// Arm the backend's skip syntax for `node`, which the skip test
    /// accepted as `skip`, and write its reconstruction where the test
    /// has not: the reference at the vector's whole-sample displacement.
    /// Returns the vector, or `None` where the backend does not take the
    /// skip (`CodecBackend::takes_static_skips`, `arm_skip`): the block is
    /// then decided as usual.
    pub(super) fn offer_static_skip(
        &mut self,
        node: &Block,
        reference: &Picture,
        recon: &mut Picture,
        skip: AcceptedSkip,
    ) -> Option<Mv> {
        // A predicted candidate's reconstruction is the prediction the
        // test read; a whole-sample one is copied here, once.
        let copied = if skip.predicted {
            None
        } else {
            Some(Displacement::of(skip.vector)?)
        };
        if !self.backend.takes_static_skips() || !self.backend.arm_skip(node, skip.vector) {
            return None;
        }
        if let Some(at) = copied {
            copy_skip_prediction(&self.dsp, node, at, reference, recon);
        }
        Some(skip.vector)
    }

    /// The skip test of `node`: the skip it is accepted as, or `None`
    /// where it is not offered or does not pass. `after_run`: the
    /// zero-vector skips still to be written right before it in its row
    /// (`CodecBackend::skip_vector`). `recon`: the reconstruction being
    /// written; a candidate that is not a whole-sample copy is predicted
    /// into it by the codec and tested there (`CodecBackend::predict_at`),
    /// so a block the test declines may be left holding that prediction
    /// (the normal path overwrites it). `None` for a member of a skip run
    /// (`skip_run.rs`), which only a zero candidate joins: the run's
    /// reconstruction is one copy of the co-located reference.
    pub(super) fn static_skip_test(
        &mut self,
        node: &Block,
        frame: &FrameInputs<'_>,
        (source, reference, recon): (&Source<'_>, &Picture, Option<&mut Picture>),
        (scene, after_run): (&mut SceneStatic, usize),
        prior: Option<RefinedOffer>,
    ) -> Option<AcceptedSkip> {
        // The fast path's own accept first, where the coding reads the
        // refined rule (off, the refined test is not called at all), not
        // again where an earlier offer of the block settled it (`prior`).
        let known_vector = match prior {
            Some(RefinedOffer::Declined { vector }) => vector,
            // The block's own eligibility bit first, inlined: on moving
            // content most blocks are no candidate, and an ask cost ~80
            // instructions a macroblock (`frame_cost`, H.264 veryfast,
            // ducks, 4406457d4).
            _ if !self.refined_candidate(node)
                || !self.early_static.refined_of(node).unwrap_or_else(|| {
                    let pending = after_run > 0;
                    refined_static::<B>(&self.static_evidence, &self.backend, node, pending)
                }) =>
            {
                SkipVector::Unknown
            }
            _ => {
                match self.refined_skip(node, frame, Some((source, reference)), after_run, prior) {
                    RefinedOffer::Accepted(skip) => return Some(skip),
                    RefinedOffer::Declined { vector } => vector,
                    RefinedOffer::NeedsSamples(_) => SkipVector::Unknown,
                }
            }
        };
        let params = &self.frame_decision_params;
        let within_noise = params.noise_skip > 0.
            && self.layer.noise_map.explains(
                &self.dsp,
                node,
                (source, reference),
                params.noise_skip,
                params.noise_skip_chroma_ratio,
                self.sample_step(self.frame_quantizer) as f32,
            );
        if within_noise {
            // The noise skip is of the zero vector: in a run only where
            // that is the codec's skip vector (elsewhere the syntax
            // decides, `CodecBackend::arm_skip`).
            let joins = recon.is_some()
                || known_vector.or_derive(|| self.backend.skip_vector(node, after_run))
                    == Some(Mv::ZERO);
            return joins.then_some(AcceptedSkip {
                within_noise: true,
                ..AcceptedSkip::default()
            });
        }
        let static_block = scene.of::<B>(frame, node);
        let run_member = recon.is_none();
        let offer = (static_block, after_run, !run_member);
        let candidate = self.skip_candidate(node, frame, offer, known_vector)?;
        let accepted = self.candidate_passes(
            node,
            frame,
            (source, reference, recon),
            &candidate,
            static_block,
        );
        // Speed heuristic, exact. What it skips: the leaf walk's second test
        // of a superblock whose skip-run join declined it. Why it is safe: a
        // run member's candidate is the zero vector (the one it may join
        // at), the walk's is the same (`CodecBackend::skip_vector` after the
        // run's zero-vector skips are written is the zero vector given
        // `after_run`), and the test of a zero candidate does not read the
        // reconstruction: the walk would decline it again. Measured
        // (callgrind, H.264 veryfast, 30 frames, streams identical,
        // 2026-12-04): -0.52 % instructions a P frame on a 540p crowd clip,
        // -0.17 % on a 720p one, -0.39 % on a static one. Under the refined
        // rule too: a run member's pending left neighbours already count as
        // the copies the run's flush makes them (`decision::refined_static`),
        // so the leaf's refined verdict is the join's.
        if run_member && accepted.is_none() {
            self.early_static.run_declined = Some(*node);
        }
        accepted
    }

    /// Whether `node` is a refined candidate on its own evidence (every
    /// unit eligible, `StaticEvidence::all_static`), before its neighbours
    /// are read: false wherever the coding does not read the refined rule.
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "asked of every macroblock: out of line it cost ~40 instructions a call \
                  (frame_cost, H.264 veryfast, crowd_mot17_09, gate build)"
    )]
    pub(super) fn refined_candidate(&self, node: &Block) -> bool {
        self.static_evidence.refined() && {
            let (first, extent) = crate::decision::analysis_cells::<B>(node);
            self.static_evidence.all_static(first, extent)
        }
    }

    /// Whether `node` passes the skip test at `candidate`: the skip it is
    /// accepted as, or `None`.
    fn candidate_passes(
        &mut self,
        node: &Block,
        frame: &FrameInputs<'_>,
        (source, reference, recon): (&Source<'_>, &Picture, Option<&mut Picture>),
        candidate: &SkipCandidate,
        static_block: bool,
    ) -> Option<AcceptedSkip> {
        let scales = self.static_scale(static_block, candidate.early)?;
        let bounds = self.frame_static_bounds(scales)?;
        if !static_test::covers(node) {
            return None;
        }
        let passes = if let Some(at) = candidate.at {
            !self.found_better(node, (source, reference), at, candidate.found_sad)?
                && (self.static_background(
                    node,
                    frame,
                    (source, reference),
                    candidate,
                    static_block,
                ) || self.samples_within(node, frame, (source, reference), at, bounds)?)
        } else {
            self.predicted_within(node, candidate, (source, reference), recon?, bounds)?
        };
        passes.then_some(AcceptedSkip {
            vector: candidate.vector,
            predicted: candidate.at.is_none(),
            within_noise: false,
        })
    }

    /// The refined background (`decision.refined_skip`; owner, 2026-12-03:
    /// static background "should become a quick check and memcpy, once
    /// refined"): a block whose every cell is refined at this coding's step
    /// (`decision::refined_static`, with still neighbours and zero analysis
    /// vectors: asked by the caller, once, before this), whose
    /// codec skip vector (`CodecBackend::skip_vector`, `after_run` for a
    /// skip run's member) is zero, and whose chroma cells' zero-vector SADs
    /// the analysis stored against the same reference are within the
    /// codec's chroma bounds (the last cheap veto) is accepted as that
    /// zero-vector skip with no sample read. Elsewhere (no stored chroma:
    /// NV12 input, edge units; a chroma cell not settled within the bounds;
    /// a refined block whose neighbours move) the block goes on to the
    /// ordinary source-backed test and the decision. Declined where it is off
    /// or the block does not qualify.
    ///
    /// Speed heuristic. What it skips: the sample test (its SADs or
    /// frequencies), the search, the plan and the mode decision of a
    /// refined block. Why it is safe: refined means the reference is
    /// already within what this frame's quantizer would leave in luma
    /// (`nc_analysis::refined`), its luma 4x4s are within the codec's own
    /// bound or, up to the early test's reject bound, its frequencies within
    /// the early test's dead zones (`decision.early_skip`), and the chroma
    /// cells are within the codec's own static bounds, so coding the block
    /// again changes nothing worth its bits. Without the chroma veto a colour change on
    /// constant luma stayed frozen (review, 2026-12-04: a patch's U
    /// 128 -> 192 held at 128 for 15 frames; `tests` below).
    pub(super) fn refined_skip(
        &mut self,
        node: &Block,
        frame: &FrameInputs<'_>,
        pictures: Option<(&Source<'_>, &Picture)>,
        after_run: usize,
        prior: Option<RefinedOffer>,
    ) -> RefinedOffer {
        let params = self.frame_decision_params;
        // The skip vector is zero past this point.
        let declined = RefinedOffer::Declined {
            vector: SkipVector::Derived(Some(Mv::ZERO)),
        };
        // No bounds: nothing derived the skip vector yet (review,
        // 2026-12-04, finding 5: a zero vector was claimed here).
        let Some(limits) = self.refined_limits(params.static_skip_chroma_scale) else {
            return RefinedOffer::Declined {
                vector: SkipVector::Unknown,
            };
        };
        // The early test's reject bound on every 4x4 luma SAD (below).
        let hot = hot_4x4_bound(limits[0]);
        // An earlier ask of this block that passed every other test left
        // only its sample tests; nothing has been coded since.
        let left = if let Some(RefinedOffer::NeedsSamples(left)) = prior {
            left
        } else {
            // Offered on the refined rule's evidence alone, on a still
            // camera (a flat area passes the zero-vector tests while the
            // camera moves, as for the early test), at no finer
            // quantizer than the frame's the rule judged it at.
            if !self.refined_switch()
                || !self.early_static.still_camera
                || self.leaf_qp_offset(node) < 0
            {
                return RefinedOffer::Declined {
                    vector: SkipVector::Unknown,
                };
            }
            // The codec's own skip, at the zero vector: `None` is no
            // such skip here (another reference, a bi-predicted merge
            // candidate).
            let vector = self.backend.skip_vector(node, after_run);
            if vector != Some(Mv::ZERO) {
                return RefinedOffer::Declined {
                    vector: SkipVector::Derived(vector),
                };
            }
            // Chroma, then luma, where the analysis settles them with no
            // sample read (`stored_verdicts`).
            let [luma, chroma] =
                self.stored_verdicts(node, frame, pictures, [hot, limits[1], limits[2]]);
            if chroma == Some(false) {
                return declined;
            }
            if luma == Some(false) {
                return declined;
            }
            // Luma passes unread only within the codec's own 4x4 bound, the
            // early test's accept gate; between it and the reject bound its
            // frequencies decide, as in the early test.
            let accepted = luma == Some(true)
                && luma_verdict::<B>(&self.static_evidence, node, limits[0]) == Some(true);
            SampleTests {
                luma: luma.is_none(),
                luma_frequencies: !accepted,
                chroma: chroma.is_none(),
            }
        };
        if !left.luma && !left.luma_frequencies && !left.chroma {
            return self.refined_accept();
        }
        let Some((source, reference)) = pictures else {
            return RefinedOffer::NeedsSamples(left);
        };
        // One fused 4x4 test of the planes left (H.264: one macroblock
        // kernel call), a plane already settled held to no bound. Luma at
        // the early test's reject bound, not the codec's own: the early test
        // refuses a 4x4 past it unread and judges those within it on their
        // frequencies; at the codec's own bound a static clip's coding noise
        // failed nearly every block (otw283: no refined copy left).
        let open = |test: bool, bound: u32| if test { bound } else { u32::MAX };
        let bounds = [
            open(left.luma, hot),
            open(left.chroma, limits[1]),
            open(left.chroma, limits[2]),
        ];
        let within = !(left.luma || left.chroma)
            || static_test::within_limits(
                &self.dsp,
                node,
                source,
                reference,
                Displacement::ZERO,
                bounds,
            ) == Some(true);
        // The frequencies of a luma residual past the codec's own bound:
        // its SAD alone passed a faint edge moving a sample inside a cell,
        // whose energy is all in the high frequencies the full path codes
        // (review of the 2026-12-09 stack, finding 1: worst 8x8 SSE 7,784
        // against 1,993 without the path, the old edge left at 22.1 levels
        // of contrast against 3.1). Without the early test's dead zones
        // (`decision.early_skip` 0) the block goes to the decision.
        let frequencies = || {
            let dead_zones = self.refined_dead_zones()?;
            static_test::frequencies_within(
                &self.dsp,
                node,
                source,
                reference,
                Displacement::ZERO,
                SkipPlanes::Luma,
                dead_zones,
            )
        };
        if within && (!left.luma_frequencies || frequencies() == Some(true)) {
            self.refined_accept()
        } else {
            declined
        }
    }

    /// The early test's frequency dead zones (`decision.early_skip` of the
    /// codec's dead zones, `[luma, chroma]`) for the refined fast path's
    /// luma between the codec's bound and the reject bound; `None` where the
    /// preset sets no early threshold or the codec reports no dead zones.
    fn refined_dead_zones(&self) -> Option<[f32; 2]> {
        let threshold = self.frame_decision_params.early_skip;
        let zones = self.backend.dead_zones()?;
        (threshold > 0.).then(|| zones.map(|zone| threshold * zone))
    }

    /// The `[luma, chroma]` verdicts of the static test at `bounds` (`[luma
    /// 4x4, chroma 4x4, chroma DC]`) on refined candidate `node` that the
    /// analysis settles with no sample read, `None` each where it does not.
    /// Luma: every 4x4 SAD within the bound, from each cell's largest 4x4
    /// SAD (exact); the cell SAD alone passed a faint edge moving inside a
    /// cell (correctness review, 2026-12-04, finding 3). Chroma: the stored
    /// cells against the reference the skip copies, exactly from their
    /// largest 4x4 SADs where stored, else accepted unread only where no
    /// 4x4 of a cell can exceed the bound (`chroma_settled`; two bounds let
    /// a change concentrated in one 4x4 pass: review, 2026-12-04, finding
    /// 1). Each verdict given is the samples' own: debug builds check it
    /// where `pictures` are at hand.
    fn stored_verdicts(
        &self,
        node: &Block,
        frame: &FrameInputs<'_>,
        pictures: Option<(&Source<'_>, &Picture)>,
        [hot, chroma, dc]: [u32; 3],
    ) -> [Option<bool>; 2] {
        let limits = [hot, chroma, dc];
        // Exactly from the stored chroma SADs and the largest 4x4 SADs the
        // evidence measured of a candidate unit; otherwise only where the
        // stored SADs settle every cell (the samples decide the rest).
        // Residual: are the block's chroma cells within the codec's bounds
        // against the reconstruction it copies?
        let stored = frame
            .pre
            .filter(|_| frame.on_reference)
            .and_then(|pre| pre.residual().chroma_cells())
            .and_then(
                |cells| match chroma_maxima::<B>(&self.static_evidence, node) {
                    Some(maxima) => {
                        static_test::stored_chroma_quads_within(node, cells, maxima, limits)
                    }
                    None => static_test::stored_chroma_cells_implied(
                        node,
                        cells,
                        limits,
                        static_test::chroma_settled,
                    )
                    .flatten(),
                },
            );
        let luma = luma_verdict::<B>(&self.static_evidence, node, hot);
        let samples = |bounds| {
            pictures.and_then(|(source, reference)| {
                static_test::within_limits(
                    &self.dsp,
                    node,
                    source,
                    reference,
                    Displacement::ZERO,
                    bounds,
                )
            })
        };
        debug_assert!(
            luma.is_none() || pictures.is_none() || samples([hot, u32::MAX, u32::MAX]) == luma,
            "the stored luma verdict is the samples' 4x4 test's"
        );
        debug_assert!(
            stored.is_none() || pictures.is_none() || samples([u32::MAX, chroma, dc]) == stored,
            "the stored chroma verdict is the samples' 4x4 test's"
        );
        [luma, stored]
    }

    /// The refined fast path's accept: counted with the noise skips for
    /// rate control's skip-aware budget where the preset keeps that share
    /// (`decision.noise_skip`): a refined block is at least as cheap as a
    /// noise-skipped one.
    fn refined_accept(&self) -> RefinedOffer {
        RefinedOffer::Accepted(AcceptedSkip {
            within_noise: self.frame_decision_params.noise_skip > 0.,
            ..AcceptedSkip::default()
        })
    }

    /// [`Self::static_limits`] at luma scale 1 and `chroma_scale`, kept
    /// while the codec's bounds and the scale stay the same.
    fn refined_limits(&mut self, chroma_scale: f32) -> Option<[u32; 3]> {
        let bounds = self.backend.static_sad_limits()?;
        if let Some((_, _, limits)) = self
            .early_static
            .refined_limits
            // The scale as its bits: the key is the exact value derived from.
            .filter(|&(of, scale, _)| of == bounds && scale.to_bits() == chroma_scale.to_bits())
        {
            return Some(limits);
        }
        let limits = static_test::scaled(bounds, [1.0, chroma_scale]);
        self.early_static.refined_limits = Some((bounds, chroma_scale, limits));
        Some(limits)
    }

    /// Whether an early offer at the zero candidate passes the static
    /// background's own test first (`decision.static_skip`: a block
    /// pre-analysis marks static, its 4x4 SADs within the codec's bounds).
    ///
    /// Speed heuristic. What it skips: the frequencies of a block the
    /// cheaper test a preset already ships accepts (one fused SAD kernel a
    /// 16x16 unit, settled from the analysis' cell SADs for most). Why it
    /// is safe: it accepts exactly what that preset accepts with the early
    /// test off. Measured (H.264 veryfast, a static video-call clip, 24
    /// frames, callgrind): with the frequencies in its place the test cost
    /// 3.4 M instructions a frame (`frequencies_within` 1.60 M, the peaks
    /// kernel 1.57 M, its dispatch 0.27 M) against the 1.8 M of the SAD
    /// test it replaced.
    fn static_background(
        &mut self,
        node: &Block,
        frame: &FrameInputs<'_>,
        pictures: (&Source<'_>, &Picture),
        candidate: &SkipCandidate,
        static_block: bool,
    ) -> bool {
        if !candidate.early || candidate.vector != Mv::ZERO {
            return false;
        }
        self.static_scale(static_block, false)
            .and_then(|scales| self.frame_static_bounds(scales))
            .and_then(|bounds| {
                self.samples_within(node, frame, pictures, Displacement::ZERO, bounds)
            })
            == Some(true)
    }

    /// The skip candidate `node` is tested at, or `None` where the test is
    /// not offered: the vector of the codec's cheapest skip syntax
    /// ([`CodecBackend::skip_vector`] given `after_run`; zero where it has
    /// none).
    ///
    /// The free gates, before any sample is read. With the early test off
    /// (`decision.early_skip` 0) the block is one pre-analysis
    /// marks static (`static_block`, `decision.static_skip`), at whatever
    /// vector the candidate is. With it on, the largest blocks a codec
    /// codes are offered: at a zero candidate those marked static or
    /// bypassed by the analysis motion search on a still camera; at a
    /// moving candidate those whose analysis vector is that candidate to
    /// within a sample (the search, which is whole-sample, found nothing
    /// better elsewhere), with analysis on the reconstruction. A candidate
    /// that is not a whole-sample copy in every plane is offered only
    /// where the codec can predict it into the reconstruction
    /// (`predictable`); a member of a skip run (not `predictable`) only
    /// at a zero candidate.
    fn skip_candidate(
        &mut self,
        node: &Block,
        frame: &FrameInputs<'_>,
        (static_block, after_run, predictable): (bool, usize, bool),
        known_vector: SkipVector,
    ) -> Option<SkipCandidate> {
        let params = &self.frame_decision_params;
        let early_on = self.early_offer();
        let late = static_block && params.static_skip > 0.;
        let early = early_on && self.largest_block(node);
        if !late && !early {
            return None;
        }
        // A moving candidate needs the search's SAD against the picture
        // the block predicts from (analysis on the reconstruction).
        let square = early && predictable && node.is_square() && frame.on_reference;
        // Speed heuristic, exact (the same blocks are offered at the same
        // vectors). What it skips: the codec's skip-vector derivation
        // (H.264 `P_Skip`'s neighbours) of a block no vector could offer:
        // a zero candidate needs a still block, a moving one the analysis
        // on the picture it predicts from. Measured (callgrind, H.264
        // veryfast and fast, moving clips, 2026-12-04): a skip-run join
        // derived it for every macroblock, 0.5 M instructions a frame.
        let still = (!late && !square).then(|| self.still_offer(node, early, static_block));
        if still == Some(false) {
            return None;
        }
        // No skip vector here: a leaf (`predictable`) is tested at zero and
        // the codec's `arm_skip` decides; a skip run's member, whose skips
        // the run emits itself, needs the codec's confirmed zero vector
        // (correctness review, 2026-12-04, finding 4: an unavailable
        // prediction must never be permission to copy).
        let vector = match known_vector.or_derive(|| self.backend.skip_vector(node, after_run)) {
            Some(vector) => vector,
            None if predictable => Mv::ZERO,
            None => return None,
        };
        if vector == Mv::ZERO {
            let still = still.unwrap_or_else(|| self.still_offer(node, early, static_block));
            return (late || still).then_some(SkipCandidate {
                vector,
                at: Some(Displacement::ZERO),
                early: still,
                found_sad: None,
            });
        }
        let at = Displacement::of(vector);
        // A candidate that is not a copy is predicted by the codec, one
        // leaf at a time: only a block the codec codes as one leaf.
        let one_leaf = node.log2_width.max(node.log2_height) <= self.backend.max_leaf_log2();
        if !predictable || (at.is_none() && !one_leaf) {
            return None;
        }
        if !early_on {
            return late.then_some(SkipCandidate {
                vector,
                at,
                early: false,
                found_sad: None,
            });
        }
        if !square {
            return None;
        }
        let (x, y, log2) = (node.x, node.y, node.log2_size());
        let found_sad = square_search_sad(frame.motion.zip(frame.pre), x, y, log2)?;
        let found = square_search_vector(frame.motion, x, y, log2);
        within_a_sample(found, vector).then_some(SkipCandidate {
            vector,
            at,
            early: true,
            found_sad: Some(found_sad),
        })
    }

    /// Whether `node` is one of the largest blocks the codec codes, the
    /// only ones the early test is offered: a smaller leaf of a superblock
    /// the test declined would be tested again for a few points of area
    /// (offline replay: 3 points at AV1 veryfast; those repeats were a
    /// third of the test's cost in HEVC faster, callgrind). A rectangle
    /// (VVC `vvc.mtt`, AV1 shapes) is a part of such a block, never one:
    /// its shorter side is below the largest leaf.
    fn largest_block(&self, node: &Block) -> bool {
        let largest = self
            .backend
            .superblock_log2()
            .min(self.backend.max_leaf_log2());
        node.log2_min_side() >= largest
    }

    /// Whether an early offer of `node` at the zero candidate is free: it
    /// is one pre-analysis marks static or the analysis motion search
    /// bypassed on a still camera.
    fn still_offer(&self, node: &Block, early: bool, static_block: bool) -> bool {
        early && (static_block || self.early_static.search_bypassed(node))
    }

    /// What a candidate is tested against. An early offer
    /// ([`Self::skip_candidate`]'s gate, `decision.early_skip`): its low
    /// frequencies within that many dead zones. Otherwise a block
    /// pre-analysis marks static (`decision.static_skip`): its 4x4 SADs
    /// within that scale of the codec's bounds, chroma at the preset's
    /// multiple of it (`decision.static_skip_chroma_scale`). `None` where
    /// neither applies.
    ///
    /// Speed heuristic (the early threshold). What it skips: the plan,
    /// the ranking and the coding of a block whose residual's DC and every
    /// AC, per cell, downscaled 2:1, are within the threshold. Why it is
    /// safe: a SAD cannot tell a block the full path leaves uncoded from
    /// one where it codes a small luma residual (every SAD scale between
    /// one and two bounds traded J for CPU on the front's own slope, the
    /// 2026-12-03 screens); the frequencies can. Offline
    /// (`fit_gate.py --decision static --band 3,1,ac`, 13 clips): at one
    /// dead zone 85-100 % of the area a SAD scale of 2 accepts on
    /// still-camera CCTV at a third to a tenth of its loss; at half a
    /// dead zone nothing over SAD scale 1; at two it loses as SAD scale 2
    /// does. docs/handoff/fast-analysis.md "The band test".
    fn static_scale(&self, static_block: bool, early: bool) -> Option<StaticScales> {
        let params = &self.frame_decision_params;
        if early {
            return Some(StaticScales {
                sad: [EARLY_SAD_SCALE; 2],
                frequencies: Some(params.early_skip),
            });
        }
        let late = if static_block { params.static_skip } else { 0. };
        (late > 0.).then_some(StaticScales {
            sad: [late, late * params.static_skip_chroma_scale],
            frequencies: None,
        })
    }

    /// Whether the early test is offered (`decision.early_skip` above 0):
    /// never where the refined fast path is on (`decision.refined_skip`),
    /// whose test replaces it (owner, 2026-12-05: "one skip decision, not
    /// two"). A block is then tested once for a copy: the fast path's
    /// stored evidence where it is a refined candidate, the static
    /// background's own test (`decision.static_skip`) where the scene
    /// marks it static; the early test's frequencies are not asked.
    ///
    /// Measured (fast loop, H.264 veryfast, 16 clips, instructions,
    /// 9e0163c4c, against the fast path off): the fast path replacing the
    /// early test, dJ -0.32 %, instructions -3.92 %, score -1.68 [-3.37,
    /// -0.41]; running in front of it, dJ -0.18 %, -3.71 %, -1.47 [-3.57,
    /// +0.08]; replacing the static background's test as well, dJ -0.28 %,
    /// -0.94 %, -0.61 [-2.59, +1.12] (the dark and panning clips lose up to
    /// 18 % instructions without it). Per macroblock (veryfast, 60 frames):
    /// on a crowd clip the early test accepted 73,451 zero-vector copies,
    /// the fast path 34,597 (27,648 of them both): the early test's extra
    /// copies cost more quality than the work they saved.
    #[inline]
    fn early_offer(&self) -> bool {
        self.frame_decision_params.early_skip > 0. && !self.refined_switch()
    }

    /// Whether the refined fast path is on for this coding's settings: its
    /// switch (`decision.refined_skip`) on a codec whose neighbour lookup
    /// it can read (`CodecBackend::CODED_COPIES`).
    #[inline]
    pub(super) fn refined_switch(&self) -> bool {
        self.frame_decision_params.refined_skip >= 0.5 && B::CODED_COPIES.provided()
    }

    /// of the test, asked before anything is computed for the block.
    /// `predictable`: whether a moving candidate may be offered (the codec
    /// can predict into the reconstruction); where it may not (a member of
    /// a skip run), an early offer is the zero candidate, which needs the
    /// analysis search to have bypassed the block ([`Self::skip_candidate`]).
    pub(super) fn may_offer_static(
        &self,
        node: &Block,
        static_block: bool,
        predictable: bool,
    ) -> bool {
        let params = &self.frame_decision_params;
        static_block
            || params.noise_skip > 0.
            || (self.early_offer()
                && self.largest_block(node)
                && (predictable || self.early_static.search_bypassed(node)))
    }

    /// The shared static test's bounds on this frame: the codec's
    /// (`CodecBackend::static_sad_limits`) at `scales` (`[luma, chroma]`),
    /// or `None` where the codec reports no bounds.
    pub(super) fn static_limits(&self, scales: [f32; 2]) -> Option<[u32; 3]> {
        self.backend
            .static_sad_limits()
            .map(|limits| static_test::scaled(limits, scales))
    }

    /// [`Self::static_bounds`] of `scales`, derived once per frame and
    /// settings class.
    fn frame_static_bounds(&mut self, scales: StaticScales) -> Option<StaticBounds> {
        let quantizer = self.frame_quantizer;
        let slot = usize::from(scales.frequencies.is_some());
        if let Some((_, _, bounds)) =
            self.early_static.bounds[slot].filter(|&(of, at, _)| of == scales && at == quantizer)
        {
            return bounds;
        }
        let bounds = self.static_bounds(scales);
        self.early_static.bounds[slot] = Some((scales, quantizer, bounds));
        bounds
    }

    /// The bounds of `scales` on this frame, or `None` where the codec
    /// reports no bounds; the band only where it reports its dead zones.
    fn static_bounds(&self, scales: StaticScales) -> Option<StaticBounds> {
        let sad = self.static_limits(scales.sad)?;
        let band = scales.frequencies.and_then(|threshold| {
            let reject = self.static_limits([EARLY_REJECT_SCALE; 2])?;
            let dead_zones = self.backend.dead_zones()?;
            Some((reject, dead_zones.map(|zone| threshold * zone)))
        });
        Some(StaticBounds { sad, band })
    }

    /// The early test of superblock `sb`, before its partition plan (`frame`:
    /// its inter inputs, `None` where it is not offered at all: a key
    /// frame, a replayed superblock): starts the superblock's settled squares
    /// (`settled_squares.rs`) and settles the whole superblock as the skip
    /// it is accepted as. Returns whether it did. A superblock that is one
    /// leaf (H.264) is tested where it joins a skip run or is decided.
    ///
    /// Speed heuristic. What it skips: the partition plan (the planner
    /// reads a settled node as a leaf with nothing measured), the candidate
    /// ranking and the block coding (prediction, transform, quantisation)
    /// of a superblock whose residual at its skip candidate is within the
    /// early bounds. Why it is safe: the bounds are a multiple of the
    /// codec's dead zones fitted offline on the J a skip loses against the
    /// full decision (`tools/dev/fit_gate.py --decision static --unit
    /// superblock`). Measured effect: docs/handoff/fast-analysis.md, "The
    /// early test before the plan".
    pub(super) fn settle_superblock(
        &mut self,
        sb: &Block,
        frame: Option<&FrameInputs<'_>>,
        (source, reference, recon): (&Source<'_>, &Picture, &mut Picture),
    ) -> bool {
        self.early_static.begin_superblock();
        self.settled.begin(*sb);
        let Some(frame) = frame else {
            return false;
        };
        // A superblock that is one block (an H.264 macroblock) first: one
        // compare where the fast path keeps the offer's switch on.
        if sb.log2_size() <= self.backend.min_block_log2() {
            return false;
        }
        let walked = self.window.is_some()
            || self.random.is_some()
            || self.spatial.is_some()
            || self.transplant.is_some()
            || self.repeating;
        if (!self.early_offer() && !self.refined_switch())
            || walked
            || !self.backend.takes_static_skips()
            || !sb.is_inside(self.layer.coded_width, self.layer.coded_height)
        {
            return false;
        }
        let static_block = frame.pre.is_some_and(|pre| is_static::<B>(pre, sb));
        if !self.may_offer_static(sb, static_block, true) {
            return false;
        }
        let pictures = (source, reference, Some(recon));
        if let Some(skip) = self.static_skip_test(
            sb,
            frame,
            pictures,
            (&mut SceneStatic::known(static_block), 0),
            None,
        ) {
            self.settled.settle(sb, skip);
            true
        } else {
            self.early_static.declined = Some(*sb);
            false
        }
    }

    /// The skip test of `node` at `vector`, a candidate that is not a
    /// whole-sample copy: the codec predicts it into `recon` and the same
    /// bounds are tested there, luma first; chroma is predicted and tested
    /// only where luma passes (most blocks that fail, fail in luma, and
    /// the two chroma interpolations are about a third of a prediction).
    /// `None` where the codec does not predict here.
    fn predicted_within(
        &mut self,
        node: &Block,
        candidate: &SkipCandidate,
        (source, reference): (&Source<'_>, &Picture),
        recon: &mut Picture,
        bounds: StaticBounds,
    ) -> Option<bool> {
        for planes in [SkipPlanes::Luma, SkipPlanes::Chroma] {
            let vector = candidate.vector;
            if !self
                .backend
                .predict_at(node, vector, reference, planes, recon)
            {
                return None;
            }
            let predicted = (source, &*recon);
            // The search found a better vector: declined without the
            // plane's own test.
            if planes == SkipPlanes::Luma
                && self.found_better(node, predicted, Displacement::ZERO, candidate.found_sad)?
            {
                return Some(false);
            }
            let dsp = &self.dsp;
            let within = match bounds.band {
                Some((_, dead_zones)) => {
                    let at = Displacement::ZERO;
                    static_test::frequencies_within(
                        dsp, node, source, recon, at, planes, dead_zones,
                    )
                }
                None => static_test::planes_within(dsp, node, source, recon, planes, bounds.sad),
            };
            if !within? {
                return Some(false);
            }
        }
        Some(true)
    }

    /// Whether the analysis search found a better match for `node` than
    /// its skip candidate: the candidate's luma SAD (against `prediction`
    /// at `at`) is over the search's at its own vector (`found_sad`;
    /// `None`, a zero candidate: not asked). `None` where the SAD cannot
    /// be measured.
    ///
    /// Speed heuristic, a reject. What it skips: the rest of the skip test
    /// (and the skip) of a moving candidate. Why it is safe: it only sends
    /// blocks to the full decision. Measured (offline replay, HEVC faster,
    /// 13 clips, 2026-12-03, candidates gated by the analysis vector
    /// alone against this reject added): J lost on a pan clip 1.31 % ->
    /// 0.17 % for 44.5 % -> 26.3 % of the area skipped early, a crowd
    /// clip 0.35 % -> 0.08 % for 37.8 % -> 32.8 %; with a margin of 10 %
    /// in the candidate's favour 0.48 % and 0.16 %. One SAD of the block.
    fn found_better(
        &self,
        node: &Block,
        (source, prediction): (&Source<'_>, &Picture),
        at: Displacement,
        found_sad: Option<u32>,
    ) -> Option<bool> {
        let Some(found) = found_sad else {
            return Some(false);
        };
        Some(static_test::luma_sad(&self.dsp, node, source, prediction, at)? > found)
    }

    /// Whether `node`'s residual at displacement `at` is within `bounds`.
    /// Without a band: its 4x4 SADs within the SAD bounds
    /// ([`Self::sads_within`]). With one: its low frequencies within the
    /// dead zones (`static_test::frequencies_within`), luma then chroma.
    /// `None` where the pictures do not hold the block.
    ///
    /// Speed heuristic (the early test's two free levels, where the analysis
    /// measured the zero vector against the picture the block predicts
    /// from). What it skips: every sample of a block with a luma cell
    /// over four 4x4 bounds at the reject scale, and the luma frequencies
    /// of a block whose luma cells are all within the accept gate. Why it
    /// is safe, measured (offline replay of the records, 13 clips, HEVC
    /// faster, AV1 veryfast and H.264 veryfast, 2026-12-03, against 4x4
    /// SADs first and the frequencies only over them): the reject at scale
    /// 3 moves the accepted area by under 0.05 points of the picture on
    /// every clip (at scale 2 by up to 1.7); with the gate the accepted
    /// area differs from the frequencies alone by at most 0.3 points and
    /// the J lost by at most 0.008 points; and the frequencies without the
    /// 4x4 SADs in front lose no more J on 33 of the 39 clip and codec
    /// pairs (at most +0.010 points on the rest) for at most 1.4 points
    /// less area, without the 4x4 SAD rows (1.06 M instructions of a HEVC
    /// frame against the frequencies' 0.45 M).
    fn samples_within(
        &self,
        node: &Block,
        frame: &FrameInputs<'_>,
        (source, reference): (&Source<'_>, &Picture),
        at: Displacement,
        bounds: StaticBounds,
    ) -> Option<bool> {
        let Some((reject, dead_zones)) = bounds.band else {
            return self.sads_within(node, frame, (source, reference), at, bounds.sad);
        };
        // The pre-analysis measured the zero vector.
        let worst = Self::worst_analysis_cell(frame, node).filter(|_| at.is_zero());
        if worst.is_some_and(|worst| static_test::cell_rejects(worst, reject[0])) {
            return Some(false);
        }
        let luma_known = worst.is_some_and(|worst| static_test::cell_accepts(worst, bounds.sad[0]));
        let within = |planes| {
            let dsp = &self.dsp;
            static_test::frequencies_within(dsp, node, source, reference, at, planes, dead_zones)
        };
        Some((luma_known || within(SkipPlanes::Luma)?) && within(SkipPlanes::Chroma)?)
    }

    /// Whether `node`'s 4x4 SADs at the zero vector are within `limits`
    /// (`static_test::within_limits`); `None` where the pictures do not
    /// hold the block.
    ///
    /// Where the analysis measured the reference the block predicts from,
    /// on every row, its 8x8 SADs settle most blocks before a sample is
    /// read (`static_test::luma_implied`): a cell over four 4x4 bounds
    /// fails the test (exact), and cells all within the accept gate pass
    /// its luma half, leaving the chroma cells' SADs; only blocks between
    /// the two run the 4x4 test.
    fn sads_within(
        &self,
        node: &Block,
        frame: &FrameInputs<'_>,
        (source, reference): (&Source<'_>, &Picture),
        at: Displacement,
        limits: [u32; 3],
    ) -> Option<bool> {
        let test = || static_test::within_limits(&self.dsp, node, source, reference, at, limits);
        // The pre-analysis measured the zero vector.
        let implied = Self::worst_analysis_cell(frame, node)
            .filter(|_| at.is_zero())
            .and_then(|worst| static_test::luma_implied(worst, limits[0]));
        match implied {
            Some(false) => Some(false),
            Some(true) => {
                // Residual: the chroma cells' SADs, where the analysis
                // measured them (it measured this reference: the luma
                // verdict above is from its cells).
                let stored = frame
                    .pre
                    .and_then(|pre| pre.residual().chroma_cells())
                    .and_then(|cells| {
                        static_test::stored_chroma_cells_implied(
                            node,
                            cells,
                            limits,
                            static_test::chroma_implied,
                        )
                    });
                stored
                    .unwrap_or_else(|| {
                        static_test::chroma_cells_implied(
                            &self.dsp, node, source, reference, at, limits,
                        )
                    })
                    .or_else(test)
            }
            None => test(),
        }
    }

    /// The largest zero-vector SAD of `node`'s 8x8 luma cells against the
    /// reference it predicts from, as pre-analysis measured them
    /// (`PreAnalysis::reference_sad`); `None` unless it measured that
    /// picture, for every cell of the node.
    fn worst_analysis_cell(frame: &FrameInputs<'_>, node: &Block) -> Option<u32> {
        let pre = frame.pre.filter(|_| frame.on_reference)?;
        let first = (
            node.x >> PRE_ANALYSIS_BLOCK_LOG2,
            node.y >> PRE_ANALYSIS_BLOCK_LOG2,
        );
        let extent = (
            node.width() >> PRE_ANALYSIS_BLOCK_LOG2,
            node.height() >> PRE_ANALYSIS_BLOCK_LOG2,
        );
        // Residual: the worst zero-vector SAD of the node's blocks.
        pre.residual().worst_zero_sad(first, extent)
    }

    /// Count an accepted static skip of `node` that `test` found within the
    /// camera's noise, for rate control's skip-aware budget: its visible
    /// samples only, as the share divides by the visible picture (an edge
    /// node's padding counted made the share exceed 1 on 122x90).
    pub(super) fn note_noise_skip(&mut self, node: &Block, test: AcceptedSkip) {
        if test.within_noise {
            self.layer.noise_skipped_area += node.visible_area(self.layer.width, self.layer.height);
        }
    }

    /// Code the static skip of `node` at vector `skip`, and report it to the
    /// reuse term (a copy of the reference at the zero vector).
    pub(super) fn code_static_skip(
        &mut self,
        node: &Block,
        skip: Mv,
        (source, reference): (&Source<'_>, &Picture),
        recon: &mut Picture,
    ) {
        self.backend.encode_block(
            node,
            &BlockDecision::new(PredictionMode::Inter(skip)),
            source,
            Some(reference),
            recon,
        );
        // The static skip codes no residual: the block carries its reference.
        let step = self.sample_step(self.frame_quantizer);
        self.note_coded_block(CodedBlock::new(
            (node.x, node.y),
            leaf_extent::<B>(node),
            (skip == Mv::ZERO, step),
            Some(Carry {
                mv: (skip.x, skip.y),
                from: CarrySource::Primary,
                share: 1.,
                survival: Survival::NoResidual,
            }),
        ));
    }
}

/// Whether the analysis vector `found` (whole samples) is the candidate
/// `vector` to within a sample in each direction.
fn within_a_sample(found: Mv, vector: Mv) -> bool {
    let near = |a: i16, b: i16| (i32::from(a) - i32::from(b)).abs() <= MV_UNITS_PER_SAMPLE;
    near(found.x, vector.x) && near(found.y, vector.y)
}

#[cfg(test)]
mod tests;
