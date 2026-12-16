//! The rate control interface: what a frame-level rate controller is told
//! and what it answers, as plain data and one small trait. It is THE rate
//! control: every rate-controlled stream runs an implementation of
//! [`RateControl`] (`rate.controller` picks the built-in one,
//! [`ControllerKind`]; `Encoder::set_rate_controller` installs the
//! caller's), and the encoder calls no controller any other way. The
//! default is `default_controller.rs`'s; `fixed_share.rs` is the smallest
//! reference implementation, `rtc.rs` a one-pass RTC controller.
//!
//! Modelled on the stand-alone real-time rate control of libvpx / libaom
//! (`VP9RateControlRTC`, `AV1RateControlRTC`: create with a config, update
//! it, compute a quantizer or a drop per picture from its type and layer
//! ids, update with the picture's size after coding) and on SVT-AV1's
//! per-picture pair (pick a quantizer before coding, update with the actual
//! bits after).
//!
//! The encoder's calls, per input (`time` is the capture timeline):
//! - [`RateControl::configure`] at start and whenever the rate, buffer,
//!   frame rate, picture size, bounds or key period change, and on every structure
//!   change (an adaptive stream switching between flat and layered), with
//!   the rows of the structure about to be coded, before its first picture;
//!   always between inputs. The queue
//!   (the buffer's level) is kept across reconfigurations, a rate cut
//!   included; `initial_queued_bits` applies only to the first.
//! - [`RateControl::advance`] exactly once per input, held, dropped or coded,
//!   with the time since the preceding input: the channel drains the queue.
//!   It comes before the encoder decides whether to hold the input
//!   ([`RateControl::hold_view`]); a held input gets nothing else.
//! - [`RateControl::plan_structure`] at a decision point, after the input's
//!   `advance` and before its `compute` (and before the `configure` a
//!   pattern change brings): the stretch's temporal pattern and, on a flat
//!   stream, its base-picture period ("Temporal structure" below).
//! - [`RateControl::plan_unit`] on a stream with spatial layers, once per
//!   non-held input, after its `advance` and before any of its layers is
//!   analysed: how many of the due layers, from the bottom, are coded.
//! - [`RateControl::compute`] for each picture of a non-held input, in
//!   coding order (spatial layers bottom up), once the encoder knows the
//!   picture's kind, references and drop permission and has measured its
//!   [`Complexity`]. A [`Decision::Drop`] needs no further call: the input
//!   cost no bits. The encoder forgets a dropped input's analysis (the
//!   next picture is analysed as if it had never come), but its analysis
//!   CPU is spent: the price of the controller seeing the picture's own
//!   complexity before it decides.
//! - [`RateControl::feedback`] after each coding of the picture:
//!   [`Feedback::Trial`] for an attempt over its room (the controller may
//!   ask for a coarser step, or accept it), then [`Feedback::Kept`] exactly
//!   once for the coding kept, which charges its bits and trains the model.
//!   A discarded attempt costs no channel bits. A coded repeat picture is
//!   kept like any other, with its real bits. All feedback for one picture
//!   arrives before the next picture's `compute`.
//! - [`RateControl::receiver_report`] between inputs, for each report the
//!   application passes on ([`ReceiverReport`]).
//!
//! The encoder, not the controller, maps steps onto the codec: it clamps a
//! step to the configured range and rounds it to the nearest legal native
//! quantizer (QP or `base_q_idx`), re-codes only at a strictly coarser
//! native quantizer, stops at the coarsest, and keeps its own hard room
//! (`FrameParams::hard_room_bits`) across retries even when the controller
//! accepts an attempt over it.
//!
//! Features a controller implements itself (the encoder runs none of them
//! for it), from what [`FrameParams`] and [`Feedback`] give it:
//! - base-MC concentration (`rate.base_mc_aq_qp`): block quantizer offsets
//!   on cadence base frames, so the controller's block map
//!   (`CodeDecision::block_offsets`);
//! - first-key refinement (`first_key_mc_block_refine` and its frame
//!   shift): the size and block offsets of the frames after the first key,
//!   so rate control.
//!
//! In-frame steering (`in_frame_rate.rs`, every codec with block-QP syntax)
//! stays the encoder's under any controller: it is how the encoder
//! lands a picture inside its re-code ceiling without a re-code. It watches
//! each coding against the decision's room (the smaller of `max_bits` and
//! the encoder's hard room) and predicted size (`forecast_bits`, else
//! `target_bits`; on a re-code, the [`Retry`]'s forecast, else the discarded
//! coding's bits scaled to the new step), and codes the superblocks after an overshoot coarser
//! (`encoder/plugged_steering.rs`). It needs block-quantizer syntax, so it
//! runs only for a controller that declares
//! [`RateControl::returns_block_maps`]; for any other it is off. What it
//! moved is reported with the kept coding like any realised offset
//! ([`KeptStats::realised_offsets`], [`Attempt::effective_step`]), on a
//! picture without the controller's map too.
//!
//! Temporal structure: which pattern (flat, L1T2, L1T3) the next mini-GOP
//! takes and, on flat stretches, which pictures are boosted base pictures
//! (the cadence period) is bit allocation, so the controller owns it
//! ([`RateControl::plan_structure`]). The encoder keeps legality: it offers
//! only what the stream can code and the receiver was promised (the
//! signalled layer count; a fixed structure, a caller's
//! `--temporal-layers` without `layers.adaptive`, offers its own pattern
//! only; intra refresh holds an adaptive stream flat; a pattern starts only
//! at a mini-GOP start, a key or a recovery; a period only at a chunk
//! start, on the four-picture grid the encoder's tools follow), refuses
//! anything else (the encoder's own choice is coded, the trace warns), and
//! decides each mini-GOP once, before its first picture is analysed. A
//! controller that keeps the default gets the encoder's own policy: the
//! adaptive structure rule (`structure.rs`, `layers.adaptive*`) and the QP
//! cadence's roles (`qp_cadence.rs`, `rate.cadence_period`,
//! `rate.cadence_startup_*`). That policy is the default implementation's,
//! not the encoder's: the removal path moves it, with the facts it reads
//! ([`StretchFacts`]: analysis trends and the inheritance loss; its
//! high-rate gate reads the coded quantizers, which a controller knows
//! itself), into a controller, after which the encoder's scheduler keeps
//! only the legality and the pattern tables.
//!
//! Rate control reads no look-ahead: the start-up look-ahead
//! (`Encoder::look_ahead`) serves only a fixed-QP stream's moving-camera key
//! offset (owner, 2026-12-07).
//!
//! Encoder tools keep working around any controller, reading its decided
//! steps: frame hold (its probe step, spare-budget refinement on the encoder's own
//! queue), adaptive coded resolution, the inherited cadence depth, the
//! duplicate-in-motion cadence place, decision replay on re-codes, and
//! `--qp-replay`.
//!
//! Units: bits are bits of coded picture data; rates are bits per second;
//! time is a [`Duration`]. The quantizer is a step: a positive,
//! codec-neutral quantizer scale in sample levels (the residual amplitude
//! one quantization level spans for a flat 8-bit block), monotone in the
//! codec's native index. Equal steps give similar, not equal, distortion
//! across codecs; a port of a codec-specific controller converts with that
//! codec's own table.

use crate::coded_blocks::{CodedBlock, Survival};
use crate::mv::MV_UNITS_PER_SAMPLE;
use crate::{Codec, FrameRate, RateControlConfig, RatePlanTrace, Speed};
use nc_analysis::preanalysis::PreAnalysis;
use nc_analysis::{Residual, Scene, SceneBlocks};
use std::time::Duration;

mod code_decision;
mod coded_shares;
mod complexity;
pub use code_decision::CodeDecision;
pub use coded_shares::CodedShares;
mod hold;
mod spatial;
mod structure;
pub use complexity::{Complexity, ComplexityValues};
pub use hold::{HoldTrace, HoldVerdict, HoldView};
pub use spatial::{LayerDue, ReferenceAreas, kept_prefix};
pub use structure::{
    FlatCadence, Restart, StretchFacts, StructureChoice, StructureOption, StructureOptions,
    TemporalPattern,
};
mod receiver_report;
pub use receiver_report::{KeyRequest, ReceiverReport};

/// The [`RateControl::debug_state`] name under which a controller that
/// lends a key bits repaid by later pictures reports the loan not yet
/// repaid, bits: the encoder's rate statistics and the rate log read it by
/// this name (`RateControlStats::key_loan_bits`); a controller that keeps
/// no such loan leaves it out.
pub const KEY_LOAN_STATE: &str = "key_loan";

/// Optional post-input diagnostic for a picture whose controller explicitly
/// lowered its base quantizer for refinement. Its value is the signallable
/// sample step selected before the shift, within the stream bounds. The rate
/// log compares the kept coding with this baseline after any retries.
pub const UNREFINED_STEP_STATE: &str = "unrefined_step";

/// Post-input diagnostic of the default controller's learned size model:
/// the coarsest step the model treats as
/// signalled, sample levels (the codec's coarsest native quantizer, or the
/// caller's coarser bound), past which it forecasts lambda headroom.
pub const LEARNED_SIGNALLED_STEP_STATE: &str = "learned_signalled_step";

/// A controller's per-cell quantizer offsets on the picture's [`Grid8`]
/// ([`CodeDecision::block_offsets`]), in the encoder's own form, so it
/// is read as lent (no conversion, no scan of the grid): QP units relative
/// to the decision's step, six to an octave of step (+6 = twice the step,
/// -6 = half of it), and, for a sparse map, the list of the cells that hold
/// one. In `f64`:
/// the encoder pools the map per quantizer square before it rounds to the
/// codec's quantizers, and an `f32` map flipped that rounding at near ties
/// against a controller's own `f64` offsets (H.264 crowd 1200k, a key of
/// 3321 refined cells).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockMap<'a> {
    /// One value per grid cell, finite: non-zero on [`Self::cells`] and 0
    /// on every other cell where a list is given.
    pub qp_offsets: &'a [f64],
    /// The cells with a non-zero offset, ascending, each once, for a map
    /// with a few (a list the controller keeps anyway); `None` for a dense
    /// map, which the encoder lists as it takes it, in the one pass that
    /// copies it (a controller's own list was a second pass over the grid
    /// and a copy of the list: 98 k instructions a 720p picture on HEVC's
    /// base-MC maps).
    pub cells: Option<&'a [usize]>,
    /// Whether every quantizer square of the picture's
    /// [`PictureCells::block_quantizers`] holds one value (the controller
    /// pooled it as the encoder pools: each square the mean of its cells
    /// inside the picture), so it is coded as lent; otherwise the encoder
    /// pools each square that holds an offset to its cells' mean.
    pub squares: bool,
}

impl BlockMap<'_> {
    /// List the non-zero cells of the map `qp_offsets` into `cells`
    /// ([`Self::cells`]), in one pass: a chunk of cells that is all zero
    /// (most of a sparse map) is passed with one vectorised test.
    pub fn list_cells(qp_offsets: &[f64], cells: &mut Vec<usize>) {
        /// Cells tested as one.
        const CHUNK: usize = 8;
        cells.clear();
        let mut list = |first: usize, chunk: &[f64]| {
            // Non-zero where any bit but the sign is set: no branch per
            // cell, so the chunk's test vectorises.
            if chunk.iter().fold(0u64, |any, &o| any | (o.to_bits() << 1)) != 0 {
                cells.extend(
                    (first..)
                        .zip(chunk)
                        .filter(|&(_, &o)| o != 0.)
                        .map(|(cell, _)| cell),
                );
            }
        };
        let (chunks, rest) = qp_offsets.as_chunks::<CHUNK>();
        for (index, chunk) in chunks.iter().enumerate() {
            list(index * CHUNK, chunk);
        }
        list(chunks.len() * CHUNK, rest);
    }

    /// Fill `qp_offsets` and `cells` from a controller's dense map of
    /// `octaves` per cell: each times [`QP_PER_OCTAVE`] (as the encoder
    /// converted such a map before maps were lent in QP units), listed.
    pub fn fill_from_octaves(
        octaves: impl IntoIterator<Item = f64>,
        qp_offsets: &mut Vec<f64>,
        cells: &mut Vec<usize>,
    ) {
        qp_offsets.clear();
        qp_offsets.extend(octaves.into_iter().map(|octave| octave * QP_PER_OCTAVE));
        Self::list_cells(qp_offsets, cells);
    }
}

/// QP units in an octave of quantizer step, the unit of [`BlockMap`].
pub const QP_PER_OCTAVE: f64 = crate::qp_cadence::QP_UNITS_PER_OCTAVE;

/// What a controller counts and plans itself ([`RateControl::statistics`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ControllerStats {
    /// Pictures over their peak-rate-plus-buffer allowance
    /// (`RateControlStats::peak_overflows`).
    pub peak_overflows: u64,
    /// Pictures at the coarsest step still over their budget
    /// (`RateControlStats::target_unreachable_frames`).
    pub target_unreachable_frames: u64,
    /// How the latest picture was planned (`RateControlStats::plan`; its
    /// `strict_room_bits` is the encoder's).
    pub plan: RatePlanTrace,
}

/// Stream-level settings, plain data. Sent at start and on every change.
#[derive(Clone, Debug, PartialEq)]
pub struct RateConfig {
    /// Target average rate, bits per second (libvpx `target_bandwidth`,
    /// kbit/s there; SVT `target_bit_rate`).
    pub target_bps: u64,
    /// The channel's peak drain, bits per second, when the stream has one
    /// above the target (SVT `max_bit_rate`); `None`: the target.
    pub peak_bps: Option<u64>,
    /// The queue's capacity, bits: how far coded bits may run ahead of the
    /// channel (libvpx `buf_sz`, SVT `maximum_buffer_size_ms`, both in ms).
    pub buffer_bits: u64,
    /// Bits queued at the first input (libvpx `buf_initial_sz`, SVT
    /// `starting_buffer_level_ms`); used only by the first configuration.
    pub initial_queued_bits: u64,
    /// The queue level to steer toward, bits (libvpx `buf_optimal_sz`, SVT
    /// `optimal_buffer_level_ms`); `None`: the implementation's choice.
    pub optimal_queued_bits: Option<u64>,
    /// Nominal input rate (libvpx `framerate`, SVT `frame_rate`): the
    /// interval of untimed inputs. Timed inputs report their own intervals
    /// through [`RateControl::advance`].
    pub frame_rate: FrameRate,
    /// The finest and coarsest step the encoder will code, sample levels
    /// (libvpx `min_quantizer` / `max_quantizer`, SVT `min_qp_allowed` /
    /// `max_qp_allowed`, as native indices there).
    pub step_range: (f64, f64),
    /// The most the step of the controller's inter level may change from
    /// one inter picture to the next, octaves (1 = a factor of 2 either
    /// way): the caller's `--max-qp-step` (libvpx has no counterpart; x264
    /// `qpstep`). Applied by the controller, which alone knows its level
    /// apart from its per-picture boosts; `None`: its own choice.
    pub max_step_change: Option<f64>,
    /// The most bits one picture may take (libvpx `max_intra_bitrate_pct` /
    /// `max_inter_bitrate_pct`, as a share of the average frame there).
    pub max_frame_bits: Option<MaxFrameBits>,
    /// When the controller may drop inputs; `None`: never (every
    /// [`FrameParams::droppable`] is then false).
    pub drop: Option<DropPolicy>,
    /// Nominal frame intervals between scheduled keys (`--intra-period`,
    /// counted in time on a timestamped stream); `None` while intra refresh
    /// replaces periodic keys. The configured interval, for a controller
    /// that spreads a key's cost over the period after it; a picture's own
    /// distance to the next key is [`FrameParams::frames_to_next_key`]. A
    /// change (intra refresh turned on or off mid-stream) is configured at
    /// once, between inputs.
    pub key_period: Option<u32>,
    /// Whether the encoder holds every picture to the queue's room
    /// (`--strict-buffer`): it then tells each picture's
    /// [`FrameParams::hard_room_bits`] and re-codes a picture past it. A
    /// controller that plans or re-codes differently for a buffer that may
    /// not overflow reads it here; a change is configured between inputs.
    pub strict_buffer: bool,
    /// One row per (spatial, temporal) operating point in use; one row for a
    /// flat single-layer stream. The rows are the encoder's intended split
    /// of the rate between layers; a controller may follow it or override
    /// it with its own (libvpx `ss_number_layers`,
    /// `ts_number_layers`, `layer_target_bitrate`, `ts_rate_decimator`,
    /// `scaling_factor_num/den`).
    pub layers: Vec<LayerBudget>,
    /// The caller's configuration (`Encoder::set_rate_control`), lent whole
    /// for a controller that wants it; the encoder always sends it. The
    /// fields above are its form for any controller, and a controller that
    /// reads them ignores this one. The model tuning (`keyframe_boost`)
    /// has no other form: the default controller's
    /// engine takes these settings whole, so every setting the caller
    /// changes reaches it, and keeps those in force on a configuration
    /// without them (`None`).
    pub requested: Option<RateControlConfig>,
}

/// A cap on single pictures, bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxFrameBits {
    /// The most bits a key picture may take.
    pub key: u64,
    /// The most bits an inter picture may take.
    pub inter: u64,
}

/// When dropping inputs is allowed (libvpx `frame_drop_thresh`,
/// `max_consec_drop`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DropPolicy {
    /// Drop only while the buffer's free part (`buffer_bits` less the
    /// queue: libvpx's buffer level) is below this share of `buffer_bits`
    /// (0..1): 0.1 drops only when the queue is over 90 % full.
    pub below_queue_share: f32,
    /// The most inputs dropped in a row.
    pub max_consecutive: u32,
}

/// One operating point: spatial layer `spatial` decoded with its temporal
/// layers `0..=temporal`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerBudget {
    /// Spatial layer id, 0 the base.
    pub spatial: u8,
    /// Temporal layer id, 0 the base.
    pub temporal: u8,
    /// The spatial layer's coded picture width, luma samples. Width and
    /// height, not their product: a resize to the same area (a rotation)
    /// is still a new geometry.
    pub width: usize,
    /// The spatial layer's coded picture height, luma samples.
    pub height: usize,
    /// Bits per second of this spatial layer's temporal layers
    /// `0..=temporal` together (cumulative in temporal id within a spatial
    /// layer, exclusive across spatial layers: the highest temporal rows of
    /// all spatial layers sum to `target_bps`).
    pub cumulative_temporal_bps: u64,
    /// Pictures per second of temporal layers `0..=temporal`.
    pub cumulative_fps: f64,
    /// This layer's finest and coarsest step, sample levels; `None`: the
    /// stream's [`RateConfig::step_range`].
    pub step_range: Option<(f64, f64)>,
}

impl LayerBudget {
    /// The layer's coded picture size, luma samples.
    #[must_use]
    pub fn pixels(&self) -> usize {
        self.width * self.height
    }

    /// The layer's coded width and height.
    #[must_use]
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }
}

/// What kind of picture is about to be coded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrameKind {
    /// A picture that restarts its layer's temporal prediction: intra, or
    /// (an enhancement layer's key or repair) predicted from the lower
    /// layer of the same input alone. On a spatial stream the restart is
    /// that layer's: an enhancement repair leaves the base layer inter and
    /// the stream's key schedule untouched.
    Key,
    /// A picture predicted from earlier ones.
    #[default]
    Inter,
}

/// Why a key picture is coded ([`FrameParams::key_cause`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyCause {
    /// The stream's first picture.
    First,
    /// The key schedule (`--intra-period`, by frame count or capture time).
    Periodic,
    /// Anything else that forces one: a caller's request (a receiver's
    /// picture loss), a long-term reference policy that cannot recover, a
    /// reconfiguration.
    Requested,
    /// A scene cut found by the encoder's analysis. Reserved: the encoder
    /// runs no scene-cut test today (live camera input), so it never sends
    /// this.
    SceneChange,
}

/// Whether the encoder codes an inter picture as a boosted base picture
/// ([`CadencePlace::role`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PictureRole {
    /// A base picture: a T0 picture of a layered structure, or the first of
    /// a flat stream's cadence period. The encoder codes it as high quality
    /// (its decision lambda, propagation layer, second reference and hold
    /// probe follow this role).
    Base,
    /// Any other inter picture.
    Ordinary,
}

/// An inter picture's place in the cadence in force: the encoder's own, or
/// the base-picture period the controller chose
/// ([`RateControl::plan_structure`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CadencePlace {
    /// How the encoder treats the picture.
    pub role: PictureRole,
    /// Its position in the cadence, `0..length`: the layered structure's
    /// mini-GOP, or a flat stream's cadence period (`rate.cadence_period`,
    /// or the start-up period after a key), counted from the last key.
    pub position: u32,
    /// The cadence's length in pictures.
    pub length: u32,
    /// Configured flat base and leaf offsets in QP units, scaled by the
    /// encoder's measured reference inheritance. Absent without flat analysis.
    pub flat_offsets: Option<(f64, f64)>,
}

/// The 8x8 luma cell grid block data is given and taken on: the
/// pre-analysis grid of the picture, in raster order (row by row, left to
/// right). Cells on the right and bottom edges may hold fewer than 64
/// visible samples ([`Self::visible_samples`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid8 {
    /// Cells per row.
    pub cols: usize,
    /// Rows of cells.
    pub rows: usize,
    /// The picture's visible luma width, samples.
    pub width: usize,
    /// The picture's visible luma height, samples.
    pub height: usize,
}

impl Grid8 {
    /// Luma samples on a cell's side.
    pub const CELL: usize = 8;

    /// Cells in the grid.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.cols * self.rows
    }

    /// Whether the grid has no cells.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The visible luma samples of cell `cell` (64 inside the picture; fewer,
    /// or none, on its right and bottom edges).
    #[must_use]
    pub fn visible_samples(&self, cell: usize) -> usize {
        let (col, row) = (cell % self.cols.max(1), cell / self.cols.max(1));
        let span = |at: usize, size: usize| size.saturating_sub(at * Self::CELL).min(Self::CELL);
        span(col, self.width) * span(row, self.height)
    }
}

/// Borrowed per-cell answers of the input's pre-analysis on a [`Grid8`]:
/// no copy is made; each accessor reads the analysis' own storage.
#[derive(Clone, Copy, Debug)]
pub struct CellView<'a> {
    pre: &'a PreAnalysis,
    scene: Scene<'a>,
    residual: Residual<'a>,
}

impl<'a> CellView<'a> {
    /// The view of a picture's analysis.
    #[must_use]
    pub fn new(pre: &'a PreAnalysis, scene: Scene<'a>, residual: Residual<'a>) -> Self {
        Self {
            pre,
            scene,
            residual,
        }
    }

    /// Cell `cell`'s sum of squared deviations of its full-resolution luma
    /// samples from their mean (64 times its variance), squared sample
    /// levels; 0 outside the grid.
    #[must_use]
    pub fn variance_sum(&self, cell: usize) -> u32 {
        self.pre.moments(cell).map_or(0, |m| m.sum_sq_dev)
    }

    /// Every cell's [`Self::variance_sum`], in raster order: one pass over
    /// the analysis' storage for a reader of the whole picture.
    pub fn variance_sums(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.pre.block_moments().map(|moments| moments.sum_sq_dev)
    }

    /// `per_cell` of every cell's [`Self::source_change_sad`], summed in
    /// raster order; `None` without a reference.
    #[must_use]
    pub fn source_change_sum(&self, per_cell: impl Fn(u16) -> f64) -> Option<f64> {
        // Scene: how much did the picture change since the reference's source?
        self.scene
            .temporal_change(|sad| per_cell(u16::try_from(sad.level()).unwrap_or(u16::MAX)))
    }

    /// Cell `cell`'s sum of absolute luma differences against the reference
    /// picture's reconstruction at the zero vector, sample levels over its
    /// 64 full-resolution samples. `None` without a reference.
    #[must_use]
    pub fn zero_motion_sad(&self, cell: usize) -> Option<u16> {
        // Residual: how far is the cell from the reference's reconstruction?
        self.residual.zero_sad(cell).map(|sad| sad.luma() as u16)
    }

    /// Cell `cell`'s sum of absolute differences against the reference
    /// picture's source, on the half-resolution (2x2-mean) luma: 16 samples
    /// a cell, sample levels. `None` without a reference.
    #[must_use]
    pub fn source_change_sad(&self, cell: usize) -> Option<u16> {
        // Scene: how much did the cell change since the reference's source?
        self.scene
            .change(cell)
            .map(|sad| u16::try_from(sad.level()).unwrap_or(u16::MAX))
    }

    /// Cell `cell`'s expected share of the picture's bits as the encoder's
    /// block planner weighs it: `1 + sqrt` of its zero-motion SAD (sample
    /// levels) where it has a reference, else of its variance sum (squared
    /// sample levels), in `f32`; a relative weight, the unit of
    /// [`RealisedLeaf::weight`]. Always available on a lent grid: it is read
    /// from the analysis, whatever the planner computed.
    ///
    /// # Panics
    /// If `cell` is outside the grid.
    #[must_use]
    pub fn bit_weight(&self, cell: usize) -> f32 {
        crate::aq::bit_weight_of(self.pre, cell)
    }

    /// The planner's weight of the whole picture: every cell's
    /// [`Self::bit_weight`] summed as the encoder sums it
    /// ([`RealisedOffsets::total_weight`] on a picture planned sparsely).
    #[must_use]
    pub fn total_bit_weight(&self) -> f64 {
        self.pre.residual_weight_sum()
    }

    /// Whether the analysis classes cell `cell` static against the
    /// reference's source; `None` without a reference.
    #[must_use]
    pub fn is_static(&self, cell: usize) -> Option<bool> {
        let cols = self.pre.cols().max(1);
        // Scene: is the cell unchanged since the reference's source?
        self.scene
            .change(cell)
            .map(|_| self.scene.is_static(cell % cols, cell / cols))
    }
}

/// Per cell of a [`Grid8`], the step (sample levels) of the samples the
/// cell predicts from in the picture's primary reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepView<'a> {
    /// One step per cell, raster order; NaN where unknown.
    pub steps: &'a [f32],
}

/// One cell of [`SceneCells`]: the cell's motion against its reference's
/// source, source against source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneCell {
    /// The vector, whole luma samples (x right, y down: where in the
    /// reference's source the cell's content was); zero where no vector
    /// beat the zero vector.
    pub vector: (i16, i16),
    /// The sum of absolute differences at `vector` on the half-resolution
    /// (2x2-mean) luma: 16 samples a cell, sample levels (the unit of
    /// [`CellView::source_change_sad`], which is its value at the zero
    /// vector).
    pub sad: u32,
}

/// The scene's per-cell motion on a [`Grid8`] (`SceneBlocks`): each cell's
/// vector and SAD against its reference's source, as the analysis judged
/// them. Borrowed: each read is the analysis' own. The vector is its
/// superblock's (64x64) hierarchical search result where that beat the zero
/// vector, and the cell's SAD is its zero-vector SAD scaled by the share
/// the vector leaves of its superblock's.
#[derive(Clone, Copy, Debug)]
pub struct SceneCells<'a> {
    blocks: SceneBlocks<'a>,
}

impl<'a> SceneCells<'a> {
    /// The view of the analysis' scene field.
    #[must_use]
    pub fn new(blocks: SceneBlocks<'a>) -> Self {
        Self { blocks }
    }

    /// Cells in the field (the grid's).
    #[must_use]
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Whether the field has no cells.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Cell `cell`'s motion.
    ///
    /// # Panics
    /// If `cell` is outside the grid.
    #[must_use]
    pub fn get(&self, cell: usize) -> SceneCell {
        let block = self.blocks.get(cell);
        SceneCell {
            vector: (block.mv.x, block.mv.y),
            sad: u32::try_from(block.sad().level()).unwrap_or(u32::MAX),
        }
    }
}

/// The square on which the codec signals block quantizer offsets, and how
/// many it can signal in a picture: a map is projected onto it (each square
/// takes its cells' mean offset, rounded to the codec's nearest native
/// quantizer), so a controller that pools, rounds or clamps before that
/// projection needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQuantizerGrid {
    /// The square's side, log2 of luma samples (4: 16x16, H.264's
    /// macroblock; 6: 64x64; 3: one cell).
    pub side_log2: u8,
    /// The most distinct non-zero offsets one picture can signal
    /// (`usize::MAX`: any; VP9 and AV1 segments: 7).
    pub max_offsets: usize,
}

/// The input's per-cell data: borrowed views of what the encoder's analysis
/// already holds, handed to every controller on every analysed picture.
#[derive(Clone, Copy, Debug)]
pub struct PictureCells<'a> {
    /// The grid every per-cell slice and map follows.
    pub grid: Grid8,
    /// The cells' analysis.
    pub cells: CellView<'a>,
    /// The reference steps each cell predicts from, only where the encoder
    /// binds them to the actual predictor and location; always `None` today
    /// (a cell's historical step is not that: it may have been copied
    /// since, so it says nothing of its age).
    pub reference_steps: Option<StepView<'a>>,
    /// Per cell, the pictures in a row its source has been static against
    /// its reference's source, this one included, saturating at 255 (0: it
    /// changed in this picture). `None` where the analysis keeps no
    /// stillness history.
    pub static_runs: Option<&'a [u8]>,
    /// Per cell, the same run where the cell passes the analysis'
    /// stillness test (static for its minimum run, its neighbours static
    /// now), 0 elsewhere: the cells the analysis classes still. `None` as
    /// [`Self::static_runs`].
    pub still_runs: Option<&'a [u8]>,
    /// Per cell, the motion against the reference's source; `None` on a
    /// picture the motion search did not run on, or whose matches no
    /// reader asked the analysis to keep.
    pub scene_motion: Option<SceneCells<'a>>,
    /// The codec's block-quantizer square and offset count; `None` for a
    /// codec without block quantizers. The codec's, whatever this
    /// controller declares ([`RateControl::returns_block_maps`]).
    pub block_quantizers: Option<BlockQuantizerGrid>,
}

/// Which pictures a picture is and predicts from, by opaque picture id:
/// each coded picture has its own id, ids increase in coding order, and a
/// reference is named by the id of the coded picture it holds. The ids may
/// have gaps (a dropped picture can consume one), so they are identities
/// only: they match a picture's references to the earlier kept pictures
/// ([`KeptLeaves::ids`]), and are never an index into a dense history nor
/// an input interval.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PictureIds {
    /// This picture.
    pub picture: u64,
    /// The picture its blocks predict from by default; `None` for an intra
    /// picture (a key that restarts from the lower spatial layer names that
    /// picture).
    pub primary: Option<u64>,
    /// A second picture its blocks may predict from (an older one, or on an
    /// enhancement layer's inter picture the lower layer of the same input);
    /// `None` for a key and a single-reference stream.
    pub secondary: Option<u64>,
}

/// One picture about to be coded, plain data. Its default is an
/// unreferenced, undroppable inter picture of the base layers with nothing
/// else known (picture id 0, no references, zero complexity): tests and
/// offline drivers set what they mean by struct update, so a field added
/// here needs no edit there.
#[derive(Clone, Copy, Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent per-picture facts, as libvpx's frame parameters; no state machine"
)]
pub struct FrameParams<'a> {
    /// Key or inter (libvpx `frame_type`).
    pub kind: FrameKind,
    /// Spatial layer id, 0 the base (libvpx `spatial_layer_id`).
    pub spatial: u8,
    /// Temporal layer id, 0 the base (libvpx `temporal_layer_id`).
    pub temporal: u8,
    /// Whether later pictures will predict from this one: what spending on
    /// it buys.
    pub referenced: bool,
    /// Whether the encoder can honour [`Decision::Drop`]: an inter picture
    /// no later picture needs, with a [`RateConfig::drop`] policy. A key is
    /// never droppable. A drop asked where this is false is coded at the
    /// coarsest step. False on every picture of a spatial stream: its drops
    /// are decided per input, before any layer is coded
    /// ([`RateControl::plan_unit`]).
    pub droppable: bool,
    /// On a droppable picture, the pictures after it the encoder cannot
    /// drop before the next one it can, in the pictures of its temporal
    /// schedule: 0 on a flat stream, 1 on a top picture of L1T2 or L1T3 (the
    /// lower-layer picture that follows it). What a drop decided now must
    /// still find room for: a lookahead, apart from the permission
    /// [`Self::droppable`] gives. 0 on a picture that is not droppable.
    pub protected_after: u32,
    /// Whether the encoder's analysis found a scene change against the
    /// reference (the model learned on earlier pictures will not hold).
    pub scene_change: bool,
    /// Why this picture is a key; `None` for an inter picture.
    pub key_cause: Option<KeyCause>,
    /// Nominal frame intervals from this picture to the next scheduled key
    /// after it, the deadline the schedule will actually keep (1 when the
    /// next input is due one; counted in time on a timestamped stream).
    /// A key the schedule did not ask for (a requested one) restarts it, so
    /// it is told a whole period (period 60, a request at input 55: 60, the
    /// next key at 115); a scheduled key keeps the grid, so one captured
    /// late is told the rest of its period (at nominal position 63: 57).
    /// `None` when no key is scheduled (no period, or intra refresh
    /// replacing keys). A requested key is never foreseen.
    pub frames_to_next_key: Option<u32>,
    /// Whether the input is a repeat of the previous one (a held input
    /// coded as a copy of the picture before it, `hold.rs` "Repeat
    /// frames"): it is not analysed (its [`Complexity`] is zeros and
    /// `None`), and its coded size says nothing of the content. It may be
    /// [`Self::droppable`]: a dropped repeat leaves the picture shown.
    pub repeat: bool,
    /// Frame hold's test of the input, where hold tested it: the rate log
    /// reads it, and a [`HoldVerdict::Refinement`] is planned at least one
    /// step finer than its primary reference, the picture shown
    /// ([`Self::reference_step`]).
    pub hold: Option<HoldTrace>,
    /// The picture's place in the encoder's cadence; `None` for a key (a
    /// spatial layer's restart included), for a flat stream without a
    /// cadence, and for a picture of a flat spatial layer (a layered one has
    /// its temporal pattern's place).
    pub cadence: Option<CadencePlace>,
    /// The input's pre-analysis (always filled; a controller may ignore it).
    pub complexity: Complexity<'a>,
    /// The step the picture's primary reference was kept at, sample levels;
    /// `None` for a key, or when that picture was not coded under this
    /// controller.
    pub reference_step: Option<f64>,
    /// The most bits the encoder can accept for the picture (its own hard
    /// limits: a strict buffer, earlier spatial pictures of the same input,
    /// less the bits the stream's container adds around the input's
    /// pictures, [`KeptStats::container_bits`]); `None` when it imposes none. The encoder enforces it whatever the
    /// controller answers.
    pub hard_room_bits: Option<u64>,
    /// The per-cell analysis, borrowed (no grid is walked or copied); `None`
    /// for a picture without one (below the analysis' minimum size, or a
    /// repeat).
    pub blocks: Option<PictureCells<'a>>,
    /// Which pictures this one is and predicts from, as planned before its
    /// analysis: the encoder may still withdraw or add the secondary once
    /// it has analysed the picture ([`KeptLeaves::ids`] holds the
    /// references it was coded with).
    pub ids: PictureIds,
    /// How much finer than their neighbours the encoder's measurement of
    /// reference inheritance says base pictures can be coded here: a
    /// strength in multiples of the configured cadence offsets
    /// ([`CadencePlace::flat_offsets`] at strength 1), from 0.25 up to the
    /// configured maximum (`structure.depth_max`, 1.35 by default), read from
    /// the luma loss later pictures showed per QP unit their base picture
    /// was coarser (`inheritance.rs`), the key period and this picture's
    /// camera motion. `None` where not measured (`structure.inherited_depth`
    /// off).
    pub inheritance_strength: Option<f64>,
    /// The step the caller imposes on the picture (`--qp-replay`,
    /// `Encoder::force_next_quantizer`): the encoder codes it at
    /// [`ForcedStep::step`] whatever the decision says, never re-codes it
    /// (no [`Feedback::Trial`]), applies the decision's block map, and
    /// reports it kept at that step. Told before the decision so that a
    /// controller can plan the picture as coded at it: leave out the block
    /// terms it would not plan for an imposed step, and learn from the
    /// kept coding at the step coded. `None` (always outside such an
    /// oracle, and on a repeat) for a picture coded at the decision's step.
    pub forced: Option<ForcedStep>,
}

/// A step imposed on a picture ([`FrameParams::forced`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForcedStep {
    /// The step the picture is coded at, sample levels.
    pub step: f64,
    /// The inter level the picture stands for (what later pictures are
    /// planned against), sample levels: `step` unless the caller gave one.
    /// Meaningless on a key.
    pub level_step: f64,
}

/// What to do with the picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decision<'a> {
    /// Code it, as [`CodeDecision`] says.
    Code(CodeDecision<'a>),
    /// Do not code it: the receiver keeps showing the previous picture.
    Drop,
}

impl Decision<'_> {
    /// Code the picture at `step` with nothing else asked
    /// ([`CodeDecision::at`]).
    #[must_use]
    pub const fn code(step: f64) -> Self {
        Self::Code(CodeDecision::at(step))
    }
}

/// What a picture is coded for ([`CodeDecision::intent`]): a frame-level
/// choice of coding effort the encoder maps to its own frame tools, as it
/// maps a cadence role; no tool setting crosses the interface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CodingIntent {
    /// Code it with the tools of its place in the structure.
    #[default]
    Ordinary,
    /// A reference later pictures will build on, to be coded with more
    /// care than its place alone asks for (the refining picture after a
    /// key): the encoder codes an inter picture with its reference
    /// refinement tools (`reference_refinement.rs`: 8x8 inter partitions,
    /// the rate-distortion partition search, a lower lambda, and the
    /// backend's own refinement flag), the ones the default controller asks
    /// for on the first-key refinement frame. A key takes its own tools.
    RefineReference,
}

/// One coding of the picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attempt {
    /// Its coded size, bits.
    pub bits: u64,
    /// The base step actually applied (after the encoder's clamping and
    /// rounding to a native quantizer), sample levels.
    pub step: f64,
    /// An estimate of the step the bits were produced at: the harmonic mean
    /// `sum(w) / sum(w / s)` of the steps `s` actually signalled per block,
    /// with the pre-analysis' fixed per-cell bit weights `w` (`1 +
    /// sqrt(activity)`). Equals `step` on a picture without block offsets.
    pub effective_step: f64,
    /// Multiplier on the mode-decision lambda above the native quantizer ceiling.
    /// One throughout the native quantizer range. It does not change the reference step.
    pub lambda_scale: f64,
    /// Whether in-frame steering coded any blocks coarser than its plan:
    /// that part of the realised block ratio need not repeat on a re-code,
    /// where a controller's map realises the same ratio on every coding.
    pub steered: bool,
}

impl Attempt {
    /// A coding of `bits` at base step `step` with every block at that
    /// step (`effective_step` = `step`) and the native lambda
    /// (`lambda_scale` 1), not steered; any other field is set by struct update, so a
    /// field added here needs no edit where attempts are built.
    #[must_use]
    pub const fn at(bits: u64, step: f64) -> Self {
        Self {
            bits,
            step,
            effective_step: step,
            lambda_scale: 1.,
            steered: false,
        }
    }
}

/// What a coding of the picture did.
#[derive(Clone, Copy, Debug)]
// The kept stats are mostly pointers and `Option`s of them: with 32-bit pointers
// (wasm32) the variant gap stays under the lint's threshold and it does not fire.
#[cfg_attr(
    target_pointer_width = "64",
    expect(
        clippy::large_enum_variant,
        reason = "one value per coding, passed once: boxing the kept stats would allocate \
                  per picture and lose `Copy`"
    )
)]
pub enum Feedback<'a> {
    /// An attempt over its room, not yet kept: the controller may ask for a
    /// coarser step. Costs no channel bits.
    Trial(Attempt),
    /// The coding kept, exactly once per coded picture: charges its bits to
    /// the queue and trains the model.
    Kept(Attempt, KeptStats<'a>),
}

/// A controller's answer to a [`Feedback::Trial`]: code the picture again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Retry {
    /// The step to code it at, sample levels.
    pub step: f64,
    /// The controller's predicted size of that coding, bits: what in-frame
    /// steering paces it against (module doc); `None`: the encoder scales
    /// the attempt's bits to the new step itself.
    pub forecast_bits: Option<f64>,
}

/// What the encoder measured of the kept coding, where it has it at no
/// extra work.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeptStats<'a> {
    /// Share of the picture's area coded with a motion vector under one
    /// luma sample, 0..1 (SVT's layer weights read it); `None` when not
    /// measured (never 0 for unknown).
    pub low_motion_share: Option<f32>,
    /// For a controller that asked for them
    /// ([`Measurements::refreshed_cells`]): per cell of the picture's
    /// [`Grid8`], whether the kept coding coded any of it finer than the
    /// base step with intra or residual data (after the codec's projection
    /// of the map; a skipped or copied block refreshes nothing). `None`
    /// otherwise.
    pub refreshed_cells: Option<&'a [bool]>,
    /// The mean squared error of the kept picture's luma reconstruction
    /// against its source, squared sample levels, where the encoder
    /// measured it anyway (the in-loop row filter, the cadence inheritance)
    /// or the controller asked for it ([`CodeDecision::picture_mse`]); `None`
    /// otherwise.
    pub luma_mse: Option<f64>,
    /// Share (0..=1) of the kept picture's area the encoder's noise skip
    /// (`decision.noise_skip`, `noise_skip.rs`) coded as skips, from the
    /// count it keeps anyway (0 with the skip off); `None` on a repeat.
    pub noise_skipped_share: Option<f64>,
    /// The kept coding's skip share and block-data bits, for a controller
    /// that asked ([`Measurements::coded_shares`]); `None` otherwise and on
    /// a repeat.
    pub coded: Option<CodedShares>,
    /// The kept coding's leaves, on a picture whose decision asked for
    /// them ([`CodeDecision::record_leaves`]); `None` otherwise.
    pub prediction: Option<KeptLeaves<'a>>,
    /// The kept coding's luma error, measured where the controller asks,
    /// cell by cell or run by run ([`KeptErrors::measure`]): `None` where
    /// the reconstruction is not at hand (distinct from an error of 0), and
    /// on a disposable picture nothing reads, whose copy the encoder may
    /// leave unfiltered (`PictureUse::read`): only a decoder's output is lent.
    pub cell_errors: Option<KeptErrors<'a>>,
    /// The kept picture's per-cell analysis, as its decision was given it
    /// ([`FrameParams::blocks`]): lent again, so a controller reads its
    /// facts here instead of keeping a copy; `None` for a picture without
    /// one (a repeat).
    pub blocks: Option<&'a PictureCells<'a>>,
    /// The block offsets the kept coding realised, as the encoder weighs
    /// them, whoever moved them: the controller's map, in-frame steering
    /// (module doc), or both; `None` on a picture coded with neither a map
    /// nor a steered block (every block at the base step).
    pub realised_offsets: Option<RealisedOffsets<'a>>,
    /// On an enhancement picture coded with the lower layer of the same
    /// input as a reference: the kept coding's luma area by source (the
    /// encoder's own reference counters, kept coding only); `None`
    /// elsewhere.
    pub reference_areas: Option<ReferenceAreas>,
    /// Bits the stream adds around the input's pictures (VP9's superframe
    /// index, or the escape byte of a lone picture), exact, on the input's
    /// last kept picture of a spatial stream; 0 elsewhere. Charged to the
    /// queue once, beside [`Attempt::bits`], which stays the picture's own
    /// payload (what a size model learns from).
    pub container_bits: u64,
    /// The kept coding is the encoder's last-resort strict re-code at the
    /// coarsest quantizer (`Encoder::flat_strict_retry`): every block at the
    /// base step, the decision's map dropped and nothing steered, so its
    /// realised block ratio is 1 whatever the decision planned (its mapped
    /// coding came as a [`Feedback::Trial`] before it).
    pub flat_coding: bool,
}

/// Which references a kept inter leaf predicted from
/// ([`LeafPrediction::source`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafSource {
    /// The picture's primary reference ([`PictureIds::primary`]).
    Primary,
    /// Its secondary reference ([`PictureIds::secondary`]).
    Secondary,
    /// The equal-weight average of the primary (at
    /// [`LeafPrediction::vector`]) and the secondary at this vector: each
    /// carries half.
    Compound {
        /// The vector into the secondary, quarter luma samples.
        secondary_vector: (i16, i16),
    },
    /// The equal-weight average of the primary at
    /// [`LeafPrediction::vector`] and at this second vector: each carries
    /// half.
    Pair {
        /// The second vector into the primary, quarter luma samples.
        second_vector: (i16, i16),
    },
}

/// How a kept inter leaf predicted from its references.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeafPrediction {
    /// Its vector into the first reference `source` names, in
    /// [`Self::VECTOR_UNITS_PER_SAMPLE`] units (quarter luma samples, x
    /// right, y down) in every codec.
    pub vector: (i16, i16),
    /// Which references it predicted from.
    pub source: LeafSource,
    /// The share of its prediction that survives into it, 0..1: 1 for a
    /// leaf coded without a residual (a skip, a copy), else `1 -
    /// min(residual, intra) / intra` from the planner's residual energy at
    /// its search vector against the leaf's own energy (MB-tree's `1 -
    /// inter / intra`). Leaf by leaf as the kept coding left it: a re-code
    /// that quantized a residual away reports 1. `None` for a
    /// residual-coded leaf not measured (the measurement off,
    /// [`Measurements::leaf_survival`], or the planner's statistics missing
    /// for that leaf): never 0 for unknown.
    pub survival: Option<f32>,
}

impl LeafPrediction {
    /// Vector units per luma sample (quarter samples).
    pub const VECTOR_UNITS_PER_SAMPLE: i32 = MV_UNITS_PER_SAMPLE;
}

/// One leaf of the kept coding ([`KeptLeaves`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CodedLeaf {
    /// Its top-left luma sample.
    pub origin: (usize, usize),
    /// Its luma width and height (powers of two).
    pub size: (usize, usize),
    /// The step it was coded at, sample levels (as [`Attempt::step`]; a
    /// static skip at the base step).
    pub step: f64,
    /// Whether it copied its primary reference at the zero vector.
    pub zero_vector_copy: bool,
    /// How it predicted from its references; `None` for an intra leaf.
    pub prediction: Option<LeafPrediction>,
}

/// The kept coding's leaves in coding order, borrowed: every coded leaf,
/// skip-run member and static skip of the final coding, on every kept
/// inter picture (disposable ones included), reported once. A key lists
/// none: all its blocks are intra, and it refreshes every cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeptLeaves<'a> {
    blocks: &'a [CodedBlock],
    /// The kept picture and the references it was coded with (final: the
    /// secondary may differ from [`FrameParams::ids`]'s plan).
    pub ids: PictureIds,
}

impl<'a> KeptLeaves<'a> {
    /// The view of the coding's record `blocks` of picture `ids`.
    #[must_use]
    pub(crate) fn new(blocks: &'a [CodedBlock], ids: PictureIds) -> Self {
        Self { blocks, ids }
    }

    /// Leaves in the coding.
    #[must_use]
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Whether the coding has no leaves.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Leaf `index`, in coding order.
    ///
    /// # Panics
    /// If `index` is past the last leaf.
    #[must_use]
    pub fn get(&self, index: usize) -> CodedLeaf {
        let block = &self.blocks[index];
        let prediction = block.carried.map(|carry| LeafPrediction {
            vector: carry.mv,
            source: carry.from.into(),
            // Leaf by leaf, as the kept coding left it (a re-code can remove
            // a residual the first coding measured).
            survival: match carry.survival {
                Survival::NoResidual => Some(1.),
                Survival::Measured => Some(carry.share),
                Survival::Unmeasured => None,
            },
        });
        CodedLeaf {
            origin: block.origin(),
            size: block.extent(),
            step: block.step,
            zero_vector_copy: block.copy,
            prediction,
        }
    }

    /// The leaves in coding order.
    pub fn iter(&self) -> impl Iterator<Item = CodedLeaf> + '_ {
        (0..self.len()).map(|index| self.get(index))
    }

    /// The leaves' coding alone (place, size, step, copy), in coding order:
    /// what [`Self::iter`] gives without the prediction, for a reader of the
    /// coding that walks every leaf of every picture.
    pub fn codings(&self) -> impl Iterator<Item = LeafCoding> + '_ {
        self.blocks.iter().map(|block| LeafCoding {
            origin: block.origin(),
            end: block.end(),
            step: block.step,
            zero_vector_copy: block.copy,
        })
    }
}

/// Where and how a kept leaf was coded ([`KeptLeaves::codings`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeafCoding {
    /// Its top-left luma sample.
    pub origin: (usize, usize),
    /// Its exclusive bottom-right luma sample.
    pub end: (usize, usize),
    /// The step it was coded at, sample levels (as [`CodedLeaf::step`]).
    pub step: f64,
    /// Whether it copied its primary reference at the zero vector.
    pub zero_vector_copy: bool,
}

/// What a kept picture's luma error is measured from: the encoder's view
/// of the kept reconstruction and its source.
pub(crate) trait MeasureCells {
    /// [`KeptErrors::measure`].
    fn measure(&self, row: usize, first_col: usize, out: &mut [u32]);
    /// Whether any cell has been measured.
    fn measured(&self) -> bool;
    /// The cells of the grid measured on.
    fn cells(&self) -> usize;
}

/// The kept coding's luma error on the picture's [`Grid8`]
/// ([`KeptStats::cell_errors`]), measured only where read: a picture whose
/// controller reads none costs nothing. Valid during the `Kept` feedback
/// only (it borrows the picture being finished).
#[derive(Clone, Copy)]
pub struct KeptErrors<'a>(&'a dyn MeasureCells);

impl<'a> KeptErrors<'a> {
    /// The errors measured from `source`.
    pub(crate) fn new(source: &'a dyn MeasureCells) -> Self {
        Self(source)
    }

    /// Per cell of `row` from column `first_col`, one per cell of `out`:
    /// the sum of squared differences between the kept reconstruction's
    /// luma and the source's, squared sample levels, over the cell's 64
    /// samples of the coded picture (an edge cell's samples past the visible
    /// picture count as the encoder coded them, its source padding against
    /// their reconstruction, so the denominator of a mean is 64 in every
    /// cell: at most 64 * 255^2 = 4,161,600). A run is measured with one
    /// call of the vectorised row kernel.
    ///
    /// # Panics
    /// Cells outside the picture's grid.
    pub fn measure(&self, row: usize, first_col: usize, out: &mut [u32]) {
        self.0.measure(row, first_col, out);
    }

    /// The cells of the picture's grid.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.0.cells()
    }

    /// Whether any cell has been measured (the rate trace's record).
    pub(crate) fn measured(&self) -> bool {
        self.0.measured()
    }
}

impl std::fmt::Debug for KeptErrors<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeptErrors").finish_non_exhaustive()
    }
}

/// One leaf the kept coding coded off its base step
/// ([`RealisedOffsets::leaves`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RealisedLeaf {
    /// The leaf's expected share of the picture's bits as the encoder's
    /// block planner weighs it: the sum over its 8x8 cells of `1 +
    /// sqrt(activity)`, the activity a cell's zero-vector SAD against the
    /// reference where it has one, else its variance sum (the weights of
    /// [`Attempt::effective_step`]).
    pub weight: f64,
    /// The step the leaf signalled over the picture's base step (after the
    /// codec's projection; 0.5: an octave finer).
    pub step_ratio: f64,
    /// The leaf's coded luma area, samples: its whole block, the part past
    /// the visible picture included, as [`RealisedOffsets::total_area`]
    /// counts it. A weight in its own right where a model weighs blocks by
    /// area (the default controller's model reads in-frame steering's offsets so).
    pub area: u32,
    /// [`Self::step_ratio`] in QP units (`6 * log2`; -6: an octave finer),
    /// converted once as the leaf is recorded, for every reader.
    pub qp_offset: f64,
}

/// The block offsets a kept coding realised: every leaf coded off the base
/// step (static skips, coded at the base step, are not), and the planner's
/// weight of the whole picture, the base-step leaves included. With them a
/// controller computes the effective step of its own size model (the mean
/// of `step_ratio^-exponent` weighted by `weight`, the base-step leaves
/// counting `total_weight` less the listed weights at ratio 1);
/// [`Attempt::effective_step`] is that mean at exponent 1. The same mean by
/// area reads `area` and `total_area` instead: the unlisted area at ratio 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RealisedOffsets<'a> {
    /// The leaves coded off the base step, in coding order.
    pub leaves: &'a [RealisedLeaf],
    /// The planner's weight of the whole picture.
    pub total_weight: f64,
    /// The coded picture's luma area, samples (its coded width times its
    /// coded height: the area its leaves tile).
    pub total_area: u64,
}

/// Extra work a controller asks the encoder to do for it
/// ([`RateControl::measurements`]): facts that cost CPU to collect. What the
/// encoder holds anyway (the per-cell analysis, the kept size and steps) is
/// handed to every controller and needs no request. Each request costs
/// only CPU: none changes the coded stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent requests, each read on its own"
)]
pub struct Measurements {
    /// That the controller may ask for the kept coding's leaves, picture
    /// by picture ([`CodeDecision::record_leaves`]), recorded as they
    /// are coded (a record per leaf, read at the picture's end):
    /// [`KeptStats::prediction`].
    pub kept_leaves: bool,
    /// The cells the kept coding refreshed ([`KeptStats::refreshed_cells`]),
    /// derived from the same record by a pass over the leaves and the
    /// grid.
    pub refreshed_cells: bool,
    /// With [`Self::kept_leaves`], each residual-coded inter leaf's
    /// survival share ([`LeafPrediction::survival`]): one energy ratio per
    /// leaf from the planner's sums. Where layer propagation is on the
    /// encoder measures it anyway. Asking leaves
    /// [`KeptStats::refreshed_cells`] as it is (a leaf whose share is
    /// measured as exactly 1 counts as uncoded there, as on those presets).
    pub leaf_survival: bool,
    /// The kept coding's skip share and block-data bits
    /// ([`KeptStats::coded`]), for a size
    /// model that prices headers, skipped area and the rest apart: one pass
    /// over the codec's final block record and one read of its bit count a
    /// kept picture.
    pub coded_shares: bool,
}

/// A frame-level rate controller.
pub trait RateControl {
    /// Take new stream settings (at start, and between inputs on any
    /// change; the queue and what was learned are kept where they apply).
    fn configure(&mut self, config: &RateConfig);

    /// An input arrived `elapsed` after the preceding one (zero for the
    /// first): the channel drained the queue for that long. Once per input,
    /// held, dropped or coded, before its pictures' `compute`.
    fn advance(&mut self, elapsed: Duration);

    /// Decide the next picture.
    fn compute(&mut self, frame: &FrameParams<'_>) -> Decision<'_>;

    /// A coding's outcome. For [`Feedback::Trial`]: the coding to make
    /// again, or `None` to accept the attempt (a [`Feedback::Kept`]
    /// follows). For [`Feedback::Kept`]: `None`.
    fn feedback(&mut self, event: Feedback<'_>) -> Option<Retry>;

    /// Choose the temporal structure of the stretch starting at the next
    /// picture, from the legal `options`: at each mini-GOP start where more
    /// than one pattern is legal, and at each flat chunk start (the cadence
    /// period). Called after the input's [`Self::advance`] and before its
    /// pictures' `compute` (and before the `configure` a pattern change
    /// brings). The default leaves the choice to the encoder.
    fn plan_structure(&mut self, _options: &StructureOptions<'_>) -> StructureChoice {
        StructureChoice::EncoderChoice
    }

    /// Whether this controller returns block offset maps
    /// ([`CodeDecision::block_offsets`]): asked once, when it is
    /// installed, because the stream's block-quantizer syntax is set up
    /// before its first header (HEVC and VVC signal it in the picture
    /// parameter set). False (the default): no block-quantizer syntax is
    /// spent, and a returned map is a defect the encoder panics on. Not
    /// part of the per-picture call order. The syntax belongs to the coded
    /// sequence, so a controller installed mid-stream that declares
    /// otherwise than the syntax in force changes it at a key: one that
    /// returns maps on a stream without the syntax has its first picture
    /// coded as a key; one that returns none leaves the old syntax in place,
    /// unused, until the next scheduled key.
    fn returns_block_maps(&self) -> bool {
        false
    }

    /// The extra work this controller asks for: asked once, when it is
    /// installed. Asking changes no stream, only the encoder's CPU. The
    /// default asks for nothing.
    fn measurements(&self) -> Measurements {
        Measurements::default()
    }

    /// Frame hold's view of the controller, read without side effects:
    /// before each hold decision (the input's `advance` has been made, so
    /// an input held before it is known) and when a picture is kept, before
    /// its [`Feedback::Kept`]. `None` (the default): hold reads the
    /// encoder's own queue and the picture's target and planned step.
    fn hold_view(&self) -> Option<HoldView> {
        None
    }

    /// [`Self::hold_view`] of spatial layer `spatial` (the layer frame
    /// hold probes, or the layer an input was output at): its own inter
    /// budget and level, with the stream's queue. Asked only on a stream
    /// with spatial layers; the default is the controller's one view.
    fn hold_view_of(&self, spatial: u8) -> Option<HoldView> {
        let _ = spatial;
        self.hold_view()
    }

    /// On a stream with spatial layers, after the input's `advance` and
    /// before its first `compute` (never on a held input): of the `due`
    /// layers, how many from the bottom to code. `0` drops the whole input
    /// (no further call: it cost no bits); fewer than `due.len()` leaves the
    /// layers above out. The encoder keeps at least every layer up to the
    /// highest one that is not droppable ([`kept_prefix`], which a
    /// controller applies to its own answer to know the layers coded).
    /// Never called on a single-layer stream. The default codes every due
    /// layer.
    fn plan_unit(&mut self, due: &[LayerDue]) -> u8 {
        u8::try_from(due.len()).unwrap_or(u8::MAX)
    }

    /// A few named numbers of the controller's state, for its trace (the
    /// rate log's `controller_state` column): what it budgets with, so its
    /// decisions can be replayed offline. Read once per input, after
    /// [`Self::advance`]. Informative only; most controllers keep the default.
    fn debug_state(&self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }

    /// What the controller counts and plans itself, for the encoder's
    /// public statistics (`Encoder::rate_control_stats`); every other field
    /// there is the encoder's own count. Read when the statistics are
    /// asked for; `None` (the default) leaves these at 0.
    fn statistics(&self) -> Option<ControllerStats> {
        None
    }

    /// What the receiver reported ([`ReceiverReport`]), between inputs. The
    /// default ignores it: a controller that does not read reports pays
    /// nothing for them.
    fn receiver_report(&mut self, _report: ReceiverReport) {}
}

/// What an implementation may calibrate itself for when it is built
/// ([`ControllerKind::build`]): plain facts of the stream, fixed for its
/// life (a later picture size reaches it through [`RateConfig::layers`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerTuning {
    /// The codec coded.
    pub codec: Codec,
    /// The coded picture size when built, luma samples.
    pub pixels: usize,
    /// The preset rung whose settings the encoder carries (the largest
    /// built-in rung all of whose settings it has; [`Speed::Medium`] when
    /// none): how much CPU the stream spends on compression.
    pub speed: Speed,
}

/// The implementations `rate.controller` selects: the one place an
/// implementation is registered (a variant, its parameter value in
/// [`Self::from_param`] and one arm in [`Self::build`]). Value 3 is reserved
/// for `Roles` (work/rc-roles).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerKind {
    /// 1: [`super::fixed_share::FixedShare`], the reference implementation.
    FixedShare,
    /// 2: one-pass RTC with content-adaptive size models and layer budgets.
    Rtc,
    /// 0 (default; 4 is its alias, so stored commands keep their meaning):
    /// [`super::default_controller::DefaultController`], the level controller driven
    /// through this trait. The one construction special case: its
    /// calibration (the codec's rate model and step table, the preset's
    /// rate parameters, the layer ladder) is more than [`ControllerTuning`]
    /// carries, so the encoder builds it (`Encoder::set_rate_control`).
    DefaultController,
    /// 5: the default planner with experimental RTC packet forecasting and retries.
    PortRtc,
}

impl ControllerKind {
    /// The kind `rate.controller` value `value` selects (rounded), or
    /// `None` for a value no implementation in this build registers.
    #[must_use]
    pub fn from_param(value: f32) -> Option<Self> {
        match value.round() as i32 {
            0 | 4 => Some(Self::DefaultController),
            1 => Some(Self::FixedShare),
            2 => Some(Self::Rtc),
            5 => Some(Self::PortRtc),
            _ => None,
        }
    }

    /// A new controller of this kind for a stream `tuning` describes, or
    /// `None` for [`Self::DefaultController`], which the encoder builds.
    /// [`super::fixed_share::FixedShare`] needs no calibration and ignores
    /// `tuning`.
    #[must_use]
    pub fn build(self, _tuning: &ControllerTuning) -> Option<Box<dyn RateControl>> {
        match self {
            Self::Rtc => Some(Box::new(super::rtc::RtcRateControl::cycle_level())),
            Self::DefaultController | Self::PortRtc => None,
            Self::FixedShare => Some(Box::new(super::fixed_share::FixedShare::default())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coded_blocks::{Carry, CarrySource};

    /// A leaf's survival is read from its own record: a measured share, a
    /// leaf coded without a residual, and a residual leaf not measured.
    #[test]
    fn kept_leaves_report_survival_leaf_by_leaf() {
        let block = |share, survival| {
            CodedBlock::new(
                (0, 0),
                (8, 8),
                (false, 16.),
                Some(Carry {
                    mv: (4, 0),
                    from: CarrySource::Primary,
                    share,
                    survival,
                }),
            )
        };
        let blocks = [
            block(0.25, Survival::Measured),
            // A re-code quantized the measured residual away: the share
            // stays as recorded, the survival is full.
            block(0.25, Survival::NoResidual),
            block(0., Survival::Unmeasured),
        ];
        let ids = PictureIds {
            picture: 1,
            primary: Some(0),
            secondary: None,
        };
        let leaves = KeptLeaves::new(&blocks, ids);
        let survival: Vec<_> = leaves
            .iter()
            .map(|leaf| leaf.prediction.and_then(|p| p.survival))
            .collect();
        assert_eq!(survival, [Some(0.25), Some(1.), None]);
    }
}
