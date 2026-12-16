//! The interface between the shared engine and a codec.
//!
//! The engine decides *what* to code (frame type, partitioning, per-block
//! modes); a backend decides *how* it is written: syntax, entropy coding,
//! transforms, quantisation and reconstruction, all of which differ between
//! codecs. Distortions are sample-domain squared error and `lambda()` is per
//! bit, so the engine compares costs across backends without knowing their
//! syntax.
//!
//! Call order for one frame:
//!
//! ```text
//! begin_frame
//!   for each superblock (raster order):
//!     begin_superblock
//!     partition walk (depth first, children in raster order):
//!       write_partition for every node (write_shape instead for a node
//!       coded as rectangular leaves), then either recurse or, per leaf:
//!         (inter frames) mv_candidates, mode_bits for each candidate mode,
//!                        sub_block_motion (if wants_sub_block_motion)
//!         encode_block
//! filter_superblock_row after each row (row_filter), else filter_frame
//! end_frame
//! ```
//!
//! On inter frames the engine ranks candidate modes itself (prediction error
//! plus `lambda() * mode_bits(...)`) and hands the winner to `encode_block`;
//! the backend only says which vectors it can signal cheaply and what each
//! mode costs to signal. *How* a vector is signalled (AV1 NEAREST/NEAR/NEW,
//! HEVC merge/AMVP, H.264 predicted MV) is the backend's business.

use nc_common::{Picture, PlaneIndex, Source, SourceFetch};

use crate::source_reach::SourceReach;

use crate::capability::{Support, unreachable_hook};

use crate::config::{ConfigError, EncoderConfig};
use crate::mv::Mv;
pub use crate::node_trial::{NodeTrialParts, NodeTrialSummary, TrialSummaries};
use crate::partition::Block;
pub use crate::spatial::SpatialLayerFrame;
use crate::structure::FrameReferences;

/// [`CodecBackend::loop_filter_reach`] of codecs whose filters modify at
/// most 3 samples across an edge (H.264, HEVC deblocking; SAO reads one
/// more), with margin.
pub const DEFAULT_LOOP_FILTER_REACH: usize = 8;

/// [`CodecBackend::intra_estimate_log2`] of a codec whose intra prediction
/// takes one direction per inter-frame leaf (up to 64x64).
pub const WHOLE_LEAF_INTRA_ESTIMATE_LOG2: u8 = 6;

/// [`CodecBackend::SECOND_REFERENCE_REACH`] of picture-order syntax with
/// 8-bit LSBs (HEVC and VVC POC, AV2 order hints), with margin.
pub const POC_SECOND_REFERENCE_REACH: u64 = crate::second_reference::MAX_DISTANCE;

/// [`CodecBackend::VECTOR_REACH`] of a codec whose vector syntax covers the
/// engine vector's own range, in whole luma samples.
pub const ENGINE_VECTOR_REACH: usize =
    (i16::MAX as usize) / (crate::mv::MV_UNITS_PER_SAMPLE as usize);

/// [`CodecBackend::rate_control_quantizer_step`] of the H.264 / HEVC / VVC
/// QP scale: the step doubles every 6 QP (H.264 §8.5.12.1).
#[must_use]
pub fn qp_quantizer_step(qp: u32) -> f64 {
    2f64.powf(f64::from(qp) / 6.)
}

/// The answer of [`CodecBackend::filter_superblock_row`] in a backend whose
/// [`CodecBackend::row_filter`] is `None`.
const WHOLE_PICTURE_FILTER: Support =
    Support::Unsupported("the backend filters the whole picture (row_filter is None)");

/// The answer of [`CodecBackend::filter_frame`] in a backend with a
/// [`CodecBackend::row_filter`].
const ROW_FILTER: Support =
    Support::Unsupported("the backend filters superblock rows (row_filter is Some)");

/// Kind of frame being coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameType {
    /// Intra-only random access point (AV1 `KEY_FRAME`, H.264/HEVC IDR).
    Key,
    /// Predicted from one earlier frame (the previous one in a flat chain;
    /// see [`FramePlan::references`]), forward only.
    Inter,
}

/// Engine-level decisions for one frame, handed to the backend up front.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FramePlan {
    /// Index of the frame in coding (= display) order.
    pub index: u64,
    /// Frame type.
    pub frame_type: FrameType,
    /// Quantiser in the codec's native scale (see `EncoderConfig::quantizer`).
    pub quantizer: u32,
    /// Temporal layer, the reference slot inter prediction reads and the
    /// slots this frame refreshes ([`FrameReferences::FLAT`] in a flat
    /// chain). Backends map these onto their reference syntax.
    pub references: FrameReferences,
    /// Multiple of the backend's decision λ (1 normally). Rate control
    /// may plan past the codec's largest quantizer (`rate.lambda_headroom_octaves`):
    /// the frame is then coded at the largest, with λ grown by the squared
    /// step ratio of the planned quantizer, so decisions keep trading
    /// quality for rate (more skip, less residual) where the quantizer
    /// cannot go further. Backends multiply every λ they use by it.
    pub lambda_scale: f32,
    /// Whether blocks of this frame may carry quantizer offsets
    /// ([`BlockDecision::qp_offset`]): block AQ planned a non-zero offset,
    /// or the syntax stress test may draw one. Backends whose block-QP
    /// syntax costs bits on every block (VP9 segment ids) leave it off
    /// otherwise.
    pub block_qp: bool,
}

/// How a block is predicted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionMode {
    /// Intra DC prediction for luma and chroma.
    IntraDc,
    /// Motion-compensated from the previous frame with this vector.
    Inter(Mv),
}

/// Which of the frame's references an inter block predicts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReferenceChoice {
    /// [`FrameReferences::reference`]: the previous frame in a flat chain.
    #[default]
    Primary,
    /// [`FrameReferences::secondary`]: the last high-quality frame
    /// (`second_reference.rs`).
    Secondary,
    /// Equal-weight compound average of [`ReferenceChoice::Primary`] (with
    /// [`PredictionMode::Inter`]'s vector) and [`ReferenceChoice::Secondary`]
    /// (with `secondary_mv`; `AV1 §7.11.3.15`).
    Compound {
        /// The vector into the secondary reference.
        secondary_mv: Mv,
    },
    /// Low-delay bi-prediction from the primary reference alone: the
    /// equal-weight average of its prediction at [`PredictionMode::Inter`]'s
    /// vector and at `second_mv` (generalised B: both reference lists hold
    /// past pictures; HEVC §8.5.3.3.4.2, VVC §8.5.6.7). Only codecs declaring
    /// `CodecBackend::supports_primary_pair` are given it.
    PrimaryPair {
        /// The second vector into the primary reference.
        second_mv: Mv,
    },
}

impl ReferenceChoice {
    /// The reference index of a single-reference choice in a codec whose
    /// list holds the primary reference first and the secondary second
    /// (H.264 and HEVC `ref_idx_l0`, VVC, AV2's reference rank).
    ///
    /// # Panics
    ///
    /// For [`ReferenceChoice::Compound`] and [`ReferenceChoice::PrimaryPair`],
    /// which only codecs declaring `CodecBackend::supports_compound_reference`
    /// or `CodecBackend::supports_primary_pair` are given.
    #[must_use]
    pub fn single_index(self) -> u8 {
        match self {
            Self::Primary => 0,
            Self::Secondary => 1,
            Self::Compound { .. } | Self::PrimaryPair { .. } => {
                unreachable!("two-hypothesis prediction in a single-reference codec")
            }
        }
    }

    /// Whether the block predicts (in part) from the secondary reference.
    #[must_use]
    pub fn uses_secondary(self) -> bool {
        matches!(self, Self::Secondary | Self::Compound { .. })
    }
}

/// A candidate of the final decision stage (`final_stage.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinalCandidate {
    /// Inter prediction from the primary reference at this vector.
    Inter(Mv),
    /// The intra prediction of the block's last
    /// [`CodecBackend::final_intra_screen`].
    Intra,
}

/// What the kept coding of one leaf made of it
/// ([`CodecBackend::kept_leaf`]): the facts the codec knows as it codes the
/// leaf, after any refinement of its own, from which the engine derives
/// what it needs once ([`KeptLeaf::zero_copy`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeptLeaf {
    /// The inter prediction; `None` for an intra leaf.
    pub inter: Option<KeptInter>,
    /// Whether any luma residual was coded.
    pub luma_residual: bool,
    /// Whether any chroma residual was coded.
    pub chroma_residual: bool,
}

/// The inter prediction of a [`KeptLeaf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeptInter {
    /// Whether the leaf is predicted from the primary reference alone, at
    /// one vector over the whole leaf, as a translation of its samples (not
    /// a second reference, compound, warped or scaled prediction).
    pub primary: bool,
    /// The final vector (after any refinement the codec makes past the
    /// engine's decision), in the engine's quarter samples, a finer
    /// component rounded away from zero (a vector off zero is never
    /// reported as zero); with several vectors, the first.
    pub mv: Mv,
}

impl KeptLeaf {
    /// Whether the leaf's luma is the primary reference's at the zero
    /// vector, before the loop filters: predicted from it alone at the
    /// zero vector, no luma residual. The one derivation of "a zero-vector
    /// copy" the engine's readers take (the static evidence's neighbours,
    /// and the reuse term once it moves off `copied_reference`).
    #[must_use]
    pub fn zero_copy(&self) -> bool {
        matches!(self.inter, Some(KeptInter { primary: true, mv }) if mv == Mv::ZERO)
            && !self.luma_residual
    }
}

/// Everything the engine decided about one leaf block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockDecision {
    /// Prediction mode.
    pub mode: PredictionMode,
    /// The reference an inter mode predicts from (always
    /// [`ReferenceChoice::Primary`] unless the frame has a secondary one).
    pub reference: ReferenceChoice,
    /// Quantizer offset of this block from the frame quantizer, in the
    /// codec's native units (QP; AV1 qindex). Backends signal it with their
    /// block-level syntax (H.264 `mb_qp_delta`); 0 codes at frame QP.
    pub qp_offset: i16,
    /// For an intra mode that beat inter only through the engine's
    /// directional intra estimate (`decision.intra_directional`), which
    /// predicts from source samples: the inter vector (on the primary
    /// reference) it beat. A codec whose own intra search, on the
    /// reconstruction, finds that vector cheaper may code it instead.
    pub intra_fallback: Option<Mv>,
}

impl BlockDecision {
    /// A decision for `mode` at the frame quantizer.
    #[must_use]
    pub const fn new(mode: PredictionMode) -> Self {
        Self {
            mode,
            reference: ReferenceChoice::Primary,
            qp_offset: 0,
            intra_fallback: None,
        }
    }
}

/// Who reads the frame being coded once it is finished
/// ([`CodecBackend::set_picture_use`]): the one place the engine tells a
/// backend what a frame nothing depends on need not pay for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureUse {
    /// Something reads the finished (filtered) picture: a later frame
    /// predicts from it, the caller reads the reconstruction
    /// (`Encoder::set_reconstruction_read`) or the engine measures it. It
    /// must then be what a decoder outputs. `false`: only the frame's
    /// bitstream matters.
    pub read: bool,
    /// Later frames read the statistics a backend measures on this frame's
    /// finished picture for them (the luma/chroma error ratio behind the
    /// chroma step and weight, `plane_error_ratio`). `false` on a frame no
    /// later frame references: the next frame keeps the last kept frame's statistics (the rule
    /// since 2026-12-09: AV1 veryfast screen 2026-12-03, score -1.12). It follows from
    /// the frame's references alone, never from who reads the
    /// reconstruction, so the stream does not depend on the caller.
    pub feeds_later_frames: bool,
}

impl PictureUse {
    /// A picture everything reads (the state before the first frame).
    pub const KEPT: Self = Self {
        read: true,
        feeds_later_frames: true,
    };
}

/// What a frame's in-loop filters do in the encoder
/// ([`CodecBackend::set_picture_use`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterWork {
    /// Filter the picture: it becomes what a decoder outputs.
    Samples,
    /// Only signal the filters: nothing reads the picture, and every
    /// filter syntax element is known without filtered samples.
    SignalledOnly,
}

/// The planes [`CodecBackend::predict_at`] predicts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipPlanes {
    /// Luma only.
    Luma,
    /// Both chroma planes.
    Chroma,
}

impl SkipPlanes {
    /// The planes named.
    #[must_use]
    pub fn planes(self) -> &'static [PlaneIndex] {
        match self {
            Self::Luma => &[PlaneIndex::Y],
            Self::Chroma => &[PlaneIndex::U, PlaneIndex::V],
        }
    }
}

/// A codec as seen by the engine.
pub trait CodecBackend {
    /// The backend's own tunable parameters (declared with
    /// [`param_group!`](crate::param_group), read from `config.params` in
    /// [`CodecBackend::new`]). Validated by the engine together with its own.
    const PARAM_SPECS: &'static [&'static [crate::ParamSpec]];

    /// The groups of [`CodecBackend::PARAM_SPECS`] this backend re-reads per
    /// frame in [`CodecBackend::set_frame_params`]: only these may take a
    /// non-base frame value (`nonbase.<name>`, `frame_role.rs`).
    const FRAME_PARAM_SPECS: &'static [&'static [crate::ParamSpec]];

    /// Parameters of the [`CodecBackend::FRAME_PARAM_SPECS`] groups that
    /// stay fixed for the stream (parameter-set syntax, state built once):
    /// they may not take a non-base frame value.
    const STREAM_FIXED_PARAMS: &'static [&'static str];

    /// Parameters of [`CodecBackend::PARAM_SPECS`] (or engine groups the
    /// backend reads, such as `quant.trellis`) that this backend reads per
    /// block, so they may change between superblocks: only these may take a
    /// light-superblock value (`light.<name>`, `effort_class.rs`). None by
    /// default.
    const SUPERBLOCK_PARAMS: &'static [&'static str] = &[];

    /// This codec's own defaults for shared engine parameters (`decision.*`,
    /// `planner.*`), applied beneath the caller's settings. A value measured
    /// for one codec must not silently change the others, so each backend
    /// opts in here with the evidence in a comment.
    const DEFAULT_PARAMS: &'static [(&'static str, f32)];

    /// This codec's fixed-QP profile: defaults that apply on top of
    /// [`CodecBackend::DEFAULT_PARAMS`] only when `rate.fixed_qp_profile` is
    /// on (the CLI turns it on for `--qp` without `--bitrate`). A static,
    /// content-independent frame-level pattern (QP offsets per cadence
    /// position, λ factors, per-position effort) suits fixed QP, where no
    /// rate control adapts it; the CBR defaults stay as they are.
    const FIXED_QP_PARAMS: &'static [(&'static str, f32)];

    /// Whether the backend can signal a second reference
    /// ([`CodecBackend::supports_second_reference`]) in a stream with
    /// temporal layers: the high-quality frame in the long-term slot beside
    /// the layer pattern's slots. Without it a configuration asking for both
    /// is refused, and the second reference alone drops the backend's own
    /// `layers.*` defaults.
    const SECOND_REFERENCE_WITH_LAYERS: bool = false;

    /// Whether frames may load and save their entropy context in slots
    /// beside their references ([`crate::ContextLink`], `context_chain.rs`); required.
    const CONTEXT_CHAIN: bool;

    /// Farthest back, in frames, the second reference may lie: what the
    /// backend's reference syntax can name. [`POC_SECOND_REFERENCE_REACH`] suits picture-order
    /// syntax with 8-bit LSBs (HEVC and VVC POC, AV2 order hints: pictures
    /// within half the LSB range, HEVC §8.3.1) with margin; a long-lived
    /// second reference (`refs.second_hold`) is refreshed at this age.
    const SECOND_REFERENCE_REACH: u64;

    /// Largest vector component, in whole luma samples, the backend's syntax
    /// can signal whatever the block and its predicted vectors. The engine
    /// keeps the vectors it makes up itself within it (the second
    /// reference's scaled seed, the stress test's far vectors); the search
    /// stays far inside. [`ENGINE_VECTOR_REACH`] is the engine vector's own range
    /// (HEVC, VVC and AV2 code at least that). A limit that depends on the
    /// stream (H.264's level, Table A-1) or on the predicted vector (a
    /// difference with no code) is refused per vector instead, with infinite
    /// [`CodecBackend::mode_bits`].
    const VECTOR_REACH: usize;

    /// Whether the backend codes [`BlockDecision::qp_offset`] with block-level
    /// QP syntax. The engine sends non-zero offsets only to backends that do.
    const SUPPORTS_BLOCK_QP: bool;

    /// log2 of the side of the aligned square that shares one block
    /// quantizer (H.264 a macroblock, AV1 a superblock, whose first block
    /// sets `CurrentQIndex`): the engine plans one offset per such square,
    /// so every leaf inside it gets the same [`BlockDecision::qp_offset`].
    /// 0: each leaf has its own.
    const BLOCK_QP_LOG2: u8;

    /// Distinct non-zero block offsets one frame can code (VP9: the seven
    /// segments besides the frame quantizer's); unlimited where the syntax
    /// codes any offset per block. Block AQ rounds its heuristic terms onto
    /// a grid that fits, so the offsets rate control plans are the ones the
    /// codec codes (`aq.rs`).
    const BLOCK_QP_OFFSETS: usize;

    /// Whether the backend applies [`FramePlan::lambda_scale`]: rate control
    /// plans past the largest quantizer (`rate.lambda_headroom_octaves`)
    /// only for backends that do. Scaling λ alone is not enough: residual
    /// decisions must follow the planned step too (zero-residual bounds or
    /// dead zone × √`lambda_scale`, RD residual checks at the scaled λ), or
    /// skipped blocks drift until their residual costs more than before
    /// (HEVC and AV1 with λ alone: `crowd_mot20_06` at 150 kbps, rate +25%
    /// and +1%, -2 to -3 dB). Required: all six take it since 2026-12-04
    /// (VVC and AV2 had silently planned with none).
    const SUPPORTS_LAMBDA_HEADROOM: bool;

    /// The block-quantizer grid of this backend as configured:
    /// ([`Self::BLOCK_QP_LOG2`], [`Self::BLOCK_QP_OFFSETS`]) unless its
    /// block-QP syntax depends on its settings (AV1 `av1.segment_qp`:
    /// 8x8 segment ids with up to seven offsets, instead of one delta per
    /// superblock).
    fn block_qp_grid(&self) -> (u8, usize) {
        (Self::BLOCK_QP_LOG2, Self::BLOCK_QP_OFFSETS)
    }

    /// Whether the engine may send non-zero [`BlockDecision::qp_offset`]s
    /// (AQ, a plugged rate controller's block maps or the syntax stress
    /// test), set before the first frame: at construction, and again when a
    /// rate controller is installed before it. Backends whose block-QP
    /// syntax costs bits even at offset 0 (AV1 `delta_q_present`, the HEVC
    /// and VVC picture parameter sets) set it up only when enabled, so other
    /// streams spend nothing on it.
    fn set_block_qp(&mut self, enabled: bool);

    /// The native quantizer offset the backend will code for a block the
    /// engine wants coded `requested` steps from the frame quantizer
    /// (non-zero; asked before each such block is decided). Codecs that can
    /// code any offset return it unchanged; VP9, with at most eight
    /// segment quantizers a frame, returns the nearest it can code. The
    /// engine ranks, codes and budgets the block with the answer.
    fn block_qp_offset(&mut self, requested: i16) -> i16;

    /// Bits the current frame's block data has taken so far, exact or
    /// estimated to within a few bytes (a deferred coder may price its
    /// logged symbols), read between superblock rows by in-frame rate
    /// control (`in_frame_rate.rs`) and by the static-trial labels. Required,
    /// with no default (like [`CodecBackend::kept_leaf`]): until 2026-12-04
    /// VP9 fell to a default `None` and in-frame rate control silently did
    /// nothing there. `None`: nothing to report for this frame (no coder
    /// yet), and the frame is not steered.
    fn coded_bits(&mut self) -> Option<f64>;

    /// Create a backend for `config`, rejecting anything the codec (or this
    /// implementation of it) cannot code.
    ///
    /// # Errors
    ///
    /// A [`ConfigError`] naming the offending setting.
    fn new(config: &EncoderConfig) -> Result<Self, ConfigError>
    where
        Self: Sized;

    /// Luma samples this codec's in-loop filters (deblocking, SAO, CDEF) can
    /// carry a sample's influence across an edge: intra refresh keeps clean
    /// predictions that far from the dirty region (`refresh.rs`).
    fn loop_filter_reach(&self) -> usize;

    /// Continue the stream `previous` was coding, after a mid-stream
    /// reconfiguration rebuilt this backend for a new picture size
    /// (`Encoder::set_resolution`): carry over state whose values must
    /// change between consecutive pictures (H.264 `idr_pic_id`).
    fn continue_from(&mut self, previous: &Self)
    where
        Self: Sized;

    /// The encoder information message (`encoder_info.rs`): `payload` is
    /// `uuid_iso_iec_11578` followed by the settings text, written in the
    /// codec's informative syntax with the sequence headers of every key
    /// frame from now on (AV1, AV2: of the next key frame only; `None`:
    /// none). It must not change decoding. The
    /// default writes nothing (VP9 has no such syntax).
    fn set_encoder_info(&mut self, payload: Option<Vec<u8>>) {
        let _ = payload;
    }

    /// The rate the stream is delivered at under rate control (`None`: a
    /// fixed quantizer), for the level the sequence headers of the next key
    /// frame on signal ([`crate::StreamRate`]). It must not change the
    /// coded pictures. The default ignores it (the codec has no level
    /// syntax, or signals none).
    fn set_stream_rate(&mut self, rate: Option<crate::StreamRate>) {
        let _ = rate;
    }

    /// Whether this backend codes an inter frame predicted from any
    /// reference slot and refreshing any set of slots, as the long-term
    /// reference needs (`ltr.rs`: slot 1 beside a flat chain's slot 0).
    fn supports_long_term_reference(&self) -> bool;

    /// Whether inter frames may carry a second reference
    /// ([`FrameReferences::secondary`], `refs.second`): the backend then
    /// signals both references, a per-block reference choice
    /// ([`BlockDecision::reference`]) and prediction from either. The
    /// second one lives in the long-term slot, as with
    /// [`CodecBackend::supports_long_term_reference`].
    fn supports_second_reference(&self) -> bool;

    /// Whether the current inter frame supports compound inter prediction
    /// ([`ReferenceChoice::Compound`], averaging [`ReferenceChoice::Primary`]
    /// and [`ReferenceChoice::Secondary`]; `AV1 §5.11.25`, `AV1 §7.11.3.15`).
    ///
    /// Read only where [`CodecBackend::COMPOUND`] is provided; `false` is
    /// the answer of a backend without the family.
    fn supports_compound_reference(&self) -> bool {
        false
    }

    /// Whether the backend implements compound prediction
    /// ([`CodecBackend::supports_compound_reference`],
    /// [`CodecBackend::compound_mode_bits`],
    /// [`CodecBackend::encode_compound_block`]).
    const COMPOUND: Support;

    /// Whether the backend implements low-delay bi-prediction from the
    /// primary reference at two vectors
    /// ([`CodecBackend::supports_primary_pair`],
    /// [`CodecBackend::pair_merge_candidates`],
    /// [`CodecBackend::primary_pair_mode_bits`]); `decision.bi_pair` is
    /// refused without it.
    const PRIMARY_PAIR: Support;

    /// Whether the backend answers [`CodecBackend::coded_zero_copy`] from its
    /// own record of its coded blocks. The refined fast path
    /// (`decision.refined_skip`) runs only where it is provided; elsewhere the
    /// switch is inert and the codec keeps its early skip test, a whole path
    /// of its own (not refused: no setting is left without a decision).
    const CODED_COPIES: Support;

    /// Whether the current inter frame supports low-delay bi-prediction from
    /// the primary reference at two vectors ([`ReferenceChoice::PrimaryPair`];
    /// HEVC/VVC generalised B slices). The engine tries it only with
    /// `decision.bi_pair`.
    ///
    /// Read only where [`CodecBackend::PRIMARY_PAIR`] is provided.
    fn supports_primary_pair(&self) -> bool {
        false
    }

    /// The two-hypothesis merge candidates of `block` (the codec signals
    /// their motion in a few bits): each as its first vector, into the
    /// primary reference, and its second half, a
    /// [`ReferenceChoice::PrimaryPair`] or [`ReferenceChoice::Compound`].
    /// Only called when [`CodecBackend::supports_primary_pair`] is true.
    fn pair_merge_candidates(&mut self, block: &Block, out: &mut Vec<(Mv, ReferenceChoice)>) {
        let _ = (block, out);
        unreachable_hook("pair_merge_candidates", Self::PRIMARY_PAIR)
    }

    /// The coded luma cost (as [`CodecBackend::final_coded_cost`]) of
    /// `block` predicted by `pair` ([`ReferenceChoice::PrimaryPair`] or
    /// [`ReferenceChoice::Compound`]) with first vector `first_mv` into
    /// `references[0]` and its second half into `references[1]`; `None`
    /// when the backend cannot price it.
    fn pair_coded_cost(
        &mut self,
        source: &Source<'_>,
        references: [&Picture; 2],
        block: &Block,
        (first_mv, pair): (Mv, ReferenceChoice),
    ) -> Option<f32> {
        let _ = (source, references, block, first_mv, pair);
        None
    }

    /// Estimated bits to signal [`ReferenceChoice::PrimaryPair`] prediction
    /// of `block` at `first_mv` and `second_mv` (prediction direction,
    /// reference indices, both vector differences; residual excluded). Used
    /// by `decision/compound.rs` when [`CodecBackend::supports_primary_pair`]
    /// is true.
    fn primary_pair_mode_bits(&mut self, block: &Block, first_mv: Mv, second_mv: Mv) -> f32 {
        let _ = (block, first_mv, second_mv);
        unreachable_hook("primary_pair_mode_bits", Self::PRIMARY_PAIR)
    }

    /// Estimated bits to signal compound inter prediction of `block` from
    /// `primary_mv` and `secondary_mv` (mode, reference-pair, compound-mode,
    /// DRL and MV syntax; residual excluded). Used by `decision.rs` when
    /// [`CodecBackend::supports_compound_reference`] is true.
    fn compound_mode_bits(&mut self, block: &Block, primary_mv: Mv, secondary_mv: Mv) -> f32 {
        let _ = (block, primary_mv, secondary_mv);
        unreachable_hook("compound_mode_bits", Self::COMPOUND)
    }

    /// The reference the following [`CodecBackend::mv_candidates`],
    /// [`CodecBackend::mv_seeds`], [`CodecBackend::skip_vector`] and
    /// [`CodecBackend::mode_bits`] calls for `block` mean: their vectors
    /// are predicted from neighbours using that reference, and the mode's
    /// bits include its reference-index syntax. It is
    /// [`ReferenceChoice::Primary`] at the start of every block, and the
    /// engine selects it again before coding a block that predicts from
    /// the primary reference after trying the secondary one. Only called
    /// on backends that support a second reference.
    fn select_reference(&mut self, block: &Block, reference: ReferenceChoice);

    /// The engine's decisions for the next frame (`frame_context.rs`: the
    /// texture-energy term, loop-filter effort, first-key refinement flag,
    /// noise estimate and intra-refresh window), once per frame before
    /// [`CodecBackend::begin_frame`]. A backend keeps what its tools read
    /// and states why it ignores the rest.
    fn set_frame_context(&mut self, context: &crate::FrameContext);

    /// Whether intra refresh recovers this codec's decoders after a lost
    /// frame: the backend keeps its choices inside the window's rules
    /// ([`crate::FrameContext::refresh`]) and no other state a lost frame
    /// changes reaches later frames. Opt-in: the engine refuses intra
    /// refresh otherwise (`Encoder::set_intra_refresh`).
    const INTRA_REFRESH: bool;

    /// Re-read the [`CodecBackend::FRAME_PARAM_SPECS`] groups from `params`
    /// for the next frame, before [`CodecBackend::begin_frame`]. The engine
    /// calls it on every frame, and only when a preset gives some parameter
    /// a non-base frame value (`frame_role.rs`), so backends without such
    /// groups do nothing.
    fn set_frame_params(&mut self, params: &crate::ParamOverrides);

    /// The settings of this frame's light superblocks: every override of
    /// the frame with the `light.` values on top (`effort_class.rs`), or
    /// `None` when the frame has none. Called per frame after
    /// [`CodecBackend::set_frame_params`], before
    /// [`CodecBackend::begin_frame`]; the backend parses its
    /// [`CodecBackend::SUPERBLOCK_PARAMS`] from it once, so that
    /// [`CodecBackend::use_light_params`] is a cheap switch.
    fn set_light_params(&mut self, params: Option<&crate::ParamOverrides>) {
        let _ = params;
    }

    /// Code the following blocks with the light (`true`) or the frame's
    /// regular settings. Called before each inter superblock while the
    /// frame has light settings, and with `false` before
    /// [`CodecBackend::filter_frame`].
    fn use_light_params(&mut self, light: bool) {
        let _ = light;
    }

    /// The share of the last coded frame's area coded with no residual in
    /// any plane (skip), read after [`CodecBackend::commit_frame`] and only
    /// where a `filter.*` setting reads it (`filter_effort.rs`). Required:
    /// without it the shared frame filter effort silently did nothing on
    /// five codecs (codec-hook-inventory-2026-12-04.md). Each backend counts
    /// it from the frame's final block record when asked, so it costs
    /// nothing per block and survives node trials.
    fn coded_skip_share(&self) -> f32;

    /// log2 of the top-level coding unit: AV1 superblock, HEVC CTU, H.264
    /// macroblock. The engine walks the frame in units of this size.
    fn superblock_log2(&self) -> u8;

    /// The luma lines and columns of the source around a superblock that
    /// coding it reads (the engine fetches the superblock with them, adding
    /// its own directional intra estimate's reach where that runs).
    /// [`SourceReach::DEFAULT`]: the two lines above and columns left that
    /// intra estimates read.
    fn source_reach(&self) -> SourceReach;

    /// log2 of the smallest block the partition walk may produce.
    fn min_block_log2(&self) -> u8;

    /// log2 of the largest leaf the partition walk may produce; larger nodes
    /// always split. For a backend whose transforms do not yet cover every
    /// block size its syntax allows (AV2 codes the chroma transform at the
    /// chroma block size). The superblock: no limit.
    fn max_leaf_log2(&self) -> u8;

    /// log2 of the largest leaf whose transform codes every frequency of
    /// its residual. A larger leaf zeroes out its high frequencies (VVC's
    /// 64-point transform units code only their 32x32 lowest, H.266
    /// §7.4.11.x and §8.7.4), which the inter planner's variance model
    /// cannot see; it confirms such leaves with
    /// [`CodecBackend::inter_leaf_cost`] (`partition_plan.rs`, "Zero-out").
    /// The superblock: every leaf codes every frequency.
    fn full_spectrum_log2(&self) -> u8;

    /// The picture size the codec actually codes for a `width` x `height`
    /// input. Codecs whose syntax can only describe whole units larger than
    /// the minimum block (H.264 macroblocks) code a padded picture and
    /// signal a cropping window; the engine then pads the source by edge
    /// replication, walks the coded size, and crops the reconstruction back.
    /// The input size: no padding.
    fn coded_size(&self, width: usize, height: usize) -> (usize, usize);

    /// The size of the pictures the engine codes for a stream of `width` x
    /// `height`: the stream size, or smaller for a backend that codes
    /// reduced pictures and has the decoder scale them back normatively
    /// (AV1 superres, §7.16). The engine then resamples each source frame
    /// to this size (`source_scale.rs`) and works at it throughout;
    /// [`CodecBackend::coded_size`] pads it. The default is the stream size.
    fn frame_size(&self, width: usize, height: usize) -> (usize, usize) {
        (width, height)
    }

    /// The decoder's output for the last committed frame when it is not
    /// the engine's reconstruction: the upscaled picture of a backend whose
    /// [`CodecBackend::frame_size`] is smaller than the stream. `None` (the
    /// default) when the reconstruction is the output.
    fn output_picture(&self) -> Option<&Picture> {
        None
    }

    /// Whether inter frames may predict from references of another picture
    /// size (AV1 scaled references, §7.11.3.3), so the engine can change the
    /// coded picture size without a key frame
    /// ([`CodecBackend::set_frame_size`], `Encoder::set_coded_resolution`).
    fn supports_scaled_references(&self) -> bool {
        false
    }

    /// Code the following frames at `width` x `height` (the engine's coded
    /// picture size; the stream size and sequence header stay), predicting
    /// from references of the old size by scaled prediction. `references`
    /// is the reconstruction each engine reference slot holds right now,
    /// at the current size: the engine replaces its own copies with
    /// resampled proxies for its decisions, so the backend keeps these (or
    /// the normative pictures it already holds) as the references it
    /// predicts from until each slot is refreshed. Called only between
    /// frames and only when [`CodecBackend::supports_scaled_references`].
    ///
    /// # Errors
    ///
    /// A [`ConfigError`] when this backend or its configuration cannot
    /// switch sizes (the default).
    fn set_frame_size(
        &mut self,
        width: usize,
        height: usize,
        references: &[Option<&Picture>],
    ) -> Result<(), ConfigError> {
        let _ = (width, height, references);
        Err(ConfigError::Resolution(
            "this codec cannot change the picture size without a key frame",
        ))
    }

    /// Whether this backend can code [`FrameType::Inter`] frames yet. If not,
    /// the engine codes every frame as a key frame.
    fn supports_inter(&self) -> bool;

    /// Test only (`debug.random_decisions`, the syntax-coverage stress test):
    /// randomise the backend's own syntax choices with `rng` (how a vector
    /// is signalled, transform sizes and splits, skip, loop-filter
    /// parameters), keeping every stream legal. Called once, right after
    /// [`CodecBackend::new`], and only when the parameter is set; real
    /// encodes never call it. The default keeps the normal choices.
    fn enable_random_decisions(&mut self, _rng: crate::DebugRng) {}

    /// Whether this backend signals layered reference structures
    /// (`EncoderConfig::temporal_layers` above 1). If not, the engine
    /// rejects such configurations.
    fn supports_temporal_layers(&self) -> bool;

    /// Whether this backend supports spatial scalability (`spatial.layers > 1`).
    fn supports_spatial_layers(&self) -> bool {
        false
    }

    /// Maximum number of spatial layers (`spatial.layers`) this backend can code.
    fn max_spatial_layers(&self) -> u8 {
        if self.supports_spatial_layers() { 2 } else { 1 }
    }

    /// Configure multi-layer spatial scalability once at encoder construction.
    ///
    /// # Errors
    ///
    /// Rejects codec-specific incompatible tools (e.g. `av1.superres_denom > 8`
    /// or `grain.enable` if unsupported with spatial layers).
    fn configure_spatial(
        &mut self,
        config: &crate::spatial::SpatialConfig,
    ) -> Result<(), ConfigError> {
        let _ = config;
        Err(ConfigError::SpatialScalability(
            "not supported by this codec yet",
        ))
    }

    /// Prepare the backend for the next spatial layer picture inside a
    /// multi-layer temporal unit, called immediately before `begin_frame`.
    fn prepare_spatial_layer(&mut self, layer: SpatialLayerFrame) {
        let _ = layer;
    }

    /// Record the committed normative reconstruction of a spatial layer picture
    /// (`size` visible samples, refreshing `refresh`, or all slots when
    /// `refresh_all` is true) so inter-layer scaled references read exact
    /// normative pixels (`AV1 §7.11.3.3`, `AV1 §7.20`).
    fn commit_spatial_reference(
        &mut self,
        spatial_id: u8,
        recon: &Picture,
        size: (usize, usize),
        refresh: nc_analysis::link::SlotMask,
        refresh_all: bool,
    ) {
        let _ = (spatial_id, recon, size, refresh, refresh_all);
    }

    /// Finalize a multi-layer spatial temporal unit's coded bytes (`data`, the
    /// layers' pictures of `layer_lengths` bytes each) once all scheduled
    /// layers of the temporal unit have been encoded (VP9: the Annex B
    /// superframe index).
    fn finish_spatial_tu(&mut self, data: &mut Vec<u8>, layer_lengths: &[usize]) {
        let _ = (data, layer_lengths);
    }

    /// The bytes [`Self::finish_spatial_tu`] adds to a temporal unit of
    /// pictures of `layer_lengths` bytes whose last picture ends in
    /// `last_byte` (`None`: an ending not yet known, counted at the most it
    /// can add), exactly: what the unit's transmitted size adds to its
    /// pictures' (VP9: a lone frame's escape byte or the superframe index).
    /// 0 for a codec that adds nothing. Required, so a codec that frames its
    /// units cannot leave the rate control's account short by forgetting it.
    fn spatial_unit_overhead_bytes(&self, layer_lengths: &[usize], last_byte: Option<u8>) -> usize;

    /// log2 of the sub-block side at which this codec's intra prediction
    /// can change direction inside an inter-frame leaf, for the engine's
    /// directional intra estimate (`decision.intra_directional`,
    /// `intra_estimate.rs`). 6 gives each leaf (up to 64x64) one
    /// direction.
    fn intra_estimate_log2(&self) -> u8;

    /// Whole-sample residual variance per sample below which the engine
    /// does not refine a vector to sub-sample precision (the refinement then
    /// rarely pays for its search cost). 0 refines every block that is not
    /// predicted exactly. See `decision::refine_subpel` for measurements.
    fn subpel_skip_variance(&self) -> f32 {
        0.0
    }

    /// The codec's luma interpolation filter. `Some` selects the engine's
    /// SVT light-PD1 candidate flow, which ranks vectors with this filter
    /// (`decision::choose_inter_mode`); `None` keeps the bilinear ranking.
    fn luma_filter(&self) -> Option<nc_dsp::Filter>;

    /// The codec's exact luma interpolation filter for finalist re-ranking
    /// (`decision.exact_finalists`) when [`Self::luma_filter`] is `None`.
    fn exact_luma_filter(&self) -> Option<nc_dsp::Filter> {
        self.luma_filter()
    }

    /// Preserve exact fractional luma candidates for the following block encode.
    /// Other backends retain their existing prediction path at compile time.
    const CACHE_EXACT_LUMA: bool = false;

    /// Preserve exact candidate pixels in the unweighted ranking path,
    /// whose distortion intentionally has no prediction-energy penalty.
    const CACHE_UNWEIGHTED_LUMA: bool = false;

    /// Save an improving codec-filter candidate, tightly packed at block width.
    /// The reference picture stays unchanged through `encode_block`. Implementors
    /// must key reuse by block/vector and invalidate it when a new frame begins.
    fn cache_exact_luma(
        &mut self,
        block: &Block,
        mv: Mv,
        filter: nc_dsp::Filter,
        prediction: &[u8],
        stats: nc_dsp::Variance,
    );

    /// Whether final coding uses full-resolution luma statistics from the
    /// partition planner for a matching whole-pel primary prediction.
    const REUSE_PLANNED_LUMA_STATS: bool = false;

    /// Save the exact planner statistics for a whole-pel primary reference.
    fn reuse_planned_luma_stats(&mut self, _block: &Block, _mv: Mv, _stats: nc_dsp::Variance) {}

    /// Lagrange multiplier at the frame's quantiser: squared-error units per
    /// bit, used to trade prediction error against signalling cost when the
    /// engine ranks modes.
    fn lambda(&self) -> f32;

    /// Vectors the codec can signal cheaply for `block` in an inter frame
    /// (AV1: the NEAREST/NEAR stack and the global vector; HEVC: merge
    /// candidates; H.264: the predicted vector). Appended to `out`; the engine
    /// evaluates them alongside its own motion search result. Called for a
    /// block before [`CodecBackend::mode_bits`] and
    /// [`CodecBackend::encode_block`] of that same block.
    fn mv_candidates(&mut self, block: &Block, out: &mut Vec<Mv>);

    /// The skip-mode vector and cheaply signalled candidates for one
    /// full inter decision. Backends that derive them from the same motion
    /// list can build that list once.
    fn ranking_vectors(&mut self, block: &Block, out: &mut Vec<Mv>) -> Option<Mv> {
        let skip = self.skip_vector(block, 0);
        self.mv_candidates(block, out);
        skip
    }

    /// Further predicted vectors that only seed sub-sample refinement: the
    /// engine measures each with its cheap (bilinear) distortion beside the
    /// [`CodecBackend::mv_candidates`] vectors and refines the best of them
    /// all, but ranks a seed with the exact filter only if refinement keeps
    /// it. For long predictor lists whose later entries rarely win as they
    /// stand (AV2's DRL). Called right after `mv_candidates`.
    fn mv_seeds(&mut self, block: &Block, out: &mut Vec<Mv>);

    /// Optionally accept an integer predicted vector using already measured
    /// residual statistics, before normal candidate refinement/ranking. The
    /// default preserves full decisions; a backend owns any approximate
    /// confidence policy and validates its cached hint again during coding.
    fn prefer_cached_inter(
        &mut self,
        _block: &Block,
        _mv: Mv,
        _stats: nc_dsp::Variance,
        _lambda: f32,
    ) -> bool {
        false
    }

    /// The frame's quantiser as a fraction of the codec's range (0 finest,
    /// 1 coarsest: AV1 `base_q_idx / 255`, H.264/HEVC `QP / 51`), for the
    /// engine's quantiser-dependent decision thresholds.
    fn relative_quantizer(&self) -> f32;

    /// Estimated mode and vector bits that every inter leaf pays however it
    /// is predicted (the cheapest leaf coding at the current probabilities),
    /// for partition planning: four children pay it four times, so it
    /// weighs against splitting. Required: HEVC planned without it until
    /// 2026-12-04 (VP9 measured -4.4 % J with it, `partition_plan.rs`).
    /// Asked at most once per superblock, where `planner.leaf_bits_estimate`
    /// is on: each superblock's planner has its own cache
    /// (`encoder/picture_coding.rs`), not one per frame.
    fn planner_leaf_bits(&self) -> f32;

    /// Estimated bits of the partition decision for `node` (split or not),
    /// for partition planning on inter frames. Codecs whose partition syntax
    /// is implicit at this level (H.264 macroblocks) return 0.
    fn partition_bits(&self, node: &Block, split: bool) -> f32 {
        let _ = (node, split);
        0.0
    }

    /// Whether this backend can receive rectangular leaves (it declares
    /// [`CodecBackend::partition_shapes`]). The engine's per-leaf
    /// arithmetic is monomorphised on it: for square-only backends a leaf's
    /// width is its height at compile time, so they keep the square path's
    /// cost (callgrind: the general width/height path cost H.264 +0.35%).
    const RECTANGULAR_LEAVES: Support;

    /// The rectangular partitions (`shape.rs`) this backend can code for
    /// square `node` of the current frame as leaves, besides the quadtree
    /// split. The engine uses them only for nodes wholly inside the
    /// picture, and never under intra refresh. On inter frames it plans
    /// them, and their leaves are always predicted inter: the engine never
    /// chooses intra for them. On key frames the key RD search tries them
    /// (`planner.key_rd_shapes`), coded intra. None by default, which keeps
    /// the square quadtree; a backend declaring shapes sets
    /// [`CodecBackend::RECTANGULAR_LEAVES`].
    fn partition_shapes(&self, node: &Block) -> crate::ShapeSet {
        let _ = node;
        crate::ShapeSet::EMPTY
    }

    /// Estimated bits of coding square `node` as `shape` (every partition
    /// symbol of the node and its leaves), for partition planning.
    fn shape_bits(&self, node: &Block, shape: crate::PartitionShape) -> f32 {
        let _ = (node, shape);
        unreachable_hook("shape_bits", Self::RECTANGULAR_LEAVES)
    }

    /// Record that square `node` is partitioned as `shape`; called instead
    /// of [`CodecBackend::write_partition`] for such a node, and followed by
    /// the leaves in [`crate::PartitionShape::parts`] order. Only shapes
    /// from [`CodecBackend::partition_shapes`] are ever written.
    fn write_shape(&mut self, node: &Block, shape: crate::PartitionShape) {
        let _ = (node, shape);
        unreachable_hook("write_shape", Self::RECTANGULAR_LEAVES)
    }

    /// Estimated rate-distortion cost of coding key-frame `block` as one
    /// DC-intra leaf at its full transform size, in sample-SSE units with
    /// bits weighted by [`CodecBackend::lambda`]. It is measured on the source
    /// alone (no reconstruction), before the superblock is coded, for
    /// transform-aware key-frame partition planning. Takes `&mut self` only so
    /// a backend can reuse its coefficient scratch; it must not change coded
    /// state. `None` exactly when [`CodecBackend::supports_intra_leaf_cost`]
    /// is false.
    fn intra_leaf_cost(&mut self, source: &Source<'_>, block: &Block) -> Option<f32>;

    /// Estimated rate-distortion cost of coding inter-frame `block` as one
    /// leaf predicted from `reference` at `mv`: its luma reconstruction
    /// squared error plus [`CodecBackend::lambda`] times its mode and
    /// coefficient bits, with the entropy state as it stands. For partition
    /// planning (`planner.rect_rd`): it must not change coded state. `None`
    /// (the default) without such an estimate.
    fn inter_leaf_cost(
        &self,
        source: &Source<'_>,
        reference: &Picture,
        block: &Block,
        mv: Mv,
    ) -> Option<f32> {
        let _ = (source, reference, block, mv);
        None
    }

    /// Whether [`CodecBackend::final_coded_cost`] prices candidates in the
    /// current coding state. The final decision stage runs only then:
    /// without a pricing it could only keep the ranking's winner, and it
    /// replaces the DC intra test, so inter frames would lose intra (VP9
    /// fixed QP J +5.6 %, AV1 +2.4 %; docs/analysis/tools-that-hurt-2026-11-20.md).
    /// `false` leaves the ranking's own decision.
    fn prices_final_candidates(&self) -> bool;

    /// The final decision stage's intra screen of inter-frame `block`
    /// (`final_stage.rs`): the luma squared error of the codec's best
    /// whole-block intra prediction from the reconstruction `recon` (no
    /// residual) and its mode bits, as `(sse, bits)`. A later
    /// [`CodecBackend::final_coded_cost`] of [`FinalCandidate::Intra`] for
    /// the same block prices that prediction. `None` leaves
    /// intra to the ranking's own test.
    fn final_intra_screen(
        &mut self,
        source: &Source<'_>,
        recon: &Picture,
        block: &Block,
    ) -> Option<(f32, f32)>;

    /// The final decision stage's coded cost of `candidate` for inter-frame
    /// `block`: luma squared error after the codec's transform,
    /// quantisation and reconstruction plus [`CodecBackend::lambda`] times
    /// its macroblock bits (mode, vector and luma coefficients, chroma
    /// uncoded), with the entropy state as it stands. It must not change
    /// coded state. `None` without such a pricing.
    fn final_coded_cost(
        &mut self,
        source: &Source<'_>,
        reference: &Picture,
        block: &Block,
        candidate: FinalCandidate,
    ) -> Option<f32>;

    /// Start a whole-CU pricing trial of `block` (`cu_pricing.rs`): note
    /// the coded state the next [`CodecBackend::encode_block`] of `block`
    /// changes, so [`CodecBackend::undo_cu_trial`] can put it back. `false`
    /// (the default) for a codec without trials: the leaf is coded as
    /// decided.
    fn begin_cu_trial(&mut self, block: &Block, recon: &Picture) -> bool {
        let _ = (block, recon);
        false
    }

    /// The coded cost of `block` as the last [`CodecBackend::encode_block`]
    /// coded it: squared error of every plane (chroma weighted as the
    /// codec's rate-distortion decisions weigh it) plus
    /// [`CodecBackend::lambda`] times its estimated bits.
    fn cu_trial_cost(&mut self, block: &Block, source: &Source<'_>, recon: &Picture) -> f32 {
        let _ = (block, source, recon);
        f32::INFINITY
    }

    /// Put the coded state back as [`CodecBackend::begin_cu_trial`] found
    /// it (it may be undone again until the next trial begins).
    fn undo_cu_trial(&mut self, recon: &mut Picture) {
        let _ = recon;
    }

    /// The leaf's pricing has ended (the CU last coded is kept).
    fn end_cu_trial(&mut self) {}

    /// The vector whole-CU pricing codes an intra leaf at instead (the
    /// codec's cheapest-to-signal inter vector). The default is
    /// [`CodecBackend::skip_vector`].
    fn cu_trial_skip_vector(&mut self, block: &Block) -> Option<Mv> {
        self.skip_vector(block, 0)
    }

    /// Whether the codec implements node trials
    /// ([`CodecBackend::begin_node_trial`] and the calls after it), which
    /// the RD partition search (`planner.rd_split`) needs. Without them the
    /// planned partition is coded.
    const NODE_TRIALS: bool = false;

    /// Start a partition trial of inter-frame `node` (inside the picture;
    /// `rd_split.rs`): note the coded state that coding the node's
    /// partition flags and CUs changes, so
    /// [`CodecBackend::undo_node_trial`] can put it back. Trials nest (a
    /// quad split's children open their own) and end in reverse order.
    /// Called only where [`CodecBackend::NODE_TRIALS`].
    fn begin_node_trial(&mut self, node: &Block, recon: &Picture) {
        let _ = (node, recon);
        unreachable!("NODE_TRIALS is false");
    }

    /// Start a node trial that is only priced and ended, never undone or
    /// kept (a node with one candidate, a shape's part): a backend whose
    /// snapshot is costly notes only what the price needs. By default a
    /// full [`CodecBackend::begin_node_trial`].
    fn begin_node_pricing(&mut self, node: &Block, recon: &Picture) {
        self.begin_node_trial(node, recon);
    }

    /// The coded cost of everything coded since the innermost open node
    /// trial began: squared error of every plane over its node (chroma
    /// weighted as in [`CodecBackend::cu_trial_cost`]) plus
    /// [`CodecBackend::lambda`] times the estimated bits of its partition
    /// flags and CUs.
    fn node_trial_cost(&mut self, source: &Source<'_>, recon: &Picture) -> f32 {
        let _ = (source, recon);
        f32::INFINITY
    }

    /// Put the coded state back as the innermost open node trial found it
    /// (the trial stays open: it may be coded and undone again).
    fn undo_node_trial(&mut self, recon: &mut Picture) {
        let _ = recon;
    }

    /// Note what is coded since the innermost node trial began as its
    /// kept candidate (replacing any kept before), for
    /// [`CodecBackend::restore_node_candidate`].
    fn keep_node_candidate(&mut self, recon: &Picture) {
        let _ = recon;
    }

    /// Put the innermost node trial's kept candidate back as it was coded.
    fn restore_node_candidate(&mut self, recon: &mut Picture) {
        let _ = recon;
    }

    /// End the innermost node trial, keeping what is coded.
    fn end_node_trial(&mut self) {}

    /// The innermost node trial's cost in its two parts, as
    /// [`CodecBackend::node_trial_cost`] combines them (`None` where the
    /// backend does not split it): what a learned gate reads after the first
    /// candidate (`labels.rs`).
    fn node_trial_parts(&mut self, source: &Source<'_>, recon: &Picture) -> Option<NodeTrialParts> {
        let _ = (source, recon);
        None
    }

    /// What the coding since the innermost node trial (or pricing) began
    /// coded ([`NodeTrialSummary`]), as the trial's state holds it: after an
    /// undo it starts again from nothing, after a restore it is the kept
    /// candidate's. `None` where the backend keeps none (the default).
    fn node_trial_summary(&self) -> Option<NodeTrialSummary> {
        None
    }

    /// Whether the CU last coded is a skip CU (no residual, predicted from
    /// a signalled candidate): the partition search then tries nothing
    /// smaller. `false` (the default) where unknown.
    fn last_cu_skipped(&self) -> bool {
        false
    }

    /// Whether [`CodecBackend::intra_leaf_cost`] is implemented. Without it,
    /// `planner.intra_plan = 2` keeps the configured fixed key-frame size.
    /// Required: each codec states it (H.264 has one leaf size, nothing to
    /// plan).
    fn supports_intra_leaf_cost(&self) -> bool;

    /// The vector of the codec's cheapest skip syntax for `block` (H.264
    /// `P_Skip`'s predicted vector, HEVC and VVC merge candidate 0, the
    /// AV1 family's nearest vector), given that `after_run` zero-vector
    /// skips are still to be written right before it in its row
    /// ([`CodecBackend::code_skip_run`]; 0 outside runs). The engine's
    /// skip test asks the block at this vector before any search
    /// (`encoder/static_skip.rs`), and where it wins candidate ranking
    /// with a residual negligible against λ, sub-sample refinement is not
    /// run (`decision.rs`, `SKIP_NO_REFINE_LAMBDAS`). `None`
    /// where the codec has no such vector here: the skip test then asks
    /// the zero vector.
    fn skip_vector(&mut self, block: &Block, after_run: usize) -> Option<Mv>;

    /// The codec's inter prediction of `block` at `mv` from `reference`,
    /// for `planes`, written into `recon`: exactly what coding the block
    /// at `mv` with no residual reconstructs there. The engine's skip test
    /// (`encoder/static_skip.rs`) tests a skip candidate that is not a
    /// whole-sample copy on it, luma first and chroma only where luma
    /// passes, and an accepted block's reconstruction is this prediction:
    /// it is not predicted again. Returns `false` where the backend does
    /// not predict here (such candidates are not offered).
    fn predict_at(
        &mut self,
        block: &Block,
        mv: Mv,
        reference: &Picture,
        planes: SkipPlanes,
        recon: &mut Picture,
    ) -> bool;

    /// Whether the codec takes the engine's skips in its current state:
    /// not where its prediction is not the picture the engine tests and
    /// copies, or its decisions are not the engine's.
    fn takes_static_skips(&self) -> bool;

    /// The skip syntax: code the next [`CodecBackend::encode_block`] of
    /// `block` as an inter block at `mv` with no residual, in the codec's
    /// cheapest syntax for that. The engine's skip test accepted the
    /// block and wrote its reconstruction (`encoder/static_skip.rs`).
    /// Returns `false` where the codec cannot code that here
    /// (H.264 `P_Skip` carries no vector, so only its predicted one): the
    /// block is then decided as usual.
    fn arm_skip(&mut self, block: &Block, mv: Mv) -> bool;

    /// What the [`CodecBackend::encode_block`] just made of leaf `block`
    /// coded ([`KeptLeaf`]): its final prediction and whether it coded a
    /// residual per plane, read right after that call from the state the
    /// coding left (no recomputation). Required, with no default: every
    /// engine reader of a coded leaf's facts depends on it, and a default
    /// silently half-enabled the static evidence's neighbours on the codecs
    /// that kept it (HEVC, VP9, VVC, AV2 reported no copies; 2026-12-04).
    fn kept_leaf(&self, block: &Block) -> KeptLeaf;

    /// Whether the block of the codec's smallest size at `unit`'s position,
    /// coded earlier in the coding in progress, is a zero-vector copy of the
    /// primary reference with no luma residual ([`KeptLeaf::zero_copy`]),
    /// read from the codec's own record of its coded blocks (its motion
    /// vector prediction keeps one) at any time until the coding ends;
    /// false where it is not coded yet. The refined fast path's neighbour
    /// test (`decision::refined_static`) reads it: the engine keeps no copy
    /// of that state. Read only where [`CodecBackend::CODED_COPIES`] is
    /// provided.
    fn coded_zero_copy(&self, unit: &Block) -> bool {
        let _ = unit;
        unreachable_hook("coded_zero_copy", Self::CODED_COPIES)
    }

    /// Whether the [`CodecBackend::encode_block`] just made of inter `block`
    /// left its luma an exact copy of the primary reference at the zero
    /// vector (zero motion, no luma residual), before the loop filters. The
    /// engine's reuse term then keeps the block's measured error instead
    /// of measuring it again (`reuse.rs`). The default reports no copies,
    /// which is always correct, only slower. Interim: a second notion
    /// beside [`CodecBackend::kept_leaf`]'s [`KeptLeaf::zero_copy`]; the
    /// reuse term moves onto that (stream-changing on VP9, VVC and AV2, to
    /// be measured) and this is then deleted
    /// (docs/handoff/static-detect.md, "Kept leaves").
    fn copied_reference(&self, block: &Block) -> bool {
        let _ = block;
        false
    }

    /// The frame quantizer's inter dead zones `[luma, chroma]`: the largest
    /// magnitude of an orthonormal transform coefficient, in residual
    /// sample units, that still quantises to zero at the quantizer the
    /// frame's blocks are coded at. The one number per plane the shared
    /// static test (`static_test.rs`) reads from a codec; `None` where the
    /// codec takes no part in it.
    fn dead_zones(&self) -> Option<[f32; 2]>;

    /// The shared static test's finer bounds `[luma 4x4, chroma 4x4,
    /// chroma DC]`: the SADs of a 4x4 luma block, a 4x4 chroma block and an
    /// 8x8 chroma block within which the frame quantizer leaves the
    /// zero-vector residual uncoded (H.264's static skip bounds, the
    /// definition every codec shares), before the preset's scale
    /// (`decision.static_skip`). By default those of
    /// [`CodecBackend::dead_zones`] while the codec
    /// [`CodecBackend::takes_static_skips`].
    fn static_sad_limits(&self) -> Option<[u32; 3]> {
        self.takes_static_skips()
            .then(|| self.dead_zones())
            .flatten()
            .map(crate::static_test::sad_limits)
    }

    /// Whether the backend codes skip runs ([`CodecBackend::code_skip_run`])
    /// under its current settings; the default does not.
    fn codes_skip_runs(&self) -> bool {
        false
    }

    /// Write `count` blocks of `start`'s size, `start` and the ones right of
    /// it in its row, as skips at the zero vector, with the state later
    /// blocks read from them; their reconstruction is the engine's copy
    /// of the reference (`encoder/skip_run.rs`). Only called for blocks the
    /// engine's skip test accepted at a zero [`CodecBackend::skip_vector`].
    fn code_skip_run(&mut self, start: &Block, count: usize) {
        let _ = (start, count);
        unreachable!("skip runs are only formed where codes_skip_runs");
    }

    /// The motion search's whole-sample vectors of the 8x8 sub-blocks of an
    /// inter `block` (at least 16x16), raster order within the block
    /// (`(size / 8)²` entries; zero where the search has no result). Called
    /// on inter frames right before [`CodecBackend::encode_block`] of that
    /// block, whatever mode the engine chose. Codecs that can split a block's
    /// motion finer than the engine's partition (H.264 16x8 / 8x16 / 8x8
    /// macroblock partitions) use these as candidate vectors; the default
    /// ignores them.
    fn sub_block_motion(&mut self, block: &Block, vectors: &[Mv]) {
        let _ = (block, vectors);
    }

    /// Whether [`CodecBackend::sub_block_motion`] is worth calling: gathering
    /// the vectors walks the motion field per leaf (about 1% of H.264 P-frame
    /// instructions), so the engine skips it for codecs that ignore them.
    fn wants_sub_block_motion(&self) -> bool {
        false
    }

    /// Estimated bits to signal `mode` for `block` (mode and vector syntax
    /// only; the residual is not included). Only used for ranking.
    fn mode_bits(&self, block: &Block, mode: &PredictionMode) -> f32;

    /// Prepare the part of inter-mode pricing shared by all candidates of a
    /// block. Caching a candidate's prediction can still mutate the backend
    /// while ranking, so the returned estimator owns any prepared state.
    fn inter_mode_pricer(&self, _block: &Block) -> impl Fn(&Self, &Block, Mv) -> f32 + use<Self> {
        |backend, block, mv| backend.mode_bits(block, &PredictionMode::Inter(mv))
    }

    /// Whether frame quantizers are owned by rate control rather than fixed-QP boosts.
    fn set_rate_control_enabled(&mut self, enabled: bool);

    /// Quantization step at an actual frame QP/qindex, for bitrate modelling.
    fn rate_control_quantizer_step(&self, quantizer: u32) -> f64;

    /// The rate model's calibration for this codec's quantizer scale; the
    /// default suits the H.264/HEVC QP scale of the default
    /// [`CodecBackend::rate_control_quantizer_step`].
    fn rate_model(&self) -> crate::RateModel;

    /// Start a frame, resetting entropy state and using the planned quantizer.
    fn begin_frame(&mut self, plan: &FramePlan);

    /// Start the superblock whose top-left luma sample is `(x, y)`.
    fn begin_superblock(&mut self, x: usize, y: usize);

    /// Record the partition decision for `node`: `split` into four square
    /// quadrants or not. Called for every node the walk visits, including
    /// leaves (`split == false`) and nodes whose split is forced by the
    /// frame edge; the backend writes whatever its syntax requires.
    fn write_partition(&mut self, node: &Block, split: bool);

    /// Code one leaf block: predict, transform, quantise, write its syntax
    /// and write the reconstruction of all three planes into `recon`.
    /// `reference` is the reconstruction of the reference slot
    /// `decision.reference` names (borders extended); it is `Some` exactly
    /// on inter frames.
    fn encode_block(
        &mut self,
        block: &Block,
        decision: &BlockDecision,
        source: &Source<'_>,
        reference: Option<&Picture>,
        recon: &mut Picture,
    );

    /// Code one two-hypothesis leaf block, averaging `primary_reference` (at
    /// `decision.mode`) and `secondary_reference` at the second vector:
    /// `decision.reference` is [`ReferenceChoice::Compound`] (its
    /// `secondary_mv`; only called when
    /// [`CodecBackend::supports_compound_reference`] is true) or
    /// [`ReferenceChoice::PrimaryPair`] (its `second_mv`, with
    /// `secondary_reference` the primary reference again; only when
    /// [`CodecBackend::supports_primary_pair`] is true).
    fn encode_compound_block(
        &mut self,
        block: &Block,
        decision: &BlockDecision,
        source: &Source<'_>,
        primary_reference: &Picture,
        secondary_reference: &Picture,
        recon: &mut Picture,
    ) {
        let _ = (
            block,
            decision,
            source,
            primary_reference,
            secondary_reference,
            recon,
        );
        unreachable_hook("encode_compound_block", Self::COMPOUND)
    }

    /// How this backend filters inside the coding pass, superblock row by
    /// row behind coding (`row_filter.rs`, then
    /// [`CodecBackend::filter_superblock_row`]); `None`: the whole picture
    /// after its last block ([`CodecBackend::filter_frame`]).
    fn row_filter(&self) -> Option<crate::RowFilter>;

    /// In-loop filtering, in place, of superblock row `row` by a backend with
    /// a [`CodecBackend::row_filter`], once per row in order (`row_filter.rs`).
    /// `source` fetches the coded source a band (or superblock) at a time,
    /// for the filter searches that measure against it.
    fn filter_superblock_row(
        &mut self,
        source: &mut SourceFetch<'_>,
        recon: &mut Picture,
        row: usize,
    ) {
        let _ = (source, recon, row);
        unreachable_hook("filter_superblock_row", WHOLE_PICTURE_FILTER);
    }

    /// Before each coding of a frame: who reads it once finished. The
    /// backend answers what its in-loop filters do in the encoder.
    ///
    /// A picture nothing reads (`!picture.read`) need not be filtered here:
    /// a decoder filters it from the syntax alone, so the stream stays
    /// conformant as long as every filter syntax element is written exactly
    /// as on a read frame; only the encoder's own copy of the picture stops
    /// being what a decoder outputs, and nothing reads that copy. A backend
    /// whose filter syntax needs no filtered samples for this frame returns
    /// [`FilterWork::SignalledOnly`] and the engine calls none of its
    /// filter hooks (H.264: the slice header's deblocking; VP9: the frame
    /// header's level, where no chroma control reads the picture's error).
    /// A backend whose syntax is still being chosen from samples (a
    /// strength search) returns [`FilterWork::Samples`], is called as
    /// usual, and leaves out by itself the sample work no choice reads
    /// (AV1, AV2: the CDEF application behind a reused or probed strength).
    ///
    /// A backend that measures statistics for later frames on the finished
    /// picture skips them where `!picture.feeds_later_frames`; such a
    /// measurement is a reader of the picture, so it comes before the rule
    /// above.
    fn set_picture_use(&mut self, picture: PictureUse) -> FilterWork;

    /// In-loop filtering, in place, of the finished picture by a backend
    /// without a [`CodecBackend::row_filter`], after the last block and
    /// before `end_frame`; `recon` holds every block's unfiltered
    /// reconstruction (intra prediction must see unfiltered samples).
    /// `source` fetches the coded source a band (or superblock) at a time,
    /// for filters whose strength the encoder chooses by measuring
    /// distortion.
    fn filter_frame(&mut self, source: &mut SourceFetch<'_>, recon: &mut Picture) {
        let _ = (source, recon);
        unreachable_hook("filter_frame", ROW_FILTER);
    }

    /// Finish the frame and return its bitstream unit (one AV1 temporal
    /// unit, or the H.264/HEVC access unit's NAL units in Annex B form).
    /// With [`CodecBackend::RECODE`] this must not commit state that later
    /// frames read: the engine may discard the unit and code the frame
    /// again from [`CodecBackend::begin_frame`].
    fn end_frame(&mut self) -> Vec<u8>;

    /// What the backend chose for itself in coding a leaf (transform size,
    /// interpolation filter, intra modes, ...): recorded after each leaf
    /// and handed back when a re-code replays the leaf
    /// (`decision_replay.rs`, `rate.recode_replay`). `()` for a backend
    /// that searches nothing it could keep.
    type LeafChoices: Copy + std::fmt::Debug + PartialEq;

    /// The choices of the leaf [`CodecBackend::encode_block`] (or
    /// [`CodecBackend::encode_compound_block`]) coded last; `None` (the
    /// default) when the backend keeps none.
    fn coded_leaf_choices(&self) -> Option<Self::LeafChoices> {
        None
    }

    /// Code the next leaf with these choices, recorded from its previous
    /// coding, instead of searching them: only what depends on the
    /// quantizer is coded again. The default ignores them.
    fn replay_leaf_choices(&mut self, choices: Self::LeafChoices) {
        let _ = choices;
    }

    /// Whether this backend honours the recode contract: `begin_frame`
    /// derives the frame's state from its plan and committed state only
    /// (so calling it again restarts the same frame), `end_frame` commits
    /// nothing, and every change later frames read happens in
    /// [`CodecBackend::commit_frame`]. Only then may rate control re-code a
    /// frame that would overflow the buffer (`rate.recode_overflow`).
    const RECODE: bool;

    /// Commit the state later frames read (reference contexts, counters,
    /// the previous frame's syntax) once the unit `end_frame` returned is
    /// final. Called exactly once per coded frame.
    fn commit_frame(&mut self);

    /// What the frame's filter searches decided, per tool (`filter_outcome.rs`),
    /// read after [`CodecBackend::commit_frame`]. Empty by default: the
    /// codec searches no filter, or does not count.
    fn filter_outcomes(&self) -> Vec<(crate::FilterTool, crate::FilterOutcome)> {
        Vec::new()
    }
}

/// The rectangular shapes `backend` declares for `node` whose leaves are no
/// smaller than its minimum block.
pub(crate) fn legal_shapes<B: CodecBackend>(backend: &B, node: &Block) -> crate::ShapeSet {
    let min = backend.min_block_log2();
    backend
        .partition_shapes(node)
        .iter()
        .filter(|shape| shape.log2_min_side(node.log2_size()) >= min)
        .fold(crate::ShapeSet::EMPTY, crate::ShapeSet::with)
}
