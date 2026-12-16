//! The frame loop: drives a [`CodecBackend`] over every frame and block.
//!
//! `Encoder::encode_frame` codes a frame as a sequence of stages, each in
//! its own module:
//!
//! 1. input and staging (`staging.rs`): the source buffer, frame hold and
//!    rate control's drops (`held_frames.rs`);
//! 2. frame decisions on structure (`frame_schedule.rs`) around the
//!    frame-level pre-pass, the frame analysis at the frame role's search
//!    settings (`frame_tools.rs`): the frame type, its place in the temporal
//!    structure (`structure.rs`: which slots it predicts from and refreshes),
//!    long-term and second references;
//! 3. per-block analysis (`block_plan.rs`): the reuse term and block AQ;
//! 4. frame decisions on rate (`rate_plan.rs`): quantizer and rate plan;
//! 5. the frame's tool settings from its role (`frame_tools.rs`);
//! 6. coding (`picture_coding.rs`, `block_walk.rs`, `inter_leaf.rs`,
//!    `reference_choice.rs`): the superblock walk with the row filter behind
//!    it (`row_filter.rs`), re-coded while rate control finds it too big;
//! 7. frame-end measurements and the reference update (`frame_end.rs`).
//!
//! Construction (`construct.rs`), the caller's controls (`controls.rs`,
//! `receiver_reports.rs`) and mid-stream changes (`reconfigure.rs`) live
//! beside the loop.

use nc_analysis::preanalysis::PreAnalysis;
use nc_analysis::still::StillMap;
use nc_analysis::{Analyzer, MotionAnalysis};
use nc_common::{Picture, PlaneView, PlaneViewMut, RawFrame, Source, SourceFetch};
use nc_dsp::Dsp;

use crate::aq::BlockAq;
use crate::backend::{CodecBackend, FrameType, PictureUse};
use crate::coded_blocks::CodedBlock;
use crate::config::{EncoderConfig, FrameRate};
use crate::context_chain::ContextChain;
use crate::decision::DecisionScratch;
use crate::depth_context::DepthContext;
use crate::effort_class::{LightOverlay, LightParams};
use crate::encoder_info::EncoderInfo;
use crate::feedback::{LossFeedback, ReferencedFrames};
use crate::filter_outcome::FilterOutcomeStats;
use crate::forced_skip::ForcedSkips;
use crate::frame_context::FrameContext;
use crate::frame_role::{EffortOverlay, FrameRole};
use crate::hold::FrameHold;
use crate::in_frame_rate::InFrameRate;
use crate::inheritance::Inheritance;
use crate::key_clock::KeyClock;
use crate::labels::Labeller;
use crate::ltr::{LongTermReference, LtrAction};
use crate::moving_camera::MovingCamera;
use crate::noise_skip::NoiseMap;
use crate::params::{AnalysisParams, DecisionParams, FilterParams, PlannerParams};
use crate::partition_plan::NodeMargins;
use crate::psy::ActivityMap;
use crate::psy_rd::{PsyParams, PsyRd, SourceEnergies};
use crate::qp_cadence::{LayerLadder, QpCadence};
use crate::random_decisions::RandomDecisions;
use crate::rate_control::api::RealisedLeaf;
use crate::rate_control::block_terms::reuse::ReuseRefine;
use crate::rate_control::{ForcedQuantizer, RateMisprediction};
use crate::references::ReferencePool;
use crate::refresh::{RefreshSweep, RefreshWindow};
use crate::resolution::ResolutionPolicy;
use crate::resolution_evidence::HalfSizeProbe;
use crate::second_reference::SecondReference;
use crate::source_scale::PictureResampler;
use crate::startup_lookahead::StartupLookahead;
use crate::still_plan::StillPlan;
use crate::structure::{FrameReferences, TemporalStructure};
use crate::threshold_control::ThresholdControl;
use crate::timeline::{FrameTime, Timeline};
use crate::transplant::Transplant;
use decision_replay::DecisionReplay;

mod block_plan;
mod block_walk;
mod construct;
mod controls;
#[path = "decision_replay.rs"]
mod decision_replay;
#[path = "engine_trial.rs"]
mod engine_trial;
mod frame_end;
mod frame_schedule;
mod frame_tools;
mod held_frames;
mod inter_leaf;
mod label_coding;
mod picture_coding;
mod plugged_blocks;
mod plugged_config;
mod plugged_layers;
mod plugged_rate;
mod plugged_spatial;
mod plugged_stats;
mod plugged_steering;
mod plugged_strict;
mod plugged_structure;
mod rate_plan;
#[path = "rd_split.rs"]
mod rd_split;
mod receiver_reports;
mod recon_analysis;
mod reconfigure;
mod reference_choice;
mod retained;
mod search_seeds;
mod settings_report;
mod skip_run;
#[path = "spatial_encode.rs"]
mod spatial_encode;
mod staging;
mod static_skip;
mod static_trial;
mod unseen;
use frame_end::coded_frame;
use picture_coding::frame_inputs;
/// The partition planner seeds its searches the way coding does.
pub(crate) use search_seeds::{MAX_TILING_SQUARES, search_vector, search_vectors};
use staging::{Padding, analysed_size, source_padding};

pub use construct::validate_params;
pub use retained::RetainedSamples;
use spatial_encode::SpatialSession;
pub use spatial_encode::{LayerFrameMetadata, SpatialReferenceStats};

/// Border kept around reconstructions. Prediction clamps reference
/// coordinates itself, so this only needs to cover the codecs' own
/// interpolation reach when they read borders directly.
const RECON_BORDER: usize = 64;
/// 4:2:0 chroma subsampling: visible sizes must be multiples of this.
const CHROMA_SUBSAMPLING: usize = 2;

/// What the encoder knows about a frame it produced, without parsing it.
// Independent facts a transport reads one by one (dropped, held, repeat,
// context saved): not a state machine that an enum would describe.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameMetadata {
    /// Index in coding (= display) order among coded frames: a frame
    /// dropped from a flat chain does not take an index.
    pub index: u64,
    /// Frame type.
    pub frame_type: FrameType,
    /// Temporal layer (0 = base). Frames of the top layer of a layered
    /// structure are never referenced, so transports may drop them.
    pub temporal_layer: u8,
    /// Capture time in microseconds: as given to an `encode_*_at` method,
    /// otherwise one nominal frame duration after the previous frame.
    pub timestamp_us: i64,
    /// The frame was dropped by rate control
    /// ([`RateControlConfig::frame_drop`]): `data` is empty and nothing
    /// must be sent; the decoder keeps showing the previous frame.
    pub dropped: bool,
    /// The frame would not change the picture and was held (`hold.rs`):
    /// `data` is empty, nothing must be sent, and the decoder keeps showing
    /// the previous frame. It takes no place in the stream: `index` is the
    /// next coded frame's.
    pub held: bool,
    /// The frame would not change the picture and was coded as a repeat
    /// frame (`hold.code_skip`, `hold.rs` "Repeat frames"): `data` is a unit
    /// that reconstructs the picture before it. Counts the holds of a
    /// stream that codes every input.
    pub repeat: bool,
    /// Requested frame quantizer in the codec's native scale. Fixed-QP keys
    /// may apply a backend quality boost; under rate control this is actual QP.
    pub quantizer: u32,
    /// The coded frames this one predicts from (none for key frames and
    /// frames that are not coded). A transport carries them as its
    /// dependency signal (as the AV1 RTP Dependency Descriptor's frame
    /// diffs do) so a receiver that lost one of them knows not to decode
    /// this frame: AV1, VP9 and AV2 streams carry no frame numbers that
    /// would tell their decoders.
    pub references: ReferencedFrames,
    /// A later frame of its layer loads the entropy context this frame
    /// saved (`context_chain.rs`): a top-layer frame then is not
    /// discardable for that layer, although nothing predicts from its
    /// picture.
    pub context_saved: bool,
    /// Rate control coded the frame far from its own prediction
    /// (`rate_control/misprediction.rs`): a loud diagnostic, `None` within
    /// the band, without rate control, and on spatial units (whose layers'
    /// counts are in [`RateControlStats::mispredicted_frames`]).
    pub rate_misprediction: Option<RateMisprediction>,
}

/// One coded frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedFrame {
    /// The bitstream unit (AV1 temporal unit / H.264, HEVC access unit).
    pub data: Vec<u8>,
    /// Per-frame metadata for transports and diagnostics.
    pub metadata: FrameMetadata,
    /// Per-spatial-layer picture metadata when `spatial.layers > 1` (empty for
    /// single-layer streams, held frames, and dropped temporal units).
    pub layers: Vec<LayerFrameMetadata>,
}

/// Engine state that belongs to one coded layer: its picture size, buffers,
/// analysis and rate/quantizer adaptation. A single-layer stream has one;
/// spatial SVC has one per spatial layer, the active one in
/// [`Encoder::layer`] and the other parked in [`SpatialSession`] (swapped
/// whole, never field by field). Everything else on [`Encoder`] is shared
/// by all layers or per frame: a new field goes here only if each layer
/// needs its own.
#[derive(Debug)]
pub(super) struct LayerState {
    /// Size of the pictures the engine codes ([`CodecBackend::frame_size`]):
    /// the stream size, or smaller (AV1 superres).
    pub(super) width: usize,
    pub(super) height: usize,
    /// Coded picture size ([`CodecBackend::coded_size`]); the partition walk
    /// covers this, not just the visible picture.
    pub(super) coded_width: usize,
    pub(super) coded_height: usize,
    /// Reconstructions per reference slot plus the frame being coded;
    /// moved out of `self` while a frame is coded (always present between
    /// frames).
    pub(super) references: Option<ReferencePool>,
    /// Present only when the coded size exceeds the visible size: the source
    /// padded to the coded size, and the visible part of the reconstruction.
    pub(super) padding: Option<Padding>,
    /// Source analysis; `None` when the backend codes intra frames only or
    /// the picture is too small for the analysis pyramid (motion search then
    /// falls back to the zero vector).
    pub(super) analyzer: Option<Analyzer>,
    /// The layer's own source picture, when its frames are not the
    /// caller's read in place: the caller's frame resampled to this
    /// layer's smaller size (a source scaler, a lower spatial layer).
    pub(super) input: Option<Picture>,
    /// The last high-quality frame as a second reference (`refs.second`).
    pub(super) second: Option<SecondReference>,
    /// The upper layers' entropy-context chain (`context_chain.rs`), in a
    /// layered stream whose codec carries it (off while its period is 0).
    pub(super) context_chain: Option<ContextChain>,
    /// How much of a high-quality frame the frames after it keep
    /// (`inheritance.rs`), when the shape or the depth reads it.
    pub(super) inheritance: Option<Inheritance>,
    /// Variance AQ (`rate.aq_strength`), for backends with block-level QP.
    pub(super) aq: Option<BlockAq>,
    /// The reuse term (`persist.reuse`, `reuse.rs`): per block through
    /// block AQ, or one offset per key frame for codecs without block QP.
    pub(super) reuse: Option<ReuseRefine>,
    /// The last frame the reuse term saw (the reference its state describes).
    pub(super) reuse_last_frame: Option<u64>,
    /// The blocks the frame's coding coded, for the reuse term and layer
    /// propagation (`coded_blocks.rs`); empty while neither reads them.
    pub(super) coded_blocks: Vec<CodedBlock>,
    pub(super) key_aq_qp: f64,
    /// `rate.prekey_quiet` (seconds), read once: layer propagation asks for
    /// it on every frame.
    pub(super) prekey_quiet: f64,
    pub(super) last_camera_motion: f64,
    /// Per-layer quantizer offsets of a layered structure: fixed QP.
    pub(super) ladder: LayerLadder,
    /// The same for rate control (`layers.cbr_*`).
    pub(super) rate_control_ladder: LayerLadder,
    /// Pseudo-layer QP offsets of inter frames.
    pub(super) cadence: QpCadence,
    /// Index of the most recent key frame.
    pub(super) last_key_index: u64,
    /// The origin of the QP cadence: the last key's index plus the repeat
    /// frames since. A repeat frame (`hold.code_skip`) takes no cadence
    /// place, as a held frame takes no index: a base place it fell on went
    /// to a picture nothing was coded for, and the boost with it.
    pub(super) cadence_origin: u64,
    /// Quantizer of the last key or high-quality frame (`is_high_quality`):
    /// the quality held frames build on.
    pub(super) last_quantizer: u32,
    /// Per-cell temporal noise of the still picture, for the noise skip
    /// (`decision.noise_skip`); updated only while that is on.
    pub(super) noise_map: NoiseMap,
    /// Luma area the noise skip took in the frame being coded, for the
    /// skip-aware budget (`rate.skip_budget`).
    pub(super) noise_skipped_area: usize,
}

/// The encoder: configuration, a codec backend and the reconstructions.
#[derive(Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent switches of the encoder and of the frame being coded"
)]
pub struct Encoder<B: CodecBackend> {
    config: EncoderConfig,
    backend: B,
    /// The settings the encoder information message names
    /// (`encoder_info.rs`).
    info: EncoderInfo,
    /// Engine state of the layer being coded: the stream itself, or one
    /// spatial layer while [`SpatialSession`] parks the other.
    layer: LayerState,
    /// Present when the pictures are coded smaller than the stream: it
    /// resamples each caller's frame, read in place, into the layer's
    /// `width` x `height` picture (`LayerState::input`).
    scaler: Option<PictureResampler>,
    /// Adaptive coded resolution (`resolution.adaptive`), under rate
    /// control with a backend that scales references.
    resolution: Option<ResolutionPolicy>,
    /// The measurements `resolution` decides on; present with it.
    resolution_probe: Option<HalfSizeProbe>,
    /// The last frame's reconstruction, kept when a coded-size switch
    /// (`set_coded_resolution`) resampled the pictures it lived in; cleared
    /// by the next frame.
    switched_recon: Option<Picture>,
    /// The small buffers the coded source's edge areas are copied into
    /// (`nc_common::SourceFetch`), reused frame to frame.
    source_buffers: nc_common::SourceBuffers,
    /// Whether the caller reads [`Encoder::reconstruction`]
    /// ([`Encoder::set_reconstruction_read`]).
    reconstruction_read: bool,
    /// Whether the caller reads rate control's per-frame plan trace
    /// ([`Encoder::set_rate_trace`]).
    rate_trace: bool,
    /// Whether the caller takes the trace's warnings
    /// ([`Encoder::set_rate_trace_warnings`]).
    rate_trace_warnings: bool,
    /// The frame is unseen and the engine reads none of its
    /// reconstruction (`Encoder::reads_frame_reconstruction`).
    frame_reconstruction_unread: bool,
    /// Who reads the frame's finished picture (`Encoder::picture_use`):
    /// where nothing does, its in-loop filters need not produce samples
    /// (`row_filter.rs`).
    frame_picture_use: PictureUse,
    /// The frame is disposable: no slot keeps it, so its luma error feeds
    /// no distortion reader (`Encoder::observes_frame_distortion`).
    frame_disposable: bool,
    /// The reference/GOP manager.
    structure: TemporalStructure,
    /// The temporal layer count the caller asked for
    /// ([`EncoderConfig::temporal_layers`], not a preset's `layers.count`):
    /// above 1, intra refresh must code them (`fixed_layers_for_refresh`),
    /// never hold them flat; `set_resolution` rebuilds from it.
    caller_temporal_layers: u8,
    /// Pixel kernels for mode decision.
    dsp: Dsp,
    next_index: u64,
    /// Frame timestamps and the intervals rate control budgets.
    timeline: Timeline,
    /// The nominal rate untimed frames are coded at: the configured one until
    /// [`Encoder::set_frame_rate`]. Rate control built later is built at it.
    nominal_rate: FrameRate,
    /// The time of the frame being coded (set before its type is chosen).
    frame_time: FrameTime,
    /// The periodic key schedule, restarted by every unscheduled key
    /// (`key_clock.rs`): the one source of the frames to the next key.
    key_clock: KeyClock,
    /// A rate controller driven only through the `RateControl` trait
    /// (`rate.controller` other than legacy; `plugged_rate.rs`), in place
    /// of the layer's legacy one.
    plugged: Option<plugged_rate::PluggedRate>,
    /// Quantizer step of every native quantizer, for step-domain QP offsets.
    quantizer_steps: Vec<f64>,
    /// `quantizer_steps` extended past the largest quantizer by
    /// `rate.lambda_headroom_octaves` (see [`FramePlan::lambda_scale`]):
    /// the quantizers rate control may plan.
    rate_steps: Vec<f64>,
    /// The quality ceiling's sample-level step (`rate.max_quality_qp`,
    /// `quality_cap.rs`; 0: none), read once: a plugged controller's
    /// quantizer bounds read it on every picture.
    quality_ceiling_step: f64,
    /// `rate.cadence_fixed_qp`: the cadence also applies without rate control.
    cadence_fixed_qp: bool,
    /// The second source frame, handed over before the first is coded
    /// ([`Encoder::look_ahead`]) and consumed by the first frame, unless
    /// `rate.startup_lookahead` turns the lookahead off.
    lookahead: StartupLookahead,
    /// The fixed-QP structure under camera motion (`moving_camera.rs`).
    moving_camera: MovingCamera,
    /// `rate.fixed_qp_key_ln_interval`: QP units finer a fixed-QP key is
    /// planned per unit of the key interval feature (`key_interval.rs`).
    fixed_qp_key_per_ln: f64,
    /// The frame being coded, when it is on the reuse term's chain
    /// ([`on_reuse_chain`]): the term sees only those frames.
    reuse_frame: Option<u64>,
    /// What the coding in progress records of its leaves
    /// ([`block_walk::LeafRecording`]), fixed when it begins.
    leaf_recording: block_walk::LeafRecording,
    /// Every leaf coded off the frame quantizer with a block plan this
    /// frame, with its expected bits weight: the realised offsets rate
    /// control normalizes its model with.
    block_offsets: Vec<RealisedLeaf>,
    /// In-frame rate control (`in_frame_rate.rs`): the
    /// block offset that steers a frame inside its re-code room.
    in_frame: Option<InFrameRate>,
    /// Area of the leaves coded off the frame quantizer by in-frame rate
    /// control alone, with their offsets in QP units: the realised block
    /// offset rate control learns from when block AQ is off.
    in_frame_offsets: Vec<(f64, f64)>,
    /// The hold of still blocks before a scheduled key (`rate.prekey_quiet`),
    /// for flat single-layer streams with block quantizers and the reuse term.
    still: StillPlan,
    /// Quantizer of the frame being coded (block offsets are relative to it).
    frame_quantizer: u32,
    /// What the coding in progress made of each cell so far: the static
    /// decision's neighbour evidence (`static_evidence.rs`).
    static_evidence: crate::static_evidence::StaticEvidence,
    force_keyframe: bool,
    /// A quantizer imposed on the next frame under rate control
    /// ([`Encoder::force_next_quantizer`]).
    forced_quantizer: Option<ForcedQuantizer>,
    /// QP offsets per 8x8 cell imposed on the next key frame
    /// ([`Encoder::set_next_key_offsets`], `key_oracle.rs`).
    key_offsets: Option<Vec<f64>>,
    /// The partition transplant oracle, when a caller asked for it
    /// (`transplant.rs`).
    transplant: Option<Transplant>,
    /// Long-term reference with feedback (`ltr.interval`), when enabled.
    ltr: Option<LongTermReference>,
    /// Receiver feedback: slot contents and repairs (`feedback.rs`).
    feedback: LossFeedback,
    /// The transport's packet loss hint for loss-aware CBR, kept for rate
    /// controllers created later (`Encoder::set_packet_loss_rate`).
    packet_loss_rate: Option<f64>,
    /// Intra-refresh sweep, when enabled ([`Encoder::set_intra_refresh`]).
    refresh: Option<RefreshSweep>,
    /// The refresh window of the frame being coded.
    window: Option<RefreshWindow>,
    /// Frame hold (`hold.rs`), when enabled.
    hold: Option<FrameHold>,
    /// Frame hold's test of the input being coded, for the rate log
    /// (`FrameParams::hold`); `None` where hold did not test it.
    hold_trace: Option<crate::rate_control::api::HoldTrace>,
    /// Whether the frame being coded is a repeat frame (`hold.code_skip`,
    /// `hold.rs` "Repeat frames"): a held frame coded as a copy of its
    /// reference.
    repeating: bool,
    /// Whether the input being coded is a duplicate inside motion on a flat
    /// cadence base place (its static share at least
    /// `DUPLICATE_STATIC_SHARE` while the rate controller's recent stillness
    /// is low, `LevelEngine::in_motion`): like a repeat frame it takes no
    /// flat QP cadence place and gets no boost (`cadence_origin`).
    input_repeats: bool,
    /// Whether the last coded frame passed its base place on
    /// (`input_repeats`): the next one takes it, whatever it is.
    deferred_last: bool,
    /// Whether the frame being coded takes no flat QP cadence place, so the
    /// next frame takes it (`cadence_origin`): a repeat frame on a base
    /// place, or a duplicate inside motion (`input_repeats`).
    passes_cadence_place: bool,
    /// The early static test's verdict on the superblock being coded
    /// (`encoder/static_skip.rs`, "The early test").
    early_static: static_skip::EarlyStatic,
    /// The squares of the superblock being coded that a skip test settled
    /// before its plan (`settled_squares.rs`).
    settled: crate::settled_squares::SettledSquares,
    /// Blocks a diagnostic caller forces to the codec's skip
    /// ([`Encoder::set_forced_skips`], `forced_skip.rs`); empty otherwise.
    forced_skips: ForcedSkips,
    /// Scratch list of candidate vectors, reused for every inter block.
    decision_scratch: DecisionScratch,
    /// The planner's margins of the inter superblock being coded, the RD
    /// partition search's gate (`rd_split.rs`).
    plan_margins: Option<Box<NodeMargins>>,
    /// The coded leaf sizes the RD partition search's context gate reads
    /// (`depth_context.rs`).
    depths: DepthContext,
    /// Finished nodes' kept-state buffers, reused by the next nodes
    /// (`engine_trial.rs`): one per search depth once warm.
    kept_pool: Vec<engine_trial::EngineKept<B::LeafChoices>>,
    /// The label dump (`labels.rs`), while on.
    labels: Option<Box<Labeller>>,
    /// The committed frames' filter-search outcomes (`filter_outcome.rs`).
    filter_outcomes: FilterOutcomeStats,
    /// Tunable partition-planner parameters.
    planner_params: PlannerParams,
    /// Tunable mode-decision parameters.
    decision_params: DecisionParams,
    /// `decision_params` as adjusted for the frame being coded (cadence).
    frame_decision_params: DecisionParams,
    /// Per-frame spatial-activity λ map (`decision.ssim_rd_strength`).
    activity_map: ActivityMap,
    /// The perceptual tune's strengths (`psy.*`, `psy_rd.rs`).
    psy_params: PsyParams,
    /// The texture-energy term of the frame being coded; `None` while off.
    frame_psy_rd: Option<PsyRd>,
    /// The decisions the backend codes the frame with (`frame_context.rs`),
    /// handed over when the frame's tools are set.
    frame_context: FrameContext,
    /// The source tile energies of the block the term last priced.
    psy_source: SourceEnergies,
    /// Cheaper settings for non-base frames (`nonbase.*`, `frame_role.rs`);
    /// `None` without such settings.
    effort_overlay: Option<EffortOverlay>,
    /// Light-superblock settings (`light.*`, `effort_class.rs`); `None`
    /// while `effort.regular_fraction` is 1.
    light_overlay: Option<LightOverlay>,
    /// The light superblocks of the frame being coded and their engine
    /// parameters; `None` when it has none.
    frame_light: Option<FrameLight>,
    /// Frame-level loop-filter effort (`filter.*`, `filter_effort.rs`).
    filter_params: FilterParams,
    /// The last coded frame's skipped share of its area, from its backend.
    previous_skip_share: Option<f32>,
    /// The last committed frame's relative quantizer (`0..=1`), for high-rate
    /// gates (`decision.nonbase_min_quantizer`).
    last_relative_quantizer: Option<f32>,
    /// Adaptive tool thresholds (`adapt.*`, `threshold_control.rs`);
    /// `None` while every tool is off.
    threshold_control: Option<ThresholdControl>,
    /// The stream's analysis settings when its motion exits carry linear
    /// shifts (`analysis.{zero_gate,window_exit}_shift_*`), applied to each
    /// frame's search settings; `None` while every shift term is 0.
    motion_shifts: Option<AnalysisParams>,
    /// `debug.recode_identity`: every frame is coded twice (recode test).
    recode_identity: bool,
    /// The luma mean squared error of the last coding, where its row filter
    /// measured it as lines settled (`row_filter.rs`); taken at frame end.
    coded_luma_mse: Option<f64>,
    /// `debug.replay_identity`: every frame is coded twice, the second
    /// coding replaying the first (`decision_replay.rs`'s test).
    replay_identity: bool,
    /// `rate.recode_replay`: overflow re-codes replay the previous
    /// coding's decisions (`decision_replay.rs`).
    recode_replay: bool,
    /// `rate.recode_replay_max_octaves`: the largest step jump a re-code
    /// replays across (0: any).
    replay_max_octaves: f64,
    /// `rate.recode_replay_record_room`: a first coding records only when
    /// its re-code room is below this many predicted sizes (0: always).
    replay_record_room: f64,
    /// The decisions of the frame's codings, for a replayed re-code.
    replay: DecisionReplay<B::LeafChoices>,
    /// How a frame's first coding may stop: halfway under
    /// `debug.stop_identity` (the test of stopped codings), else never.
    first_stop: StopRule,
    /// `debug.random_decisions`: random legal decisions replace the normal
    /// ones (syntax-coverage stress test). `None` in every real encode.
    random: Option<RandomDecisions>,
    /// Multi-layer spatial scalability session (`spatial.layers == 2`);
    /// `None` on every single-layer stream.
    spatial: Option<Box<SpatialSession>>,
}

/// A frame past staging that will be coded: neither held nor dropped
/// (`staging.rs`).
struct FrameStart {
    index: u64,
    time: FrameTime,
    /// Frame hold found the frame unchanged: it may be coded as a repeat.
    held: bool,
}

/// The structure planned before analysis (`frame_schedule.rs`): what the
/// motion search measures against.
struct FrameSchedule {
    /// The type the key schedule and long-term references ask for.
    scheduled: FrameType,
    ltr_action: LtrAction,
    /// The key schedule asks for a key at this frame.
    on_schedule: bool,
    /// A recovery frame restarts the layer pattern, as a key frame does.
    recovery: bool,
    /// The references the frame would code with: the analysis searches them.
    planned: FrameReferences,
    /// A held frame planned as a repeat frame (`hold.rs` "Repeat frames"):
    /// it is not analysed, and nothing of it is observed.
    repeat: bool,
    /// Frames to the next scheduled key once the frame is coded
    /// (`Encoder::key_horizon`).
    key_horizon: Option<u64>,
}

/// The frame's structure decisions once analysed (`frame_schedule.rs`).
struct FrameDecision {
    frame_type: FrameType,
    key: bool,
    recovery: bool,
    references: FrameReferences,
    /// The cadence depth of an analysed frame (`block_plan.rs`).
    depth: Option<f64>,
    /// The coded frames this one predicts from (`FrameMetadata::references`).
    referenced: ReferencedFrames,
    /// Frames to the next scheduled key (`FrameSchedule::key_horizon`).
    key_horizon: Option<u64>,
}

/// What the per-block analysis decided for the frame (`block_plan.rs`).
struct BlockPlan {
    /// The frame is on the reuse term's chain ([`on_reuse_chain`]).
    reuse_frame: bool,
}

/// The frame's tool settings the coding reads (`frame_tools.rs`).
struct FrameTools {
    role: FrameRole,
    planner_params: PlannerParams,
}

/// The light superblocks of one frame (`effort_class.rs`).
#[derive(Debug, Clone)]
struct FrameLight {
    /// The engine parameters light superblocks are coded with.
    params: LightParams,
    /// Whether each superblock, in raster order, is light.
    map: Vec<bool>,
}

impl<B: CodecBackend> Encoder<B> {
    /// Encode the caller's stream-size frame `given`, read in place and
    /// captured at `timestamp_us` if known.
    #[expect(
        clippy::too_many_lines,
        reason = "the frame's stages in order, each one call; the early exits restore the buffers they hold"
    )]
    fn encode_frame(&mut self, given: RawFrame<'_>, timestamp_us: Option<i64>) -> EncodedFrame {
        if self.spatial.is_some() {
            return self.encode_spatial_tu(given, timestamp_us);
        }
        // Input and staging: the caller's frame is read in place, in
        // whichever form it came; only a frame coded smaller than the stream
        // is resampled, from where it lies, into the layer's own picture
        // first. Frame hold decides from the frame's pre-analysis.
        if self.scaler.is_some() {
            self.scale_source(given);
        }
        if let Some(analyzer) = self.layer.analyzer.as_mut() {
            analyzer.begin_input();
        }
        let own_input = self.layer.input.take();
        // The frame coded: the layer's resampled picture, else the caller's.
        let frame = own_input.as_ref().map_or(given, RawFrame::from_picture);
        // The frame is started on the source buffers once: every pass,
        // from hold's test to the coding, reads it in place and shares the
        // edge blocks built of it (a size the analysis or the codec pads).
        let mut buffers = std::mem::take(&mut self.source_buffers);
        let dsp = self.dsp;
        let deinterleave =
            move |uv: &PlaneView<'_>, u: &mut PlaneViewMut<'_>, v: &mut PlaneViewMut<'_>| {
                dsp.deinterleave_uv(uv, u, v);
            };
        let coded_size = (self.layer.coded_width, self.layer.coded_height);
        let edges = source_padding(&self.backend, coded_size);
        let mut frame_source = buffers.frame(frame, edges, &deinterleave);
        let start = match self.begin_frame(&mut frame_source, timestamp_us) {
            Ok(start) => start,
            Err(not_coded) => {
                self.source_buffers = buffers;
                self.layer.input = own_input;
                return *not_coded;
            }
        };
        // Frame decisions on structure, around the frame-level pre-pass. The
        // analyzer is moved out of `self` for the frame so its results can be
        // borrowed while the partition walk mutates the encoder.
        let schedule = self.schedule_frame(&start);
        let mut analyzer = self.layer.analyzer.take();
        // A repeat frame copies its reference: it is not analysed, and the
        // analysis the next frames compare with stays the picture shown's.
        let mut analysed_frame = analyzer.as_mut().filter(|_| !schedule.repeat);
        // An input a plugged controller may drop is decided after its
        // analysis: the analyzer keeps what the analysis replaces, so a
        // drop leaves it as if the input had never come (`plugged_rate.rs`).
        if let Some(a) = analysed_frame.as_mut() {
            a.set_keeps_undo(self.plugged_droppable(&start, &schedule));
        }
        self.pre_pass(
            analysed_frame,
            &mut frame_source.fetch(analysed_size(frame)),
            start.index,
            &schedule,
        );
        let own_analyzer = analyzer.as_ref().filter(|_| !schedule.repeat);
        // A plugged rate controller decides here, where a drop is still
        // possible (`plugged_rate.rs`): the input's analysis goes with it.
        let measured = own_analyzer.and_then(Analyzer::analysis);
        if let Some(dropped) = self.plugged_drop(&start, &schedule, measured) {
            if let Some(a) = analyzer.as_mut().filter(|_| !schedule.repeat) {
                a.undo_analysis();
            }
            (self.source_buffers, self.layer.analyzer) = (buffers, analyzer);
            self.layer.input = own_input;
            return dropped;
        }
        let decision = self.decide_structure(&start, &schedule, own_analyzer);
        let analysed = own_analyzer.and_then(Analyzer::analysis);
        self.observe_frame_motion(analysed, &schedule);
        // The look-ahead builds levels in the analyzer: before its analysis
        // is lent to the rest of the frame.
        self.observe_startup_scene(analyzer.as_mut());
        let analysis = analyzer
            .as_ref()
            .filter(|_| !schedule.repeat)
            .and_then(Analyzer::analysis);
        // Per-block analysis, then the frame's quantizer and rate plan.
        let blocks = self.plan_blocks(start.index, &decision, analysis);
        let plan = self.plan_rate(start.index, &decision, analysis);
        let padding = self.layer.padding.take();
        // The frame is coded in place: an edge superblock (coded size past
        // the frame) is padded by the fetch, nothing copies the picture.
        let mut coded_source = frame_source.fetch(coded_size);
        let inter = frame_inputs(analysis, &decision);
        let tools = self.configure_frame_tools(start.index, &decision, analysis);
        // Coding, with the row filter behind it (`row_filter.rs`).
        let mut pool = self
            .layer
            .references
            .take()
            .expect("references are present between frames");
        let secondary_slot = decision
            .references
            .secondary
            .filter(|_| decision.frame_type == FrameType::Inter)
            .map(|link| link.slot);
        let (reference, secondary, recon) =
            pool.frames(decision.references.reference.slot, secondary_slot);
        let pictures = CodingPictures {
            source: &mut coded_source,
            reference,
            secondary,
            recon: &mut *recon,
        };
        let (plan, data) = self.code_frame(plan, pictures, inter.as_ref(), &tools.planner_params);
        // Frame-end measurements and the reference update.
        self.measure_coded_frame(
            (&start, &decision, &tools, blocks.reuse_frame),
            (&plan, &data),
            analysis,
            (&given.luma(), &mut coded_source, &*recon),
        );
        let repeat = self.repeating;
        // A frame coded from its own input is the picture shown.
        if let Some(hold) = self.hold.as_mut().filter(|_| !repeat) {
            hold.shown_coded(&self.dsp, frame, Some(&*recon));
        }
        self.source_buffers = buffers;
        self.layer.analyzer = analyzer;
        self.layer.input = own_input;
        self.update_references(pool, padding, &decision);
        let misprediction = self.last_misprediction();
        coded_frame(
            data,
            &plan,
            (&decision, repeat),
            (start.time, misprediction),
        )
    }
}

/// The pictures one frame's partition walk reads and writes.
struct FramePictures<'a> {
    /// The coded source (padded to the coded size if needed).
    source: &'a Source<'a>,
    /// The reconstruction of this frame's reference slot (unused on key
    /// frames).
    reference: &'a Picture,
    /// The reconstruction of the secondary reference slot, on inter frames
    /// that have one ([`FrameReferences::secondary`]).
    secondary: Option<&'a Picture>,
    /// The reconstruction being written.
    recon: &'a mut Picture,
}

impl FramePictures<'_> {
    /// The same pictures for one call, the reconstruction reborrowed.
    fn reborrow(&mut self) -> FramePictures<'_> {
        FramePictures {
            source: self.source,
            reference: self.reference,
            secondary: self.secondary,
            recon: &mut *self.recon,
        }
    }
}

/// The pictures one coding of a frame reads and writes: the source
/// fetched superblock by superblock ([`Encoder::superblock_source`]) into
/// each superblock's [`FramePictures`].
struct CodingPictures<'a, 'f> {
    /// The coded source (edge-extended to the coded size where needed).
    source: &'a mut SourceFetch<'f>,
    reference: &'a Picture,
    secondary: Option<&'a Picture>,
    recon: &'a mut Picture,
}

impl<'f> CodingPictures<'_, 'f> {
    fn reborrow(&mut self) -> CodingPictures<'_, 'f> {
        CodingPictures {
            source: &mut *self.source,
            reference: self.reference,
            secondary: self.secondary,
            recon: &mut *self.recon,
        }
    }
}

/// Whether a coding may stop part-way ([`Encoder::code_picture`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopRule {
    /// It codes the whole picture.
    Never,
    /// It stops after half its superblock rows (`debug.stop_identity`).
    Halfway,
}

/// A coding stopped part-way (`debug.stop_identity`): the frame is re-coded
/// as if it had taken `bits`. They are 0 (no projection is made), within any
/// room, so the controller does not re-code from them (its
/// `Feedback::Trial`): the frame is coded again at its own plan.
#[derive(Debug, Clone, Copy)]
struct StoppedCoding {
    bits: f64,
}

/// Per-frame inputs to the inter-frame block decision.
#[derive(Debug, Clone, Copy)]
struct FrameInputs<'a> {
    /// Motion search against the reference's reconstruction (`None`
    /// without an analyzer or on the first frame).
    motion: Option<&'a MotionAnalysis>,
    /// Pre-analysis: SADs against the reference's reconstruction, static
    /// flags from the scene's change against its source; `None` on the
    /// first frame or without an analyzer.
    pre: Option<&'a PreAnalysis>,
    /// Reliably static blocks (`nc_analysis::still`); `None` as `pre`.
    still: Option<&'a StillMap>,
    /// `FrameReferences::secondary_ratio`.
    secondary_ratio: Option<f32>,
    /// Whether `pre` and `motion` measured the primary reference's
    /// reconstruction, so decisions may reuse their SADs (`analysis_sads`).
    on_reference: bool,
}
