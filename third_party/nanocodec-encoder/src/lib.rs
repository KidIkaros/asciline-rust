//! The shared nanocodec encoder engine.
//!
//! One engine drives every codec backend. It owns everything
//! that is codec-independent — configuration, the frame loop, the square
//! block-partition walk, block decisions, the reconstruction buffer — and
//! reaches each codec only through the [`CodecBackend`] trait. Codec crates
//! sit one layer above this crate (see `docs/ARCHITECTURE.md`); this crate
//! never depends on any of them.
//!
//! The pipeline follows SVT-AV1 real-time M12 (`docs/ARCHITECTURE.md` §2,
//! `docs/reference/svt-av1-m12-rtc.md`; layout in `docs/handoff/engine.md`):
//! - frame planning: key frames (periodic, on request or at scene cuts),
//!   single-reference inter frames in a flat chain or hierarchical-P of up to
//!   three temporal layers (`structure`), a long-term reference with
//!   receiver feedback (`ltr`) and intra refresh (`refresh`);
//! - per superblock, a statistics-driven partition plan (`key_plan`,
//!   `partition_plan`, with rectangular shapes where the backend declares
//!   them), then a non-RD mode decision per leaf (`decision`): ranked inter
//!   candidates with sub-pel refinement, intra from a shortlist, still-block
//!   skips;
//! - shared quantisation and filter tools (`aq`, `trellis`, CDEF strength
//!   model and search, the HEVC/VVC SAO decision `sao`) and the
//!   quality-capped rate control.
//!
//! - [`EncoderConfig`]: what to encode.
//! - [`CodecBackend`]: what a codec implements.
//! - [`Encoder`]: the frame loop; returns an [`EncodedFrame`] per input.
//! - [`ParamOverrides`]: tunable heuristic parameters (see `params`).
//! - [`rtp_layer_structure`] / [`rtp_layer_frames`]: the layer description
//!   RTP transport (`nanocodec-rtp`) needs from a coded frame.
//! - [`RateControlConfig`]: optional runtime target/peak/buffer control, enabled
//!   by [`Encoder::set_rate_control`], with measured [`RateControlStats`].
//!   Fixed-QP remains the default. Targets are best-effort at quantizer limits
//!   and scene cuts; no padding conceals missed budgets, and frames are
//!   dropped only with the opt-in `RateControlConfig::frame_drop`.

#![forbid(unsafe_code)]

mod aq;
mod backend;
mod block_error;
mod bpp_curve;
mod capability;
mod cdef_model;
mod cdef_search;
mod chroma_offset;
pub mod chroma_policy;
mod chunk;
mod coded_blocks;
mod coded_groups;
mod config;
mod constant_qp;
mod context_chain;
mod csf;
mod cu_pricing;
mod decision;
mod depth_context;
mod effort_class;
mod encoder;
mod encoder_info;
mod feedback;
mod filter_effort;
mod filter_outcome;
mod final_stage;
mod fine_floor;
mod flip_guide;
mod flip_trees;
mod forced_skip;
mod frame_context;
mod frame_role;
mod held_slots;
mod hold;
mod in_frame_rate;
mod inheritance;
mod input_moments;
mod interp_search;
mod intra_candidates;
mod intra_estimate;
mod intra_gate;
mod intra_screen;
mod key_clock;
mod key_interval;
mod key_oracle;
mod key_plan;
mod key_qp;
pub mod labels;
mod layer;
mod level_shave;
mod loss_rate;
mod ltr;
mod luma_level;
mod moving_camera;
mod mv;
mod node_trial;
mod noise_skip;
#[cfg(test)]
mod test_backend;
// Public so `param_group!` (which names `$crate::params::…`) works in backend crates.
pub mod params;
mod partition;
mod partition_plan;
mod period_ledger;
mod planned_dead_zone;
mod pre_tx_skip;
mod presets;
mod psy;
mod psy_rd;
mod qp_cadence;
mod quality_cap;
mod quarter_predict;
mod random_decisions;
mod rate_control;
mod rate_trim;
mod rd_refine;
mod reference_refinement;
mod references;
mod refresh;
mod resolution;
mod resolution_evidence;
mod reuse;
mod row_filter;
mod rtp_frames;
pub mod sao;
mod second_reference;
pub mod segment_quantizers;
mod session_switches;
mod settled_squares;
mod shape;
mod skip_budget;
pub mod snapshot_trials;
mod source_reach;
mod source_scale;
pub mod spatial;
mod split_selector;
mod startup_lookahead;
mod static_evidence;
pub mod static_test;
mod still_camera;
mod still_plan;
mod still_rate;
mod still_refine;
mod still_skip;
mod stop_inputs;
mod stop_value;
mod stop_value_weights;
mod structure;
pub mod symbol_cost;
mod threshold_control;
mod timeline;
mod transplant;
mod trellis;
mod trial_inputs;
pub mod trial_pixels;
pub mod undo_journal;
mod work_gate;
mod zero_residual;

pub use backend::{
    BlockDecision, CodecBackend, DEFAULT_LOOP_FILTER_REACH, ENGINE_VECTOR_REACH, FilterWork,
    FinalCandidate, FramePlan, FrameType, KeptInter, KeptLeaf, NodeTrialParts, NodeTrialSummary,
    POC_SECOND_REFERENCE_REACH, PictureUse, PredictionMode, ReferenceChoice, SkipPlanes,
    SpatialLayerFrame, TrialSummaries, WHOLE_LEAF_INTRA_ESTIMATE_LOG2, qp_quantizer_step,
};
pub use block_error::{block_sse, block_sse_rect, quadrant_sse};
pub use capability::{Need, Support, needs as capability_needs, unreachable_hook};
pub use cdef_model::{
    CDEF_MODEL_MAX_Q, CDEF_PROBE_CHROMA, CDEF_PROBE_LUMA, cdef_probe_candidates,
    cdef_probe_luma_refinement, cdef_strengths_from_q,
};
pub use cdef_search::{
    CDEF_SET_CHROMA_PRIMARIES, CDEF_SET_CHROMA_SECONDARIES, CDEF_SET_LUMA_PRIMARIES,
    CDEF_SET_LUMA_SECONDARIES, StrengthSelection, cdef_set_candidates, select_joint_strength_sets,
    select_strength_sets,
};
pub use chroma_offset::{
    PSNR_YUV_CHROMA_GAIN, PlaneErrorSums, adaptive_error_weight, coarse_chroma_extra,
    error_gap_offset, floored_adaptive_error_weight, noise_attenuated_chroma_offset,
    plane_error_ratio,
};
pub use coded_groups::CodedGroups;
pub use config::{
    Codec, ConfigError, EncoderConfig, FrameRate, StreamRate, StreamSignal, TimingSignal,
};
pub use csf::{CsfWeights, csf_weight};
pub use effort_class::LIGHT_PREFIX;
pub use encoder::{
    EncodedFrame, Encoder, FrameMetadata, LayerFrameMetadata, RetainedSamples,
    SpatialReferenceStats, validate_params,
};
pub use encoder_info::{ENCODER_INFO_UUID, ENCODER_NAME};
pub use feedback::ReferencedFrames;
pub use filter_effort::{CdefEffort, FilterEffort, UsageGate, merge_skips};
pub use filter_outcome::{
    FilterOutcome, FilterOutcomeStats, FilterTool, Given, OutcomeRole, OutcomeTracker, QUIET_SHARE,
    Tally,
};
pub use forced_skip::{AppliedSkip, FORCED_SKIP_LOG2, ForcedSkipMap};
pub use frame_context::FrameContext;
pub use frame_role::{FRAME_PARAM_SPECS, FrameRole, KEY_PREFIX, NONBASE_PREFIX};
pub use held_slots::{HeldSlots, scaled_reference_allowed};
pub use hold::signalled_timing;
pub use interp_search::{InterpFilterSearch, cheapest_filter_symbol};
pub use intra_candidates::{
    AngleDeltaSearch, FlatGate, IntraModeSet, LevelRateModel, LevelStats,
    directions_by_orientation, prediction_settles, rank_intra, shortlist_intra, with_neighbours,
};
pub use intra_gate::IntraGate;
pub use intra_screen::IntraScreen;
pub use key_oracle::{AnalysisCell, CellAnalysis};
pub use key_qp::{
    KEY_OFFSET_REFERENCE_PERIOD, fixed_qp_key_offset, offset_key_quantizer, scaled_quantizer,
};
pub use layer::LayerPosition;
pub use level_shave::shave_isolated_ones;
pub use loss_rate::MAX_PACKET_LOSS_RATE;
pub use ltr::{MAX_REFERENCE_AGE, long_term_requested, long_term_slot, reference_reach};
pub use luma_level::{LumaLevel, luma_level};
pub use mv::{MV_UNITS_PER_SAMPLE, Mv};
pub use nc_analysis::grain;
pub use nc_analysis::link::{MAX_REFERENCE_SLOTS, ReferenceLink, SlotMask};
pub use nc_analysis::{Scene, StillEvidence};
pub use nc_common::{ColourDescription, ColourInfo};
pub use params::{
    AnalysisParams, ChromaParams, DebugParams, DecisionParams, LayerParams, LtrParams, ParamError,
    ParamOverrides, ParamSpec, PersistParams, PlannerParams, QuantParams, RateParams, RefParams,
    RefreshParams, SceneParams, SpatialParams, StillParams, StreamParams, StructureParams,
    engine_specs,
};
pub use partition::Block;
pub use planned_dead_zone::{apply_planned_dead_zone, planned_min_level};
pub use pre_tx_skip::{QuantizerBand, pre_tx_skip_score, pre_tx_skips};
pub use presets::{PresetError, Speed, preset_params, speeds};
pub use psy::{ac_energy, psy_penalty};
pub use psy_rd::{PsyParams, PsyRd, SourceEnergies, ac_magnitude};
pub use random_decisions::{DebugRng, RandomPaths};
pub use rate_trim::{
    RateTrim, dequantized_removal_sse, level_removal_sse, trim_levels, trim_trailing_ones,
};
pub use rd_refine::{RdWalk, rd_refine_vector};
pub use refresh::{IntraRefresh, MIN_REFRESH_PERIOD, RefreshRegion, RefreshWindow};
pub use resolution_evidence::PROBE_BAND_ROWS;
pub use row_filter::RowFilter;
pub use rtp_frames::{rtp_layer_frames, rtp_layer_structure};
pub use second_reference::{holds_second_reference, second_reference_enabled, uses_long_term_slot};
pub use session_switches::{SessionSwitches, requested_temporal_layers};
pub use shape::{MAX_SHAPE_PARTS, PartitionShape, ShapeSet};
pub use source_reach::SourceReach;
pub use still_camera::still_camera_params;
pub use structure::{ContextLink, FrameReferences, MAX_TEMPORAL_LAYERS, reference_slots};
pub use timeline::MICROS_PER_SECOND;
pub use transplant::{PartitionLog, PartitionLogError};
pub use trellis::{
    Candidates, CoeffRateModel, ForwardCoeffRateModel, ForwardTrellis, LoneLevel, MAX_CANDIDATES,
    PackedTrellisDiagonal, Trellis, TrellisSettings, lone_level_kept,
};
pub use work_gate::{GateInput, GateParams, WorkGate};
pub use zero_residual::{
    TextureScales, ZeroLimits, residual_provably_zero, residual_quantises_to_zero,
    residual_quantises_to_zero_known, residual_quantises_to_zero_known_lazy,
    residual_quantises_to_zero_scaled,
};

pub use rate_control::api::{
    Attempt, BlockMap, BlockQuantizerGrid, CadencePlace, CellView, CodeDecision, CodedLeaf,
    CodedShares, CodingIntent, Complexity, ComplexityValues, ControllerKind, ControllerStats,
    ControllerTuning, Decision, DropPolicy, Feedback, FlatCadence, ForcedStep, FrameKind,
    FrameParams, Grid8, HoldTrace, HoldVerdict, HoldView, KEY_LOAN_STATE, KeptErrors, KeptLeaves,
    KeptStats, KeyCause, KeyRequest, LEARNED_SIGNALLED_STEP_STATE, LayerBudget, LayerDue,
    LeafCoding, LeafPrediction, LeafSource, MaxFrameBits, Measurements, PictureCells, PictureIds,
    PictureRole, QP_PER_OCTAVE, RateConfig, RateControl, RealisedLeaf, RealisedOffsets,
    ReceiverReport, ReferenceAreas, Restart, Retry, SceneCell, SceneCells, StepView, StretchFacts,
    StructureChoice, StructureOption, StructureOptions, TemporalPattern, UNREFINED_STEP_STATE,
    kept_prefix,
};
pub use rate_control::default_controller::spatial::CombinedCbrBuffer;
/// The debug and check layer around any [`RateControl`].
pub use rate_control::traced as rate_trace;
pub use rate_control::{
    FixedShare, ForcedQuantizer, MISPREDICTION_FRAMES_KEPT, MispredictionSummary,
    RateControlConfig, RateControlError, RateControlStats, RateMisprediction, RateModel,
    RatePlanTrace, RtcRateControl, STRICT_RECODE_CEILING,
};
pub use spatial::{
    EnhancementIntra, InterLayerMode, MAX_SPATIAL_LAYERS, OperatingPointSpec, ScalabilityMode,
    SpatialConfig,
};
