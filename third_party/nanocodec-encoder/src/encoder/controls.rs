//! The caller's runtime controls and queries between frames: rate control
//! on and off, forced quantizers and key frames, the loss hint, the
//! reconstruction, statistics, and the partition and label recorders.

use super::Encoder;
use super::plugged_stats::{Loan, PluggedStats};
use super::spatial_encode::SpatialSession;
use crate::aq::{BlockAq, heuristic_offset_step};
use crate::backend::CodecBackend;
use crate::config::EncoderConfig;
use crate::context_chain::ContextChain;
use crate::filter_outcome::FilterOutcomeStats;
use crate::forced_skip::ForcedSkips;
use crate::key_oracle::CellAnalysis;
use crate::key_plan::KeyPlanMode;
use crate::labels::{FrameLabels, LabelConfig, Labeller};
use crate::params::{LayerParams, PersistParams, RateParams};
use crate::partition::Block;
use crate::partition_plan::Partition;
use crate::rate_control::api::{ControllerKind, KeyRequest, RateControl, ReceiverReport};
use crate::rate_control::block_terms::propagation::Propagation;
use crate::rate_control::block_terms::reuse::ReuseRefine;
use crate::rate_control::default_controller::spatial::DefaultSpatialController;
use crate::rate_control::default_controller::{
    DefaultConcentration, DefaultController, DefaultPropagation, DefaultReuse, Layer, VarianceAq,
    forced_allocation,
};
use crate::rate_control::{
    ForcedQuantizer, LevelEngine, MispredictionSummary, RateControlConfig, RateControlError,
    RateControlStats, RateModel, validate_config,
};
use crate::reference_refinement::RefineTools;
use crate::still_plan::StillPlan;
use crate::transplant::{PartitionLog, Transplant};
use nc_analysis::{Analyzer, Scene};
use nc_common::Picture;

impl<B: CodecBackend> Encoder<B> {
    /// The configuration in use.
    #[must_use]
    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    /// Whether the caller reads [`Encoder::reconstruction`] (the default).
    /// A caller that writes only the bitstream sets `false`: a frame no
    /// later frame references is then never displayed by this encoder, so a
    /// backend that can leaves its in-loop filters signalled but not run
    /// (`CodecBackend::set_picture_use`; decoders still apply them).
    /// The bitstream is the same either way; only [`Encoder::reconstruction`]
    /// of such frames stops being what a decoder outputs.
    pub fn set_reconstruction_read(&mut self, read: bool) {
        self.reconstruction_read = read;
    }

    /// What the syntax stress test (`debug.random_decisions`) has handed the
    /// backend so far, per optional path; `None` when it is off.
    #[must_use]
    pub fn random_paths(&self) -> Option<crate::RandomPaths> {
        self.random
            .as_ref()
            .map(crate::random_decisions::RandomDecisions::paths)
    }

    /// Whether the caller reads rate control's per-picture trace
    /// ([`Encoder::take_rate_trace_row`], e.g. `nanocodec --rate-log`); off
    /// by default, so a caller that never takes the rows holds none of them
    /// (review 2026-12-07: every input's record was kept). Off, the
    /// pre-analysis means no controller reads are not made either
    /// (`Traced::set_logged`). The bitstream is the same either way.
    pub fn set_rate_trace(&mut self, on: bool) {
        self.rate_trace = on;
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.control.set_logged(on);
        }
    }

    /// Whether the caller takes the trace's warnings
    /// ([`Encoder::take_rate_trace_warning`], the CLI's loud lines); off by
    /// default, so none is kept for a caller that never takes them. Their
    /// counts ([`Encoder::rate_trace_counts`]) are kept either way.
    pub fn set_rate_trace_warnings(&mut self, on: bool) {
        self.rate_trace_warnings = on;
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.control.set_warned(on);
        }
    }

    /// Whether nothing reads the reconstruction of frames no slot keeps:
    /// the caller does not, and no spatial layer predicts from them.
    pub(super) fn unseen_frames(&self) -> bool {
        !self.reconstruction_read && self.spatial.is_none()
    }

    /// The scene view of the last analysed frame of the layer coded last
    /// (`nc_analysis::Scene`): its change against the SOURCE of the frame
    /// in its reference slot, per cell and as the frame scalars. `None`
    /// before the first frame and without an analyzer.
    #[must_use]
    pub fn last_scene(&self) -> Option<Scene<'_>> {
        let analysis = self.layer.analyzer.as_ref().and_then(Analyzer::analysis)?;
        // Scene: the whole view, for a caller's diagnostics and the tests.
        Some(analysis.scene())
    }

    /// The reconstruction of the most recently encoded frame: exactly what a
    /// conforming decoder outputs for it (the visible picture, after any
    /// cropping).
    #[must_use]
    pub fn reconstruction(&self) -> &Picture {
        if let Some(picture) = self.reconstruction_override() {
            return picture;
        }
        let coded = self
            .layer
            .references
            .as_ref()
            .expect("references are present between frames")
            .last();
        match &self.layer.padding {
            Some(padding) => padding.reconstruction(&self.dsp, coded),
            None => coded,
        }
    }

    /// Visible size of the last reconstruction, without copying its pixels.
    #[must_use]
    pub fn reconstruction_size(&self) -> (usize, usize) {
        self.reconstruction_override()
            .map_or((self.layer.width, self.layer.height), |picture| {
                (picture.width(), picture.height())
            })
    }

    pub(super) fn reconstruction_override(&self) -> Option<&Picture> {
        self.spatial
            .as_deref()
            .map(SpatialSession::output_reconstruction)
            .or_else(|| self.backend.output_picture())
            .or(self.switched_recon.as_ref())
    }

    /// Whether [`EncoderConfig::block_log2`] decides any leaf's size. Inter
    /// frames are always planned; key frames code the fixed size only with
    /// the key planner off (`planner.intra_plan` 0, or a transform plan the
    /// backend cannot cost), and a superblock that cannot split (H.264's
    /// macroblock) is that size by construction. Front ends refuse an
    /// explicit block size that would change nothing.
    #[must_use]
    pub fn codes_fixed_block_size(&self) -> bool {
        self.backend.superblock_log2() <= self.backend.min_block_log2()
            || KeyPlanMode::resolve(self.planner_params.intra_plan, &self.backend)
                == KeyPlanMode::Fixed
    }

    /// Enable or update rate control without resetting references or learned rate models.
    /// # Errors
    /// Rejects invalid targets, buffers or actual codec quantizer bounds.
    pub fn set_rate_control(&mut self, config: RateControlConfig) -> Result<(), RateControlError> {
        self.check_quantizer_bounds(&config)?;
        // The parameters are parsed once here and lent to whatever is built.
        let rate_params = RateParams::from_overrides(&self.config.params);
        let kind = ControllerKind::from_param(rate_params.controller).ok_or(RateControlError(
            "rate.controller names no rate controller this build registers",
        ))?;
        validate_config(config, &self.backend.rate_model())?;
        // A controller in force (selected, or installed by
        // `set_rate_controller`) takes the update, whatever the selector
        // says: the selector only picks the controller to build.
        let control = if self.plugged.is_some() {
            None
        } else if matches!(
            kind,
            ControllerKind::DefaultController | ControllerKind::PortRtc
        ) {
            // The one construction special case (`ControllerKind::build`):
            // the default controller's calibration is its engine's.
            Some(self.default_controller(config, &rate_params, kind == ControllerKind::PortRtc)?)
        } else {
            // The preset's rung is found by parsing every preset file
            // (`preset_speed`): only a controller tuned by it pays for it.
            kind.build(&self.controller_tuning())
        };
        let refine_tools = RefineTools::of(&rate_params);
        let stats = PluggedStats::of(&rate_params, self.config.quantizer);
        self.set_plugged_rate_control(control.map(|c| (c, refine_tools, stats)), config);
        self.note_plugged_spatial_config(config);
        self.info.set_rate(Some(config));
        self.send_encoder_info();
        Ok(())
    }

    /// Drive rate control through `control`, an implementation of the rate
    /// control trait (`rate_control/api.rs`) the caller supplies instead of
    /// one `rate.controller` selects, with `config`; it replaces any rate
    /// control in force (its learned state is not carried over).
    /// Later [`Encoder::set_rate_control`] calls update it.
    /// # Errors
    /// Settings the legacy controller refuses (target, buffer, quantizer
    /// bounds).
    pub fn set_rate_controller(
        &mut self,
        control: Box<dyn RateControl>,
        config: RateControlConfig,
    ) -> Result<(), RateControlError> {
        self.check_quantizer_bounds(&config)?;
        validate_config(config, &self.backend.rate_model())?;
        self.plugged = None;
        let rate_params = RateParams::from_overrides(&self.config.params);
        let refine_tools = RefineTools::of(&rate_params);
        let stats = PluggedStats::of(&rate_params, self.config.quantizer);
        self.set_plugged_rate_control(Some((control, refine_tools, stats)), config);
        self.note_plugged_spatial_config(config);
        self.info.set_rate(Some(config));
        self.send_encoder_info();
        Ok(())
    }

    /// The caller's quantizer bounds must lie in the codec's own range. The
    /// controller's model reaches past it by the extra rate steps
    /// (`quantizer_step_tables`), which are the engine's planning headroom,
    /// not quantizers a caller can name: without this check a bound in that
    /// headroom was accepted and acted as no bound at all.
    pub(super) fn check_quantizer_bounds(
        &self,
        config: &RateControlConfig,
    ) -> Result<(), RateControlError> {
        let model = self.backend.rate_model();
        let native = model.min_quantizer..=model.max_quantizer;
        let outside = |bound: Option<u32>| bound.is_some_and(|q| !native.contains(&q));
        if outside(config.min_quantizer) || outside(config.max_quantizer) {
            return Err(RateControlError(
                "quantizer bound outside the codec's range (QP 0-51 for H.264 and HEVC, \
                 0-63 for VVC; base_q_idx 1-255 for AV1, VP9 and AV2)",
            ));
        }
        Ok(())
    }

    /// A new engine of the default controller for the single-layer stream
    /// and `config`, calibrated by the codec, the stream's settings and its
    /// parameters `rate_params` (`rate_control/default_controller.rs` drives it).
    pub(super) fn new_layer_rate_controller(
        &self,
        config: RateControlConfig,
        rate_params: &RateParams,
    ) -> Result<LevelEngine, RateControlError> {
        let steps = self.rate_steps.clone();
        let model = self.backend.rate_model();
        let headroom = (self.rate_steps.len() - self.quantizer_steps.len()) as u32;
        let model = RateModel {
            max_quantizer: model.max_quantizer + headroom,
            ..model
        };
        let mut controller = LevelEngine::new(
            config,
            model,
            self.nominal_rate,
            u32::try_from(self.key_period()).unwrap_or(u32::MAX),
            self.config.quantizer,
            steps,
            self.layer.width * self.layer.height,
            rate_params,
            self.layer.rate_control_ladder,
        )?;
        controller.set_codec(self.config.codec);
        Ok(controller)
    }

    /// A measurement force naming a pattern the stream cannot code (a
    /// layered one on a stream signalling fewer layers, or any but a fixed
    /// structure's own) is refused here: answered with the encoder's choice
    /// it would code flat silently (2026-12-09: forced L1T2/L1T3 arms on a
    /// one-layer preset all coded flat).
    fn check_structure_force(&self, params: &RateParams) -> Result<(), RateControlError> {
        let structure = self
            .spatial
            .as_ref()
            .map_or(&self.structure, |spatial| spatial.structure.base());
        let legal = structure.legal_patterns();
        // Rounded: the parameters are small pattern codes.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let codes = [params.structure_force, params.structure_force_rest].map(|c| c.round() as u8);
        if codes.iter().any(|&code| code > 0 && !legal.contains(&code)) {
            return Err(RateControlError(
                "rate.structure_force / rate.structure_force_rest name a pattern this stream cannot code (its layer count or a fixed structure)",
            ));
        }
        // A fixed layered structure (one pattern, no flat cadence to open)
        // is never offered to the controller (`plan_plugged_structure`), so
        // a forced allocation would never be admitted: refused, not ignored
        // (pre-review of the 2026-12-09 stack, finding 5: fixed L1T2 forced
        // to depth 0.25 and 2.0 coded identical streams).
        let fixed_layered = legal.start() == legal.end() && !legal.contains(&1);
        let (depth, base_cadence, leaf) = forced_allocation(params);
        let allocation = depth.is_some() || base_cadence.is_some() || leaf.is_some();
        if fixed_layered && allocation {
            return Err(RateControlError(
                "rate.structure_force_depth / rate.structure_force_base_cadence / rate.structure_force_leaf on a fixed layered structure: nothing chooses its allocation there (set layers.adaptive 1, or rate.cadence_depth_scale / layers.base_cadence / rate.cadence_leaf_penalty for the whole stream)",
            ));
        }
        Ok(())
    }

    /// The default controller (`rate.controller` 0) for `config`: one
    /// layer's, or on a spatial stream every layer's ([`DefaultSpatialController`]),
    /// each with its block terms.
    fn default_controller(
        &mut self,
        config: RateControlConfig,
        rate_params: &RateParams,
        experimental: bool,
    ) -> Result<Box<dyn RateControl>, RateControlError> {
        let steered = self.in_frame.is_some();
        self.check_structure_force(rate_params)?;
        if self.spatial.is_some() {
            if experimental {
                return Err(RateControlError(
                    "rate.controller=5 supports only one spatial layer",
                ));
            }
            let (controllers, setup) = self.new_spatial_layer_controllers(config, rate_params)?;
            let layers = controllers
                .into_iter()
                .map(|rc| self.default_layer(rc, rate_params).in_spatial_stream())
                .collect();
            let port = DefaultSpatialController::new(layers, config, self.nominal_rate, setup)
                .with_steering(steered)
                .with_structure_choice(rate_params)?;
            return Ok(Box::new(port));
        }
        let controller = self.new_layer_rate_controller(config, rate_params)?;
        let mut layer = self.default_layer(controller, rate_params);
        if experimental {
            layer.enable_rtc_policy(&self.config, self.structure.is_adaptive());
        }
        let port = DefaultController::new(layer)
            .with_steering(steered)
            .with_structure_choice(rate_params)?;
        Ok(Box::new(port))
    }

    /// The default controller's layer driving `controller`, with its block
    /// terms under `rate_params`.
    fn default_layer(&self, controller: LevelEngine, rate_params: &RateParams) -> Layer {
        let persist = PersistParams::from_overrides(&self.config.params);
        let layers = LayerParams::from_overrides(&self.config.params);
        let planner = Self::default_block_planner(rate_params, &persist, &layers);
        Layer::new(controller, VarianceAq::of(rate_params))
            .with_reuse(
                self.default_reuse(rate_params, &persist),
                self.default_reuse_quantizers(),
            )
            .with_first_key(planner)
            .with_propagation(Self::default_propagation(rate_params, &layers))
            .with_concentration(
                planner
                    .then(|| self.default_concentration(rate_params))
                    .flatten(),
            )
    }

    /// Restore fixed-QP operation and its configured keyframe quality boost:
    /// any controller in force is removed, a plugged one on a spatial stream
    /// included.
    pub fn disable_rate_control(&mut self) {
        self.backend.set_rate_control_enabled(false);
        if let Some(spatial) = self.spatial.as_mut() {
            spatial.rate_config = None;
        }
        self.plugged = None;
        self.info.set_rate(None);
        self.send_encoder_info();
    }

    /// Hand the backend the encoder information message of the settings
    /// now in force, for the next key frame on.
    pub(super) fn send_encoder_info(&mut self) {
        self.backend
            .set_encoder_info(self.info.payload(self.config.quantizer));
        self.backend.set_stream_rate(self.info.stream_rate());
    }

    /// What the frame-level filter searches decided on the committed
    /// single-layer frames, by tool and frame role (`filter_outcome.rs`).
    #[must_use]
    pub fn filter_outcome_stats(&self) -> &FilterOutcomeStats {
        &self.filter_outcomes
    }

    /// Packet feedback and VBV statistics, or `None` in fixed-QP mode: the
    /// encoder's own counts (`plugged_stats.rs`), every spatial layer's
    /// together.
    #[must_use]
    pub fn rate_control_stats(&self) -> Option<RateControlStats> {
        self.plugged_rate_stats(Loan::Read)
    }

    /// [`Self::rate_control_stats`] without asking the controller for what
    /// only it knows (`key_loan_bits`, `peak_overflows`,
    /// `target_unreachable_frames` and the plan but for its strict room read
    /// 0 there; [`Self::rate_key_loan_bits`] reads the loan): the encoder's
    /// own counts at a handful of loads, for a caller that reads them every
    /// frame.
    #[must_use]
    pub fn rate_buffer_stats(&self) -> Option<RateControlStats> {
        self.plugged_rate_stats(Loan::Skipped)
    }

    /// Rate control's misprediction verdict over the stream so far (every
    /// spatial layer's together), or `None` in fixed-QP mode: callers
    /// report it loudly and, when it asks (`rate.fail_on_misprediction`),
    /// fail the run.
    #[must_use]
    pub fn rate_misprediction_summary(&self) -> Option<MispredictionSummary> {
        self.plugged_misprediction_summary()
    }

    /// Code the next frame at `forced` instead of the quantizer rate
    /// control plans for it (`None`: the plan), without re-coding it; the
    /// controller otherwise runs as usual. An oracle for measuring a
    /// quantizer sequence (`nanocodec encode --qp-replay`), not a control:
    /// the target is not held. It applies to the next frame planned under
    /// rate control, so a caller replaying a sequence sets it before every
    /// input frame.
    /// # Errors
    /// A forced quantizer on a stream with spatial layers: one quantizer
    /// per input cannot name each layer's, and a plugged controller is told
    /// of it only on single-layer pictures (`FrameParams::forced`).
    pub fn force_next_quantizer(
        &mut self,
        forced: Option<ForcedQuantizer>,
    ) -> Result<(), RateControlError> {
        if forced.is_some() && self.spatial.is_some() {
            return Err(RateControlError(
                "a forced quantizer (--qp-replay) codes single-layer streams only",
            ));
        }
        self.forced_quantizer = forced;
        Ok(())
    }

    /// Impose `offsets` (QP units per 8x8 luma cell, raster order) on the
    /// next frame if it is a key, on top of the block AQ terms (or a
    /// plugged controller's block map, `plan_plugged_map`); `None` clears
    /// it. An oracle for measuring a key's bit allocation
    /// (`key_oracle.rs`, `nanocodec encode --key-offsets`), not a control: a
    /// caller sets it before the frame it is for. Maps of another size are
    /// ignored.
    /// # Errors
    /// A map the stream cannot code, refused rather than silently coding
    /// the experiment's control (review 2026-12-07): on a spatial stream
    /// (the first analysed picture, the base layer's, would take a map meant
    /// for the full size), on a codec without block quantizers, or under a
    /// plugged controller that returns no block maps (the stream then has no
    /// block planner and no block-quantizer syntax).
    pub fn set_next_key_offsets(
        &mut self,
        offsets: Option<Vec<f64>>,
    ) -> Result<(), RateControlError> {
        if offsets.is_some() {
            if self.spatial.is_some() {
                return Err(RateControlError(
                    "a key offset map (--key-offsets) codes single-layer streams only",
                ));
            }
            let planned = match &self.plugged {
                Some(plugged) => plugged.returns_maps,
                None => self.layer.aq.is_some(),
            };
            if !B::SUPPORTS_BLOCK_QP || !planned {
                return Err(RateControlError(
                    "a key offset map (--key-offsets) needs block quantizers: this codec or rate controller codes none",
                ));
            }
        }
        self.key_offsets = offsets;
        Ok(())
    }

    /// Code `blocks` (16x16 blocks by input frame) as the codec's skip at
    /// its skip vector, whatever the encoder would have decided there
    /// (`forced_skip.rs`). Diagnostic: an oracle for measuring what a skip
    /// costs in the closed loop (`nanocodec encode --forced-skips`), not a
    /// control. Read back which were coded so with
    /// [`Encoder::take_applied_forced_skips`].
    pub fn set_forced_skips(&mut self, blocks: crate::ForcedSkipMap) {
        self.forced_skips = ForcedSkips::new(blocks);
    }

    /// The forced skips the kept codings coded so far, ending that log.
    pub fn take_applied_forced_skips(&mut self) -> Vec<crate::AppliedSkip> {
        self.forced_skips.take_applied()
    }

    /// Record the partition coded in every inter superblock from now on
    /// (`transplant.rs`, `nanocodec encode --partition-record`): an oracle
    /// for measuring a partition guide, not a control. Read it back with
    /// [`Encoder::take_partition_log`].
    pub fn record_partitions(&mut self) {
        self.transplant = Some(Transplant::Record(PartitionLog::default()));
    }

    /// Code `log`'s partitions in place of the plan in the inter superblocks
    /// it holds (`transplant.rs`, `nanocodec encode --partition-replay`): an
    /// oracle for measuring a partition guide, not a control. Those
    /// superblocks skip the RD partition search.
    pub fn replay_partitions(&mut self, log: PartitionLog) {
        self.transplant = Some(Transplant::Replay(log));
    }

    /// The partitions recorded since [`Encoder::record_partitions`], ending
    /// the recording; `None` when not recording.
    pub fn take_partition_log(&mut self) -> Option<PartitionLog> {
        match self.transplant.take() {
            Some(Transplant::Record(log)) => Some(log),
            other => {
                self.transplant = other;
                None
            }
        }
    }

    /// File inter superblock `sb`'s coded `partition` when recording
    /// (`transplant.rs`).
    pub(crate) fn record_partition(&mut self, sb: &Block, partition: &Partition) {
        let frame = self.next_index.saturating_sub(1);
        if let Some(Transplant::Record(log)) = self.transplant.as_mut() {
            log.record(frame, sb, partition);
        }
    }

    /// Whether inter superblocks report their searched partition for the
    /// transplant log.
    pub(crate) fn records_partitions(&self) -> bool {
        matches!(self.transplant, Some(Transplant::Record(_)))
    }

    /// Whether inter superblocks code a transplanted partition, without the
    /// RD partition search.
    pub(crate) fn replays_partitions(&self) -> bool {
        matches!(self.transplant, Some(Transplant::Replay(_)))
    }

    /// The analysis of the last frame the analyzer saw, per 8x8 luma cell:
    /// a diagnostic for the key-frame inheritance oracle (`key_oracle.rs`,
    /// `nanocodec encode --analysis-log`). `None` without an analyzer.
    #[must_use]
    pub fn last_cell_analysis(&self) -> Option<CellAnalysis> {
        self.layer
            .analyzer
            .as_ref()
            .and_then(Analyzer::analysis)
            .map(CellAnalysis::of)
    }

    /// Record decision labels from the next frame on (`labels.rs`): every
    /// superblock's inputs and coded cost, every searched node's candidate
    /// costs. Leaves the stream unchanged; costs encode time.
    ///
    /// # Errors
    ///
    /// A tool overriding a backend parameter the backend cannot change per
    /// superblock (not in [`CodecBackend::SUPERBLOCK_PARAMS`]), or a name no
    /// parameter has.
    pub fn enable_labels(&mut self, config: LabelConfig) -> Result<(), String> {
        let specs = crate::params::engine_specs();
        for tool in &config.tools {
            tool.overrides
                .validate(&[specs.as_slice(), B::PARAM_SPECS].concat())
                .map_err(|e| format!("label tool {}: {e}", tool.name))?;
            let (_, backend) = tool.split();
            if let Some(name) = backend.names().find(|n| !B::SUPERBLOCK_PARAMS.contains(n)) {
                return Err(format!(
                    "label tool {}: {name} cannot change per superblock in this codec",
                    tool.name
                ));
            }
        }
        self.decision_scratch
            .record_intra_trials(config.intra_trials);
        self.labels = Some(Box::new(Labeller::new(config)));
        Ok(())
    }

    /// The labels of the frames coded since the last call (none while the
    /// dump is off).
    pub fn take_labels(&mut self) -> Vec<FrameLabels> {
        self.labels
            .as_mut()
            .map_or_else(Vec::new, |l| std::mem::take(&mut l.done))
    }

    /// Request an intra refresh on the next input frame, without resetting RC history.
    pub fn request_keyframe(&mut self) {
        self.force_key(KeyRequest::Receiver);
    }

    /// Restart the upper layers' entropy-context chain every `sections`
    /// four-frame sections from the key (`context_chain.rs`; 0 turns it
    /// off), from the next frame on: a receiver that reports loss shortens
    /// it, so a lost top-layer picture spoils fewer of the ones after it.
    /// Ignored where the stream keeps no chain (no upper layer, a codec
    /// without one, spatial layers).
    pub fn set_context_chain_period(&mut self, sections: u32) {
        if let Some(chain) = self.layer.context_chain.as_mut() {
            chain.set_period_sections(u64::from(sections));
        }
    }

    /// The upper layers' context-chain period in sections (0: off, or no
    /// chain in this stream).
    #[must_use]
    pub fn context_chain_period(&self) -> u64 {
        self.layer
            .context_chain
            .as_ref()
            .map_or(0, ContextChain::period_sections)
    }

    /// The transport's packet loss rate, a hint for loss-aware CBR
    /// (`rate.loss_aware=1`, `loss_rate.rs`), clamped to
    /// `0..=`[`MAX_PACKET_LOSS_RATE`](crate::MAX_PACKET_LOSS_RATE). It takes
    /// effect from the next frame and holds across later
    /// [`Self::set_rate_control`] calls; ignored when loss-aware CBR is off.
    pub fn set_packet_loss_rate(&mut self, loss_rate: f32) {
        let rate = f64::from(loss_rate);
        self.packet_loss_rate = Some(rate);
        self.report_to_plugged(ReceiverReport::PacketLossRate(rate));
    }
}

impl<B: CodecBackend> Encoder<B> {
    /// The legacy port's reuse term (`persist.reuse`, on a codec with block
    /// quantizers), set as the encoder sets its own (`construct.rs`), with
    /// the prekey hold of still blocks at the stream's frame rate.
    fn default_reuse(
        &self,
        rate_params: &RateParams,
        persist: &PersistParams,
    ) -> Option<DefaultReuse> {
        (persist.reuse >= 0.5 && B::SUPPORTS_BLOCK_QP).then(|| {
            let term = ReuseRefine::new(true)
                .level_priced(persist.reuse_level_price >= 0.5)
                .key_cells(f64::from(persist.reuse_keys));
            let rate = self.config.frame_rate;
            let fps = f64::from(rate.num) / f64::from(rate.den);
            DefaultReuse::new(term, StillPlan::new(rate_params, fps, true))
        })
    }

    /// The legacy port's layer propagation term (`layers.propagation`, on a
    /// codec with block quantizers), as the encoder's block planner holds
    /// it (`aq.rs`), with the prekey run-up the encoder gives it.
    fn default_propagation(
        rate_params: &RateParams,
        layers: &LayerParams,
    ) -> Option<DefaultPropagation> {
        let term = Propagation::new(layers).filter(|_| B::SUPPORTS_BLOCK_QP)?;
        Some(DefaultPropagation::new(
            term,
            f64::from(layers.propagation_grid),
            f64::from(rate_params.prekey_quiet),
        ))
    }

    /// The legacy port's base-MC concentration and key AQ, where the legacy
    /// encoder would plan them (through its block planner; base-MC on its
    /// tool-cadence base pictures, `decision.base_period`), on a stream
    /// with the legacy block planner.
    fn default_concentration(&self, rate_params: &RateParams) -> Option<DefaultConcentration> {
        let (_, qp_offsets) = self.backend.block_qp_grid();
        let max_offset = rate_params.aq_max_offset;
        let grid = (
            f64::from(max_offset),
            heuristic_offset_step(max_offset, qp_offsets),
        );
        let base_period = (self.decision_params.base_period.round() as u64).max(1);
        let strengths = (
            f64::from(rate_params.base_mc_aq_qp),
            f64::from(rate_params.key_aq_qp),
        );
        DefaultConcentration::new(strengths, grid, base_period)
    }

    /// Whether the legacy encoder builds a block planner for this stream's
    /// settings (`construct.rs`): its first-key refinement goes through it,
    /// so the port refines only where it would.
    fn default_block_planner(
        rate_params: &RateParams,
        persist: &PersistParams,
        layers: &LayerParams,
    ) -> bool {
        B::SUPPORTS_BLOCK_QP && BlockAq::planned(rate_params, persist, layers)
    }

    /// The quantizers the legacy port's reuse level is read from: the
    /// configured one (before the controller has an inter level) and the
    /// codec's coarsest native one (`Encoder::reuse_sample_step` reads a
    /// level past it as it).
    fn default_reuse_quantizers(&self) -> (u32, u32) {
        let native_max = u32::try_from(self.quantizer_steps.len() - 1).unwrap_or(u32::MAX);
        (self.config.quantizer, native_max)
    }
}
