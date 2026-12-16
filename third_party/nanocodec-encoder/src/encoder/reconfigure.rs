//! Mid-stream reconfiguration: frame rate, stream and coded resolution
//! (including adaptive coded resolution and the evidence it decides on),
//! and intra refresh.

use super::construct::{check_dimensions, max_quantizer};
use super::plugged_spatial::UnitPictures;
use super::staging::{padding_buffers, visible_luma, visible_source_luma};
use super::{Encoder, RECON_BORDER};
use crate::backend::CodecBackend;
use crate::config::{ConfigError, EncoderConfig, FrameRate};
use crate::refresh::{IntraRefresh, MIN_REFRESH_PERIOD, RefreshSweep};
use crate::resolution::{CodedScale, half_size};
use crate::source_scale::PictureResampler;
use crate::structure::longest_reference_distance;
use nc_analysis::link::MAX_REFERENCE_SLOTS;
use nc_common::{Picture, PlaneView, SourceFetch};

impl<B: CodecBackend> Encoder<B> {
    /// Untimed frames from the next one on are one frame of `rate` apart
    /// (a camera changing its rate without passing timestamps): rate
    /// control budgets each for that time and `FrameMetadata::timestamp_us`
    /// advances by it. Timestamped frames ([`Encoder::encode_at`]) follow
    /// their own intervals, so a rate change needs nothing there. The
    /// signalled timing is unchanged; streams whose rate changes should use
    /// `TimingSignal::Variable`.
    ///
    /// # Errors
    ///
    /// [`ConfigError::FrameRate`] for a zero numerator or denominator.
    pub fn set_frame_rate(&mut self, rate: FrameRate) -> Result<(), ConfigError> {
        if rate.num == 0 || rate.den == 0 {
            return Err(ConfigError::FrameRate);
        }
        self.timeline.set_rate(rate);
        self.nominal_rate = rate;
        self.key_clock.set_nominal(self.timeline.nominal_us());
        self.reconfigure_plugged_rate();
        Ok(())
    }

    /// Code the next frame at `width` x `height` (visible size): a key frame
    /// starting a new coded video sequence with new parameter sets or
    /// sequence header, every reference replaced. Rate control keeps its
    /// models (normalised by the content complexity, which follows the
    /// picture size) and its buffer and debt, so the first frames after the
    /// switch are sized from what it has learned (the controller is told
    /// the new sizes, and restarts what it lays out per picture size); the frame index,
    /// timestamps, the periodic key schedule and intra refresh continue. A
    /// long-term reference restarts with the key frame. Input frames from
    /// then on must have the new size.
    ///
    /// # Errors
    ///
    /// The dimensions the backend rejects (the encoder is unchanged).
    pub fn set_resolution(&mut self, width: usize, height: usize) -> Result<(), ConfigError> {
        if (width, height) == (self.config.width, self.config.height) {
            return Ok(());
        }
        // The caller's layer count: `self.config` holds the configured one
        // (`configured_temporal_layers`), which would read as the caller's.
        let mut next = Self::new(EncoderConfig {
            width,
            height,
            temporal_layers: self.caller_temporal_layers,
            ..self.config.clone()
        })?;
        let refresh = self.refresh.as_ref().map(RefreshSweep::settings);
        if refresh.is_some() {
            next.set_intra_refresh(refresh)?;
        }
        // Nothing below fails: `self` is unchanged on every error.
        next.backend.continue_from(&self.backend);
        next.info = self.info.clone();
        next.send_encoder_info();
        next.packet_loss_rate = self.packet_loss_rate;
        next.reconstruction_read = self.reconstruction_read;
        next.rate_trace = self.rate_trace;
        next.rate_trace_warnings = self.rate_trace_warnings;
        // The controller carries on, told the new sizes (its `configure`:
        // `RateConfig::layers`' pixels), from which it restarts what is laid
        // out per picture size (`DefaultController` restarts its layer controllers
        // there).
        next.plugged = self.plugged.take();
        if let Some(plugged) = next.plugged.as_mut().filter(|_| self.spatial.is_some()) {
            // The new structure numbers its pictures from 0 again: a report
            // on a unit coded before names none of them.
            plugged.unit_pictures = UnitPictures::default();
        }
        if let Some(config) = self.spatial.as_ref().and_then(|s| s.rate_config) {
            next.note_plugged_spatial_config(config);
        }
        next.reconfigure_plugged_rate();
        if refresh.is_some() {
            next.sync_key_period();
        }
        next.next_index = self.next_index;
        next.timeline = self.timeline.clone();
        next.key_clock = self.key_clock.clone();
        next.layer.last_key_index = self.layer.last_key_index;
        next.layer.cadence_origin = self.layer.cadence_origin;
        next.random = self.random.take();
        next.set_up_plugged_block_syntax();
        next.force_keyframe = true;
        *self = next;
        Ok(())
    }

    /// Code the following frames at `width` x `height` (at most the stream
    /// size) without a key frame: inter frames predict from references of
    /// the old size by the codec's scaled prediction (AV1 §7.11.3.3), and
    /// the stream keeps its size, which the backend signals as every
    /// frame's render size so players display at a constant size. Rate
    /// control, the temporal structure, the reference slots, timestamps and
    /// key schedule carry on. The engine's own reference pictures and the
    /// analyzer's reference sources are resampled to the new size as
    /// proxies for its decisions; the backend keeps the exact pictures it
    /// predicts from. Input frames stay at the stream size and are
    /// resampled to the coded size.
    ///
    /// # Errors
    ///
    /// A backend without scaled references (`set_resolution` switches
    /// with a key frame instead), intra refresh (its sweep is laid out for
    /// one size), or dimensions the engine or backend rejects; the encoder
    /// is unchanged.
    pub fn set_coded_resolution(&mut self, width: usize, height: usize) -> Result<(), ConfigError> {
        if self.spatial.is_some() {
            return Err(ConfigError::SpatialScalability(
                "set_coded_resolution is not supported with spatial layers",
            ));
        }
        if (width, height) == (self.layer.width, self.layer.height) {
            return Ok(());
        }
        if !self.backend.supports_scaled_references() {
            return Err(ConfigError::Resolution(
                "this codec cannot predict across picture sizes: use set_resolution",
            ));
        }
        if self.refresh.is_some() {
            return Err(ConfigError::Resolution("not with intra refresh"));
        }
        let multiple = 1usize << self.backend.min_block_log2();
        let picture = EncoderConfig {
            width,
            height,
            ..self.config.clone()
        };
        let coded = self.backend.coded_size(width, height);
        check_dimensions(&picture, coded, multiple)?;
        let bad_dims = |_| ConfigError::Dimensions {
            width,
            height,
            multiple,
        };
        let pool = self
            .layer
            .references
            .as_ref()
            .expect("references are present between frames");
        let resampled = pool
            .resampled(coded.0, coded.1, RECON_BORDER)
            .map_err(bad_dims)?;
        let padding = padding_buffers(&picture, coded).map_err(bad_dims)?;
        let scaler = PictureResampler::of_stream_source(
            (self.config.width, self.config.height),
            (width, height),
        );
        // The resampled frame's picture, at the new coded size.
        let input = match scaler {
            Some(_) => Some(Picture::new(width, height, 0).map_err(bad_dims)?),
            None => None,
        };
        // Before the first frame no slot holds a picture.
        let held = if self.next_index > 0 {
            pool.slot_pictures()
        } else {
            [None; MAX_REFERENCE_SLOTS]
        };
        // The backend's check is the one that can refuse sizes the engine
        // accepted; the analyzer's resize then fails only where the
        // padding and scaler above already did.
        self.backend.set_frame_size(width, height, &held)?;
        if let Some(analyzer) = self.layer.analyzer.as_mut() {
            analyzer.resize(width, height).map_err(bad_dims)?;
        }
        if self.next_index > 0 && self.switched_recon.is_none() {
            self.switched_recon = Some(self.reconstruction().clone());
        }
        self.layer.references = Some(resampled);
        self.layer.padding = padding;
        self.scaler = scaler;
        self.layer.input = input;
        (self.layer.width, self.layer.height) = (width, height);
        (self.layer.coded_width, self.layer.coded_height) = coded;
        self.reconfigure_plugged_rate();
        // The reuse term's per-cell history is laid out for the old size.
        if let Some(old) = self.layer.reuse.as_ref() {
            self.layer.reuse = Some(old.restarted());
            self.layer.reuse_last_frame = None;
        }
        Ok(())
    }

    /// Under `resolution.adaptive`, measure an inter frame's displayed
    /// error and the half size's floor when the policy asks for evidence
    /// (`resolution_evidence.rs`). `stream_luma` is the luma of the
    /// caller's stream-size frame, read in place; `coded_source` and `recon`
    /// are the frame's coded-size source and reconstruction.
    pub(super) fn gather_resolution_evidence(
        &mut self,
        stream_luma: &PlaneView<'_>,
        coded_source: &mut SourceFetch<'_>,
        recon: &Picture,
    ) {
        let (Some(policy), Some(probe)) =
            (self.resolution.as_mut(), self.resolution_probe.as_mut())
        else {
            return;
        };
        if !policy.wants_evidence() {
            return;
        }
        let coded = (self.layer.width, self.layer.height);
        let sample = match self.scaler {
            None => probe.full_size(
                &self.dsp,
                &visible_source_luma(coded_source, coded),
                &visible_luma(recon, coded),
            ),
            Some(_) => probe.half_size(
                &self.dsp,
                stream_luma,
                &visible_source_luma(coded_source, coded),
                &visible_luma(recon, coded),
            ),
        };
        policy.add_evidence(sample);
    }

    /// After an inter frame under `resolution.adaptive`: hand rate
    /// control's planned step (the controller's inter level as last kept) to
    /// the policy (`resolution.rs`) and switch the coded size for the next
    /// frame when it says so.
    pub(super) fn adapt_coded_resolution(&mut self) {
        let level = self.plugged_inter_level();
        let (Some(policy), Some(level)) = (self.resolution.as_mut(), level) else {
            return;
        };
        // An intra-refresh sweep is laid out for the size it started at.
        if self.refresh.is_some() {
            return;
        }
        let largest = self.quantizer_steps[max_quantizer(self.config.codec) as usize];
        let planned = self.rate_steps[(level as usize).min(self.rate_steps.len() - 1)];
        let Some(scale) = policy.observe(planned / largest) else {
            return;
        };
        let (width, height) = match scale {
            CodedScale::Full => (self.config.width, self.config.height),
            CodedScale::Half => half_size(self.config.width, self.config.height),
        };
        // The policy only runs where switching is supported (checked at
        // creation), and both sizes passed the dimension checks then.
        self.set_coded_resolution(width, height)
            .expect("adaptive resolution sizes are valid");
    }

    /// Enable intra refresh (`refresh.rs`) instead of periodic key frames, or
    /// disable it (`None`); takes effect at the next frame. An adaptive
    /// temporal structure is held flat while it is on (the sweep starts with
    /// the first flat frame); a fixed layered structure sweeps on its
    /// base-layer frames only, over as many of them as cover the period.
    ///
    /// # Errors
    ///
    /// [`ConfigError::IntraRefresh`] with spatial layers, without inter
    /// frames, for a backend that cannot recover by it, beside an explicit
    /// second reference, or for a period below [`MIN_REFRESH_PERIOD`].
    pub fn set_intra_refresh(&mut self, refresh: Option<IntraRefresh>) -> Result<(), ConfigError> {
        if let Some(settings) = refresh {
            if self.spatial.is_some() {
                return Err(ConfigError::IntraRefresh(
                    "not supported with spatial layers",
                ));
            }
            if !self.backend.supports_inter() {
                return Err(ConfigError::IntraRefresh(
                    "the backend codes no inter frames",
                ));
            }
            // A backend that does not keep its own choices inside the
            // window's rules (`CodecBackend::INTRA_REFRESH`) would let a
            // decoder stay wrong after a loss: the sweep would silently
            // replace keys with nothing.
            if !B::INTRA_REFRESH {
                return Err(ConfigError::IntraRefresh(
                    "the codec cannot recover by intra refresh (VP9, AV2)",
                ));
            }
            // A block predicting from the HQ frame may reach back past the
            // sweep's clean region: an explicit `refs.second` refuses the
            // sweep, the unified plan (a default) is suspended for it below.
            if self.layer.second.as_ref().is_some_and(|s| !s.is_planned()) {
                return Err(ConfigError::IntraRefresh("not with a second reference"));
            }
            if settings.period < MIN_REFRESH_PERIOD {
                return Err(ConfigError::IntraRefresh("period below 2 frames"));
            }
            // An adaptive structure is held flat for the sweep: layers the
            // caller asked for would silently not be coded. Asked for at
            // creation without `layers.adaptive`, the sweep selects the
            // fixed structure instead (`fixed_layers_for_refresh`).
            if self.caller_temporal_layers > 1 && self.structure.is_adaptive() {
                return Err(ConfigError::IntraRefresh(
                    "the adaptive temporal layers (layers.adaptive 1) would be coded flat: use \
                     fixed layers (layers.adaptive 0, the default when intra refresh is set at \
                     creation), whose base layer the sweep runs on",
                ));
            }
        }
        if let Some(second) = self.layer.second.as_mut() {
            second.suspend(refresh.is_some());
        }
        self.structure.set_hold_flat(refresh.is_some());
        if refresh != self.refresh.as_ref().map(RefreshSweep::settings) {
            // An adaptive structure is held flat (the sweep runs on every
            // frame); a fixed layered one sweeps on its base-layer frames.
            let base_spacing = if self.structure.is_adaptive() {
                1
            } else {
                longest_reference_distance(self.config.temporal_layers)
            };
            self.refresh = refresh.map(|settings| {
                RefreshSweep::new(
                    settings,
                    self.layer.coded_width,
                    1 << self.backend.min_block_log2(),
                    self.backend.loop_filter_reach(),
                )
                .with_frame_spacing(base_spacing)
            });
        }
        self.sync_key_period();
        Ok(())
    }

    /// Tell rate control the key period as it now stands: the
    /// controller's configuration when its interval changed (at once:
    /// turning refresh on removes the periodic key a controller could
    /// otherwise have waited for).
    pub(super) fn sync_key_period(&mut self) {
        self.reconfigure_plugged_key_period();
    }
}

#[cfg(test)]
mod tests {
    use super::super::engine_trial;
    use super::*;
    use crate::params::RateParams;
    use crate::rate_control::RateControlConfig;

    #[test]
    fn rate_control_started_after_a_frame_rate_change_runs_at_the_new_rate() {
        let mut encoder = engine_trial::tests::encoder();
        encoder
            .set_frame_rate(FrameRate { num: 15, den: 1 })
            .unwrap();
        // The default controller's engine, as `set_rate_control` builds it.
        let controller = encoder
            .new_layer_rate_controller(
                RateControlConfig::new(300_000),
                &RateParams::from_overrides(&encoder.config.params),
            )
            .expect("rate control on");
        assert_eq!(controller.nominal_fps(), 15.);
    }
}
