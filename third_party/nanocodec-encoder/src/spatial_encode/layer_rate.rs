//! Spatial streams' reference statistics, and what the default rate
//! controller's spatial mode is set up from (one engine per layer, the
//! layers' shares).

use super::SpatialReferenceStats;
use crate::backend::CodecBackend;
use crate::encoder::Encoder;
use crate::encoder::construct::max_quantizer;
use crate::params::RateParams;
use crate::rate_control::default_controller::spatial::SpatialSetup;
use crate::rate_control::{
    LevelEngine, RateControlConfig, RateControlError, RateModel, RecodeRule,
};
use crate::spatial::SpatialLayerPlan;

impl<B: CodecBackend> Encoder<B> {
    /// Cumulative reference-selection counts summed across all enhancement
    /// spatial layers (`S1`, plus `S2` in 3-layer mode; `None` in single-layer).
    #[must_use]
    pub fn spatial_reference_stats(&self) -> Option<SpatialReferenceStats> {
        let spatial = self.spatial.as_ref()?;
        let steps = usize::from(spatial.config.layers) - 1;
        Some(
            spatial.step_ref_stats[..steps]
                .iter()
                .fold(SpatialReferenceStats::default(), |sum, &step| sum.add(step)),
        )
    }

    /// Cumulative reference-selection counts for enhancement `spatial_id`
    /// (`1` = `S1` from `S0`, `2` = `S2` from `S1`).
    #[must_use]
    pub fn layer_reference_stats(&self, spatial_id: u8) -> Option<SpatialReferenceStats> {
        let spatial = self.spatial.as_ref()?;
        if spatial_id == 0 || spatial_id >= spatial.config.layers {
            return None;
        }
        Some(spatial.step_ref_stats[usize::from(spatial_id - 1)])
    }

    /// What the default controller's spatial mode is set up from: the
    /// stream's spatial configuration, key period, quantizer and codec, and
    /// the layer engines' model, steps, parameters and ladders.
    fn spatial_setup(&self, rate_params: &RateParams) -> SpatialSetup {
        let spatial = self.spatial.as_ref().expect("spatial mode checked");
        let model = self.backend.rate_model();
        let headroom = (self.rate_steps.len() - self.quantizer_steps.len()) as u32;
        let layers = 0..spatial.config.layers;
        SpatialSetup {
            shares: spatial.config.layer_rate_shares.clone(),
            enhancement_interval: spatial.config.enhancement_interval,
            inter_layer: spatial.config.inter_layer,
            layer_sizes: layers
                .clone()
                .map(|sid| {
                    let layer = spatial.layer(&self.layer, sid);
                    (layer.width, layer.height)
                })
                .collect(),
            recode: RecodeRule::of(rate_params),
            intra_period: self.config.intra_period,
            fixed_quantizer: self.config.quantizer,
            native_max: max_quantizer(self.config.codec),
            codec: self.config.codec,
            model: RateModel {
                max_quantizer: model.max_quantizer + headroom,
                ..model
            },
            steps: self.rate_steps.clone(),
            params: *rate_params,
            ladders: layers
                .map(|sid| spatial.layer(&self.layer, sid).rate_control_ladder)
                .collect(),
        }
    }

    /// One engine per spatial layer for the stream's `config`
    /// ([`SpatialSetup::layer_controllers`]), and what they were set up
    /// from: `DefaultController`'s on a spatial stream.
    pub(in crate::encoder) fn new_spatial_layer_controllers(
        &mut self,
        config: RateControlConfig,
        rate_params: &RateParams,
    ) -> Result<(Vec<LevelEngine>, SpatialSetup), RateControlError> {
        let setup = self.spatial_setup(rate_params);
        let controllers = setup.layer_controllers(config, self.nominal_rate)?;
        Ok((controllers, setup))
    }

    /// Count the reference choices of enhancement picture `layer_plan`
    /// while it codes, when it predicts from both the lower layer and its
    /// own last picture (`--spatial-stats`, the inter-layer hit rate).
    pub(super) fn count_upper_layer_references(&mut self, layer_plan: &SpatialLayerPlan) {
        let step = usize::from(layer_plan.spatial_id - 1);
        let spatial = self.spatial.as_mut().expect("spatial mode");
        spatial.coding_inter_layer_step = (layer_plan.predicts_from_lower
            && layer_plan.references.secondary.is_some())
        .then_some(step);
    }
}
