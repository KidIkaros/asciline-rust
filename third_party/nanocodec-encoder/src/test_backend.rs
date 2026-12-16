//! The answers of the engine's unit-test backends (inert stand-ins for a
//! codec) to the `CodecBackend` items every backend must give, in groups, so
//! each test backend writes out only what its test is about.
//!
//! `inert_hooks!(stream, frame, ...)` inside an `impl CodecBackend`; a test
//! backend that answers an item itself leaves out the group holding it.

/// Expand the named answer groups (see the module doc).
macro_rules! inert_hooks {
    (families) => {
        const COMPOUND: $crate::Support = $crate::Support::Unsupported("test backend");
        const PRIMARY_PAIR: $crate::Support = $crate::Support::Unsupported("test backend");
        const CODED_COPIES: $crate::Support = $crate::Support::Unsupported("test backend");
    };
    (square) => {
        const RECTANGULAR_LEAVES: $crate::Support = $crate::Support::Unsupported("test backend");
    };
    (filters) => {
        fn row_filter(&self) -> Option<$crate::RowFilter> {
            None
        }

        fn filter_frame(&mut self, _: &mut nc_common::SourceFetch<'_>, _: &mut nc_common::Picture) {}

        fn set_picture_use(&mut self, _: $crate::PictureUse) -> $crate::FilterWork {
            $crate::FilterWork::Samples
        }

        fn coded_skip_share(&self) -> f32 {
            0.0
        }
    };
    (stream) => {
        const PARAM_SPECS: &'static [&'static [$crate::ParamSpec]] = &[];
        const FRAME_PARAM_SPECS: &'static [&'static [$crate::ParamSpec]] = &[];
        const STREAM_FIXED_PARAMS: &'static [&'static str] = &[];
        const DEFAULT_PARAMS: &'static [(&'static str, f32)] = &[];
        const FIXED_QP_PARAMS: &'static [(&'static str, f32)] = &[];
        const SECOND_REFERENCE_REACH: u64 = $crate::POC_SECOND_REFERENCE_REACH;
        const VECTOR_REACH: usize = $crate::ENGINE_VECTOR_REACH;
        const SUPPORTS_BLOCK_QP: bool = false;
        const BLOCK_QP_LOG2: u8 = 0;
        const BLOCK_QP_OFFSETS: usize = usize::MAX;
        const INTRA_REFRESH: bool = false;
        const RECODE: bool = false;
        const SUPPORTS_LAMBDA_HEADROOM: bool = false;

        fn set_block_qp(&mut self, _enabled: bool) {}

        fn block_qp_offset(&mut self, requested: i16) -> i16 {
            requested
        }

        fn loop_filter_reach(&self) -> usize {
            $crate::DEFAULT_LOOP_FILTER_REACH
        }

        fn continue_from(&mut self, _: &Self) {}

        fn supports_long_term_reference(&self) -> bool {
            false
        }

        fn supports_second_reference(&self) -> bool {
            false
        }

        fn supports_inter(&self) -> bool {
            false
        }

        fn supports_temporal_layers(&self) -> bool {
            false
        }

        fn coded_size(&self, width: usize, height: usize) -> (usize, usize) {
            (width, height)
        }

        fn rate_control_quantizer_step(&self, quantizer: u32) -> f64 {
            $crate::qp_quantizer_step(quantizer)
        }

        fn rate_model(&self) -> $crate::RateModel {
            $crate::RateModel::QP
        }

        fn set_rate_control_enabled(&mut self, _: bool) {}
    };
    (frame) => {
        fn select_reference(&mut self, _: &$crate::Block, _: $crate::ReferenceChoice) {}

        fn set_frame_context(&mut self, _: &$crate::FrameContext) {}

        fn set_frame_params(&mut self, _: &$crate::ParamOverrides) {}

        fn relative_quantizer(&self) -> f32 {
            0.5
        }

        fn commit_frame(&mut self) {}

        fn prices_final_candidates(&self) -> bool {
            false
        }
    };
    (layout) => {
        fn source_reach(&self) -> $crate::SourceReach {
            $crate::SourceReach::DEFAULT
        }

        fn max_leaf_log2(&self) -> u8 {
            self.superblock_log2()
        }

        fn full_spectrum_log2(&self) -> u8 {
            self.superblock_log2()
        }

        fn intra_estimate_log2(&self) -> u8 {
            $crate::WHOLE_LEAF_INTRA_ESTIMATE_LOG2
        }

        fn mv_seeds(&mut self, _: &$crate::Block, _: &mut Vec<$crate::Mv>) {}

        fn planner_leaf_bits(&self) -> f32 {
            0.0
        }

        fn supports_intra_leaf_cost(&self) -> bool {
            false
        }

        fn intra_leaf_cost(&mut self, _: &nc_common::Source<'_>, _: &$crate::Block) -> Option<f32> {
            None
        }
    };
    (static_skips) => {
        fn skip_vector(&mut self, _: &$crate::Block, _: usize) -> Option<$crate::Mv> {
            None
        }

        fn predict_at(
            &mut self,
            _: &$crate::Block,
            _: $crate::Mv,
            _: &nc_common::Picture,
            _: $crate::SkipPlanes,
            _: &mut nc_common::Picture,
        ) -> bool {
            false
        }

        fn arm_skip(&mut self, _: &$crate::Block, _: $crate::Mv) -> bool {
            false
        }

        fn dead_zones(&self) -> Option<[f32; 2]> {
            None
        }

        fn takes_static_skips(&self) -> bool {
            true
        }
    };
    (ranking) => {
        fn luma_filter(&self) -> Option<nc_dsp::Filter> {
            None
        }

        fn cache_exact_luma(
            &mut self,
            _: &$crate::Block,
            _: $crate::Mv,
            _: nc_dsp::Filter,
            _: &[u8],
            _: nc_dsp::Variance,
        ) {
        }

        fn mv_candidates(&mut self, _: &$crate::Block, _: &mut Vec<$crate::Mv>) {}

        fn mode_bits(&self, _: &$crate::Block, _: &$crate::PredictionMode) -> f32 {
            0.0
        }
    };
    (lambda) => {
        fn lambda(&self) -> f32 {
            1.0
        }
    };
    (final_stage) => {
        fn final_intra_screen(
            &mut self,
            _: &nc_common::Source<'_>,
            _: &nc_common::Picture,
            _: &$crate::Block,
        ) -> Option<(f32, f32)> {
            None
        }

        fn final_coded_cost(
            &mut self,
            _: &nc_common::Source<'_>,
            _: &nc_common::Picture,
            _: &$crate::Block,
            _: $crate::FinalCandidate,
        ) -> Option<f32> {
            None
        }
    };
    ($($group:ident),+ $(,)?) => {
        $($crate::test_backend::inert_hooks!($group);)+
    };
}

pub(crate) use inert_hooks;
