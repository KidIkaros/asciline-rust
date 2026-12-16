//! A picture's complexity as the rate control interface gives it
//! ([`super::FrameParams::complexity`]): named per-picture means read
//! through accessors. The means that sum the picture's blocks are made on
//! read from the analysis (whose block totals are kept once made), so a
//! controller that never reads one costs nothing for it: under the legacy
//! port, which reads only the static share and the camera motion, the
//! three block sums were 72 k instructions a 720p picture on every codec
//! and preset (callgrind, 2026-12-07). Tests and offline drivers build one
//! from plain numbers ([`Complexity::from_values`]).

use nc_analysis::FrameAnalysis;

/// Luma samples in an 8x8 pre-analysis block, and the 2x2-mean samples
/// its scene SAD sums (`nc_analysis::SceneSad`).
const BLOCK_SAMPLES: f64 = 64.;
const SCENE_SAD_SAMPLES: f64 = 16.;

/// The input's pre-analysis, as plain per-picture means: what the encoder
/// measured before planning the picture, at no extra cost (the x264 /
/// libvpx practice of handing rate control the look-ahead's SAD / SATD).
/// Every `Option` is `None` when unknown, never 0: a 0 means measured as
/// unchanged (SVT reads a zero distortion as a repeated picture).
/// Informative only: how a controller models size from it (if at all) is
/// its own business. A motion-compensated cost (`inter_cost`, x264-style
/// SATD after motion search) can be added when the analysis measures one
/// before rate planning; today it does not.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComplexityValues {
    /// Mean luma variance per sample of the input, squared sample levels:
    /// each 8x8 block's sum of squared deviations from its mean, summed and
    /// divided by the samples (`PreAnalysis::mean_variance`; SVT's
    /// `pic_avg_variance`). What an intra coding has to code: prices a key.
    pub intra_variance: f32,
    /// Mean absolute luma difference per sample between the input and its
    /// reference's reconstruction at zero motion, sample levels (the 8x8
    /// zero-vector SADs, `Residual::zero_sads`, summed and divided by the
    /// samples): what an inter picture has to code before motion
    /// compensation. `None` without a reference (a key, the first picture).
    pub zero_motion_sad: Option<f32>,
    /// Mean motion-compensated luma SAD per sample against the reference's
    /// reconstruction, sample levels, in the same unit and against the same
    /// picture as [`Self::zero_motion_sad`], and never above it: each 8x8
    /// block's best full-pel SAD from the motion search (full resolution,
    /// even rows read and doubled: an estimate of all 64 samples), summed
    /// over the superblocks (`SbStats::me_dist`), divided by the picture's
    /// samples, and capped at the zero-vector mean (the zero vector is
    /// always a candidate; only the row estimate can exceed it). SVT-AV1's
    /// `cur_avg_base_me_dist / 4096`, which is measured against the
    /// source picture instead. `None` without a reference, or where the
    /// motion search has not run before rate planning.
    pub mc_sad: Option<f32>,
    /// Mean absolute luma difference per sample between the input and the
    /// source of its reference picture (the previous input in a flat chain),
    /// sample levels, measured on the 2x2-mean luma (the scene SADs the
    /// scene-change test reads; libvpx's `avg_source_sad`): activity
    /// independent of coding quality. `None` for the first input.
    pub source_change_sad: Option<f32>,
    /// Share of the 8x8 blocks the analysis classes static against the
    /// reference's source, 0..1 (`Scene::static_share`); `None` where not
    /// measured.
    pub low_motion_share: Option<f32>,
    /// Camera motion against the picture's reference, luma samples per
    /// picture: the global motion fit's translation plus its zoom at the
    /// picture edge, divided by the reference distance (as
    /// [`super::StretchFacts::camera_motion`], for this picture alone).
    /// Measured at any reference distance (over two or more pictures the
    /// fit sees the net displacement, so jitter that reverses within the
    /// interval cancels). `None` without a reference or a motion fit.
    pub camera_motion: Option<f32>,
    /// Share of the picture difference motion compensation removes, 0..1
    /// (as [`super::StretchFacts::compensable_share`], for this picture
    /// alone). Only against the immediately preceding picture (the share is
    /// not comparable over longer distances); `None` otherwise or where not
    /// measured. Some only where [`Self::camera_motion`] is.
    pub compensable_share: Option<f32>,
    /// The analysis' running sensor-noise sigma of a half-level sample
    /// (`nc_analysis::noise`; for sensor noise half the luma samples'),
    /// sample levels; `None` until estimated.
    pub noise_sigma: Option<f32>,
}

/// The picture's [`ComplexityValues`], each read when asked: see the
/// module doc. A picture without an analysis (one below the analysis
/// pyramid's minimum size, or a repeat, which is not analysed) reads zeros
/// and `None`, as its default does.
#[derive(Clone, Copy, Debug)]
pub struct Complexity<'a>(Facts<'a>);

#[derive(Clone, Copy, Debug)]
enum Facts<'a> {
    Values(ComplexityValues),
    Measured {
        analysis: &'a FrameAnalysis,
        /// Camera motion and, against the immediately preceding picture,
        /// compensable share, as the encoder's QP cadence reads them (a few
        /// operations).
        motion: Option<(f32, Option<f32>)>,
    },
}

// The four block-sum readers are kept out of line: read once a picture,
// their walks inlined into a controller's planning changed the code of its
// per-cell loops (selector 2, +9.4 k instructions a 720p picture, callgrind).
impl Default for Complexity<'_> {
    fn default() -> Self {
        Self::from_values(ComplexityValues::default())
    }
}

impl<'a> Complexity<'a> {
    /// The facts given as plain numbers.
    #[must_use]
    pub const fn from_values(values: ComplexityValues) -> Self {
        Self(Facts::Values(values))
    }

    /// The facts of `analysis`, with its camera motion and compensable
    /// share `motion` as the encoder's QP cadence reads them.
    pub(crate) const fn measured(
        analysis: &'a FrameAnalysis,
        motion: Option<(f32, Option<f32>)>,
    ) -> Self {
        Self(Facts::Measured { analysis, motion })
    }

    /// [`ComplexityValues::intra_variance`].
    #[must_use]
    #[inline(never)]
    pub fn intra_variance(&self) -> f32 {
        match self.0 {
            Facts::Values(v) => v.intra_variance,
            Facts::Measured { analysis, .. } => analysis.pre().mean_variance(),
        }
    }

    /// [`ComplexityValues::zero_motion_sad`].
    #[must_use]
    #[inline(never)]
    pub fn zero_motion_sad(&self) -> Option<f32> {
        match self.0 {
            Facts::Values(v) => v.zero_motion_sad,
            Facts::Measured { analysis, .. } => {
                // Residual: how far is the input from its reference's
                // reconstruction at the zero vector? The analysis' kept total.
                let sum = analysis.residual().zero_sad_total()?;
                Some((sum as f64 / (blocks(analysis) * BLOCK_SAMPLES)) as f32)
            }
        }
    }

    /// [`ComplexityValues::mc_sad`].
    #[must_use]
    #[inline(never)]
    pub fn mc_sad(&self) -> Option<f32> {
        match self.0 {
            Facts::Values(v) => v.mc_sad,
            Facts::Measured { analysis, .. } => {
                let zero = self.zero_motion_sad()?;
                // Residual: how well does the motion search predict the input
                // (each 8x8 block's best full-pel SAD)? The search's kept total.
                let sum = analysis.residual().mc_sad_total()?;
                // The search reads the even rows and doubles them
                // (`GridRows::Even`), so its SADs already estimate all 64
                // samples (an unsearched superblock reports its zero-vector
                // SAD, also doubled even rows). Dividing by the rows read
                // instead counted every sample twice: on a static clip mc_sad
                // came out ~1.9x zero_motion_sad.
                let mc = (sum as f64 / (blocks(analysis) * BLOCK_SAMPLES)) as f32;
                // Against the same reconstruction, the zero vector is always a
                // candidate, so the best match is never worse; only the
                // even-row estimate can put it a little over the exact
                // zero-vector SAD.
                Some(mc.min(zero))
            }
        }
    }

    /// [`ComplexityValues::mc_sad`] before its clamp at the zero-vector
    /// SAD: the motion search's kept total, one load. The clamp needs the
    /// exact zero-vector total, a pass over every cell on its first read
    /// (about 78k instructions a 720p picture, callgrind), which a reader
    /// that estimates the zero-vector SAD itself need not pay.
    #[must_use]
    pub fn unclamped_mc_sad(&self) -> Option<f32> {
        match self.0 {
            Facts::Values(v) => v.mc_sad,
            Facts::Measured { analysis, .. } => {
                // Residual: how well does the motion search predict the input
                // (each 8x8 block's best full-pel SAD)? The search's kept total.
                let sum = analysis.residual().mc_sad_total()?;
                Some((sum as f64 / (blocks(analysis) * BLOCK_SAMPLES)) as f32)
            }
        }
    }

    /// [`ComplexityValues::source_change_sad`].
    #[must_use]
    #[inline(never)]
    pub fn source_change_sad(&self) -> Option<f32> {
        match self.0 {
            Facts::Values(v) => v.source_change_sad,
            Facts::Measured { analysis, .. } => {
                // Scene: how much did the input change against its
                // reference's source? The analysis' kept integer total. Every
                // partial sum of the level SADs (each at most 16 * 255) is an
                // integer far below 2^53, so summing them as f64 was exact in
                // any order: the total converted is the same value.
                let sum = analysis.scene().change_total()? as f64;
                Some((sum / (blocks(analysis) * SCENE_SAD_SAMPLES)) as f32)
            }
        }
    }

    /// [`ComplexityValues::noise_sigma`].
    #[must_use]
    pub fn noise_sigma(&self) -> Option<f32> {
        match self.0 {
            Facts::Values(v) => v.noise_sigma,
            // Scene: how noisy is the camera (the running sensor-noise estimate)?
            Facts::Measured { analysis, .. } => analysis.scene().noise_sigma(),
        }
    }

    /// [`ComplexityValues::low_motion_share`].
    #[must_use]
    pub fn low_motion_share(&self) -> Option<f32> {
        match self.0 {
            Facts::Values(v) => v.low_motion_share,
            // Scene: how much of the picture is static?
            Facts::Measured { analysis, .. } => analysis.scene().static_share(),
        }
    }

    /// [`ComplexityValues::camera_motion`].
    #[must_use]
    pub fn camera_motion(&self) -> Option<f32> {
        match self.0 {
            Facts::Values(v) => v.camera_motion,
            Facts::Measured { motion, .. } => motion.map(|(camera, _)| camera),
        }
    }

    /// [`ComplexityValues::compensable_share`].
    #[must_use]
    pub fn compensable_share(&self) -> Option<f32> {
        match self.0 {
            Facts::Values(v) => v.compensable_share,
            Facts::Measured { motion, .. } => motion.and_then(|(_, share)| share),
        }
    }

    /// Every fact, read (the rate trace's record of the picture).
    #[must_use]
    pub fn values(&self) -> ComplexityValues {
        ComplexityValues {
            intra_variance: self.intra_variance(),
            zero_motion_sad: self.zero_motion_sad(),
            mc_sad: self.mc_sad(),
            source_change_sad: self.source_change_sad(),
            low_motion_share: self.low_motion_share(),
            camera_motion: self.camera_motion(),
            compensable_share: self.compensable_share(),
            noise_sigma: self.noise_sigma(),
        }
    }
}

/// The analysis' 8x8 blocks, at least 1 (the divisor of each mean).
fn blocks(analysis: &FrameAnalysis) -> f64 {
    analysis.pre().block_moments().len().max(1) as f64
}
