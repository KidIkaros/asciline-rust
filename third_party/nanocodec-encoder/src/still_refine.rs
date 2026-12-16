//! How far a still picture's inter frames stand above the last key (the
//! quiet run-up's strength).
//!
//! [`KeyQuality`] measures the dip at a periodic key as it builds: a key can
//! take at most the strict buffer, so on a still scene the inter frames
//! refine for a whole key period past what the key reaches (AV1 Fast,
//! `pool_otw_homes_00004` 300 kbps: P frames 31 -> 37 dB over 10 s; the key
//! fills the buffer from empty and codes 31.1 dB).

/// Frames the inter frames' running PSNR-Y averages over: the pulse guard's
/// 8-frame median before a key, over a cadence cycle's base and its others.
const INTER_DB_FRAMES: f64 = 8.;
/// Inter frames before a scheduled key whose distortion the key's quality
/// match needs where nothing else measures it: two of the running mean's
/// time constants ([`INTER_DB_FRAMES`]), so the frames before them weigh
/// little in it.
pub(crate) const KEY_RUN_UP_FRAMES: u64 = 2 * INTER_DB_FRAMES as u64;
/// dB the last key may stand above the inter frames' running PSNR-Y before
/// the quiet run-up is off; it is whole from equal quality up. Measured
/// against a run-up off from equal quality (a 1 dB ramp from 0): that left
/// HEVC Default's crowd keys (`mot17_04`, keys every 2 s) unquieted where they
/// stood level with their P frames, worst-clip pulse +0.93 dB.
const QUIET_SPAN_DB: f64 = 2.;

/// The last key's PSNR-Y and the inter frames' running PSNR-Y since it.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct KeyQuality {
    key_db: Option<f64>,
    inter_db: Option<f64>,
}

impl KeyQuality {
    /// How far the quiet run-up to a key applies (`rate.prekey_quiet`),
    /// 0..=1: by how much the inter frames' running PSNR-Y stands above
    /// the last key's: whole from equal quality up, none once the key
    /// stands [`QUIET_SPAN_DB`] above; 1 before both are measured. Where the key stands above its inter frames (lowlight:
    /// noise the inter frames do not keep) a quiet run-up only lifts the
    /// key further (AV1 Fast, `bdd_night_new` 300 kbps: pulse +2.87 ->
    /// +4.05 dB); where the inter frames refined past it (still scenes) it
    /// leaves the key the buffer (f-c3 `otw_homes_00004` 300 kbps: key
    /// 25.0 -> 30.4 dB).
    pub fn quiet_strength(&self) -> f64 {
        match (self.key_db, self.inter_db) {
            (Some(key_db), Some(inter_db)) => {
                (1. + (inter_db - key_db) / QUIET_SPAN_DB).clamp(0., 1.)
            }
            _ => 1.,
        }
    }

    /// dB the inter frames' running PSNR-Y stands above the last key's
    /// (negative below), once both are measured.
    pub fn inter_gain_db(&self) -> Option<f64> {
        Some(self.inter_db? - self.key_db?)
    }

    /// A frame was coded at luma MSE `mse`.
    pub fn observe(&mut self, key: bool, mse: f64) {
        let db = psnr(mse);
        if key {
            self.key_db = Some(db);
            self.inter_db = None;
        } else {
            let running = self.inter_db.unwrap_or(db);
            self.inter_db = Some(running + (db - running) / INTER_DB_FRAMES);
        }
    }
}

/// PSNR of an 8-bit picture at luma MSE `mse`.
fn psnr(mse: f64) -> f64 {
    const PEAK_SQUARED: f64 = 255. * 255.;
    10. * (PEAK_SQUARED / mse.max(f64::EPSILON)).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_quiet_follows_how_far_the_inter_frames_stand_above_the_key() {
        let mut quality = KeyQuality::default();
        assert_eq!(quality.quiet_strength(), 1.);
        quality.observe(true, psnr_mse(30.));
        quality.observe(false, psnr_mse(29.));
        assert!((quality.quiet_strength() - 0.5).abs() < 1e-9);
        // A key above its inter frames: no quiet.
        quality.observe(true, psnr_mse(40.));
        quality.observe(false, psnr_mse(35.));
        assert_eq!(quality.quiet_strength(), 0.);
    }

    fn psnr_mse(db: f64) -> f64 {
        255. * 255. / 10f64.powf(db / 10.)
    }
}
