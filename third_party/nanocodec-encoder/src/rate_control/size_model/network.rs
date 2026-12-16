//! The learned size models' small network: inputs clamped to the fitted
//! range and standardised, one `ReLU` hidden layer, a linear output (the
//! exports' form, `~/nanocodec-data/scratch/rc-size-offline/export7.py`).
//! Stage 2 (`stage2.rs`) and the first-key model (`learned.rs`) evaluate
//! through it; stage 1 sums its step-independent inputs once per picture
//! and adds the step-dependent ones per candidate step
//! (`LearnedSizeModel::network`), so it reads the same weights its own way.

/// One fitted network of `N` inputs and `H` hidden units.
pub(super) struct Network<const N: usize, const H: usize> {
    pub lo: [f32; N],
    pub hi: [f32; N],
    pub mean: [f32; N],
    pub scale: [f32; N],
    pub w1: [[f32; N]; H],
    pub b1: [f32; H],
    pub w2: [f32; H],
    pub b2: f32,
}

impl<const N: usize, const H: usize> Network<N, H> {
    /// The network's output for raw inputs `x`.
    pub(super) fn eval(&self, x: &[f32; N]) -> f32 {
        let z: [f32; N] = std::array::from_fn(|i| {
            (x[i].clamp(self.lo[i], self.hi[i]) - self.mean[i]) / self.scale[i]
        });
        let mut output = self.b2;
        for ((&bias, weights), &w2) in self.b1.iter().zip(&self.w1).zip(&self.w2) {
            let sum: f32 = bias + weights.iter().zip(&z).map(|(w, z)| w * z).sum::<f32>();
            output += w2 * sum.max(0.);
        }
        output
    }
}
