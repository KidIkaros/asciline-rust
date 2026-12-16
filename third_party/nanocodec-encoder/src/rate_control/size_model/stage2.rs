//! Stage 2 of the learned inter size model: a small
//! network forecasting what stage 1 and its online correction leave of a
//! picture's ln bits per pixel, from the previous coded pictures with the
//! same structural inputs and of the stream (export7's SPEC.md: held out by
//! family, median |ln error| 0.141 against stage 1's 0.156, off by more
//! than 4x 0.52 % against 0.63 %).
//!
//! It reads a previous picture only as the model coded it; with none, or
//! with an input outside the range of the rows it was fitted on, it adds
//! nothing.

use super::network::Network;
use super::train_range::{S2_TRAIN_MAX, S2_TRAIN_MIN};
use super::weights::{
    PREV_SLOPE, S2_B1 as B1, S2_B2 as B2, S2_HI as HI, S2_LO as LO, S2_MEAN as MEAN,
    S2_SCALE as SCALE, S2_W1 as W1, S2_W2 as W2,
};

const INPUTS: usize = LO.len();
const HIDDEN: usize = B1.len();
/// Input positions (export7's `S2_INPUTS` order).
const PREV_MOVED: usize = 0;
const PREV_RESIDUAL: usize = 1;
const LAST_RESIDUAL: usize = 2;
const LAST_MOVED: usize = 3;
const PREV_SKIP: usize = 4;
const D_BELOW4: usize = 5;
const D_MOTION: usize = 6;
const HAS_PREV: usize = 9;
const INTER_INDEX: usize = 10;
const LN_PIXELS: usize = 11;
/// The inputs that move with the candidate step.
const STEP_DEPENDENT: [usize; 3] = [PREV_MOVED, LAST_MOVED, D_BELOW4];
/// `inter_index` counts a stream's inter pictures up to this.
pub(super) const MAX_INTER_INDEX: u8 = 8;

/// A coded inter picture as stage 2 reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Coded {
    /// ln(first-coding bits / pixels).
    pub ln_bpp: f32,
    /// ln of its first coding's step.
    pub ln_step: f32,
    /// `ln_bpp` less stage 1 and the correction as forecast then.
    pub residual: f32,
    /// Its kept coding's skip share (`None` until kept).
    pub skip: Option<f32>,
    /// Its share of cells below a 16th of its step (stage 1's
    /// `below_step_4`).
    pub below4: f32,
    /// Its stage-1 inputs ln mc SAD, ln zero-motion SAD, ln source change.
    pub motion: [f32; 3],
}

/// The planned picture's context: the previous picture with its
/// structural inputs, the stream's last, its motion inputs and its index.
#[derive(Clone, Copy, Debug)]
pub(super) struct Context {
    pub previous: Option<Coded>,
    pub last: Option<Coded>,
    pub motion: [f32; 3],
    pub inter_index: u8,
    /// ln luma samples of the picture.
    pub ln_pixels: f32,
}

/// Stage 2's correction at ln step `ln_step`, where stage 1 with its
/// correction forecasts `forecast` and the picture's share of cells below
/// a 16th of the step is `below4`.
pub(super) fn correction(context: &Context, ln_step: f32, forecast: f32, below4: f32) -> f32 {
    let (Some(previous), Some(last)) = (context.previous, context.last) else {
        return 0.;
    };
    let Some(skip) = previous.skip else {
        return 0.;
    };
    let moved = |coded: Coded| coded.ln_bpp + PREV_SLOPE * (coded.ln_step - ln_step) - forecast;
    let mut x = [0_f32; INPUTS];
    x[PREV_MOVED] = moved(previous);
    x[PREV_RESIDUAL] = previous.residual;
    x[LAST_RESIDUAL] = last.residual;
    x[LAST_MOVED] = moved(last);
    x[PREV_SKIP] = skip;
    x[D_BELOW4] = below4 - previous.below4;
    for (k, (now, then)) in context.motion.iter().zip(previous.motion).enumerate() {
        x[D_MOTION + k] = now - then;
    }
    x[HAS_PREV] = 1.;
    x[INTER_INDEX] = f32::from(context.inter_index.min(MAX_INTER_INDEX));
    x[LN_PIXELS] = context.ln_pixels;
    let untrained = x.iter().enumerate().any(|(input, value)| {
        !STEP_DEPENDENT.contains(&input)
            && !(S2_TRAIN_MIN[input]..=S2_TRAIN_MAX[input]).contains(value)
    });
    if untrained {
        return 0.;
    }
    network(&x)
}

/// The fitted network.
const NETWORK: Network<INPUTS, HIDDEN> = Network {
    lo: LO,
    hi: HI,
    mean: MEAN,
    scale: SCALE,
    w1: W1,
    b1: B1,
    w2: W2,
    b2: B2,
};

/// The fitted network on raw inputs `x`.
fn network(x: &[f32; INPUTS]) -> f32 {
    NETWORK.eval(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The export's stage-2 test vectors (after the 31 stage-1 inputs and
    /// stage 1's output: 12 inputs, then the correction).
    #[test]
    fn network_matches_the_export_test_vectors() {
        const STAGE1: usize = 32;
        let mut checked = 0;
        for line in include_str!("test_vectors.txt")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let v: Vec<f32> = line
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            let x: [f32; INPUTS] = v[STAGE1..STAGE1 + INPUTS].try_into().unwrap();
            let expected = v[STAGE1 + INPUTS];
            let output = network(&x);
            assert!((output - expected).abs() < 1e-4, "{output} vs {expected}");
            checked += 1;
        }
        assert_eq!(checked, 200);
    }

    /// The input positions named here are the export's.
    #[test]
    fn input_positions_match_the_export() {
        use super::super::weights::S2_INPUTS;
        for (position, name) in [
            (PREV_MOVED, "prev_moved_vs_F"),
            (PREV_RESIDUAL, "prev_r"),
            (LAST_RESIDUAL, "last_r"),
            (LAST_MOVED, "any_moved_vs_F"),
            (PREV_SKIP, "prev_skip"),
            (D_BELOW4, "d_below4"),
            (D_MOTION, "d_ln_mc_sad"),
            (D_MOTION + 2, "d_ln_source_change"),
            (HAS_PREV, "has_prev"),
            (INTER_INDEX, "inter_index"),
            (LN_PIXELS, "ln_pixels"),
        ] {
            assert_eq!(S2_INPUTS[position], name);
        }
    }

    /// Without a previous picture, or its kept skip share, stage 2 adds
    /// nothing.
    #[test]
    fn a_missing_previous_picture_adds_nothing() {
        let coded = Coded {
            ln_bpp: -4.,
            ln_step: 3.,
            residual: 0.1,
            skip: Some(0.5),
            below4: 0.5,
            motion: [1., 1.5, 1.],
        };
        let mut context = Context {
            previous: None,
            last: Some(coded),
            motion: [1., 1.5, 1.],
            inter_index: 3,
            ln_pixels: 13.7,
        };
        assert_eq!(correction(&context, 3., -4., 0.5), 0.);
        context.previous = Some(Coded {
            skip: None,
            ..coded
        });
        assert_eq!(correction(&context, 3., -4., 0.5), 0.);
        context.previous = Some(coded);
        assert!(correction(&context, 3., -4., 0.5) != 0.);
    }
}
