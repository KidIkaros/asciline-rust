//! Training ranges (min, max over the fitting rows: pictures6 + gaps + half the coverage capture's streams,
//! 2,940,091 inter first codings) of the refit's stage-2 inputs (S2_INPUTS order, ln_pixels last,
//! computed with the final stage 1 + EMA), read by stage 2's gate (`stage2.rs`), and of the key model's
//! inputs, read by its margin (`learned.rs`). Stage 1's ranges are not written: no code reads them.

pub const S2_TRAIN_MIN: [f32; 12] = [
    -6.6612280e+00,
    -5.7219799e+00,
    -5.7219799e+00,
    -6.6612280e+00,
    0.0000000e+00,
    -1.0000000e+00,
    -2.3652691e+00,
    -3.2902404e+00,
    -6.2547054e+00,
    0.0000000e+00,
    0.0000000e+00,
    9.0109133e+00,
];
pub const S2_TRAIN_MAX: [f32; 12] = [
    7.6196194e+00,
    5.4927717e+00,
    5.4927717e+00,
    8.1101020e+00,
    1.0000000e+00,
    1.0000000e+00,
    2.3852949e+00,
    3.2805324e+00,
    6.2547054e+00,
    1.0000000e+00,
    8.0000000e+00,
    1.4544797e+01,
];
/// The key model's inputs (KEY_INPUTS order, 8,208 stream-start keys + 20,928 coverage keys;
/// `~/nanocodec-data/scratch/rc-guards/keyexport_mlp.py`).
pub const KEY_TRAIN_MIN: [f32; 9] = [
    6.8511501e-01,
    7.3035493e-01,
    9.0109133e+00,
    0.0000000e+00,
    0.0000000e+00,
    0.0000000e+00,
    0.0000000e+00,
    0.0000000e+00,
    0.0000000e+00,
];
pub const KEY_TRAIN_MAX: [f32; 9] = [
    5.0998664e+00,
    3.5083134e+00,
    1.4544797e+01,
    1.0000000e+00,
    1.0000000e+00,
    1.0000000e+00,
    1.0000000e+00,
    1.0000000e+00,
    1.0000000e+00,
];
