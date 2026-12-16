//! The blocks the frame's kept coding coded: one engine record that the
//! terms reading a coded frame's decisions share (the reuse term,
//! `reuse.rs`: which cells changed and at what step; layer propagation,
//! `rate_control/block_terms/propagation.rs`: which cells carried their
//! reference, and along what vector).
//!
//! The engine appends a block per coded leaf, skip run member and static
//! skip; a node trial that is undone or replaced truncates and refills the
//! tail (`engine_trial.rs`), so at the frame's end the record is the kept
//! coding's alone.

use crate::rate_control::api::LeafSource;

/// A block the engine coded, in 32 bytes (`size_of` asserted below): the
/// record holds one per coded leaf (0.99 MiB per 1080p frame of 8x8 leaves
/// at this size, twice that at the 64 bytes `usize` fields took) and a
/// partition trial saves and restores its tail, so its size is its cost.
///
/// Bounds: picture coordinates are below 65536 in every codec (AV1 §5.5.1
/// and VP9 §6.2 code 16-bit frame sizes, the others less; `nc_common`'s
/// plane limit is `1 << 16` samples), so an origin fits `u16`; a block's
/// exclusive end can be 65536, so it is computed only after widening
/// ([`Self::end`]). Every leaf is a power of two on each side, so its extent
/// is held as two `u8` log2 dimensions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CodedBlock {
    /// Its top-left luma sample.
    x: u16,
    y: u16,
    /// Its luma width and height, log2.
    log2_width: u8,
    log2_height: u8,
    /// A copy of its reference at the zero vector.
    pub copy: bool,
    /// Its sample-domain quantizer step.
    pub step: f64,
    /// What it carried of its references, when it predicted from them.
    pub carried: Option<Carry>,
}

const _: () = assert!(std::mem::size_of::<CodedBlock>() == 32);

/// What a block carried of its references.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Carry {
    /// Its vector (codec units) into the reference `from` names first.
    pub mv: (i16, i16),
    /// Which references it predicted from.
    pub from: CarrySource,
    /// The share of its reference that survives into it, `0..=1`: 1 for a
    /// block coded without a residual (a skip, the static skip, a skip
    /// run), else `1 - min(residual, intra) / intra` from the planner's
    /// residual energy at the search vector against the block's own energy
    /// (MB-tree's `1 - inter / intra`).
    pub share: f32,
    /// What the kept coding left of its prediction, for the kept leaves a
    /// rate controller reads (`rate_control/api.rs` `KeptLeaves`): `share`
    /// is the survival only where this says it was measured.
    pub survival: Survival,
}

/// Whether a carried block's [`Carry::share`] is its survival.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Survival {
    /// The kept coding coded no residual: everything survives.
    NoResidual,
    /// A residual, and `share` measured from the planner's statistics.
    Measured,
    /// A residual, not measured (`share` holds 0): the measurement was off,
    /// or the planner's statistics were missing.
    Unmeasured,
}

/// A coded leaf's carry as the leaf path computes it: the share layer
/// propagation reads and whether it is the leaf's survival.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LeafShare {
    /// [`Carry::share`].
    pub share: f32,
    /// [`Carry::survival`].
    pub survival: Survival,
}

impl LeafShare {
    /// A leaf coded without a residual.
    pub const NO_RESIDUAL: Self = Self {
        share: 1.,
        survival: Survival::NoResidual,
    };
    /// A residual leaf whose survival was not measured.
    pub const UNMEASURED: Self = Self {
        share: 0.,
        survival: Survival::Unmeasured,
    };
}

impl CodedBlock {
    /// The block at luma sample `origin` of luma size `extent` (each side a
    /// power of two).
    pub fn new(
        origin: (usize, usize),
        extent: (usize, usize),
        (copy, step): (bool, f64),
        carried: Option<Carry>,
    ) -> Self {
        let coordinate = |v: usize| u16::try_from(v).expect("picture coordinates are below 65536");
        let log2 = |side: usize| {
            debug_assert!(side.is_power_of_two(), "leaf sides are powers of two");
            side.trailing_zeros() as u8
        };
        Self {
            x: coordinate(origin.0),
            y: coordinate(origin.1),
            log2_width: log2(extent.0),
            log2_height: log2(extent.1),
            copy,
            step,
            carried,
        }
    }

    /// Its top-left luma sample.
    pub fn origin(&self) -> (usize, usize) {
        (usize::from(self.x), usize::from(self.y))
    }

    /// Its luma width and height.
    pub fn extent(&self) -> (usize, usize) {
        (1 << self.log2_width, 1 << self.log2_height)
    }

    /// Its exclusive bottom-right luma sample (up to 65536: widened first).
    pub fn end(&self) -> (usize, usize) {
        let ((x, y), (width, height)) = (self.origin(), self.extent());
        (x + width, y + height)
    }
}

/// The references a block predicted from ([`Carry`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CarrySource {
    /// The primary reference.
    Primary,
    /// The secondary reference (the last high-quality frame).
    Secondary,
    /// The equal-weight average of the primary (at [`Carry::mv`]) and the
    /// secondary (at this vector): each carries half.
    Compound((i16, i16)),
    /// The equal-weight average of the primary at [`Carry::mv`] and at this
    /// second vector (`ReferenceChoice::PrimaryPair`): each vector carries
    /// half, as for a compound block.
    Pair((i16, i16)),
}

impl From<CarrySource> for LeafSource {
    /// The trait's name for the references a recorded block predicted from.
    fn from(source: CarrySource) -> Self {
        match source {
            CarrySource::Primary => Self::Primary,
            CarrySource::Secondary => Self::Secondary,
            CarrySource::Compound(secondary_vector) => Self::Compound { secondary_vector },
            CarrySource::Pair(second_vector) => Self::Pair { second_vector },
        }
    }
}
