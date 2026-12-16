//! A forced structure option for measurement (`rate.structure_force`,
//! `rate.structure_force_depth`): over a span of frames the default
//! controller answers `plan_structure` with one fixed pattern and plans its
//! pictures at one cadence depth, which codes the fixed-option arms and the
//! twin switch pairs a learned structure choice is labelled from
//! (docs/handoff/structure-model.md). Outside the span the pattern
//! `rate.structure_force_rest` names holds from [`REST_FROM`] on, else the
//! encoder chooses, as it does where a pattern is not offered; outside it
//! the configured allocation holds.
//!
//! Pattern and allocation take effect together, at the encoder's section
//! boundaries (`plan_structure`): a span's allocation holds from the
//! boundary that admits its pattern to the first boundary outside it, never
//! where its pattern was not offered or inside a mini-GOP the span ended in.
//! The forced cadence (`rate.structure_force_cadence`) sets the encoder's
//! cadence roles alone (which flat pictures are base places and how they
//! reference); the level engine's cadence quantizer offsets and cycle solve
//! keep the configured cadence, so a period-1 or period-8 arm measures the
//! roles, not a whole cadence allocation.

use crate::params::RateParams;
use crate::rate_control::api::{FlatCadence, StructureChoice, StructureOptions, TemporalPattern};

/// The first picture the rest pattern governs: the key's own four-picture
/// section keeps the encoder's choice (a layered key section raised rate
/// control's start-up quantizer and cost about 1 dB for about 100 frames,
/// docs/handoff/layer-decision-model.md "Closed loop").
const REST_FROM: u64 = 4;

/// The allocation `params` force over the span: depth, base cadence share
/// and leaf penalty, each `None` where not forced (depth 0, share and leaf
/// -1: a share or leaf of 0 is a forced value). The one reading of the
/// three controls, shared by the force and the encoder's check that refuses
/// them on a fixed layered structure (`check_structure_force`; review of
/// stack v3, finding 2: a forced share of 0 and a forced leaf passed that
/// check and coded the unforced stream).
pub(crate) fn forced_allocation(params: &RateParams) -> (Option<f64>, Option<f64>, Option<f64>) {
    let depth =
        (params.structure_force_depth > 0.).then(|| f64::from(params.structure_force_depth));
    let base_cadence = (params.structure_force_base_cadence >= 0.)
        .then(|| f64::from(params.structure_force_base_cadence));
    let leaf = (params.structure_force_leaf >= 0.).then(|| f64::from(params.structure_force_leaf));
    (depth, base_cadence, leaf)
}

/// The pattern and depth forced over frames `from..from + frames`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct StructureForce {
    /// `None`: the encoder's choice.
    pattern: Option<TemporalPattern>,
    /// The pattern outside the span (`None`: the encoder's choice).
    rest: Option<TemporalPattern>,
    /// `None`: the configured depth.
    depth: Option<f64>,
    /// The flat cadence chosen in the span (`None`: the encoder's).
    cadence: Option<FlatCadence>,
    /// The base layer's cadence share in the span (`None`: the configured).
    base_cadence: Option<f64>,
    /// The flat cadence's leaf penalty in the span (`None`: the configured).
    leaf: Option<f64>,
    from: u64,
    /// `None`: to the end of the stream.
    frames: Option<u64>,
    /// Whether the last boundary admitted the span's choice: its allocation
    /// is in force until the next boundary.
    applied: bool,
}

impl StructureForce {
    /// The force `params` set, if any.
    pub(super) fn of(params: &RateParams) -> Option<Self> {
        // Rounded: the parameters are small integer codes and frame counts.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let whole = |value: f32| value.round() as u64;
        let pattern_of = |code: f32| {
            u8::try_from(whole(code))
                .ok()
                .and_then(TemporalPattern::of_layers)
        };
        let pattern = pattern_of(params.structure_force);
        let (depth, base_cadence, leaf) = forced_allocation(params);
        let rest = pattern_of(params.structure_force_rest);
        if pattern.is_none()
            && depth.is_none()
            && rest.is_none()
            && base_cadence.is_none()
            && leaf.is_none()
        {
            return None;
        }
        let frames = whole(params.structure_force_frames);
        Some(Self {
            pattern,
            rest,
            depth,
            cadence: u32::try_from(whole(params.structure_force_cadence))
                .ok()
                .and_then(FlatCadence::of_period)
                .filter(|_| params.structure_force_cadence > 0.),
            base_cadence,
            leaf,
            from: whole(params.structure_force_from),
            frames: (frames > 0).then_some(frames),
            applied: false,
        })
    }

    fn in_span(&self, picture: u64) -> bool {
        picture >= self.from
            && self
                .frames
                .is_none_or(|frames| picture < self.from.saturating_add(frames))
    }

    /// The answer at the boundary `options` describes.
    pub(super) fn choose(&mut self, options: &StructureOptions<'_>) -> StructureChoice {
        let picture = options.picture;
        // A span forcing only an allocation applies it at any boundary in
        // the span; one forcing a pattern only where the pattern is offered.
        self.applied = self.in_span(picture)
            && self
                .pattern
                .is_none_or(|pattern| options.option(pattern).is_some());
        // A span forcing only a depth keeps the rest's pattern.
        let span = self.pattern.filter(|_| self.in_span(picture));
        let forced = span.or(self.rest.filter(|_| picture >= REST_FROM));
        match forced.and_then(|pattern| options.option(pattern)) {
            Some(option) => StructureChoice::Pattern {
                pattern: option.pattern,
                // A cadence only where one is offered (a refused answer
                // would leave the whole choice to the encoder).
                flat_cadence: self
                    .cadence
                    .filter(|c| span.is_some() && option.flat_cadences.contains(c)),
            },
            None => StructureChoice::EncoderChoice,
        }
    }

    /// The allocation the span forces until the next boundary (depth, base
    /// cadence share, leaf penalty; `None` in any: the configured one), or
    /// `None` where the last boundary did not admit the span's choice.
    pub(super) fn allocation(&self) -> Option<(Option<f64>, Option<f64>, Option<f64>)> {
        self.applied
            .then_some((self.depth, self.base_cadence, self.leaf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rate_control::api::{Restart, StretchFacts, StructureOption};

    const FLAT: StructureOption<'static> = StructureOption {
        pattern: TemporalPattern::Flat,
        layers: &[],
        flat_cadences: &FlatCadence::ALL,
    };
    const L1T3: StructureOption<'static> = StructureOption {
        pattern: TemporalPattern::ThreeLayer,
        layers: &[],
        flat_cadences: &[],
    };

    fn offer<'a>(picture: u64, options: &'a [StructureOption<'a>]) -> StructureOptions<'a> {
        StructureOptions {
            picture,
            cadence_distance: picture,
            options,
            current: TemporalPattern::Flat,
            encoder_pattern: TemporalPattern::Flat,
            encoder_cadence: None,
            stream_layers: 3,
            restart: Restart::Continue,
            frames_to_next_key: None,
            facts: StretchFacts::default(),
        }
    }

    /// L1T3 at depth 2 over pictures 8..14.
    const FORCE: StructureForce = StructureForce {
        pattern: Some(TemporalPattern::ThreeLayer),
        rest: None,
        depth: Some(2.),
        cadence: None,
        base_cadence: None,
        leaf: None,
        from: 8,
        frames: Some(6),
        applied: false,
    };

    #[test]
    fn a_span_allocates_only_where_a_boundary_admits_its_pattern() {
        let mut force = FORCE;
        assert_eq!(
            force.choose(&offer(8, &[FLAT])),
            StructureChoice::EncoderChoice
        );
        assert_eq!(force.allocation(), None);
        force.choose(&offer(12, &[FLAT, L1T3]));
        assert_eq!(force.allocation(), Some((Some(2.), None, None)));
    }

    #[test]
    fn a_span_ending_inside_a_mini_gop_allocates_until_its_next_boundary() {
        let mut force = FORCE;
        force.choose(&offer(12, &[FLAT, L1T3]));
        // Picture 14, past the span, is inside the mini-GOP begun at 12.
        assert_eq!(force.allocation(), Some((Some(2.), None, None)));
        force.choose(&offer(16, &[FLAT, L1T3]));
        assert_eq!(force.allocation(), None);
    }
}
