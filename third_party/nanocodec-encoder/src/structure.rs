//! The reference/GOP manager: which earlier frame each frame predicts from,
//! which reference slots it replaces, and its temporal layer.
//!
//! Structures (`docs/ARCHITECTURE.md` §6.1; SVT-AV1 real-time `--hierarchical-levels`,
//! `docs/reference/svt-av1-m12-rtc.md` §1 "Reference structure"):
//!
//! ```text
//! flat (1 layer)   T0 <- T0 <- T0 <- T0 ...           every frame refreshes slot 0
//! L1T2 (2 layers)  T0 <- T1   T0 <- T1 ...            period 2
//!                  pos 0: T0, refs slot 0 (previous T0), refreshes slot 0
//!                  pos 1: T1, refs slot 0, non-reference
//! L1T3 (3 layers)  period 4
//!                  pos 0: T0, refs slot 0 (previous T0), refreshes slot 0
//!                  pos 1: T2, refs slot 0, non-reference
//!                  pos 2: T1, refs slot 0, refreshes slot 1
//!                  pos 3: T2, refs slot 1, non-reference
//! ```
//!
//! An adaptive structure (`TemporalStructure::adaptive`) chooses flat,
//! L1T2 or (in a three-layer stream, under stricter limits) L1T3 per
//! mini-GOP from the camera and scene motion the analysis measures,
//! switching at T0 frames only. Every mini-GOP keeps the stream's
//! signalling: an L1T2 mini-GOP of a three-layer stream labels its leaf T2.
//!
//! Every frame references exactly one earlier frame, so coding order is
//! display order (no reorder delay). T0 frames reference only T0 frames,
//! and top-layer frames are never referenced, so a decoder can drop the top
//! layer (or keep T0 alone) and still decode what is left. A key frame
//! refreshes every slot and restarts the pattern at position 0.

use nc_analysis::link::{FrameLink, MAX_REFERENCE_SLOTS, ReferenceLink, SlotMask};

use crate::layer::LayerPosition;
use crate::params::LayerParams;

/// Most temporal layers supported.
pub const MAX_TEMPORAL_LAYERS: u8 = 3;

/// Everything the structure decides for one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameReferences {
    /// Temporal layer and mini-GOP position.
    pub position: LayerPosition,
    /// The slot inter prediction reads, and how many frames back it is.
    /// Key frames carry the reference their position would use, for
    /// the analysis only.
    pub reference: ReferenceLink,
    /// Slots this frame's reconstruction replaces (empty: non-reference).
    pub refresh: SlotMask,
    /// A second slot inter blocks may predict from, holding an older frame
    /// than `reference` (`second_reference.rs`); `None` in a
    /// single-reference stream.
    pub secondary: Option<ReferenceLink>,
    /// Where the frame's adapted entropy context comes from and goes, when
    /// that is not its primary reference (`context_chain.rs`): never a
    /// picture any frame predicts from.
    pub context: ContextLink,
}

/// A frame's entropy-context chain beside its pixel references
/// (`context_chain.rs`): the slot whose saved coding context the frame
/// starts from instead of its primary reference's, and the slot it saves
/// its own in. Neither slot is predicted from, so neither changes which
/// frames a layer drop removes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContextLink {
    /// The slot (and the frame it holds, by distance) whose context this
    /// frame loads; `None`: its primary reference's.
    pub load: Option<ReferenceLink>,
    /// The slot this frame saves its context in (with its picture, which
    /// nothing predicts from); `None`: only its `refresh` slots.
    pub save: Option<usize>,
}

impl ContextLink {
    /// The context follows the pixel references: load the primary's, save
    /// with `refresh`.
    pub const PRIMARY: ContextLink = ContextLink {
        load: None,
        save: None,
    };
}

impl FrameReferences {
    /// An inter frame of a flat chain: references the previous frame in
    /// slot 0 and replaces it.
    pub const FLAT: FrameReferences = FrameReferences {
        position: LayerPosition::FLAT,
        reference: FrameLink::PREVIOUS.reference,
        refresh: FrameLink::PREVIOUS.refresh,
        secondary: None,
        context: ContextLink::PRIMARY,
    };

    /// Whether no frame predicts from this frame's picture (the top temporal
    /// layer): the one definition every "disposable" test reads. A context
    /// chain's save slot ([`ContextLink::save`]) does not count: its
    /// picture is never a prediction source.
    #[must_use]
    pub fn is_disposable(&self) -> bool {
        self.refresh.is_empty()
    }

    /// The slots the coded frame replaces in the bitstream: its `refresh`
    /// slots and the slot its context chain saves in
    /// ([`ContextLink::save`]), whose picture nothing predicts from.
    #[must_use]
    pub fn coded_refresh(&self) -> SlotMask {
        match self.context.save {
            Some(slot) => SlotMask(self.refresh.0 | SlotMask::only(slot).0),
            None => self.refresh,
        }
    }

    /// The secondary reference's distance over the primary's, when the
    /// frame has one: motion measured against the primary is scaled by it
    /// to seed the secondary's search.
    #[must_use]
    pub fn secondary_ratio(&self) -> Option<f32> {
        let primary = self.reference.distance.max(1) as f32;
        self.secondary.map(|link| link.distance as f32 / primary)
    }

    /// The analysis link of this frame.
    #[must_use]
    pub fn link(&self) -> FrameLink {
        FrameLink {
            reference: self.reference,
            refresh: self.refresh,
        }
    }
}

/// One position of a mini-GOP pattern.
#[derive(Debug, Clone, Copy)]
struct PatternEntry {
    layer: u8,
    reference_slot: usize,
    refresh: SlotMask,
}

const fn entry(layer: u8, reference_slot: usize, refresh: SlotMask) -> PatternEntry {
    PatternEntry {
        layer,
        reference_slot,
        refresh,
    }
}

/// The patterns, indexed by `layers - 1`.
const PATTERNS: [&[PatternEntry]; MAX_TEMPORAL_LAYERS as usize] = [
    &[entry(0, 0, SlotMask::only(0))],
    &[entry(0, 0, SlotMask::only(0)), entry(1, 0, SlotMask::NONE)],
    &[
        entry(0, 0, SlotMask::only(0)),
        entry(2, 0, SlotMask::NONE),
        entry(1, 0, SlotMask::only(1)),
        entry(2, 1, SlotMask::NONE),
    ],
];

/// Entry `position` of the `pattern_layers`-layer pattern in a stream of
/// `stream_layers` layers, its top layer labelled as the stream's top layer.
fn pattern_entry(pattern_layers: u8, stream_layers: u8, position: usize) -> PatternEntry {
    let mut entry = PATTERNS[usize::from(pattern_layers - 1)][position];
    if pattern_layers > 1 && entry.layer + 1 == pattern_layers {
        entry.layer = stream_layers - 1;
    }
    entry
}

/// Reference slots a structure of `temporal_layers` layers keeps (codecs
/// size their reference buffers from it).
#[must_use]
pub fn reference_slots(temporal_layers: u8) -> usize {
    TemporalStructure::new(temporal_layers).slot_count()
}

/// Farthest back, in frames, any frame of a structure of `temporal_layers`
/// layers references: its period, the distance from one T0 frame to the
/// next (an adaptive structure switches patterns at T0 frames only, and a
/// restart refreshes every slot).
#[must_use]
pub fn longest_reference_distance(temporal_layers: u8) -> u64 {
    PATTERNS[usize::from(temporal_layers - 1)].len() as u64
}

/// `layers.adaptive`: whether a multi-layer stream's mini-GOP patterns are
/// chosen (by its rate controller) rather than fixed.
impl LayerParams {
    /// Whether the structure is chosen per mini-GOP.
    #[must_use]
    pub fn chooses(&self) -> bool {
        self.adaptive >= 0.5
    }
}

/// One frame's motion, as the structure's facts read it
/// ([`TemporalStructure::stretch_facts`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionSignal {
    /// Camera motion in luma samples per frame.
    pub camera_motion: f32,
    /// `MotionAnalysis::compensable_share` of a frame analysed against its
    /// immediate predecessor (`None` over longer distances, where it is not
    /// comparable).
    pub compensable: Option<f32>,
    /// Fraction of the frame's blocks that are still (`None` where the
    /// frame's still map is unknown).
    pub still_fraction: Option<f32>,
    /// Whether the input repeats the previous input frame, when detected.
    pub repeat: Option<bool>,
    /// Static-block fraction of a frame analysed against its immediate
    /// predecessor (`None` over longer distances, where fewer blocks pass
    /// as static).
    pub static_fraction: Option<f32>,
}

impl MotionSignal {
    /// A held input coded as a repeat frame (`hold.rs` "Repeat frames"),
    /// which is not analysed: what it is, a repeat with every block static
    /// and no camera motion, where its analysis read the same. It keeps its
    /// structure place, so the structure's facts see it as the still frame
    /// it is.
    pub const REPEAT_FRAME: Self = Self {
        camera_motion: 0.,
        compensable: None,
        still_fraction: None,
        repeat: Some(true),
        static_fraction: Some(1.),
    };
}

/// A running average of one signal ([`TREND_WEIGHT`]), started by its first value: each
/// signal starts on its own, since a frame may carry only some of them.
#[derive(Debug, Clone, Copy, Default)]
struct Average(Option<f32>);

impl Average {
    fn add(&mut self, value: f32) {
        self.0 = Some(
            self.0
                .map_or(value, |old| old + TREND_WEIGHT * (value - old)),
        );
    }

    /// The average, `None` before any value.
    fn known(self) -> Option<f32> {
        self.0
    }
}

/// Running averages of the motion signal.
#[derive(Debug, Clone, Copy, Default)]
struct MotionTrend {
    camera_motion: Average,
    compensable: Average,
    still_fraction: Average,
    repeat_share: Average,
    static_fraction: Average,
    /// `None` until two distance-1 frames two apart have been seen.
    camera_jitter: Option<f32>,
    /// Camera motion of the last two distance-1 frames, newest first.
    adjacent_camera: [Option<f32>; 2],
}

/// Weight of the newest frame in the motion trend. A slow average (about a
/// 10-frame time constant) separates scene classes better than the
/// per-frame values: the global-motion fit of noisy still scenes jumps to
/// 3 px/frame on single frames (`static_meva_hospital`).
const TREND_WEIGHT: f32 = 0.1;

/// The reference/GOP manager for one stream.
#[derive(Debug, Clone)]
pub struct TemporalStructure {
    /// Layers of the stream (its signalling and layer ids).
    layers: u8,
    /// Layers of the current mini-GOP's pattern (`layers` unless adaptive).
    pattern_layers: u8,
    /// Position of the next frame in the current mini-GOP.
    position: usize,
    /// Whether each mini-GOP's pattern is chosen (by the stream's rate
    /// controller, [`Self::choose_next_pattern`]); otherwise `layers`
    /// throughout.
    adaptive: bool,
    /// An adaptive structure held flat from its next mini-GOP on (a feature
    /// that needs every frame to reference the previous one, intra refresh).
    hold_flat: bool,
    trend: MotionTrend,
    /// The inheritance loss last reported (`observe_inheritance`).
    inheritance_loss: Option<f32>,
    /// Index of the frame each slot holds (valid once a key frame has been
    /// coded, which refreshes all of them).
    slot_frame: [u64; MAX_REFERENCE_SLOTS],
    /// The pattern of the next mini-GOP, chosen at its first frame by the
    /// rate controller ([`Self::choose_next_pattern`]); `None`: the
    /// configured one ([`Self::configured_pattern`]).
    chosen_pattern: Option<u8>,
}

impl TemporalStructure {
    /// A structure with `layers` temporal layers (1..=[`MAX_TEMPORAL_LAYERS`]).
    ///
    /// # Panics
    ///
    /// If `layers` is out of range (the configuration is validated first).
    #[must_use]
    pub fn new(layers: u8) -> Self {
        assert!((1..=MAX_TEMPORAL_LAYERS).contains(&layers));
        Self {
            layers,
            pattern_layers: layers,
            position: 0,
            adaptive: false,
            hold_flat: false,
            trend: MotionTrend::default(),
            inheritance_loss: None,
            slot_frame: [0; MAX_REFERENCE_SLOTS],
            chosen_pattern: None,
        }
    }

    /// A stream signalled with `layers` layers whose mini-GOPs are flat,
    /// L1T2 or fully layered as its rate controller chooses
    /// (`RateControl::plan_structure`). Switching happens only at T0 frames,
    /// which always reference the previous T0, so every codec's signalling
    /// stays the `layers`-layer one.
    #[must_use]
    pub fn adaptive(layers: u8) -> Self {
        Self {
            adaptive: true,
            pattern_layers: 1,
            ..Self::new(layers)
        }
    }

    /// Reference slots this structure uses (the encoder keeps one
    /// reconstruction per slot).
    #[must_use]
    pub fn slot_count(&self) -> usize {
        PATTERNS[usize::from(self.layers - 1)]
            .iter()
            .flat_map(|e| (0..MAX_REFERENCE_SLOTS).filter(move |&s| e.refresh.contains(s)))
            .max()
            .map_or(1, |s| s + 1)
    }

    /// Whether mini-GOPs are chosen adaptively ([`TemporalStructure::adaptive`]).
    #[must_use]
    pub fn is_adaptive(&self) -> bool {
        self.adaptive
    }

    /// Hold an adaptive structure flat from its next mini-GOP on, or release
    /// it; the mini-GOP in progress finishes as chosen. No effect on a fixed
    /// structure.
    pub fn set_hold_flat(&mut self, hold: bool) {
        self.hold_flat = hold;
    }

    /// Whether the analysis detects repeated inputs (`MotionSignal::repeat`):
    /// for a chosen structure's facts (`StretchFacts::repeat_share`).
    #[must_use]
    pub fn reads_repeats(&self) -> bool {
        self.adaptive
    }

    /// The stream's inheritance loss so far (`Inheritance::loss`), a fact of
    /// a chosen structure.
    pub fn observe_inheritance(&mut self, loss: Option<f32>) {
        self.inheritance_loss = loss;
    }

    /// Feed the motion of the frame just analysed (adaptive structures).
    pub fn observe(&mut self, signal: MotionSignal) {
        let trend = &mut self.trend;
        trend.camera_motion.add(signal.camera_motion);
        if let Some(fraction) = signal.still_fraction {
            trend.still_fraction.add(fraction);
        }
        if let Some(share) = signal.compensable {
            trend.compensable.add(share);
            // Only distance-1 frames carry a compensable share.
            if let Some(older) = trend.adjacent_camera[1] {
                let jitter = (signal.camera_motion - older).abs();
                trend.camera_jitter = Some(
                    trend
                        .camera_jitter
                        .map_or(jitter, |old| old + TREND_WEIGHT * (jitter - old)),
                );
            }
            trend.adjacent_camera = [Some(signal.camera_motion), trend.adjacent_camera[0]];
        }
        if let Some(fraction) = signal.static_fraction {
            trend.static_fraction.add(fraction);
        }
        if let Some(repeat) = signal.repeat {
            trend.repeat_share.add(if repeat { 1.0 } else { 0.0 });
        }
    }

    /// Whether frame `index`'s structure is decided at it: it starts a
    /// mini-GOP (a `restart` always does).
    #[must_use]
    pub fn at_mini_gop_start(&self, restart: bool) -> bool {
        restart || self.position == 0
    }

    /// The patterns (in layers) a mini-GOP starting now may take: the
    /// stream's own for a fixed structure, flat while held flat, else any
    /// up to the stream's layers (an adaptive structure keeps its
    /// signalling whichever it codes).
    #[must_use]
    pub fn legal_patterns(&self) -> std::ops::RangeInclusive<u8> {
        match (self.adaptive, self.hold_flat) {
            (false, _) => self.layers..=self.layers,
            (true, true) => 1..=1,
            (true, false) => 1..=self.layers,
        }
    }

    /// Layers of the mini-GOP last committed (`next`).
    #[must_use]
    pub fn current_pattern(&self) -> u8 {
        self.pattern_layers
    }

    /// Layers of the stream (its signalling and temporal ids).
    #[must_use]
    pub fn stream_layers(&self) -> u8 {
        self.layers
    }

    /// The pattern the next mini-GOP takes: `pattern` layers (one of
    /// [`Self::legal_patterns`]) for the next mini-GOP only, or the
    /// configured one (`None`). Set before its first frame's
    /// [`Self::peek`], so that its plan and its commit agree.
    pub fn choose_next_pattern(&mut self, pattern: Option<u8>) {
        debug_assert!(pattern.is_none_or(|p| self.legal_patterns().contains(&p)));
        self.chosen_pattern = pattern;
    }

    /// The stretch so far, as plain facts for the rate controller that
    /// chooses the structure (`RateControl::plan_structure`).
    #[must_use]
    pub fn stretch_facts(&self) -> crate::rate_control::api::StretchFacts {
        let trend = &self.trend;
        crate::rate_control::api::StretchFacts {
            camera_motion: trend.camera_motion.known(),
            compensable_share: trend.compensable.known(),
            static_share: trend.static_fraction.known(),
            still_share: trend.still_fraction.known(),
            repeat_share: trend.repeat_share.known(),
            camera_jitter: trend.camera_jitter,
            inheritance_loss: self.inheritance_loss,
        }
    }

    /// The pattern of the next mini-GOP: the one chosen for it, else the
    /// configured one.
    fn choose_pattern(&self) -> u8 {
        self.chosen_pattern
            .unwrap_or_else(|| self.configured_pattern())
    }

    /// The pattern a mini-GOP takes where nothing chooses it, a stream
    /// without rate control: flat (with its cadence) for a chosen structure,
    /// a fixed structure's own layers (an explicit temporal layer count).
    /// Without a rate controller there is no budget, forecast or kept-bit
    /// history for a choice to read, and fixed L1T3 measured worse than flat.
    #[must_use]
    pub fn configured_pattern(&self) -> u8 {
        *self.legal_patterns().start()
    }

    /// The pattern a stream under rate control codes where its controller
    /// leaves the choice to the encoder (not a decision point, or an answer
    /// outside the options): the current pattern while it stays legal, flat
    /// from a restart (the key's own section: a layered key section raised
    /// the start-up quantizer, docs/handoff/layer-decision-model.md "Closed
    /// loop"). A fixed structure's own pattern.
    #[must_use]
    pub fn continued_pattern(&self, restart: bool) -> u8 {
        let legal = self.legal_patterns();
        if !self.adaptive {
            self.layers
        } else if restart || !legal.contains(&self.pattern_layers) {
            *legal.start()
        } else {
            self.pattern_layers
        }
    }

    /// Entry `position` of the current pattern, with its top layer labelled
    /// as the stream's top layer (an L1T2 mini-GOP of a three-layer stream
    /// codes its leaf as T2, keeping every top-layer frame droppable).
    fn entry(&self, position: usize) -> PatternEntry {
        pattern_entry(self.pattern_layers, self.layers, position)
    }

    /// The pattern the next frame codes in: at a mini-GOP start the one
    /// chosen for it (staged by the rate controller), else the current one.
    fn next_pattern(&self) -> u8 {
        if self.position == 0 {
            self.choose_pattern()
        } else {
            self.pattern_layers
        }
    }

    fn period(&self) -> usize {
        PATTERNS[usize::from(self.next_pattern() - 1)].len()
    }

    /// Whether the next inter frame may be skipped without disturbing the
    /// structure: any frame of a flat mini-GOP (the chain simply continues
    /// from the last coded frame), or a top-layer frame of a layered one,
    /// which no frame references (skipping it is partial sub-stream
    /// extraction).
    #[must_use]
    pub fn next_is_droppable(&self) -> bool {
        self.droppable_at(self.position)
    }

    /// Frames after the next one that cannot be dropped before the next
    /// droppable one: 0 in a flat chain, the lower-layer frames between
    /// two top-layer frames otherwise.
    #[must_use]
    pub fn protected_after_next(&self) -> u32 {
        (1..self.period())
            .take_while(|&ahead| !self.droppable_at((self.position + ahead) % self.period()))
            .count() as u32
    }

    /// Whether the frame at `position` of the next frame's pattern is
    /// droppable: the staged pattern's at a mini-GOP start, so the drop
    /// controller and the coding agree across a switch.
    fn droppable_at(&self, position: usize) -> bool {
        let pattern = self.next_pattern();
        let entry = PATTERNS[usize::from(pattern - 1)][position % self.period()];
        pattern == 1 || entry.layer + 1 == pattern
    }

    /// Skip the next frame without coding it. A layered mini-GOP keeps the
    /// skipped top-layer frame's place and returns its layer; a flat one
    /// returns `None`, and its next frame takes the skipped frame's index.
    pub fn drop_next(&mut self) -> Option<u8> {
        if self.pattern_layers == 1 {
            return None;
        }
        let layer = self.entry(self.position).layer;
        self.advance();
        Some(layer)
    }

    fn advance(&mut self) {
        self.position += 1;
        if self.position == self.period() {
            self.position = 0;
        }
    }

    /// The references frame `index` (coding order) would have when it
    /// `restart`s the pattern (a key frame, or a long-term-reference
    /// recovery frame, `ltr.rs`) or continues it, without committing to
    /// either: the encoder may analyse a frame as inter and then code it as
    /// a key (scene cut). A restart refreshes every slot.
    #[must_use]
    pub fn peek(&self, index: u64, restart: bool) -> FrameReferences {
        let position = if restart { 0 } else { self.position };
        let pattern_layers = if position == 0 {
            self.choose_pattern()
        } else {
            self.pattern_layers
        };
        let entry = pattern_entry(pattern_layers, self.layers, position);
        let reference = ReferenceLink {
            slot: entry.reference_slot,
            distance: u32::try_from(index - self.slot_frame[entry.reference_slot])
                .unwrap_or(u32::MAX)
                .max(1),
        };
        FrameReferences {
            position: LayerPosition {
                layer: entry.layer,
                // A flat mini-GOP of an adaptive stream is coded as a flat
                // stream (QP cadence, rate model, decision base cadence);
                // only its signalling keeps the stream's layers. Reporting
                // the stream's layers made every such frame a T0 "base":
                // HEVC Fast on crowd, flat throughout, lost 4-8% J_real
                // against a flat stream (static-detect, 2026-11-09).
                layers: if pattern_layers == 1 { 1 } else { self.layers },
                position: position as u8,
                period: PATTERNS[usize::from(pattern_layers - 1)].len() as u8,
            },
            reference,
            refresh: if restart {
                SlotMask::ALL
            } else {
                entry.refresh
            },
            secondary: None,
            context: ContextLink::PRIMARY,
        }
    }

    /// The references of frame `index` (coding order), which restarts the
    /// pattern if `restart` ([`TemporalStructure::peek`]). Must be called
    /// once per coded frame, in order.
    pub fn next(&mut self, index: u64, restart: bool) -> FrameReferences {
        let references = self.peek(index, restart);
        if restart {
            self.position = 0;
        }
        if self.position == 0 {
            self.pattern_layers = self.choose_pattern();
            self.chosen_pattern = None;
        }
        for (slot, frame) in self.slot_frame.iter_mut().enumerate() {
            if references.refresh.contains(slot) {
                *frame = index;
            }
        }
        self.advance();
        references
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn only_top_layer_frames_are_droppable() {
        for (layers, droppable, protected) in [
            (1u8, [true; 4], [0u32; 4]),
            // A top-layer frame is followed by one lower-layer frame.
            (2, [false, true, false, true], [0, 1, 0, 1]),
            (3, [false, true, false, true], [0, 1, 0, 1]),
        ] {
            let mut s = TemporalStructure::new(layers);
            for frame in 0..4u64 {
                assert_eq!(
                    s.next_is_droppable(),
                    droppable[frame as usize],
                    "{layers} {frame}"
                );
                assert_eq!(s.protected_after_next(), protected[frame as usize]);
                s.next(frame, frame == 0);
            }
        }
    }

    fn run(layers: u8, keys: &[u64], frames: u64) -> Vec<FrameReferences> {
        let mut s = TemporalStructure::new(layers);
        (0..frames).map(|i| s.next(i, keys.contains(&i))).collect()
    }

    #[test]
    fn flat_references_the_previous_frame() {
        let refs = run(1, &[0], 5);
        assert!(refs[1..].iter().all(|r| r.link() == FrameLink::PREVIOUS));
        assert_eq!(TemporalStructure::new(1).slot_count(), 1);
    }

    #[test]
    fn three_layers_follow_the_dyadic_pattern() {
        let refs = run(3, &[0], 9);
        let layers: Vec<u8> = refs.iter().map(|r| r.position.layer).collect();
        assert_eq!(layers, [0, 2, 1, 2, 0, 2, 1, 2, 0]);
        let distances: Vec<u32> = refs[1..].iter().map(|r| r.reference.distance).collect();
        assert_eq!(distances, [1, 2, 1, 4, 1, 2, 1, 4]);
        assert_eq!(refs[3].reference.slot, 1);
        assert!(refs[1].refresh.is_empty() && refs[3].refresh.is_empty());
        assert!(refs[3].position.is_top_layer() && !refs[2].position.is_top_layer());
        assert_eq!(TemporalStructure::new(3).slot_count(), 2);
    }

    #[test]
    fn no_reference_reaches_past_the_longest_distance() {
        for layers in 1..=MAX_TEMPORAL_LAYERS {
            let longest = run(layers, &[0, 7], 20)[1..]
                .iter()
                .map(|r| u64::from(r.reference.distance))
                .max();
            assert_eq!(longest, Some(longest_reference_distance(layers)));
        }
    }

    #[test]
    fn base_layer_references_only_base_layer() {
        for layers in 1..=MAX_TEMPORAL_LAYERS {
            let refs = run(layers, &[0, 7], 20);
            let mut slot_layer = [0u8; MAX_REFERENCE_SLOTS];
            for r in &refs {
                if r.position.layer == 0 && r.refresh != SlotMask::ALL {
                    assert_eq!(slot_layer[r.reference.slot], 0);
                }
                assert!(
                    slot_layer[r.reference.slot] <= r.position.layer || r.refresh == SlotMask::ALL
                );
                for (slot, layer) in slot_layer.iter_mut().enumerate() {
                    if r.refresh.contains(slot) {
                        *layer = r.position.layer;
                    }
                }
            }
        }
    }

    #[test]
    fn patterns_match_the_shared_layer_cycle() {
        for layers in 1..=MAX_TEMPORAL_LAYERS {
            let refs = run(layers, &[0], 8);
            let cycle = refs[0].position.cycle();
            for r in &refs {
                assert_eq!(r.position, cycle[usize::from(r.position.position)]);
            }
        }
    }

    /// Codes `frames` frames of an adaptive three-layer stream (a key at 0),
    /// choosing `chosen(index)` at each mini-GOP start; each frame's layer.
    fn chosen_layers(
        frames: u64,
        chosen: impl Fn(u64) -> u8,
        hold: impl Fn(u64) -> bool,
    ) -> Vec<u8> {
        let mut s = TemporalStructure::adaptive(3);
        (0..frames)
            .map(|i| {
                s.set_hold_flat(hold(i));
                if s.at_mini_gop_start(i == 0) {
                    let legal = s.legal_patterns();
                    s.choose_next_pattern(Some(chosen(i).clamp(*legal.start(), *legal.end())));
                }
                let r = s.next(i, i == 0);
                assert!(r.reference.distance >= 1);
                r.position.layer
            })
            .collect()
    }

    #[test]
    fn a_chosen_structure_switches_only_at_t0() {
        // L1T3 asked from frame 1 on, flat from frame 10: a layered
        // mini-GOP finishes before the next pattern starts.
        let layers = chosen_layers(16, |i| if (1..10).contains(&i) { 3 } else { 1 }, |_| false);
        assert_eq!(layers[..9], [0, 0, 2, 1, 2, 0, 2, 1, 2]);
        assert_eq!(layers[9..13], [0, 2, 1, 2]);
        assert!(layers[13..].iter().all(|&l| l == 0));
    }

    #[test]
    fn a_held_structure_turns_flat_after_its_mini_gop() {
        // Held from the middle of the second mini-GOP (frames 5-8).
        let layers = chosen_layers(16, |i| if i == 0 { 1 } else { 3 }, |i| i >= 6);
        assert_eq!(layers[..9], [0, 0, 2, 1, 2, 0, 2, 1, 2]);
        assert!(layers[9..].iter().all(|&l| l == 0));
    }

    #[test]
    fn without_a_choice_an_adaptive_stream_codes_flat_and_a_fixed_one_its_layers() {
        let mut adaptive = TemporalStructure::adaptive(3);
        let mut fixed = TemporalStructure::new(3);
        let flat: Vec<u8> = (0..8)
            .map(|i| adaptive.next(i, i == 0).position.layer)
            .collect();
        let layered: Vec<u8> = (0..8)
            .map(|i| fixed.next(i, i == 0).position.layer)
            .collect();
        assert!(flat.iter().all(|&l| l == 0));
        assert_eq!(layered, [0, 2, 1, 2, 0, 2, 1, 2]);
    }

    #[test]
    fn key_frames_restart_the_pattern() {
        let refs = run(2, &[0, 3], 6);
        let positions: Vec<u8> = refs.iter().map(|r| r.position.position).collect();
        assert_eq!(positions, [0, 1, 0, 0, 1, 0]);
        assert_eq!(refs[3].refresh, SlotMask::ALL);
        assert_eq!(refs[5].reference.distance, 2);
    }

    #[test]
    fn a_signal_missing_from_the_first_frame_starts_at_its_first_value() {
        // A held first frame (distance 2): no compensable share.
        let far = MotionSignal {
            camera_motion: 0.0,
            compensable: None,
            still_fraction: Some(0.5),
            repeat: None,
            static_fraction: None,
        };
        let near = MotionSignal {
            compensable: Some(0.8),
            static_fraction: Some(0.6),
            ..far
        };
        let mut s = TemporalStructure::new(1);
        s.observe(far);
        s.observe(near);
        assert_eq!(s.trend.compensable.known(), Some(0.8));
        assert_eq!(s.trend.static_fraction.known(), Some(0.6));
    }
}
