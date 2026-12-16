//! The upper layers' entropy-context chain (`layers.context_chain`).
//!
//! A codec whose inter frames start from the adapted entropy context of a
//! reference slot (AV1 `primary_ref_frame`, §5.9.2 and `load_cdfs`, §7.20
//! `reference frame update` saves it with the slot) loses, in a layered
//! stream, everything a top-layer picture adapted: nothing predicts from
//! the picture, so no slot keeps it, and each top-layer picture starts again
//! from its base-layer reference's context, adapted to finer, busier
//! pictures. In a flat chain each picture passes its context on. Measured
//! (AV1 medium, forced L1T2 with the base-layer cadence against flat, 6
//! clips x 2 rungs, encoder SSE): turning context adaptation off in both
//! arms closed 2.8 of the 10.3 points (docs: av1-medium-layers-20261209.md).
//!
//! The chain gives the top-layer pictures a context of their own: each one
//! saves its adapted context in a spare slot ([`ContextLink::save`]; the
//! codec stores the picture with it, which nothing predicts from) and the
//! next one loads it from there ([`ContextLink::load`]) instead of from its
//! base-layer reference. The base layer never reads the slot, so a decoder
//! of the base layer alone, or a forwarder dropping the top layer, sees the
//! stream it saw before. What changes is within the top layer: a lost
//! top-layer picture spoils the contexts of the ones after it in its chain.
//! So the chain restarts every [`ContextChain::period_sections`]
//! four-frame sections from the key (`chunk.rs`): the first top-layer
//! picture of a period loads its reference's context as before. A receiver
//! reporting loss shortens the period (a runtime control,
//! `Encoder::set_context_chain_period`); 0 is off. The period is counted
//! in sections, not pictures, so it means the same time span whatever the
//! layer pattern: one section is one L1T3 mini-GOP or two L1T2 ones.
//!
//! A codec says whether it can carry the chain
//! (`CodecBackend::CONTEXT_CHAIN`): H.264, HEVC and VVC reset their entropy
//! coding per slice; VP9 must code its base-layer pictures after a dropped
//! one error resilient, which resets every saved context.

use nc_analysis::link::ReferenceLink;

use crate::chunk::CHUNK_FRAMES;
use crate::structure::{ContextLink, FrameReferences};

/// The chain's state between frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ContextChain {
    /// The slot the top-layer pictures save their context in: no frame
    /// predicts from it.
    slot: usize,
    /// Sections (of [`CHUNK_FRAMES`] frames from the key) a chain lasts
    /// before it restarts from the base layer; 0: no chain.
    period_sections: u64,
    /// Farthest back, in frames, a frame may name a slot (the stream's
    /// reference reach, which sizes the codec's reference syntax).
    reach: u64,
    /// The last saved context: the frame, its section from the key and
    /// its coded size.
    saved: Option<Saved>,
    /// The first frame of the current chain (the top-layer picture that
    /// started it from its base-layer reference).
    start: Option<u64>,
}

/// The context the last top-layer picture saved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Saved {
    index: u64,
    section: u64,
    size: (usize, usize),
}

impl ContextChain {
    /// A chain kept in `slot`, restarting every `period_sections` sections
    /// (0: off), naming frames at most `reach` frames back.
    pub(crate) fn new(slot: usize, period_sections: u64, reach: u64) -> Self {
        Self {
            slot,
            period_sections,
            reach,
            saved: None,
            start: None,
        }
    }

    /// Sections a chain lasts (0: off).
    pub(crate) fn period_sections(&self) -> u64 {
        self.period_sections
    }

    /// Restart every `sections` sections from the next frame on (0: off).
    /// The chain restarts at once: the next top-layer picture loads its
    /// base-layer reference's context, so a caller that shortens the period
    /// because of loss does not wait for the old period's end.
    pub(crate) fn set_period_sections(&mut self, sections: u64) {
        self.period_sections = sections;
        self.saved = None;
    }

    /// The receiver is missing frame `index`: if the current chain may
    /// hold a context it saved (it is no older than the chain's first
    /// frame), the chain restarts, so the next top-layer picture loads its
    /// base-layer reference's context instead of one the receiver cannot
    /// rebuild. Base-layer losses are repaired as before (a key or the
    /// long-term reference), which restarts the chain anyway.
    pub(crate) fn report_loss(&mut self, index: u64) {
        if self.start.is_some_and(|start| index >= start) {
            self.saved = None;
            self.start = None;
        }
    }

    /// `references` of frame `index`, `since_key` frames after the last key
    /// and coded at `size`, with the chain: a top-layer picture (a layered
    /// frame nothing predicts from) saves its context in the chain's slot
    /// and, within the period of the last one saved, loads that one's.
    /// Key frames, frames others predict from, and every frame while the
    /// chain is off keep their primary reference's context.
    pub(crate) fn apply(
        &self,
        (index, since_key): (u64, u64),
        key: bool,
        size: (usize, usize),
        references: FrameReferences,
    ) -> FrameReferences {
        if self.period_sections == 0
            || key
            || references.position.is_flat()
            || !references.is_disposable()
        {
            return references;
        }
        let section = since_key / CHUNK_FRAMES;
        let period = |section: u64| section / self.period_sections;
        let load = self
            .saved
            .filter(|saved| {
                period(saved.section) == period(section)
                    && saved.size == size
                    && saved.index < index
                    && index - saved.index <= self.reach
            })
            .map(|saved| ReferenceLink {
                slot: self.slot,
                distance: u32::try_from(index - saved.index).unwrap_or(u32::MAX),
            });
        FrameReferences {
            context: ContextLink {
                load,
                save: Some(self.slot),
            },
            ..references
        }
    }

    /// Frame `index` (`since_key` frames after the key, at `size`) was
    /// coded with `references`; a key frame (or a restart, `restart`)
    /// begins a new chain.
    pub(crate) fn coded(
        &mut self,
        (index, since_key): (u64, u64),
        restart: bool,
        size: (usize, usize),
        references: &FrameReferences,
    ) {
        if restart {
            self.saved = None;
            self.start = None;
        }
        if references.context.save == Some(self.slot) {
            if references.context.load.is_none() {
                self.start = Some(index);
            }
            self.saved = Some(Saved {
                index,
                section: since_key / CHUNK_FRAMES,
                size,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use nc_analysis::link::SlotMask;

    use super::*;
    use crate::layer::LayerPosition;

    const SLOT: usize = 2;
    const SIZE: (usize, usize) = (64, 48);

    /// Frame `index` of a forced L1T2 pattern in a two-layer stream.
    fn l1t2(index: u64) -> FrameReferences {
        let top = index % 2 == 1;
        FrameReferences {
            position: LayerPosition {
                layer: u8::from(top),
                layers: 2,
                position: (index % 2) as u8,
                period: 2,
            },
            reference: ReferenceLink {
                slot: 0,
                distance: if top { 1 } else { 2 },
            },
            refresh: if top {
                SlotMask::NONE
            } else {
                SlotMask::only(0)
            },
            ..FrameReferences::FLAT
        }
    }

    /// The context link of frames 1..`frames` of an L1T2 stream (key at
    /// frame 0) under a chain of `period` sections.
    fn chain(period: u64, frames: u64) -> Vec<ContextLink> {
        let mut chain = ContextChain::new(SLOT, period, 64);
        (0..frames)
            .map(|index| {
                let key = index == 0;
                let refs = chain.apply((index, index), key, SIZE, l1t2(index));
                chain.coded((index, index), key, SIZE, &refs);
                refs.context
            })
            .collect()
    }

    #[test]
    fn off_keeps_every_frame_on_its_reference() {
        assert!(
            chain(0, 16)
                .iter()
                .all(|link| *link == ContextLink::PRIMARY)
        );
    }

    #[test]
    fn top_layer_pictures_chain_within_a_period_and_restart_at_its_start() {
        let links = chain(1, 12);
        for (index, link) in links.iter().enumerate() {
            if index % 2 == 0 {
                // Base layer and key: as before.
                assert_eq!(*link, ContextLink::PRIMARY, "frame {index}");
                continue;
            }
            assert_eq!(link.save, Some(SLOT), "frame {index}");
            // Frames 1, 3 are section 0; 5, 7 section 1; 9, 11 section 2:
            // the first top picture of each section starts from its T0.
            let first_of_section = index % 4 == 1;
            assert_eq!(link.load.is_none(), first_of_section, "frame {index}");
            if let Some(load) = link.load {
                assert_eq!((load.slot, load.distance), (SLOT, 2), "frame {index}");
            }
        }
    }

    #[test]
    fn a_longer_period_restarts_less_often() {
        let restarts = |period| {
            chain(period, 64)
                .iter()
                .filter(|link| link.save.is_some() && link.load.is_none())
                .count()
        };
        // 64 frames are 16 sections.
        assert_eq!(restarts(1), 16);
        assert_eq!(restarts(2), 8);
        assert_eq!(restarts(4), 4);
        assert_eq!(restarts(1024), 1);
    }

    #[test]
    fn a_key_or_a_size_change_restarts_the_chain() {
        let mut chain = ContextChain::new(SLOT, 1024, 64);
        for index in 0..4 {
            let refs = chain.apply((index, index), index == 0, SIZE, l1t2(index));
            chain.coded((index, index), index == 0, SIZE, &refs);
        }
        let other = (32, 32);
        assert!(
            chain
                .apply((5, 5), false, other, l1t2(5))
                .context
                .load
                .is_none()
        );
        assert!(
            chain
                .apply((5, 5), false, SIZE, l1t2(5))
                .context
                .load
                .is_some()
        );
        chain.coded((4, 0), true, SIZE, &l1t2(4));
        assert!(
            chain
                .apply((5, 1), false, SIZE, l1t2(5))
                .context
                .load
                .is_none()
        );
    }

    #[test]
    fn a_lost_chained_picture_restarts_the_chain_and_an_older_loss_does_not() {
        let mut chain = ContextChain::new(SLOT, 1024, 64);
        let step = |chain: &mut ContextChain, index: u64| {
            let refs = chain.apply((index, index), index == 0, SIZE, l1t2(index));
            chain.coded((index, index), index == 0, SIZE, &refs);
            refs.context
        };
        for index in 0..6 {
            step(&mut chain, index);
        }
        // A loss from before the chain's first picture (frame 1) changes
        // nothing; a lost chained picture restarts it.
        chain.report_loss(0);
        assert!(step(&mut chain, 6).load.is_none() && step(&mut chain, 7).load.is_some());
        chain.report_loss(5);
        assert!(step(&mut chain, 8).load.is_none() && step(&mut chain, 9).load.is_none());
        assert!(step(&mut chain, 11).load.is_some());
    }

    #[test]
    fn a_new_period_restarts_at_once() {
        let mut chain = ContextChain::new(SLOT, 1024, 64);
        for index in 0..4 {
            let refs = chain.apply((index, index), index == 0, SIZE, l1t2(index));
            chain.coded((index, index), index == 0, SIZE, &refs);
        }
        assert!(
            chain
                .apply((5, 5), false, SIZE, l1t2(5))
                .context
                .load
                .is_some()
        );
        chain.set_period_sections(1024);
        assert!(
            chain
                .apply((5, 5), false, SIZE, l1t2(5))
                .context
                .load
                .is_none()
        );
    }
}
