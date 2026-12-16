//! Decision replay for overflow re-codes (`rate.recode_replay`): a frame
//! coded again at a coarser quantizer keeps the partitions, modes, vectors
//! and references of its previous coding, and redoes only what depends on
//! the quantizer (block quantizer offsets, transform, quantization,
//! reconstruction, the loop filters and entropy coding, all in the
//! backend's `encode_block` and frame end).
//!
//! Why: a re-code is otherwise a whole further coding of the frame, its
//! motion search, mode decision and RD partition search included. On a
//! static clip's first-key refinement frame the RD search codes every
//! candidate (VP9 `static_chirla` 1056 kbit/s: frame 2 coded three times,
//! 186 ms against 6 ms for a normal frame; `encode_block` is 81 % of the
//! instructions, most of it in candidates the search throws away).
//!
//! What it records: the backend calls that make up the frame's committed
//! coding, in order, per superblock ([`Step`]): partition and shape syntax,
//! H.264's sub-block vectors, and each leaf's [`BlockDecision`] as coded.
//! Trials the search undoes are undone here too (`rd_split.rs`'s engine
//! marks), so the log holds the kept coding only. A leaf the engine did
//! not decide by mode (a static skip, a repeat skip) is decided again
//! ([`Step::Decide`]); a superblock the
//! previous coding never reached (an early stop) is coded in full.
//!
//! The replay is decision-identical, not a new decision: a re-code at the
//! same plan reproduces the stream exactly (`debug.replay_identity`, the
//! recode identity test).

use nc_common::Picture;

use super::{Encoder, FrameInputs, FramePictures};
use crate::backend::{BlockDecision, CodecBackend, PredictionMode, ReferenceChoice};
use crate::coded_blocks::{LeafShare, Survival};
use crate::decision::leaf_area;
use crate::mv::Mv;
use crate::partition::Block;
use crate::shape::PartitionShape;

/// Which coding of a frame [`Encoder::code_picture`] makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Coding {
    /// The frame's first coding (or the only one, for spatial layers).
    First,
    /// A re-code that decides everything again.
    FullRecode,
    /// A re-code that replays the last coding's decisions.
    ReplayedRecode,
}

/// A block of the log, in 6 bytes where [`Block`] takes 24: the log is
/// written for every leaf of every coding that may be re-coded, so its size
/// is its cost (H.264 medium, nothing re-coded: +0.45 % instructions and
/// +0.6 % CPU with full-size blocks). Picture coordinates are below 65536 in
/// every codec (AV1 §5.5.1 and VP9 §6.2 code 16-bit frame sizes, the others
/// less).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Node {
    x: u16,
    y: u16,
    log2_width: u8,
    log2_height: u8,
}

impl Node {
    pub(super) fn of(block: Block) -> Self {
        let coordinate = |v: usize| u16::try_from(v).expect("picture coordinates are below 65536");
        Self {
            x: coordinate(block.x),
            y: coordinate(block.y),
            log2_width: block.log2_width,
            log2_height: block.log2_height,
        }
    }

    fn block(self) -> Block {
        Block {
            x: usize::from(self.x),
            y: usize::from(self.y),
            log2_width: self.log2_width,
            log2_height: self.log2_height,
        }
    }
}

/// One backend call of a committed coding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Step<C> {
    /// [`crate::CodecBackend::write_partition`].
    Partition { node: Node, split: bool },
    /// [`crate::CodecBackend::write_shape`].
    Shape { node: Node, shape: PartitionShape },
    /// [`crate::CodecBackend::sub_block_motion`], its vectors at
    /// `vectors` in the log's vector store.
    SubBlocks { node: Node, vectors: (u32, u32) },
    /// A leaf coded as this decision (its `qp_offset` is recomputed at the
    /// re-code's quantizer), with the backend's own choices for it
    /// ([`CodecBackend::coded_leaf_choices`]).
    Leaf {
        node: Node,
        decision: BlockDecision,
        choices: Option<C>,
        /// The share of its reference the leaf carried (layer propagation's
        /// carry, [`crate::coded_blocks::Carry::share`]): the planner's
        /// statistics it is measured from are not there on a replay.
        share: LeafShare,
    },
    /// A leaf decided again by the normal leaf path.
    Decide { node: Node },
}

/// The steps of one coding, per superblock.
#[derive(Debug)]
pub(crate) struct CodingLog<C> {
    steps: Vec<Step<C>>,
    vectors: Vec<Mv>,
    /// Per superblock (raster index): its steps, once it was coded.
    superblocks: Vec<Option<(u32, u32)>>,
}

impl<C> Default for CodingLog<C> {
    fn default() -> Self {
        Self {
            steps: Vec::new(),
            vectors: Vec::new(),
            superblocks: Vec::new(),
        }
    }
}

impl<C: Copy> CodingLog<C> {
    /// Empty, for a coding of `superblocks` superblocks.
    fn reset(&mut self, superblocks: usize) {
        self.steps.clear();
        self.vectors.clear();
        self.superblocks.clear();
        self.superblocks.resize(superblocks, None);
    }

    /// Superblock `index`'s steps, if this coding coded it.
    pub fn superblock(&self, index: usize) -> Option<&[Step<C>]> {
        let (start, end) = (*self.superblocks.get(index)?)?;
        Some(&self.steps[start as usize..end as usize])
    }

    /// The vectors a [`Step::SubBlocks`] names.
    pub fn vectors(&self, (start, end): (u32, u32)) -> &[Mv] {
        &self.vectors[start as usize..end as usize]
    }
}

/// A superblock's steps in the coding that recorded them.
pub(crate) type Replayed<'a, C> = (&'a [Step<C>], &'a CodingLog<C>);

/// Where a node trial began, in the log (`rd_split.rs`'s engine mark).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LogMark {
    steps: usize,
    vectors: usize,
}

/// The steps after a mark, kept with a node's best candidate.
#[derive(Debug)]
pub(crate) struct LogKept<C> {
    steps: Vec<Step<C>>,
    vectors: Vec<Mv>,
    /// Where the kept vectors started: their steps' indices are rebased.
    base: u32,
}

impl<C> Default for LogKept<C> {
    fn default() -> Self {
        Self {
            steps: Vec::new(),
            vectors: Vec::new(),
            base: 0,
        }
    }
}

/// The log being recorded and the previous coding's, replayed from.
#[derive(Debug)]
pub(crate) struct DecisionReplay<C> {
    current: CodingLog<C>,
    previous: CodingLog<C>,
    /// Whether this coding records its steps.
    recording: bool,
    /// The open superblock and where its steps began.
    open: Option<(usize, u32)>,
}

impl<C> Default for DecisionReplay<C> {
    fn default() -> Self {
        Self {
            current: CodingLog::default(),
            previous: CodingLog::default(),
            recording: false,
            open: None,
        }
    }
}

impl<C: Copy> DecisionReplay<C> {
    /// Start a coding of `superblocks` superblocks: `record` its steps, and
    /// `replay` the last coding's (else forget it: a new frame, or a full
    /// re-code).
    pub fn begin_coding(&mut self, (record, replay): (bool, bool), superblocks: usize) {
        if replay {
            std::mem::swap(&mut self.current, &mut self.previous);
        } else {
            self.previous.reset(0);
        }
        self.current.reset(if record { superblocks } else { 0 });
        self.recording = record;
        self.open = None;
    }

    /// Whether this coding records its steps.
    pub fn recording(&self) -> bool {
        self.recording
    }

    /// Take the log this coding replays from (empty unless it replays).
    pub fn take_previous(&mut self) -> CodingLog<C> {
        std::mem::take(&mut self.previous)
    }

    /// Superblock `index` starts.
    pub fn begin_superblock(&mut self, index: usize) {
        if self.recording {
            self.open = Some((index, self.current.steps.len() as u32));
        }
    }

    /// The open superblock is coded.
    pub fn end_superblock(&mut self) {
        let Some((index, start)) = self.open else {
            return;
        };
        let log = &mut self.current;
        log.superblocks[index] = Some((start, log.steps.len() as u32));
    }

    pub fn push(&mut self, step: Step<C>) {
        if self.recording {
            self.current.steps.push(step);
        }
    }

    /// Record a [`Step::SubBlocks`].
    pub fn push_sub_blocks(&mut self, node: Node, vectors: &[Mv]) {
        if !self.recording {
            return;
        }
        let start = self.current.vectors.len() as u32;
        self.current.vectors.extend_from_slice(vectors);
        let end = self.current.vectors.len() as u32;
        self.current.steps.push(Step::SubBlocks {
            node,
            vectors: (start, end),
        });
    }

    pub fn mark(&self) -> LogMark {
        LogMark {
            steps: self.current.steps.len(),
            vectors: self.current.vectors.len(),
        }
    }

    /// Copy the steps after `mark` into `kept`.
    pub fn keep(&self, mark: LogMark, kept: &mut LogKept<C>) {
        kept.steps.clear();
        kept.vectors.clear();
        if !self.recording {
            return;
        }
        kept.steps
            .extend_from_slice(&self.current.steps[mark.steps..]);
        kept.vectors
            .extend_from_slice(&self.current.vectors[mark.vectors..]);
        kept.base = mark.vectors as u32;
    }

    /// Put back the steps `kept` after `mark`.
    pub fn restore(&mut self, mark: LogMark, kept: &LogKept<C>) {
        if !self.recording {
            return;
        }
        self.undo(mark);
        let base = self.current.vectors.len() as u32;
        self.current.vectors.extend_from_slice(&kept.vectors);
        self.current
            .steps
            .extend(kept.steps.iter().map(|&step| match step {
                Step::SubBlocks {
                    node,
                    vectors: (start, end),
                } => Step::SubBlocks {
                    node,
                    vectors: (start - kept.base + base, end - kept.base + base),
                },
                step => step,
            }));
    }

    /// Drop the steps after `mark`.
    pub fn undo(&mut self, mark: LogMark) {
        if !self.recording {
            return;
        }
        self.current.steps.truncate(mark.steps);
        self.current.vectors.truncate(mark.vectors);
    }
}

impl<B: CodecBackend> Encoder<B> {
    /// Whether this frame's codings record their decisions: re-codes may
    /// replay them (`rate.recode_replay` with rate control, or the replay
    /// identity test), and nothing else draws or watches the leaves
    /// (random decisions, a partition transplant, spatial layers). The
    /// label dump records and replays as any encode does, or its stream
    /// would not be the preset's: a replayed re-code labels its superblocks
    /// and leaves as it codes them (`code_or_replay_superblock`).
    pub(super) fn records_decisions(&self, coding: Coding) -> bool {
        let free = B::RECODE
            && self.random.is_none()
            && self.transplant.is_none()
            && self.spatial.is_none();
        free && (self.replay_identity || (self.recode_replay && self.may_overflow(coding)))
    }

    /// Whether `coding` may be re-coded, as far as recording it is
    /// concerned: a re-code always (another may follow); a first coding
    /// whose re-code room is below `rate.recode_replay_record_room` times
    /// its predicted size (always while that is 0). What it skips: the log
    /// of frames far inside the buffer, which are never re-coded. Why safe:
    /// a frame that overflows anyway is re-coded in full. Measured (medium,
    /// 7 configurations x 16 points, 16800 frames): the 164 re-coded frames
    /// had room below 21.2 predicted sizes; at 32 half the frames record.
    fn may_overflow(&self, coding: Coding) -> bool {
        self.plugged_may_overflow(coding == Coding::First, self.replay_record_room)
    }

    /// Whether a re-code from quantizer `from` to `to` replays the coding at
    /// `from`: its quantizer step grows by at most
    /// `rate.recode_replay_max_octaves` (0: any). Past it a full re-code
    /// decides again: decisions made for a much finer quantizer keep small
    /// blocks and coded residuals the coarse one would merge or skip.
    pub(super) fn replay_spans(&self, from: u32, to: u32) -> bool {
        self.replay_max_octaves <= 0.
            || (self.sample_step(to) / self.sample_step(from)).log2() <= self.replay_max_octaves
    }

    /// Partition syntax of `node` ([`CodecBackend::write_partition`]),
    /// recorded.
    pub(super) fn partition_syntax(&mut self, node: Block, split: bool) {
        self.backend.write_partition(&node, split);
        self.replay.push(Step::Partition {
            node: Node::of(node),
            split,
        });
    }

    /// Shape syntax of `node` ([`CodecBackend::write_shape`]), recorded.
    pub(super) fn shape_syntax(&mut self, node: Block, shape: PartitionShape) {
        self.backend.write_shape(&node, shape);
        self.replay.push(Step::Shape {
            node: Node::of(node),
            shape,
        });
    }

    /// The sub-block vectors of `node` ([`CodecBackend::sub_block_motion`]),
    /// recorded.
    pub(super) fn sub_block_syntax(&mut self, node: Block, vectors: &[Mv]) {
        self.backend.sub_block_motion(&node, vectors);
        self.replay.push_sub_blocks(Node::of(node), vectors);
    }

    /// Record leaf `node`, just coded as `decision` (`inter`: on an inter
    /// frame). The backend's own choices are recorded on inter frames only.
    pub(super) fn record_coded_leaf(
        &mut self,
        node: Block,
        decision: BlockDecision,
        (inter, share): (bool, LeafShare),
    ) {
        if !self.replay.recording() {
            return;
        }
        let node = Node::of(node);
        self.replay.push(Step::Leaf {
            node,
            decision,
            choices: if inter {
                self.backend.coded_leaf_choices()
            } else {
                None
            },
            share,
        });
    }

    /// Code a superblock as `steps` of the previous coding `log` did.
    pub(super) fn replay_superblock(
        &mut self,
        (steps, log): Replayed<'_, B::LeafChoices>,
        pictures: FramePictures<'_>,
        inter: Option<&FrameInputs<'_>>,
    ) {
        let FramePictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        for &step in steps {
            let pictures = FramePictures {
                source,
                reference,
                secondary,
                recon: &mut *recon,
            };
            match step {
                Step::Partition { node, split } => self.partition_syntax(node.block(), split),
                Step::Shape { node, shape } => self.shape_syntax(node.block(), shape),
                Step::SubBlocks { node, vectors } => {
                    self.sub_block_syntax(node.block(), log.vectors(vectors));
                }
                Step::Leaf {
                    node,
                    decision,
                    choices,
                    share,
                } => self.replay_leaf(node.block(), (decision, choices, share), pictures, inter),
                Step::Decide { node } => self.code_leaf(node.block(), None, pictures, inter),
            }
        }
    }

    /// Code leaf `node` as `decision`, with the backend's own `choices`
    /// where it recorded them, at the block quantizer offset this coding
    /// gives it.
    fn replay_leaf(
        &mut self,
        node: Block,
        (decision, choices, share): (BlockDecision, Option<B::LeafChoices>, LeafShare),
        pictures: FramePictures<'_>,
        inter: Option<&FrameInputs<'_>>,
    ) {
        let FramePictures {
            source,
            reference,
            secondary,
            recon,
        } = pictures;
        let qp_offset = self.leaf_qp_offset(&node);
        self.note_leaf_offset(&node, qp_offset);
        let decision = BlockDecision {
            qp_offset,
            ..decision
        };
        // The label dump's record of the leaf: no decision ran, so no
        // search positions.
        let positions = self.decision_scratch.search_positions();
        let static_trial = inter.and_then(|frame| {
            self.open_static_trial(&node, frame, (source, reference, &mut *recon))
        });
        let selected: Option<&Picture> = inter.map(|_| match decision.reference {
            ReferenceChoice::Secondary => {
                secondary.expect("only frames with a secondary reference choose it")
            }
            _ => reference,
        });
        if let Some(choices) = choices {
            self.backend.replay_leaf_choices(choices);
        }
        match decision.reference {
            ReferenceChoice::Compound { .. } => self.backend.encode_compound_block(
                &node,
                &decision,
                source,
                reference,
                secondary.expect("only frames with a secondary reference choose compound"),
                recon,
            ),
            ReferenceChoice::PrimaryPair { .. } => self
                .backend
                .encode_compound_block(&node, &decision, source, reference, reference, recon),
            _ => self
                .backend
                .encode_block(&node, &decision, source, selected, recon),
        }
        if inter.is_some()
            && secondary.is_some()
            && let Some(second) = self.layer.second.as_mut().filter(|s| s.watches_usage())
        {
            let from_secondary = matches!(decision.mode, PredictionMode::Inter(_))
                && decision.reference.uses_secondary();
            second.observe_leaf(leaf_area::<B>(&node), from_secondary);
        }
        let coded = (&decision, qp_offset, positions);
        self.label_coded_leaf(&node, coded, inter, static_trial, (source, recon));
        let choices = self.backend.coded_leaf_choices();
        self.replay.push(Step::Leaf {
            node: Node::of(node),
            decision,
            choices,
            share,
        });
        let kept = replayed_survival(share, inter.is_some() && self.backend.last_cu_skipped());
        self.note_reused_leaf(&node, &decision, qp_offset, (inter.is_some(), kept));
    }
}

/// The carry of a replayed leaf: the recorded share, which layer
/// propagation reads as the first coding measured it, with the survival of
/// this coding. A coarser re-code can quantize a residual away (`skipped`):
/// the kept leaf then carries all of its prediction. A residual where the
/// first coding had none was never measured.
fn replayed_survival(recorded: LeafShare, skipped: bool) -> LeafShare {
    let survival = match (skipped, recorded.survival) {
        (true, _) => Survival::NoResidual,
        (false, Survival::NoResidual) => Survival::Unmeasured,
        (false, survival) => survival,
    };
    LeafShare {
        share: recorded.share,
        survival,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::PredictionMode;

    fn leaf(x: usize) -> Step<()> {
        Step::Leaf {
            node: Node::of(Block::square(x, 0, 3)),
            decision: BlockDecision::new(PredictionMode::IntraDc),
            choices: None,
            share: LeafShare::UNMEASURED,
        }
    }

    /// A re-code that quantizes a measured residual away keeps the
    /// recorded share (layer propagation reads it unchanged) and reports
    /// full survival; a residual where the first coding had none is not
    /// measured.
    #[test]
    fn a_replayed_leaf_reports_the_kept_codings_survival() {
        let measured = LeafShare {
            share: 0.25,
            survival: Survival::Measured,
        };
        let skipped = replayed_survival(measured, true);
        assert_eq!(
            (skipped.share, skipped.survival),
            (0.25, Survival::NoResidual)
        );
        assert_eq!(replayed_survival(measured, false), measured);
        let coded = replayed_survival(LeafShare::NO_RESIDUAL, false);
        assert_eq!(coded.survival, Survival::Unmeasured);
        assert_eq!(
            replayed_survival(LeafShare::UNMEASURED, false),
            LeafShare::UNMEASURED
        );
    }

    #[test]
    fn a_replayed_coding_reads_the_last_codings_superblocks() {
        let mut replay = DecisionReplay::<()>::default();
        replay.begin_coding((true, false), 4);
        replay.begin_superblock(0);
        replay.push(leaf(0));
        replay.end_superblock();
        replay.begin_superblock(1);
        replay.push(leaf(8));
        replay.push(leaf(16));
        replay.end_superblock();
        replay.begin_coding((true, true), 4);
        let previous = replay.take_previous();
        assert_eq!(previous.superblock(0), Some(&[leaf(0)][..]));
        assert_eq!(previous.superblock(1), Some(&[leaf(8), leaf(16)][..]));
        assert_eq!(previous.superblock(2), None);
    }

    #[test]
    fn a_full_recode_forgets_the_last_coding() {
        let mut replay = DecisionReplay::<()>::default();
        replay.begin_coding((true, false), 4);
        replay.begin_superblock(0);
        replay.push(leaf(0));
        replay.end_superblock();
        replay.begin_coding((true, false), 4);
        assert_eq!(replay.take_previous().superblock(0), None);
    }

    #[test]
    fn a_restored_candidate_keeps_its_sub_block_vectors() {
        let mut replay = DecisionReplay::<()>::default();
        replay.begin_coding((true, false), 4);
        replay.begin_superblock(0);
        let vectors = [Mv { x: 4, y: 0 }, Mv { x: 0, y: 4 }];
        let node = Node::of(Block::square(0, 0, 4));
        let mark = replay.mark();
        replay.push_sub_blocks(node, &vectors);
        let mut kept = LogKept::default();
        replay.keep(mark, &mut kept);
        replay.undo(mark);
        replay.push_sub_blocks(node, &[Mv::ZERO; 3]);
        replay.restore(mark, &kept);
        replay.end_superblock();
        replay.begin_coding((true, true), 4);
        let previous = replay.take_previous();
        let [Step::SubBlocks { vectors: at, .. }] = previous.superblock(0).unwrap() else {
            panic!("one sub-block step");
        };
        assert_eq!(*at, (0, 2));
        assert_eq!(previous.vectors(*at), &vectors);
    }
}
