//! A node trial's coded outcome, as a backend reports it to the engine
//! (`CodecBackend::node_trial_summary`, `CodecBackend::node_trial_parts`):
//! the coded-coefficient summary and the cost's parts. Moved out of
//! `backend.rs`, whose trait reports them.

/// What the coding since the innermost node trial began coded
/// (`CodecBackend::node_trial_summary`): the transform blocks that carry
/// coefficients, over every plane. A cheap per-candidate effort and content
/// summary for a learned gate (`labels.rs`), read from the coded state, so an
/// undone candidate leaves nothing in the next one's.
///
/// `u16` holds every count of one node: the largest (a 128x128 superblock)
/// has 128 · 128 · 3/2 = 24 576 coefficients in 4:2:0, and at most that many
/// transform blocks; the counts saturate rather than wrap where a backend
/// carries them past a node.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeTrialSummary {
    /// Non-zero coefficient levels.
    pub nonzero_levels: u16,
    /// Transform blocks with at least one non-zero level (each plane's
    /// block counts once).
    pub coded_blocks: u16,
    /// log2 of the longer side of the largest coded luma transform block;
    /// 0 where no luma block is coded.
    pub max_luma_tx_log2: u8,
}

impl NodeTrialSummary {
    /// Note one coded transform block of `nonzero` levels (`luma_log2`: its
    /// longer side's log2 when it is a luma block).
    pub fn add_block(&mut self, luma_log2: Option<u8>, nonzero: usize) {
        if nonzero == 0 {
            return;
        }
        self.nonzero_levels = self
            .nonzero_levels
            .saturating_add(u16::try_from(nonzero).unwrap_or(u16::MAX));
        self.coded_blocks = self.coded_blocks.saturating_add(1);
        if let Some(log2) = luma_log2 {
            self.max_luma_tx_log2 = self.max_luma_tx_log2.max(log2);
        }
    }

    /// This summary followed by `later`'s coding.
    #[must_use]
    pub fn merged(self, later: Self) -> Self {
        Self {
            nonzero_levels: self.nonzero_levels.saturating_add(later.nonzero_levels),
            coded_blocks: self.coded_blocks.saturating_add(later.coded_blocks),
            max_luma_tx_log2: self.max_luma_tx_log2.max(later.max_luma_tx_log2),
        }
    }
}

/// The [`NodeTrialSummary`] of every open node trial, for a backend that
/// counts its coded blocks as it codes them (VP9, AV2): what the coding
/// since the innermost trial began coded, kept across the trial hooks.
///
/// Opening a trial sets the parent's count aside; an undo starts the
/// innermost again from nothing; a kept candidate's count is put back with
/// it; closing a trial adds what it kept to the parent's count. Blocks are
/// counted only while a trial is open (the engine reads a summary only
/// inside one), so coding outside trials pays one compare per block.
#[derive(Debug, Default)]
pub struct TrialSummaries {
    coded: NodeTrialSummary,
    /// Per open trial, innermost last: (its parent's count, its kept count).
    open: Vec<(NodeTrialSummary, NodeTrialSummary)>,
}

impl TrialSummaries {
    /// Note a coded transform block of `nonzero()` levels (`luma_log2`: its
    /// longer side's log2 when it is a luma block).
    pub fn note_block(&mut self, luma_log2: Option<u8>, nonzero: impl FnOnce() -> usize) {
        if self.recording() {
            self.coded.add_block(luma_log2, nonzero());
        }
    }

    /// Whether a trial is open, so coded blocks are counted: a backend
    /// asks before walking its blocks to note them.
    #[must_use]
    pub fn recording(&self) -> bool {
        !self.open.is_empty()
    }

    /// A trial (or pricing) opens.
    pub fn open(&mut self) {
        let parent = std::mem::take(&mut self.coded);
        self.open.push((parent, NodeTrialSummary::default()));
    }

    /// The innermost trial's coding was undone.
    pub fn undo(&mut self) {
        self.coded = NodeTrialSummary::default();
    }

    /// The innermost trial's coding is its best so far.
    pub fn keep(&mut self) {
        self.innermost().1 = self.coded;
    }

    /// The innermost trial's kept coding was put back.
    pub fn restore(&mut self) {
        self.coded = self.innermost().1;
    }

    /// The innermost trial closes, its coding staying in its parent's.
    pub fn close(&mut self) {
        let (parent, _) = self.open.pop().expect("a node trial is open");
        self.coded = parent.merged(self.coded);
    }

    /// What the coding since the innermost trial began coded.
    #[must_use]
    pub fn current(&self) -> NodeTrialSummary {
        self.coded
    }

    fn innermost(&mut self) -> &mut (NodeTrialSummary, NodeTrialSummary) {
        self.open.last_mut().expect("a node trial is open")
    }
}

/// A node trial's coded cost in its parts (`CodecBackend::node_trial_parts`):
/// `distortion + lambda · bits` is the cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeTrialParts {
    /// The codec's weighted squared error over the node, all planes.
    pub distortion: f32,
    /// The entropy-coded (or estimated) bits of the node's syntax.
    pub bits: f32,
    /// The λ the bits are priced at.
    pub lambda: f32,
}

impl NodeTrialParts {
    /// The cost these parts make, in the codec's own order of operations.
    #[must_use]
    pub fn cost(self) -> f32 {
        self.distortion + self.lambda * self.bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summaries_follow_the_trial_hooks() {
        let mut trials = TrialSummaries::default();
        trials.note_block(Some(4), || 9);
        assert_eq!(
            trials.current(),
            NodeTrialSummary::default(),
            "outside trials"
        );
        trials.open();
        trials.note_block(Some(4), || 3);
        trials.keep();
        trials.undo();
        assert_eq!(trials.current(), NodeTrialSummary::default());
        trials.open();
        trials.note_block(None, || 2);
        trials.close();
        assert_eq!(
            trials.current().nonzero_levels,
            2,
            "a closed child joins its parent"
        );
        trials.restore();
        assert_eq!(trials.current().nonzero_levels, 3);
        assert_eq!(trials.current().max_luma_tx_log2, 4);
        trials.close();
        assert_eq!(trials.current().coded_blocks, 1);
    }
}
