//! Node trials for the backends that undo a coding by snapshot (HEVC and
//! VVC): the stack of open trials for the RD partition search
//! (`rd_split.rs`, `CodecBackend::begin_node_trial`), over the codec's own
//! snapshot of its coded state.
//!
//! Trials nest: a split's children open their own while the parent's stays
//! open, so the snapshots form a stack (buffers kept for reuse when a trial
//! ends). Each trial also keeps its best coding so far (a snapshot taken
//! after it), put back when a later candidate lost.
//!
//! The codec implements [`SnapshotTrials`]: what one snapshot holds and how
//! it is taken and put back. The stack's steps are the trait's provided
//! methods, which the codec's `CodecBackend` trial hooks call.
//!
//! Not on this stack: the codecs that adapt their entropy state symbol by
//! symbol keep more than a snapshot pair per trial. VP9 and AV2 exchange a
//! per-trial copy of the entropy state at the one undo they allow, and AV1
//! journals its CDF writes (`undo_journal.rs`) across the whole stack.

use nc_common::Picture;

use crate::Block;

/// One node trial: the state before it and its kept coding.
#[derive(Debug, Default)]
struct NodeTrial<S> {
    before: S,
    kept: S,
    /// The kept coding is still the one in place: the next undo first lets
    /// the codec set it aside ([`SnapshotTrials::set_kept_aside`]).
    kept_in_place: bool,
}

/// The open node trials, innermost last.
#[derive(Debug, Default)]
pub struct NodeTrials<S> {
    /// Trials; the first `open` are in use, the rest are spare buffers.
    trials: Vec<NodeTrial<S>>,
    open: usize,
}

impl<S: Default> NodeTrials<S> {
    /// Open a trial (a spare buffer where one is left) and return it.
    fn push(&mut self) -> &mut NodeTrial<S> {
        if self.open == self.trials.len() {
            self.trials.push(NodeTrial::default());
        }
        self.open += 1;
        let trial = &mut self.trials[self.open - 1];
        trial.kept_in_place = false;
        trial
    }

    /// The innermost open trial.
    fn innermost_trial(&mut self) -> &mut NodeTrial<S> {
        let innermost = self.open.checked_sub(1).expect("a node trial is open");
        &mut self.trials[innermost]
    }

    /// The snapshot the innermost open trial began from.
    ///
    /// # Panics
    ///
    /// If no trial is open.
    #[must_use]
    pub fn innermost(&self) -> &S {
        let innermost = self.open.checked_sub(1).expect("a node trial is open");
        &self.trials[innermost].before
    }
}

/// A backend whose trials note and put back its coded state by snapshot.
pub trait SnapshotTrials {
    /// The coded state over one block (its buffers reused trial to trial).
    type Snapshot: Default;

    /// The backend's stack of open node trials.
    fn node_trials(&mut self) -> &mut NodeTrials<Self::Snapshot>;

    /// Note the coded state of `block` (inside the picture) in `snapshot`.
    fn save_coded(&mut self, block: &Block, recon: &Picture, snapshot: &mut Self::Snapshot);

    /// Note only `block` and where its coding begins in `snapshot`: what a
    /// priced-only trial needs (`CodecBackend::begin_node_pricing`).
    fn mark_coded(&self, block: &Block, snapshot: &mut Self::Snapshot);

    /// Note the coded state of `before`'s block as coded since `before` was
    /// taken in `snapshot`, so that [`Self::restore_coded`] can put this
    /// coding back after others were tried.
    fn save_coded_after(
        &self,
        before: &Self::Snapshot,
        recon: &Picture,
        snapshot: &mut Self::Snapshot,
    );

    /// Put back the coded state `snapshot` noted.
    fn restore_coded(&mut self, recon: &mut Picture, snapshot: &mut Self::Snapshot);

    /// The coding `kept` noted is in place and about to be undone: a codec
    /// whose [`Self::save_coded_after`] left part of it in place (VVC moves
    /// its recorded syntax rather than copy it) moves that into `kept` now.
    fn set_kept_aside(&mut self, _kept: &mut Self::Snapshot) {}

    /// `CodecBackend::begin_node_trial`: note `node`'s coded state.
    fn open_node_trial(&mut self, node: &Block, recon: &Picture) {
        let mut trials = std::mem::take(self.node_trials());
        self.save_coded(node, recon, &mut trials.push().before);
        *self.node_trials() = trials;
    }

    /// `CodecBackend::begin_node_pricing`: note only the node and where its
    /// coding begins (a priced-only trial is never undone or kept).
    fn open_node_pricing(&mut self, node: &Block) {
        let mut trials = std::mem::take(self.node_trials());
        self.mark_coded(node, &mut trials.push().before);
        *self.node_trials() = trials;
    }

    /// `CodecBackend::undo_node_trial`: put the innermost trial's state
    /// back.
    fn undo_node(&mut self, recon: &mut Picture) {
        let mut trials = std::mem::take(self.node_trials());
        let trial = trials.innermost_trial();
        if std::mem::take(&mut trial.kept_in_place) {
            self.set_kept_aside(&mut trial.kept);
        }
        self.restore_coded(recon, &mut trial.before);
        *self.node_trials() = trials;
    }

    /// `CodecBackend::keep_node_candidate`: note the innermost trial's
    /// coding as its best.
    fn keep_node(&mut self, recon: &Picture) {
        let mut trials = std::mem::take(self.node_trials());
        let trial = trials.innermost_trial();
        self.save_coded_after(&trial.before, recon, &mut trial.kept);
        trial.kept_in_place = true;
        *self.node_trials() = trials;
    }

    /// `CodecBackend::restore_node_candidate`: put the innermost trial's
    /// kept coding back (over an undone trial, never over the kept coding
    /// itself).
    fn restore_kept_node(&mut self, recon: &mut Picture) {
        let mut trials = std::mem::take(self.node_trials());
        let trial = trials.innermost_trial();
        debug_assert!(!trial.kept_in_place);
        self.restore_coded(recon, &mut trial.kept);
        *self.node_trials() = trials;
    }

    /// `CodecBackend::end_node_trial`: close the innermost trial.
    fn close_node_trial(&mut self) {
        let trials = self.node_trials();
        trials.open = trials.open.checked_sub(1).expect("a node trial is open");
    }
}
