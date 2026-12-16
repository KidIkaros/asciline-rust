//! The reuse term composed into the default controller's block map
//! (`rate_control/block_terms/reuse.rs`): planned on the pictures of the
//! reuse chain (keys and base-layer pictures) from the interface's facts,
//! with the prekey hold of still cells (`still_plan.rs`), and fed the kept
//! coding's leaves, its cells' facts lent again and the errors of the cells
//! it reads, measured as it reads them (`KeptStats::cell_errors`). It keeps
//! the order and inputs the encoder's own block planning used
//! (`Encoder::plan_blocks`, its frame end), so that it codes what selector 0
//! coded before the old rate-control path was deleted (2026-12-08).
//!
//! Where the interface's facts and the encoder's differ by design:
//! - a key lists no leaves (`KeptLeaves`): the encoder records none on
//!   keys;
//! - a picture of the chain without an analysis (a repeat, a picture
//!   below the analysis' size) is not planned and is observed on the grid
//!   of the last analysed picture (the picture's size).

use crate::rate_control::api::{FrameKind, FrameParams, KeptErrors, KeptStats, PictureCells};
use crate::rate_control::block_terms::reuse::{
    BlockRecord, CellErrors, CodedFrame, ReuseFrame, ReuseRefine, SceneChange,
};
use crate::still_plan::StillPlan;

/// The reuse term of the port, its prekey hold, and the picture it
/// planned, observed when it is kept.
#[derive(Debug, Clone)]
pub(crate) struct DefaultReuse {
    term: ReuseRefine,
    still: StillPlan,
    /// The planned picture's facts; `None` when it was not planned.
    planned: Option<Planned>,
    /// The last picture of the reuse chain kept: the picture the next one
    /// in the chain measures its reuse against.
    last_kept: Option<u64>,
    /// The visible size of the last analysed picture planned.
    last_size: Option<(usize, usize)>,
}

/// A planned picture, until it is kept.
#[derive(Debug, Default, Clone)]
struct Planned {
    picture: u64,
    key: bool,
    width: usize,
    height: usize,
    /// Whether it was planned from its analysis (else observed without:
    /// a repeat, a picture below the analysis' size).
    analysed: bool,
}

/// What the controller decides for the reuse term's plan: its own key,
/// level and cadence facts the term reads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlanInputs {
    /// The inter level's sample step (`Encoder::reuse_sample_step`).
    pub sample_step: f64,
    /// QP units the picture is planned coarser than the level by its role
    /// (`Encoder::reuse_role_offset`).
    pub role_offset: f64,
    /// On a key: whether the controller's allowance bounds it.
    pub key_bound: bool,
    /// How far the quiet run-up before a key applies
    /// (`LevelEngine::prekey_quiet_strength`).
    pub prekey_strength: f64,
    /// Whether the picture is on a flat structure.
    pub flat: bool,
}

/// The cells' source changes (level SADs) as the interface lends them.
struct LentChanges<'a>(&'a PictureCells<'a>);

impl SceneChange for LentChanges<'_> {
    fn cells(&self) -> usize {
        self.0.grid.len()
    }

    fn change(&self, cell: usize) -> Option<u64> {
        self.0.cells.source_change_sad(cell).map(u64::from)
    }
}

/// The kept picture's errors as the term reads them: measured as read
/// (zeros where the reconstruction is not at hand, as in a test without a
/// picture).
struct Read<'a>(Option<KeptErrors<'a>>);

impl CellErrors for Read<'_> {
    fn measure(&mut self, row: usize, col: usize, out: &mut [u32]) {
        match self.0 {
            Some(errors) => errors.measure(row, col, out),
            None => out.fill(0),
        }
    }
}

impl DefaultReuse {
    /// The port's reuse term `term`, with the prekey hold `still`.
    pub(crate) fn new(term: ReuseRefine, still: StillPlan) -> Self {
        Self {
            term,
            still,
            planned: None,
            last_kept: None,
            last_size: None,
        }
    }

    /// Whether planning a key needs `PlanInputs::key_bound`.
    pub(crate) fn wants_key_bound(&self) -> bool {
        self.term.wants_key_bound()
    }

    /// Whether the term prices refinements against the inter level (then
    /// `PlanInputs::role_offset` matters).
    pub(crate) fn prices_at_level(&self) -> bool {
        self.term.prices_at_level()
    }

    /// Whether `frame` is on the reuse chain (a key or a base-layer
    /// picture).
    pub(crate) fn on_chain(frame: &FrameParams<'_>) -> bool {
        frame.kind == FrameKind::Key || frame.temporal == 0
    }

    /// Whether `frame` (on the chain) has the facts the term plans from.
    pub(crate) fn plans(frame: &FrameParams<'_>) -> bool {
        frame
            .blocks
            .is_some_and(|cells| cells.static_runs.is_some() && cells.still_runs.is_some())
    }

    /// A picture of the chain without an analysis (a repeat, a picture
    /// below the analysis' size): not planned, and observed measuring every
    /// cell of the last analysed picture's grid, the only grid at hand.
    pub(crate) fn unanalysed(&mut self, frame: &FrameParams<'_>) {
        let Some((width, height)) = self.last_size else {
            return;
        };
        self.planned = Some(Planned {
            picture: frame.ids.picture,
            key: frame.kind == FrameKind::Key,
            width,
            height,
            analysed: false,
        });
    }

    /// Plan picture `frame` (on which [`Self::plans`]) with `inputs`: the
    /// term's offsets, the picture's reference and the prekey hold.
    pub(crate) fn plan(&mut self, frame: &FrameParams<'_>, inputs: PlanInputs) {
        let Some(cells) = frame.blocks else {
            return;
        };
        let primary = frame.ids.primary;
        let key = frame.kind == FrameKind::Key;
        let still_runs = cells.still_runs.unwrap_or_default();
        let grid = cells.grid;
        let lent = LentChanges(&cells);
        let reuse_frame = ReuseFrame {
            still_runs,
            cols: grid.cols,
            scene: &lent,
            key,
            horizon: frame.frames_to_next_key.map(u64::from),
            sample_step: inputs.sample_step,
            role_offset: inputs.role_offset,
            key_bound: inputs.key_bound,
        };
        // The term's state is the picture before, or on a layered stream the
        // previous base picture (the last one it saw).
        let follows = primary.is_some_and(|primary| {
            frame.ids.picture.checked_sub(primary) == Some(1) || Some(primary) == self.last_kept
        });
        self.term.plan(&reuse_frame);
        self.term.set_reference(!key && follows);
        self.still.plan(
            &mut self.term,
            &reuse_frame,
            inputs.flat && follows,
            inputs.prekey_strength,
        );
        self.last_size = Some((grid.width, grid.height));
        self.planned = Some(Planned {
            picture: frame.ids.picture,
            key,
            width: grid.width,
            height: grid.height,
            analysed: true,
        });
    }

    /// The planned picture's offsets, QP units per cell; empty without any.
    pub(crate) fn offsets(&self) -> &[f64] {
        if self.planned.as_ref().is_some_and(|p| p.analysed) {
            self.term.offsets()
        } else {
            &[]
        }
    }

    /// Whether the planned picture holds its still cells: its level is
    /// planned, and its model learnt, without its block offsets.
    pub(crate) fn holds(&self) -> bool {
        self.planned.as_ref().is_some_and(|p| p.analysed) && self.still.without_offsets
    }

    /// Whether a picture is planned: the term reads its kept leaves.
    pub(crate) fn is_planned(&self) -> bool {
        self.planned.is_some()
    }

    /// The planned picture was kept at sample step `step` with `stats`: the
    /// term follows its coding (a picture not planned leaves it as it was).
    pub(crate) fn kept(&mut self, step: f64, stats: &KeptStats<'_>) {
        let Some(planned) = self.planned.take() else {
            return;
        };
        self.last_kept = Some(planned.picture);
        let mut errors = Read(stats.cell_errors);
        // The picture's facts, lent again with its feedback (not kept).
        let cells = stats.blocks.filter(|_| planned.analysed);
        let lent = cells.map(LentChanges);
        let coded = CodedFrame {
            key: planned.key,
            sample_step: step,
            scene: lent.as_ref().map(|lent| lent as &dyn SceneChange),
            runs: cells.map(|cells| {
                (
                    cells.static_runs.unwrap_or_default(),
                    cells.still_runs.unwrap_or_default(),
                )
            }),
        };
        // A key lists no leaves: the encoder records none there.
        let leaves = stats.prediction;
        let blocks = leaves.iter().flat_map(|leaves| {
            leaves.codings().map(|leaf| BlockRecord {
                origin: leaf.origin,
                end: leaf.end,
                copy: leaf.zero_vector_copy,
                step: leaf.step,
            })
        });
        self.term
            .observe(&mut errors, (planned.width, planned.height), coded, blocks);
    }

    /// The planned picture's non-zero offsets' cells, ascending.
    pub(crate) fn offset_cells(&self, out: &mut Vec<usize>) {
        out.clear();
        out.extend_from_slice(self.term.offset_cells());
        out.sort_unstable();
    }
}
