//! Skip runs: the static background's fast path. On an inter frame of a
//! codec whose superblock is its smallest block (H.264 macroblocks), a
//! superblock the static skip would code as a zero-vector skip is not walked
//! as a leaf: it only extends a run, written when the next superblock is not
//! such a skip or the row ends ([`CodecBackend::code_skip_run`]), with its
//! reconstruction copied from the reference one sample row of the whole run
//! at a time.
//!
//! Exact: a member is decided by the same static-skip test, offered under
//! the same conditions, as the leaf walk would decide it
//! (`static_skip.rs`, `inter_leaf.rs`), and gets the same syntax, the same
//! replay steps and the same reuse-term notes in the same order. Only the
//! work around the test goes: the leaf walk, the per-block coding call and
//! the per-block copy.
//!
//! On a frame nobody reads (`frame_reconstruction_unread`) a run's copy is
//! deferred, and then only the samples a later superblock's intra prediction
//! may read are copied, just before that superblock is coded (H.264 §8.3:
//! luma 16x16, 8x8 and 4x4 with their above-right samples, and chroma): the
//! right column of its left neighbour, the bottom row of the ones above and
//! above-right, the bottom-right corner of the one above-left. Nothing else
//! reads such a frame: it is not deblocked and its error is not measured.

use super::decision_replay::{Node, Step};
use super::static_skip::{RefinedOffer, SceneStatic};
use super::{Encoder, FrameInputs};
use crate::backend::CodecBackend;
use crate::coded_blocks::{Carry, CarrySource, CodedBlock, Survival};
use crate::decision::{is_static, leaf_extent, refined_static};
use crate::mv::Mv;
use crate::partition::Block;
use nc_common::{Picture, PlaneIndex, PlaneView, PlaneViewMut, Source};
use nc_dsp::Dsp;

/// The superblocks of a row still to be written as skips: `count` of them,
/// from `start` rightwards.
#[derive(Debug, Default)]
pub(super) struct SkipRun {
    start: Option<Block>,
    count: usize,
}

impl SkipRun {
    fn push(&mut self, sb: Block) {
        if self.count == 0 {
            self.start = Some(sb);
        }
        self.count += 1;
    }
}

/// Skip runs' state over one coding: on an unread frame, which superblocks'
/// reconstruction is still to be copied.
#[derive(Debug)]
pub(super) struct SkipRuns {
    /// Superblock columns of the frame.
    columns: usize,
    /// Per superblock, raster order: the edges of a run member whose copy
    /// was deferred that are still to be copied ([`Edge`] bits; unread
    /// frames only, empty otherwise).
    deferred: Vec<u8>,
}

/// The part of a deferred run member a neighbour's intra prediction reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Edge {
    /// Its right column: read by the superblock right of it.
    Right = 0b001,
    /// Its bottom row: read by the superblocks below and below-left of it.
    Bottom = 0b010,
    /// Its bottom-right sample: read by the superblock below-right of it.
    Corner = 0b100,
}

impl Edge {
    /// Every edge of a member nothing has copied yet.
    const ALL: u8 = Self::Right as u8 | Self::Bottom as u8 | Self::Corner as u8;

    /// The pending bits copying this edge settles: the corner lies in both
    /// lines.
    fn settles(self) -> u8 {
        self as u8 | Self::Corner as u8
    }
}

impl SkipRuns {
    /// The raster index of superblock `sb`.
    fn unit(&self, sb: &Block) -> usize {
        (sb.y >> sb.log2_size()) * self.columns + (sb.x >> sb.log2_size())
    }
}

impl<B: CodecBackend> Encoder<B> {
    /// The skip runs of the coding about to start, or `None` where they do
    /// not apply: a key frame, a backend without them, a superblock larger
    /// than one leaf, or a frame whose leaves a tool decides otherwise or
    /// walks one by one (intra refresh, a second reference, labels, random
    /// decisions, forced skips, spatial layers, repeat frames, a
    /// replayed or transplanted coding, a coding stopped halfway).
    pub(super) fn skip_runs(
        &self,
        inter: Option<&FrameInputs<'_>>,
        (sb_log2, columns, rows): (u8, usize, usize),
        (secondary, replays): (bool, bool),
    ) -> Option<SkipRuns> {
        let walked = self.window.is_some()
            || secondary
            || replays
            || self.random.is_some()
            || self.labels.is_some()
            || self.forced_skips.active()
            || self.spatial.is_some()
            || self.transplant.is_some()
            || self.repeating;
        // A superblock no larger than the smallest block is always one leaf.
        let leaf = sb_log2 == self.backend.min_block_log2();
        inter?;
        if walked || !leaf || !self.backend.codes_skip_runs() {
            return None;
        }
        let deferred = if self.frame_reconstruction_unread {
            vec![0; columns * rows]
        } else {
            Vec::new()
        };
        Some(SkipRuns { columns, deferred })
    }

    /// Whether superblock `sb`, which the refined offer did not take
    /// (`refined`: its classification, [`Self::refined_superblock`]), joins
    /// `run`: coded at the frame quantizer (a finer block may well code a
    /// residual, as in the leaf walk) and accepted by the skip test at a
    /// zero skip vector.
    pub(super) fn joins_skip_run(
        &mut self,
        sb: &Block,
        frame: &FrameInputs<'_>,
        (source, reference): (&Source<'_>, &Picture),
        run: &SkipRun,
        mut refined: Option<RefinedOffer>,
    ) -> bool {
        // A refined member that passed everything but its sample tests (a
        // luma cell that could hide a hot 4x4, chroma the stored cells did
        // not settle) finishes them first: the ordinary offer's gate (the
        // scene's flag) is not the refined join's, and lost it (Astra's
        // review, 2026-12-04).
        if let Some(RefinedOffer::NeedsSamples(_)) = refined {
            let pictures = Some((source, reference));
            match self.refined_skip(sb, frame, pictures, run.count, refined) {
                RefinedOffer::Accepted(skip) => {
                    self.note_noise_skip(sb, skip);
                    return true;
                }
                declined => refined = Some(declined),
            }
        }
        // The free level first: a superblock that is not offered the skip
        // needs no quantizer offset computed for the join.
        let static_block = frame.pre.is_some_and(|pre| is_static::<B>(pre, sb));
        if !self.may_offer_static(sb, static_block, false) || self.leaf_qp_offset(sb) < 0 {
            return false;
        }
        let offer = (&mut SceneStatic::known(static_block), run.count);
        let pictures = (source, reference, None);
        let Some(skip) = self.static_skip_test(sb, frame, pictures, offer, refined) else {
            return false;
        };
        debug_assert_eq!(skip.vector, Mv::ZERO, "a run member is a zero-vector skip");
        self.note_noise_skip(sb, skip);
        true
    }

    /// The refined decision of superblock `sb` (`decision::refined_static`),
    /// noted for its leaf, and where it is refined and may join `run`
    /// (`frame`: its inter inputs where the coding has skip runs), the run
    /// offer's classification ([`Self::refined_run_offer`]; `pictures`: the
    /// source and reference where the whole source is at hand, so its sample
    /// tests run in the same ask). Asked only where the coding reads the
    /// refined rule: out of the walk's line, so a coding on the scene rule
    /// runs main's walk.
    #[inline(never)]
    pub(super) fn refined_superblock(
        &mut self,
        sb: &Block,
        frame: Option<&FrameInputs<'_>>,
        pictures: Option<(&Source<'_>, &Picture)>,
        run: &SkipRun,
    ) -> Option<RefinedOffer> {
        let refined = refined_static::<B>(&self.static_evidence, &self.backend, sb, run.count > 0);
        self.early_static.note_refined(*sb, refined);
        let frame = frame.filter(|_| refined)?;
        Some(self.refined_run_offer(sb, frame, pictures, run))
    }

    /// Whether superblock `sb` joins `run` as a refined block
    /// (`decision.refined_skip`, `static_skip.rs` `refined_skip`), its
    /// sample tests run where `pictures` are at hand and otherwise left to
    /// [`Self::joins_skip_run`], which also asks a superblock this declines.
    /// Asked only where the coding reads the refined rule
    /// (`StaticEvidence::refined`, decided once a coding); the caller has
    /// found `sb` refined (`decision::refined_static`). The ask's
    /// classification, which [`Self::joins_skip_run`] reads.
    pub(super) fn refined_run_offer(
        &mut self,
        sb: &Block,
        frame: &FrameInputs<'_>,
        pictures: Option<(&Source<'_>, &Picture)>,
        run: &SkipRun,
    ) -> RefinedOffer {
        let offer = self.refined_skip(sb, frame, pictures, run.count, None);
        if let RefinedOffer::Accepted(skip) = offer {
            self.note_noise_skip(sb, skip);
        }
        offer
    }

    /// Superblock `sb` joins `run`, its partition and decision recorded for
    /// a replayed re-code as the leaf walk records a static skip's.
    pub(super) fn extend_skip_run(&mut self, run: &mut SkipRun, sb: Block, unit: usize) {
        let node = Node::of(sb);
        self.replay.begin_superblock(unit);
        self.replay.push(Step::Partition { node, split: false });
        self.replay.push(Step::Decide { node });
        self.replay.end_superblock();
        run.push(sb);
    }

    /// Write `run` (if any) and copy its reconstruction, or defer the copy
    /// on an unread frame.
    pub(super) fn flush_skip_run(
        &mut self,
        runs: &mut SkipRuns,
        run: &mut SkipRun,
        (reference, recon): (&Picture, &mut Picture),
    ) {
        let count = std::mem::take(&mut run.count);
        let Some(start) = run.start.take().filter(|_| count > 0) else {
            return;
        };
        self.backend.code_skip_run(&start, count);
        if runs.deferred.is_empty() {
            copy_run(&self.dsp, &start, count, reference, recon);
        } else {
            let first = runs.unit(&start);
            runs.deferred[first..first + count].fill(Edge::ALL);
        }
        // A run member is a zero-vector copy: it carries its reference.
        // Asked once for the run, not per member.
        if !self.leaf_recording.records_blocks() {
            return;
        }
        let step = self.sample_step(self.frame_quantizer);
        let extent = leaf_extent::<B>(&start);
        let carry = Carry {
            mv: (0, 0),
            from: CarrySource::Primary,
            share: 1.,
            survival: Survival::NoResidual,
        };
        self.layer.coded_blocks.extend((0..count).map(|i| {
            let origin = (start.x + i * extent.0, start.y);
            CodedBlock::new(origin, extent, (true, step), Some(carry))
        }));
    }

    /// Before superblock `sb` is walked: copy the edges of the deferred run
    /// members its intra prediction may read.
    pub(super) fn copy_deferred_neighbours(
        runs: &mut SkipRuns,
        sb: &Block,
        (reference, recon): (&Picture, &mut Picture),
    ) {
        if runs.deferred.is_empty() {
            return;
        }
        let log2 = sb.log2_size();
        let (col, row) = (sb.x >> log2, sb.y >> log2);
        let left = col.checked_sub(1);
        let above = row.checked_sub(1);
        let right = Some(col + 1).filter(|&c| c < runs.columns);
        // The pending edges first, so the planes' views are taken once per
        // superblock, not per edge, and not at all where nothing is pending
        // (a view per edge and plane was most of the copy's ~850
        // instructions; the copy was 6.5 % of a static H.264 veryfast
        // disposable frame, callgrind).
        let mut pending = [None; MAX_READ_EDGES];
        let neighbours = [
            (left, Some(row), Edge::Right),
            (left, above, Edge::Corner),
            (Some(col), above, Edge::Bottom),
            (right, above, Edge::Bottom),
        ];
        for (slot, (c, r, edge)) in pending.iter_mut().zip(neighbours) {
            let (Some(c), Some(r)) = (c, r) else {
                continue;
            };
            let unit = r * runs.columns + c;
            if runs.deferred[unit] & edge as u8 != 0 {
                runs.deferred[unit] &= !edge.settles();
                *slot = Some((Block::square(c << log2, r << log2, log2), edge));
            }
        }
        if pending.iter().all(Option::is_none) {
            return;
        }
        for plane in PlaneIndex::ALL {
            let from = reference.plane(plane).view();
            let mut to = recon.plane_mut(plane).view_mut();
            let shift = usize::from(plane != PlaneIndex::Y);
            for (member, edge) in pending.iter().flatten() {
                copy_edge(member, *edge, shift, &from, &mut to);
            }
        }
    }
}

/// The reconstruction of `count` zero-vector skips from `start` rightwards:
/// `reference`'s co-located samples copied into `recon`, one rectangle per
/// plane (4:2:0) through the DSP's block copy: a checked row slice and a
/// `memcpy` call per sample row cost ~40 instructions a row, most of the
/// copy (callgrind, H.264 veryfast, a crowd clip: 0.39 M instructions a
/// frame).
fn copy_run(dsp: &Dsp, start: &Block, count: usize, reference: &Picture, recon: &mut Picture) {
    for plane in PlaneIndex::ALL {
        let shift = usize::from(plane != PlaneIndex::Y);
        let side = start.size() >> shift;
        let (x, y) = (start.x >> shift, start.y >> shift);
        let from = reference
            .plane(plane)
            .region(x as isize, y as isize, side * count, side)
            .expect("the run is inside the reference");
        let mut to = recon
            .plane_mut(plane)
            .region_mut(x as isize, y as isize, side * count, side)
            .expect("the run is inside the reconstruction");
        dsp.copy_plane(&from, &mut to);
    }
}

/// The neighbours a superblock's intra prediction reads: left, above-left,
/// above and above-right.
const MAX_READ_EDGES: usize = 4;

/// Copy `edge` of `member` from the reference plane `from`'s co-located
/// samples into the reconstruction plane `to` (subsampled by `shift`,
/// 4:2:0): what a zero-vector skip's reconstruction holds there.
fn copy_edge(
    member: &Block,
    edge: Edge,
    shift: usize,
    from: &PlaneView<'_>,
    to: &mut PlaneViewMut<'_>,
) {
    let (x, y) = (member.x >> shift, member.y >> shift);
    let side = member.width() >> shift;
    let (last_x, last_y) = (x + side - 1, y + side - 1);
    match edge {
        Edge::Bottom => {
            to.row_mut(last_y)[x..=last_x].copy_from_slice(&from.row(last_y)[x..=last_x]);
        }
        // One walk down the column at each plane's stride, not a checked
        // row per sample.
        Edge::Right => {
            let (from_stride, to_stride) = (from.stride(), to.stride());
            let column = from.data()[y * from_stride + last_x..]
                .iter()
                .step_by(from_stride);
            let copied = to.data_mut()[y * to_stride + last_x..]
                .iter_mut()
                .step_by(to_stride);
            for (to, &from) in copied.zip(column).take(side) {
                *to = from;
            }
        }
        Edge::Corner => to.row_mut(last_y)[last_x] = from.row(last_y)[last_x],
    }
}
