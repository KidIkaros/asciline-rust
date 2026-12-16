//! The squares of the superblock being coded that a skip test settled
//! before its partition plan: each is coded as the codec's skip it was
//! accepted as, with nothing planned, searched or priced in it.
//!
//! One map, read in two places: the partition planner (`partition_plan.rs`:
//! a settled node is a leaf with nothing measured, a node holding a settled
//! quadrant is split to expose it) and the leaf's skip test
//! (`encoder/static_skip.rs` `try_static_skip`: a leaf inside a settled
//! square takes its skip without being tested again). Producers fill it per
//! superblock before the plan: the early skip test (`decision.early_skip`).
//! The map is kept on a grid of [`UNIT_LOG2`] units, the smallest square a
//! producer settles, so a larger square is settled exactly when all its
//! units are, with one skip.
//!
//! The planner hook follows the static fast path's (work/fastpath-codecs,
//! 1264ca8af: "a static node is a leaf with nothing measured; a node holding
//! a static square is split with no leaf trial of its own"); here it reads
//! the settled squares, so every producer shares it.

use crate::partition::Block;
use crate::still_skip::AcceptedSkip;

/// log2 of the side of the map's units (16x16 luma samples): the smallest
/// square a producer settles.
pub(crate) const UNIT_LOG2: u8 = 4;

/// The settled squares of one superblock ([`Self::begin`]).
#[derive(Debug, Default)]
pub(crate) struct SettledSquares {
    /// The superblock the map is for; `None` before the first.
    superblock: Option<Block>,
    /// Units per row and per column of the superblock.
    columns: usize,
    rows: usize,
    /// Per unit, raster order: the skip it is settled as. Valid only while
    /// `any`: it is reset by the first settle of a superblock, not by
    /// [`Self::begin`].
    units: Vec<Option<AcceptedSkip>>,
    /// Whether any unit is settled: most superblocks hold none, and every
    /// reader asks this first.
    any: bool,
}

impl SettledSquares {
    /// Start superblock `sb` with nothing settled. Every superblock calls
    /// this, settled or not (most are not), so it only clears `any`; the
    /// units are reset by the first [`Self::settle`] (2026-12-04 review: it
    /// rewrote the whole unit grid per superblock with the producer off).
    pub(crate) fn begin(&mut self, sb: Block) {
        self.superblock = Some(sb);
        self.columns = (sb.width() >> UNIT_LOG2).max(1);
        self.rows = (sb.height() >> UNIT_LOG2).max(1);
        self.any = false;
    }

    /// Settle every unit of `node` (a square of the superblock) as `skip`.
    pub(crate) fn settle(&mut self, node: &Block, skip: AcceptedSkip) {
        let Some((columns, rows)) = self.unit_ranges(node) else {
            return;
        };
        if !self.any {
            self.units.clear();
            self.units.resize(self.columns * self.rows, None);
        }
        for row in rows {
            let first = row * self.columns;
            for unit in &mut self.units[first + columns.start..first + columns.end] {
                *unit = Some(skip);
            }
        }
        self.any = true;
    }

    /// The skip `node` is settled as: every unit it covers is settled as
    /// the same skip. `None` where any is not, or `node` is outside the
    /// superblock.
    #[inline]
    pub(crate) fn settled(&self, node: &Block) -> Option<AcceptedSkip> {
        if !self.any {
            return None;
        }
        let (columns, rows) = self.unit_ranges(node)?;
        let first = self.units[rows.start * self.columns + columns.start]?;
        rows.into_iter()
            .all(|row| {
                let start = row * self.columns;
                self.units[start + columns.start..start + columns.end]
                    .iter()
                    .all(|&unit| unit == Some(first))
            })
            .then_some(first)
    }

    /// Whether a quadrant of square `node` is settled whole.
    #[inline]
    pub(crate) fn any_settled_quadrant(&self, node: &Block) -> bool {
        self.any
            && node.log2_size() > UNIT_LOG2
            && node
                .quadrants()
                .iter()
                .any(|quadrant| self.settled(quadrant).is_some())
    }

    /// The unit columns and rows `node` covers, or `None` where it is not
    /// inside the superblock.
    fn unit_ranges(
        &self,
        node: &Block,
    ) -> Option<(std::ops::Range<usize>, std::ops::Range<usize>)> {
        let sb = self.superblock.filter(|sb| sb.contains(node))?;
        let (x, y) = (node.x - sb.x, node.y - sb.y);
        let columns = (x >> UNIT_LOG2)..((x + node.width() - 1) >> UNIT_LOG2) + 1;
        let rows = (y >> UNIT_LOG2)..((y + node.height() - 1) >> UNIT_LOG2) + 1;
        Some((columns, rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mv::Mv;

    fn skip(x: i16) -> AcceptedSkip {
        AcceptedSkip {
            vector: Mv { x, y: 0 },
            ..AcceptedSkip::default()
        }
    }

    #[test]
    fn a_later_settle_starts_from_an_empty_grid() {
        let mut map = SettledSquares::default();
        let first = Block::square(0, 0, 6);
        map.begin(first);
        map.settle(&first, skip(4));
        assert_eq!(map.settled(&first), Some(skip(4)));
        // The next superblock's begin leaves the old units in place; no
        // reader sees them, and its first settle starts from an empty grid.
        let next = Block::square(64, 0, 6);
        map.begin(next);
        assert_eq!(map.settled(&next), None);
        assert!(!map.any_settled_quadrant(&next));
        let quadrants = next.quadrants();
        map.settle(&quadrants[3], skip(2));
        assert_eq!(map.settled(&quadrants[3]), Some(skip(2)));
        for quadrant in &quadrants[..3] {
            assert_eq!(map.settled(quadrant), None);
        }
        // A smaller superblock after a larger one: the grid is resized.
        let small = Block::square(128, 0, 5);
        map.begin(small);
        map.settle(&small, skip(1));
        assert_eq!(map.settled(&small), Some(skip(1)));
    }

    #[test]
    fn a_square_is_settled_when_all_its_units_are_with_one_skip() {
        let sb = Block::square(64, 0, 6);
        let mut map = SettledSquares::default();
        map.begin(sb);
        assert_eq!(map.settled(&sb), None);
        let quadrants = sb.quadrants();
        map.settle(&quadrants[0], skip(4));
        assert_eq!(map.settled(&quadrants[0]), Some(skip(4)));
        assert_eq!(map.settled(&Block::square(64 + 16, 16, 4)), Some(skip(4)));
        assert_eq!(map.settled(&Block::square(64 + 8, 8, 3)), Some(skip(4)));
        assert_eq!(map.settled(&sb), None);
        assert!(map.any_settled_quadrant(&sb));
        for quadrant in &quadrants[1..] {
            map.settle(quadrant, skip(4));
        }
        assert_eq!(map.settled(&sb), Some(skip(4)));
        // Units settled as different skips do not settle their parent.
        map.settle(&quadrants[3], skip(8));
        assert_eq!(map.settled(&sb), None);
        assert!(map.any_settled_quadrant(&sb));
    }

    #[test]
    fn a_new_superblock_starts_with_nothing_settled() {
        let mut map = SettledSquares::default();
        map.begin(Block::square(0, 0, 6));
        map.settle(&Block::square(0, 0, 6), skip(0));
        map.begin(Block::square(64, 0, 6));
        assert_eq!(map.settled(&Block::square(64, 0, 6)), None);
        // Outside the superblock: nothing.
        assert_eq!(map.settled(&Block::square(0, 0, 6)), None);
        assert!(!map.any_settled_quadrant(&Block::square(64, 0, 6)));
    }

    #[test]
    fn a_macroblock_superblock_is_one_unit() {
        let mut map = SettledSquares::default();
        let mb = Block::square(16, 16, 4);
        map.begin(mb);
        map.settle(&mb, skip(0));
        assert_eq!(map.settled(&mb), Some(skip(0)));
        assert!(!map.any_settled_quadrant(&mb));
    }
}
