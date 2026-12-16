//! What the trace keeps of the facts a controller was given and asked for
//! (`rate_control/traced.rs`), never the arrays, so a rate log shows which
//! facts arrived without holding a picture's worth of cells per row. The
//! facts are recorded by size alone, whether lent or asked for: a walk over
//! their cells on every picture cost 2.5 % of an H.264 faster encode's
//! instructions (720p, 150 frames) for controllers that read none of them,
//! and the walk over the kept leaves and measured cells 0.1 % for the default
//! controller, which reads them.

use super::super::api::{
    BlockQuantizerGrid, CodedShares, Grid8, KeptErrors, KeptStats, PictureCells, PictureIds,
};

/// The per-cell facts of one picture ([`PictureCells`]): which arrived.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellFacts {
    /// The cell grid.
    pub grid: Grid8,
    /// The cells of [`PictureCells::static_runs`], where given.
    pub static_runs: Option<usize>,
    /// The cells of [`PictureCells::still_runs`], where given.
    pub still_runs: Option<usize>,
    /// The cells of [`PictureCells::scene_motion`], where given.
    pub scene_motion: Option<usize>,
    /// The codec's block-quantizer square and offset count.
    pub block_quantizers: Option<BlockQuantizerGrid>,
}

impl From<&PictureCells<'_>> for CellFacts {
    fn from(cells: &PictureCells<'_>) -> Self {
        Self {
            grid: cells.grid,
            static_runs: cells.static_runs.map(<[u8]>::len),
            still_runs: cells.still_runs.map(<[u8]>::len),
            scene_motion: cells.scene_motion.map(|motion| motion.len()),
            block_quantizers: cells.block_quantizers,
        }
    }
}

impl CellFacts {
    /// The rate log's `cell_facts` entry: `static=`, `still=` and `scene=`
    /// the cells of each map given, `qp_grid=` the square's log2 side `x`
    /// its offset count (`any`), each only where given, `;`-separated.
    #[must_use]
    pub fn text(&self) -> String {
        let mut parts = Vec::new();
        for (name, cells) in [
            ("static", self.static_runs),
            ("still", self.still_runs),
            ("scene", self.scene_motion),
        ] {
            if let Some(cells) = cells {
                parts.push(format!("{name}={cells}"));
            }
        }
        if let Some(grid) = self.block_quantizers {
            let count = if grid.max_offsets == usize::MAX {
                "any".to_owned()
            } else {
                grid.max_offsets.to_string()
            };
            parts.push(format!("qp_grid={}x{count}", grid.side_log2));
        }
        parts.join(";")
    }
}

/// The rate log's `picture_ids` entry: the picture, then `<` its primary
/// and `&` its secondary reference where it has them (never `,`: the log is
/// comma-separated and unquoted).
#[must_use]
pub fn ids_text(ids: &PictureIds) -> String {
    let primary = ids.primary.map_or_else(String::new, |p| format!("<{p}"));
    let secondary = ids.secondary.map_or_else(String::new, |s| format!("&{s}"));
    format!("{}{primary}{secondary}", ids.picture)
}

/// The facts of a kept coding ([`KeptStats`]) beyond its scalars,
/// summarised.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KeptFacts {
    /// The leaves coded off the base step and the planner's whole weight
    /// ([`KeptStats::realised_offsets`]), where given.
    pub realised: Option<(usize, f64)>,
    /// The cells of the grid [`KeptStats::cell_errors`] measured on, where
    /// the controller measured any.
    pub cell_sse: Option<usize>,
    /// The kept leaves ([`KeptStats::prediction`]), where given.
    pub leaves: Option<usize>,
    /// The kept coding's skip share and block-data bits
    /// ([`KeptStats::coded`]), where the controller asked for them (the
    /// size model's stage 2 reads the skip share; its offline fit reads it
    /// from the rate log).
    pub coded: Option<CodedShares>,
}

impl From<&KeptStats<'_>> for KeptFacts {
    fn from(stats: &KeptStats<'_>) -> Self {
        Self {
            realised: stats
                .realised_offsets
                .map(|r| (r.leaves.len(), r.total_weight)),
            cell_sse: stats
                .cell_errors
                .filter(KeptErrors::measured)
                .map(|errors| errors.cells()),
            leaves: stats.prediction.map(|leaves| leaves.len()),
            coded: stats.coded,
        }
    }
}

impl KeptFacts {
    /// The rate log's `kept_facts` entry: `realised=` the leaves off the
    /// base step `/` the planner's whole weight, `cell_sse=` the cells of
    /// the measured map, `leaves=` the kept leaves, `skip=` and
    /// `block_bits=` the kept coding's shares, each where given,
    /// `;`-separated.
    #[must_use]
    pub fn text(&self) -> String {
        let realised = self
            .realised
            .map(|(leaves, total)| format!("realised={leaves}/{total:.0}"));
        let cells = self.cell_sse.map(|cells| format!("cell_sse={cells}"));
        let leaves = self.leaves.map(|leaves| format!("leaves={leaves}"));
        let coded = self
            .coded
            .map(|c| format!("skip={:.4};block_bits={:.0}", c.skip_share, c.block_bits));
        realised
            .into_iter()
            .chain(cells)
            .chain(leaves)
            .chain(coded)
            .collect::<Vec<_>>()
            .join(";")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_entries_name_what_was_given() {
        let ids = PictureIds {
            picture: 9,
            primary: Some(8),
            secondary: Some(4),
        };
        assert_eq!(ids_text(&ids), "9<8&4");
        let key = PictureIds {
            picture: 0,
            primary: None,
            secondary: None,
        };
        assert_eq!(ids_text(&key), "0");
        let facts = CellFacts {
            grid: Grid8 {
                cols: 2,
                rows: 1,
                width: 16,
                height: 8,
            },
            static_runs: Some(2),
            still_runs: Some(2),
            scene_motion: Some(2),
            block_quantizers: Some(BlockQuantizerGrid {
                side_log2: 4,
                max_offsets: usize::MAX,
            }),
        };
        assert_eq!(facts.text(), "static=2;still=2;scene=2;qp_grid=4xany");
        let none = CellFacts {
            static_runs: None,
            still_runs: None,
            scene_motion: None,
            block_quantizers: None,
            ..facts
        };
        assert_eq!(none.text(), "");
        let kept = KeptFacts {
            realised: Some((3, 120.4)),
            cell_sse: Some(2),
            leaves: Some(10),
            coded: None,
        };
        assert_eq!(kept.text(), "realised=3/120;cell_sse=2;leaves=10");
        assert_eq!(KeptFacts::default().text(), "");
    }
}
