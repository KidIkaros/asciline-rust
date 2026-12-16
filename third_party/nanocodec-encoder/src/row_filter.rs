//! In-loop filtering inside the coding pass: a backend with a
//! [`RowFilter`] has each superblock row of its reconstruction filtered a
//! fixed number of rows behind coding, while the row is still in cache,
//! instead of in a second whole-picture pass after the last block (as
//! dav1d filters superblock rows behind decoding). Rows whose samples no later filtering can change have their
//! borders extended for prediction at once, so the reference needs no
//! whole-picture border pass either.
//!
//! A backend without a row filter keeps its whole-picture
//! [`CodecBackend::filter_frame`], called by [`FilterPass::finish`] after
//! the last block, so every codec filters through this one hook.
//!
//! The pass also measures the frame's luma error as lines settle
//! ([`LumaError`]), while the reconstruction and source lines are still in
//! cache: a separate pass after coding re-read both whole luma planes (about
//! 1.8 MB per 720p frame, the largest single source of last-level cache
//! misses of H.264 medium, cachegrind 2026-12-02). Jetson, 720p, 4 encodes
//! at once, two runs each: L3 refills -4 to -9 % on H.264, -3 to -4 % on
//! VP9; cycles -0.9 / -1.1 % H.264 veryfast, -1.0 / +0.1 % medium, -0.5 /
//! -0.2 % VP9 medium; streams identical.
//!
//! The lag replaces line buffers: coding row `r` reads only unfiltered
//! samples of rows `r - lag..=r` (intra prediction's neighbours), so a
//! filter whose lag covers what its prediction reads needs no copy of
//! pre-filter lines. A filter that must run closer behind keeps its own
//! line buffers and still declares its lag here.

use nc_common::{Picture, PlaneIndex, SourceFetch};
use nc_dsp::Dsp;

use crate::backend::{CodecBackend, FilterWork, FramePlan, PictureUse};

/// How a backend filters its reconstruction during coding
/// ([`CodecBackend::row_filter`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowFilter {
    /// Superblock rows coding stays ahead of filtering: row `r` is filtered
    /// once row `r + lag` is coded. It covers every row whose unfiltered
    /// samples the coding of a later row reads, or the filter keeps those
    /// samples in line buffers of its own.
    pub lag: usize,
    /// Lines above a row's first line the filtering of that row can still
    /// change, in luma lines, a chroma line counting as the luma lines it
    /// covers (H.264: 3, the luma `p` samples of its top edge; VP9: 14, a
    /// 16-wide chroma edge's 7 chroma lines). Lines above that are final
    /// once the row above is filtered, and their borders are extended.
    pub reach_above: usize,
}

/// One coding's in-loop filtering: rows filtered and borders extended so
/// far. A re-coded frame starts a new pass (every block is coded again).
pub(crate) struct FilterPass {
    rows: Option<RowPass>,
    /// Nothing reads the picture and its backend signals the filters
    /// without running them (`CodecBackend::set_picture_use`): nothing
    /// runs.
    signalled_only: bool,
    /// The luma error being measured, if asked for.
    error: Option<LumaError>,
}

/// The luma squared error between the reconstruction and the coded source
/// over the whole 8x8 cells of the coded area, summed band by band as the
/// reconstruction's lines become final. Integer sums: the total equals one
/// whole-area measurement exactly.
pub(crate) struct LumaError {
    /// The measured area: the coded size rounded down to whole 8x8 cells.
    width: usize,
    height: usize,
    /// Lines measured so far.
    measured: usize,
    sse: u64,
}

/// Side of the cells [`LumaError`] measures over.
const ERROR_CELL: usize = 8;

impl LumaError {
    /// The error of a coded area of `width` x `height` luma samples.
    pub(crate) fn new((width, height): (usize, usize)) -> Self {
        Self {
            width: width / ERROR_CELL * ERROR_CELL,
            height: height / ERROR_CELL * ERROR_CELL,
            measured: 0,
            sse: 0,
        }
    }

    /// Add the lines up to `end` not measured yet.
    fn measure_to(
        &mut self,
        dsp: &Dsp,
        (source, recon): (&mut SourceFetch<'_>, &Picture),
        end: usize,
    ) {
        let end = end.min(self.height);
        if end <= self.measured || self.width == 0 {
            return;
        }
        let recon = recon.plane(PlaneIndex::Y).view();
        // In the parts the source lies in (integer sums, the lines').
        let (columns, lines) = (0..self.width, self.measured..end);
        let luma = source.fetch_luma(columns.clone(), lines.clone());
        for part in luma.parts(columns, lines) {
            let recon = recon
                .sub_view(part.x, part.y, part.view.width(), part.view.height())
                .expect("inside the reconstruction");
            self.sse += dsp.sse(&part.view, &recon);
        }
        self.measured = end;
    }

    /// The mean squared error of the whole area (0 for an empty one).
    fn mean(&self) -> f64 {
        if self.width == 0 || self.height == 0 {
            0.
        } else {
            self.sse as f64 / (self.width * self.height) as f64
        }
    }
}

/// The progress of a row filter through the picture.
struct RowPass {
    filter: RowFilter,
    sb_log2: u8,
    /// Superblock rows of the coded picture.
    rows: usize,
    /// The next superblock row to filter.
    next: usize,
    /// Luma lines whose borders are extended, or `None` when the picture is
    /// no reference and its borders are left alone.
    extended: Option<usize>,
}

impl FilterPass {
    /// The pass of the picture `backend` codes at `plan`, `coded_height`
    /// luma lines high. A picture some slot takes is a reference: its
    /// borders are extended for prediction (`ReferencePool::finish`).
    /// `picture`: who reads the finished picture; the backend is told, and
    /// where nothing does and it can signal its filters it runs none.
    /// `error`: the luma error to measure as lines settle. It is a reader
    /// of the filtered picture, so it never comes with an unread picture: measured on
    /// the unfiltered lines it would depend on whether the caller reads the
    /// reconstruction, and feed that into the stream (rate control,
    /// inheritance).
    pub(crate) fn new<B: CodecBackend>(
        backend: &mut B,
        plan: &FramePlan,
        coded_height: usize,
        (picture, error): (PictureUse, Option<LumaError>),
    ) -> Self {
        debug_assert!(
            picture.read || error.is_none(),
            "a measured picture is read"
        );
        debug_assert!(
            picture.read || plan.references.is_disposable(),
            "a reference is read"
        );
        if backend.set_picture_use(picture) == FilterWork::SignalledOnly {
            debug_assert!(!picture.read, "a read picture is filtered");
            return Self {
                rows: None,
                signalled_only: true,
                error: None,
            };
        }
        let sb_log2 = backend.superblock_log2();
        let rows = backend.row_filter().map(|filter| RowPass {
            filter,
            sb_log2,
            rows: coded_height.div_ceil(1 << sb_log2),
            next: 0,
            extended: (!plan.references.is_disposable()).then_some(0),
        });
        // Lines are measured in the pass only where they settle within the
        // superblock row just filtered, while its source and reconstruction
        // are still cached. A whole-picture filter settles every line at
        // once, and AV1's in-row CDEF (reach of a whole superblock) settles
        // a row two rows behind coding: there the pass re-read cold lines
        // (Jetson, 4 encodes at once, cycles +0.2 to +0.6 % AV1 fast and
        // medium), so the frame end measures them as before.
        let error = error.filter(|_| {
            rows.as_ref()
                .is_some_and(|pass| pass.filter.reach_above < 1 << pass.sb_log2)
        });
        Self {
            rows,
            signalled_only: false,
            error,
        }
    }

    /// The superblock row starting at luma line `y` is coded: filter the
    /// rows the lag now allows.
    pub(crate) fn row_coded<B: CodecBackend>(
        &mut self,
        (backend, dsp): (&mut B, &Dsp),
        (source, recon): (&mut SourceFetch<'_>, &mut Picture),
        y: usize,
    ) {
        if let Some(pass) = self.rows.as_mut() {
            let coded = (y >> pass.sb_log2) + 1;
            while pass.next + pass.filter.lag < coded {
                pass.filter_next(backend, source, recon);
            }
            if let Some(error) = self.error.as_mut() {
                error.measure_to(dsp, (source, recon), pass.settled(recon));
            }
        }
    }

    /// The last block is coded: filter what is left (or the whole picture,
    /// for a backend without a row filter) and finish its borders. Returns
    /// the luma mean squared error, where it was asked for and the row
    /// filter measured it.
    pub(crate) fn finish<B: CodecBackend>(
        self,
        (backend, dsp): (&mut B, &Dsp),
        source: &mut SourceFetch<'_>,
        recon: &mut Picture,
    ) -> Option<f64> {
        let Self {
            rows,
            signalled_only,
            mut error,
        } = self;
        match rows {
            None if signalled_only => {}
            None => backend.filter_frame(source, recon),
            Some(mut pass) => {
                while pass.next < pass.rows {
                    pass.filter_next(backend, source, recon);
                }
                if let Some(extended) = pass.extended {
                    recon.extend_border_rows(extended..recon.height());
                }
            }
        }
        error.as_mut().map(|error| {
            error.measure_to(dsp, (&mut *source, &*recon), usize::MAX);
            error.mean()
        })
    }
}

impl RowPass {
    /// Luma lines no later filtering can change.
    fn settled(&self, recon: &Picture) -> usize {
        (self.next << self.sb_log2)
            .saturating_sub(self.filter.reach_above)
            .min(recon.height())
    }

    fn filter_next<B: CodecBackend>(
        &mut self,
        backend: &mut B,
        source: &mut SourceFetch<'_>,
        recon: &mut Picture,
    ) {
        backend.filter_superblock_row(source, recon, self.next);
        self.next += 1;
        let settled = self.settled(recon);
        if let Some(extended) = self.extended.as_mut()
            && settled > *extended
        {
            recon.extend_border_rows(*extended..settled);
            *extended = settled;
        }
    }
}
