//! Frame-level loop-filter effort: which inter frames are deblocked, which
//! search their CDEF strengths, and which units of a frame skip their SAO /
//! ALF statistics by usage ([`UsageGate`]).
//!
//! SVT-AV1 real time (`enc_mode_config.c` `get_dlf_level_rtc`,
//! `deblocking_filter.c`; BSD-3-Clause, ideas only) does not filter every
//! frame alike: a non-base frame whose reference coded most of its area as
//! skip is not deblocked (`ref_skip_percentage > 75`). Our backends filter
//! every frame with their own fixed settings.
//!
//! Here the engine decides once per inter frame, from the share of the
//! previous frame's area its backend coded with no residual
//! ([`CodecBackend::coded_skip_share`]; in a flat chain the previous frame
//! is the reference). Each backend maps the decision onto its own syntax
//! ([`FrameContext::filter_effort`]). Key frames and base frames keep the
//! full filters; every `filter.*` default leaves all frames at
//! [`FilterEffort::FULL`], so streams are unchanged. (A benefit-proxy test
//! that skipped deblocking and reused CDEF strengths on well-predicted
//! frames was rejected and removed, 2026-12-03:
//! `docs/handoff/uniform-settings.md` "Dormant parameters".)
//!
//! [`CodecBackend::coded_skip_share`]: crate::CodecBackend::coded_skip_share
//! [`FrameContext::filter_effort`]: crate::FrameContext::filter_effort

use crate::frame_role::FrameRole;
use crate::params::FilterParams;

/// How much of its CDEF work a frame does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CdefEffort {
    /// The backend's own choice (searching where its settings say so).
    Search,
    /// Reuse the strengths the backend chose last, without a search. The
    /// frame chooses nothing new, so it leaves the backend's history of
    /// choices (what later frames compare with or reuse) untouched.
    Reuse,
}

/// The engine's loop-filter decision for one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterEffort {
    /// Whether the frame is deblocked (where the backend's settings
    /// deblock at all).
    pub deblock: bool,
    /// Whether the frame searches its CDEF strengths or reuses the last
    /// (repeat frames and disposable frames, `Encoder::apply_filter_effort`).
    pub cdef: CdefEffort,
    /// Which units skip their filter statistics by usage (`None`: every
    /// unit the backend's own settings search).
    pub usage: Option<UsageGate>,
}

impl FilterEffort {
    /// The backend's own filters, unchanged.
    pub const FULL: Self = Self {
        deblock: true,
        cdef: CdefEffort::Search,
        usage: None,
    };

    /// A repeat frame's (`hold.rs` "Repeat frames"), which must stay a copy
    /// of its reference: no deblocking, no CDEF search (a superblock whose
    /// every block skips is not CDEF-filtered, AV1 §5.11.56 `read_cdef`), and
    /// every unit's SAO / ALF off without statistics.
    pub const REPEAT: Self = Self {
        deblock: false,
        cdef: CdefEffort::Reuse,
        usage: Some(UsageGate::EVERY_UNIT),
    };
}

/// Filter-search effort by usage, for one inter frame: which units (CTBs)
/// keep the filter off without gathering statistics.
///
/// What it skips: the SAO / ALF statistics of a unit coded mostly without
/// residual (`quiet_share` of its area or more). Why safe: such a unit mostly copies
/// reference samples that were filtered already, so the filter rarely pays
/// there; measured 2026-11-21 (each codec's medium, CBR 600, 120 frames,
/// 5 classes; `--filter-stats` "quiet"), 74-92 % of those HEVC SAO CTBs,
/// 88-98 % of VVC SAO and 64-94 % of VVC ALF ones ended off when searched,
/// while the unit's own last outcome predicted little (P(off | off last)
/// within a few points of P(off)). Every unit is still searched on every
/// `refresh`-th frame (staggered across units) and on key frames, so a
/// unit that starts to need the filter recovers. Speed and J effect: in
/// `docs/handoff/filter-effort.md`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UsageGate {
    /// Smallest residual-free share of a unit's area that may skip.
    pub quiet_share: f32,
    /// Every unit searches once per this many frames (0: never).
    pub refresh: u64,
    /// The frame's index (the refresh phase).
    pub frame: u64,
}

impl UsageGate {
    /// Every unit skips, on every frame.
    pub const EVERY_UNIT: Self = Self {
        quiet_share: 0.,
        refresh: 0,
        frame: 0,
    };

    /// Whether every unit skips, whatever its content ([`Self::EVERY_UNIT`]):
    /// the frame's SAO / ALF decisions then read no samples.
    #[must_use]
    pub fn skips_every_unit(&self) -> bool {
        self.refresh == 0 && self.quiet_share <= 0.
    }

    /// Whether unit `unit`, with `residual_free` share of its area coded
    /// without residual, skips.
    #[must_use]
    pub fn skips(&self, unit: usize, residual_free: f32) -> bool {
        let refreshing =
            self.refresh > 0 && (self.frame + unit as u64).is_multiple_of(self.refresh);
        !refreshing && residual_free >= self.quiet_share
    }

    /// The units this gate skips (raster order): `residual_free[i]` is unit
    /// `i`'s share of its area coded without residual.
    #[must_use]
    pub fn skipped_units(&self, residual_free: &[f32]) -> Vec<bool> {
        (residual_free.iter().enumerate())
            .map(|(unit, &share)| self.skips(unit, share))
            .collect()
    }
}

/// What the decision reads about one inter frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameActivity {
    pub role: FrameRole,
    /// The previous coded frame's skipped share of its area, if known.
    pub previous_skip_share: Option<f32>,
}

/// A frame's units that skip their filter statistics: those the codec's
/// own rule skips (`own`) and those the usage gate skips (`usage`).
#[must_use]
pub fn merge_skips(own: Option<Vec<bool>>, usage: Option<Vec<bool>>) -> Option<Vec<bool>> {
    match (own, usage) {
        (Some(mut own), Some(usage)) if own.len() == usage.len() => {
            for (own, usage) in own.iter_mut().zip(usage) {
                *own |= usage;
            }
            Some(own)
        }
        (own, usage) => own.or(usage),
    }
}

/// The usage gate of inter frame `frame` of `role` (`None`: off, or a
/// base frame while `filter.usage_base` is 0).
pub(crate) fn usage_gate(params: &FilterParams, role: FrameRole, frame: u64) -> Option<UsageGate> {
    let gated_role = role == FrameRole::NonBase || params.usage_base >= 0.5;
    (params.usage_quiet_share > 0.0 && gated_role).then(|| UsageGate {
        quiet_share: params.usage_quiet_share,
        refresh: params.usage_refresh.round() as u64,
        frame,
    })
}

/// Whether [`decide`] reads [`FrameActivity::previous_skip_share`]: only
/// with the skip-share test on (`filter.deblock_skip_share` below 1). The
/// engine asks the backend for the share only then: AV1 counts it over
/// every 4x4 cell of the frame (0.58 % of AV1 veryfast's P-frame
/// instructions with the test off, x86 callgrind 2026-11-25; streams
/// identical).
#[must_use]
pub(crate) fn reads_skip_share(params: &FilterParams) -> bool {
    params.deblock_skip_share < 1.0
}

/// The loop-filter effort of an inter frame with `activity`.
pub(crate) fn decide(params: &FilterParams, activity: FrameActivity) -> FilterEffort {
    // What it skips: the deblocking pass of a non-base frame whose
    // reference was mostly skip: few block edges carry residual for the
    // filter to smooth. Why safe: base frames keep it (later frames lean on
    // them), and the share falls as soon as content moves. Effect: measured
    // in `docs/handoff/light-pipeline.md`.
    let skipped_reference = reads_skip_share(params)
        && activity
            .previous_skip_share
            .is_some_and(|share| share >= params.deblock_skip_share);
    FilterEffort {
        deblock: !(activity.role == FrameRole::NonBase && skipped_reference),
        cdef: CdefEffort::Search,
        usage: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn activity(role: FrameRole, share: f32) -> FrameActivity {
        FrameActivity {
            role,
            previous_skip_share: Some(share),
        }
    }

    #[test]
    fn defaults_keep_every_filter() {
        let params = FilterParams::default();
        for role in [FrameRole::Base, FrameRole::NonBase] {
            assert_eq!(decide(&params, activity(role, 1.0)), FilterEffort::FULL);
        }
    }

    #[test]
    fn a_mostly_skipped_reference_turns_deblocking_off_on_nonbase_frames_only() {
        let params = FilterParams {
            deblock_skip_share: 0.75,
            ..FilterParams::default()
        };
        assert!(!decide(&params, activity(FrameRole::NonBase, 0.8)).deblock);
        assert!(decide(&params, activity(FrameRole::NonBase, 0.7)).deblock);
        assert!(decide(&params, activity(FrameRole::Base, 0.8)).deblock);
    }

    #[test]
    fn the_usage_gate_skips_quiet_units_outside_their_refresh() {
        let params = FilterParams {
            usage_quiet_share: 0.75,
            usage_refresh: 4.0,
            ..FilterParams::default()
        };
        assert_eq!(
            usage_gate(&FilterParams::default(), FrameRole::NonBase, 1),
            None
        );
        assert_eq!(usage_gate(&params, FrameRole::Base, 1), None);
        let gate = usage_gate(&params, FrameRole::NonBase, 1).unwrap();
        assert!(gate.skips(0, 0.8));
        assert!(!gate.skips(0, 0.7));
        // Unit 3 refreshes at frame 1 (1 + 3 is a multiple of 4).
        assert!(!gate.skips(3, 1.0));
    }
}
