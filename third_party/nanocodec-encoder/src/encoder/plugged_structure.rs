//! The temporal structure under a plugged rate controller
//! (`RateControl::plan_structure`, `rate_control/api.rs`): choosing how the
//! next stretch is coded is a bit-allocation decision, so the controller
//! makes it; the encoder only says what is legal and applies the answer.
//!
//! At each decision point (a mini-GOP start with more than one legal
//! pattern, or a flat four-picture boundary, where the cadence is open) the
//! encoder offers the legal patterns with the exact layer rows each implies
//! and, at a flat boundary, the legal cadences. It asks once, before the
//! picture's analysis (whose reference follows the pattern), and that one
//! answer is the mini-GOP's: its plan, layer rows, drop eligibility,
//! `compute`, reference slots and temporal ids, and its commit
//! (`TemporalStructure::choose_next_pattern`). The encoder's own choice under
//! a plugged controller is to continue: the current pattern, flat from a
//! restart (`TemporalStructure::continued_pattern`). Without rate control
//! nothing chooses and the stream codes flat
//! (`TemporalStructure::configured_pattern`). An answer outside the options is coded as the encoder's
//! own choice (the trace counts and warns it, `traced.rs`).
//!
//! A chosen cadence replaces the encoder's own for the role of flat
//! pictures ([`Encoder::is_high_quality`]: decision lambda, propagation
//! layer, second reference, hold probe) and their reported place
//! (`FrameParams::cadence`) until the next boundary that chooses otherwise,
//! or the next key. It is staged with the pattern and committed only when
//! the picture takes its place (`decide_structure`): a dropped boundary is
//! offered again and its abandoned answer moves no later base picture, and
//! the hold probe, which runs before the next decision, reads the role last
//! committed. A retry re-codes the same plan and asks nothing.

use super::Encoder;
use crate::backend::CodecBackend;
use crate::chunk::CHUNK_FRAMES;
use crate::rate_control::api::{
    FlatCadence, LayerBudget, RateControl, Restart, StructureChoice, StructureOption,
    StructureOptions, TemporalPattern,
};

/// A cadence a controller chose for flat pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChosenCadence {
    /// The distance from the cadence origin (`LayerState::cadence_origin`)
    /// of a base place.
    origin: u64,
    /// Pictures from one base picture to the next (1: none boosted).
    period: u64,
}

impl ChosenCadence {
    /// The place `distance` pictures after the cadence origin, and the period.
    fn place(self, distance: u64) -> (u64, u64) {
        (
            distance.saturating_sub(self.origin) % self.period,
            self.period,
        )
    }
}

/// Whose cadence flat pictures follow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CadenceOwner {
    /// The encoder's own (`qp_cadence.rs`).
    #[default]
    Encoder,
    /// The one the controller chose.
    Chosen(ChosenCadence),
}

impl CadenceOwner {
    fn chosen(self) -> Option<ChosenCadence> {
        match self {
            Self::Encoder => None,
            Self::Chosen(chosen) => Some(chosen),
        }
    }
}

/// The controller's cadence choices.
#[derive(Debug, Default)]
pub(super) struct PluggedStructure {
    /// The cadence in force on flat pictures since the last commit.
    committed: CadenceOwner,
    /// The cadence chosen at the picture being planned, not yet committed
    /// (`None`: no choice is pending).
    staged: Option<CadenceOwner>,
}

impl PluggedStructure {
    /// The controller's cadence in force for the picture being planned.
    fn in_force(&self) -> Option<ChosenCadence> {
        self.staged.unwrap_or(self.committed).chosen()
    }
}

impl<B: CodecBackend> Encoder<B> {
    /// Ask the plugged controller how to code the stretch starting at frame
    /// `index` (a restart as `restart` says, `key_horizon` frames from the
    /// next scheduled key, `Encoder::key_horizon`), where anything is open,
    /// and stage its answer. No effect without a plugged controller.
    pub(super) fn plan_plugged_structure(
        &mut self,
        index: u64,
        restart: Restart,
        key_horizon: Option<u64>,
    ) {
        let restarts = restart != Restart::Continue;
        if self.plugged.is_none() || !self.structure.at_mini_gop_start(restarts) {
            return;
        }
        let key = restart == Restart::Key;
        let legal = self.structure.legal_patterns();
        // A key resets the cadence origin once it is committed.
        let distance = if key {
            0
        } else {
            index.saturating_sub(self.layer.cadence_origin)
        };
        let cadence_open = legal.contains(&1) && distance.is_multiple_of(CHUNK_FRAMES);
        let own = self.structure.continued_pattern(restarts);
        if legal.start() == legal.end() && !cadence_open {
            self.structure.choose_next_pattern(Some(own));
            return;
        }
        let encoder_place = self.layer.cadence.place(distance).unwrap_or((0, 1));
        // The phase a repeated cadence keeps: the committed one's.
        let in_force = match self
            .plugged
            .as_ref()
            .and_then(|p| p.structure.committed.chosen())
        {
            Some(chosen) if !key => chosen.place(distance),
            _ => encoder_place,
        };
        let target_bps = self.plugged.as_ref().map_or(0, |p| p.config.target_bps);
        let patterns: Vec<TemporalPattern> = legal.filter_map(TemporalPattern::of_layers).collect();
        let rows: Vec<Vec<LayerBudget>> = patterns
            .iter()
            .map(|&pattern| self.plugged_layers(target_bps, pattern))
            .collect();
        let options: Vec<StructureOption<'_>> = patterns
            .iter()
            .zip(&rows)
            .map(|(&pattern, layers)| StructureOption {
                pattern,
                layers,
                flat_cadences: if cadence_open && pattern == TemporalPattern::Flat {
                    &FlatCadence::ALL
                } else {
                    &[]
                },
            })
            .collect();
        let as_pattern =
            |layers| TemporalPattern::of_layers(layers).unwrap_or(TemporalPattern::Flat);
        let offered = StructureOptions {
            picture: index,
            cadence_distance: distance,
            options: &options,
            current: as_pattern(self.structure.current_pattern()),
            encoder_pattern: as_pattern(own),
            encoder_cadence: cadence_open.then(|| {
                u32::try_from(encoder_place.1)
                    .ok()
                    .and_then(FlatCadence::of_period)
                    .unwrap_or(FlatCadence::NoBoost)
            }),
            stream_layers: self.structure.stream_layers(),
            restart,
            frames_to_next_key: key_horizon.map(|frames| u32::try_from(frames).unwrap_or(u32::MAX)),
            facts: self.structure.stretch_facts(),
        };
        let Some(plugged) = self.plugged.as_mut() else {
            return;
        };
        let answer = plugged.control.plan_structure(&offered);
        let (pattern, cadence) = match answer {
            StructureChoice::Pattern {
                pattern,
                flat_cadence,
            } if offered.admits(answer) => (pattern.layers(), flat_cadence),
            // An illegal answer is the trace's to report (`traced.rs`).
            _ => (own, None),
        };
        self.structure.choose_next_pattern(Some(pattern));
        if cadence_open || key {
            plugged.structure.staged = Some(cadence.map_or(CadenceOwner::Encoder, |cadence| {
                let period = u64::from(cadence.period());
                CadenceOwner::Chosen(ChosenCadence {
                    origin: if period == in_force.1 {
                        distance - in_force.0
                    } else {
                        distance
                    },
                    period,
                })
            }));
        }
    }

    /// A spatial stream's structure choice, asked at its base layer's
    /// section boundaries as a single-layer stream's is
    /// ([`Self::plan_plugged_structure`]), before the unit is planned
    /// (`plan_unit`) or analysed, so the drop plan, the analysis role and the
    /// commit all read the staged pattern; every spatial layer follows the
    /// answer. The base layer's own clock (its coded pictures, `S0`) dates
    /// the offer, its cadence origin and its key horizon. A key unit, or a
    /// repair that restarts the layered schedule, restarts the structure.
    /// Each option carries the rows the controller is configured with while
    /// it is coded: every spatial layer's at the pattern it takes from the
    /// answer ([`SpatialStructure::layer_patterns`](crate::spatial::SpatialStructure::layer_patterns),
    /// a decimated enhancement's at its own rate; `plugged_spatial_rows`).
    /// No flat cadence choice is offered: a spatial stream runs the encoder's
    /// cadence, and only the pattern of an answer is applied.
    pub(in crate::encoder) fn plan_spatial_structure(&mut self, key: bool) {
        let (Some(spatial), Some(_)) = (self.spatial.as_ref(), self.plugged.as_ref()) else {
            return;
        };
        let structure = &spatial.structure;
        let base = structure.base();
        let restart = if key {
            Restart::Key
        } else if structure.restarts_for_repair() {
            Restart::LongTermRecovery
        } else {
            Restart::Continue
        };
        let restarts = restart != Restart::Continue;
        if !base.at_mini_gop_start(restarts) {
            return;
        }
        let index = structure.layer_coded_count(0);
        let distance = if key {
            0
        } else {
            index.saturating_sub(self.layer.cadence_origin)
        };
        let legal = base.legal_patterns();
        let cadence_open = legal.contains(&1) && distance.is_multiple_of(CHUNK_FRAMES);
        let own = base.continued_pattern(restarts);
        if legal.start() == legal.end() && !cadence_open {
            if let Some(spatial) = self.spatial.as_mut() {
                spatial.structure.choose_next_pattern(own);
            }
            return;
        }
        let patterns: Vec<TemporalPattern> = legal.filter_map(TemporalPattern::of_layers).collect();
        let target_bps = self.plugged.as_ref().map_or(0, |p| p.config.target_bps);
        let rows: Vec<Vec<LayerBudget>> = patterns
            .iter()
            .map(|pattern| {
                let layers = structure.layer_patterns(pattern.layers());
                self.plugged_spatial_rows(target_bps, Some(layers))
                    .unwrap_or_default()
            })
            .collect();
        let options: Vec<StructureOption<'_>> = patterns
            .iter()
            .zip(&rows)
            .map(|(&pattern, layers)| StructureOption {
                pattern,
                layers,
                flat_cadences: &[],
            })
            .collect();
        let as_pattern =
            |layers| TemporalPattern::of_layers(layers).unwrap_or(TemporalPattern::Flat);
        let encoder_place = self.layer.cadence.place(distance).unwrap_or((0, 1));
        let offered = StructureOptions {
            picture: index,
            cadence_distance: distance,
            options: &options,
            current: as_pattern(base.current_pattern()),
            encoder_pattern: as_pattern(own),
            encoder_cadence: cadence_open.then(|| {
                u32::try_from(encoder_place.1)
                    .ok()
                    .and_then(FlatCadence::of_period)
                    .unwrap_or(FlatCadence::NoBoost)
            }),
            stream_layers: base.stream_layers(),
            restart,
            frames_to_next_key: self
                .spatial_frames_to_next_key(0)
                .map(|frames| u32::try_from(frames).unwrap_or(u32::MAX)),
            facts: base.stretch_facts(),
        };
        let Some(plugged) = self.plugged.as_mut() else {
            return;
        };
        let answer = plugged.control.plan_structure(&offered);
        let pattern = match answer {
            StructureChoice::Pattern { pattern, .. } if offered.admits(answer) => pattern.layers(),
            _ => own,
        };
        if let Some(spatial) = self.spatial.as_mut() {
            spatial.structure.choose_next_pattern(pattern);
        }
    }

    /// The picture planned takes its place: its staged cadence is in force.
    pub(super) fn commit_plugged_structure(&mut self) {
        if let Some(structure) = self.plugged.as_mut().map(|p| &mut p.structure)
            && let Some(staged) = structure.staged.take()
        {
            structure.committed = staged;
        }
    }

    /// The picture planned was dropped: its staged cadence is forgotten (the
    /// next input is offered the boundary again).
    pub(super) fn abandon_plugged_structure(&mut self) {
        if let Some(plugged) = self.plugged.as_mut() {
            plugged.structure.staged = None;
        }
    }

    /// The place of flat frame `index` in the cadence a plugged controller
    /// chose, and its period; `None` while the encoder's own cadence is in
    /// force.
    pub(super) fn chosen_cadence_place(&self, index: u64) -> Option<(u64, u64)> {
        let chosen = self.plugged.as_ref()?.structure.in_force()?;
        Some(chosen.place(index.saturating_sub(self.layer.cadence_origin)))
    }
}
