//! Dropping and pacing spatial temporal units: which layers a unit drops
//! under rate pressure, and the enhancement layers' clock.

/// Top-down layer drop decision for an `N`-layer temporal unit
/// ([`decide_unit_drop_layers`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialUnitDrop {
    /// Keep scheduled layers `< kept_layers` (`1..=num_layers`) and drop any
    /// scheduled layers `>= kept_layers` (`S2` first, then `S1`).
    KeepLayers(u8),
    /// Skip the whole temporal unit (`S2`, `S1`, and `S0`).
    Unit,
}

/// One layer's rate-control facts for the next temporal unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerDropFacts {
    /// The layer's picture may be dropped without breaking later references.
    pub droppable: bool,
    /// The layer's own controller would drop it ([`crate::LevelEngine::should_drop`]).
    pub controller_drop: bool,
    /// Predicted bits at the maximum quantizer (`None` before any inter model).
    pub floor_bits: Option<f64>,
}

/// Top-down enhancement-first frame dropping across `N` spatial layers (`2` or
/// `3`, brief §2.5): under buffer pressure, `S2` drops first, then `S1`, and
/// `S0` drops only if every upper layer is absent or already dropped.
#[must_use]
pub fn decide_unit_drop_layers(
    frame_drop: bool,
    key_unit: bool,
    due: &[bool],
    facts: &[LayerDropFacts],
    overflows: impl Fn(f64) -> bool,
) -> SpatialUnitDrop {
    let num_layers = due.len().min(facts.len());
    if !frame_drop || key_unit || num_layers == 0 {
        return SpatialUnitDrop::KeepLayers(num_layers as u8);
    }
    let mut floor_sum: f64 = (0..num_layers)
        .filter(|&s| due[s])
        .map(|s| facts[s].floor_bits.unwrap_or(0.0))
        .sum();
    for s in (1..num_layers).rev() {
        if !due[s] {
            continue;
        }
        let drop_s = facts[s].droppable && (facts[s].controller_drop || overflows(floor_sum));
        if drop_s {
            floor_sum = (floor_sum - facts[s].floor_bits.unwrap_or(0.0)).max(0.0);
        } else {
            return SpatialUnitDrop::KeepLayers((s + 1) as u8);
        }
    }
    if facts[0].droppable && (facts[0].controller_drop || overflows(floor_sum)) {
        SpatialUnitDrop::Unit
    } else {
        SpatialUnitDrop::KeepLayers(1)
    }
}

/// Time since the last coded (or rate-control-dropped) `S1` picture: the
/// interval `S1`'s controller budgets one picture over when
/// `enhancement_interval > 1`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EnhancementClock {
    elapsed_sec: f64,
    units: u32,
    timed: bool,
}

impl EnhancementClock {
    /// One temporal unit of `interval` seconds (`None` = the nominal
    /// `nominal_dt`, untimed input) passed.
    pub fn advance(&mut self, interval: Option<f64>, nominal_dt: f64) {
        self.units += 1;
        if let Some(dt) = interval {
            self.elapsed_sec += dt;
            self.timed = true;
        } else {
            self.elapsed_sec += nominal_dt;
        }
    }

    /// `S1`'s frame interval if its picture were coded now: `None` (the
    /// controller's nominal `frame_rate / N`) when exactly `expected_units`
    /// untimed units passed, else the elapsed seconds.
    #[must_use]
    pub fn interval(&self, expected_units: u32) -> Option<f64> {
        (self.timed || self.units != expected_units)
            .then_some(self.elapsed_sec.max(MIN_INTERVAL_SEC))
    }

    /// [`Self::interval`], then restart the clock (an `S1` picture was coded
    /// or dropped by rate control).
    pub fn take(&mut self, expected_units: u32) -> Option<f64> {
        let interval = self.interval(expected_units);
        *self = Self::default();
        interval
    }
}

/// Shortest `S1` frame interval passed to its controller (guards `1 / dt`).
const MIN_INTERVAL_SEC: f64 = 1e-6;
