//! The encoder's resolved settings as text (`nanocodec encode --dump-params`):
//! every registered parameter at the value this encoder runs with, marked
//! where it differs from the engine or backend registry default, and the
//! effective temporal structure. An audit of "is this arm what it says"
//! (flat against layered, who owns the cadence) is then one command
//! (2026-12-09: four comparisons that day were not what they said).

use super::Encoder;
use crate::backend::CodecBackend;
use crate::params::engine_specs;
use std::fmt::Write as _;

impl<B: CodecBackend> Encoder<B> {
    /// The resolved parameter set and effective structure, one `name = value`
    /// per line (` (set)` where the value is not the registry default: a
    /// backend default, preset or caller override), then `structure.*` lines.
    /// Read after [`Encoder::set_rate_control`], which decides the chooser.
    #[must_use]
    pub fn settings_report(&self) -> String {
        let params = &self.config.params;
        let mut out = String::new();
        let groups = engine_specs()
            .into_iter()
            .chain(B::PARAM_SPECS.iter().copied());
        for spec in groups.flatten() {
            let value = params.get(spec.name).unwrap_or(spec.default);
            #[allow(clippy::float_cmp)] // Exact: an untouched value is the default itself.
            let mark = if value == spec.default { "" } else { " (set)" };
            let _ = writeln!(out, "{} = {value}{mark}", spec.name);
        }
        self.write_structure(&mut out);
        out
    }

    /// The structure lines: what the stream signals and what its sections
    /// may code.
    fn write_structure(&self, out: &mut String) {
        let structure = self
            .spatial
            .as_ref()
            .map_or(&self.structure, |spatial| spatial.structure.base());
        let legal = structure.legal_patterns();
        let _ = writeln!(
            out,
            "structure.signalled_layers = {}",
            self.config.temporal_layers
        );
        let _ = writeln!(out, "structure.adaptive = {}", structure.is_adaptive());
        let _ = writeln!(
            out,
            "structure.offered_patterns = L1T{}..L1T{}",
            legal.start(),
            legal.end()
        );
        let _ = writeln!(
            out,
            "structure.chooser = {}",
            if self.plugged.is_some() {
                "rate control (plan_structure)"
            } else {
                "none: the configured pattern"
            }
        );
    }
}
