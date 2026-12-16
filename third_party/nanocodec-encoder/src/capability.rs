//! Whether a codec provides an optional tool family, and the engine's refusal
//! of any setting that needs one it does not provide.
//!
//! Every hook the engine reads is answered by every backend: a required trait
//! item, or, for a family of hooks a codec cannot (yet) provide, one
//! [`Support`] constant carrying the reason. The engine reads a family's hooks
//! only where the family is [`Support::Provided`], and at construction it
//! refuses a setting that needs a family the codec does not provide
//! ([`check`]), naming the codec, the family, the setting and the reason. A
//! feature is never quietly a no-op on one codec (owner, 2026-12-04: "no more
//! missing hooks"; docs/analysis/codec-hook-inventory-2026-12-04.md).
//!
//! A family hook's default body is [`unreachable_hook`]: a backstop behind
//! the gates and the refusal, never a dummy value. Everything here is a
//! constant of the backend type, resolved once per encoder: no per-block cost.

use crate::CodecBackend;
use crate::config::{Codec, ConfigError};
use crate::params::ParamOverrides;

/// A codec's answer for an optional tool family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// The backend implements every hook of the family.
    Provided,
    /// The backend does not: the codec reason (syntax and spec section), or
    /// "not implemented" with where the work is listed.
    Unsupported(&'static str),
}

impl Support {
    /// Whether the family is provided; `const` so gates fold at compile time.
    #[must_use]
    pub const fn provided(self) -> bool {
        matches!(self, Self::Provided)
    }
}

/// The default body of a family hook: reaching it means a gate is missing in
/// the engine, so it stops loudly with the family's reason.
///
/// # Panics
///
/// Always.
#[track_caller]
pub fn unreachable_hook(hook: &'static str, support: Support) -> ! {
    match support {
        Support::Unsupported(reason) => {
            panic!("{hook} called on a backend that does not provide it ({reason})")
        }
        Support::Provided => panic!("{hook}: the backend provides the family but not this hook"),
    }
}

/// A setting that needs a tool family: on when its value (base, or any frame
/// role's overlay) is at least `on_from`.
#[derive(Debug, Clone, Copy)]
pub struct Need {
    /// The family's name, as its trait constant is called.
    pub capability: &'static str,
    /// The backend's answer.
    pub support: Support,
    /// The parameter that needs it.
    pub setting: &'static str,
    /// The smallest value that turns the feature on.
    pub on_from: f32,
}

/// Every setting that needs a tool family, with `B`'s answer for it
/// (`Encoder::new` refuses each that is on while unsupported).
#[must_use]
pub fn needs<B: CodecBackend>() -> [Need; 1] {
    [Need {
        capability: "PRIMARY_PAIR",
        support: B::PRIMARY_PAIR,
        setting: "decision.bi_pair",
        on_from: 0.5,
    }]
}

/// The engine default of parameter `name` (0 for a name it does not know:
/// the parameters in [`needs`] are all engine parameters).
pub(crate) fn engine_default(name: &str) -> f32 {
    crate::params::engine_specs()
        .into_iter()
        .flatten()
        .find(|spec| spec.name == name)
        .map_or(0.0, |spec| spec.default)
}

/// Frame-role prefixes a setting can take besides its base value.
const ROLE_PREFIXES: [&str; 3] = ["nonbase.", "key.", "light."];

/// Refuse `params` if any setting in `needs` is on while its family is
/// unsupported. `params` are the resolved settings (backend defaults and
/// caller overrides); a setting absent there takes `default`.
///
/// # Errors
///
/// [`ConfigError::UnsupportedHook`] for the first such setting.
pub(crate) fn check(
    codec: Codec,
    params: &ParamOverrides,
    needs: &[Need],
    default: impl Fn(&str) -> f32,
) -> Result<(), ConfigError> {
    for need in needs {
        let Support::Unsupported(reason) = need.support else {
            continue;
        };
        let base = params
            .get(need.setting)
            .unwrap_or_else(|| default(need.setting));
        let on = std::iter::once(base)
            .chain(
                ROLE_PREFIXES
                    .iter()
                    .filter_map(|prefix| params.get(&format!("{prefix}{}", need.setting))),
            )
            .any(|value| value >= need.on_from);
        if on {
            return Err(ConfigError::UnsupportedHook {
                codec,
                capability: need.capability,
                setting: need.setting,
                reason,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const REASON: &str = "no such syntax";

    fn need(support: Support) -> Need {
        Need {
            capability: "PRIMARY_PAIR",
            support,
            setting: "decision.bi_pair",
            on_from: 0.5,
        }
    }

    #[test]
    fn an_unsupported_family_refuses_its_setting_in_any_role() {
        let unsupported = [need(Support::Unsupported(REASON))];
        let mut params = ParamOverrides::default();
        assert!(check(Codec::Vp9, &params, &unsupported, |_| 0.0).is_ok());
        params.set("nonbase.decision.bi_pair", 1.0);
        let err = check(Codec::Vp9, &params, &unsupported, |_| 0.0).unwrap_err();
        assert!(err.to_string().contains("decision.bi_pair"));
        assert!(err.to_string().contains(REASON));
        assert!(check(Codec::Vp9, &params, &[need(Support::Provided)], |_| 0.0).is_ok());
    }

    #[test]
    fn an_engine_default_that_is_on_is_refused_too() {
        let unsupported = [need(Support::Unsupported(REASON))];
        let params = ParamOverrides::default();
        assert!(check(Codec::Vvc, &params, &unsupported, |_| 1.0).is_err());
    }
}
