//! Block-level terms a rate controller composes into its block offset map
//! (`rate_control/api.rs` `CodeDecision::block_offsets`): plain facts in,
//! per-cell offsets out, one implementation shared by every controller and
//! by the encoder's own block planner (`aq.rs`).

pub(crate) mod base_mc;
pub(crate) mod concentration;
pub(crate) mod first_key;
pub(crate) mod key_aq;
pub(crate) mod pool;
pub(crate) mod price;
pub(crate) mod propagation;
pub(crate) mod reuse;
