//! The spatial-layer part of the rate-control interface (`api.rs`, which
//! re-exports it): which of an input's due spatial layers are coded
//! ([`super::RateControl::plan_unit`], [`LayerDue`], the encoder's
//! [`kept_prefix`] rule), and what the encoder measured of an enhancement
//! picture's references ([`ReferenceAreas`]).
//!
//! A spatial input is coded as one temporal unit: its due layers are always
//! a prefix `0..n` of the stream's layers (the base every input; a
//! three-layer stream every layer; the enhancement of a two-layer stream on
//! its interval, a key or a repair), so which layers are kept is a count
//! from the bottom. The encoder asks once, before the first layer is
//! analysed, because the base picture's references and budget depend on
//! whether a layer above it is coded (a disposable base picture refreshes
//! a scratch slot only when the layer above predicts from it).

/// One spatial layer due in the next temporal unit
/// ([`super::RateControl::plan_unit`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerDue {
    /// Spatial layer id; the due layers are always `0..n`, in order.
    pub spatial: u8,
    /// Whether the encoder can leave this layer's picture out (and every
    /// picture above it): a drop policy is configured
    /// ([`super::RateConfig::drop`]), the unit is not a key, no repair is
    /// pending, and no later picture of the layer references this one.
    pub droppable: bool,
    /// On a droppable layer, the pictures after this one the encoder cannot
    /// drop before the next one it can, in the pictures of the layer's own
    /// temporal schedule (the meaning of `FrameParams::protected_after` on a
    /// single-layer stream): 0
    /// on a flat layer, 1 on a top picture of L1T2 or L1T3. 0 on a layer
    /// that is not droppable.
    pub protected_after: u32,
}

/// How many of the `due` layers the encoder codes when the controller
/// answered `answer` ([`super::RateControl::plan_unit`]): never fewer than
/// up to the highest layer that cannot be left out, never more than are
/// due; 0 (the whole input dropped) only when every due layer is droppable.
/// The one rule both sides read: a controller that must know the layers
/// kept before its first `compute` (the base's budget depends on whether a
/// layer above it is coded) applies it to its own answer.
#[must_use]
pub fn kept_prefix(due: &[LayerDue], answer: u8) -> u8 {
    let required = due
        .iter()
        .rposition(|layer| !layer.droppable)
        .map_or(0, |highest| highest + 1);
    let due_count = u8::try_from(due.len()).unwrap_or(u8::MAX);
    answer
        .max(u8::try_from(required).unwrap_or(u8::MAX))
        .min(due_count)
}

/// The luma area an enhancement picture's kept coding predicted from each
/// kind of source ([`super::KeptStats::reference_areas`]): what a
/// controller reads the inter-layer hit rate from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReferenceAreas {
    /// Samples predicted from the upscaled lower layer of the same input.
    pub lower_layer: u64,
    /// Samples predicted from this layer's own earlier pictures.
    pub temporal: u64,
    /// Samples coded intra.
    pub intra: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn due(droppable: &[bool]) -> Vec<LayerDue> {
        droppable
            .iter()
            .enumerate()
            .map(|(spatial, &droppable)| LayerDue {
                spatial: spatial as u8,
                droppable,
                protected_after: 0,
            })
            .collect()
    }

    #[test]
    fn the_kept_prefix_keeps_every_layer_that_cannot_drop_and_no_more_than_are_due() {
        // A key unit: nothing droppable, everything kept.
        assert_eq!(kept_prefix(&due(&[false, false, false]), 0), 3);
        // The base cannot drop: 0 still codes it.
        assert_eq!(kept_prefix(&due(&[false, true, true]), 0), 1);
        assert_eq!(kept_prefix(&due(&[false, true, true]), 2), 2);
        // A middle layer that cannot drop keeps the base under it.
        assert_eq!(kept_prefix(&due(&[true, false, true]), 0), 2);
        // Every layer droppable: the whole input may go.
        assert_eq!(kept_prefix(&due(&[true, true]), 0), 0);
        // An answer past the due layers is clamped to them.
        assert_eq!(kept_prefix(&due(&[true, true]), 7), 2);
    }
}
