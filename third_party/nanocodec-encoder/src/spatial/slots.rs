//! Reference slots of spatial streams: each layer's temporal slots, the
//! inter-layer scratch slot, the high-quality slots, the decoder pool, and
//! slot-mask shifts.

use super::{InterLayerMode, SLOTS_PER_SPATIAL_LAYER};
use crate::structure::{ContextLink, FrameReferences};
use nc_analysis::link::{MAX_REFERENCE_SLOTS, ReferenceLink, SlotMask};

/// First temporal slot offset (`2 * spatial_id`) for `spatial_id` (`0..=2`).
#[must_use]
pub const fn layer_slot_offset(spatial_id: u8) -> usize {
    (spatial_id as usize) * SLOTS_PER_SPATIAL_LAYER
}

/// Temporal DPB slot mask (`{2 * spatial_id, 2 * spatial_id + 1}`) for `spatial_id`.
#[must_use]
pub const fn layer_temporal_slots(spatial_id: u8) -> SlotMask {
    SlotMask(0b11 << layer_slot_offset(spatial_id))
}

/// Scratch DPB slot refreshed by a disposable (`T2`) picture on `lower_spatial_id`
/// (`< num_layers - 1`) so `lower_spatial_id + 1` can predict from it without
/// overwriting `lower_spatial_id`'s `T0`/`T1` slots: the slots after every
/// layer's temporal pair (`4` in 2-layer; `6, 7` in 3-layer).
#[must_use]
pub const fn inter_layer_scratch_slot(num_layers: u8, lower_spatial_id: u8) -> usize {
    (num_layers as usize) * SLOTS_PER_SPATIAL_LAYER + (lower_spatial_id as usize)
}

/// Total active DPB slots needed by `num_layers` spatial SVC under `inter_layer`:
/// `5` / `8` in full SVC ([`InterLayerMode::On`], a temporal pair per layer plus
/// a scratch slot per step), and `4` / `6` in [`InterLayerMode::KeyOnly`] or
/// [`InterLayerMode::Off`] (no scratch slots needed on non-key `T2` frames).
#[must_use]
pub const fn spatial_pool_slots(num_layers: u8, inter_layer: InterLayerMode) -> usize {
    let temporal = (num_layers as usize) * SLOTS_PER_SPATIAL_LAYER;
    if inter_layer.active_on_inter_unit() {
        temporal + (num_layers.saturating_sub(1) as usize)
    } else {
        temporal
    }
}

/// First reference slot belonging to the base spatial layer (`spatial_id = 0`).
pub const BASE_SLOT_OFFSET: usize = layer_slot_offset(0);

/// Reference slots used by the base spatial layer's temporal hierarchy (`0, 1`).
pub const BASE_TEMPORAL_SLOTS: SlotMask = layer_temporal_slots(0);

/// Reference slots used by the first enhancement layer's temporal hierarchy (`2, 3`).
pub const ENHANCEMENT_TEMPORAL_SLOTS: SlotMask = layer_temporal_slots(1);

/// Reference slots used by the top enhancement layer of three (`4, 5`).
pub const TOP_ENHANCEMENT_TEMPORAL_SLOTS: SlotMask = layer_temporal_slots(2);

/// Two-layer scratch slot refreshed by a non-reference `S0` picture when `S1` predicts from it.
pub const INTER_LAYER_SCRATCH_SLOT: usize = inter_layer_scratch_slot(2, 0);

/// Mask containing only [`INTER_LAYER_SCRATCH_SLOT`].
pub const INTER_LAYER_SCRATCH_MASK: SlotMask = SlotMask(1 << INTER_LAYER_SCRATCH_SLOT);

/// Active reference-pool slots kept by two-layer full spatial SVC (`0..=4`).
pub const SPATIAL_POOL_SLOTS: usize = spatial_pool_slots(2, InterLayerMode::On);

/// Dedicated DPB slot for `S0`'s high-quality second reference (`structure.unified`) in 2-layer SVC.
const TWO_LAYER_S0_HQ_SLOT: usize = 6;

/// Dedicated DPB slot for `S1`'s high-quality second reference (`structure.unified`) in 2-layer K-SVC.
const TWO_LAYER_S1_HQ_SLOT: usize = 7;

/// Unused `S0` `T1` temporal slot repurposed as `S0`'s HQ slot in `L3T1_KEY` (`temporal_layers == 1`).
const THREE_LAYER_T1_S0_KEY_HQ_SLOT: usize = 1;

/// First free DPB slot above 3-layer temporal pairs (`0..=5`) when not taken by `T2` scratch.
const THREE_LAYER_HQ_SLOT_A: usize = 6;

/// Second free DPB slot above 3-layer temporal pairs (`0..=5`) when not taken by `T2` scratch.
const THREE_LAYER_HQ_SLOT_B: usize = 7;

/// Dedicated same-layer high-quality DPB slot (`0..8`) available to `spatial_id`
/// for `structure.unified` without colliding with any layer's temporal hierarchy
/// or disposable `T2` inter-layer scratch (`inter_layer_scratch_slot`).
#[must_use]
pub const fn spatial_hq_slot(
    num_layers: u8,
    temporal_layers: u8,
    inter_layer: InterLayerMode,
    spatial_id: u8,
) -> Option<usize> {
    if spatial_id >= num_layers || (spatial_id > 0 && inter_layer.active_on_inter_unit()) {
        return None;
    }
    match (num_layers, spatial_id) {
        (2, 0) => Some(TWO_LAYER_S0_HQ_SLOT),
        (2, 1) => Some(TWO_LAYER_S1_HQ_SLOT),
        (3, 0) if temporal_layers == 1 => {
            if inter_layer.active_on_inter_unit() {
                Some(THREE_LAYER_HQ_SLOT_A)
            } else {
                Some(THREE_LAYER_T1_S0_KEY_HQ_SLOT)
            }
        }
        (3, 1) => Some(THREE_LAYER_HQ_SLOT_A),
        (3, 2) => Some(THREE_LAYER_HQ_SLOT_B),
        _ => None,
    }
}

pub(super) fn shift_mask(mask: SlotMask, offset: usize) -> SlotMask {
    SlotMask(mask.0 << offset)
}

pub(super) fn shift_references(refs: FrameReferences, offset: usize) -> FrameReferences {
    FrameReferences {
        position: refs.position,
        reference: ReferenceLink {
            slot: refs.reference.slot + offset,
            distance: refs.reference.distance,
        },
        refresh: shift_mask(refs.refresh, offset),
        secondary: refs.secondary.map(|s| ReferenceLink {
            slot: s.slot + offset,
            distance: s.distance,
        }),
        context: ContextLink::PRIMARY,
    }
}

pub(super) fn first_slot(mask: SlotMask) -> Option<usize> {
    (0..MAX_REFERENCE_SLOTS).find(|&slot| mask.contains(slot))
}
