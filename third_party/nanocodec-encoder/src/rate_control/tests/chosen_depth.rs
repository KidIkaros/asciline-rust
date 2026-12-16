//! Unit tests of the cadence depth's one owner: the measured inheritance
//! raises the strength only where no depth was chosen
//! (`LevelEngine::cadence_strength_at`).

use super::*;

#[test]
fn a_chosen_depth_is_not_raised_by_the_inheritance() {
    let mut r = controller(200_000);
    let inherited = Some(1.35);
    let own = r.cadence_strength_at(&HINT, None);
    assert!(own < 1.35, "{own}");
    // Configured: the inheritance sets the strength where it is stronger.
    assert!((r.cadence_strength_at(&HINT, inherited) - 1.35).abs() < 1e-12);
    // A forced or learned depth is the whole depth.
    r.set_depth_scale(1.5, true);
    assert!((r.cadence_strength_at(&HINT, inherited) - own).abs() < 1e-12);
    // Back to the configured depth: the inheritance holds again.
    r.set_depth_scale(1., false);
    assert!((r.cadence_strength_at(&HINT, inherited) - 1.35).abs() < 1e-12);
}
