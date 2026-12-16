//! Unit tests of the rate controller across a mid-stream target change
//! (`LevelEngine::reconfigure`): the queue carried into a smaller buffer.

use super::*;

#[test]
fn a_dropped_input_after_a_rate_cut_drains_the_carried_queue_without_an_overrun() {
    let mut cfg = RateControlConfig::new(124_000);
    cfg.strict_buffer = true;
    cfg.frame_drop = true;
    let mut r = controller_for(cfg).unwrap();
    r.select(true, 0, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.feedback(1_000);
    r.strict_occupancy = r.settings.capacity * 0.9;
    let queued = r.strict_occupancy;
    cfg.target_bps = 15_000;
    cfg.peak_bps = Some(15_000);
    r.reconfigure(cfg).unwrap();
    assert!(
        r.strict_occupancy > r.settings.capacity,
        "the queue is carried"
    );
    r.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    r.drop_frame();
    assert_eq!(r.stats().strict_overruns, 0, "nothing was sent");
    assert!(r.strict_occupancy < queued, "the carried queue drains");
}
