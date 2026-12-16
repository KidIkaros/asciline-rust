//! Tests for selector 5 burst fitting and funded reference allocation.

use super::*;

#[test]
fn an_ordinary_packet_fits_its_allowance_without_moving_the_inter_level() {
    let mut rc = controller_with(300_000, &[("rate.recode_overflow", 1.4)]);
    rc.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    rc.current = 20;
    let level = rc.last_inter_quantizer;
    let limit = rc.channel_drain() * crate::rate_control::rtc::MAX_INTER_DRAINS;
    assert!(rc.recode_room() > limit);
    let fitted = rc.fit_inter_packet(Some(2. * limit), 2.4, 0.).unwrap();
    assert_eq!(rc.recode_room(), limit);
    assert!(rc.current > 20);
    assert_eq!(rc.last_inter_quantizer, level);
    assert!(fitted < 2. * limit);
    rc.feedback(fitted as u64);

    rc.select(true, 2, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    assert!(rc.coding.picture_limit.is_none());
}

#[test]
fn reusable_reference_credit_is_bounded_by_the_ledger_and_picture_allowance() {
    let mut rc = controller_with(300_000, &[("rate.recode_overflow", 1.4)]);
    rc.select(false, 1, HINT, LayerPosition::FLAT, &LayerShare::WHOLE);
    let ordinary = rc.channel_drain() * crate::rate_control::rtc::MAX_INTER_DRAINS;
    let target_fullness = rc.settings.capacity / 2. + rc.scheduled_key_debt;
    rc.debit = 0.;
    rc.fullness = target_fullness + ordinary;
    rc.fit_inter_packet(None, 2.4, 1.);
    assert_eq!(rc.coding.picture_limit, Some(ordinary));

    rc.fullness = target_fullness - ordinary;
    rc.fit_inter_packet(None, 2.4, 0.5);
    assert_eq!(rc.coding.picture_limit, Some(1.5 * ordinary));
    rc.fit_inter_packet(None, 2.4, 0.);
    assert_eq!(rc.coding.picture_limit, Some(ordinary));

    rc.fullness = target_fullness - 3. * ordinary;
    rc.fit_inter_packet(None, 2.4, 1.);
    assert_eq!(rc.coding.picture_limit, Some(2. * ordinary));
}
