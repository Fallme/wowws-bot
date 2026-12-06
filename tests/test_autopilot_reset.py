"""A reset must not stop the telegraph or demote a live native route."""
from tests.test_contact_trajectory_regression import native_bot


def test_reset_keeps_an_active_native_route_and_never_stops():
    bot, backend = native_bot()
    bot.opening_autopilot_active = True
    bot._native_autopilot_confirmed = True
    bot._native_slow = True
    backend.events.clear()
    notch_before = backend.actual_notch

    bot.reset(preserve_movement=True, preserve_static_map=True)

    assert bot.opening_autopilot_active
    assert bot._native_autopilot_confirmed
    assert bot._native_slow
    # No W/S telegraph thrash and no STOP command.
    assert backend.events == []
    assert backend.actual_notch == notch_before


def test_reset_without_a_route_still_stops():
    bot, backend = native_bot()
    bot.opening_autopilot_active = False
    backend.events.clear()

    bot.reset()

    assert not bot.opening_autopilot_active
    assert backend.actual_notch == 0
    assert ("tap", "s") in backend.events