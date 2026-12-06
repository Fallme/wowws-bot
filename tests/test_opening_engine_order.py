from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import main
from core.vision import ScreenState


@pytest.mark.parametrize("orders,hp,paused,success,pulses", [
    ([4], 1., False, True, 0),
    ([0, 0, 4], 1., False, True, 1),
    ([0, 0, 0, 0], 1., False, False, 1),
    ([None] * 4, 1., False, False, 0),
    ([0], 0., False, False, 0),
    ([4], 0., False, False, 0),
    ([0], 1., True, False, 0),
])
def test_map_waits_for_visible_full_and_only_retries_w_once(monkeypatch, orders, hp, paused, success, pulses):
    view = object()
    bot = NS(hwnd=1, gamepad=Mock(), vision=NS(grab=Mock(return_value=view),
             read_engine_order=Mock(side_effect=orders), read_health_fraction=Mock(return_value=hp)))
    monkeypatch.setattr(main, "operation_paused", lambda _: paused)
    monkeypatch.setattr(main, "classify_battle_continuity_screen", lambda *_: ScreenState.BATTLE)
    monkeypatch.setattr(main.time, "sleep", lambda _: None)
    assert (main.verify_opening_engine(bot, view) is view) is success
    assert bot.gamepad.reassert_full_speed.call_count == pulses
    bot.gamepad.toggle_tactical_map.assert_not_called()


@pytest.mark.parametrize("order", [None, 0, 2, 4])
def test_reentering_setup_does_not_cancel_a_native_route(monkeypatch, order):
    bot = NS(hwnd=1, opening_autopilot_active=True, gamepad=Mock(), vision=NS(
             read_engine_order=Mock(return_value=order)), enable_opening_autopilot=Mock(),
             last_analysis=NS(image=object()))
    monkeypatch.setattr(main, "operation_paused", lambda _: False)
    normalize = Mock(return_value=True)
    monkeypatch.setattr(main, "normalize_tactical_map_overlay", normalize)
    assert not main.configure_opening_autopilot(bot)
    assert bot.opening_autopilot_active
    assert not bot.gamepad.mock_calls
    normalize.assert_not_called()

@pytest.mark.parametrize("mode_order,observed,expected", [
    (3, 0, ["w"] * 3), (3, 3, []), (3, 4, ["s"]), (4, 3, ["w"] * 8),
])
def test_first_visible_telegraph_sets_mode_order_once(monkeypatch, mode_order, observed, expected):
    from core.keyboard import KeyboardController
    device = Mock()
    bot = NS(opening_order=mode_order, gamepad=KeyboardController(device),
             vision=NS(read_engine_order=lambda _: observed))
    monkeypatch.setattr(main, "operation_paused", lambda _: False)
    monkeypatch.setattr(main, "loading_start_confirmed", lambda *_: False)
    main.prime_visible_opening_order(bot, object())
    main.prime_visible_opening_order(bot, object())
    assert [args[0][0] for args in device.tap.call_args_list] == expected
    assert bot._opening_motion_prestarted
