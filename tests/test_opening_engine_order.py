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
