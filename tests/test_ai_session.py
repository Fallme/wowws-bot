"""AI takeover session: arm gate, command application and lease expiry."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

import core.ai_session as ai_module
from core.ai_session import AISession


class FakeGamepad:
    def __init__(self):
        self.moves = []
        self.calls = []

    def set_movement(self, throttle, rudder):
        self.moves.append((round(float(throttle), 3), round(float(rudder), 3)))

    def pause_automation(self):
        self.calls.append("pause")

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append(name)
            return True
        return record


def make_session(monkeypatch, tmp_path):
    monkeypatch.setattr(ai_module, "SESSION_PATH", tmp_path / "ai_session.json")
    gamepad = FakeGamepad()
    bot = SimpleNamespace(
        gamepad=gamepad,
        vision=SimpleNamespace(find_minimap=lambda image: image),
        intervention=SimpleNamespace(command_generation_paused=lambda: False),
        tick=7, _last_movement_mode="route_transit", last_movement_reason="",
    )
    session = AISession(bot, token="secret", port=0)
    analysis = SimpleNamespace(
        image=np.zeros((48, 64, 3), np.uint8), in_battle=True, ended=False,
        health=0.8, health_recognized=True, speed_knots=20.0,
        minimap_player_normalized=(0.4, 0.5), minimap_heading=(1.0, 0.0),
        enemies=[(10, 20)], minimap_contacts=[], nearest_enemy_normalized=(0.6, 0.5),
        minimap_distance_km=5.0, target_distance_km=5.0,
        capture_point_distance_km=2.0, inside_capture_point=False,
    )
    return session, bot, gamepad, analysis


def test_disarmed_session_never_owns_the_tick(monkeypatch, tmp_path):
    session, bot, gamepad, analysis = make_session(monkeypatch, tmp_path)
    assert session.tick(analysis, time.monotonic()) is False
    assert gamepad.moves == []
    result = session.submit("fire", {})
    assert result["ok"] is False and result["code"] == "not_armed"


def test_observe_only_publishes_state_without_driving(monkeypatch, tmp_path):
    session, bot, gamepad, analysis = make_session(monkeypatch, tmp_path)
    session.set_modes(observe=True, operate=False)
    assert session.tick(analysis, time.monotonic()) is False
    state = session.state()
    assert state["ship"] == [0.4, 0.5] and state["health"] == 0.8
    assert gamepad.moves == []


def test_armed_drive_is_clamped_and_renewed(monkeypatch, tmp_path):
    session, bot, gamepad, analysis = make_session(monkeypatch, tmp_path)
    session.set_modes(observe=True, operate=True)
    queued = session.submit("drive", {"throttle": 5, "rudder": -3, "hold_ms": 500})
    assert queued["ok"] is True
    now = time.monotonic()
    assert session.tick(analysis, now) is True
    assert session.tick(analysis, now + 0.1) is True
    assert gamepad.moves[-2:] == [(1.0, -1.0), (1.0, -1.0)]


def test_weapon_tools_are_dispatched(monkeypatch, tmp_path):
    session, bot, gamepad, analysis = make_session(monkeypatch, tmp_path)
    session.set_modes(observe=True, operate=True)
    session.submit("select_weapon", {"weapon": "torpedo"})
    session.submit("fire_torpedo", {})
    session.tick(analysis, time.monotonic())
    assert "torpedo" in gamepad.calls and "fire_torpedo" in gamepad.calls


def test_expired_lease_stops_the_ship_and_disarms(monkeypatch, tmp_path):
    session, bot, gamepad, analysis = make_session(monkeypatch, tmp_path)
    session.set_modes(observe=True, operate=True)
    base = time.monotonic()
    session.tick(analysis, base)
    assert session.operate is True
    session.tick(analysis, base + 10.0)  # stale: hold, centre rudder
    assert gamepad.moves[-1][1] == 0.0
    assert session.operate is True
    assert session.tick(analysis, base + 40.0) is False
    assert session.operate is False
    assert session.status()["fault"]


def test_manual_pause_releases_ai(monkeypatch, tmp_path):
    session, bot, gamepad, analysis = make_session(monkeypatch, tmp_path)
    bot.intervention = SimpleNamespace(command_generation_paused=lambda: True)
    session.set_modes(observe=True, operate=True)
    assert session.tick(analysis, time.monotonic()) is False
    assert session.operate is False
    assert "pause" in gamepad.calls


def test_screenshot_encodes_jpeg(monkeypatch, tmp_path):
    session, bot, gamepad, analysis = make_session(monkeypatch, tmp_path)
    session.set_modes(observe=True, operate=False)
    session.publish(analysis)
    data = session.screenshot("full", 32)
    assert data and data[:2] == b"\xff\xd8"


def test_combat_tick_bypasses_deterministic_rules_when_ai_operates(monkeypatch, tmp_path):
    from bot import BattleBot
    session, bot_ns, gamepad, analysis = make_session(monkeypatch, tmp_path)
    session.set_modes(observe=True, operate=True)
    import numpy as np
    from types import SimpleNamespace
    from core.ui import ScreenState

    bot = object.__new__(BattleBot)
    bot.ai = session
    session.bot = bot
    bot.tick = 1
    bot.hwnd = 1
    bot._ai_fast_logged = True
    bot._ended_state_streak = 0
    bot.last_analysis = None
    bot._unknown_since = None
    bot.vision = SimpleNamespace(
        grab=lambda *_a, **_k: np.zeros((720, 1280, 3), np.uint8),
        classify_screen=lambda _image: ScreenState.BATTLE,
    )
    bot.analyze = lambda: analysis
    bot._finish_tick = lambda _analysis: None
    bot._execute_rules = lambda *_args: pytest.fail("deterministic rules ran under AI control")
    assert BattleBot.combat_tick(bot) == "ai"


def test_fire_only_ai_does_not_force_stop_the_ship(monkeypatch, tmp_path):
    session, bot, gamepad, analysis = make_session(monkeypatch, tmp_path)
    session.set_modes(observe=True, operate=True)
    session.submit("fire", {})
    session.tick(analysis, time.monotonic())
    assert gamepad.moves == []
    assert "fire" in gamepad.calls


def test_ai_operate_skips_the_deterministic_opening_autopilot():
    from types import SimpleNamespace
    import main

    bot = SimpleNamespace(
        ai=SimpleNamespace(operate=True),
        gamepad=SimpleNamespace(toggle_tactical_map=lambda: None),
        vision=object(),
        enable_opening_autopilot=lambda *_args, **_kwargs: None,
    )
    assert main.configure_opening_autopilot(bot) is False


def test_ai_operate_skips_deterministic_analysis(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from core.ui import ScreenState
    from bot import BattleBot

    calls = []
    bot = object.__new__(BattleBot)
    bot.tick = 3
    bot.hwnd = 1
    bot._ai_fast_logged = False
    bot._ended_state_streak = 0
    bot.distance_reader = None
    bot.vision = SimpleNamespace(
        grab=lambda *_a, **_k: np.zeros((720, 1280, 3), np.uint8),
        classify_screen=lambda _image: ScreenState.BATTLE,
        read_health_fraction=lambda *_a, **_k: pytest.fail(
            "OCR ran under AI control"),
    )
    bot.ai = SimpleNamespace(
        operate=True, tick=lambda _analysis, _now: calls.append(1) or True)
    bot._finish_tick = lambda _analysis: None
    bot.analyze = lambda: pytest.fail("deterministic analysis ran under AI control")
    assert BattleBot.combat_tick(bot) == "ai"
    assert calls == [1]


def test_ai_operate_keeps_ocr_off_outside_battle_frames():
    import numpy as np
    from types import SimpleNamespace
    from core.ui import ScreenState
    from bot import BattleBot

    bot = object.__new__(BattleBot)
    bot.tick = 1
    bot.hwnd = 1
    bot._ai_fast_logged = True
    bot._ended_state_streak = 0
    bot._unknown_since = None
    bot._post_battle_grace_seconds = 99.0
    bot.last_movement_command = None
    bot.last_movement_reason = ""
    bot._last_movement_mode = "idle"
    bot.distance_reader = None
    bot.vision = SimpleNamespace(
        grab=lambda *_a, **_k: np.zeros((720, 1280, 3), np.uint8),
        classify_screen=lambda _image: ScreenState.PORT,
        read_health_fraction=lambda *_a, **_k: pytest.fail(
            "OCR ran under AI control"),
    )
    bot.ai = SimpleNamespace(operate=True, tick=lambda *_a: pytest.fail(
        "the operator ticked outside a battle frame"))
    bot.gamepad = SimpleNamespace(pause_automation=lambda: None)
    bot._finish_tick = lambda _analysis: None
    bot.analyze = lambda: pytest.fail("deterministic analysis ran under AI control")
    assert BattleBot.combat_tick(bot) == "waiting"
