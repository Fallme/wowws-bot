"""September 21: live battle mistaken for loading/port blocks all driving."""
import time
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import main
from core.battle_phase import BattlePhase, BattlePhaseTracker
from core.ui import ScreenState
from core.vision import Vision


@pytest.mark.parametrize("tokens", [[], None, [SimpleNamespace(text="")]])
@pytest.mark.parametrize("hud", [True, False])
def test_empty_ocr_never_confirms_start_action(tokens, hud):
    bot = SimpleNamespace(
        vision=SimpleNamespace(_has_loading_start_action=lambda _: True,
                               _has_battle_hud=lambda _: hud),
        distance_reader=SimpleNamespace(backend=SimpleNamespace(recognize=lambda _: tokens)),
    )
    assert not main.loading_start_confirmed(bot, np.zeros((90, 160, 3), np.uint8))


@pytest.mark.parametrize("backend", [None, SimpleNamespace(recognize=Mock(side_effect=RuntimeError("OCR unavailable")))])
def test_unavailable_ocr_never_confirms_start_action(backend):
    bot = SimpleNamespace(vision=SimpleNamespace(_has_loading_start_action=lambda _: True),
                          distance_reader=SimpleNamespace(backend=backend))
    assert not main.loading_start_confirmed(bot, np.zeros((90, 160, 3), np.uint8))


def test_unreadable_false_button_does_not_reset_active_phase():
    bot = SimpleNamespace(vision=SimpleNamespace(
        classify_screen=lambda _: ScreenState.LOADING,
        _has_loading_start_action=lambda _: True, _has_battle_hud=lambda _: True,
        read_battle_clock_seconds=lambda *_: 1198,
    ), distance_reader=SimpleNamespace(backend=SimpleNamespace(recognize=lambda _: [])))
    tracker = bot._battle_phase_tracker = BattlePhaseTracker()
    tracker.observe(ScreenState.BATTLE, 1200, 0)
    tracker.observe(ScreenState.BATTLE, 1199, 1)
    frame = np.zeros((90, 160, 3), np.uint8)
    state = main.classify_battle_continuity_screen(bot, frame)
    assert state == ScreenState.BATTLE
    assert main.observe_battle_phase(bot, frame, state) == BattlePhase.ACTIVE


def test_port_veto_is_overridden_only_by_independent_hud_proof(monkeypatch):
    image = cv2.imread("tests/fixtures/battle_port_color_conflict.png")
    vision = Vision()
    assert vision.classify_screen(image) == ScreenState.PORT
    assert not vision._has_battle_hud(image)
    assert vision._has_battle_hud_layout(image)
    monkeypatch.setattr(vision, "has_measured_battle_hud", lambda *_: False)
    # Keep this regression deterministic: exercise actual geometry, control
    # flow and separate OCR values without initializing an inference provider.
    monkeypatch.setattr(vision, "read_battle_clock_seconds", lambda *_: 883)
    monkeypatch.setattr(vision, "read_health_fraction", lambda *_: 0.98)
    bot = SimpleNamespace(vision=vision,
        distance_reader=SimpleNamespace(backend=SimpleNamespace(recognize=lambda _: [])))
    assert main.classify_battle_continuity_screen(bot, image) == ScreenState.BATTLE
    monkeypatch.setattr(vision, "read_health_fraction", lambda *_: None)
    assert main.classify_battle_continuity_screen(bot, image) == ScreenState.PORT


@pytest.mark.parametrize("clock,health", [(None, 1.0), (1199, None)])
def test_port_recovery_requires_both_numeric_anchors(monkeypatch, clock, health):
    image = cv2.imread("tests/fixtures/battle_port_color_conflict.png")
    vision = Vision()
    monkeypatch.setattr(vision, "read_battle_clock_seconds", lambda *_: clock)
    monkeypatch.setattr(vision, "read_health_fraction", lambda *_: health)
    assert not vision.has_numeric_battle_hud(image, object())


def test_cold_recovery_conflicting_port_without_readable_player_arrow(monkeypatch):
    image = cv2.imread("tests/fixtures/battle_port_color_conflict.png")
    vision = Vision()
    monkeypatch.setattr(vision, "grab", lambda *args, **kwargs: image)
    monkeypatch.setattr(vision, "find_player_pose_on_minimap", lambda *_: None)
    monkeypatch.setattr(vision, "has_measured_battle_hud", lambda *_: False)
    monkeypatch.setattr(vision, "read_battle_clock_seconds", lambda *_: 883)
    monkeypatch.setattr(vision, "read_health_fraction", lambda *_: 0.98)
    monkeypatch.setattr(main, "port_battle_action_point", lambda *_: None)
    monkeypatch.setattr(main, "is_battle_survey_page", lambda *args, **kwargs: False)
    monkeypatch.setattr(main.time, "sleep", lambda *_: None)
    bot = SimpleNamespace(hwnd=1, vision=vision,
        distance_reader=SimpleNamespace(backend=SimpleNamespace(recognize=lambda _: [])))
    assert main.recover_current_scene(bot, attempts=2, stable_frames=2) == ScreenState.BATTLE


@pytest.mark.parametrize("size", [(1920, 1080), (2560, 1440), (3840, 2160)])
def test_measured_hud_resolves_port_colour_conflict_without_numeric_ocr(size):
    image = cv2.imread("tests/fixtures/battle_low_contrast_1440.png")
    frame = cv2.resize(image, size, interpolation=cv2.INTER_AREA if size[0] < 2560 else cv2.INTER_LINEAR)
    vision = Vision()
    assert vision.classify_screen(frame) == ScreenState.PORT
    bot = SimpleNamespace(vision=vision,
        distance_reader=SimpleNamespace(backend=SimpleNamespace(recognize=lambda _: [])))
    assert main.classify_battle_continuity_screen(bot, frame) == ScreenState.BATTLE


def test_confirmed_port_action_vetoes_numeric_hud_conflict(monkeypatch):
    image = cv2.imread("tests/fixtures/battle_port_color_conflict.png")
    vision = Vision()
    monkeypatch.setattr(vision, "read_battle_clock_seconds", lambda *_: 883)
    monkeypatch.setattr(vision, "read_health_fraction", lambda *_: 0.98)
    monkeypatch.setattr(main, "port_battle_action_point", lambda *_: (100, 100))
    bot = SimpleNamespace(vision=vision,
        distance_reader=SimpleNamespace(backend=SimpleNamespace(recognize=lambda _: [])))
    assert main.classify_battle_continuity_screen(bot, image) == ScreenState.PORT


def test_4k_port_with_lost_carousel_votes_uses_join_label(monkeypatch):
    image = cv2.imread("tests/fixtures/port_ship_selected.png")
    frame = cv2.resize(image, (3840, 2160))
    vision = Vision()
    assert vision.classify_screen(frame) == ScreenState.BATTLE
    monkeypatch.setattr(main, "port_battle_action_point", lambda *_: (1920, 35))
    bot = SimpleNamespace(vision=vision,
        distance_reader=SimpleNamespace(backend=SimpleNamespace(recognize=lambda _: [])))
    assert main.classify_battle_continuity_screen(bot, frame) == ScreenState.PORT


def unconfirmed_battle_bot():
    return SimpleNamespace(
        hwnd=1,
        vision=SimpleNamespace(
            grab=lambda *args, **kwargs: np.zeros((90, 160, 3), np.uint8),
            read_battle_clock_seconds=lambda *_: None,
        ),
        distance_reader=SimpleNamespace(
            backend=SimpleNamespace(recognize=lambda _: []),
        ),
        gamepad=SimpleNamespace(escape=Mock()),
        intervention=None,
        strategy={},
        _battle_phase_unconfirmed_since=None,
        _battle_phase_escape_attempts=0,
    )


@pytest.fixture
def unconfirmed_battle_environment(monkeypatch):
    monkeypatch.setattr(main, "ensure_bound_game_foreground", lambda bot: True)
    monkeypatch.setattr(main, "normalize_tactical_map_overlay", lambda bot: True)
    monkeypatch.setattr(
        main, "classify_battle_continuity_screen",
        lambda bot, image: ScreenState.BATTLE,
    )
    monkeypatch.setattr(main, "loading_start_confirmed", lambda bot, image: False)
    monkeypatch.setattr(main, "acknowledge_automation_input", lambda bot: None)


def test_unconfirmed_battle_with_corner_hint_escapes_after_timeout(
    monkeypatch, unconfirmed_battle_environment,
):
    bot = unconfirmed_battle_bot()
    bot._battle_phase_unconfirmed_since = time.monotonic() - 30
    monkeypatch.setattr(main, "observe_battle_phase", lambda *args: BattlePhase.UNKNOWN)
    monkeypatch.setattr(main, "recovery_escape_hint", lambda *args: (100, 20))

    assert main.run_battle(bot) == "resume_state"
    bot.gamepad.escape.assert_called_once()
    assert bot._battle_phase_escape_attempts == 1


def test_unconfirmed_battle_without_verified_hint_never_escapes(
    monkeypatch, unconfirmed_battle_environment,
):
    bot = unconfirmed_battle_bot()
    bot._battle_phase_unconfirmed_since = time.monotonic() - 30
    monkeypatch.setattr(main, "observe_battle_phase", lambda *args: BattlePhase.UNKNOWN)
    monkeypatch.setattr(main, "recovery_escape_hint", lambda *args: None)

    assert main.run_battle(bot) == "resume_state"
    bot.gamepad.escape.assert_not_called()
    assert bot._battle_phase_escape_attempts == 0


def test_legitimate_preparation_countdown_never_escapes(
    monkeypatch, unconfirmed_battle_environment,
):
    bot = unconfirmed_battle_bot()
    bot._battle_phase_unconfirmed_since = time.monotonic() - 30
    monkeypatch.setattr(main, "observe_battle_phase", lambda *args: BattlePhase.PREPARING)
    monkeypatch.setattr(main, "recovery_escape_hint", lambda *args: (100, 20))

    assert main.run_battle(bot) == "resume_state"
    bot.gamepad.escape.assert_not_called()
    assert bot._battle_phase_unconfirmed_since is None
