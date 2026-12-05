"""Login ads may surround the fixed daily reward and move their Esc badge."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from core.ocr import OcrToken
from core.overlay_hints import login_ad_escape_hint
from core.ui import ScreenState
from main import maybe_dismiss_login_ad, wait_for_recognized_screen


def token(text, x=500, y=300, confidence=.99):
    box = ((x, y), (x + 50, y), (x + 50, y + 20), (x, y + 20))
    return OcrToken(text, confidence, box)


def frame():
    return np.full((720, 1280, 3), 60, np.uint8)


@pytest.mark.parametrize("x,y", [(600, 100), (1050, 390), (240, 640)])
def test_login_ad_esc_can_be_anywhere_in_game_client(x, y):
    backend = SimpleNamespace(recognize=Mock(return_value=[token("ESC", x, y)]))
    point, records, safe = login_ad_escape_hint(frame(), backend)
    assert point == (x + 25, y + 10)
    assert safe and records[0]["box"][0] == [x, y]
    backend.recognize.assert_called_once()
    assert backend.recognize.call_args.args[0].shape == (720, 1280, 3)


@pytest.mark.parametrize("text", ["ESC 离开战斗", "ESC 菜单", "继续战斗", "每日奖励", "正在连接"])
def test_login_ad_esc_rejects_battle_and_reward_text(text):
    backend = SimpleNamespace(recognize=Mock(return_value=[token("ESC"), token(text, 700)]))
    point, _records, safe = login_ad_escape_hint(frame(), backend)
    assert point is None and not safe


def test_login_ad_esc_rejects_ambiguous_or_empty_ocr():
    backend = SimpleNamespace(recognize=Mock(return_value=[token("ESC"), token("ESC", 900)]))
    assert login_ad_escape_hint(frame(), backend)[2] is False
    backend.recognize.return_value = []
    assert login_ad_escape_hint(frame(), backend) == (None, [], False)


def make_bot(root):
    image = frame()
    backend = SimpleNamespace(recognize=Mock(return_value=[token("ESC", 850, 250)]),
                              execution_provider="test")
    bot = SimpleNamespace(
        hwnd=1, blockage_diagnostic_root=root,
        distance_reader=SimpleNamespace(backend=backend),
        gamepad=SimpleNamespace(escape=Mock()),
        vision=SimpleNamespace(grab=Mock(return_value=image),
                               has_numeric_battle_hud=Mock(return_value=False),
                               _is_port_ship_bar=Mock(return_value=False)),
    )
    return bot, image


def test_before_and_after_reward_each_allow_one_escape_and_keep_evidence(tmp_path):
    bot, image = make_bot(tmp_path)
    clock = [0.0]
    with (patch("main.operation_paused", return_value=False),
          patch("main.login_ad_game_foreground", return_value=True),
          patch("main.loading_start_action_visible", return_value=False),
          patch("main.classify_battle_continuity_screen", return_value=ScreenState.UNKNOWN),
          patch("main.time.monotonic", side_effect=lambda: clock[0])):
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
        clock[0] = 13.0
        assert maybe_dismiss_login_ad(bot, image, "before_reward")
        clock[0] = 60.0
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
        assert not maybe_dismiss_login_ad(bot, image, "after_reward")
        clock[0] = 73.0
        assert maybe_dismiss_login_ad(bot, image, "after_reward")
    assert bot.gamepad.escape.call_count == 2
    manifests = list(tmp_path.rglob("observations.jsonl"))
    assert len(manifests) == 2
    for path in manifests:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        before = next(row for row in rows if row["phase"] == "before")
        assert before["details"]["ocr_tokens"][0]["text"] == "ESC"
        assert before["details"]["ocr_elapsed_ms"] >= 0
        assert before["details"]["esc_hint"] == [875, 260]


def test_unknown_login_ad_recovers_to_port_without_clicking(tmp_path):
    bot, _image = make_bot(tmp_path)
    clock = [0.0]
    def classify(_bot, _image):
        return ScreenState.PORT if bot.gamepad.escape.called else ScreenState.UNKNOWN

    with (patch("main.operation_paused", return_value=False),
          patch("main.login_ad_game_foreground", return_value=True),
          patch("main.classify_battle_continuity_screen", side_effect=classify),
          patch("main.loading_start_action_visible", return_value=False),
          patch("main.port_subpage_title", return_value=None),
          patch("main.is_battle_survey_page", return_value=False),
          patch("main.in_battle_type_selector", return_value=False),
          patch("main.time.monotonic", side_effect=lambda: clock[0]),
          patch("main.time.sleep", side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds))):
        _image, state = wait_for_recognized_screen(
            bot, timeout=40, login_ad_stage="before_reward")
    assert state == ScreenState.PORT
    bot.gamepad.escape.assert_called_once()
    rows = [json.loads(line) for path in tmp_path.rglob("observations.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()]
    assert {row["phase"] for row in rows} >= {"before", "after", "result"}


def test_login_ad_does_not_act_without_foreground_or_on_known_scene(tmp_path):
    bot, image = make_bot(tmp_path)
    with (patch("main.operation_paused", return_value=False),
          patch("main.login_ad_game_foreground", return_value=False)):
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
    assert bot.gamepad.escape.call_count == 0
    assert not hasattr(bot, "_login_ad_episodes")


def test_login_ad_ocr_failure_never_authorizes_blind_escape(tmp_path):
    bot, image = make_bot(tmp_path)
    bot.distance_reader.backend.recognize.side_effect = RuntimeError("OCR offline")
    clock = [0.0]
    with (patch("main.operation_paused", return_value=False),
          patch("main.login_ad_game_foreground", return_value=True),
          patch("main.loading_start_action_visible", return_value=False),
          patch("main.time.monotonic", side_effect=lambda: clock[0])):
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
        clock[0] = 50.0
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
    bot.gamepad.escape.assert_not_called()


def test_stalled_unknown_page_without_esc_gets_only_one_bounded_attempt(tmp_path):
    bot, image = make_bot(tmp_path)
    bot.distance_reader.backend.recognize.return_value = [token("活动公告")]
    clock = [0.0]
    with (patch("main.operation_paused", return_value=False),
          patch("main.login_ad_game_foreground", return_value=True),
          patch("main.loading_start_action_visible", return_value=False),
          patch("main.classify_battle_continuity_screen", return_value=ScreenState.UNKNOWN),
          patch("main.time.monotonic", side_effect=lambda: clock[0])):
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
        clock[0] = 13.0
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
        clock[0] = 46.0
        assert maybe_dismiss_login_ad(bot, image, "before_reward")
        clock[0] = 100.0
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
    bot.gamepad.escape.assert_called_once()


def test_new_unknown_page_resets_stall_timer_before_fallback(tmp_path):
    bot, image = make_bot(tmp_path)
    backend = bot.distance_reader.backend
    backend.recognize.return_value = [token("活动公告")]
    clock = [0.0]
    with (patch("main.operation_paused", return_value=False),
          patch("main.login_ad_game_foreground", return_value=True),
          patch("main.loading_start_action_visible", return_value=False),
          patch("main.classify_battle_continuity_screen", return_value=ScreenState.UNKNOWN),
          patch("main.time.monotonic", side_effect=lambda: clock[0])):
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
        clock[0] = 13.0
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
        backend.recognize.return_value = [token("舰队新闻")]
        clock[0] = 46.0
        assert not maybe_dismiss_login_ad(bot, image, "before_reward")
        clock[0] = 92.0
        assert maybe_dismiss_login_ad(bot, image, "before_reward")
    bot.gamepad.escape.assert_called_once()


def test_known_battle_scene_never_enters_login_ad_recovery(tmp_path):
    bot, image = make_bot(tmp_path)
    with (patch("main.operation_paused", return_value=False),
          patch("main.login_ad_game_foreground", return_value=True),
          patch("main.classify_battle_continuity_screen", return_value=ScreenState.BATTLE),
          patch("main.port_subpage_title", return_value=None),
          patch("main.is_battle_survey_page", return_value=False),
          patch("main.in_battle_type_selector", return_value=False),
          patch("main.time.sleep")):
        _image, state = wait_for_recognized_screen(
            bot, timeout=3, login_ad_stage="before_reward")
    assert state == ScreenState.BATTLE
    bot.gamepad.escape.assert_not_called()
