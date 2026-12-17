from types import SimpleNamespace
from unittest.mock import patch

import core.window as game_window

from main import (
    ensure_bound_game_foreground,
    refresh_game_window,
    restore_game_foreground_after_pause,
    shutdown_bot,
    wait_for_web_resume,
)


class RecordingReporter:
    def __init__(self):
        self.updates = []

    def update(self, state, message, **values):
        self.updates.append((state, message, values))


class PausedLimits:
    def __init__(self, pause_values=None):
        self.pause_values = iter(pause_values) if pause_values is not None else None

    def pause_requested(self):
        if self.pause_values is None:
            return True
        return next(self.pause_values)

    @staticmethod
    def stop_requested():
        return False


def test_continue_already_read_by_another_poll_still_requests_scene_recheck():
    reporter = RecordingReporter()
    intervention = SimpleNamespace(poll=lambda _controller: False, latched=False,
                                   resume_scene_pending=True)
    bot = SimpleNamespace(hwnd=1234, gamepad=SimpleNamespace(), intervention=intervention)
    with patch("main.restore_game_foreground_after_pause", return_value=True) as restore:
        gate = wait_for_web_resume(PausedLimits([False, False]), reporter, bot)
    assert gate.resumed
    assert not intervention.resume_scene_pending
    assert bot._port_recheck_required
    assert reporter.updates[-1][2]["manual_intervention_active"] is False
    assert reporter.updates[-1][2]["movement_mode"] == "idle"
    restore.assert_called_once_with(bot, "网页点击继续")


def test_focus_failure_backs_off_and_never_reactivates_the_same_handle_twice():
    bot = SimpleNamespace(hwnd=1234)
    with (
        patch("main.time.monotonic", return_value=10.) as clock,
        patch("main.ensure_game_window_foreground", return_value=False) as focus,
        patch("main.refresh_game_window", return_value=True) as refresh,
    ):
        for stamp in (10, 10.25, 10.75, 11, 12, 13, 14, 16, 17, 24):
            clock.return_value = stamp
            assert not ensure_bound_game_foreground(bot)
        assert focus.call_count == refresh.call_count == 4
        assert bot._focus_retry_at == 25
        clock.return_value = 25
        focus.return_value = True
        assert ensure_bound_game_foreground(bot)
        assert bot._focus_retry_at == 0


def test_missing_game_window_during_pause_remains_recoverable():
    reporter = RecordingReporter()
    controller = SimpleNamespace(commands=[])
    intervention = SimpleNamespace(
        poll=lambda _controller, _now=None: False,
        latched=False,
        last_trigger="window_switch",
        resumed_from_web=False,
    )
    bot = SimpleNamespace(
        hwnd=1234,
        gamepad=controller,
        intervention=intervention,
    )

    with (
        patch("main.is_game_window_alive", return_value=False),
        patch("main.time.sleep", return_value=None),
        patch("main.restore_game_foreground_after_pause", return_value=True) as restore,
    ):
        resumed = wait_for_web_resume(
            PausedLimits([True, True, False]),
            reporter,
            bot,
        )

    assert resumed
    assert resumed.resumed
    restore.assert_called_once()
    assert controller.commands == []
    assert not any(state == "failed" for state, _message, _values in reporter.updates)
    assert any("任务已保留" in message for _state, message, _values in reporter.updates)


def test_transient_window_check_failure_resets_after_handle_recovers():
    reporter = RecordingReporter()
    bot = SimpleNamespace(hwnd=1234, gamepad=SimpleNamespace())

    with (
        patch("main.is_game_window_alive", side_effect=[False, True]),
        patch("main.time.monotonic", side_effect=[100.0, 104.9]),
        patch("main.time.sleep", return_value=None),
    ):
        resumed = wait_for_web_resume(
            PausedLimits([True, True, True, False]),
            reporter,
            bot,
        )

    assert resumed
    assert resumed.resumed
    assert reporter.updates[-1][0] == "preparing"


def test_clear_pause_gate_does_not_request_scene_recovery():
    reporter = RecordingReporter()
    bot = SimpleNamespace(hwnd=1234, gamepad=SimpleNamespace())

    resumed = wait_for_web_resume(
        PausedLimits([False]),
        reporter,
        bot,
    )

    assert resumed
    assert not resumed.resumed
    assert reporter.updates == []


def test_new_activity_during_focus_restore_keeps_pause_gate_closed():
    reporter = RecordingReporter()
    pause_values = [False, False, False, False]
    polls = iter([True, False, True, False])
    intervention = SimpleNamespace(
        poll=lambda _controller, _now=None: next(polls),
        latched=False,
        last_trigger="window_switch",
        resumed_from_web=False,
    )
    bot = SimpleNamespace(
        hwnd=1234,
        gamepad=SimpleNamespace(),
        intervention=intervention,
    )

    with (
        patch("main.restore_game_foreground_after_pause", side_effect=[False, True]) as restore,
        patch("main.time.sleep", return_value=None),
    ):
        resumed = wait_for_web_resume(
            PausedLimits(pause_values),
            reporter,
            bot,
        )

    assert resumed
    assert resumed.resumed
    assert restore.call_count == 2
    assert any("继续等待5秒静默" in message for _state, message, _values in reporter.updates)


def test_shutdown_with_stale_handle_closes_resources_without_game_input():
    class RecordingBot:
        hwnd = 1234

        def __init__(self):
            self.stop_calls = []

        def stop(self, *, release_input=True):
            self.stop_calls.append(release_input)

    bot = RecordingBot()
    with (
        patch("main.is_game_window_alive", return_value=False),
        patch("main.activate_window") as activate,
    ):
        shutdown_bot(bot)

    activate.assert_not_called()
    assert bot.stop_calls == [False]


def test_common_foreground_gate_never_focuses_or_maximizes_while_paused():
    intervention = SimpleNamespace(
        poll=lambda _controller, _now: True,
    )
    bot = SimpleNamespace(
        hwnd=1234,
        gamepad=SimpleNamespace(),
        intervention=intervention,
        mark_manual_pause=lambda: None,
    )
    with (
        patch("main.ensure_game_window_foreground") as focus,
        patch("main.maximize_game_window") as maximize,
        patch("main.find_game_window") as find_window,
    ):
        assert not ensure_bound_game_foreground(bot)
        assert not refresh_game_window(bot)

    focus.assert_not_called()
    maximize.assert_not_called()
    find_window.assert_not_called()


def test_shutdown_during_pause_never_focuses_game_window():
    stop_calls = []
    bot = SimpleNamespace(
        hwnd=1234,
        gamepad=SimpleNamespace(),
        intervention=SimpleNamespace(poll=lambda _controller, _now: True),
        mark_manual_pause=lambda: None,
        stop=lambda *, release_input=True: stop_calls.append(release_input),
    )
    with patch("main.ensure_game_window_foreground") as focus:
        shutdown_bot(bot)

    focus.assert_not_called()
    assert stop_calls == [False]


def test_low_level_pause_guard_blocks_every_window_side_effect():
    game_window.set_interaction_pause_guard(lambda: True)
    try:
        with (
            patch("core.window.is_game_window") as is_game,
            patch("core.window.activate_window") as activate,
            patch("core.window.ctypes.windll.user32.ShowWindow") as show,
            patch("core.window.ctypes.windll.user32.GetCursorPos") as cursor,
        ):
            assert not game_window.ensure_game_window_foreground(1234)
            assert not game_window.maximize_game_window(1234)
            assert not game_window.physical_click(100, 100, hwnd=1234)
            assert not game_window.physical_scroll(100, 100, 1, hwnd=1234)
            assert not game_window.window_message_click(1234, 100, 100)

        is_game.assert_not_called()
        activate.assert_not_called()
        show.assert_not_called()
        cursor.assert_not_called()
    finally:
        game_window.set_interaction_pause_guard(None)


def test_foreground_retry_stops_if_keyboard_pause_arrives_mid_operation():
    checks = iter([False, True])
    game_window.set_interaction_pause_guard(lambda: next(checks))
    try:
        with (
            patch("core.window.is_game_window", return_value=True),
            patch("core.window.activate_window") as activate,
        ):
            assert not game_window.ensure_game_window_foreground(1234)
        activate.assert_not_called()
    finally:
        game_window.set_interaction_pause_guard(None)


def test_pause_release_restores_foreground_only_after_gate_is_clear():
    paused = [True, False, False]
    bot = SimpleNamespace(
        hwnd=1234,
        gamepad=SimpleNamespace(),
        intervention=SimpleNamespace(
            poll=lambda _controller, _now: paused.pop(0)
        ),
        mark_manual_pause=lambda: None,
    )

    with patch("main.ensure_game_window_foreground", return_value=True) as focus:
        assert not restore_game_foreground_after_pause(bot, "自动暂停已解除")
        focus.assert_not_called()
        assert restore_game_foreground_after_pause(bot, "自动暂停已解除")

    focus.assert_called_once_with(1234)


def test_locked_desktop_skips_activation_attempts_and_logs_once(caplog):
    game_window._FOREGROUND_WARN_LAST.clear()
    try:
        with (
            patch("core.window.is_game_window", return_value=True),
            patch("core.window._foreground_matches", return_value=False),
            patch("core.window.input_desktop_locked", return_value=True),
            patch("core.window.activate_window") as activate,
            patch("core.window.time.sleep"),
            caplog.at_level("WARNING", logger="window"),
        ):
            assert not game_window.ensure_game_window_foreground(1234)
            assert not game_window.ensure_game_window_foreground(1234)
    finally:
        game_window._FOREGROUND_WARN_LAST.clear()
    activate.assert_not_called()
    locked = [record for record in caplog.records if "桌面已锁定" in record.getMessage()]
    assert len(locked) == 1


def test_hidden_window_foreground_warning_is_throttled(caplog):
    game_window._FOREGROUND_WARN_LAST.clear()
    try:
        with (
            patch("core.window.is_game_window", return_value=False),
            caplog.at_level("WARNING", logger="window"),
        ):
            assert not game_window.ensure_game_window_foreground(4321)
            assert not game_window.ensure_game_window_foreground(4321)
    finally:
        game_window._FOREGROUND_WARN_LAST.clear()
    hidden = [record for record in caplog.records if "目标窗口不是可见" in record.getMessage()]
    assert len(hidden) == 1


def test_pause_restore_failure_diagnostics_are_throttled(caplog):
    bot = SimpleNamespace(hwnd=1234, intervention=None)
    clock = [1000.0]
    with (
        patch("main.ensure_bound_game_foreground", return_value=False),
        patch("main._WINDOW_LOG_CLOCK", side_effect=lambda: clock[0]),
        caplog.at_level("INFO", logger="runner"),
    ):
        assert not restore_game_foreground_after_pause(bot, "测试恢复")
        clock[0] = 1002.0
        assert not restore_game_foreground_after_pause(bot, "测试恢复")
        clock[0] = 1035.0
        assert not restore_game_foreground_after_pause(bot, "测试恢复")
    attempts = [
        record for record in caplog.records
        if "尝试恢复《战舰世界》前台" in record.getMessage()
    ]
    failures = [
        record for record in caplog.records
        if "自动暂停已解除，但本次恢复游戏前台失败" in record.getMessage()
    ]
    assert len(attempts) == 2
    assert len(failures) == 2
