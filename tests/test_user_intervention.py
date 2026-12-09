import time

import pytest
from types import SimpleNamespace

from core.intervention import UserInterventionMonitor, _keyboard_activity


def test_keyboard_activity_ignores_held_high_bit_without_new_transition(monkeypatch):
    class User32:
        @staticmethod
        def GetAsyncKeyState(_virtual_key):
            return 0x8000

    monkeypatch.setattr("core.intervention.ctypes.windll.user32", User32())

    assert not _keyboard_activity()


def test_foreground_user_input_pauses_for_configured_window():
    ticks = iter([100, 200, 200])
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=4,
        input_tick_reader=lambda: next(ticks),
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(last_injected_tick_ms=5000)

    monitor.reset()
    assert monitor.poll(controller, now=10)
    assert monitor.poll(controller, now=13)


def test_automation_tick_is_ignored_but_background_keyboard_still_pauses():
    current = [100]
    foreground = [7]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=4,
        input_tick_reader=lambda: current[0],
        foreground_reader=lambda: foreground[0],
    )
    controller = SimpleNamespace(last_injected_tick_ms=200)
    monitor.reset()

    current[0] = 200
    assert not monitor.poll(controller, now=10)

    controller.last_injected_tick_ms = 9000
    current[0] = 800
    foreground[0] = 9
    assert monitor.poll(controller, now=11)


def test_delayed_focus_injection_is_not_user_intervention():
    current = [1000]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=4,
        input_tick_reader=lambda: current[0],
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(last_injected_tick_ms=1300)
    monitor.reset()

    # A just-injected key can reach GetLastInputInfo shortly before the
    # backend records its marker.
    current[0] = 1185
    assert not monitor.poll(controller, now=10)


def test_input_outside_automation_window_still_pauses():
    current = [1000]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=4,
        input_tick_reader=lambda: current[0],
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(last_injected_tick_ms=2000)
    monitor.reset()

    current[0] = 1100
    assert monitor.poll(controller, now=10)


def test_mouse_input_never_pauses_automation():
    current = [1000]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        input_tick_reader=lambda: current[0],
        keyboard_activity_reader=lambda: False,
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    current[0] = 1100
    assert not monitor.poll(controller, now=10)
    assert not monitor.latched


def test_web_pause_latches_immediately_until_resume(tmp_path):
    current = [100]
    pause_path = tmp_path / "pause.request"
    resume_path = tmp_path / "resume.request"
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        latch_seconds=15,
        pause_path=pause_path,
        resume_path=resume_path,
        input_tick_reader=lambda: current[0],
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    pause_path.write_text("pause", encoding="utf-8")
    assert monitor.poll(controller, now=10)
    assert monitor.latched
    assert monitor.web_paused

    pause_path.unlink()
    resume_path.write_text("resume", encoding="utf-8")
    assert not monitor.poll(controller, now=11)
    assert monitor.resumed_from_web


def test_pause_state_can_be_checked_without_consuming_resume(tmp_path):
    pause_path = tmp_path / "pause.request"
    resume_path = tmp_path / "resume.request"
    monitor = UserInterventionMonitor(
        7,
        pause_path=pause_path,
        resume_path=resume_path,
        input_tick_reader=lambda: 100,
        foreground_reader=lambda: 7,
    )
    monitor.reset()

    pause_path.write_text("pause", encoding="utf-8")
    assert monitor.command_generation_paused(now=10)
    pause_path.unlink()
    resume_path.write_text("resume", encoding="utf-8")
    assert not monitor.command_generation_paused(now=10)
    assert resume_path.exists()


def test_continuous_user_input_latches_until_web_resume(tmp_path):
    current = [100]
    resume_path = tmp_path / "resume.request"
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        latch_seconds=15,
        resume_path=resume_path,
        input_tick_reader=lambda: current[0],
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    for now in (10, 15, 20, 25):
        current[0] += 10
        assert monitor.poll(controller, now=now)
    assert monitor.latched
    assert monitor.poll(controller, now=40)

    resume_path.write_text("resume", encoding="utf-8")
    assert not monitor.poll(controller, now=41)
    assert monitor.resumed_from_web
    assert not monitor.latched


def test_short_user_input_resumes_automatically_after_five_seconds():
    current = [100]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        latch_seconds=15,
        input_tick_reader=lambda: current[0],
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    current[0] = 110
    assert monitor.poll(controller, now=10)
    assert not monitor.poll(controller, now=15.1)
    assert not monitor.latched


def test_automation_ack_drains_old_key_before_later_mouse_movement():
    current = [1000]
    keyboard_transitions = iter([False, True, False])
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        input_tick_reader=lambda: current[0],
        keyboard_activity_reader=lambda: next(keyboard_transitions),
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(last_injected_tick_ms=1100)
    monitor.reset()

    # A known automated M press leaves one keyboard transition pending.
    current[0] = 1100
    monitor.acknowledge_automation(controller)

    # The subsequent cursor warp changes LASTINPUTINFO but is mouse-only and
    # must not inherit the old M transition or pause the task.
    current[0] = 1400
    assert not monitor.poll(controller, now=10)
    assert not monitor.latched


def test_switching_away_from_game_pauses_before_focus_can_be_stolen_back():
    current_tick = [100]
    foreground = [7]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        latch_seconds=20,
        input_tick_reader=lambda: current_tick[0],
        keyboard_activity_reader=lambda: False,
        foreground_reader=lambda: foreground[0],
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    assert not monitor.poll(controller, now=10)
    foreground[0] = 99
    assert monitor.poll(controller, now=10.1)
    assert monitor.pause_until == 15.1
    assert monitor.poll(controller, now=15.0)
    assert not monitor.poll(controller, now=15.2)


def test_same_process_render_child_is_not_treated_as_window_switch():
    current_tick = [100]
    foreground = [7]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        input_tick_reader=lambda: current_tick[0],
        keyboard_activity_reader=lambda: False,
        foreground_reader=lambda: foreground[0],
        foreground_matcher=lambda target, current: target == 7
        and current in {7, 8},
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    foreground[0] = 8
    current_tick[0] += 10
    assert not monitor.poll(controller, now=10)
    assert monitor.last_trigger == ""

    foreground[0] = 99
    assert monitor.poll(controller, now=10.1)
    assert monitor.last_trigger == "window_switch"


def test_mouse_activity_after_switching_away_does_not_extend_the_pause():
    current_tick = [100]
    foreground = [7]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        latch_seconds=20,
        input_tick_reader=lambda: current_tick[0],
        keyboard_activity_reader=lambda: False,
        foreground_reader=lambda: foreground[0],
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    foreground[0] = 99
    assert monitor.poll(controller, now=10)
    assert monitor.last_trigger == "window_switch"

    # Mouse-only use in the other window does not extend or latch the pause.
    current_tick[0] += 10
    assert monitor.poll(controller, now=14.0)
    assert monitor.pause_until == 15.0
    for now in (18.0, 22.0):
        current_tick[0] += 10
        assert not monitor.poll(controller, now=now)
    assert not monitor.latched


def test_long_background_pause_requires_explicit_continue(tmp_path):
    current_tick = [100]
    foreground = [7]
    resume_path = tmp_path / "resume.request"
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        latch_seconds=10,
        resume_path=resume_path,
        input_tick_reader=lambda: current_tick[0],
        keyboard_activity_reader=lambda: True,
        foreground_reader=lambda: foreground[0],
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    foreground[0] = 99
    current_tick[0] += 10
    assert monitor.poll(controller, now=10)
    for now in (15, 20, 25):
        current_tick[0] += 10
        assert monitor.poll(controller, now=now)
    assert monitor.latched

    # Returning to the game and staying quiet no longer clears a forced
    # pause: only an explicit Continue request does.
    foreground[0] = 7
    current_tick[0] += 10
    assert monitor.poll(controller, now=26)
    assert monitor.latched
    assert monitor.poll(controller, now=40)

    resume_path.write_text("resume", encoding="utf-8")
    assert not monitor.poll(controller, now=41)
    assert monitor.resumed_from_web
    assert not monitor.latched


def test_any_tick_from_a_long_automation_batch_is_not_user_input():
    current_tick = [1000]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        input_tick_reader=lambda: current_tick[0],
        keyboard_activity_reader=lambda: True,
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(
        last_injected_tick_ms=1400,
        recent_injected_key_ticks_ms=(1100, 1200, 1300, 1400),
    )
    monitor.reset()

    current_tick[0] = 1200
    assert not monitor.poll(controller, now=10)
    assert not monitor.latched


def test_mouse_activity_inside_game_still_does_not_extend_expired_keyboard_pause():
    current_tick = [100]
    foreground = [7]
    keyboard = [False]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        latch_seconds=20,
        input_tick_reader=lambda: current_tick[0],
        keyboard_activity_reader=lambda: keyboard[0],
        foreground_reader=lambda: foreground[0],
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    keyboard[0] = True
    current_tick[0] = 110
    assert monitor.poll(controller, now=10)
    keyboard[0] = False
    current_tick[0] = 120
    assert not monitor.poll(controller, now=15.1)
    assert not monitor.latched


def test_initial_non_game_foreground_does_not_block_startup_focus():
    monitor = UserInterventionMonitor(
        7,
        input_tick_reader=lambda: 100,
        keyboard_activity_reader=lambda: False,
        foreground_reader=lambda: 99,
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    assert not monitor.poll(controller, now=10)


def test_panel_used_for_continue_does_not_repause_immediately(tmp_path, monkeypatch):
    monkeypatch.setattr("core.intervention._is_browser_window",
                        lambda hwnd: int(hwnd or 0) == 42)
    foreground = [7]
    resume_path = tmp_path / "resume.request"
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        resume_path=resume_path,
        input_tick_reader=lambda: 100,
        keyboard_activity_reader=lambda: False,
        foreground_reader=lambda: foreground[0],
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    # The player clicks Continue with the control panel in front.
    foreground[0] = 42
    resume_path.write_text("resume", encoding="utf-8")
    assert not monitor.poll(controller, now=10)
    assert monitor.resumed_from_web

    # The bot raises the game, then the player glances back at that panel.
    foreground[0] = 7
    assert not monitor.poll(controller, now=11)
    foreground[0] = 42
    assert not monitor.poll(controller, now=12)
    assert not monitor.latched

    # Another window is still a real takeover.
    foreground[0] = 7
    assert not monitor.poll(controller, now=13)
    foreground[0] = 43
    assert monitor.poll(controller, now=14)


def test_panel_continue_exception_expires(tmp_path):
    foreground = [42]
    resume_path = tmp_path / "resume.request"
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        resume_path=resume_path,
        input_tick_reader=lambda: 100,
        keyboard_activity_reader=lambda: False,
        foreground_reader=lambda: foreground[0],
    )
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    monitor.reset()

    resume_path.write_text("resume", encoding="utf-8")
    assert not monitor.poll(controller, now=10)
    foreground[0] = 7
    assert not monitor.poll(controller, now=11)
    foreground[0] = 7
    assert not monitor.poll(controller, now=10 + 31)
    foreground[0] = 42
    assert monitor.poll(controller, now=10 + 32)


def test_mouse_click_after_own_key_tap_does_not_pause(monkeypatch):
    current = [1000]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        input_tick_reader=lambda: current[0],
        keyboard_activity_reader=lambda: True,
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(last_injected_tick_ms=1000)
    monitor.reset()
    monkeypatch.setattr("core.intervention._any_key_down",
                        lambda _hold=0.35, exclude=frozenset(): False)
    current[0] = 3000  # a mouse click advanced LASTINPUTINFO after our tap
    assert not monitor.poll(controller, now=10)


def test_held_user_key_after_our_tap_still_pauses(monkeypatch):
    current = [1000]
    monitor = UserInterventionMonitor(
        7,
        pause_seconds=5,
        input_tick_reader=lambda: current[0],
        keyboard_activity_reader=lambda: True,
        foreground_reader=lambda: 7,
    )
    controller = SimpleNamespace(last_injected_tick_ms=1000)
    monitor.reset()
    monkeypatch.setattr("core.intervention._any_key_down",
                        lambda _hold=0.35, exclude=frozenset(): True)
    current[0] = 3000
    assert monitor.poll(controller, now=10)


def test_automation_held_steering_key_is_not_user_input(monkeypatch):
    class HeldA:
        @staticmethod
        def GetAsyncKeyState(virtual_key):
            return 0x8000 if virtual_key == 0x41 else 0

    monkeypatch.setattr("core.intervention.ctypes.windll.user32", HeldA())
    monitor = UserInterventionMonitor(
        7, pause_seconds=5, input_tick_reader=lambda: 100,
        foreground_reader=lambda: 7, keyboard_activity_reader=lambda: True)
    monitor.reset()
    from core import intervention as intervention_module
    controller = SimpleNamespace(held_virtual_keys=frozenset({0x41}))
    intervention_module._KEY_DOWN_SINCE[0x41] = time.monotonic() - 1
    assert not monitor.command_generation_paused(controller=controller)
    # Without the automation attribution the same held key is user input.
    intervention_module._KEY_DOWN_SINCE.clear()
    intervention_module._KEY_DOWN_SINCE[0x41] = time.monotonic() - 1
    assert monitor.command_generation_paused()
    intervention_module._KEY_DOWN_SINCE.clear()


def test_user_key_while_steering_still_pauses(monkeypatch):
    class HeldAAndW:
        @staticmethod
        def GetAsyncKeyState(virtual_key):
            return 0x8000 if virtual_key in (0x41, 0x57) else 0

    monkeypatch.setattr("core.intervention.ctypes.windll.user32", HeldAAndW())
    monitor = UserInterventionMonitor(
        7, pause_seconds=5, input_tick_reader=lambda: 100,
        foreground_reader=lambda: 7, keyboard_activity_reader=lambda: True)
    monitor.reset()
    from core import intervention as intervention_module
    controller = SimpleNamespace(held_virtual_keys=frozenset({0x41}))
    intervention_module._KEY_DOWN_SINCE[0x41] = time.monotonic() - 1
    intervention_module._KEY_DOWN_SINCE[0x57] = time.monotonic() - 1
    assert monitor.command_generation_paused(controller=controller)
    intervention_module._KEY_DOWN_SINCE.clear()


def test_quick_switch_seen_by_watcher_pauses_even_when_poll_saw_continuity():
    import time as time_module
    monitor = UserInterventionMonitor(
        7, pause_seconds=5, input_tick_reader=lambda: 100,
        foreground_reader=lambda: 7, keyboard_activity_reader=lambda: False)
    monitor.reset()
    monitor._away_events.append(time_module.monotonic() - 0.4)
    controller = SimpleNamespace(last_injected_tick_ms=9000)
    assert monitor.poll(controller, now=10)
    assert monitor.last_trigger == "window_switch"


def test_recent_away_is_true_until_the_window_expires():
    import time as time_module
    monitor = UserInterventionMonitor(
        7, pause_seconds=5, input_tick_reader=lambda: 100,
        foreground_reader=lambda: 7, keyboard_activity_reader=lambda: False)
    monitor.reset()
    monitor._away_events.append(time_module.monotonic() - 1.0)
    assert monitor.recent_away(8.0) is True
    assert monitor.recent_away(0.5) is False


def test_mouse_click_pauses_and_extends_like_a_key():
    ticks = iter([100, 110, 110, 120])
    clicks = iter([True, False, True])
    monitor = UserInterventionMonitor(
        7, pause_seconds=5, input_tick_reader=lambda: next(ticks),
        keyboard_activity_reader=lambda: False,
        mouse_activity_reader=lambda: next(clicks, False),
        foreground_reader=lambda: 7)
    monitor.reset()
    controller = SimpleNamespace(last_injected_tick_ms=None)
    assert monitor.poll(controller, now=10)
    assert monitor.pause_until == pytest.approx(15)
    monitor.poll(controller, now=12)
    assert monitor.poll(controller, now=13)
    assert monitor.pause_until == pytest.approx(18)
    assert monitor.last_trigger == "mouse"


def test_automation_mouse_click_is_ignored():
    monitor = UserInterventionMonitor(
        7, pause_seconds=5, input_tick_reader=lambda: 500,
        keyboard_activity_reader=lambda: False,
        mouse_activity_reader=lambda: True,
        foreground_reader=lambda: 7)
    monitor.reset()
    monitor._last_seen_tick = 490
    monitor._last_mouse_automation_tick = 500
    controller = SimpleNamespace(last_injected_tick_ms=None)
    assert not monitor.poll(controller, now=10)
    assert monitor.pause_until == 0
