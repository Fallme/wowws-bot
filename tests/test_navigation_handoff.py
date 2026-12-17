import math
from types import SimpleNamespace

import pytest

from bot import BattleAnalysis, BattleBot
from strategy.helm_model import YawMotion
from strategy.native_navigation import NativeRouteWatchdog
from core.vision import Vision, PlayerPose


def test_stall_requires_continuous_low_speed_and_stationary_fresh_pose():
    watchdog = NativeRouteWatchdog()
    for t in range(20):
        assert not watchdog.stalled(t, (.4, .4), 0)
    assert watchdog.stalled(20, (.4, .4), 0)
    assert not watchdog.stalled(21, (.41, .4), 0)
    assert not watchdog.stalled(22, (.41, .4), None)
    assert not watchdog.stalled(23, (.41, .4), 25)


@pytest.mark.parametrize("kwargs", [{"cached": True}, {"grace": True}])
def test_unreliable_or_startup_observations_cannot_trigger_takeover(kwargs):
    watchdog = NativeRouteWatchdog()
    for t in range(60):
        assert not watchdog.stalled(t, (.4, .4), 0, **kwargs)


def test_pause_or_capture_gap_does_not_count_toward_stall():
    watchdog = NativeRouteWatchdog()
    assert not watchdog.stalled(0, (.4, .4), 0)
    assert not watchdog.stalled(100, (.4, .4), 0)


def test_yaw_wraparound_jump_rejection_and_expiry():
    yaw = YawMotion()
    heading = lambda d: (math.cos(math.radians(d)), math.sin(math.radians(d)))
    yaw.observe(heading(179), 0)
    yaw.observe(heading(-179), 1)
    assert yaw.fresh_rate(1) == pytest.approx(math.radians(2))
    assert yaw.fresh_rate(5) is None
    yaw.observe(heading(0), 2)
    assert yaw.fresh_rate(2) is None


@pytest.mark.parametrize("rate,side", [(0.06, -1), (-0.06, 1)])
def test_aligned_bow_with_residual_turn_receives_countersteer(rate, side):
    plan = Vision.plan_kinematic_rudder(
        (500, 500), PlayerPose((250, 250), (1., 0.)), (350, 250), [],
        speed_scale=5.22, initial_rudder=0., initial_yaw_rate=rate,
        yaw_response_seconds=6., horizon_seconds=30.,
    )
    assert plan.rudder * side > 0


class Controls:
    def __init__(self):
        self.takeovers = 0
        self.reversals = 0

    def reverse_escape(self):
        self.reversals += 1

    def resynchronize_forward_controls(self):
        self.takeovers += 1

    def stop(self):
        pass


def make_bot():
    controls = Controls()
    bot = BattleBot(1, {"strategy": {}}, vision=object(), gamepad=controls)
    bot.intervention = SimpleNamespace(poll=lambda *_: False)
    return bot, controls


def test_slow_fresh_captures_still_detect_stationary_ship():
    watchdog = NativeRouteWatchdog()
    for stamp in (0, 6, 12, 18):
        assert not watchdog.stalled(stamp, (.4, .4), 0)
    assert watchdog.stalled(24, (.4, .4), 0)
    assert not watchdog.stalled(37, (.4, .4), 0)


def test_route_loss_cannot_span_pause_gap_or_unreadable_text():
    bot, controls = make_bot()
    bot.enable_opening_autopilot("test")
    for stamp, value in [(0, True), (3, False), (6, False), (9, None),
                         (12, False), (15, False), (40, False), (43, False)]:
        bot._observe_route_indicator(value, stamp)
        assert not bot._autopilot_hud_lost_pending
    bot._observe_route_indicator(False, 46)
    assert bot._autopilot_hud_lost_pending
    bot.mark_manual_pause()
    assert not bot._autopilot_hud_lost_pending
    bot.finish_manual_pause()
    for stamp in (50, 53, 56):
        bot._observe_route_indicator(False, stamp)
    bot._execute_rules(None, 57)
    assert bot.autopilot_retry_pending
    assert bot.native_autopilot_abandoned
    assert controls.takeovers == 1


def test_continue_during_analysis_defers_commands_until_scene_recheck():
    bot, controls = make_bot()
    bot.enable_opening_autopilot("test")
    bot._autopilot_hud_lost_pending = True
    bot.intervention.resume_scene_pending = True
    bot._execute_rules(None, 12)
    assert bot.intervention.resume_scene_pending
    assert not bot._autopilot_hud_lost_pending
    assert not controls.takeovers


def test_zero_hp_skips_route_and_speed_and_results_can_still_end_battle():
    import numpy as np
    from unittest.mock import Mock
    from core.ui import ScreenState

    bot, controls = make_bot()
    bot.enable_opening_autopilot("test")
    bot.vision = SimpleNamespace(
        grab=Mock(return_value=np.zeros((200, 300, 3), np.uint8)),
        classify_screen=Mock(side_effect=[ScreenState.BATTLE, ScreenState.BATTLE,
                                         ScreenState.RESULTS, ScreenState.RESULTS]),
        read_health_fraction=Mock(return_value=0.),
        read_autopilot_enabled_text=Mock(return_value=False),
        read_speed_knots=Mock(return_value=None),
    )
    bot._record_health_transition = Mock()
    bot._finish_tick = Mock()
    bot._keep_fixed_window_size = Mock()
    assert [bot.combat_tick() for _ in range(4)] == ["waiting"] * 3 + ["ended"]
    bot.vision.read_speed_knots.assert_not_called()
    bot.vision.read_autopilot_enabled_text.assert_not_called()
    assert not controls.takeovers


def test_arrival_and_failure_establish_control_once_and_disable_native_rearm():
    bot, controls = make_bot()
    bot.enable_opening_autopilot("test")
    bot.enable_generic_center_route("arrival")
    bot.enable_generic_center_route("repeat")
    assert controls.takeovers == 1
    assert bot.native_autopilot_abandoned
    assert not bot.opening_autopilot_active
    bot.enable_opening_autopilot("next")
    bot.request_autopilot_retry("stalled")
    bot.request_autopilot_retry("repeated failure")
    bot.enable_generic_center_route("main loop")
    assert controls.takeovers == 2


def test_confirmed_native_route_survives_the_startup_grace_and_stall_timeout():
    bot, controls = make_bot()
    bot.enable_opening_autopilot("test")
    bot._native_autopilot_confirmed = True
    analysis = BattleAnalysis(image=None, width=1000, height=1000,
                              speed_knots=0, player_position=(400, 400),
                              minimap_player_normalized=(.4, .4))
    for t in range(50):
        bot._execute_rules(analysis, float(t))
        assert bot.opening_autopilot_active
    bot._execute_rules(analysis, 50.)
    assert controls.takeovers == 0
    assert controls.reversals == 0
    assert not bot.autopilot_retry_pending
    assert bot.opening_autopilot_active


def test_persistent_confirmed_native_stall_reverses_then_resets_the_waypoint():
    bot, controls = make_bot()
    bot.enable_opening_autopilot("test")
    bot._native_autopilot_confirmed = True
    analysis = BattleAnalysis(image=None, width=1000, height=1000,
                              speed_knots=0, player_position=(400, 400),
                              minimap_player_normalized=(.4, .4))

    for t in range(120):
        bot._execute_rules(analysis, float(t))
        if not bot.opening_autopilot_active:
            break

    # A stuck native route backs clear first; A/D receives the helm only
    # after the reverse, never before it.
    assert controls.reversals >= 1
    # No W pulse may follow the reverse: it would drive into the same coast.
    assert controls.takeovers == 0
    assert bot.autopilot_retry_pending
    assert bot.native_autopilot_abandoned


def test_stalled_ship_on_its_waypoint_hands_off_without_reversing():
    bot, controls = make_bot()
    bot.enable_opening_autopilot("test", target_normalized=(.4, .4))
    bot._native_autopilot_confirmed = True
    analysis = BattleAnalysis(image=None, width=1000, height=1000,
                              speed_knots=0, player_position=(400, 400),
                              minimap_player_normalized=(.4, .4))

    for t in range(120):
        bot._execute_rules(analysis, float(t))
        if not bot.opening_autopilot_active:
            break

    # Reaching the waypoint is an arrival, not a grounding: no reverse, and
    # the route hands over to closed-loop driving.
    assert controls.reversals == 0
    assert not bot.opening_autopilot_active
    assert bot.autopilot_retry_pending
    assert bot.native_autopilot_abandoned


def test_stall_reverse_keeps_native_route_active_until_it_finishes():
    bot, controls = make_bot()
    bot.enable_opening_autopilot("test")
    bot._native_autopilot_confirmed = True
    analysis = BattleAnalysis(image=None, width=1000, height=1000,
                              speed_knots=0, player_position=(400, 400),
                              minimap_player_normalized=(.4, .4))
    for t in range(63):
        bot._execute_rules(analysis, float(t))
    assert controls.reversals >= 1
    assert bot.opening_autopilot_active
    assert not bot.autopilot_retry_pending
    assert bot._last_movement_mode == "autopilot_reverse"


def test_hud_loss_hands_over_to_ad_even_at_speed():
    from types import SimpleNamespace
    from bot import BattleBot

    bot = object.__new__(BattleBot)
    bot.intervention = SimpleNamespace(poll=lambda *_args: False,
                                       resume_scene_pending=False)
    bot.gamepad = object()
    bot.opening_autopilot_active = True
    bot.native_autopilot_abandoned = False
    bot._autopilot_hud_lost_pending = True
    calls = []
    bot.request_autopilot_retry = lambda reason, **_kwargs: calls.append(reason)
    BattleBot._execute_rules(bot, None, 1.0)
    assert calls and "掉线" in calls[0]
