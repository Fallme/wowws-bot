"""Offline game HUD policy: recording doubles only, no desktop input."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

import bot as bot_module
import main
from config_loader import load_ship_config
from core.ocr import RapidOcrBackend
from core.tracking import NavigationTargetLock
from core.ui import ScreenState
from strategy.secondary_course import SecondaryCourse
from test_secondary_course import sample
from test_torpedo_hud import analysis, hud, policy


@pytest.mark.parametrize("cores,expected", [(None, 1), (2, 1), (4, 2), (24, 4)])
def test_cpu_ocr_limits_threads_without_changing_gpu(cores, expected, monkeypatch, tmp_path):
    monkeypatch.setattr("core.ocr.os.cpu_count", lambda: cores)
    backend = RapidOcrBackend()
    key = "EngineConfig.onnxruntime.intra_op_num_threads"
    assert backend._params(tmp_path, use_cuda=False)[key] == expected
    assert key not in backend._params(tmp_path, use_cuda=True)


def test_slow_contacts_keep_the_same_side_but_a_gap_expires_it():
    planner, lock = SecondaryCourse(), NavigationTargetLock()
    red, distractor = (.55, .5), (.61, .5)
    for i in range(20):
        now = 4.6 * i
        assert lock.update([red, distractor], distractor if i else red, now) == red
        leg = sample(planner, now)
        assert (leg is not None) == (i > 0)
        if leg:
            assert leg.side == 1
    assert planner.clear_samples == 19
    assert sample(planner, now + 8) is None
    assert lock.update([red, distractor], distractor, now + 8) == distractor


def test_loading_ocr_is_read_once_per_decision_even_if_producer_reuses_array(monkeypatch):
    frame, bot = np.zeros((80, 100, 3), np.uint8), object()
    read = Mock(side_effect=[False, True])
    monkeypatch.setattr(main, "_read_loading_start", read)

    @main._same_scene_decision
    def classify(b, f):
        return main.loading_start_confirmed(b, f), main.loading_start_confirmed(b, f)

    assert classify(bot, frame) == (False, False)
    assert classify(bot, frame) == (True, True)
    assert read.call_count == 2


@pytest.mark.parametrize("name", ["弗里德里希·卡尔", "Friedrich Carl"])
def test_manual_secondary_slot_sends_no_camera_or_weapon_input(policy, monkeypatch, name):
    monkeypatch.setenv("WOWS_CUSTOM_SHIP_NAME", name)
    monkeypatch.setenv("WOWS_CUSTOM_SECONDARY_RANGE", "11")
    policy.bot.ship = load_ship_config("custom")
    assert not policy.bot._acquire_torpedo_target(analysis(), 1000.)
    policy.bot._try_torpedo_attack(analysis(), 1000.)
    assert not policy.calls and not policy.frames and not policy.detect.called


def test_receipt_can_arrive_two_ticks_late_without_a_second_click(policy, monkeypatch):
    clock = [1000.]
    monkeypatch.setattr(bot_module.time, "monotonic", lambda: clock[0])
    policy.states = [hud(), hud(), hud(), hud(), hud(cooldown=76)]
    current = analysis()
    policy.bot._try_torpedo_attack(current, clock[0])
    assert policy.bot._torpedo_receipt is not None
    for stamp in [1000., 1004., 1004., 1008.]:
        current.frame_observed_at = clock[0] = stamp
        policy.bot._try_torpedo_attack(current, stamp)
    assert policy.bot._torpedo_receipt is None
    assert policy.inspect.call_count == 5
    assert policy.calls == [("torpedo", ()), ("fire_torpedo", ())]
    events = [x.args[0] for x in policy.bot.events.publish.call_args_list]
    assert events == ["torpedo.launch_attempt", "torpedo.launch_confirmed"]


def test_receipt_timeout_never_refires_and_stale_capture_cannot_select(policy, monkeypatch):
    clock = [1000.]
    monkeypatch.setattr(bot_module.time, "monotonic", lambda: clock[0])
    policy.bot.vision.last_frame_quality = NS(reason="capture_stale")
    policy.bot._try_torpedo_attack(analysis(), clock[0])
    assert not policy.calls
    policy.bot.vision.last_frame_quality = NS(reason="ok")
    policy.states = [hud()]
    clock[0] = 1010.
    policy.bot._try_torpedo_attack(analysis(), clock[0])
    assert policy.bot._torpedo_receipt is not None
    clock[0] += 20.
    policy.bot._try_torpedo_attack(analysis(), clock[0])
    assert policy.bot._torpedo_receipt is None
    policy.bot.gamepad.fire_torpedo.assert_called_once()
    policy.bot.events.publish.assert_called_with("torpedo.launch_unconfirmed", reason="reload_feedback_timeout")


@pytest.mark.parametrize("change,allowed", [("none", True), ("turn", False), ("map_resize", False),
    ("lost_contact", False), ("cap_entered", False), ("coast", False), ("dead", False), ("menu", False)])
def test_aged_helm_rechecks_scene_pose_water_and_contact(policy, change, allowed):
    bot, current = policy.bot, analysis()
    current.frame_observed_at = 995.5
    current.minimap_geometry = dict(shape=(100, 100), source="grid", bounds=(0, 0, 100, 100))
    current.minimap_player_normalized, current.minimap_heading = (.5, .5), (1., 0.)
    current.nearest_enemy_normalized, current.secondary_course = (.60, .5), object()
    bot.vision.minimap_bounds_source, bot.vision.minimap_bounds = "grid", (0, 0, 100, 100)
    bot.vision.find_minimap = lambda _: np.zeros((100, 101 if change == "map_resize" else 100, 3), np.uint8)
    bot.vision.find_player_pose_on_minimap = lambda _: NS(position=(50, 50),
        heading=(0., 1.) if change == "turn" else (1., 0.))
    bot.vision.analyze_minimap = lambda _: ([] if change == "lost_contact" else [(60, 50)], False)
    bot._battle_map_islands = [object()]
    bot.vision.find_island_risk = lambda *a, **kw: NS(distance=.01 if change == "coast" else .12)
    bot._guard_coast = Mock(return_value=True)
    if change == "dead":
        bot.vision.read_health_fraction.return_value = 0
    if change == "menu":
        bot.vision.classify_screen.return_value = ScreenState.ESCAPE_MENU
    if change == "cap_entered":
        current.confirmed_cap = True
        current.capture_zone_center_normalized, current.capture_zone_radius_normalized = (.5, .5), .1
    assert bot._recheck_delayed_helm(current) is allowed
    assert current.steering_frame_age_ms == 4500
    bot._guard_coast.assert_not_called()  # A stale helm recheck must never brake.
    assert not policy.calls


def test_approaching_island_interrupts_alignment_and_defers_all_other_keys(policy):
    policy.bot._torpedo_navigation_veto = Mock(side_effect=[None, None, None, "shore_brake"])
    policy.bot._try_torpedo_attack(analysis(), 1000.)
    assert policy.calls == [("torpedo", ())]
    assert policy.bot._torpedo_restore_pending
    assert any(c.kwargs.get("reason") == "shore_brake" for c in policy.bot.events.publish.call_args_list)
