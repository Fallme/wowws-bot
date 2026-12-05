import math

import pytest

from bot import BattleAnalysis, BattleBot
from config_loader import load_ship_config
from core.keyboard import KeyboardController
from core.vision import PlayerPose, Vision
from strategy.helm_model import HelmModel
from strategy.ship_dynamics import DriveProfile
from strategy.secondary_movement import MovementMode, SecondaryMovementController, SecondaryMovementInput
from tests.test_keyboard_controller import RecordingBackend


def test_rudder_lease_expires_without_focus_or_more_frames(monkeypatch):
    callbacks = []
    timestamp = [10.0]

    class Timer:
        def __init__(self, delay, callback, args):
            callbacks.append((delay, lambda: callback(*args)))

        def start(self):
            pass

        def cancel(self):
            pass

    monkeypatch.setattr("core.keyboard.threading.Timer", Timer)
    monkeypatch.setattr("core.keyboard.time.monotonic", lambda: timestamp[0])
    focused = [True]
    backend = RecordingBackend()
    controller = KeyboardController(backend, focus_guard=lambda: focused[0])
    controller.set_movement(0, -1)
    timestamp[0] = 11.0
    controller.set_movement(0, -1)
    assert backend.events == [("down", "a")]

    focused[0] = False
    timestamp[0] = 12.0
    callbacks[0][1]()  # Renewal extended the lease, without another key-down.
    assert controller.steering_state()[0] == -1
    assert callbacks[1][0] == pytest.approx(1.0)
    timestamp[0] = 13.0
    callbacks[1][1]()
    assert backend.events == [("down", "a"), ("up", "a")]
    assert controller.steering_state() == (0, 13.0)


def test_fallback_ignores_stern_contact_and_does_not_wait_for_straight_opening():
    move = SecondaryMovementController(pursue_enemies=True)
    decision = move.plan(SecondaryMovementInput(
        elapsed=1, health=1, visible_target=True, generic_fallback=True,
        map_center_distance_km=18, map_center_bearing=-.16,
        minimap_target_bearing=.98, minimap_distance_km=6,
    ))
    assert decision.mode == MovementMode.ROUTE_TRANSIT
    assert decision.rudder < 0
    assert decision.throttle == 1


def test_fallback_freezes_a_forward_goal_after_center_even_if_enemy_is_now_behind():
    bot = BattleBot(1, {"strategy": {"pursue_enemies": True}}, vision=Vision(), gamepad=object())
    bot.enable_generic_center_route()
    goals = []
    for x in (.20, .43, .60, .70, .79):
        frame = BattleAnalysis(
            image=None, width=500, height=500, minimap_player_normalized=(x, .5),
            minimap_heading=(1, 0), map_center_distance_km=50 * abs(x - .5),
            map_center_bearing=0 if x < .5 else 1,
            minimap_target_bearing=.99, nearest_enemy_normalized=(x - .05, .51),
        )
        bot._apply_generic_objective(frame)
        goals.append(bot._kinematic_target_normalized(frame)[0])
    assert goals[0] == (.5, .5)
    assert goals[1:3] == [(.74, .5)] * 2
    assert goals[3][0] > .70 and goals[4][0] > .79


@pytest.mark.parametrize("ship", ["pommern", "napoli"])
@pytest.mark.parametrize("initial_heading_deg", [-25, 25])
def test_ad_forecast_converges_under_steering_lag_without_turning_around(ship, initial_heading_deg):
    config = load_ship_config(ship)
    strategy = config["strategy"]
    drive = DriveProfile.from_navigation(config["navigation"], strategy["qe_speed_knots"])
    slew = strategy["qe_rudder_shift_seconds"]
    radius = strategy["qe_turning_radius_km"]
    yaw_tau = strategy["qe_yaw_response_seconds"]
    speed = strategy["qe_speed_knots"] * 1.852 / 3600 * strategy["qe_speed_scale"]
    helm = HelmModel(slew, held_rudder=True)
    x, y = 80., 150.
    heading, yaw = math.radians(initial_heading_deg), 0.
    largest_heading_error = 0.
    for step in range(64):
        current_bow = (math.cos(heading), math.sin(heading))
        plan = Vision.plan_kinematic_rudder(
            (300, 300), PlayerPose((x, y), current_bow), (215, 150), [],
            speed_knots=strategy["qe_speed_knots"], rudder_shift_seconds=slew, turning_radius_km=radius,
            initial_rudder=helm.advance(step), initial_yaw_rate=yaw, yaw_response_seconds=yaw_tau,
            horizon_seconds=45, map_span_km=50, speed_scale=strategy["qe_speed_scale"],
            held_steering=True,
            drive_profile=drive, initial_power=1., observed_speed_km_s=speed,
            turn_speed_retention=strategy["qe_turn_speed_retention"],
        )
        if step == 0:
            assert plan.rudder * initial_heading_deg < 0
        helm.command(plan.rudder, step)
        physical_rudder = helm.advance(step + 1)
        yaw += (physical_rudder * speed / radius - yaw) * (1 - math.exp(-1 / yaw_tau))
        heading += yaw
        x += math.cos(heading) * speed * 6
        y += math.sin(heading) * speed * 6
        largest_heading_error = max(largest_heading_error, abs(heading))
    assert x > 106 and abs(y - 150) < 6
    assert largest_heading_error < math.radians(45)
    assert abs(heading) < math.radians(12)
