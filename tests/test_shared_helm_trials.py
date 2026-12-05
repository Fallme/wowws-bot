"""Deterministic offline A/D rollouts. Run pytest -s to see each voyage's metrics."""
import math
from types import SimpleNamespace

import pytest
import yaml

from bot import BattleAnalysis, BattleBot
from config_loader import DEFAULT_SHIP_CONFIG, load_ship_config, SHARED_HELM_KEYS
from core.vision import PlayerPose, Vision


# Independent synthetic hull (neutral-to-lock seconds, settled radius km, yaw lag,
# straight speed in knots, speed response time, full-rudder retained speed).
# The pilot never sees these values: notably Napoli moves unlike its Pommern pilot.
HULLS = {"pommern": (17.3, .94, 4., 31., 20., .76),
         "napoli": (12.5, .75, 3., 35.5, 13., .80),
         "custom": (21., 1.10, 5.5, 29., 24., .72)}
SCENARIOS = {"port": (-35, .85, 0), "starboard": (35, .85, 0),
             "start": (20, 0., 0), "coast": (0, .9, 3), "island": (0, 1., 0)}


@pytest.fixture
def custom_env(monkeypatch):
    monkeypatch.setenv("WOWS_CUSTOM_SHIP_NAME", "仿真船")
    monkeypatch.setenv("WOWS_CUSTOM_SECONDARY_RANGE", "10")


def test_single_source_of_helm_does_not_replace_hull(custom_env):
    reference = load_ship_config("pommern")
    for name in HULLS:
        config = load_ship_config(name)
        assert all(config["strategy"][key] == reference["strategy"][key] for key in SHARED_HELM_KEYS)
    assert load_ship_config("napoli")["navigation"]["propulsion"]["engine_hp"] == 240000
    assert load_ship_config("napoli")["strategy"]["qe_speed_knots"] == 35.5
    assert "propulsion" not in load_ship_config("custom")["navigation"]


def test_future_preset_inherits_edited_reference_and_cannot_override_it(monkeypatch):
    data = yaml.safe_load(DEFAULT_SHIP_CONFIG.read_text(encoding="utf-8"))
    data["pommern"]["strategy"]["qe_rudder_shift_seconds"] = 16.1
    data["future"] = {"name": "test", "secondary": {"range": 9.},
                      "strategy": {"qe_rudder_shift_seconds": 8., "qe_speed_knots": 34.}}
    monkeypatch.setattr("config_loader.yaml.safe_load", lambda _: data)
    ship = load_ship_config("future")
    assert ship["strategy"]["qe_rudder_shift_seconds"] == 16.1
    assert ship["strategy"]["qe_speed_knots"] == 34.


@pytest.mark.parametrize("ship", HULLS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_voyage(custom_env, ship, scenario):
    config = load_ship_config(ship)
    s = config["strategy"]
    bot = BattleBot(0, config, vision=object(), distance_reader=object(),
                    gamepad=SimpleNamespace(held_rudder=True, last_dispatch=SimpleNamespace(throttle_notch=4)))
    bot.enable_generic_center_route()
    shift, radius, tau, knots, surge, retention = HULLS[ship]
    angle, fraction, yaw = SCENARIOS[scenario]
    x0 = x = .355
    y = .5
    heading, yaw = math.radians(angle), math.radians(yaw)
    actual = peak = overshoot = switches = 0
    min_land = math.inf
    last_side = 0
    span, n = bot.map_span_km, 320
    unit = s["qe_speed_scale"] * 1.852 / 3600
    island = [{"points": [(.425, .482), (.452, .482), (.452, .525), (.425, .525)]}] if scenario == "island" else []
    for tick in range(180):
        now = 1000. + tick
        hx, hy = math.cos(heading), math.sin(heading)
        dx, dy = .5 - x, .5 - y
        frame = BattleAnalysis(image=None, width=n, height=n, minimap_player_normalized=(x, y),
            minimap_heading=(hx, hy), map_center_distance_km=span*math.hypot(dx, dy),
            map_center_bearing=math.atan2(hx*dy-hy*dx, hx*dx+hy*dy)/math.pi,
            nearest_enemy_normalized=(x-.06, y), minimap_target_bearing=1.)
        bot._apply_generic_objective(frame)
        goal, _ = bot._kinematic_target_normalized(frame)
        target = (goal[0]*n, goal[1]*n)
        if island:
            target = bot.engagement_route_planner.waypoint(
                (n, n), (x*n, y*n), target, island, clearance_ratio=s["qe_safety_clearance_km"]/span)
            assert target is not None, "no route around synthetic island"
        velocity = fraction*knots*unit
        power = bot._drive_seed(now, velocity)[1] if bot.drive_profile else None
        bot.yaw_motion.observe((hx, hy), now)
        rate = bot.yaw_motion.fresh_rate(now)
        plan = Vision.plan_kinematic_rudder((n, n), PlayerPose((x*n, y*n), (hx, hy)), target, island,
            speed_knots=bot.qe_speed_knots, speed_scale=s["qe_speed_scale"], map_span_km=span,
            rudder_shift_seconds=bot.qe_rudder_shift_seconds, turning_radius_km=bot.qe_turning_radius_km,
            initial_rudder=bot.helm_model.advance(now), initial_yaw_rate=rate, held_steering=True,
            yaw_response_seconds=s["qe_yaw_response_seconds"], turn_speed_retention=s["qe_turn_speed_retention"],
            horizon_seconds=bot.qe_prediction_horizon_seconds, preferred_side=s["preferred_side"],
            safety_clearance_km=bot.qe_safety_clearance_km, observed_speed_km_s=velocity,
            drive_profile=bot.drive_profile, initial_power=power)
        order = bot._latency_compensated_rudder(plan.rudder, now,
            safety_override=plan.avoidance_required or bool(rate and abs(rate)>=math.radians(.5) and rate*plan.rudder<0))
        bot.helm_model.command(order, now)
        if order:
            switches += bool(last_side and order != last_side)
            last_side = order
        # Independent plant, 4 substeps per observation. No screenshot, game or input device.
        for _ in range(4):
            dt = .25
            actual += max(-dt/shift, min(dt/shift, order-actual))
            fraction += (1-(1-retention)*abs(actual)-fraction) * (1-math.exp(-dt/surge))
            velocity = fraction*knots*unit
            yaw += (actual*velocity/radius-yaw)*(1-math.exp(-dt/tau))
            heading += yaw*dt
            x += math.cos(heading)*velocity*dt/span
            y += math.sin(heading)*velocity*dt/span
            peak = max(peak, abs(math.degrees(heading)))  # unwrapped: a full circle cannot hide
            if angle:
                overshoot = max(overshoot, -math.degrees(heading)*math.copysign(1., angle))
            if island:
                min_land = min(min_land, span*math.hypot(max(.425-x, 0., x-.452), max(.482-y, 0., y-.525)))
    print(f"{ship:7} {scenario:9} forward={(x-x0)*span:.2f}km peak={peak:.1f}deg "
          f"end={math.degrees(heading):+.1f}deg overshoot={overshoot:.1f}deg reversals={switches}"
          + (f" land={min_land:.2f}km" if island else ""))
    assert x > .5 and peak < 90, "did not pass mid-map, or turned back"
    assert abs(math.degrees(heading)) < 15
    if island:
        assert min_land >= bot.qe_safety_clearance_km, "actual synthetic hull cut the island too close"
        assert switches <= 4
    else:
        assert switches <= 1 and overshoot < 15
