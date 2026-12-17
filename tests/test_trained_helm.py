"""Minimap-trained helm mirrors the sea-trial planner."""
import math

from strategy.trained_helm import TrainedHelm


def wall_islands():
    # A vertical wall spanning most of the map, with a gap near the top.
    return [
        {"points": [[0.48, 0.05], [0.52, 0.05], [0.52, 0.88], [0.48, 0.88]]},
        {"points": [[0.05, 0.05], [0.08, 0.05], [0.08, 0.08], [0.05, 0.08]]},
        {"points": [[0.90, 0.90], [0.93, 0.90], [0.93, 0.93], [0.90, 0.93]]},
    ]


def test_open_water_runs_straight_at_full_speed():
    helm = TrainedHelm(map_span_km=50)
    command = helm.plan(
        position=(0.2, 0.5), heading=(1.0, 0.0), goal=(0.8, 0.5),
        islands=[], now=10.0,
    )
    assert command is not None
    assert command.throttle == 1.0
    assert abs(command.rudder) < 0.2


def test_island_wall_produces_a_detour_instead_of_a_collision():
    helm = TrainedHelm(map_span_km=50)
    command = helm.plan(
        position=(0.2, 0.5), heading=(1.0, 0.0), goal=(0.8, 0.5),
        islands=wall_islands(), now=10.0,
    )
    assert command is not None
    # The direct line is blocked, so the planner must follow waypoints around
    # the wall and slow down while doing it.
    assert helm._path
    assert any(point[1] < 0.2 for point in helm._path) or any(
        abs(point[1] - 0.5) > 0.1 for point in helm._path
    )
    assert command.throttle <= 0.9


def test_arrival_stops_the_ship():
    helm = TrainedHelm(map_span_km=50)
    command = helm.plan(
        position=(0.5, 0.5), heading=(1.0, 0.0), goal=(0.501, 0.5),
        islands=[], now=10.0,
    )
    assert command is not None and command.arrived
    assert command.throttle == 0


def test_heading_is_normalized_before_steering():
    helm = TrainedHelm(map_span_km=50)
    command = helm.plan(
        position=(0.2, 0.2), heading=(3.0, 0.0), goal=(0.8, 0.2),
        islands=[], now=10.0,
    )
    assert command is not None
    assert math.isfinite(command.rudder)
    assert -1 <= command.rudder <= 1


def test_waypoint_stall_uses_elapsed_seconds_and_accumulated_pixel_progress(monkeypatch):
    helm = TrainedHelm()
    plans = []

    def route(start, goal):
        plans.append(start)
        return [(.2, .2), goal]

    monkeypatch.setattr(helm, "_plan", route)
    for tick in range(81):
        # Travel away from the final goal toward the first bend, then stop.
        y = .5 - min(tick, 40) / 300
        helm.plan(position=(.2, y), heading=(0., -1.), goal=(.8, .5),
                  islands=[], now=tick / 4, pixel_span=300)
    assert len(plans) == 1
    helm.plan(position=(.2, y), heading=(0., -1.), goal=(.8, .5),
              islands=[], now=26., pixel_span=300)
    assert len(plans) == 2


def test_fresh_yaw_releases_helm_before_overshoot():
    from strategy.helm_model import HelmModel

    helm = TrainedHelm()
    args = dict(position=(.2, .5), heading=(1., -.09), goal=(.8, .5), islands=[], now=1.)
    assert helm.plan(**args).rudder > .1
    model = HelmModel(16., held_rudder=True)
    model.command(1., 0.)
    coast = model.coast_angle(4., .08, 1., math.radians(1.), 4.)
    assert abs(helm.plan(**args, coast_angle=coast).rudder) < .1

def test_bot_uses_the_trained_helm_in_generic_route_mode():
    from bot import BattleAnalysis, BattleBot
    bot = BattleBot(1, {"strategy": {}}, vision=object(), gamepad=object())
    bot.generic_center_route_active = True
    bot._battle_map_islands = wall_islands()
    analysis = BattleAnalysis(
        image=None, width=1000, height=1000,
        minimap_player_normalized=(0.2, 0.5),
        minimap_heading=(1.0, 0.0),
        navigation_target_normalized=(0.8, 0.5),
    )
    command = bot._trained_helm_command(analysis, 10.0)
    assert command is not None
    assert "训练航法" in command.reason
    assert command.throttle <= 1.0
