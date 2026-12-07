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
