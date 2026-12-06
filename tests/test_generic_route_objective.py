"""Closed-loop fallback drives to a capture point instead of the map edge."""
from bot import BattleAnalysis, BattleBot


def make_bot():
    return BattleBot(1, {"strategy": {}}, vision=object(), gamepad=object())


def test_nearest_neutral_capture_point_owns_the_generic_route():
    bot = make_bot()
    bot._battle_capture_zone_layout = [
        {"label": "A", "position": (.18, .7), "radius": .06, "state": "hostile"},
        {"label": "B", "position": (.62, .55), "radius": .06, "state": "friendly"},
        {"label": "C", "position": (.60, .70), "radius": .06, "state": "neutral"},
    ]
    analysis = BattleAnalysis(
        image=None, width=1000, height=1000,
        minimap_player_normalized=(.58, .68),
        minimap_heading=(1., 0.),
        map_center_distance_km=12.0,
        map_center_bearing=0.1,
    )

    bot._apply_generic_objective(analysis)

    # C is the nearest non-friendly point; the far hostile A and the friendly
    # B must not win. The target is a real point, not a map-edge projection.
    assert analysis.navigation_target_normalized == (.60, .70)
    assert analysis.navigation_source == "capture_zone_objective"
    assert analysis.capture_zone_label == "C"
    assert analysis.inside_capture_point

    analysis.minimap_player_normalized = (.3, .3)
    bot._apply_generic_objective(analysis)
    # Moving west makes the hostile point A the nearest non-friendly one; the
    # fallback retargets instead of holding a stale objective.
    assert analysis.navigation_target_normalized == (.18, .7)


def test_generic_route_falls_back_to_centre_without_a_point_layout():
    bot = make_bot()
    analysis = BattleAnalysis(
        image=None, width=1000, height=1000,
        minimap_player_normalized=(.3, .3),
        minimap_heading=(1., 0.),
        map_center_distance_km=20.0,
    )

    bot._apply_generic_objective(analysis)

    assert analysis.navigation_target_normalized == (.5, .5)
    assert analysis.navigation_source == "minimap_center"