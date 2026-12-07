"""Game-space side-pass navigation; no screen input or game process."""
import math

import numpy as np
import pytest

from core.vision import PlayerPose, Vision
from strategy.secondary_course import SecondaryCourse
from strategy.secondary_movement import MovementMode, SecondaryMovementController, SecondaryMovementInput
from tests.test_contact_trajectory_regression import analysis, native_bot


def sample(planner, now, **kw):
    args = dict(player=(.3,.5), heading=(1.,0.), enemy=(.55,.5), reach=8.,span=50.,
                now=now, allowed=lambda _:True)
    args.update(kw)
    return planner.plan(**args)


def test_contact_requires_two_recent_fixes_and_does_not_flip_flank():
    p = SecondaryCourse()
    assert sample(p,10.) is None and sample(p,10.) is None
    leg = sample(p,11.)
    assert leg.throttle == 1. and leg.point[1] > .5
    assert sample(p,12.,preferred_side=-1,enemy=(.5501,.4999)).side == leg.side
    assert sample(p,20.) is None
    assert sample(p,21.,enemy=(.2,.5)) is None
    assert sample(p,22.,enemy=(.2,.5)) is None  # rear contact never acquired


def test_island_veto_can_switch_sides_but_cannot_force_a_blocked_leg():
    p = SecondaryCourse()
    sample(p,1.)
    assert sample(p,2.).side == 1
    # Small island in lower branch only; land drawn in normalized map coordinates.
    islands = [dict(points=[(.325,.508),(.337,.508),(.337,.525),(.325,.525)])]
    clear = lambda goal:p.clear_leg(islands,(.3,.5),goal,.005)
    leg = sample(p,3.,allowed=clear)
    assert leg and leg.side == -1
    assert sample(p,4.,allowed=lambda goal:False) is None


def test_real_circle_constrains_position_and_gear_and_does_not_disable_collision_override():
    p = SecondaryCourse()
    sample(p,1.)
    cap = ((.3,.5), .07)
    leg = sample(p,2.,cap=cap)
    assert math.dist(leg.point,cap[0]) < cap[1] and leg.throttle == .5
    assert sample(p,3.,cap=((.26,.5), .04)) is None
    policy = SecondaryMovementController(pursue_enemies=True)
    common = dict(elapsed=5,health=1,visible_target=False,confirmed_cap=True,inside_capture_point=True,
                  minimap_distance_km=9,minimap_target_bearing=0.,secondary_course=leg)
    assert policy.plan(SecondaryMovementInput(**common)).throttle == .5
    avoid = policy.plan(SecondaryMovementInput(**common,island_distance=.01,island_avoidance_rudder=-1))
    assert avoid.mode == MovementMode.AVOID_ISLAND


def test_native_route_is_never_interrupted_by_a_planned_bend():
    bot, backend = native_bot()
    p = bot.secondary_course
    sample(p,1.)
    leg = sample(p,2.)
    frame = analysis(secondary_route_checked=True, secondary_course=leg)
    bot._execute_rules(frame,42.)
    assert bot.opening_autopilot_active
    sample(p,3.)
    bot._execute_rules(frame,43.)
    assert bot.opening_autopilot_active
    bot._execute_rules(frame,44.)
    # The native leg runs to its end; a planned bend no longer hands the
    # helm to closed-loop steering mid-route.
    assert bot.opening_autopilot_active and not bot.autopilot_retry_pending
    assert backend.events == []  # no full-ahead pulse, mouse, map or weapon key


def test_live_analysis_prioritizes_water_leg_then_restores_cap_on_contact_loss(monkeypatch):
    from bot import BattleBot
    from core.ui import ScreenState
    from core.vision import CaptureZone
    from tests.test_battle_navigation import FixtureVision, FixtureDistanceReader, RecordingGamepad

    vision = FixtureVision(np.zeros((720,1280,3),np.uint8))
    mini = np.full((320,320,3),(100,85,25),np.uint8)
    contacts = [(170,160)]
    vision.minimap_bounds_source = "grid"
    monkeypatch.setattr(vision,"classify_screen",lambda _:ScreenState.BATTLE)
    monkeypatch.setattr(vision,"find_minimap",lambda _:mini)
    monkeypatch.setattr(vision,"analyze_minimap",lambda _:(contacts,False))
    monkeypatch.setattr(vision,"find_player_pose_on_minimap",lambda _:PlayerPose((96,160),(1.,0.)))
    monkeypatch.setattr(vision,"find_minimap_island_outlines",lambda _:[
        dict(points=[(.75,.15),(.85,.15),(.85,.25),(.75,.25)])])
    monkeypatch.setattr(vision,"find_capture_zones",lambda *a,**kw:[CaptureZone((205,160),18.,"A","neutral")])
    bot = BattleBot(1,{"secondary":{"range":8.},"strategy":{"pursue_enemies":True}},
                    vision=vision,distance_reader=FixtureDistanceReader(),gamepad=RecordingGamepad())
    bot.tick = 1
    for _ in range(5):
        state = bot.analyze()
    assert state.confirmed_cap and state.secondary_course and state.kinematic_rudder is not None
    goal,reason = bot._kinematic_target_normalized(state)
    assert goal == state.secondary_course.point and goal != state.nearest_enemy_normalized
    assert reason == "斜向接近" and state.secondary_course.throttle == 1.
    contacts.clear()
    state = bot.analyze()
    assert state.secondary_course is None and bot._kinematic_target_normalized(state)[1] == "占领点"


@pytest.mark.parametrize("reach", [8.,11.4])
@pytest.mark.parametrize("enemy_drift", [-.009,.009])
def test_sailing_trial(reach,enemy_drift):
    """Real planning and A/D forecast, independent lagged hull, moving red marker."""
    planner = SecondaryCourse()
    policy = SecondaryMovementController(pursue_enemies=True,secondary_range_km=reach)
    span, size = 50.,320
    x,y,ex,ey = .25,.5,.25+(reach+4.)/span,.5
    yaw,heading,rudder,speed = 0.,0.,0.,.078
    entry = None
    closest = math.inf
    sides = set()
    for tick in range(230):
        u,v = math.cos(heading),math.sin(heading)
        dx,dy = ex-x,ey-y
        distance = span*math.hypot(dx,dy)
        bearing = math.atan2(u*dy-v*dx,u*dx+v*dy)/math.pi
        closest = min(closest,distance)
        if entry is None and distance <= reach:
            entry = tick,abs(bearing)*180
        leg = planner.plan(player=(x,y),heading=(u,v),enemy=(ex,ey),reach=reach,span=span,
                           now=tick,allowed=lambda _:True)
        if leg is None:
            assert tick == 0
            continue
        if distance <= reach:
            assert leg.throttle == .5
        sides.add(leg.side)
        plan = Vision.plan_kinematic_rudder((size,size),PlayerPose((x*size,y*size),(u,v)),
            tuple(c*size for c in leg.point),[],map_span_km=span,speed_knots=30,speed_scale=5.22,
            turning_radius_km=.94,rudder_shift_seconds=17.3,yaw_response_seconds=4.,
            held_steering=True,initial_rudder=rudder,initial_yaw_rate=yaw,observed_speed_km_s=speed,
            throttle_fraction=leg.throttle,horizon_seconds=45.)
        cmd = policy.plan(SecondaryMovementInput(elapsed=tick,health=1.,visible_target=True,
            minimap_distance_km=distance,minimap_target_bearing=bearing,secondary_course=leg,
            kinematic_rudder=plan.rudder))
        for _ in range(4):
            dt = .25
            rudder += max(-dt/17.3,min(dt/17.3,cmd.rudder-rudder))
            speed += (.081*cmd.throttle*(1.-.24*abs(rudder))-speed)*(1.-math.exp(-dt/18.))
            yaw += (rudder*speed/.94-yaw)*(1.-math.exp(-dt/4.))
            heading += yaw*dt
            x += math.cos(heading)*speed*dt/span
            y += math.sin(heading)*speed*dt/span
            ey += enemy_drift*dt/span
    print(f"range={reach} drift={enemy_drift:+.3f}: entry={entry}, nearest={closest:.2f}")
    assert entry and entry[0] < 80 and 15. <= entry[1] <= 65.
    assert 5. < closest <= reach and len(sides) == 1
