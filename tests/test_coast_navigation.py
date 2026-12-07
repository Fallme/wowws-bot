"""Offline tests: a symmetric coastline is a brake signal, not clear water."""
import math
import random

import cv2
import numpy as np

from core.tactical_geometry import TacticalMapGeometry
from strategy.opening_waypoint import safe_leg, stern_has_water, water_target
from core.vision import PlayerPose
from strategy.secondary_movement import SecondaryMovementController, SecondaryMovementInput
from tests.test_contact_trajectory_regression import native_bot, analysis


def test_backoff_and_first_leg_cannot_cut_the_intervening_island():
    im = np.full((256,256,3), (100,85,25), np.uint8)
    mask = np.zeros((256,256),np.uint8)
    cv2.rectangle(mask,(85,90),(112,158),1,-1)
    cv2.circle(mask,(179,128),7,1,-1)
    im[mask != 0] = (10,105,85)
    grid = TacticalMapGeometry((256,256),((0,0),(255,0),(255,255),(0,255)),256)
    player, cap = (.12,.5),(.7,.5)
    goal = water_target(im,grid,mask,player,cap,rng=random.Random(12))
    assert .5 < goal[0] < cap[0] and goal[1] == cap[1]
    leg = safe_leg(im,grid,mask,player,goal)
    assert leg and leg != goal and leg[0] > player[0]
    for t in np.linspace(0,1,101):
        x,y = [round(255*(a+(b-a)*t)) for a,b in zip(player,leg)]
        assert not mask[y,x]
    shorter = water_target(im,grid,mask,player,goal,tried=[goal],rng=random.Random(9))
    assert math.dist(player,shorter) < math.dist(player,goal)-.012
    assert water_target(im*0,grid,None,player,cap) is None


def test_native_keeps_helm_then_local_recovery_requires_a_confirmed_grounding():
    bot, backend = native_bot()
    frame = analysis(coast_checked=True, bow_near_shore=True, stern_water=True,
                     island_avoidance_rudder=0., speed_knots=9.3)
    bot._execute_rules(frame, 40.)
    assert backend.actual_notch == 4 and bot.opening_autopilot_active and not backend.events
    bot.opening_autopilot_active = False
    assert not bot._guard_coast(frame,41.)
    frame.speed_knots = .7
    frame.stern_water = False
    for t in (42.,45.,48.):
        assert not bot._guard_coast(frame,t)
    assert bot._guard_coast(frame,50.)
    assert backend.actual_notch == 0
    frame.stern_water = True
    assert bot._guard_coast(frame,53.)
    assert backend.actual_notch == -1
    frame.player_pose_cached = True
    assert bot._guard_coast(frame,54.)
    assert backend.actual_notch == 0 and bot.stuck_recovery.reverse_until is None


def test_stern_needs_water_at_every_cross_section():
    im = np.full((256,256,3),(100,85,25),np.uint8)
    coast = [{"points":[(.55,.45),(.65,.45),(.65,.55),(.55,.55)]}]
    pose = PlayerPose((128,128),(1.,0.))
    assert stern_has_water(im,pose,coast)
    im[:,116:121] = 0
    assert not stern_has_water(im,pose,coast)


def test_hostile_cap_slows_to_half_without_stopping():
    bot,backend = native_bot()
    bot._battle_capture_zone_layout = [dict(position=(.5,.5),radius=.08,state="hostile")]
    frame = analysis(minimap_player_normalized=(.5,.5))
    for t in (40.,41.,42.,43.):
        bot._execute_rules(frame,t)
        assert bot.opening_autopilot_active
    # Entering a red/white objective slows to half; a green friendly cap does
    # not. The route keeps the helm and the ship never stops.
    assert backend.actual_notch == 2


def test_real_cap_takes_priority_over_enemy_even_in_opening():
    policy = SecondaryMovementController(pursue_enemies=True)
    frame = SecondaryMovementInput(elapsed=1.,health=1.,visible_target=True,
        minimap_distance_km=5.,minimap_target_bearing=.6,capture_point_bearing=-.3,
        confirmed_cap=True,inside_capture_point=True)
    command = policy.plan(frame)
    assert command.throttle == .5 and command.rudder <= 0


def test_native_half_uses_hud_not_cached_gear_and_never_repeats_s_on_stale_order():
    from types import SimpleNamespace
    bot, backend = native_bot()
    orders = iter([None, 4, 4, 4, 2])
    bot.vision = SimpleNamespace(read_engine_order=lambda _: next(orders))
    bot._battle_capture_zone_layout = [dict(position=(.5,.5),radius=.08,state="neutral")]
    for t in (40.,42.,44.,46.,48.):
        bot._execute_rules(analysis(),t)
    assert backend.actual_notch == 2 and bot._native_slow and bot.opening_autopilot_active
    assert backend.events == [("tap","s"), ("tap","s")]


def test_unreadable_speed_still_reverses_off_the_coast():
    from tests.test_contact_trajectory_regression import native_bot, analysis
    bot, backend = native_bot()
    frame = analysis(coast_checked=True, bow_near_shore=True, stern_water=True,
                     island_avoidance_rudder=0., speed_knots=None)
    bot.opening_autopilot_active = False
    for now in (40., 42., 45., 48., 50., 53.):
        bot._guard_coast(frame, now)
    # A missing speed read must not hold the ship at STOP forever.
    assert backend.actual_notch == -1


def test_unconfirmed_stern_backs_off_instead_of_parking_for_the_rest_of_the_match():
    bot, backend = native_bot()
    frame = analysis(coast_checked=True, bow_near_shore=True, stern_water=False,
                     island_avoidance_rudder=0., speed_knots=.7)
    bot.opening_autopilot_active = False
    for now in (40., 42., 45., 48., 50.):
        bot._guard_coast(frame, now)
    # The stern ray never confirms water, but a beached bow may not sit at
    # STOP indefinitely: after 12 s the bot takes one short back-off.
    bot._guard_coast(frame, 63.)
    assert backend.actual_notch == -1
    assert bot._shore_reverse_attempts == 1


def test_secondary_slowdown_works_without_a_target_bearing():
    from strategy.secondary_movement import SecondaryMovementController, SecondaryMovementInput
    policy = SecondaryMovementController(pursue_enemies=True)
    command = policy.plan(SecondaryMovementInput(
        elapsed=60., health=1., visible_target=True, minimap_distance_km=8.,
        minimap_target_bearing=None, confirmed_cap=True, inside_capture_point=False,
    ))
    assert command.throttle == .5
