"""Offline drive/helm tests; no windows, real keys or game process."""
from types import SimpleNamespace

import pytest

from bot import BattleBot
from config_loader import load_ship_config
from core.vision import PlayerPose, Vision
from strategy.ship_dynamics import DriveProfile, DriveObserver


def hull(name):
    nav = load_ship_config(name)["navigation"]
    return DriveProfile.from_navigation(nav, nav["speed"])


def run(profile, seconds, gear=1., retention=1., state=(0., 0.), dt=.25):
    for _ in range(round(seconds / dt)):
        state = profile.step(*state, gear, retention, dt)
    return state


@pytest.mark.parametrize("ship,spool", [("pommern", 60), ("napoli", 40)])
def test_propulsion_is_not_an_instant_speed_order(ship, spool):
    drive = hull(ship)
    u, p = run(drive, 1)
    assert 0 < u < .05 and p == pytest.approx(1 / spool)
    u, p = run(drive, 240)
    assert (u, p) == pytest.approx((1., 1.), abs=.001)
    u, p = run(drive, 240, retention=.76, state=(u, p))
    assert u == pytest.approx(.76, abs=.001)
    assert run(drive, 1, .5, state=(1., 1.))[0] > .9
    assert run(drive, 200, .5, state=(1., 1.))[0] == pytest.approx(.5, abs=.01)
    assert 0 < run(drive, 1, 0, state=(.4, 1.))[0] < .4
    assert run(drive, 1, 0, state=(0, 1.))[0] == 0


def test_power_mass_and_measured_acceleration_affect_rollout():
    nav = load_ship_config("pommern")["navigation"]
    drive = hull("pommern")
    assert run(hull("napoli"), 25)[0] > run(drive, 25)[0]
    nav["propulsion"]["displacement_t"] *= 2
    heavy = DriveProfile.from_navigation(nav, nav["speed"])
    assert run(heavy, 25)[0] < run(drive, 25)[0]
    nav["propulsion"]["measured_0_to_90_seconds"] = 68.
    tuned = DriveProfile.from_navigation(nav, nav["speed"])
    assert run(tuned, 68)[0] == pytest.approx(.9, abs=.001)
    assert run(tuned, 30)[1] == pytest.approx(.5)  # spool not overwritten by t90
    nav["propulsion"]["measured_0_to_90_seconds"] = 3.
    with pytest.raises(ValueError):
        DriveProfile.from_navigation(nav, nav["speed"])


def test_partial_telegraph_tracks_archived_pommern_trial_without_instant_acceleration():
    # Human screenshots are 12–18 s apart; these are coarse intervals, not exact taps.
    drive = hull("pommern")
    state = (0., 0.)
    for dt, gear, observed in [(18, .25, 7.7), (15, .5, 15.5), (16, .75, 23.4), (12, 1., 27.8)]:
        state = run(drive, dt, gear, state=state)
        assert state[0] * 31 == pytest.approx(observed, abs=4.)


@pytest.mark.parametrize("side", [-1, 1])
def test_residual_yaw_does_not_trigger_more_helm_into_the_turn(side):
    plan = Vision.plan_kinematic_rudder(
        (500, 500), PlayerPose((200, 250), (1., 0.)), (450, 250), [],
        speed_knots=31., speed_scale=5.22, held_steering=True, drive_profile=hull("pommern"),
        initial_power=.5, initial_rudder=.5*side, initial_yaw_rate=.06*side,
        yaw_response_seconds=4., horizon_seconds=45., observed_speed_km_s=.05)
    assert plan.rudder * side <= 0


def test_drive_load_is_not_reset_on_each_image_or_carried_across_gaps():
    drive, observer = hull("pommern"), DriveObserver()
    assert observer.sample(drive, 10., 0., None, 1.) == 0.
    assert observer.sample(drive, 12., 0., 1., 1.) == pytest.approx(2/60)
    assert observer.sample(drive, 12., 0., 1., 1.) == pytest.approx(2/60)
    assert observer.sample(drive, 26., .5, 1., 1.) == pytest.approx(.5**3)
    assert observer.sample(drive, 27., None, 1., 1.) is None


def test_takeover_uses_fresh_hud_at_a_crawl_and_safe_bound_when_blind():
    gamepad = SimpleNamespace(last_dispatch=SimpleNamespace(throttle_notch=4))
    bot = BattleBot(1, load_ship_config("napoli"), vision=Vision(), gamepad=gamepad)
    bot._cached_speed_knots, bot._cached_speed_observed_at = 2., 20.
    unit = 5.22 * 1.852 / 3600
    speed, power, source = bot._drive_seed(21., 0.)
    assert speed == pytest.approx(2*unit) and power < .01 and source == "hud"
    assert bot._drive_seed(23., 23*unit)[2] == "minimap"
    speed, power, source = bot._drive_seed(25., None)
    assert speed == pytest.approx(35.5*unit) and power is None and source == "unobserved_upper_bound"


def test_planner_uses_speed_and_momentum_not_just_telegraph():
    args = dict(horizon_seconds=30, speed_knots=31., speed_scale=5.22,
                held_steering=True, drive_profile=hull("pommern"))
    def endpoint(u, p):
        return Vision.plan_kinematic_rudder((500, 500), PlayerPose((200, 250), (1, 0)),
            (440, 250), [], observed_speed_km_s=u*31*1.852/3600*5.22, initial_power=p,
            throttle_fraction=1., **args).predicted_endpoint[0]
    assert endpoint(1, 1) > endpoint(.1, .8) > endpoint(.1, 0)


def test_custom_ship_does_not_inherit_pommern_engine(monkeypatch):
    monkeypatch.setenv("WOWS_CUSTOM_SHIP_NAME", "TEST")
    monkeypatch.setenv("WOWS_CUSTOM_SECONDARY_RANGE", "10")
    nav = load_ship_config("custom")["navigation"]
    assert DriveProfile.from_navigation(nav, nav["speed"]) is None
