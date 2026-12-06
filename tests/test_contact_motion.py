"""Enemy minimap motion: lead the pursuit, reject jumps and jitter."""
from core.contact_motion import EnemyMotionEstimator


def test_steady_contact_gets_a_forward_lead():
    tracker = EnemyMotionEstimator()
    assert tracker.observe((0.30, 0.50), 10.0) is None
    velocity = tracker.observe((0.3003, 0.50), 11.0)
    assert velocity is not None
    assert abs(velocity[0] - 0.0003) < 1e-9 and abs(velocity[1]) < 1e-9
    predicted = tracker.predict((0.3003, 0.50), 11.0, 12.0)
    assert predicted is not None
    assert predicted[0] > 0.3003 and predicted[1] == 0.50
    # A 12 s lead moves the aim a ship-length or so, not across the map.
    assert predicted[0] - 0.3003 <= 0.06 + 1e-9


def test_jump_or_stale_fix_publishes_no_velocity():
    tracker = EnemyMotionEstimator()
    tracker.observe((0.30, 0.50), 10.0)
    assert tracker.observe((0.60, 0.50), 11.0) is None
    assert tracker.predict((0.60, 0.50), 11.0, 12.0) is None
    tracker.observe((0.6002, 0.50), 12.0)
    assert tracker.velocity(20.0) is None


def test_implausible_speed_is_rejected():
    tracker = EnemyMotionEstimator()
    tracker.observe((0.30, 0.50), 10.0)
    # 0.05 of the map in half a second is far beyond any ship.
    assert tracker.observe((0.35, 0.50), 10.5) is None


def test_missing_contact_clears_the_track():
    tracker = EnemyMotionEstimator()
    tracker.observe((0.30, 0.50), 10.0)
    tracker.observe((0.3003, 0.50), 11.0)
    tracker.observe(None, 12.0)
    assert tracker.velocity(12.0) is None