"""Estimate a minimap contact's velocity so pursuit aims where it will be."""
import math


class EnemyMotionEstimator:
    """Keep a short, jump-tolerant velocity estimate for one contact.

    The minimap marker is a centroid that jitters by a pixel or two.  A
    velocity is only published when two fixes land close enough together in
    both space and time and the implied speed is physically plausible.
    """

    def __init__(
        self,
        *,
        match_radius: float = 0.08,
        min_gap_seconds: float = 0.5,
        max_gap_seconds: float = 2.5,
        stale_seconds: float = 4.0,
        max_speed_per_second: float = 0.0015,
    ):
        self.match_radius = max(0.01, float(match_radius))
        self.min_gap_seconds = max(0.1, float(min_gap_seconds))
        self.max_gap_seconds = max(self.min_gap_seconds, float(max_gap_seconds))
        self.stale_seconds = max(self.max_gap_seconds, float(stale_seconds))
        self.max_speed_per_second = max(1e-5, float(max_speed_per_second))
        self.reset()

    def reset(self):
        self._point = None
        self._at = None
        self._velocity = None
        self._velocity_at = None

    def observe(self, point, now):
        """Record a fresh fix; return the velocity if it is trustworthy."""
        if point is None or not all(math.isfinite(v) for v in point):
            self.reset()
            return None
        previous, previous_at = self._point, self._at
        self._point = (float(point[0]), float(point[1]))
        self._at = float(now)
        velocity = None
        if previous is not None and previous_at is not None:
            gap = now - previous_at
            if (
                self.min_gap_seconds <= gap <= self.max_gap_seconds
                and math.dist(point, previous) <= self.match_radius
            ):
                vx = (point[0] - previous[0]) / gap
                vy = (point[1] - previous[1]) / gap
                if 0 < math.hypot(vx, vy) <= self.max_speed_per_second:
                    velocity = (vx, vy)
        self._velocity = velocity
        self._velocity_at = float(now) if velocity is not None else None
        return velocity

    def velocity(self, now):
        if self._velocity is None or self._velocity_at is None:
            return None
        if now - self._velocity_at > self.stale_seconds:
            return None
        return self._velocity

    def predict(self, point, now, lead_seconds, *, max_shift: float = 0.06):
        """Return the contact projected along its track, or None."""
        velocity = self.velocity(now)
        if velocity is None or point is None:
            return None
        shift_x = velocity[0] * max(0.0, float(lead_seconds))
        shift_y = velocity[1] * max(0.0, float(lead_seconds))
        length = math.hypot(shift_x, shift_y)
        if length > max_shift:
            scale = max_shift / length
            shift_x *= scale
            shift_y *= scale
        return (
            min(1.0, max(0.0, point[0] + shift_x)),
            min(1.0, max(0.0, point[1] + shift_y)),
        )