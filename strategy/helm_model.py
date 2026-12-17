"""Estimated physical helm and fresh minimap motion, independent of key IO."""

import math


class YawMotion:
    """Fresh clockwise angular velocity from the minimap bow, in rad/s."""

    def __init__(self):
        self.anchor = None
        self.rate = None
        self.observed_at = None

    def observe(self, heading, now):
        angle = math.atan2(heading[1], heading[0])
        if self.anchor is None:
            self.anchor = (angle, now)
            return
        previous, stamp = self.anchor
        dt = now - stamp
        if dt <= 0 or dt > 5:
            self.__init__()
            self.anchor = (angle, now)
            return
        if dt < 1:
            return
        delta = math.atan2(math.sin(angle - previous), math.cos(angle - previous))
        self.anchor = (angle, now)
        rate = delta / dt
        if abs(rate) > math.radians(15):
            self.rate = self.observed_at = None
            return
        self.rate = rate if self.rate is None else .5 * (self.rate + rate)
        self.observed_at = now

    def fresh_rate(self, now):
        return self.rate if self.observed_at is not None and 0 <= now - self.observed_at <= 3 else None


class HelmModel:
    def __init__(self, shift_seconds=15.0, *, held_rudder=False):
        self.shift_seconds = max(1.0, float(shift_seconds))
        self.actual = 0.0
        self.order = 0.0
        self.updated_at = None
        self.held_rudder = held_rudder

    def advance(self, now):
        if self.updated_at is not None:
            if now < self.updated_at:
                return self.actual
            travel = max(0.0, now - self.updated_at) / self.shift_seconds
            self.actual += max(-travel, min(self.order - self.actual, travel))
        self.updated_at = now
        return self.actual

    def coast_angle(self, now, speed_km_s, radius_km, yaw_rate, yaw_response_seconds):
        """Heading change in radians after releasing A/D at the current speed."""
        rudder = self.advance(now)
        # As the rudder returns linearly to zero its remaining impulse is
        # triangular. The existing angular velocity decays independently.
        turn_rate = rudder * speed_km_s / radius_km
        slew_angle = .5 * turn_rate * abs(rudder) * self.shift_seconds
        return slew_angle + (yaw_rate if yaw_rate is not None else turn_rate) * yaw_response_seconds

    def command(self, value, now):
        self.advance(now)
        # A held keys requests full rudder; the physical rudder still slews.
        magnitude = 0.0 if abs(value) < 0.10 else (1.0 if self.held_rudder or abs(value) >= 0.68 else 0.5)
        self.order = math.copysign(magnitude, value)


class MapMotion:
    """Estimate map km/s across multi-second windows; reject pose jumps."""

    def __init__(self):
        self.anchor = None
        self.speed = None
        self.course = None
        self.observed_at = None

    def observe(self, position, now, map_span_km, *, pixel_span=400):
        if self.anchor is None:
            self.anchor = (position, now)
            return
        old_position, old_time = self.anchor
        dt = now - old_time
        if dt > 12 or dt <= 0:
            self.course = None
            self.anchor = (position, now)
            self.speed = None
            self.observed_at = None
            return
        if dt < 3:
            return
        distance = math.dist(position, old_position)
        speed = distance * map_span_km / dt
        self.anchor = (position, now)
        if not 0 <= speed <= 0.20:
            self.course = None
            self.speed = None
            self.observed_at = None
            return
        self.speed = speed if self.speed is None else self.speed * 0.5 + speed * 0.5
        self.course = (tuple((v-u)/distance for v, u in zip(position, old_position))
                       if distance * pixel_span >= 3 else None)
        self.observed_at = now

    def fresh_speed(self, now):
        if self.observed_at is None or not 0 <= now - self.observed_at <= 5:
            return None
        return self.speed

    def fresh_course(self, now):
        return self.course if self.fresh_speed(now) is not None else None
