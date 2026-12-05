"""Forward-only WoWS screen-space predictor. No keyboard or real-vessel control."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DriveProfile:
    """Speed u and delivered shaft power p are fractions of their straight-line maxima."""
    gain: float                # normalized acceleration per second at unit force
    spool_seconds: float       # zero to rated engine POWER, not zero to max SPEED

    @classmethod
    def from_navigation(cls, navigation, max_knots):
        spec = navigation.get("propulsion")
        if spec is None:
            return None  # Unknown hull: keep generic steering, never borrow another hull's mass.

        def positive(value):
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("推进模型参数必须为有限正数")
            return value

        vmax = positive(max_knots) * 1.852 / 3.6  # HUD knots -> m/s, NOT minimap km/s
        # kW per metric tonne = m²/s³. Game time tuning is independent of map scale.
        gain = (.7457 * positive(spec["engine_hp"]) / positive(spec["displacement_t"])
                / vmax**2 * positive(spec.get("game_accel_factor", 4.0)))
        profile = cls(gain, positive(spec["forward_spool_seconds"]))
        t90 = spec.get("measured_0_to_90_seconds")
        if t90 is None:
            return profile
        # An optional straight, standing-start trial calibrates the hull gain
        # once on load. Keep the independently known engine ramp intact.
        seconds = positive(t90)
        if not 3 <= seconds <= 300:
            raise ValueError("0 至 90% 航速实测时间应在 3–300 秒之间")

        def final_speed(k):
            drive = cls(k, profile.spool_seconds)
            u = p = 0.
            steps = math.ceil(seconds / .25)
            for _ in range(steps):
                u, p = drive.step(u, p, 1., 1., seconds / steps)
            return u

        low, high = .0001, .4
        if not final_speed(low) <= .9 <= final_speed(high):
            raise ValueError("实测加速时间与所配主机升功率时间不一致")
        for _ in range(25):
            mid = .5 * (low + high)
            if final_speed(mid) < .9:
                low = mid
            else:
                high = mid
        return cls(.5 * (low + high), profile.spool_seconds)

    def ramp_power(self, power, telegraph, speed, retention, dt):
        gear = max(0., min(telegraph, 1.))
        # A telegraph notch is a speed order, not the tiny cruise power at
        # that speed. Allow more load while below the notch, then unload.
        underspeed = max(0., gear - speed / max(.2, retention))
        target = min(1., gear**3 + 2. * (1. - gear) * underspeed)
        # Removing engine load is quicker than building it. 0.20 is a model
        # assumption, not the game's (separate) reverse-engine spool time.
        travel = dt / (self.spool_seconds * (.20 if target < power else 1.))
        return power + max(-travel, min(target - power, travel))

    def step(self, speed, power, telegraph, retention, dt):
        """One <=1 s step: engine ramps, thrust accelerates mass against hull drag."""
        next_power = self.ramp_power(power, telegraph, speed, retention, dt)
        mean_power = .5 * (power + next_power)
        # At equilibrium P ~ v³. Limit the standstill thrust (P/v is singular).
        # The extra drag gives u=retention at settled full power and full helm.
        drag = speed**2 / max(.2, retention)**3
        force = mean_power / max(.25, speed) - drag
        if telegraph <= 0:  # STOP cuts forward thrust; braking must not accelerate a stalled ship.
            force = -drag - min(1., 3. * speed)
        return max(0., min(1.5, speed + dt * self.gain * force)), next_power


class DriveObserver:
    """Preserve shaft load across fresh frames; never invent telemetry in a capture gap."""
    def __init__(self):
        self.at = self.power = None

    def sample(self, profile, now, speed_ratio, previous_gear, retention):
        if speed_ratio is None:
            self.at = self.power = None
            return None
        if self.at is None or not 0 <= now - self.at <= 5 or previous_gear is None:
            self.power = min(1., (speed_ratio / max(.2, retention))**3)
        else:
            self.power = profile.ramp_power(self.power, previous_gear, speed_ratio, retention, now - self.at)
        self.at = now
        return self.power
