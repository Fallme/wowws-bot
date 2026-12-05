"""Short, renewable side-pass legs in the game's north-up minimap coordinates."""
from dataclasses import dataclass
import math
import cv2

from core.terrain import rasterize
from core.tracking import MAP_FIX_MAX_GAP
from strategy.island_route import IslandRoutePlanner


@dataclass(frozen=True)
class SecondaryLeg:
    point: tuple[float, float]
    side: int
    angle_deg: float     # desired separation between bow and contact, not a turret measurement
    bearing: float       # signed helm goal / pi
    throttle: float
    phase: str


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


class SecondaryCourse:
    def __init__(self):
        self.reset()

    def reset(self):
        self.contact = self.seen = self.side = None
        self.gear = None
        self.samples = 0
        self.checked_at = None
        self.clear_samples = 0

    def clear_leg(self, islands, player, goal, clearance_ratio):
        if not islands:
            return False
        radius = max(2, math.ceil(256*clearance_ratio))
        # bot.py rebuilds the island list every analysis frame, so identity of
        # the list cannot key the cache; the island dictionaries themselves
        # persist, and keeping the old list alive prevents id reuse.
        key = tuple(id(island) for island in islands)
        if key != getattr(self, "_island_key", None) or radius != self._radius:
            land = rasterize(islands, size=256)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
            self._mask = cv2.dilate(land,kernel)
            self._islands, self._island_key, self._radius = islands,key,radius
        pixel = lambda point: tuple(round(v*255) for v in point)
        return IslandRoutePlanner._clear(self._mask,pixel(player),pixel(goal))

    def associated(self, enemy, now):
        return (self.contact is not None and enemy is not None and 0 <= now-self.seen <= MAP_FIX_MAX_GAP
                and math.dist(self.contact, enemy) <= .03)

    def plan(self, *, player, heading, enemy, reach, span, now, allowed, objective=None,
             cap=None, preferred_side=1, turn_lead_km=1.2, follow_detour=False):
        """No new course without consecutive live fixes and a traversable leg.

        'allowed' checks the actual leg against the current island map. A held
        side stays preferred until terrain, cap boundary or heading rules veto it.
        """
        if not all(math.isfinite(x) for x in (*player, *heading, *enemy, reach, span, now)):
            return None
        dx, dy = enemy[0]-player[0], enemy[1]-player[1]
        norm, h = math.hypot(dx,dy), math.hypot(*heading)
        if norm <= .0001 or h < .5 or min(span, reach) <= 0:
            return None
        same = self.associated(enemy, now)
        if not same:
            self.reset()
        previously_clear, self.checked_at = self.checked_at, None
        if self.seen is None or now > self.seen:
            self.samples += 1
        self.contact, self.seen = enemy, now
        ux, uy = dx/norm, dy/norm
        heading = (heading[0]/h, heading[1]/h)
        dist = norm*span
        holding = self.side is not None and dist <= reach + 1.
        if (self.samples < 2 or _dot(heading,(ux,uy)) < math.cos(math.radians(125 if holding else 70))):
            return None
        if objective is not None:
            ox, oy = objective[0]-player[0], objective[1]-player[1]
            ol = math.hypot(ox,oy)
            objective = (ox/ol,oy/ol) if ol > .005 else None
        if dist > reach + 4 and objective and _dot(objective,(ux,uy)) < .5:
            return None  # distant, off-route contact should not divert the ship from the cap

        radius = min(8., reach*.90)
        if dist >= reach:
            # Give the lagged A/D helm time to establish the angle *before* entry.
            lead = min(2., max(.4,turn_lead_km))
            angle = 16. + 16.*min(1.,max(0.,(reach+4.-dist)/(4.-lead)))
            phase, throttle = "斜向接近", 1.
        elif dist > radius:
            angle = 90. - 58.*(dist-radius)/(reach-radius)
            phase, throttle = "进入副炮射程", .75 if dist > (radius+reach)/2 else .5
        else:
            # A constant 30° would keep closing until collision. Near station
            # move across the contact; inside station open the range gradually.
            angle = min(115., 90.+30.*(radius-dist)/max(radius*.4,.1))
            phase, throttle = "侧向保距", .5
        # A moving map marker can jitter across a threshold for several frames.
        # Delay an upshift/downshift around the boundary, never the flank turn.
        mid = (radius+reach)/2
        band = min(.20, (reach-radius)/4)
        if self.gear == 1. and dist >= reach-band:
            throttle = 1.
        elif self.gear == .75 and mid-band <= dist <= reach+band:
            throttle = .75
        elif self.gear == .5 and dist <= mid+band:
            throttle = .5
        a = math.radians(angle)
        leg_length = min(max(2.2, reach*.32),4.)/span
        choices = []
        for side in (-1,1):
            vx = ux*math.cos(a)-side*uy*math.sin(a)
            vy = uy*math.cos(a)+side*ux*math.sin(a)
            dot = _dot(heading,(vx,vy))
            if dot < -.25:  # no about-turn to acquire a flank
                continue
            if follow_detour and (objective is None or _dot(objective,(vx,vy)) < .65):
                continue
            bearing = math.atan2(heading[0]*vy-heading[1]*vx, dot)/math.pi
            score = dot + (.35*_dot(objective,(vx,vy)) if objective else 0.)
            choices.append((side == self.side,score,side == preferred_side,side,bearing,vx,vy))
        for _,_,_,side,bearing,vx,vy in sorted(choices,reverse=True):
            for scale in (1.,.65):
                point = (player[0]+vx*leg_length*scale,player[1]+vy*leg_length*scale)
                if min(point) < .025 or max(point) > .975:
                    continue
                if cap and math.dist(point,cap[0]) >= cap[1]*.98:
                    continue
                if allowed(point):
                    self.clear_samples = (self.clear_samples+1 if self.side == side and previously_clear is not None
                                          and 0 < now-previously_clear <= MAP_FIX_MAX_GAP else 1)
                    self.checked_at = now
                    self.side = side
                    self.gear = throttle
                    return SecondaryLeg(point,side,angle,bearing,.25 if cap else throttle,phase)
        return None
