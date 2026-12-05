"""Verified water destinations on the game's normalized tactical map."""
import math
import random
from collections import deque

import cv2
import numpy as np

from core.terrain import outlines_from_mask, rasterize
from core.minimap_geometry import confirm_capture_zones
from strategy.island_route import IslandRoutePlanner


def stern_has_water(minimap, pose, outlines):
    """Short reverse needs a whole aft corridor, not just an empty endpoint."""
    h, w = minimap.shape[:2]
    px, py = pose.position[0]/w, pose.position[1]/h
    hx, hy = pose.heading
    length = math.hypot(hx, hy)
    if not outlines or not .5 <= length <= 1.5:
        return False
    hx, hy = hx/length, hy/length
    land = rasterize(outlines, size=256)
    hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
    for d in np.linspace(.014, .07, 20):
        water_samples = 0
        for side in np.linspace(-.008, .008, 7):
            x, y = px-hx*d-hy*side, py-hy*d+hx*side
            if not (.01 < x < .99 and .01 < y < .99) or land[int(y*256), int(x*256)]:
                return False
            hue, sat, val = hsv[int(y*h), int(x*w)]
            if 78 <= int(hue) <= 127 and sat >= 35 and val >= 20:
                water_samples += 1
            elif not (sat < 35 and val >= 45):
                return False
        # The white player arrow / thin grey grid may cover one edge.
        if water_samples < 5:
            return False
    return True


def reference_land(vision, image):
    finder = getattr(vision, "find_minimap_island_outlines", None)
    if not callable(finder):
        return None
    mini = vision.find_minimap(image)
    if mini is None or getattr(vision, "minimap_bounds_source", None) != "grid":
        return None
    return rasterize(finder(mini), size=256)


def select_cap(zones, player, spawn):
    inside = [z for z in zones if math.dist(player, z["position"]) <= .96*z["radius"]]
    if inside:
        return min(inside, key=lambda z: math.dist(player, z["position"]))
    dx, dy = .5-spawn[0], .5-spawn[1]
    size = math.hypot(dx, dy)
    if size < .015:
        return None
    def depth(p):
        return ((p[0]-.5)*dx + (p[1]-.5)*dy)/size
    ahead = [z for z in zones if z.get("radius", 0) > 0 and depth(z["position"]) >= depth(player)-.015]
    return min(ahead, key=lambda z: (z.get("state") == "friendly",
                                     depth(z["position"]) < -.04, math.dist(player, z["position"])), default=None)


def opening_caps(vision, frames, player):
    """Vote on the visible resident minimap; do not trust a single circle."""
    if not callable(getattr(vision, "find_capture_zones", None)):
        return []
    votes = deque(maxlen=5)
    shape = None
    for frame in frames:
        mini = vision.find_minimap(frame)
        if mini is None or getattr(vision, "minimap_bounds_source", None) != "grid":
            continue
        h, w = mini.shape[:2]
        if shape != (h, w):
            votes.clear()
            shape = h, w
        detections = vision.find_capture_zones(mini, player=(round(player[0]*w), round(player[1]*h)))
        fixed = confirm_capture_zones(votes, detections, mini.shape)
        if fixed:
            return [dict(position=(z.center[0]/w, z.center[1]/h), radius=z.radius/min(h,w),
                         state=z.state, label=z.label) for z in fixed]
    return []


def _map_masks(image, geometry, land):
    hsv = cv2.cvtColor(cv2.resize(geometry.rectify(image), (256, 256)), cv2.COLOR_BGR2HSV)
    # Open-water maps range from saturated blue to a nearly grey slate
    # (S≈25 on overcast layouts), so a high saturation floor silently marks
    # the whole sea as unknown and every candidate waypoint is rejected.
    water = cv2.inRange(hsv, (78, 18, 15), (127, 255, 255))
    # Thin grid lines divide otherwise continuous sea; never fill actual
    # coloured land or an unverified wide patch covered by the interface.
    water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    solid = cv2.inRange(hsv, (8,40,30), (77,255,255)) != 0
    if land is not None:
        solid |= land != 0
    water[solid] = 0
    water[[0,-1], :] = water[:, [0,-1]] = 0
    return water, solid.astype(np.uint8)


def safe_leg(image, geometry, land, player, goal):
    """The first click must be reachable without cutting a mapped coastline."""
    water, solid = _map_masks(image, geometry, land)
    if land is None:
        solid = (water == 0).astype(np.uint8)
    xy = lambda p: tuple(min(255,max(0,round(i*255))) for i in p)
    start, end = xy(player), xy(goal)
    if solid[start[1],start[0]]:
        return None
    buffer = cv2.dilate(solid,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
    if IslandRoutePlanner._clear(buffer,start,end):
        return goal
    route = IslandRoutePlanner().waypoint((256,256), tuple(v*256 for v in player),
        tuple(v*256 for v in goal), outlines_from_mask(solid), clearance_ratio=.03)
    if route is None:
        return None
    leg = tuple(v/256 for v in route)
    if (math.dist(player,leg) < .035 or
            sum((b-a)*(c-a) for a,b,c in zip(player,leg,goal)) <= 0 or
            not IslandRoutePlanner._clear(buffer,start,xy(leg))):
        return None
    margin = cv2.distanceTransform(water, cv2.DIST_L2, 5)
    x,y = xy(leg)
    return leg if margin[y,x] >= 3 else None


def water_target(image, geometry, land, player, goal, *, clearance=.012, cap_radius=0., tried=(), rng=random):
    """Try goal, then bounded, progressively shorter distances along its inbound ray."""
    d = math.dist(goal, player)
    if d < .035:
        return None
    water, _ = _map_masks(image, geometry, land)
    margin = cv2.distanceTransform(water, cv2.DIST_L2, 5)
    ux, uy = (goal[0]-player[0])/d, (goal[1]-player[1])/d
    # For an enemy-half goal never shorten beyond mid-map; if the goal
    # itself is a near-side cap, keep a positive advance toward that cap.
    inward = (.5-player[0], .5-player[1])
    depth = lambda p: (p[0]-.5)*inward[0]+(p[1]-.5)*inward[1]
    retreat = max((d - math.dist(player, t) + rng.uniform(.014,.028) for t in tried), default=0.)
    retreat = max(0., retreat)
    for _ in range(24):
        p = goal[0]-ux*retreat, goal[1]-uy*retreat
        if d-retreat < .035 or (retreat > cap_radius*.92 and depth(goal) > .0001 and depth(p) < 0):
            break
        if (min(p) > .02 and max(p) < .98 and all(math.dist(p,t) >= .012 for t in tried)
                and margin[round(p[1]*255),round(p[0]*255)] >= max(2., clearance*256)):
            return p
        retreat += rng.uniform(.014,.028)
    return None
