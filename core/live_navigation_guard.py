"""Read-only cross-checks on the current game minimap, without using a cached pose."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class HelmFix:
    minimap: object
    point: tuple
    heading: tuple
    bow_near_shore: bool
    avoidance_rudder: float = 0.


def read_helm_fix(vision, frame, geometry, islands):
    mini = vision.find_minimap(frame)
    if (not geometry or mini is None or tuple(mini.shape[:2]) != geometry.get("shape")
            or geometry.get("bounds") != getattr(vision, "minimap_bounds", None)
            or geometry.get("source") != getattr(vision, "minimap_bounds_source", None)):
        return None
    pose = vision.find_player_pose_on_minimap(mini)
    if pose is None:
        return None
    h, w = mini.shape[:2]
    point = (pose.position[0] / w, pose.position[1] / h)
    if not (all(math.isfinite(v) and 0 <= v <= 1 for v in point)
            and .5 <= math.hypot(*pose.heading) <= 1.5):
        return None
    risk = (vision.find_island_risk(mini, pose, island_outlines=islands)
            if geometry.get("source") == "grid" and islands else None)
    return HelmFix(mini, point, pose.heading, risk is not None and risk.distance <= .022,
                   getattr(risk, "avoidance_rudder", 0.))
