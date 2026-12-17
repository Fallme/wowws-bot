"""Minimap-driven helm matching the sea-trial autopilot.

The sea-trial simulator plans on a coarse island grid, follows simplified
waypoints and continuously scores a forward corridor while adjusting the
helm every tick. This module ports that behaviour to the battle bot; the
caller supplies normalized minimap positions and fixed island polygons.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from pathfinding.core.diagonal_movement import DiagonalMovement
from pathfinding.core.grid import Grid
from pathfinding.finder.a_star import AStarFinder

GRID = 128
CORRIDOR_DISTANCES_M = (500.0, 900.0, 1400.0, 2000.0, 2700.0, 3500.0, 4200.0)
CORRIDOR_SIDE_M = (-150.0, 0.0, 150.0)
MAX_CLEARANCE_M = 4200.0
HEADING_OFFSETS_DEG = (0, 5, -5, 10, -10, 15, -15, 20, -20, 26, -26, 32, -32,
                       40, -40, 50, -50, 65, -65, 80, -80, 100, -100, 120, -120)


@dataclass(frozen=True)
class TrainedCommand:
    throttle: float
    rudder: float
    reason: str
    arrived: bool = False


def _polygon_signature(islands) -> tuple:
    signature = []
    for island in islands or ():
        points = island.get("points") if isinstance(island, dict) else island
        if not points:
            continue
        signature.append((len(points), round(points[0][0], 4), round(points[0][1], 4)))
    return tuple(signature)


class TrainedHelm:
    def __init__(self, *, map_span_km: float = 50.0):
        self.map_span_m = max(10.0, float(map_span_km)) * 1000.0
        self._signature = None
        self._blocked = None
        self._path: list[tuple[float, float]] = []
        self._goal = None
        self._last_progress_at = 0.0
        self._last_distance = None
        self._avoid_side = 0

    def reset(self):
        self._signature = None
        self._blocked = None
        self._path = []
        self._goal = None
        self._last_progress_at = 0.0
        self._last_distance = None
        self._avoid_side = 0

    # ---------------------------------------------------------------- grid
    def _build_grid(self, islands):
        blocked = np.zeros((GRID, GRID), dtype=np.uint8)
        scale = GRID / 1.0
        for island in islands or ():
            points = island.get("points") if isinstance(island, dict) else island
            if not points or len(points) < 3:
                continue
            polygon = np.array(
                [[int(round(p[0] * scale)), int(round(p[1] * scale))]
                 for p in points if len(p) >= 2],
                dtype=np.int32,
            )
            if len(polygon) >= 3:
                cv2.fillPoly(blocked, [polygon], 1)
        # Dilate so A* does not route through gaps the 500x300 m hull cannot
        # turn inside; the fine corridor check still handles the last km.
        blocked = cv2.dilate(blocked, np.ones((3, 3), np.uint8), iterations=1)
        self._blocked = blocked
        self._signature = _polygon_signature(islands)

    def _cell_blocked(self, x: float, y: float) -> bool:
        if self._blocked is None:
            return True
        cx = min(GRID - 1, max(0, int(x * GRID)))
        cy = min(GRID - 1, max(0, int(y * GRID)))
        return bool(self._blocked[cy, cx])

    def _corridor_clearance(self, x: float, y: float, heading: float) -> float:
        clearance = MAX_CLEARANCE_M
        for distance_m in CORRIDOR_DISTANCES_M:
            distance = distance_m / self.map_span_m
            for side_m in CORRIDOR_SIDE_M:
                side = side_m / self.map_span_m
                px = x + distance * math.cos(heading) - side * math.sin(heading)
                py = y + distance * math.sin(heading) + side * math.cos(heading)
                if not (0 <= px <= 1 and 0 <= py <= 1) or self._cell_blocked(px, py):
                    clearance = min(clearance, distance_m)
        return clearance

    def _segment_clear(self, start, end) -> bool:
        distance = math.dist(start, end)
        if distance <= 0:
            return True
        heading = math.atan2(end[1] - start[1], end[0] - start[0])
        steps = max(1, int(distance / (250.0 / self.map_span_m)))
        for index in range(steps + 1):
            ratio = index / steps
            x = start[0] + (end[0] - start[0]) * ratio
            y = start[1] + (end[1] - start[1]) * ratio
            for side_m in CORRIDOR_SIDE_M:
                side = side_m / self.map_span_m
                px = x - side * math.sin(heading)
                py = y + side * math.cos(heading)
                if self._cell_blocked(px, py):
                    return False
        return True

    def _plan(self, start, goal) -> list[tuple[float, float]]:
        if self._blocked is None:
            return []
        grid = Grid(matrix=(1 - self._blocked).astype(np.uint8))
        sx = min(GRID - 1, max(0, int(start[0] * GRID)))
        sy = min(GRID - 1, max(0, int(start[1] * GRID)))
        gx = min(GRID - 1, max(0, int(goal[0] * GRID)))
        gy = min(GRID - 1, max(0, int(goal[1] * GRID)))
        sx, sy = self._nearest_free(grid, sx, sy)
        gx, gy = self._nearest_free(grid, gx, gy)
        if (sx, sy) == (gx, gy):
            return [goal]
        finder = AStarFinder(diagonal_movement=DiagonalMovement.only_when_no_obstacle)
        path, _ = finder.find_path(grid.node(sx, sy), grid.node(gx, gy), grid)
        points = [((x + 0.5) / GRID, (y + 0.5) / GRID) for x, y in path]
        if not points:
            return []
        points.append(goal)
        simplified = [points[0]]
        anchor = start
        index = 1
        while index < len(points):
            picked = index
            for candidate in range(len(points) - 1, index - 1, -1):
                if self._segment_clear(anchor, points[candidate]):
                    picked = candidate
                    break
            simplified.append(points[picked])
            anchor = points[picked]
            index = picked + 1
        return simplified[1:] if simplified else []

    @staticmethod
    def _nearest_free(grid, x, y):
        for radius in range(0, 9):
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if max(abs(dx), abs(dy)) != radius:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < GRID and 0 <= ny < GRID and grid.walkable(nx, ny):
                        return nx, ny
        return x, y

    # ---------------------------------------------------------------- helm
    def plan(self, *, position, heading, goal, islands, now, coast_angle=0.,
             pixel_span=None) -> TrainedCommand | None:
        if position is None or heading is None or goal is None:
            return None
        length = math.hypot(*heading)
        if length < 1e-6 or not all(math.isfinite(v) for v in (*position, *heading, *goal)):
            return None
        bow = math.atan2(heading[1], heading[0])
        signature = _polygon_signature(islands)
        if signature != self._signature:
            self._build_grid(islands)
            self._path = []
            self._goal = None
        if self._blocked is None:
            return None
        goal = (float(goal[0]), float(goal[1]))
        distance_to_goal = math.dist(position, goal)
        if distance_to_goal * self.map_span_m <= 300:
            self._goal = None
            return TrainedCommand(0.0, 0.0, "已到达终点", arrived=True)
        if (self._goal is None or math.dist(goal, self._goal) > 0.02
                or (not self._path and now - self._last_progress_at >= 15)):
            self._goal = goal
            self._path = self._plan(position, goal)
            self._last_progress_at = now
            self._last_distance = None
        # Measure progress towards the current bend. A detour can initially
        # increase the distance to the destination. Count elapsed time once.
        while (len(self._path) > 1 and math.dist(position, self._path[0]) * self.map_span_m <= 600
               and self._segment_clear(position, self._path[1])):
            self._path.pop(0)
            self._last_distance = None
        if not self._path:
            return None
        waypoint = self._path[0] if len(self._path) > 1 else goal
        distance = math.dist(position, waypoint)
        tolerance = max(50 / self.map_span_m, 1 / pixel_span if pixel_span else 0)
        if self._last_distance is None or distance <= self._last_distance - tolerance:
            self._last_progress_at = now
            self._last_distance = distance
        elif now - self._last_progress_at >= 15:
            self._path = self._plan(position, goal)
            self._last_progress_at = now
            self._last_distance = None
            if not self._path:
                return None
            waypoint = self._path[0]
        desired = math.atan2(waypoint[1] - position[1], waypoint[0] - position[0])

        best_heading = desired
        best_clearance = -1.0
        best_offset = 0.0
        for offset_deg in HEADING_OFFSETS_DEG:
            candidate = desired + math.radians(offset_deg)
            clearance = self._corridor_clearance(position[0], position[1], candidate)
            if (self._avoid_side and offset_deg
                    and math.copysign(1, offset_deg) != self._avoid_side
                    and clearance < MAX_CLEARANCE_M):
                clearance -= 220.0
            if (clearance > best_clearance
                    or (clearance == best_clearance and abs(offset_deg) < abs(best_offset))):
                best_clearance = clearance
                best_heading = candidate
                best_offset = offset_deg
                if clearance >= MAX_CLEARANCE_M:
                    break
        self._avoid_side = (0 if best_clearance >= MAX_CLEARANCE_M
                            else 1 if best_offset > 0 else -1 if best_offset < 0 else self._avoid_side)
        error = (best_heading - bow + math.pi) % (2 * math.pi) - math.pi
        corrected = error - coast_angle
        rudder = max(-1.0, min(1.0, corrected * 2.2))
        if best_clearance < 650:
            throttle = 0.25
        elif best_clearance < 1100:
            throttle = 0.5
        elif best_clearance < 1900:
            throttle = 0.75
        else:
            error_deg = abs(math.degrees(error))
            throttle = 0.5 if error_deg >= 30 else 0.75 if error_deg >= 15 else 1.0
        if distance_to_goal < 0.02:
            throttle = min(throttle, 0.75)
        reason = (
            f"训练航法：{'贴岛避让' if best_clearance < MAX_CLEARANCE_M else '沿航点前进'}，"
            f"净空 {best_clearance:.0f} m，航向偏 {math.degrees(error):+.0f}°，"
            f"距终点 {distance_to_goal * self.map_span_m / 1000:.1f} km"
        )
        return TrainedCommand(throttle, rudder, reason)
