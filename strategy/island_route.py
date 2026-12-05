"""Persistent, clearance-aware routes through the confirmed island layer."""

import math

import cv2
import numpy as np
from pathfinding.core.diagonal_movement import DiagonalMovement
from pathfinding.core.grid import Grid
from pathfinding.finder.a_star import AStarFinder

from core.terrain import exclude_player_land, rasterize


class IslandRoutePlanner:
    SIZE = 128
    # A geometric objective can fall on an island even though the nearby
    # navigable water is perfectly reachable.  The map centre is only a
    # coarse objective, so allow a bounded snap to that nearby water instead
    # of turning a valid route into a permanent navigation block.
    GOAL_SNAP_RATIO = 0.20

    def __init__(self):
        self.reset()

    def reset(self):
        self.path = []
        self.key = None
        self.goal = None

    @staticmethod
    def _clear(mask, start, end):
        # Supercover traversal checks both cells at a diagonal corner. A thin
        # Bresenham line skipped them, undoing A*'s no-corner-cutting rule when
        # smoothing its path into long waypoints.
        x, y = map(int, start)
        end_x, end_y = map(int, end)
        height, width = mask.shape
        if not (0 <= x < width and 0 <= y < height
                and 0 <= end_x < width and 0 <= end_y < height) or mask[y, x]:
            return False
        nx, ny = abs(end_x - x), abs(end_y - y)
        sx, sy = (1 if end_x > x else -1), (1 if end_y > y else -1)
        ix = iy = 0
        while ix < nx or iy < ny:
            decision = (1 + 2 * ix) * ny - (1 + 2 * iy) * nx
            if decision == 0:
                if mask[y, x + sx] or mask[y + sy, x]:
                    return False
                x, y, ix, iy = x + sx, y + sy, ix + 1, iy + 1
            elif decision < 0:
                x, ix = x + sx, ix + 1
            else:
                y, iy = y + sy, iy + 1
            if mask[y, x]:
                return False
        return True

    def waypoint(
        self,
        shape,
        player,
        target,
        islands,
        *,
        clearance_ratio=.022,
        goal_snap_ratio=GOAL_SNAP_RATIO,
    ):
        if player is None or target is None:
            return None
        height, width = shape[:2]
        if min(height, width) <= 0:
            return None
        coords = np.array([player, target], dtype=float) / [width, height]
        if not np.all(np.isfinite(coords)) or np.any(coords < 0) or np.any(coords >= 1):
            return None
        if not islands:
            self.reset()
            return target
        islands = exclude_player_land(
            islands, (player[0] / width, player[1] / height),
        )
        if not islands:
            self.reset()
            return target
        n = self.SIZE
        land = rasterize(islands, size=n * 4)
        # Area pooling keeps narrow coastlines; nearest-neighbour downsampling
        # could erase a thin island and create a fictitious passage.
        land = (cv2.resize(land.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        radius = max(1, math.ceil(n * clearance_ratio))
        mask = cv2.dilate(land, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2))
        mask[[0, -1], :] = 1
        mask[:, [0, -1]] = 1
        start, goal = [tuple(np.clip(np.rint(p * (n - 1)), 0, n - 1).astype(int)) for p in coords]
        original_goal = goal
        key = mask.tobytes()
        # Only the safety margin around a waterborne starting position may be
        # relaxed. Actual land remains impassable, including next to the ship.
        local = np.zeros_like(mask)
        cv2.circle(local, start, radius, 1, -1)
        # A mistaken arrow on land is not permission to carve a passage.
        # Relax only inflated water cells around a genuinely waterborne start.
        if land[start[1], start[0]]:
            self.reset()
            return None
        mask[(local > 0) & (land == 0)] = 0
        mask[[0, -1], :] = 1
        mask[:, [0, -1]] = 1
        if mask[start[1], start[0]]:
            return None
        if mask[goal[1], goal[0]]:
            # The nearest blue pixel may be an isolated lagoon. Snap only
            # into the ship's connected component, without cutting corners.
            _, components = cv2.connectedComponents(1-mask, connectivity=4)
            ys, xs = np.where(components == components[start[1], start[0]])
            distances = (xs-goal[0])**2 + (ys-goal[1])**2
            index = int(np.argmin(distances))
            snap_limit = max(radius+2, int(round(n*float(goal_snap_ratio))))
            if distances[index] > snap_limit**2:
                return None
            goal = (int(xs[index]), int(ys[index]))
        if self.goal is not None and math.dist(goal, self.goal) <= 2 and key == self.key:
            while len(self.path) > 1 and math.dist(start, self.path[0]) <= 2:
                self.path.pop(0)
            if self.path and self._clear(mask, start, self.path[0]):
                return (self.path[0][0] / (n - 1) * width, self.path[0][1] / (n - 1) * height)
        self.reset()
        if self._clear(mask, start, goal):
            return target if goal == original_goal else (goal[0] / (n - 1) * width, goal[1] / (n - 1) * height)
        clearance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        weights = np.where(mask, 0, 1 + 2 / np.maximum(clearance, 1))
        grid = Grid(matrix=weights)
        finder = AStarFinder(diagonal_movement=DiagonalMovement.only_when_no_obstacle)
        path, _ = finder.find_path(grid.node(*start), grid.node(*goal), grid)
        if not path:
            return None
        points = [(node.x, node.y) for node in path]
        # Retain line-of-sight corners so a tiny position change does not make
        # successive frames choose opposite sides of the same island.
        anchor = start
        index = 1
        while index < len(points):
            farthest = index
            while farthest + 1 < len(points) and self._clear(mask, anchor, points[farthest + 1]):
                farthest += 1
            anchor = points[farthest]
            self.path.append(anchor)
            index = farthest + 1
        self.goal, self.key = goal, key
        if not self.path:
            return None
        point = self.path[0]
        return (point[0] / (n - 1) * width, point[1] / (n - 1) * height)
