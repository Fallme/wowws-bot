"""Match a detected tactical-map island layer to a bundled fixed map.

The atlas stores normalized island polygons for known maps. Capture points
are deliberately not part of it: their ownership and circles are read live
every match, while the coastline geometry can be reused.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ATLAS_PATH = Path(__file__).resolve().parent.parent / "assets" / "map_atlas.json"


@dataclass(frozen=True)
class MapMatch:
    key: str
    name: str
    islands: tuple[dict, ...]
    score: float


@lru_cache(maxsize=1)
def load_atlas() -> dict:
    with ATLAS_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def _points(island) -> list:
    if isinstance(island, dict):
        return island.get("points") or []
    return island or []


def _centroid(points) -> tuple[float, float] | None:
    if len(points) < 3:
        return None
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))


def _area(points) -> float:
    total = 0.0
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _dicts(polygons) -> tuple[dict, ...]:
    out = []
    for polygon in polygons:
        points = [[float(p[0]), float(p[1])] for p in polygon if len(p) >= 2]
        if len(points) >= 3:
            out.append({"points": points, "area": _area(points)})
    return tuple(out)


def match_map(detected, *, threshold: float = 0.6, tolerance: float = 0.045,
              atlas: dict | None = None) -> MapMatch | None:
    """Return the best matching fixed map when enough coastlines agree."""
    atlas = atlas if atlas is not None else load_atlas()
    detected_centroids = [c for c in (_centroid(_points(item)) for item in detected or ()) if c]
    if len(detected_centroids) < 6:
        return None
    best: MapMatch | None = None
    for key, entry in atlas.items():
        atlas_centroids = [c for c in (_centroid(p) for p in entry.get("islands", ())) if c]
        if len(atlas_centroids) < 3:
            continue
        hits = 0
        for point in detected_centroids:
            if min(math.dist(point, other) for other in atlas_centroids) <= tolerance:
                hits += 1
        score = hits / len(detected_centroids)
        if score >= threshold and (best is None or score > best.score):
            best = MapMatch(key, str(entry.get("name") or key),
                            _dicts(entry.get("islands", ())), score)
    return best