"""Fixed-map atlas matching for the tactical coastline layer."""
import math

import pytest

from bot import BattleBot
from core.map_atlas import match_map

RECTS_ONE = [
    (0.10, 0.10), (0.60, 0.60), (0.30, 0.70),
    (0.20, 0.40), (0.75, 0.20), (0.45, 0.85),
]
RECTS_TWO = [
    (0.80, 0.10), (0.10, 0.80), (0.50, 0.30),
    (0.20, 0.20), (0.70, 0.75), (0.85, 0.55),
]


def rect(x, y, size=0.10):
    return [[x, y], [x + size, y], [x + size, y + size], [x, y + size]]


ATLAS = {
    "m1": {"name": "Test_One", "islands": [rect(x, y) for x, y in RECTS_ONE]},
    "m2": {"name": "Test_Two", "islands": [rect(x, y) for x, y in RECTS_TWO]},
}


def detected_from(entry):
    return [{"points": [[p[0] + 0.005, p[1] - 0.005] for p in island]}
            for island in entry["islands"]]


def test_matching_map_is_returned_with_its_fixed_islands():
    match = match_map(detected_from(ATLAS["m1"]), atlas=ATLAS)
    assert match is not None
    assert match.name == "Test_One"
    assert len(match.islands) == 6
    assert match.score == 1.0
    assert match.islands[0]["area"] == pytest.approx(0.01)


def test_unknown_coastline_falls_back_to_live_detection():
    detected = [rect(x, y) for x, y in [
        (0.42, 0.11), (0.12, 0.42), (0.72, 0.82),
        (0.52, 0.15), (0.18, 0.55), (0.62, 0.90),
    ]]
    assert match_map(detected, atlas=ATLAS) is None


def test_too_few_islands_are_not_matched():
    assert match_map(detected_from(ATLAS["m1"])[:5], atlas=ATLAS) is None


def test_huge_round_contour_is_removed_even_without_zone_data():
    disc = {"points": [[0.5 + 0.2 * math.cos(a), 0.5 + 0.2 * math.sin(a)]
                       for a in [i * math.pi / 8 for i in range(16)]]}
    assert BattleBot._strip_capture_rings([disc], []) == []


def test_capture_ring_is_removed_but_islands_inside_the_zone_are_kept():
    ring = {"points": [[0.5 + 0.2 * math.cos(a), 0.5 + 0.2 * math.sin(a)]
                       for a in [i * math.pi / 8 for i in range(16)]]}
    small = {"points": [[0.56, 0.56], [0.58, 0.56], [0.58, 0.58], [0.56, 0.58]]}
    zones = [{"position": (0.5, 0.5), "radius": 0.2}]

    kept = BattleBot._strip_capture_rings([ring, small], zones)

    assert kept == [small]