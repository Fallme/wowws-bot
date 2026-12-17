from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core.minimap_geometry import confirm_capture_zones, merge_capture_zones, minimap_grid_bounds
from core.vision import CaptureZone, Vision


@pytest.mark.parametrize("width,height", [(1280, 720), (1366, 768), (3440, 1440), (3840, 2160)])
def test_resized_client_keeps_bow_position_and_direction(width, height):
    image = cv2.imread("tests/fixtures/live_battle.png")
    scale = height / image.shape[0]
    scaled = cv2.resize(image, None, fx=scale, fy=scale)
    frame = np.zeros((height, width, 3), np.uint8)
    offset = width - scaled.shape[1]
    frame[:, offset:] = scaled
    vision = Vision(screen_capture=object())
    pose = vision.find_player_pose_on_minimap(vision.find_minimap(frame))
    assert vision.minimap_bounds_source == "grid"
    left, top = vision.minimap_bounds[:2]
    assert (pose.position[0] + left - offset) / scale == pytest.approx(2026, abs=4)
    assert (pose.position[1] + top) / scale == pytest.approx(1057, abs=4)
    assert pose.heading[0] < -.5 and pose.heading[1] > .5


@pytest.mark.parametrize("name,order", [
    ("autopilot_no_yellow_ring", 4),
    ("live_run_20260829/09_autopilot_active", 3),
    ("battle_low_contrast_1440", 0),
])
def test_compact_hud_recovers_grid_and_engine_order(name, order):
    source = cv2.imread(f"tests/fixtures/{name}.png")
    scale = 720 / source.shape[0]
    frame = np.zeros((720, 1280, 3), np.uint8)
    scaled = cv2.resize(source, None, fx=scale, fy=scale)
    middle = scaled.shape[1] // 2
    frame[:, :middle] = scaled[:, :middle]
    frame[:, middle - scaled.shape[1]:] = scaled[:, middle:]
    assert minimap_grid_bounds(frame) is not None
    assert Vision.read_engine_order(frame) == order


def layer(offset=0):
    return [
        CaptureZone((100 + offset, 200), 40, "A", "neutral"),
        CaptureZone((300 + offset, 205), 41, "B", "friendly"),
        CaptureZone((500 + offset, 200), 40, "C", "hostile"),
    ]


def test_point_layer_requires_three_complete_consecutive_frames():
    samples = deque(maxlen=5)
    assert confirm_capture_zones(samples, layer(), (600, 600, 3)) is None
    assert confirm_capture_zones(samples, layer(2), (600, 600, 3)) is None
    confirmed = confirm_capture_zones(samples, layer(1), (600, 600, 3))
    assert confirmed is not None
    assert [zone.label for zone in confirmed] == ["A", "B", "C"]
    assert confirmed[0].center[0] == 101


def test_occluded_c_does_not_invalidate_a_or_b_votes():
    samples = deque(maxlen=5)
    for offset in (0, 1):
        assert confirm_capture_zones(samples, layer(offset), (600, 600, 3)) is None
    shape = (600, 600, 3)
    assert [z.label for z in confirm_capture_zones(samples, layer()[:2], shape)] == ["A","B"]
    assert [z.label for z in confirm_capture_zones(samples, layer(2), shape)] == ["A","B","C"]


def test_merge_supplements_a_without_moving_it_or_duplicating_labels():
    shape = (600, 600, 3)
    locked = layer()[:1]
    updated = merge_capture_zones(locked, layer(2), shape)
    assert updated[0].center == locked[0].center
    assert [z.label for z in updated] == list("ABC")
    conflict = CaptureZone((529, 499), 40, "B", "friendly")
    assert merge_capture_zones(updated, [conflict], shape) == updated
    assert merge_capture_zones(updated, [], shape) == updated


def grid_frame(width, height, size, inset=8):
    frame = np.full((height, width, 3), 30, np.uint8)
    left, top = width - inset - size, height - inset - size
    for offset in np.linspace(0, size, 11).round().astype(int):
        cv2.line(frame, (left + offset, top), (left + offset, top + size), (110, 110, 110), 1)
        cv2.line(frame, (left, top + offset), (left + size, top + offset), (110, 110, 110), 1)
    return frame, (left, top, left + size, top + size)


@pytest.mark.parametrize("width,height,size", [
    (1366, 768, 280), (1920, 1080, 320), (2560, 1440, 670),
    (3840, 2160, 400), (3840, 2160, 900), (1600, 1200, 850), (3440, 1440, 500),
    (5120, 1440, 240), (3440, 1440, 200),
])
def test_grid_follows_ui_size_independent_of_resolution(width, height, size):
    frame, bounds = grid_frame(width, height, size)
    assert minimap_grid_bounds(frame) == pytest.approx(bounds, abs=4)


def test_blank_and_port_pages_are_not_grid_anchors():
    assert minimap_grid_bounds(np.zeros((1080, 1920, 3), np.uint8)) is None
    assert minimap_grid_bounds(cv2.imread(str(Path("tests/fixtures/port_ship_selected.png")))) is None


def test_same_resolution_ui_resize_refreshes_bounds_and_missing_anchor_expires(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("core.vision.time.monotonic", lambda: now[0])
    vision = Vision(screen_capture=object())
    initial_bounds = None
    for stamp, size in ((0, 320), (1, 450), (2, 450), (3, 450)):
        now[0] = stamp
        frame, bounds = grid_frame(1920, 1080, size)
        vision.find_minimap(frame)
        if stamp == 0:
            initial_bounds = vision.minimap_bounds
        expected = initial_bounds if stamp in (1, 2) else bounds
        assert vision.minimap_bounds == pytest.approx(expected, abs=4)
        assert vision.minimap_bounds_source == "grid"
    now[0] = 9
    vision.find_minimap(np.zeros_like(frame))
    assert vision.minimap_bounds_source == "ratio_fallback"


def test_same_size_crop_origin_change_clears_navigation_and_pose():
    from bot import BattleBot
    vision = SimpleNamespace(minimap_bounds=(100, 100, 500, 500), minimap_bounds_source="grid")
    bot = BattleBot(1, {"strategy": {}}, vision=vision, gamepad=object())
    bot._synchronize_minimap_geometry((400, 400, 3))
    bot._battle_map_islands = [{"points": [[.2, .2], [.3, .2], [.3, .3]]}]
    bot._cached_player_pose_normalized = (.2, .2)
    bot.island_route_planner.path = [(10, 10)]
    bot._synchronize_minimap_geometry((400, 400, 3))
    assert bot._battle_map_islands
    vision.minimap_bounds = (105, 105, 505, 505)
    bot._synchronize_minimap_geometry((400, 400, 3))
    assert not bot._battle_map_islands
    assert bot._cached_player_pose_normalized is None
    assert not bot.island_route_planner.path


@pytest.mark.parametrize("factor", [.75, 1., 1.5])
def test_live_capture_rings_survive_scaled_ui(factor):
    image = cv2.imread("tests/fixtures/live_battle.png")
    image = cv2.resize(image, None, fx=factor, fy=factor)
    vision = Vision(screen_capture=object())
    minimap = vision.find_minimap(image)
    zones = vision.find_capture_zones(minimap)
    assert [zone.state for zone in zones] == ["hostile", "friendly", "neutral"]
    assert [zone.center[0] / minimap.shape[1] for zone in zones] == pytest.approx([.178, .5, .822], abs=.015)
