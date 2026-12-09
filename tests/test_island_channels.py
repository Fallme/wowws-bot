"""Water channels between islands must survive overlay repair."""
import cv2
import numpy as np

from core.vision import Vision


def _channel_map():
    image = np.zeros((400, 400, 3), np.uint8)
    image[:] = (22, 60, 61)  # BGR ocean teal, hue ~91
    land = (60, 82, 70)      # olive island fill
    cv2.circle(image, (150, 200), 62, land, -1)
    cv2.circle(image, (282, 200), 62, land, -1)
    # ~8 px water channel between the two coasts at x ~ 212..220
    return image


def test_narrow_channel_is_not_bridged_as_land():
    image = _channel_map()
    height, width = image.shape[:2]
    polygons = Vision().find_minimap_island_outlines(image)
    mask = np.zeros((height, width), np.uint8)
    for polygon in polygons:
        points = np.array([[x * width, y * height] for x, y in polygon["points"]],
                          np.int32)
        cv2.fillPoly(mask, [points], 255)
    for x in (214, 217, 220):
        assert mask[200, x] == 0, f"channel pixel x={x} was classified as land"
    assert mask[200, 150] > 0 and mask[200, 282] > 0


def test_enemy_zone_tint_does_not_merge_islands():
    image = _channel_map()
    # Translucent red capture disk over both islands, like an enemy point.
    overlay = image.copy()
    cv2.circle(overlay, (220, 200), 120, (40, 57, 101), -1)
    image = cv2.addWeighted(overlay, 0.55, image, 0.45, 0)
    height, width = image.shape[:2]
    polygons = Vision().find_minimap_island_outlines(image)
    mask = np.zeros((height, width), np.uint8)
    for polygon in polygons:
        points = np.array([[x * width, y * height] for x, y in polygon["points"]],
                          np.int32)
        cv2.fillPoly(mask, [points], 255)
    assert mask[200, 217] == 0
