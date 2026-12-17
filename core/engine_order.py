"""Read the highlighted engine order, not the separate speed arrow/knots."""
import cv2
import numpy as np

from core.hud_layout import detect_hud_layout


def read_engine_order(image):
    if image is None or not image.size:
        return None
    layout = detect_hud_layout(image)
    if layout.source("player") != "anchor":
        return None
    scale = layout.scale("player")
    left, top, right, bottom = layout.map_rect((284, 1248, 380, 1445), "left")
    strip = image[top:bottom, left:right]
    if not strip.size:
        return None
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0,0,178), (179,65,255)) | cv2.inRange(hsv,(5,145,145),(35,255,255))
    matches = _highlighted_orders(mask, mask, layout, left, top, scale)
    if matches:
        return matches[0] if len(matches) == 1 else None
    # On small HUDs the glyph cuts through the thin top/bottom border.
    # Bridge those gaps for contour extraction only. Verify ink on raw pixels.
    radius = max(1, round(2 * scale))
    bright = mask
    if scale < .55:
        bright = mask | cv2.inRange(hsv, (0, 0, 165), (179, 65, 255))
    outline = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                               np.ones((3, 2 * radius + 1), np.uint8))
    matches = _highlighted_orders(outline, mask, layout, left, top, scale)
    return matches[0] if len(matches) == 1 else None


def _highlighted_orders(outline, mask, layout, left, top, scale):
    matches = []
    for c in cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(c)
        if not (22*scale <= w <= 54*scale and 15*scale <= h <= 25*scale
                and cv2.contourArea(c) > .78*w*h):
            continue
        # A solid bright rectangle without the contrasting key glyph isn't a label.
        ink = mask[y+2:y+h-2,x+2:x+w-2]
        if not ink.size or not .09 < np.mean(ink == 0) < .78:
            continue
        for order, yy in zip((4,3,2,1,0,-1),(1273,1302,1330,1359,1388,1417)):
            x1,y1,x2,y2 = layout.map_rect((330-14, yy-11, 330+14, yy+11), "left")
            if x1 <= left+x+w/2 <= x2 and y1 <= top+y+h/2 <= y2:
                matches.append(order)
    return matches
