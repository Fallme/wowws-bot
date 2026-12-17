"""Measure the displayed map grid instead of assuming a screen aspect ratio."""

import math
from dataclasses import replace

import cv2
import numpy as np


def _grid_axis(positions, extent, required=7, *, allow_inset=False):
    clusters = []
    for value in sorted(positions):
        if not clusters or value - np.mean(clusters[-1]) > 2.5:
            clusters.append([value])
        else:
            clusters[-1].append(value)
    lines = np.array([np.mean(group) for group in clusters])
    if len(lines) < required:
        return None
    cells = np.arange(1, 11)
    grid = np.arange(11)
    best = None
    for end in lines[lines >= extent * (.35 if allow_inset else .93)]:
        steps = ((end - lines[:, None]) / cells).ravel()
        steps = steps[(steps >= extent*.018) & (steps <= extent*.098) & (10*steps <= end)]
        if not len(steps):
            continue
        # Score all equal-spacing hypotheses together. Nearest distance on a
        # sorted axis only needs the two neighbours, not another all-lines scan.
        expected = end - steps[:, None]*grid
        right = lines.searchsorted(expected)
        errors = np.minimum(abs(lines[np.maximum(right-1, 0)]-expected),
                            abs(lines[np.minimum(right, len(lines)-1)]-expected))
        matched = errors < np.maximum(1.7, steps[:, None]*.035)
        count = matched.sum(axis=1)
        valid = (count >= required) & matched[:, 8:].any(axis=1)
        if valid.any():
            choices = np.flatnonzero(valid & (count == count[valid].max()))
            i = choices[np.argmin((errors[choices] * matched[choices]).sum(axis=1))]
            score = (int(count[i]), -float(errors[i, matched[i]].mean()))
            if best is None or score > best[0]:
                best = (score, end - 10*steps[i], end)
    return None if best is None else best[1:]


def minimap_grid_bounds(image):
    """Return verified ten-cell map bounds, or None when evidence is weak."""
    if image is None or image.size == 0:
        return None
    height, width = image.shape[:2]
    # Search extents are only ROIs, never the returned map bounds. UI scaling
    # can resize the minimap independently of the window/aspect ratio.
    # A compact grid may have only ~300 px of interrupted lines. A large
    # search window raises the minimum line length beyond those fragments.
    short = min(width, height)
    compact = min(short, 640, round(width * .30))
    for side in dict.fromkeys((min(short, round(width * .32)), compact, min(width, round(height * .95)))):
        if side < 32:
            continue
        bounds = _grid_in_corner(image, side)
        if bounds is not None:
            return bounds
    # A user can move/resize the map without changing the framebuffer.
    # Search a larger corner only after the fast edge-anchored search fails;
    # the ten equally spaced lines on BOTH axes still authorize the crop.
    bounds = _grid_in_corner(
        image, min(width, round(height * .95)), allow_inset=True
    )
    if bounds is not None:
        return bounds
    return None


def _grid_in_corner(image, side, *, allow_inset=False):
    height, width = image.shape[:2]
    left, top = width - side, height - side
    roi = image[top:, left:]
    ratio = min(1.0, 900 / side)
    small = cv2.resize(roi, None, fx=ratio, fy=ratio)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 12, 36)
    extent = small.shape[0]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=max(24, round(extent * .10)),
                            minLineLength=extent * .20, maxLineGap=max(3, round(extent * .018)))
    if lines is None:
        return None
    vertical, horizontal = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if abs(x2 - x1) <= 1:
            vertical.append((x1 + x2) / 2)
        if abs(y2 - y1) <= 1:
            horizontal.append((y1 + y2) / 2)
    x = _grid_axis(vertical, small.shape[1], allow_inset=allow_inset)
    y = _grid_axis(horizontal, small.shape[0], required=6, allow_inset=allow_inset)
    if x is None or y is None or abs((x[1] - x[0]) / (y[1] - y[0]) - 1) > .025:
        return None
    return (round(left + x[0] / ratio), round(top + y[0] / ratio),
            round(left + x[1] / ratio), round(top + y[1] / ratio))


def confirm_capture_zones(samples, zones, shape, required=3):
    """Vote per objective; occluding C must not discard A and B's evidence."""
    height, width = shape[:2]
    scale = min(height, width)
    normalized = [replace(z, center=(z.center[0] / width, z.center[1] / height),
                          radius=z.radius / scale) for z in zones]
    samples.append(normalized)
    required = max(2, int(required))
    recent = list(samples)[-(required + 2):]
    if len(recent) < required or not normalized:
        return None
    confirmed = []
    for candidate in normalized:
        matches = []
        for frame in recent:
            eligible = [z for z in frame
                        if math.dist(z.center, candidate.center) <= .015
                        and abs(z.radius - candidate.radius) <= .012
                        and (not z.label or not candidate.label or z.label == candidate.label)]
            if len(eligible) == 1:
                matches.append(eligible[0])
        if len(matches) < required:
            continue
        center = np.median([z.center for z in matches], axis=0)
        radius = float(np.median([z.radius for z in matches]))
        labels = [z.label for z in matches if z.label]
        label = max(set(labels), key=labels.count) if labels else ""
        if label and labels.count(label) < required:
            label = ""
        confirmed.append(replace(candidate, center=(round(center[0] * width), round(center[1] * height)),
                                 radius=radius * scale, label=label))
    return confirmed or None


def merge_capture_zones(locked, confirmed, shape):
    """Preserve confirmed geometry, enrich labels/ownership, add only distinct circles."""
    result = list(locked)
    scale = min(shape[:2])
    for seen in confirmed or ():
        nearby = [i for i, z in enumerate(result)
                  if math.dist(z.center, seen.center) <= max(.023 * scale, .55 * z.radius)]
        named = [i for i, z in enumerate(result) if seen.label and z.label == seen.label]
        if len(nearby) == 1:
            i = nearby[0]
            old = result[i]
            if ((not old.label or not seen.label or old.label == seen.label)
                    and (not named or named == [i])):
                result[i] = replace(old, label=old.label or seen.label,
                                    state=old.state if seen.state == "unknown" else seen.state)
        elif not nearby and not named:
            result.append(seen)
    return result
