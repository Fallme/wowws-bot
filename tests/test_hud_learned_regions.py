"""Learned HUD regions for non-16:9 clients.

The precise HUD transform assumes a 16:9 client. On ultrawide or stretched
windowed framebuffers the readers first widen the coarse region, then remember
the tight OCR box per framebuffer size so later frames crop straight to it.
"""
import json

import numpy as np
import pytest

import core.hud_layout as hud
import core.vision as vision


@pytest.fixture
def regions_file(monkeypatch, tmp_path):
    path = tmp_path / "hud_regions.json"
    monkeypatch.setenv("WOWS_HUD_REGIONS", str(path))
    hud.reset_learned_regions()
    yield path
    hud.reset_learned_regions()


def test_layout_remembers_and_persists_region(regions_file):
    layout = hud.HudLayout(2560, 1080)
    assert layout.learned_rect("speed") is None
    assert layout.remember("speed", (120, 880, 620, 1050), pad=10) is True
    x1, y1, x2, y2 = layout.learned_rect("speed")
    assert x1 <= 110 and y1 <= 870 and x2 >= 630 and y2 >= 1060
    saved = json.loads(regions_file.read_text(encoding="utf-8"))
    assert "2560x1080:speed" in saved
    # A different framebuffer size does not inherit the region.
    assert hud.HudLayout(1920, 1080).learned_rect("speed") is None


def test_learned_region_expires_after_repeated_misses(regions_file):
    layout = hud.HudLayout(2560, 1080)
    layout.remember("health_text", (50, 800, 500, 900))
    assert layout.learned_rect("health_text") is not None
    layout.forget_after_miss("health_text")
    layout.forget_after_miss("health_text")
    assert layout.learned_rect("health_text") is not None
    layout.forget_after_miss("health_text")
    assert layout.learned_rect("health_text") is None


class FakeLayout:
    width, height = 2560, 1080

    def __init__(self):
        self.remembered = []
        self.misses = 0
        self.learned_calls = 0
        self.learned = False

    def crop(self, image, name):
        return image[:60, :60]

    def rect(self, name):
        return (0, 0, 60, 60)

    def approximate_rect(self, name):
        return (100, 780, 900, 1080)

    def learned_crop(self, image, name):
        if not self.learned:
            return None
        self.learned_calls += 1
        return image[780:1080, 100:900]

    def remember(self, name, rect, pad=0):
        self.remembered.append((name, rect, pad))
        self.learned = True
        return True

    def forget_after_miss(self, name):
        self.misses += 1


class BoxBackend:
    """Small images (the wrong precise crop) read nothing; coarse crops read."""

    def __init__(self, tokens):
        self.tokens = tokens

    def recognize(self, image):
        if image is None or image.size == 0 or image.shape[0] < 120:
            return []
        return list(self.tokens)


def test_speed_coarse_hit_is_remembered(monkeypatch, regions_file):
    identity = vision.Vision()
    layout = FakeLayout()
    monkeypatch.setattr(vision, "detect_hud_layout", lambda image: layout)
    backend = BoxBackend([
        vision_ocr("FULL", (120, 40, 40, 30)),
        vision_ocr("STOP", (120, 120, 40, 30)),
        vision_ocr("3/4", (120, 200, 40, 30)),
        vision_ocr("24.2kts", (300, 190, 90, 30)),
    ])
    value = identity.read_speed_knots(np.zeros((1080, 2560, 3), np.uint8), backend)
    assert value == pytest.approx(24.2)
    assert layout.remembered and layout.remembered[0][0] == "speed"
    name, rect, pad = layout.remembered[0]
    assert rect[0] >= 100 and rect[1] >= 780 and pad > 0


def test_health_coarse_hit_is_remembered(monkeypatch, regions_file):
    identity = vision.Vision()
    layout = FakeLayout()
    monkeypatch.setattr(vision, "detect_hud_layout", lambda image: layout)
    backend = BoxBackend([vision_ocr("58623/59200", (60, 60, 260, 40))])
    fraction = identity.read_health_fraction(np.zeros((1080, 2560, 3), np.uint8), backend)
    assert fraction == pytest.approx(58623 / 59200)
    assert layout.remembered and layout.remembered[0][0] == "health_text"


def test_learned_crop_is_tried_before_coarse_search(monkeypatch, regions_file):
    identity = vision.Vision()
    layout = FakeLayout()
    layout.learned = True
    monkeypatch.setattr(vision, "detect_hud_layout", lambda image: layout)
    backend = BoxBackend([
        vision_ocr("FULL", (120, 40, 40, 30)),
        vision_ocr("STOP", (120, 120, 40, 30)),
        vision_ocr("1/2", (120, 200, 40, 30)),
        vision_ocr("11.5kts", (300, 190, 90, 30)),
    ])
    value = identity.read_speed_knots(np.zeros((1080, 2560, 3), np.uint8), backend)
    assert value == pytest.approx(11.5)
    assert layout.learned_calls == 1


def vision_ocr(text, box):
    from core.ocr import OcrToken
    x, y, w, h = box
    return OcrToken(text, 0.95, ((x, y), (x + w, y), (x + w, y + h), (x, y + h)))
