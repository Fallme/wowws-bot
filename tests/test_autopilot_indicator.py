"""The neutral autopilot hint must not read as enabled."""
import cv2
import numpy as np

import core.vision as vision
from core.ocr import OcrToken


class _Layout:
    def crop(self, image, name):
        return image

    def approximate_rect(self, name):
        return None

    def scale(self, name):
        return 1.0


class _Backend:
    def __init__(self):
        self.box = ((20, 10), (120, 10), (120, 30), (20, 30))

    def recognize(self, image):
        return [OcrToken("自动驾驶", 0.95, self.box)]


def _frame(color):
    image = np.zeros((120, 200, 3), np.uint8)
    image[10:30, 20:120] = color
    return image


def test_neutral_hint_is_not_enabled(monkeypatch):
    monkeypatch.setattr(vision, "detect_hud_layout", lambda image: _Layout())
    assert vision.Vision.read_autopilot_enabled_text(_frame((150, 150, 150)), _Backend()) is False


def test_green_enabled_label_is_detected_without_suffix(monkeypatch):
    monkeypatch.setattr(vision, "detect_hud_layout", lambda image: _Layout())
    # BGR green matching the recorded enabled state (~37-47% coverage).
    assert vision.Vision.read_autopilot_enabled_text(_frame((40, 200, 60)), _Backend()) is True
