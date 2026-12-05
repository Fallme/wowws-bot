import numpy as np

from core.ocr import OcrToken
from port_navigator import is_custom_ship_selected


def _token(text, box, confidence=0.98):
    return OcrToken(
        text,
        confidence,
        ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])),
    )


class _Backend:
    def __init__(self, tokens):
        self._tokens = tokens

    def recognize(self, _image):
        return list(self._tokens)


IMAGE = np.zeros((1000, 1600, 3), dtype=np.uint8)


def test_detail_panel_name_with_tier_and_class_is_accepted():
    # The upper-right card renders "X级 齐滕 战列舰" on one OCR line.
    backend = _Backend(
        [
            _token("X级", (820, 90, 900, 140)),
            _token("齐滕", (910, 90, 990, 140)),
            _token("战列舰", (1000, 90, 1120, 140)),
        ]
    )
    assert is_custom_ship_selected(IMAGE, "齐藤", backend)


def test_detail_panel_accepts_one_merged_token():
    backend = _Backend([_token("X级齐滕战列舰", (820, 90, 1120, 140))])
    assert is_custom_ship_selected(IMAGE, "齐藤", backend)


def test_detail_panel_rejects_other_ship_names():
    backend = _Backend([_token("X级波美拉尼亚战列舰", (820, 90, 1300, 140))])
    assert not is_custom_ship_selected(IMAGE, "齐藤", backend)


def test_detail_panel_rejects_low_confidence_name():
    backend = _Backend([_token("X级", (820, 90, 900, 140)), _token("齐滕", (910, 90, 990, 140), 0.3)])
    assert not is_custom_ship_selected(IMAGE, "齐藤", backend)
