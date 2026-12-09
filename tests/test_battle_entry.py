from unittest.mock import patch

import cv2
import numpy as np
import pytest

import port_navigator
from core.ocr import OcrToken
from core.ui import PORT_BATTLE_BUTTON, ScreenState
from port_navigator import enter_battle


class StaticOcrBackend:
    def __init__(self, text):
        self.text = text

    def recognize(self, _image):
        return [
            OcrToken(
                self.text,
                0.98,
                ((100, 100), (220, 100), (220, 130), (100, 130)),
            )
        ]


def _port_frame():
    frame = np.zeros((1000, 1600, 3), dtype=np.uint8)
    x1, y1, x2, y2 = PORT_BATTLE_BUTTON.pixels(1600, 1000)
    frame[y1:y2, x1:x2] = (0, 145, 255)
    return frame


class EntryVision:
    def __init__(self, states):
        self.states = states

    def classify_screen(self, image):
        return self.states[id(image)]

    @staticmethod
    def in_no_commander_confirmation(_image):
        return False


def _capture_sequence(frames):
    remaining = list(frames)
    last = frames[-1]

    def capture(_hwnd=None):
        nonlocal last
        if remaining:
            last = remaining.pop(0)
        return last

    return capture


def test_enter_battle_clicks_once_and_accepts_loading_transition():
    before = _port_frame()
    button = before.copy()
    loading = np.full_like(before, 20)
    vision = EntryVision(
        {
            id(before): ScreenState.PORT,
            id(button): ScreenState.PORT,
            id(loading): ScreenState.LOADING,
        }
    )

    with (
        patch(
            "port_navigator._capture",
            side_effect=_capture_sequence([before, button, loading]),
        ),
        patch("port_navigator._click_local", return_value=True) as click,
        patch("port_navigator.time.sleep", return_value=None),
    ):
        assert enter_battle(1, vision=vision, configure_port=False)

    assert click.call_count == 1


def test_battle_entry_never_bypasses_no_commander_warning():
    warning = np.full((1000, 1600, 3), 35, dtype=np.uint8)

    class NoCommanderVision:
        @staticmethod
        def in_no_commander_confirmation(image):
            return image is warning

        @staticmethod
        def classify_screen(_image):
            return ScreenState.UNKNOWN

    with (
        patch("port_navigator._capture", return_value=warning),
        patch("port_navigator._click_region") as click_region,
        patch("port_navigator.time.sleep", return_value=None),
    ):
        assert not port_navigator._observe_battle_entry(
            7,
            NoCommanderVision(),
            samples=2,
            interval=0,
        )

    click_region.assert_not_called()


def test_loading_state_wins_over_false_no_commander_shape():
    loading = np.full((1000, 1600, 3), 20, dtype=np.uint8)

    class LoadingVision:
        @staticmethod
        def in_no_commander_confirmation(_image):
            return True

        @staticmethod
        def classify_screen(_image):
            return ScreenState.LOADING

    with (
        patch("port_navigator._capture", return_value=loading),
        patch("port_navigator.time.sleep", return_value=None),
    ):
        assert port_navigator._observe_battle_entry(
            7,
            LoadingVision(),
            samples=1,
            interval=0,
        )


def test_confirm_no_commander_is_a_read_only_fail_closed_guard():
    warning = np.full((1000, 1600, 3), 35, dtype=np.uint8)
    vision = EntryVision({id(warning): ScreenState.UNKNOWN})
    vision.in_no_commander_confirmation = lambda _image: True

    with patch("port_navigator._click_region") as click_region:
        assert not port_navigator.confirm_no_commander(7, warning, vision)

    click_region.assert_not_called()


def test_enter_battle_allows_retry_only_after_stable_actionable_port():
    port = _port_frame()
    vision = EntryVision({id(port): ScreenState.PORT})

    with (
        patch("port_navigator._capture", return_value=port),
        patch("port_navigator._click_local", return_value=True) as click,
        patch("port_navigator.time.sleep", return_value=None),
    ):
        assert not enter_battle(1, vision=vision, configure_port=False)

    # Observation never duplicates the original Join Battle click.
    assert click.call_count == 1


def test_enter_battle_does_not_observe_or_retry_when_click_was_not_dispatched():
    port = _port_frame()
    vision = EntryVision({id(port): ScreenState.PORT})

    with (
        patch("port_navigator._capture", return_value=port) as capture,
        patch("port_navigator._click_local", return_value=False) as click,
        patch("port_navigator.time.sleep", return_value=None),
    ):
        assert not enter_battle(1, vision=vision, configure_port=False)

    assert click.call_count == 1
    assert capture.call_count == 2


@pytest.mark.parametrize("scene,selector,mode,ship,button,queued", [
    (ScreenState.PORT, False, "cooperative", True, (800, 20), True),
    (ScreenState.PORT, False, "asymmetric", True, (800, 20), False),
    (ScreenState.PORT, False, "cooperative", False, (800, 20), False),
    (ScreenState.PORT, False, "cooperative", True, None, False),
    (ScreenState.PORT, True, "cooperative", True, (800, 20), False),
    (ScreenState.BATTLE, False, "cooperative", True, (800, 20), False),
])
def test_locked_port_requires_mode_ship_and_join_label_on_the_final_frame(
    scene, selector, mode, ship, button, queued,
):
    before = _port_frame()
    final = before.copy()  # Still has the colour button even if the join label is missing.
    vision = EntryVision({id(before): ScreenState.PORT, id(final): scene})
    backend = object()
    with (
        patch("port_navigator._capture", side_effect=[before, final]),
        patch("port_navigator.in_battle_type_selector", return_value=selector),
        patch("port_navigator.detect_port_mode", return_value=mode) as read_mode,
        patch("port_navigator.is_requested_ship_selected", return_value=ship) as read_ship,
        patch("port_navigator.port_battle_action_point", return_value=button) as locate,
        patch("port_navigator._click_local", return_value=True) as click,
        patch("port_navigator._observe_battle_entry", return_value=True) as observe,
    ):
        assert enter_battle(1, vision=vision, configure_port=False,
                            requested_mode="cooperative", ship_key="napoli", backend=backend) is queued
    if scene == ScreenState.PORT and not selector:
        assert read_mode.call_args.args[0] is final
        if mode == "cooperative":
            assert read_ship.call_args.args[0] is final
            if ship:
                assert locate.call_args.args[0] is final
    assert click.call_count == observe.call_count == int(queued)


def test_standalone_entry_stops_before_carousel_when_mode_cannot_be_confirmed():
    frame = _port_frame()
    vision = EntryVision({id(frame): ScreenState.PORT})
    with (
        patch("port_navigator._capture", return_value=frame),
        patch("port_navigator.ensure_requested_mode", return_value=False) as mode,
        patch("port_navigator.select_requested_ship") as ship,
        patch("port_navigator._click_local") as click,
    ):
        assert not enter_battle(1, vision=vision, requested_mode="cooperative",
                                ship_key="napoli", backend=object())
    mode.assert_called_once()
    ship.assert_not_called()
    click.assert_not_called()


def test_mode_change_waits_for_confirmation_without_clicking_the_card_again():
    initial = _port_frame()
    selector = initial.copy()
    settling = initial.copy()
    confirmed = initial.copy()
    vision = EntryVision({id(initial): ScreenState.PORT, id(settling): ScreenState.PORT,
                          id(confirmed): ScreenState.PORT})
    with (
        patch("port_navigator._capture", side_effect=[initial, selector, settling, confirmed]),
        patch("port_navigator.in_battle_type_selector", side_effect=lambda image, **_: image is selector),
        patch("port_navigator.detect_port_mode", side_effect=["asymmetric", None, "cooperative"]),
        patch("port_navigator.port_mode_selector_action_point", return_value=(900, 20)),
        patch("port_navigator._click_local", return_value=True) as click,
        patch("port_navigator.select_mode_from_screen", return_value=True) as select,
        patch("port_navigator.time.sleep"),
    ):
        assert port_navigator.ensure_requested_mode(1, "cooperative", vision, backend=object())
    click.assert_called_once_with(1, (900, 20))
    select.assert_called_once()


def test_local_click_uses_window_message_only_after_physical_click_fails():
    with (
        patch("port_navigator.ensure_game_window_foreground", return_value=True),
        patch(
            "port_navigator.get_client_rect",
            return_value={"left": 100, "top": 200, "width": 2560, "height": 1600},
        ),
        patch("port_navigator.physical_click", return_value=False) as physical,
        patch("port_navigator.window_message_click", return_value=True) as message,
        patch("port_navigator.time.sleep", return_value=None),
    ):
        assert port_navigator._click_local(7, (1280, 36))

    physical.assert_called_once_with(1380, 236, hwnd=7)
    message.assert_called_once_with(7, 1380, 236)


def test_selected_ship_no_commander_is_read_only_from_detail_panel():
    frame = np.zeros((1000, 1600, 3), dtype=np.uint8)

    assert port_navigator.is_selected_ship_without_commander(
        frame, StaticOcrBackend("没有指挥官")
    )
    assert not port_navigator.is_selected_ship_without_commander(
        frame, StaticOcrBackend("利托里奥 战舰指挥官")
    )


def test_commander_ocr_failure_is_unknown_and_blocks_matchmaking():
    class BrokenBackend:
        @staticmethod
        def recognize(_image):
            raise RuntimeError("OCR unavailable")

    frame = np.zeros((1000, 1600, 3), dtype=np.uint8)
    assert port_navigator.is_selected_ship_without_commander(
        frame, BrokenBackend()
    ) is None

    with (
        patch("port_navigator._capture", return_value=frame),
        patch("port_navigator.is_requested_ship_selected", return_value=True),
        patch("port_navigator._right_click_local") as right_click,
        patch("port_navigator._click_local") as click,
    ):
        assert not port_navigator.ensure_selected_ship_commander(
            7, "pommern", backend=BrokenBackend()
        )

    right_click.assert_not_called()
    click.assert_not_called()


def test_no_commander_recall_requires_card_and_menu_text_before_click():
    frame = np.zeros((1000, 1600, 3), dtype=np.uint8)
    with (
        patch("port_navigator._capture", return_value=frame),
        patch("port_navigator.is_requested_ship_selected", return_value=True),
        patch(
            "port_navigator.is_selected_ship_without_commander",
            side_effect=[True, False],
        ),
        patch("port_navigator.find_ship_card_without_commander", return_value=(400, 850)),
        patch("port_navigator._right_click_local", return_value=True) as right_click,
        patch(
            "port_navigator._find_recall_commander_action",
            side_effect=[None, (360, 760)],
        ),
        patch("port_navigator._click_local", return_value=True) as click,
        patch("port_navigator.time.sleep", return_value=None),
    ):
        assert port_navigator.ensure_selected_ship_commander(
            7, "pommern", backend=StaticOcrBackend("召回指挥官")
        )

    right_click.assert_called_once_with(7, (400, 850))
    click.assert_called_once_with(7, (360, 760))


def test_no_commander_recall_rejects_wrong_selected_ship():
    frame = np.zeros((1000, 1600, 3), dtype=np.uint8)
    with (
        patch("port_navigator._capture", return_value=frame),
        patch("port_navigator.is_requested_ship_selected", return_value=False),
        patch(
            "port_navigator.is_selected_ship_without_commander",
            return_value=True,
        ) as no_commander,
        patch("port_navigator._right_click_local") as right_click,
        patch("port_navigator._click_local") as click,
    ):
        assert not port_navigator.ensure_selected_ship_commander(
            7,
            "napoli",
            backend=StaticOcrBackend("没有指挥官"),
        )

    no_commander.assert_not_called()
    right_click.assert_not_called()
    click.assert_not_called()


def test_commander_recall_requires_both_no_commander_indicators_even_with_open_menu():
    frame = np.zeros((1000, 1600, 3), dtype=np.uint8)
    with (
        patch("port_navigator._capture", return_value=frame),
        patch("port_navigator.is_requested_ship_selected", return_value=True),
        patch("port_navigator.is_selected_ship_without_commander", return_value=True),
        patch("port_navigator.find_ship_card_without_commander", return_value=None),
        patch("port_navigator._find_recall_commander_action", return_value=(360, 760)),
        patch("port_navigator._right_click_local") as right_click,
        patch("port_navigator._click_local") as click,
    ):
        assert not port_navigator.ensure_selected_ship_commander(7, "napoli")
    right_click.assert_not_called()
    click.assert_not_called()


def test_ship_with_commander_does_not_inspect_other_carousel_warnings():
    with (
        patch("port_navigator._capture", return_value=np.zeros((1000, 1600, 3), dtype=np.uint8)),
        patch("port_navigator.is_requested_ship_selected", return_value=True),
        patch("port_navigator.is_selected_ship_without_commander", return_value=False),
        patch("port_navigator.find_ship_card_without_commander") as card,
        patch("port_navigator._right_click_local") as right_click,
    ):
        assert port_navigator.ensure_selected_ship_commander(7, "napoli")
    card.assert_not_called()
    right_click.assert_not_called()


def test_carousel_warning_belongs_to_named_card_at_multiple_ui_scales():
    for scale in (0.75, 1.0, 1.5):
        def token(text, x, y, width, confidence=0.98):
            box = tuple((int(a * scale), int(b * scale)) for a, b in (
                (x, y), (x + width, y), (x + width, y + 14), (x, y + 14)
            ))
            return OcrToken(text, confidence, box)

        class Backend:
            tokens = [
                token("没有指挥官", 40, 70, 85),
                token("波美拉尼亚", 120, 87, 85),
                token("那不勒斯", 350, 87, 65),
            ]

            def recognize(self, image):
                return self.tokens

        frame = np.zeros((int(1000 * scale), int(1600 * scale), 3), dtype=np.uint8)
        backend = Backend()
        assert port_navigator.find_ship_card_without_commander(frame, "pommern", None, backend)
        assert port_navigator.find_ship_card_without_commander(frame, "napoli", None, backend) is None
        backend.tokens.append(token("无指挥官", 265, 70, 70))
        assert port_navigator.find_ship_card_without_commander(frame, "napoli", None, backend)
        assert port_navigator.find_ship_card_without_commander(frame, "custom", "那不勒斯", backend)
        backend.tokens[-1] = token("无指挥官", 265, 70, 70, confidence=0.40)
        assert port_navigator.find_ship_card_without_commander(frame, "napoli", None, backend) is None


def test_commander_menu_ocr_upscales_small_window_text():
    from core.ocr import OcrToken

    class TinyWindowBackend:
        """Only readable after the 2x pass, like an 8-10 px menu font."""

        def recognize(self, image):
            if image.shape[0] < 300:
                return []
            return [OcrToken("召回指挥官", 0.91,
                             ((40, 40), (240, 40), (240, 80), (40, 80)))]

    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    point = port_navigator._find_recall_commander_action(frame, TinyWindowBackend())
    # The backend reports boxes in the 2x image; the returned click point must
    # be mapped back to original client pixels.
    assert point == (70, int(600 * 0.58) + 30)


def test_no_commander_panel_reaches_the_lower_detail_row():
    """A 1280x720 window renders the warning around 32-35% height."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    seen = {}

    class RecordingBackend:
        def recognize(self, image):
            seen.setdefault("shape", image.shape)
            return []

    assert port_navigator.is_selected_ship_without_commander(
        frame, RecordingBackend()) is False
    height, width = seen["shape"][:2]
    assert height >= int(720 * 0.45)
    assert width <= int(1280 * 0.30)


def _ocr(text, box, confidence=0.9):
    from core.ocr import OcrToken
    x1, y1, x2, y2 = box
    return OcrToken(text, confidence, ((x1, y1), (x2, y1), (x2, y2), (x1, y2)))


def test_container_overlay_is_detected_and_exits_top_left():
    class ContainerBackend:
        def recognize(self, image):
            return [
                _ocr("补给箱", (40, 60, 120, 90)),
                _ocr("打开所有补给箱", (900, 130, 1100, 160)),
                _ocr("返回港口", (30, 10, 120, 40)),
            ]

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert port_navigator.is_container_overlay(frame, ContainerBackend())
    assert port_navigator.container_overlay_exit_point(frame, ContainerBackend()) == (75, 25)


def test_plain_port_is_not_mistaken_for_container_overlay():
    class PortBackend:
        def recognize(self, image):
            return [_ocr("加入战斗", (600, 30, 700, 60)), _ocr("联合作战", (200, 120, 320, 150))]

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert not port_navigator.is_container_overlay(frame, PortBackend())


def test_click_point_scales_stale_frame_and_rejects_outside(monkeypatch):
    monkeypatch.setattr(port_navigator, "get_client_rect", lambda hwnd: {
        "left": 100, "top": 200, "width": 1280, "height": 720})
    port_navigator._last_capture_size[7] = (2560, 1494)
    try:
        assert port_navigator._client_point(7, (1280, 747)) == (740, 560)
        assert port_navigator._client_point(7, (2600, 1500)) is None
    finally:
        port_navigator._last_capture_size.pop(7, None)


def test_low_confidence_retry_returns_original_pixel_boxes():
    class UpscaleOnlyBackend:
        def recognize(self, image):
            if image.shape[0] < 600:
                return []
            return [_ocr("鲁普雷希特亲王", (200, 200, 600, 280), 0.8)]

    frame = np.zeros((400, 800, 3), dtype=np.uint8)
    matches = port_navigator._ocr_name_matches(
        frame, "鲁普雷希特亲王", UpscaleOnlyBackend(), 0.90)
    assert matches
    box, _confidence, _text = matches[0]
    assert box == (100.0, 100.0, 300.0, 140.0), box
