"""Fixed client-size policy for the game window."""

import sys
import types

import pytest

from core import window


@pytest.fixture()
def fake_desktop(monkeypatch):
    state = {
        "client": (0, 0, 2560, 1540),
        "outer": (0, 0, 2576, 1579),
        "moves": [],
    }

    monkeypatch.setattr(window.win32gui, "IsWindow", lambda hwnd: True)
    monkeypatch.setattr(window.win32gui, "IsWindowVisible", lambda hwnd: True)
    monkeypatch.setattr(window.win32gui, "IsIconic", lambda hwnd: False)
    monkeypatch.setattr(window, "_is_maximized", lambda hwnd: False)

    def set_window_pos(hwnd, insert_after, x, y, width, height, flags):
        state["moves"].append((x, y, width, height, flags))
        outer_w, outer_h = state["outer"][2], state["outer"][3]
        frame_w = outer_w - state["client"][2]
        frame_h = outer_h - state["client"][3]
        state["client"] = (x, y, width - frame_w, height - frame_h)
        state["outer"] = (x, y, width, height)

    monkeypatch.setattr(window.win32gui, "SetWindowPos", set_window_pos)
    monkeypatch.setattr(
        window, "get_client_rect",
        lambda hwnd: {
            "left": state["client"][0], "top": state["client"][1],
            "right": state["client"][2], "bottom": state["client"][3],
            "width": state["client"][2], "height": state["client"][3],
        },
    )
    monkeypatch.setattr(
        window, "get_window_rect",
        lambda hwnd: {
            "left": state["outer"][0], "top": state["outer"][1],
            "right": state["outer"][2], "bottom": state["outer"][3],
            "width": state["outer"][2], "height": state["outer"][3],
        },
    )
    fake_api = types.SimpleNamespace(
        MonitorFromWindow=lambda hwnd, flag: 1,
        GetMonitorInfo=lambda monitor: {"Monitor": (0, 0, 2560, 1600)},
    )
    monkeypatch.setitem(sys.modules, "win32api", fake_api)
    monkeypatch.setattr(window.time, "sleep", lambda seconds: None)
    return state


def test_configured_size_parses_supported_forms(monkeypatch):
    for raw in ("1920x1080", "1920X1080", "1920×1080", "1920*1080",
                " 1920 x 1080 "):
        monkeypatch.setenv("WOWS_WINDOW_SIZE", raw)
        assert window.configured_game_window_size() == (1920, 1080)


def test_configured_size_rejects_junk_and_out_of_range(monkeypatch):
    for raw in ("", "off", "1920", "1920x", "192x1080", "1920x99999"):
        monkeypatch.setenv("WOWS_WINDOW_SIZE", raw)
        assert window.configured_game_window_size() is None


def test_fit_window_requests_client_size_inside_its_frame(fake_desktop):
    assert window.fit_game_window(123, (1920, 1080)) is True
    x, y, width, height, _flags = fake_desktop["moves"][-1]
    # Outer size grows by the 16x39 title/frame so the client is 1920x1080.
    assert (width, height) == (1936, 1119)
    assert fake_desktop["client"][2:] == (1920, 1080)
    # Centred on a 2560x1600 monitor.
    assert (x, y) == ((2560 - 1936) // 2, (1600 - 1119) // 2)


def test_fit_window_is_a_no_op_when_the_client_matches(fake_desktop):
    fake_desktop["client"] = (0, 0, 1920, 1080)
    fake_desktop["outer"] = (0, 0, 1936, 1119)
    assert window.fit_game_window(123, (1920, 1080)) is True
    assert fake_desktop["moves"] == []


def test_fit_window_reports_failure_when_the_client_refuses_to_resize(
        fake_desktop, monkeypatch):
    # Exclusive fullscreen ignores SetWindowPos and keeps its own size.
    monkeypatch.setattr(
        window.win32gui, "SetWindowPos",
        lambda *args, **kwargs: fake_desktop["moves"].append(args),
    )
    assert window.fit_game_window(123, (1920, 1080)) is False


def test_fit_window_without_a_configured_size_does_nothing(fake_desktop,
                                                          monkeypatch):
    monkeypatch.delenv("WOWS_WINDOW_SIZE", raising=False)
    assert window.fit_game_window(123) is False
    assert fake_desktop["moves"] == []


def test_fit_window_respects_the_pause_guard(fake_desktop, monkeypatch):
    window.set_interaction_pause_guard(lambda: True)
    try:
        assert window.fit_game_window(123, (1920, 1080)) is False
    finally:
        window.set_interaction_pause_guard(None)
    assert fake_desktop["moves"] == []


def test_window_mode_env_drives_the_worker_flags():
    import control_server

    assert control_server.window_mode_env("max") == {
        "WOWS_MAXIMIZE_WINDOW": "1", "WOWS_WINDOW_SIZE": ""}
    assert control_server.window_mode_env("fixed1080") == {
        "WOWS_MAXIMIZE_WINDOW": "0", "WOWS_WINDOW_SIZE": "1920x1080"}
    # The 1280x720 preset is gone; old saved tasks resolve to 1920x1080.
    assert control_server.resolve_window_mode({"window_mode": "fixed720"}) == "fixed1080"
    assert control_server.window_mode_env("original") == {
        "WOWS_MAXIMIZE_WINDOW": "0", "WOWS_WINDOW_SIZE": ""}


def test_window_mode_accepts_old_boolean_payload_and_rejects_junk():
    import control_server

    assert control_server.resolve_window_mode({"window_mode": "fixed1080"}) == "fixed1080"
    assert control_server.resolve_window_mode({"maximize_window": True}) == "max"
    assert control_server.resolve_window_mode({}) == "original"
    with pytest.raises(ValueError):
        control_server.resolve_window_mode({"window_mode": "bogus"})


def _monitor_filling(monkeypatch, window):
    """Make the client cover its 2560x1600 monitor."""
    monkeypatch.setattr(
        window, "get_client_rect",
        lambda hwnd: {"left": 0, "top": 0, "right": 2560, "bottom": 1600,
                      "width": 2560, "height": 1600},
    )
    fake_api = types.SimpleNamespace(
        MonitorFromWindow=lambda hwnd, flag: 1,
        GetMonitorInfo=lambda monitor: {"Monitor": (0, 0, 2560, 1600)},
    )
    monkeypatch.setitem(sys.modules, "win32api", fake_api)


def test_fullscreen_detection_needs_filling_and_no_caption(monkeypatch):
    _monitor_filling(monkeypatch, window)
    monkeypatch.setattr(window, "_is_maximized", lambda hwnd: False)
    monkeypatch.setattr(window.win32gui, "GetWindowLong",
                        lambda hwnd, index: 0)  # borderless: no caption
    assert window.is_fullscreen_window(123) is True
    # A captioned window that merely fills the monitor is maximized, not
    # exclusive fullscreen; it is still reported as fullscreen (no resize).
    monkeypatch.setattr(window.win32gui, "GetWindowLong",
                        lambda hwnd, index: window.win32con.WS_CAPTION)
    monkeypatch.setattr(window, "_is_maximized", lambda hwnd: True)
    assert window.is_fullscreen_window(123) is True
    monkeypatch.setattr(window, "_is_maximized", lambda hwnd: False)
    assert window.is_fullscreen_window(123) is False


def test_fixed_size_policy_leaves_a_fullscreen_client_alone(monkeypatch):
    import main

    monkeypatch.setenv("WOWS_WINDOW_SIZE", "1920x1080")
    monkeypatch.setattr(main, "is_fullscreen_window", lambda hwnd: True)
    monkeypatch.setattr(main, "fit_game_window",
                        lambda *a, **k: pytest.fail("fullscreen client was resized"))
    assert main.keep_game_window_size(123) is True


def test_fixed_size_policy_resizes_a_windowed_client(monkeypatch):
    import main

    monkeypatch.setenv("WOWS_WINDOW_SIZE", "1920x1080")
    monkeypatch.setattr(main, "is_fullscreen_window", lambda hwnd: False)
    calls = []
    monkeypatch.setattr(main, "fit_game_window",
                        lambda hwnd, size=None: calls.append((hwnd, size)) or True)
    assert main.keep_game_window_size(123) is True
    assert calls == [(123, (1920, 1080))]
