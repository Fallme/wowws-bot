import ctypes

import win32con

from core import window


class DpiVirtualizedUser32:
    def __init__(self):
        self.cursor = [120, 240]
        self.set_positions = []
        self.events = []

    def GetCursorPos(self, pointer):
        pointer._obj.x, pointer._obj.y = self.cursor
        return True

    def GetSystemMetrics(self, index):
        return {
            76: -2560,
            77: 0,
            78: 5120,
            79: 1600,
        }.get(index, 0)

    def mouse_event(self, flags, x, y, data, extra):
        self.events.append(flags)
        if flags & win32con.MOUSEEVENTF_MOVE:
            # Reproduce the 150% DPI mismatch seen in the live worker.
            self.cursor[:] = [853, 24]

    def SetCursorPos(self, x, y):
        self.cursor[:] = [int(x), int(y)]
        self.set_positions.append((int(x), int(y)))
        return True


class PhysicalCursorUser32(DpiVirtualizedUser32):
    def __init__(self):
        super().__init__()
        self.physical_cursor = [120, 240]
        self.physical_positions = []

    def GetPhysicalCursorPos(self, pointer):
        pointer._obj.x, pointer._obj.y = self.physical_cursor
        return True

    def SetPhysicalCursorPos(self, x, y):
        self.physical_cursor[:] = [int(x), int(y)]
        self.physical_positions.append((int(x), int(y)))
        return True


def test_physical_click_falls_back_to_verified_physical_coordinates(monkeypatch):
    user32 = DpiVirtualizedUser32()
    monkeypatch.setattr(window.ctypes.windll, "user32", user32)
    monkeypatch.setattr(window.time, "sleep", lambda _seconds: None)

    assert window.physical_click(1280, 36)

    assert (1280, 36) in user32.set_positions
    assert user32.events.count(win32con.MOUSEEVENTF_LEFTDOWN) == 1
    assert user32.events.count(win32con.MOUSEEVENTF_LEFTUP) == 1
    # The user's original cursor position is restored after the single click.
    assert user32.set_positions[-1] == (120, 240)


def test_physical_click_prefers_unvirtualized_cursor_apis(monkeypatch):
    user32 = PhysicalCursorUser32()
    monkeypatch.setattr(window.ctypes.windll, "user32", user32)
    monkeypatch.setattr(window.time, "sleep", lambda _seconds: None)

    assert window.physical_click(998, 976)

    assert user32.physical_positions == [(998, 976), (120, 240)]
    assert user32.set_positions == []
    assert user32.events.count(win32con.MOUSEEVENTF_LEFTDOWN) == 1
    assert user32.events.count(win32con.MOUSEEVENTF_LEFTUP) == 1


def test_successful_physical_click_acknowledges_automation_input(monkeypatch):
    user32 = PhysicalCursorUser32()
    acknowledgements = []
    monkeypatch.setattr(window.ctypes.windll, "user32", user32)
    monkeypatch.setattr(window.time, "sleep", lambda _seconds: None)
    window.set_automation_input_observer(lambda: acknowledgements.append(True))
    try:
        assert window.physical_click(998, 976)
    finally:
        window.set_automation_input_observer(None)

    assert acknowledgements == [True]


def test_physical_scroll_uses_same_unvirtualized_coordinates(monkeypatch):
    user32 = PhysicalCursorUser32()
    monkeypatch.setattr(window.ctypes.windll, "user32", user32)
    monkeypatch.setattr(window.time, "sleep", lambda _seconds: None)

    assert window.physical_scroll(1280, 1350, -6)

    assert user32.physical_positions == [(1280, 1350), (120, 240)]
    assert win32con.MOUSEEVENTF_WHEEL in user32.events



def test_window_restore_keeps_the_users_previous_state(monkeypatch):
    from types import SimpleNamespace

    calls = []
    user32 = SimpleNamespace(ShowWindow=lambda _hwnd, command: calls.append(command))
    monkeypatch.setattr(window.ctypes, "windll", SimpleNamespace(user32=user32))
    monkeypatch.setattr(window.win32gui, "IsWindow", lambda _hwnd: True)
    monkeypatch.setattr(window.win32gui, "IsIconic", lambda _hwnd: True)
    monkeypatch.setattr(window.win32gui, "IsWindowVisible", lambda _hwnd: True)
    monkeypatch.setattr(window.time, "sleep", lambda _seconds: None)

    assert window.maximize_game_window(11) is True
    assert calls == [win32con.SW_RESTORE]
    assert win32con.SW_MAXIMIZE not in calls


def test_non_minimized_window_is_not_touched(monkeypatch):
    from types import SimpleNamespace

    calls = []
    user32 = SimpleNamespace(ShowWindow=lambda _hwnd, command: calls.append(command))
    monkeypatch.setattr(window.ctypes, "windll", SimpleNamespace(user32=user32))
    monkeypatch.setattr(window.win32gui, "IsWindow", lambda _hwnd: True)
    monkeypatch.setattr(window.win32gui, "IsIconic", lambda _hwnd: False)
    monkeypatch.setattr(window.win32gui, "IsWindowVisible", lambda _hwnd: True)

    assert window.maximize_game_window(11) is True
    assert calls == []


def test_windowed_click_keeps_cursor_inside_when_original_was_outside(monkeypatch):
    user32 = PhysicalCursorUser32()
    monkeypatch.setattr(window.ctypes.windll, "user32", user32)
    monkeypatch.setattr(window.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(window, "ensure_game_window_foreground", lambda hwnd: True)
    monkeypatch.setattr(window, "_foreground_matches", lambda hwnd: True)
    monkeypatch.setattr(window, "get_client_rect", lambda hwnd: {
        "left": 100, "top": 200, "width": 800, "height": 600,
        "right": 900, "bottom": 800})

    # Original cursor (10,10) is on another application.
    user32.physical_cursor[:] = [10, 10]
    assert window.physical_click(500, 500, hwnd=7)
    assert user32.physical_positions[-1] == (500, 500)
    assert (10, 10) not in user32.physical_positions[1:]


def test_windowed_click_restores_cursor_that_was_inside_the_client(monkeypatch):
    user32 = PhysicalCursorUser32()
    user32.physical_cursor[:] = [300, 300]
    monkeypatch.setattr(window.ctypes.windll, "user32", user32)
    monkeypatch.setattr(window.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(window, "ensure_game_window_foreground", lambda hwnd: True)
    monkeypatch.setattr(window, "_foreground_matches", lambda hwnd: True)
    monkeypatch.setattr(window, "get_client_rect", lambda hwnd: {
        "left": 100, "top": 200, "width": 800, "height": 600,
        "right": 900, "bottom": 800})

    assert window.physical_click(500, 500, hwnd=7)
    assert user32.physical_positions[-1] == (300, 300)
