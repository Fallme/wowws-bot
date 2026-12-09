"""Pause automated battle input when the player takes over the computer."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import math
import os
from pathlib import Path
import threading
import time


# Native SendInput events reach GetLastInputInfo almost immediately.  Keep a
# very small grace window for our own key injection, but never mask a real
# player keypress for nearly half a second: doing so made manual intervention
# occasionally miss its first key and let the bot steal focus back.
AUTOMATION_TICK_TOLERANCE_MS = 120
# GetAsyncKeyState's transition bit can become visible a little after the
# keybd_event call that produced it.  Limit the late-drain window to the game
# foreground and to a recently acknowledged automation batch.  This prevents
# the bot's own W/Q/E/M edges from being paired with a later mouse event and
# mislabeled as a human keypress.
AUTOMATION_KEY_SETTLE_SECONDS = 0.75
logger = logging.getLogger("intervention")


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = (
        ("cbSize", ctypes.wintypes.UINT),
        ("dwTime", ctypes.wintypes.DWORD),
    )


def _last_input_tick() -> int:
    info = _LASTINPUTINFO(cbSize=ctypes.sizeof(_LASTINPUTINFO), dwTime=0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return 0
    return int(info.dwTime)


def _foreground_window() -> int:
    # The default ctypes conversion would truncate the 64-bit HWND to 32 bits.
    user32 = ctypes.windll.user32
    get_foreground = user32.GetForegroundWindow
    get_foreground.restype = ctypes.wintypes.HWND
    return int(get_foreground() or 0)


def _same_game_surface(target: int, foreground: int) -> bool:
    """Treat child/owned DirectX surfaces from the game process as foreground.

    World of Warships can replace or foreground a render child without the
    player switching applications. Exact HWND comparison turns that internal
    transition into a false user pause, so compare root windows and process
    ownership as well.
    """
    target = int(target or 0)
    foreground = int(foreground or 0)
    if not target or not foreground:
        return False
    if target == foreground:
        return True
    try:
        user32 = ctypes.windll.user32
        get_ancestor = user32.GetAncestor
        get_ancestor.argtypes = (ctypes.wintypes.HWND, ctypes.wintypes.UINT)
        get_ancestor.restype = ctypes.wintypes.HWND
        foreground_root = int(get_ancestor(foreground, 2) or 0)
        target_root = int(get_ancestor(target, 2) or 0)
        if foreground_root and target_root and foreground_root == target_root:
            return True

        get_pid = user32.GetWindowThreadProcessId
        get_pid.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.POINTER(ctypes.wintypes.DWORD),
        )
        get_pid.restype = ctypes.wintypes.DWORD
        target_pid = ctypes.wintypes.DWORD(0)
        foreground_pid = ctypes.wintypes.DWORD(0)
        get_pid(target, ctypes.byref(target_pid))
        get_pid(foreground, ctypes.byref(foreground_pid))
        return bool(
            target_pid.value
            and target_pid.value == foreground_pid.value
        )
    except Exception:
        return False


_LAST_KEYS: tuple[int, ...] = ()

_KEYBOARD_VKS = tuple(
    list(range(0x30, 0x3A))          # 0-9
    + list(range(0x41, 0x5B))        # A-Z
    + [0x08, 0x09, 0x0D, 0x1B, 0x20, 0x25, 0x26, 0x27, 0x28,
       0x10, 0x11, 0x12, 0x14, 0x5B, 0x5C, 0x2C, 0x2E, 0x2D, 0x24, 0x23]
    + list(range(0xA0, 0xA6))        # L/R Shift、Ctrl、Alt
    + [0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF, 0xC0, 0xDB, 0xDC, 0xDD, 0xDE, 0xE2]
)


def _keyboard_keys() -> tuple[int, ...]:
    """Return the virtual-key codes that transitioned since the last query."""
    user32 = ctypes.windll.user32
    pressed = []
    for virtual_key in _KEYBOARD_VKS:
        if int(user32.GetAsyncKeyState(virtual_key)) & 0x0001:
            pressed.append(virtual_key)
    return tuple(pressed)


_KEY_DOWN_SINCE: dict[int, float] = {}


def _automation_held_keys(controller) -> frozenset:
    """Virtual keys the bot itself is holding (A/D steering) right now."""
    keys = getattr(controller, "held_virtual_keys", None)
    try:
        values = keys() if callable(keys) else (keys or ())
        return frozenset(int(value) for value in values)
    except (TypeError, ValueError):
        return frozenset()


_MOUSE_VKS = (0x01, 0x02, 0x04, 0x05, 0x06)  # L/R/M/X1/X2 buttons


def _mouse_buttons() -> bool:
    """True when a mouse button transitioned since the previous query."""
    user32 = ctypes.windll.user32
    return any(int(user32.GetAsyncKeyState(vk)) & 0x0001 for vk in _MOUSE_VKS)


def _keys_down() -> frozenset:
    """Virtual keys currently held (high bit), for automation comparison."""
    user32 = ctypes.windll.user32
    return frozenset(
        virtual_key for virtual_key in _KEYBOARD_VKS
        if int(user32.GetAsyncKeyState(virtual_key)) & 0x8000
    )


def _any_key_down(hold_seconds: float = 0.35, exclude=frozenset()) -> bool:
    """True while a watched key has been held longer than a key tap.

    The delay keeps our own injected W/A/D taps (released within a frame or
    two) from looking like the player holding a key. ``exclude`` drops the
    keys the controller deliberately holds (steering A/D), which otherwise
    looked like a user holding a key for the entire steering order.
    """
    user32 = ctypes.windll.user32
    now = time.monotonic()
    held = False
    for virtual_key in _KEYBOARD_VKS:
        if virtual_key in exclude:
            _KEY_DOWN_SINCE.pop(virtual_key, None)
            continue
        if int(user32.GetAsyncKeyState(virtual_key)) & 0x8000:
            since = _KEY_DOWN_SINCE.setdefault(virtual_key, now)
            if now - since >= hold_seconds:
                held = True
        else:
            _KEY_DOWN_SINCE.pop(virtual_key, None)
    return held


def _key_name(virtual_key: int) -> str:
    if 0x30 <= virtual_key <= 0x39 or 0x41 <= virtual_key <= 0x5A:
        return chr(virtual_key)
    return {
        0x08: "Backspace", 0x09: "Tab", 0x0D: "Enter", 0x1B: "Esc", 0x20: "Space",
        0x25: "Left", 0x26: "Up", 0x27: "Right", 0x28: "Down",
        0x10: "Shift", 0xA0: "LShift", 0xA1: "RShift",
        0x11: "Ctrl", 0xA2: "LCtrl", 0xA3: "RCtrl",
        0x12: "Alt", 0xA4: "LAlt", 0xA5: "RAlt",
        0x5B: "Win", 0x5C: "RWin",
    }.get(virtual_key) or f"VK{virtual_key:02X}"


def _keyboard_activity() -> bool:
    """Return whether any real/injected keyboard key changed since last poll.

    ``GetLastInputInfo`` reports mouse and keyboard together.  The low bit of
    ``GetAsyncKeyState`` records a key transition since our previous query, so
    scanning keyboard virtual-key codes lets ordinary mouse movement/clicks be
    ignored without installing a global hook.
    """
    global _LAST_KEYS
    user32 = ctypes.windll.user32
    pressed = []
    # Query only real keys. Scanning every VK code reported phantom transitions
    # for unmapped values, which kept "keyboard activity" true and blocked the
    # quiet-period resume.
    for virtual_key in _KEYBOARD_VKS:
        # Bit 0 means the key transitioned since our previous query. Bit 15
        # only means that it is currently down. Treating bit 15 as activity
        # made a held/stale key look new whenever an automated cursor move
        # changed GetLastInputInfo, so the bot cancelled its own UI click.
        if int(user32.GetAsyncKeyState(virtual_key)) & 0x0001:
            pressed.append(virtual_key)
    _LAST_KEYS = tuple(pressed)
    return bool(pressed)


def _tick_distance(left: int, right: int) -> int:
    """Return the unsigned 32-bit distance between Windows tick counters."""
    return min((left - right) & 0xFFFFFFFF, (right - left) & 0xFFFFFFFF)


def _is_browser_window(hwnd) -> bool:
    """Whether a foreground window belongs to the console's browser.

    Only the browser that hosts the control panel gets the post-Continue
    grace; typing in any other application is still a real takeover.
    """
    try:
        import win32gui
        name = str(win32gui.GetClassName(int(hwnd or 0)) or "")
    except Exception:
        return False
    return any(key in name for key in (
        "Chrome_WidgetWin", "MozillaWindowClass", "ApplicationFrameWindow",
        "WebView2", "CEF", "Edge", "Firefox", "Opera"))


class UserInterventionMonitor:
    """Observe real user input without mistaking our own injections.

    ``GetLastInputInfo`` is system-wide. Keyboard activity therefore pauses
    automation even after the user has switched to another window. An explicit
    foreground switch also starts one pause window. Mouse-only activity inside
    the game is ignored, but mouse use after switching away extends that pause
    and can latch it. Native injected ticks are ignored.
    """

    def __init__(
        self,
        hwnd,
        *,
        pause_seconds: float = 4.0,
        latch_seconds: float = 20.0,
        resume_path=None,
        pause_path=None,
        input_tick_reader=None,
        keyboard_activity_reader=None,
        mouse_activity_reader=None,
        foreground_reader=None,
        foreground_matcher=None,
    ):
        self.hwnd = int(hwnd or 0)
        self.pause_seconds = max(1.0, float(pause_seconds))
        self.latch_seconds = max(self.pause_seconds, float(latch_seconds))
        configured_resume_path = resume_path or os.environ.get("WOWS_RESUME_FILE")
        self.resume_path = Path(configured_resume_path) if configured_resume_path else None
        configured_pause_path = pause_path or os.environ.get("WOWS_PAUSE_FILE")
        self.pause_path = Path(configured_pause_path) if configured_pause_path else None
        self._input_tick_reader = input_tick_reader or _last_input_tick
        self._keyboard_activity_reader = keyboard_activity_reader or (
            _keyboard_activity if input_tick_reader is None else lambda: True
        )
        self._mouse_activity_reader = mouse_activity_reader or _mouse_buttons
        self._last_mouse_automation_tick: int | None = None
        self._foreground_reader = foreground_reader or _foreground_window
        self._foreground_matcher = foreground_matcher or _same_game_surface
        self._last_seen_tick: int | None = None
        self.pause_until = 0.0
        self.intervention_started_at: float | None = None
        self.last_user_input_at: float | None = None
        self.latched = False
        self.web_paused = False
        self.resumed_from_web = False
        self.resume_scene_pending = False
        # A long interaction outside the game requires an explicit Continue,
        # but returning to the game is itself a positive focus signal.  Keep a
        # separate marker so only that safe return path can clear the latch.
        self._latched_while_away = False
        self._last_foreground: int | None = None
        self._resume_foreground: int | None = None
        self._resume_foreground_until = 0.0
        self._automation_keyboard_quiet_until = 0.0
        self.last_trigger = ""
        # A 50 ms foreground watcher records short away-and-back switches that
        # an OCR-bound poll (1-3 s per tick) would otherwise miss entirely.
        self._foreground_watcher = None
        self._away_lock = threading.Lock()
        self._away_events: list[float] = []

    def _is_game_foreground(self, hwnd: int | None) -> bool:
        try:
            return bool(self._foreground_matcher(self.hwnd, int(hwnd or 0)))
        except Exception:
            logger.debug("前台窗口归属判断失败", exc_info=True)
            return int(hwnd or 0) == self.hwnd

    def _start_foreground_watcher(self):
        if self._foreground_watcher is not None:
            return
        if self._foreground_reader is not _foreground_window:
            return  # tests/custom adapters drive the reader themselves

        def watch():
            last = None
            while True:
                try:
                    current = self._foreground_reader()
                except Exception:
                    current = None
                if current and last is not None:
                    if self._is_game_foreground(last) and not self._is_game_foreground(current):
                        with self._away_lock:
                            self._away_events.append(time.monotonic())
                            del self._away_events[:-8]
                last = current
                time.sleep(0.05)

        self._foreground_watcher = threading.Thread(
            target=watch, name="foreground-watch", daemon=True)
        self._foreground_watcher.start()

    def recent_away(self, seconds: float | None = None) -> bool:
        """True when the game lost the foreground within the last N seconds.

        Read-only: the low-level window guard uses this so a quick Alt-Tab
        cannot be followed by the bot immediately yanking the game forward
        again before the next OCR-bound poll notices.
        """
        now = time.monotonic()
        window = (self.pause_seconds + 0.5) if seconds is None else float(seconds)
        with self._away_lock:
            return any(0 <= now - stamp <= window for stamp in self._away_events)

    def _drain_away_events(self) -> float | None:
        with self._away_lock:
            if not self._away_events:
                return None
            latest = self._away_events[-1]
            self._away_events.clear()
        return latest

    def reset(self):
        self._last_seen_tick = self._input_tick_reader()
        self._keyboard_activity_reader()
        self._last_foreground = self._foreground_reader()
        self._automation_keyboard_quiet_until = 0.0
        self.pause_until = 0.0
        self.intervention_started_at = None
        self.last_user_input_at = None
        self.latched = False
        self.web_paused = False
        self.resumed_from_web = False
        self._latched_while_away = False
        self._resume_foreground = None
        self._resume_foreground_until = 0.0
        self.last_trigger = ""

    def _is_resume_surface(self, hwnd: int, now: float | None = None) -> bool:
        """The window that requested Continue is not a player takeover.

        Clicking 继续 in the control panel leaves the browser in front.  The
        bot raises the game, and any glance back at the panel used to look
        like a fresh switch away and re-paused immediately.  Ignore that one
        browser window for a short window after an explicit web resume; other
        applications still count as a takeover.
        """
        current = time.monotonic() if now is None else float(now)
        return bool(
            self._resume_foreground
            and int(hwnd or 0) == self._resume_foreground
            and current <= self._resume_foreground_until
            and _is_browser_window(hwnd)
        )

    def _consume_web_resume(self, now: float) -> bool:
        if self.resume_path is None or not self.resume_path.exists():
            return False
        try:
            self.resume_path.unlink()
        except OSError:
            return False
        self._last_seen_tick = self._input_tick_reader()
        self._keyboard_activity_reader()
        self.pause_until = 0.0
        self.intervention_started_at = None
        self.last_user_input_at = None
        self.latched = False
        self.web_paused = False
        self.resumed_from_web = True
        # A capture or input guard can consume the file before the lifecycle
        # sees the pause. Keep the request until the resume gate acknowledges it.
        self.resume_scene_pending = True
        self._latched_while_away = False
        with self._away_lock:
            self._away_events.clear()
        self.last_trigger = "web_resume"
        # The Continue button is normally clicked from the browser, and the
        # console/runner raises the game before this file is consumed. The
        # window that asked for Continue is therefore the *previous* foreground
        # (the browser), not the game now in front; remembering the game here
        # made the very next look at the console pause again.
        current = self._foreground_reader()
        previous = self._last_foreground
        resume_surface = current
        if (current and previous
                and self._is_game_foreground(current)
                and not self._is_game_foreground(previous)):
            resume_surface = previous
        self._last_foreground = current
        self._resume_foreground = resume_surface
        self._resume_foreground_until = now + 60.0
        return True

    def _note_user_intervention(self, now: float, *, trigger: str) -> None:
        """Extend the quiet-period pause for one verified user action."""
        if (not self.latched and (
                self.intervention_started_at is None
                or self.last_user_input_at is None
                or now - self.last_user_input_at > self.pause_seconds)):
            self.intervention_started_at = now
        was_paused = self.pause_until > now
        self.last_trigger = trigger
        self.last_user_input_at = now
        self.pause_until = max(self.pause_until, now + self.pause_seconds)
        if was_paused and not self.latched:
            logger.info("[USER] 新的%s操作，暂停计时重置为 %.0f 秒",
                        "切屏" if trigger == "window_switch"
                        else "鼠标" if trigger == "mouse" else "键盘",
                        self.pause_seconds)
        was_latched = self.latched
        started_at = self.intervention_started_at
        if started_at is None:
            # A latch carried over from a restored/resumed session can leave
            # the start stamp unset; never subtract None while the user is
            # switching away.
            started_at = self.intervention_started_at = now
        if now - started_at >= self.latch_seconds:
            self.latched = True
            if not was_latched:
                self._latched_while_away = not self._is_game_foreground(
                    self._last_foreground
                )
        if self.latched and not was_latched:
            logger.warning(
                "[USER] 已累计暂停 %.0f 秒（阈值 %.0f 秒），转为强制暂停；"
                "需在控制台或浮窗点击“继续”",
                now - (self.intervention_started_at or now), self.latch_seconds,
            )

    @staticmethod
    def _automation_tick(controller) -> int | None:
        value = getattr(controller, "last_injected_tick_ms", None)
        return None if value is None else int(value)

    @staticmethod
    def _automation_ticks(controller) -> tuple[int, ...]:
        values = getattr(controller, "recent_injected_key_ticks_ms", None)
        if not values:
            tick = UserInterventionMonitor._automation_tick(controller)
            return () if tick is None else (tick,)
        try:
            return tuple(int(value) for value in values)
        except (TypeError, ValueError):
            return ()

    @classmethod
    def _recent_automation_key(cls, controller, current_tick: int,
                              window_ms: int = 5000) -> bool:
        """A tick close to a recent automated key dispatch is not user input.

        A mouse click or cursor move can replace LASTINPUTINFO after our key
        tap but before the next OCR-bound poll, so the exact-tick comparison
        misses it and the click looks like a user pause.
        """
        return any(
            ((current_tick - injected_tick) & 0xFFFFFFFF) <= window_ms
            for injected_tick in cls._automation_ticks(controller)
        )

    def _mouse_is_automation(self, controller, current_tick: int) -> bool:
        last = self._last_mouse_automation_tick
        if last is not None and _tick_distance(current_tick, last) <= 1200:
            return True
        return self._matches_automation_tick(controller, current_tick)

    @classmethod
    def _matches_automation_tick(cls, controller, current_tick: int) -> bool:
        return any(
            _tick_distance(current_tick, injected_tick)
            <= AUTOMATION_TICK_TOLERANCE_MS
            for injected_tick in cls._automation_ticks(controller)
        )

    def acknowledge_automation(self, controller=None) -> None:
        """Consume state left by a known automation keyboard dispatch.

        ``GetAsyncKeyState`` keeps a transition bit until somebody reads it.
        A tactical-map M press followed by an automated cursor move therefore
        used to look like one late *human* keyboard event: LASTINPUTINFO pointed
        at the newer mouse move while the old M transition was still pending.
        Explicitly acknowledging our key dispatch drains that transition and
        establishes a new baseline.  Real keyboard input after this call and
        foreground switches are still observed normally. Mouse-only activity
        is relevant only while the user remains in another foreground app.
        """
        current_tick = self._input_tick_reader()
        injected_ticks = self._automation_ticks(controller)
        # Do not drain a real key that happened after the bot dispatch. The
        # controller observer calls this immediately, so a wider distance is
        # evidence that LASTINPUTINFO now belongs to another input source.
        if (
            injected_ticks
            and not self._matches_automation_tick(controller, current_tick)
        ):
            return
        self._last_seen_tick = current_tick
        self._keyboard_activity_reader()
        try:
            if self._mouse_activity_reader():
                self._last_mouse_automation_tick = current_tick
        except Exception:
            pass
        if injected_ticks:
            self._automation_keyboard_quiet_until = (
                time.monotonic() + AUTOMATION_KEY_SETTLE_SECONDS
            )
        current_foreground = self._foreground_reader()
        if current_foreground:
            self._last_foreground = current_foreground

    def _log_countdown(self, now: float) -> None:
        """Print the remaining quiet seconds once per second while paused."""
        if self.latched:
            if self.intervention_started_at is None:
                self._last_countdown = None
                return
            elapsed = int(max(0.0, now - self.intervention_started_at))
            if elapsed != getattr(self, "_last_countdown", None):
                self._last_countdown = elapsed
                logger.info(
                    "[USER] 强制暂停中：已暂停 %d 秒；需在控制台或浮窗点击“继续”",
                    elapsed,
                )
            return
        if self.intervention_started_at is None or self.pause_until <= now:
            self._last_countdown = None
            return
        seconds = int(math.ceil(self.pause_until - now))
        elapsed = max(0.0, now - (self.intervention_started_at or now))
        if seconds != getattr(self, "_last_countdown", None):
            self._last_countdown = seconds
            logger.info(
                "[USER] 暂停中：已暂停 %.0f 秒，静默剩余 %d 秒（累计满 %.0f 秒转强制暂停）",
                elapsed, seconds, self.latch_seconds,
            )

    def poll(self, controller, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else float(now)
        self.resumed_from_web = False
        if self.pause_path is not None and self.pause_path.exists():
            self.latched = True
            self.web_paused = True
            return True
        if self._consume_web_resume(now):
            return False
        # Losing foreground after the game was active is itself a user
        # takeover signal.  This closes the focus-stealing race even when the
        # Alt+Tab/Win key transition occurs while OCR is busy, or when the
        # user switches applications with the taskbar.  Ordinary mouse use
        # inside the current window still does not pause automation.
        current_foreground = self._foreground_reader()
        previous_foreground = self._last_foreground
        if current_foreground:
            self._last_foreground = current_foreground
        if (
            previous_foreground and current_foreground
            and not self._is_game_foreground(previous_foreground)
            and self._is_game_foreground(current_foreground)
        ):
            logger.info("[SYSTEM] 用户切回游戏窗口")
        if (
            self._is_game_foreground(previous_foreground)
            and current_foreground
            and not self._is_game_foreground(current_foreground)
            and not self._is_resume_surface(current_foreground, now)
        ):
            logger.info(
                "[USER] 检测到切屏: 游戏窗口=%s，当前前台=%s；至少静默 %.0f 秒前不切回游戏",
                self.hwnd,
                current_foreground,
                self.pause_seconds,
            )
            self._note_user_intervention(now, trigger="window_switch")
        away_at = self._drain_away_events()
        if away_at is not None and self._is_game_foreground(current_foreground):
            # The user switched away and back between two polls (an OCR tick
            # can last seconds), so the foreground snapshot alone showed no
            # change. The watcher caught it; pause immediately.
            logger.info(
                "[USER] 检测到短暂切屏（%.1f 秒前切走又切回），补记暂停",
                max(0.0, now - away_at),
            )
            self._note_user_intervention(now, trigger="window_switch")
        current_tick = self._input_tick_reader()
        previous_tick = self._last_seen_tick
        self._last_seen_tick = current_tick

        self._log_countdown(now)
        try:
            mouse_pressed = bool(self._mouse_activity_reader())
        except Exception:
            mouse_pressed = False
        if mouse_pressed and previous_tick is not None and (
                current_tick != previous_tick):
            if not self._mouse_is_automation(controller, current_tick):
                if self.latched or now < self.pause_until:
                    # Working elsewhere keeps the pause alive; the five
                    # second quiet clock restarts from this click.
                    self._note_user_intervention(now, trigger="mouse")
                elif self._is_game_foreground(current_foreground):
                    self._note_user_intervention(now, trigger="mouse")
        if previous_tick is None or current_tick == previous_tick:
            if self.latched:
                # A long interaction is a forced pause: it only ends with an
                # explicit Continue from the console or the floating window,
                # never by simply returning to the game.
                return True
            if now >= self.pause_until and self.intervention_started_at is not None:
                self.intervention_started_at = None
                self.last_user_input_at = None
            return now < self.pause_until
        # Inside the game, mouse-only activity remains harmless. Once the user
        # has switched away, mouse movement in the other window (reading the
        # console, moving between panes) is not deliberate control of the
        # game, so it must not keep extending the pause: only keyboard input
        # counts as continued work elsewhere. The explicit switch still pauses.
        if not self._keyboard_activity_reader():
            return self.latched or now < self.pause_until
        held_by_automation = _automation_held_keys(controller)
        if (held_by_automation
                and _keys_down() <= held_by_automation
                and self._recent_automation_key(controller, current_tick, window_ms=10000)):
            # The only keys down are the steering keys this bot pressed
            # itself; a mouse click may have refreshed LASTINPUTINFO after
            # them, but this is still not player input. If the user adds any
            # other key, this is false and normal handling continues.
            return self.latched or now < self.pause_until
        if (
            self._is_game_foreground(current_foreground)
            and not _any_key_down(0.12, held_by_automation)
            and self._recent_automation_key(controller, current_tick)
        ):
            # The transition bit belongs to our own earlier tap; a mouse click
            # merely advanced LASTINPUTINFO before the next poll.
            return self.latched or now < self.pause_until

        is_automation = self._matches_automation_tick(controller, current_tick)
        # The async transition bit for a known injected key can arrive after
        # its exact LASTINPUTINFO tick has already been replaced by mouse
        # motion.  Drain that delayed edge only while the game remains in the
        # foreground; a genuine Alt+Tab is still caught by window_switch.
        is_late_automation = (
            self._is_game_foreground(current_foreground)
            and time.monotonic() <= self._automation_keyboard_quiet_until
        )
        if not is_automation and not is_late_automation:
            if (current_foreground
                    and not self._is_game_foreground(current_foreground)
                    and self._is_resume_surface(current_foreground, now)):
                # Typing in the console window that just asked to Continue is
                # not a takeover; otherwise the first click back into the panel
                # re-paused the run and looked like Continue never worked.
                return self.latched or now < self.pause_until
            if now - getattr(self, "_last_key_log", 0.0) >= 1.0:
                self._last_key_log = now
                pressed = " ".join(_key_name(key) for key in _LAST_KEYS) or "按键"
                where = ("游戏内" if self._is_game_foreground(current_foreground)
                         else "后台窗口")
                logger.info("[USER] 键盘操作(%s): %s；暂停自动流程", where, pressed)
            self._note_user_intervention(now, trigger="keyboard")
        return self.latched or now < self.pause_until

    @property
    def remaining_seconds(self) -> float:
        if self.latched:
            return 0.0
        return max(0.0, self.pause_until - time.monotonic())

    def continuous_seconds(self, now: float | None = None) -> float:
        if self.intervention_started_at is None:
            return 0.0
        current = time.monotonic() if now is None else float(now)
        return max(0.0, current - self.intervention_started_at)

    def command_generation_paused(self, now: float | None = None,
                                  controller=None) -> bool:
        """Inspect pause state without consuming resume files or input events."""
        if self.resume_scene_pending:
            return True
        if self.resume_path is not None and self.resume_path.exists():
            return False
        if self.pause_path is not None and self.pause_path.exists():
            return True
        if _any_key_down(exclude=_automation_held_keys(controller)):
            # A held key means the player is still acting; keep the quiet
            # clock fresh so releasing the last key still gets a full pause.
            current = time.monotonic() if now is None else float(now)
            self._note_user_intervention(current, trigger="keyboard")
            return True
        current = time.monotonic() if now is None else float(now)
        return bool(self.latched or current < self.pause_until)
