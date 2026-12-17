"""Windows game-window discovery and physical cursor operations."""

import ctypes
import ctypes.wintypes
import logging
import os
from pathlib import Path
import re
import time

import win32con
import win32gui
import win32process


logger = logging.getLogger("window")
DEFAULT_GAME_PROCESS_NAMES = frozenset(
    {
        "worldofwarships.exe",
        "worldofwarships64.exe",
        "worldofwarships32.exe",
    }
)
_INTERACTION_PAUSE_GUARD = None
_AUTOMATION_INPUT_OBSERVER = None
MIN_GAME_SURFACE_WIDTH = 640
MIN_GAME_SURFACE_HEIGHT = 360
_FOREGROUND_WARN_LAST = {}
_FOREGROUND_WARN_INTERVAL = 30.0
_LOG_CLOCK = time.monotonic


def _warn_throttled(key, message, *args, interval=_FOREGROUND_WARN_INTERVAL):
    now = _LOG_CLOCK()
    last = _FOREGROUND_WARN_LAST.get(key)
    if last is not None and now - last < interval:
        return
    _FOREGROUND_WARN_LAST[key] = now
    logger.warning(message, *args)


def input_desktop_locked() -> bool:
    """True when the interactive desktop is locked or not the default one.

    While the workstation is locked the foreground window belongs to the lock
    screen and SetForegroundWindow cannot activate the game. Retrying only
    spams logs and keeps joining input queues; recovery resumes by itself once
    the user unlocks the session.
    """
    try:
        user32 = ctypes.windll.user32
        user32.OpenInputDesktop.restype = ctypes.wintypes.HANDLE
        user32.OpenInputDesktop.argtypes = [
            ctypes.wintypes.DWORD, ctypes.wintypes.BOOL, ctypes.wintypes.DWORD,
        ]
        user32.CloseDesktop.argtypes = [ctypes.wintypes.HANDLE]
        user32.GetUserObjectInformationW.argtypes = [
            ctypes.wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
            ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.wintypes.DWORD),
        ]
        user32.GetUserObjectInformationW.restype = ctypes.wintypes.BOOL
        handle = user32.OpenInputDesktop(0, False, 0x0100)  # DESKTOP_SWITCHDESKTOP
        if not handle:
            return True
        try:
            needed = ctypes.wintypes.DWORD(0)
            if not user32.GetUserObjectInformationW(
                handle, 2, None, 0, ctypes.byref(needed)  # UOI_NAME
            ) and not needed.value:
                return False
            buffer = ctypes.create_unicode_buffer(max(2, needed.value))
            if not user32.GetUserObjectInformationW(
                handle, 2, ctypes.cast(buffer, ctypes.c_void_p),
                ctypes.sizeof(buffer), ctypes.byref(needed),
            ):
                return False
            return buffer.value.lower() != "default"
        finally:
            user32.CloseDesktop(handle)
    except Exception:
        return False


def configured_game_process_names() -> frozenset[str]:
    """Return exact executable names allowed to own the game window.

    ``WOWS_GAME_PROCESS_NAMES`` can add regional/custom client names separated
    by commas or semicolons.  Window titles are deliberately not used: a video,
    browser tab or media player can contain "World of Warships" in its title.
    """

    configured = os.environ.get("WOWS_GAME_PROCESS_NAMES", "")
    additions = {
        Path(value.strip().strip('"')).name.lower()
        for value in re.split(r"[,;]", configured)
        if value.strip()
    }
    return frozenset(DEFAULT_GAME_PROCESS_NAMES | additions)


def window_process_identity(hwnd) -> tuple[int, str, str]:
    """Return ``(pid, executable_name, executable_path)`` for one HWND.

    Process lookup is fail-closed.  Automation must never focus or send input
    to an unverified window merely because its title resembles the game.
    """

    if not hwnd:
        return 0, "", ""
    process_handle = 0
    try:
        _thread_id, process_id = win32process.GetWindowThreadProcessId(int(hwnd))
        process_id = int(process_id or 0)
        if not process_id:
            return 0, "", ""
        kernel32 = ctypes.windll.kernel32
        open_process = kernel32.OpenProcess
        open_process.argtypes = [
            ctypes.wintypes.DWORD,
            ctypes.wintypes.BOOL,
            ctypes.wintypes.DWORD,
        ]
        open_process.restype = ctypes.wintypes.HANDLE
        query_image = kernel32.QueryFullProcessImageNameW
        query_image.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.wintypes.DWORD,
            ctypes.wintypes.LPWSTR,
            ctypes.POINTER(ctypes.wintypes.DWORD),
        ]
        query_image.restype = ctypes.wintypes.BOOL
        process_handle = open_process(
            0x1000,  # PROCESS_QUERY_LIMITED_INFORMATION
            False,
            process_id,
        )
        if not process_handle:
            return process_id, "", ""
        capacity = 32768
        buffer = ctypes.create_unicode_buffer(capacity)
        size = ctypes.wintypes.DWORD(capacity)
        if not query_image(
            process_handle,
            0,
            buffer,
            ctypes.byref(size),
        ):
            return process_id, "", ""
        executable_path = buffer.value.strip()
        return process_id, Path(executable_path).name.lower(), executable_path
    except Exception:
        logger.debug("无法读取窗口进程身份: hwnd=%s", hwnd, exc_info=True)
        return 0, "", ""
    finally:
        if process_handle:
            try:
                close_handle = ctypes.windll.kernel32.CloseHandle
                close_handle.argtypes = [ctypes.wintypes.HANDLE]
                close_handle.restype = ctypes.wintypes.BOOL
                close_handle(process_handle)
            except Exception:
                pass


def is_game_process_window(hwnd) -> bool:
    process_id, executable_name, executable_path = window_process_identity(hwnd)
    matched = bool(
        process_id and executable_name in configured_game_process_names()
    )
    logger.debug(
        "窗口进程校验: hwnd=%s pid=%s exe=%s path=%s matched=%s",
        hwnd,
        process_id,
        executable_name or "unknown",
        executable_path or "unknown",
        matched,
    )
    return matched


def set_interaction_pause_guard(guard=None) -> None:
    """Install the process-wide final interlock for focus and input actions.

    Scene code already checks pause before starting an operation, but a user
    keypress can arrive during a multi-attempt foreground activation or while
    the cursor is moving toward a verified control.  The low-level window
    module therefore rechecks this guard immediately before every focus,
    maximize, click and scroll side effect.
    """
    global _INTERACTION_PAUSE_GUARD
    _INTERACTION_PAUSE_GUARD = guard


def set_automation_input_observer(observer=None) -> None:
    """Observe successful low-level UI input owned by the automation.

    Port and result-screen clicks bypass ``KeyboardController``.  Without this
    acknowledgement, their mouse LASTINPUTINFO tick could be combined with a
    delayed automated key transition and falsely pause the whole lifecycle.
    """
    global _AUTOMATION_INPUT_OBSERVER
    _AUTOMATION_INPUT_OBSERVER = observer


def _acknowledge_automation_input() -> None:
    observer = _AUTOMATION_INPUT_OBSERVER
    if observer is None:
        return
    try:
        observer()
    except Exception:
        logger.exception("自动点击监听回执失败；保留已完成的游戏点击")


def _interaction_paused() -> bool:
    guard = _INTERACTION_PAUSE_GUARD
    if guard is None:
        return False
    try:
        return bool(guard())
    except Exception:
        logger.exception("底层暂停门禁检查失败；按暂停处理")
        return True


def _enable_dpi_awareness():
    """Keep captures and clicks in the same physical-pixel coordinate space."""
    try:
        # The API returns FALSE instead of raising when the request is denied.
        # Treat only a successful call as configured so the older fallbacks
        # still get a chance on hosts that impose their own DPI context.
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(
            ctypes.c_void_p(-4)
        ):
            return
    except (AttributeError, OSError):
        pass
    try:
        # S_OK (0) means success. E_ACCESSDENIED means a context was already
        # chosen, in which case the physical cursor APIs below remain the
        # authoritative coordinate conversion path.
        if int(ctypes.windll.shcore.SetProcessDpiAwareness(2)) == 0:
            return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


_enable_dpi_awareness()


def _get_physical_cursor_pos(user32, point) -> bool:
    """Read the cursor in unvirtualized desktop pixels when Windows supports it."""
    getter = getattr(user32, "GetPhysicalCursorPos", None)
    if getter is not None:
        try:
            if getter(ctypes.byref(point)):
                return True
        except (AttributeError, OSError):
            pass
    return bool(user32.GetCursorPos(ctypes.byref(point)))


def _set_physical_cursor_pos(user32, x: int, y: int) -> bool:
    """Position the cursor using physical pixels, bypassing DPI virtualization."""
    setter = getattr(user32, "SetPhysicalCursorPos", None)
    if setter is not None:
        try:
            if setter(int(x), int(y)):
                return True
        except (AttributeError, OSError):
            pass
    return bool(user32.SetCursorPos(int(x), int(y)))


def _foreground_matches(hwnd) -> bool:
    """Treat a foreground child/owned game surface as the game window itself."""
    try:
        foreground = int(win32gui.GetForegroundWindow() or 0)
        target = int(hwnd)
        if foreground == target:
            return is_usable_game_window(target)
        if not foreground:
            return False
        foreground_root = int(win32gui.GetAncestor(foreground, win32con.GA_ROOT))
        target_root = int(win32gui.GetAncestor(target, win32con.GA_ROOT))
        if foreground_root and target_root and foreground_root == target_root:
            # A child/render surface is allowed when its root is the usable
            # game window. This rejects a tiny helper HWND that happens to be
            # foreground while preserving normal child-window activation.
            return is_usable_game_window(target_root) or is_usable_game_window(target)
        # DirectX can replace the visible render surface without immediately
        # invalidating the previously bound top-level HWND. Treat any visible
        # surface owned by the exact same game process as foreground, but only
        # when both surfaces have real game-sized geometry. Matching any tiny
        # same-process helper made input appear successful while the game stayed
        # stopped until a manual screen switch.
        _target_thread, target_pid = win32process.GetWindowThreadProcessId(
            target
        )
        _foreground_thread, foreground_pid = (
            win32process.GetWindowThreadProcessId(foreground)
        )
        return bool(
            target_pid
            and int(target_pid) == int(foreground_pid)
            and is_usable_game_window(target)
            and is_usable_game_window(foreground)
        )
    except Exception:
        return False


def activate_window(hwnd):
    """Foreground the game and keep it maximized, without dragging it."""
    if _interaction_paused():
        logger.info("[USER] 暂停期间拒绝激活游戏窗口")
        return False
    try:
        # Never change the user's window mode or size.  Only a minimized
        # window is restored; SW_RESTORE returns to whatever state the user
        # had before (windowed, maximized, borderless fullscreen, etc.).
        if _interaction_paused():
            return False
        if win32gui.IsIconic(int(hwnd)):
            ctypes.windll.user32.ShowWindow(int(hwnd), win32con.SW_RESTORE)
            time.sleep(0.18)
        # Windows blocks plain SetForegroundWindow when the automation process
        # is not the foreground owner.  Temporarily joining the foreground and
        # game input queues is the documented activation route.  This changes
        # activation only: it never posts a mouse event or changes geometry.
        user32 = ctypes.windll.user32
        foreground = int(win32gui.GetForegroundWindow() or 0)
        # GetCurrentThreadId is exported by kernel32, not user32.  Calling it
        # through user32 raised AttributeError and aborted every foreground
        # activation before SetForegroundWindow could run.
        current_thread = int(ctypes.windll.kernel32.GetCurrentThreadId() or 0)
        foreground_thread = 0
        game_thread = 0
        attached_foreground = False
        attached_game = False
        try:
            if foreground:
                foreground_thread, _ = win32process.GetWindowThreadProcessId(foreground)
            game_thread, _ = win32process.GetWindowThreadProcessId(int(hwnd))
            if foreground_thread and foreground_thread != current_thread:
                attached_foreground = bool(
                    user32.AttachThreadInput(
                        current_thread,
                        int(foreground_thread),
                        True,
                    )
                )
            if game_thread and game_thread != current_thread:
                attached_game = bool(
                    user32.AttachThreadInput(current_thread, int(game_thread), True)
                )
            try:
                # ASFW_ANY is advisory only.  The result is still checked below.
                user32.AllowSetForegroundWindow(0xFFFFFFFF)
            except Exception:
                pass
            if _interaction_paused():
                return False
            win32gui.BringWindowToTop(int(hwnd))
            user32.SetForegroundWindow(int(hwnd))
            user32.SetActiveWindow(int(hwnd))
            user32.SetFocus(int(hwnd))
            # Some full-screen DirectX windows ignore SetForegroundWindow
            # while another desktop app owns the foreground lock.  This Win32
            # activation fallback changes z-order only (SWP_NOMOVE/NOSIZE),
            # never the game's coordinates or size.
            if not _foreground_matches(hwnd) and not _interaction_paused():
                try:
                    user32.SwitchToThisWindow(int(hwnd), True)
                except Exception:
                    pass
                try:
                    win32gui.SetWindowPos(
                        int(hwnd),
                        win32con.HWND_TOP,
                        0,
                        0,
                        0,
                        0,
                        win32con.SWP_NOMOVE
                        | win32con.SWP_NOSIZE
                        | win32con.SWP_SHOWWINDOW,
                    )
                    win32gui.SetForegroundWindow(int(hwnd))
                except Exception:
                    logger.debug("DirectX foreground fallback failed", exc_info=True)
            if not _foreground_matches(hwnd) and not _interaction_paused():
                try:
                    # SetForegroundWindow can remain locked even after the
                    # input queues were joined. A short topmost transition is
                    # a z-order operation only and gives a maximized DirectX
                    # window one final activation path without synthetic Alt
                    # keys (which would be misreported as user intervention).
                    flags = (
                        win32con.SWP_NOMOVE
                        | win32con.SWP_NOSIZE
                        | win32con.SWP_SHOWWINDOW
                    )
                    if win32gui.IsIconic(int(hwnd)):
                        user32.ShowWindowAsync(int(hwnd), win32con.SW_RESTORE)
                    win32gui.SetWindowPos(
                        int(hwnd), win32con.HWND_TOPMOST, 0, 0, 0, 0, flags
                    )
                    win32gui.SetWindowPos(
                        int(hwnd), win32con.HWND_NOTOPMOST, 0, 0, 0, 0, flags
                    )
                    win32gui.BringWindowToTop(int(hwnd))
                    win32gui.SetForegroundWindow(int(hwnd))
                except Exception:
                    logger.debug("DirectX topmost activation fallback failed", exc_info=True)
        finally:
            if attached_game:
                user32.AttachThreadInput(current_thread, int(game_thread), False)
            if attached_foreground:
                user32.AttachThreadInput(current_thread, int(foreground_thread), False)
        time.sleep(0.14)
        return _foreground_matches(hwnd)
    except Exception:
        logger.debug("游戏窗口前台激活异常", exc_info=True)
        return False


def is_fullscreen_window(hwnd) -> bool:
    """True for exclusive/borderless fullscreen, where external resizing is
    pointless: the client fills its monitor. The console policy is to leave
    such a client exactly as it is instead of fighting it.
    """
    try:
        rect = get_client_rect(int(hwnd))
        import win32api
        monitor = win32api.MonitorFromWindow(
            int(hwnd), win32con.MONITOR_DEFAULTTONEAREST)
        left, top, right, bottom = win32api.GetMonitorInfo(monitor)["Monitor"]
        fills = (rect["left"] <= left + 2 and rect["top"] <= top + 2
                 and rect["right"] >= right - 2 and rect["bottom"] >= bottom - 2)
        if not fills:
            return False
        style = win32gui.GetWindowLong(int(hwnd), win32con.GWL_STYLE)
        if not style & win32con.WS_CAPTION:
            return True
        return _is_maximized(int(hwnd))
    except Exception:
        return False


def _is_maximized(hwnd) -> bool:
    """``win32gui.IsZoomed`` is absent from some pywin32 builds; user32 has it."""
    try:
        return bool(ctypes.windll.user32.IsZoomed(int(hwnd)))
    except Exception:
        return False


def _window_fills_monitor(hwnd) -> bool:
    """True when the client already covers its monitor (borderless/maxed).

    Such a window must never receive SW_MAXIMIZE again: on a borderless
    client it toggles the decorations and flashes the screen.
    """
    try:
        import win32api
        monitor = win32api.MonitorFromWindow(
            int(hwnd), win32con.MONITOR_DEFAULTTONEAREST)
        info = win32api.GetMonitorInfo(monitor)
        left, top, right, bottom = info["Monitor"]
        client = get_client_rect(hwnd)
        return (
            client["left"] <= left + 2 and client["top"] <= top + 2
            and client["right"] >= right - 2 and client["bottom"] >= bottom - 2
        )
    except Exception:
        return _is_maximized(hwnd)


GAME_WINDOW_SIZE_ENV = "WOWS_WINDOW_SIZE"
_WINDOW_SIZE_PATTERN = re.compile(r"^(\d{3,5})\s*[xX×*]\s*(\d{3,5})$")


def configured_game_window_size():
    """Return the fixed client size requested for this run, if any.

    ``WOWS_WINDOW_SIZE=1920x1080`` keeps the game at one physical client size
    for every round: the HUD scale anchors and the click map then stay valid
    between launches instead of following whatever size the user left behind.
    """
    raw = os.environ.get(GAME_WINDOW_SIZE_ENV, "").strip()
    match = _WINDOW_SIZE_PATTERN.match(raw)
    if match is None:
        return None
    width, height = int(match.group(1)), int(match.group(2))
    if not (MIN_GAME_SURFACE_WIDTH <= width <= 7680
            and MIN_GAME_SURFACE_HEIGHT <= height <= 4320):
        return None
    return width, height


def fit_game_window(hwnd, size=None) -> bool:
    """Resize the game's client area to one size and keep it there.

    The requested rectangle is the client area, not the outer window: a
    bordered window keeps its title bar/frame, so the outer size grows by the
    measured frame difference.  The result is verified against a fresh client
    rect; exclusive fullscreen ignores SetWindowPos and reports False instead
    of pretending the size took effect.
    """
    if _interaction_paused():
        logger.info("[USER] 暂停期间拒绝调整游戏窗口尺寸")
        return False
    target = tuple(size or configured_game_window_size() or ())
    if len(target) != 2:
        return False
    if not hwnd or not win32gui.IsWindow(int(hwnd)):
        return False
    target_width, target_height = int(target[0]), int(target[1])
    try:
        if not win32gui.IsWindowVisible(int(hwnd)):
            return False
        if win32gui.IsIconic(int(hwnd)) or _is_maximized(int(hwnd)):
            ctypes.windll.user32.ShowWindow(int(hwnd), win32con.SW_RESTORE)
            time.sleep(0.18)
        client = get_client_rect(int(hwnd))
        if client["width"] == target_width and client["height"] == target_height:
            return True
        outer = get_window_rect(int(hwnd))
        frame_width = outer["width"] - client["width"]
        frame_height = outer["height"] - client["height"]
        width, height = target_width + frame_width, target_height + frame_height
        import win32api
        monitor = win32api.MonitorFromWindow(
            int(hwnd), win32con.MONITOR_DEFAULTTONEAREST)
        info = win32api.GetMonitorInfo(monitor)
        left, top, right, bottom = info["Monitor"]
        x = left + max(0, (right - left - width) // 2)
        y = top + max(0, (bottom - top - height) // 2)
        win32gui.SetWindowPos(
            int(hwnd), 0, int(x), int(y), int(width), int(height),
            win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE,
        )
        time.sleep(0.2)
        fitted = get_client_rect(int(hwnd))
        matched = (fitted["width"] == target_width
                   and fitted["height"] == target_height)
        if matched:
            logger.info("[操作] 游戏窗口已固定为 %sx%s（客户区）",
                        target_width, target_height)
            _fit_warned.pop(int(hwnd), None)
        else:
            _warn_fit_failure(int(hwnd), fitted, target_width, target_height)
        return matched
    except Exception:
        logger.warning("游戏窗口尺寸调整失败；请在游戏内使用窗口模式",
                       exc_info=True)
        return False


_fit_warned = {}


def _warn_fit_failure(hwnd, fitted, target_width, target_height):
    """Warn at a low rate; a fullscreen client is the usual reason."""
    now = time.monotonic()
    stamp = _fit_warned.get(hwnd)
    if stamp is not None and now - stamp < 30.0:
        return
    _fit_warned[hwnd] = now
    if _window_fills_monitor(hwnd):
        logger.warning(
            "游戏窗口是全屏/无边框全屏，外部无法改成 %sx%s 客户区；"
            "请在游戏设置里切换为「窗口化」后再运行",
            target_width, target_height,
        )
    else:
        logger.warning(
            "游戏窗口尺寸调整未生效（当前 %sx%s，目标 %sx%s），将每 2.5 秒重试",
            fitted["width"], fitted["height"], target_width, target_height,
        )


def ensure_game_window_size(hwnd, size=None, *, timeout: float = 6.0,
                           interval: float = 0.4) -> bool:
    """Keep retrying the resize while the client finishes loading.

    The game applies its own saved window size while the login/port screens
    load and can overwrite a single early SetWindowPos. Repeating the request
    for a few seconds wins that race; the runtime also re-checks periodically.
    """
    target = size or configured_game_window_size()
    if not target:
        return False
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        if fit_game_window(hwnd, target):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(max(0.1, interval))


def maximize_game_window(hwnd, force: bool = False) -> bool:
    """Restore the window, or maximize only when the run explicitly asks."""
    if _interaction_paused():
        logger.info("[USER] 暂停期间拒绝调整游戏窗口")
        return False
    try:
        if not win32gui.IsWindow(int(hwnd)):
            return False
        if force:
            # Never re-issue SW_MAXIMIZE to an already maximized or
            # borderless-fullscreen client: it toggles decorations and
            # flashes the whole screen.
            if (not _is_maximized(int(hwnd))
                    and not _window_fills_monitor(int(hwnd))):
                ctypes.windll.user32.ShowWindow(int(hwnd), win32con.SW_MAXIMIZE)
                time.sleep(0.18)
        elif win32gui.IsIconic(int(hwnd)):
            # Only un-minimize.  The game keeps its previous mode: windowed,
            # borderless fullscreen or exclusive fullscreen, at the user's size.
            ctypes.windll.user32.ShowWindow(int(hwnd), win32con.SW_RESTORE)
            time.sleep(0.18)
        return bool(win32gui.IsWindowVisible(int(hwnd)))
    except Exception:
        return False


def is_game_window(hwnd) -> bool:
    """Return whether ``hwnd`` is visible and owned by the game process."""
    if not hwnd:
        return False
    try:
        if not win32gui.IsWindow(int(hwnd)) or not win32gui.IsWindowVisible(int(hwnd)):
            return False
        return is_game_process_window(int(hwnd))
    except Exception:
        return False


def is_usable_game_window(hwnd) -> bool:
    """Return whether a game HWND exposes enough surface for capture/input.

    During DirectX display-mode transitions Windows can briefly expose a
    visible same-process surface with a near-zero rectangle. It is a valid
    process window but not a usable game target, so callers must reacquire or
    activate the real render surface instead of treating it as focused.
    """
    if not hwnd:
        return False
    try:
        rect = get_window_rect(int(hwnd))
        return bool(
            int(rect.get("width", 0)) >= MIN_GAME_SURFACE_WIDTH
            and int(rect.get("height", 0)) >= MIN_GAME_SURFACE_HEIGHT
        )
    except Exception:
        # A recreated render window is not ready until geometry is readable.
        # Reporting success here suppresses foreground restoration/rebinding.
        return False


def ensure_game_window_foreground(hwnd) -> bool:
    """Verify and foreground the game before any capture or input action."""
    if _interaction_paused():
        return False
    if not is_game_window(hwnd):
        _warn_throttled(
            ("hidden", int(hwnd or 0)),
            "目标窗口不是可见的战舰世界窗口: hwnd=%s", hwnd,
        )
        return False
    if _foreground_matches(hwnd):
        _FOREGROUND_WARN_LAST.clear()
        return True
    if input_desktop_locked():
        _warn_throttled(
            ("locked", int(hwnd or 0)),
            "桌面已锁定或输入桌面不可交互，暂不切换游戏前台: hwnd=%s", hwnd,
        )
        return False
    for attempt in range(3):
        if _interaction_paused():
            logger.info("[USER] 前台切换重试期间检测到暂停，立即终止")
            return False
        if _foreground_matches(hwnd):
            return True
        logger.info("[操作] 切换游戏前台 (%s/3) hwnd=%s", attempt + 1, hwnd)
        activate_window(hwnd)
        if _interaction_paused():
            logger.info("[USER] 前台切换被暂停拦截，已撤销")
            return False
        if _foreground_matches(hwnd):
            logger.info("[操作] 前台切换成功：游戏已在最前 hwnd=%s", hwnd)
            _FOREGROUND_WARN_LAST.clear()
            return True
        time.sleep(0.10 * (attempt + 1))
    _warn_throttled(("failed", int(hwnd or 0)), "无法将《战舰世界》切换到前台")
    return False


def find_game_window():
    """Return visible game-process windows as ``(hwnd, title, rect)`` tuples."""
    result = []

    def callback(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return True
        if is_game_process_window(hwnd):
            title = win32gui.GetWindowText(hwnd)
            rect = get_window_rect(hwnd)
            result.append(
                (
                    hwnd,
                    title,
                    (rect["left"], rect["top"], rect["right"], rect["bottom"]),
                )
            )
        return True

    win32gui.EnumWindows(callback, None)
    # A DirectX client can briefly expose more than one visible top-level
    # surface while changing display modes.  The rendering window is the
    # largest one; keep it first so lifecycle binding never selects a small
    # helper/dialog owned by the same verified process.
    result.sort(
        key=lambda item: max(0, item[2][2] - item[2][0])
        * max(0, item[2][3] - item[2][1]),
        reverse=True,
    )
    return result


def get_window_rect(hwnd):
    """Return DPI-aware physical window coordinates."""
    rect = ctypes.wintypes.RECT()
    if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise ctypes.WinError()
    return {
        "left": rect.left,
        "top": rect.top,
        "right": rect.right,
        "bottom": rect.bottom,
        "width": rect.right - rect.left,
        "height": rect.bottom - rect.top,
    }


def get_client_rect(hwnd):
    """Return the physical screen rectangle of the game client area."""
    if not hwnd:
        raise ValueError("缺少游戏窗口句柄")
    left, top, right, bottom = win32gui.GetClientRect(int(hwnd))
    origin_x, origin_y = win32gui.ClientToScreen(int(hwnd), (left, top))
    width, height = int(right - left), int(bottom - top)
    if width <= 0 or height <= 0:
        raise RuntimeError("游戏客户区大小无效")
    return {
        "left": int(origin_x),
        "top": int(origin_y),
        "right": int(origin_x + width),
        "bottom": int(origin_y + height),
        "width": width,
        "height": height,
    }


def _restore_cursor(user32, original, hwnd):
    """Put the cursor back unless that position is outside the game window.

    In windowed mode the user's cursor often rests on another application.
    Restoring it there moves the pointer out of the game after every click and
    makes the game see a hover/capture change; leaving it on the click keeps
    the pointer inside the client area.
    """
    if hwnd:
        try:
            rect = get_client_rect(hwnd)
            inside = (
                rect["left"] <= original.x < rect["right"]
                and rect["top"] <= original.y < rect["bottom"]
            )
        except Exception:
            inside = True
        if not inside:
            return
    _set_physical_cursor_pos(user32, original.x, original.y)


def physical_click(
    screen_x, screen_y, extra_delay=0.0, *, hwnd=None, button="left", should_abort=None
):
    """Click a physical coordinate and restore the original cursor.

    ``button`` is explicit so the port workflow can open the selected ship's
    context menu without introducing a second cursor-positioning path.
    """
    if _interaction_paused() or (should_abort is not None and should_abort()):
        return False
    if hwnd and not ensure_game_window_foreground(hwnd):
        return False
    user32 = ctypes.windll.user32
    original = ctypes.wintypes.POINT()
    if not _get_physical_cursor_pos(user32, original):
        return False

    clicked = False
    try:
        # Captured frames and OCR boxes are physical client pixels. Legacy
        # absolute mouse_event movement is DPI-virtualized when Codex/the web
        # launcher runs at a different scale than the game, which caused the
        # 2K claim target (998, 976) to land around (1275, 756). Windows'
        # physical cursor API accepts the same unvirtualized pixels as the
        # capture pipeline, so use it as the primary path.
        if not _set_physical_cursor_pos(user32, screen_x, screen_y):
            return False
        time.sleep(0.15 + max(0.0, extra_delay))
        moved = ctypes.wintypes.POINT()
        if not _get_physical_cursor_pos(user32, moved):
            return False
        if abs(moved.x - screen_x) > 3 or abs(moved.y - screen_y) > 3:
            logger.info(
                "物理鼠标首次定位有偏差: target=(%s,%s) actual=(%s,%s)；重试",
                screen_x,
                screen_y,
                moved.x,
                moved.y,
            )
            positioned = False
            for _ in range(2):
                if not _set_physical_cursor_pos(user32, screen_x, screen_y):
                    continue
                time.sleep(0.04)
                if not _get_physical_cursor_pos(user32, moved):
                    continue
                if (
                    abs(moved.x - screen_x) <= 3
                    and abs(moved.y - screen_y) <= 3
                ):
                    positioned = True
                    break
            if not positioned:
                logger.warning(
                    "无法将鼠标定位到物理坐标: target=(%s,%s) actual=(%s,%s)",
                    screen_x,
                    screen_y,
                    moved.x,
                    moved.y,
                )
                return False
        if button not in {"left", "right"}:
            raise ValueError(f"unsupported mouse button: {button}")
        down_flag = (
            win32con.MOUSEEVENTF_LEFTDOWN
            if button == "left"
            else win32con.MOUSEEVENTF_RIGHTDOWN
        )
        up_flag = (
            win32con.MOUSEEVENTF_LEFTUP
            if button == "left"
            else win32con.MOUSEEVENTF_RIGHTUP
        )
        if _interaction_paused() or (should_abort is not None and should_abort()):
            logger.info("[USER] 鼠标移动后检测到暂停，取消本次点击")
            return False
        if hwnd and not _foreground_matches(hwnd):
            # The game lost the foreground between positioning and the click
            # (another app raised itself, or the window moved). Clicking now
            # would hit whatever is over those coordinates and switch away.
            logger.warning("点击前游戏已失去前台，取消本次点击")
            return False
        user32.mouse_event(down_flag, 0, 0, 0, 0)
        time.sleep(0.05)
        user32.mouse_event(up_flag, 0, 0, 0, 0)
        time.sleep(0.1)
        clicked = True
        logger.info("[操作] 物理点击 %s (%s,%s) hwnd=%s", button, screen_x, screen_y, hwnd)
        return True
    finally:
        _restore_cursor(user32, original, hwnd)
        if clicked:
            # Cursor restoration is the final synthetic mouse event.  Drain
            # keyboard transitions only after it, so the restored-position
            # LASTINPUTINFO tick cannot inherit an older W/Q/E/M edge.
            _acknowledge_automation_input()


def window_message_click(
    hwnd, screen_x, screen_y, extra_delay=0.0, *, button="left"
):
    """Deliver a verified click to a specific game window without moving the cursor.

    Some multi-monitor/remote desktops block global cursor warps from the
    worker process.  In that situation a global down event is unsafe because
    it could land on a different monitor.  The port UI still receives normal
    client mouse messages, so use this narrowly-scoped fallback only after
    screenshot recognition identified the target control.
    """
    if _interaction_paused():
        return False
    if not hwnd or not ensure_game_window_foreground(hwnd):
        return False
    try:
        client_x, client_y = win32gui.ScreenToClient(
            int(hwnd), (int(screen_x), int(screen_y))
        )
        left, top, right, bottom = win32gui.GetClientRect(int(hwnd))
        if not (left <= client_x < right and top <= client_y < bottom):
            logger.warning(
                "窗口消息点击坐标不在客户区: hwnd=%s screen=(%s,%s) client=(%s,%s)",
                hwnd,
                screen_x,
                screen_y,
                client_x,
                client_y,
            )
            return False
        lparam = (int(client_y) & 0xFFFF) << 16 | (int(client_x) & 0xFFFF)
        win32gui.PostMessage(hwnd, win32con.WM_MOUSEMOVE, 0, lparam)
        if button not in {"left", "right"}:
            raise ValueError(f"unsupported mouse button: {button}")
        down_message = (
            win32con.WM_LBUTTONDOWN
            if button == "left"
            else win32con.WM_RBUTTONDOWN
        )
        up_message = (
            win32con.WM_LBUTTONUP
            if button == "left"
            else win32con.WM_RBUTTONUP
        )
        button_mask = win32con.MK_LBUTTON if button == "left" else win32con.MK_RBUTTON
        if _interaction_paused():
            logger.info("[USER] 窗口消息派发前检测到暂停，取消本次点击")
            return False
        win32gui.PostMessage(hwnd, down_message, button_mask, lparam)
        time.sleep(0.05 + max(0.0, extra_delay))
        win32gui.PostMessage(hwnd, up_message, 0, lparam)
        _acknowledge_automation_input()
        logger.info(
            "已通过窗口消息派发点击: hwnd=%s client=(%s,%s)",
            hwnd,
            client_x,
            client_y,
        )
        return True
    except Exception as error:
        logger.warning("窗口消息点击派发失败: %s", error)
        return False


def physical_scroll(screen_x, screen_y, notches, *, hwnd=None):
    """Scroll at a physical coordinate and restore the user's cursor."""
    if _interaction_paused():
        return False
    if hwnd and not ensure_game_window_foreground(hwnd):
        return False
    user32 = ctypes.windll.user32
    original = ctypes.wintypes.POINT()
    if not _get_physical_cursor_pos(user32, original):
        return False
    scrolled = False
    try:
        if not _set_physical_cursor_pos(user32, screen_x, screen_y):
            return False
        time.sleep(0.10)
        moved = ctypes.wintypes.POINT()
        if not _get_physical_cursor_pos(user32, moved):
            return False
        if abs(moved.x - screen_x) > 3 or abs(moved.y - screen_y) > 3:
            logger.warning(
                "无法将滚轮定位到物理坐标: target=(%s,%s) actual=(%s,%s)",
                screen_x,
                screen_y,
                moved.x,
                moved.y,
            )
            return False
        if _interaction_paused():
            logger.info("[USER] 滚轮派发前检测到暂停，取消本次滚动")
            return False
        user32.mouse_event(
            win32con.MOUSEEVENTF_WHEEL,
            0,
            0,
            int(notches) * 120,
            0,
        )
        time.sleep(0.35)
        scrolled = True
        return True
    finally:
        _restore_cursor(user32, original, hwnd)
        if scrolled:
            _acknowledge_automation_input()


def park_port_cursor(hwnd):
    """Leave the cursor over open port water before reading ship cards."""
    if _interaction_paused() or not ensure_game_window_foreground(hwnd):
        return False
    rect = get_client_rect(hwnd)
    moved = _set_physical_cursor_pos(ctypes.windll.user32,
        rect["left"] + int(rect["width"] * .5),
        rect["top"] + int(rect["height"] * .45))
    if moved:
        _acknowledge_automation_input()
        time.sleep(.4)
    return moved


def center_game_cursor(hwnd):
    """Park the cursor over the middle of the client area.

    A cursor resting on a map edge keeps a tooltip or zoom control hovering
    over the tactical map and can hide the grid this code needs to measure.
    """
    if _interaction_paused() or not ensure_game_window_foreground(hwnd):
        return False
    rect = get_client_rect(hwnd)
    moved = _set_physical_cursor_pos(ctypes.windll.user32,
        rect["left"] + rect["width"] // 2,
        rect["top"] + rect["height"] // 2)
    if moved:
        _acknowledge_automation_input()
    return moved


def click_center(hwnd):
    rect = get_client_rect(hwnd)
    return physical_click(
        rect["left"] + rect["width"] // 2,
        rect["top"] + rect["height"] // 2,
        hwnd=hwnd,
    )
