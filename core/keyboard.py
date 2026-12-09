"""Low-level keyboard and mouse control for the game.

World of Warships uses a latched engine telegraph: W/S change a discrete
speed notch while A/D are continuous rudder controls.  Treating the left
stick as two absolute axes therefore does not work unless the game has an
explicit controller mapping.  This controller models the native keyboard
semantics and only emits input when a requested state changes.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
from collections import deque
from dataclasses import dataclass
import logging
import threading
import time


KEYEVENTF_KEYUP = 0x0002
INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004

VK = {
    "a": 0x41,
    "d": 0x44,
    "e": 0x45,
    "m": 0x4D,
    "q": 0x51,
    "s": 0x53,
    "w": 0x57,
    "x": 0x58,
    "3": 0x33,
    "2": 0x32,
    "4": 0x34,
    "t": 0x54,
    "r": 0x52,
    "u": 0x55,
    "y": 0x59,
    "esc": 0x1B,
    "enter": 0x0D,
    "space": 0x20,
}

logger = logging.getLogger("input")

ULONG_PTR = ctypes.wintypes.WPARAM


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = (
        ("dx", ctypes.wintypes.LONG),
        ("dy", ctypes.wintypes.LONG),
        ("mouseData", ctypes.wintypes.DWORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    )


class _INPUTUNION(ctypes.Union):
    _fields_ = (("mi", _MOUSEINPUT),)


class _INPUT(ctypes.Structure):
    _anonymous_ = ("union",)
    _fields_ = (("type", ctypes.wintypes.DWORD), ("union", _INPUTUNION))


class SendInputBackend:
    """Inject the virtual-key events accepted by this game installation.

    Live testing showed that scan-code ``SendInput`` calls are acknowledged by
    Windows but ignored by the game. ``keybd_event`` virtual-key input changes
    the engine telegraph immediately, so keyboard events deliberately use that
    path. Mouse clicks still use the atomic ``SendInput`` structure below.
    """

    def __init__(self, tap_seconds: float = 0.035):
        self.tap_seconds = max(0.015, float(tap_seconds))
        self.user32 = ctypes.windll.user32
        self.kernel32 = ctypes.windll.kernel32
        self.last_injected_tick_ms: int | None = None
        self.injection_generation = 0
        # Keep every keyboard edge in the current command, not just the final
        # one.  A full-speed resynchronization spans several hundred
        # milliseconds; LASTINPUTINFO may expose any one of those edges while
        # the observer is draining the completed batch.
        self.recent_injected_key_ticks_ms = deque(maxlen=64)

    def _mark_injected(self, *, keyboard: bool = False):
        tick = int(self.kernel32.GetTickCount())
        self.last_injected_tick_ms = tick
        self.injection_generation += 1
        if keyboard:
            self.recent_injected_key_ticks_ms.append(tick)

    def _send_key(self, key: str, *, key_up: bool):
        virtual_key = VK[key]
        flags = KEYEVENTF_KEYUP if key_up else 0
        scan_code = self.user32.MapVirtualKeyW(virtual_key, 0)
        self.user32.keybd_event(virtual_key, scan_code, flags, 0)
        self._mark_injected(keyboard=True)

    def key_down(self, key: str):
        self._send_key(key, key_up=False)

    def key_up(self, key: str):
        self._send_key(key, key_up=True)

    def tap(self, key: str):
        started = time.perf_counter()
        self.key_down(key)
        try:
            time.sleep(self.tap_seconds)
        finally:
            self.key_up(key)
            logger.debug("按键 %s   %.0fms", key, (time.perf_counter() - started) * 1000)

    def left_click(self):
        down = _INPUT(type=INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, 0))
        up = _INPUT(type=INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0))
        events = (_INPUT * 2)(down, up)
        sent = self.user32.SendInput(2, events, ctypes.sizeof(_INPUT))
        if sent != 2:
            raise ctypes.WinError()
        self._mark_injected()

    def move_relative(self, dx, dy):
        """Move the game's aim by a relative mouse event without cursor warps."""
        event = _INPUT(
            type=INPUT_MOUSE,
            mi=_MOUSEINPUT(int(dx), int(dy), 0, MOUSEEVENTF_MOVE, 0, 0),
        )
        events = (_INPUT * 1)(event)
        sent = self.user32.SendInput(1, events, ctypes.sizeof(_INPUT))
        if sent != 1:
            raise ctypes.WinError()
        self._mark_injected()
        return True


@dataclass(frozen=True)
class KeyboardDispatch:
    action: str
    dispatched_at: float
    throttle: float = 0.0
    rudder: float = 0.0
    throttle_notch: int = 0
    rudder_notch: int = 0


class KeyboardController:
    """Native W/S engine telegraph and expiring A/D steering orders."""

    backend_name = "windows_native_keyboard"
    held_rudder = True
    MAX_NOTCH = 4
    FULL_ASTERN = -1  # FULL astern, STOP, 1/4, 1/2, 3/4, FULL ahead.
    MAX_RUDDER_NOTCH = 2

    def __init__(self, backend=None, *, focus_guard=None, rudder_lease_seconds=2.0):
        self.device = backend or SendInputBackend()
        # Native key injection is global in Windows.  The caller supplies a
        # guard bound to the verified game HWND so no W/A/D/R/T/M input can be
        # delivered to a browser or another monitor's active application.
        self._focus_guard = focus_guard
        self._throttle_notch = 0
        # The telegraph cache is only trusted once this controller has driven
        # it to a known state (initial saturation, full reassert, stop, or
        # reverse).  Before that, game autopilot / manual changes may have
        # moved the native telegraph anywhere.
        self._throttle_known = False
        self._rudder_notch = 0
        self._rudder_lock = threading.RLock()
        self._rudder_key = None
        self._rudder_changed_at = time.monotonic()
        self._rudder_deadline = 0.0
        self._rudder_lease_seconds = max(0.25, float(rudder_lease_seconds))
        self._rudder_timer = None
        self._rudder_generation = 0
        self.last_dispatch: KeyboardDispatch | None = None
        self.dispatch_count = 0
        self._automation_observer = None
        self._last_observed_injected_tick_ms: int | None = None
        self._last_observed_injection_generation: int | None = None

    @staticmethod
    def _clamp(value: float) -> float:
        return max(-1.0, min(float(value), 1.0))

    @classmethod
    def _notch_for(cls, throttle: float) -> int:
        value = cls._clamp(throttle)
        if abs(value) < 0.10:
            return 0
        # Battle automation is forward-only.  A visual navigation fault must
        # never be able to request reverse telegraph through this controller.
        if value < 0:
            return 0
        magnitude = max(1, min(cls.MAX_NOTCH, round(abs(value) * cls.MAX_NOTCH)))
        return magnitude

    def _record(self, action: str, throttle: float, rudder: float):
        self.dispatch_count += 1
        self.last_dispatch = KeyboardDispatch(
            action=action,
            dispatched_at=time.time(),
            throttle=throttle,
            rudder=rudder,
            throttle_notch=self._throttle_notch,
            rudder_notch=self._rudder_notch,
        )
        injected_tick = self.last_injected_tick_ms
        injection_generation = getattr(self.device, "injection_generation", None)
        has_new_injection = (
            injection_generation is not None
            and injection_generation != self._last_observed_injection_generation
        ) or (
            injection_generation is None
            and injected_tick is not None
            and injected_tick != self._last_observed_injected_tick_ms
        )
        if injected_tick is not None and has_new_injection:
            self._last_observed_injected_tick_ms = injected_tick
            self._last_observed_injection_generation = injection_generation
            observer = self._automation_observer
            if observer is not None:
                try:
                    observer(self)
                except Exception:
                    # The input has already been dispatched. Telemetry cleanup
                    # must never turn that accepted command into a retry/fault.
                    logger.exception("自动输入监听回执失败；保留已派发的游戏指令")

    def set_automation_observer(self, observer=None):
        """Observe completed native input so it cannot become user activity."""
        self._automation_observer = observer

    def _ensure_target_focus(self):
        if self._focus_guard is not None and not self._focus_guard():
            raise RuntimeError("游戏窗口不在前台，拒绝发送键盘操作")

    def _set_throttle_notch(self, target: int):
        target = max(0, min(int(target), self.MAX_NOTCH))
        delta = target - self._throttle_notch
        if not delta:
            return
        if target == 0 and self._throttle_notch == self.FULL_ASTERN:
            self._stop_via_astern()
            return
        if self._throttle_known and self._throttle_notch >= 0:
            # Cache is trustworthy: step the telegraph by exactly the delta so
            # a downshift no longer slams FULL ahead first (the visible
            # "W 按满又取消" thrash).
            key = "w" if delta > 0 else "s"
            for _ in range(abs(delta)):
                self.device.tap(key)
            self._throttle_notch = target
            return
        # The native telegraph can be changed by game autopilot or manual
        # takeover while our cache is frozen. Saturation first establishes FULL
        # ahead from every possible state, then bounded S taps select the
        # non-negative target notch.
        for _ in range(self.MAX_NOTCH * 2):
            self.device.tap("w")
        for _ in range(self.MAX_NOTCH - target):
            self.device.tap("s")
        self._throttle_notch = target
        self._throttle_known = True

    def set_throttle(self, throttle: float):
        """Change engine telegraph without touching native autopilot steering."""
        self._ensure_target_focus()
        logger.info("[操作] 调速 %.2f → 挡 %s", throttle, self._notch_for(throttle))
        self._set_throttle_notch(self._notch_for(throttle))
        self._record("throttle", throttle, self._rudder_notch / self.MAX_RUDDER_NOTCH)

    def set_half_from_hud(self, observed):
        """Step directly from the visible gear; native steering remains untouched."""
        return self.set_order_from_hud(observed, 2)

    def set_order_from_hud(self, observed, target):
        if observed not in (-1, 0, 1, 2, 3, 4) or target not in range(5):
            return False
        self._ensure_target_focus()
        for _ in range(abs(target - observed)):
            self._ensure_target_focus()
            self.device.tap("s" if observed > target else "w")
        self._throttle_notch, self._throttle_known = target, True
        self._record("throttle", target / self.MAX_NOTCH, self._rudder_notch / self.MAX_RUDDER_NOTCH)
        return True

    def reverse_escape(self):
        """Explicit bounded-recovery input; ordinary navigation stays forward-only."""
        self._ensure_target_focus()
        if self._throttle_notch != self.FULL_ASTERN:
            logger.info("[操作] 倒车脱困")
            self._resynchronize_rudder()
            for _ in range(self.MAX_NOTCH - self.FULL_ASTERN):
                self.device.tap("s")
            self._throttle_notch = self.FULL_ASTERN
            self._throttle_known = True
        self._record("reverse_escape", -1.0, 0.0)

    def _set_rudder(self, rudder: float):
        value = self._clamp(rudder)
        key = None if abs(value) < 0.10 else ("d" if value > 0 else "a")
        with self._rudder_lock:
            if self._rudder_key != key:
                self._release_steering_locked()
                if key is not None:
                    # Track only successfully injected keys. Never leave A
                    # and D down together, even on an interrupted reversal.
                    self.device.key_down(key)
                    self._rudder_key = key
                    self._rudder_notch = self.MAX_RUDDER_NOTCH * (1 if key == "d" else -1)
                    self._rudder_changed_at = time.monotonic()
            if key is not None:
                self._rudder_deadline = time.monotonic() + self._rudder_lease_seconds
                if self._rudder_timer is None:
                    self._schedule_rudder_expiry(self._rudder_lease_seconds)

    def _schedule_rudder_expiry(self, delay):
        timer = threading.Timer(delay, self._expire_rudder, args=(self._rudder_generation,))
        timer.daemon = True
        self._rudder_timer = timer
        timer.start()

    def _expire_rudder(self, generation):
        with self._rudder_lock:
            if generation != self._rudder_generation or self._rudder_key is None:
                return
            remaining = self._rudder_deadline - time.monotonic()
            if remaining > 0:
                self._schedule_rudder_expiry(remaining)
                return
            self._release_steering_locked()

    def _release_steering_locked(self):
        if self._rudder_key is not None:
            # Release only the automation-owned key. This is deliberately
            # independent of focus: never activate a window to send key-up.
            self.device.key_up(self._rudder_key)
            self._rudder_key = None
            self._rudder_changed_at = time.monotonic()
        self._rudder_notch = 0
        self._rudder_generation += 1
        if self._rudder_timer is not None:
            self._rudder_timer.cancel()
            self._rudder_timer = None

    def release_steering(self):
        """Cancel the leased key immediately, without forward/stop commands."""
        with self._rudder_lock:
            if self._rudder_key is not None:
                self._release_steering_locked()

    def steering_state(self):
        """Return the actual key order and its last successful edge time."""
        with self._rudder_lock:
            return self._rudder_notch / self.MAX_RUDDER_NOTCH, self._rudder_changed_at

    def set_movement(self, throttle: float, rudder: float):
        self._ensure_target_focus()
        throttle = self._clamp(throttle)
        rudder = self._clamp(rudder)
        # Renew/neutralize the helm before a potentially long telegraph update.
        self._set_rudder(rudder)
        previous_notch = self._throttle_notch
        try:
            self._set_throttle_notch(self._notch_for(throttle))
        except Exception:
            self.release_steering()
            raise
        state = (self._notch_for(throttle), int(round(rudder * self.MAX_RUDDER_NOTCH)))
        if state != getattr(self, "_last_logged_helm", None):
            logger.info("[操作] 油门挡 %s→%s 舵 %+d", previous_notch, state[0], state[1])
            self._last_logged_helm = state
        self._record("movement", throttle, self.steering_state()[0])

    def steer_left(self, amount: float = 0.7):
        self.set_movement(self._throttle_notch / self.MAX_NOTCH, -abs(amount))

    def steer_right(self, amount: float = 0.7):
        self.set_movement(self._throttle_notch / self.MAX_NOTCH, abs(amount))

    def straight(self):
        self.set_movement(self._throttle_notch / self.MAX_NOTCH, 0.0)

    def full_speed(self):
        self.set_movement(1.0, 0.0)

    def reassert_full_speed(self):
        """Resend FULL ahead even when the cached telegraph already says FULL.

        The battle HUD can become visible a fraction of a second before it
        starts accepting movement keys. In that case the initial W taps are
        dropped while the controller cache still advances to notch four.
        Reasserting is harmless because the in-game telegraph clamps at FULL.
        """
        self._ensure_target_focus()
        self.device.key_up("s")
        # Saturate FULL ahead even if initial key events were dropped.
        for _ in range(self.MAX_NOTCH * 2):
            self.device.tap("w")
        self._throttle_notch = self.MAX_NOTCH
        self._throttle_known = True
        self._record("full_speed_reassert", 1.0, 0.0)

    def press_space(self):
        """Advance a loading screen; never used once the battle HUD is live."""
        self._ensure_target_focus()
        self.device.tap("space")
        self._record("space", self._throttle_notch / self.MAX_NOTCH,
                     self._rudder_notch / self.MAX_RUDDER_NOTCH)

    def toggle_tactical_map(self):
        self._ensure_target_focus()
        logger.info("[操作] 切换战术地图 M")
        self.device.tap("m")
        self._record(
            "toggle_tactical_map",
            self._throttle_notch / self.MAX_NOTCH,
            self._rudder_notch / self.MAX_RUDDER_NOTCH,
        )

    def resynchronize_forward_controls(self):
        """Cancel external steering and establish FULL-ahead plus neutral rudder."""
        self._ensure_target_focus()
        self._resynchronize_rudder()
        self.reassert_full_speed()

    def _resynchronize_rudder(self):
        with self._rudder_lock:
            self._release_steering_locked()

    def takeover_from_autopilot(self):
        """Backward-compatible alias for deterministic control hand-off."""
        self.resynchronize_forward_controls()

    def fire(self):
        self._ensure_target_focus()
        self.device.left_click()
        self._record("main_fire", self._throttle_notch / self.MAX_NOTCH, 0.0)

    def lock(self):
        self._ensure_target_focus()
        # X is the native target-lock command.  It is deterministic and avoids
        # clicking an unverified screen coordinate.
        self.device.tap("x")
        self._record("target_lock", self._throttle_notch / self.MAX_NOTCH, 0.0)

    def torpedo(self):
        self._ensure_target_focus()
        self.device.tap("3")
        self._record("torpedo", self._throttle_notch / self.MAX_NOTCH, 0.0)

    def main_gun(self):
        """Restore the usual battery after a bounded torpedo inspection."""
        self._ensure_target_focus()
        self.device.tap("2")
        self._record("main_gun_select", self._throttle_notch / self.MAX_NOTCH, 0.0)

    def aim_relative(self, dx, dy):
        """Dispatch one bounded aim step; screenshot feedback confirms alignment."""
        self._ensure_target_focus()
        if self.device.move_relative(dx, dy) is False:
            return False
        self._record("torpedo_aim", self._throttle_notch / self.MAX_NOTCH, 0.0)
        return True

    def fire_torpedo(self):
        """Fire at the current verified aim without moving or restoring the cursor."""
        self._ensure_target_focus()
        if self.device.left_click() is False:
            return False
        self._record("torpedo_launch", self._throttle_notch / self.MAX_NOTCH, 0.0)
        return True

    def smoke(self):
        self._ensure_target_focus()
        self.device.tap("4")
        self._record("smoke", self._throttle_notch / self.MAX_NOTCH, 0.0)

    def escape(self):
        """Open/back out of a game menu inside the already-focused client."""
        self._ensure_target_focus()
        self.device.tap("esc")
        self._record("escape", self._throttle_notch / self.MAX_NOTCH, 0.0)

    def confirm(self):
        """Activate the focused primary action on a positively verified page."""
        self._ensure_target_focus()
        self.device.tap("enter")
        self._record("confirm", self._throttle_notch / self.MAX_NOTCH, 0.0)

    def damage_control(self):
        self._ensure_target_focus()
        self.device.tap("r")
        self._record("damage_control", self._throttle_notch / self.MAX_NOTCH, 0.0)

    def heal(self):
        self._ensure_target_focus()
        self.device.tap("t")
        self._record("repair_party", self._throttle_notch / self.MAX_NOTCH, 0.0)

    def use_consumable_cycle(self):
        """Try every common consumable slot once for ship-agnostic recovery.

        Consumable assignments vary by ship (for example Naples uses T for
        smoke rather than Repair Party).  The health-threshold workflow uses
        this bounded cycle so it does not need to infer each ship's dynamic
        loadout from icons.  The caller owns the cooldown and 20% HP gating.
        """
        self._ensure_target_focus()
        for key in ("r", "t", "u", "y"):
            try:
                self.device.tap(key)
            except (KeyError, OSError, ValueError) as error:
                # One unavailable/unsupported slot must not abort an entire
                # multi-battle run. Continue probing the remaining slots and
                # leave an auditable warning in the live console.
                logger.warning("消耗品按键 %s 派发失败，继续尝试下一槽位: %s", key, error)
        self._record(
            "consumable_cycle",
            self._throttle_notch / self.MAX_NOTCH,
            0.0,
        )

    def use_other_consumables(self):
        """Try non-damage-control consumables without touching the R slot.

        R has its own fire/flood trigger and cooldown.  Keeping T/U/Y in a
        separate bounded cycle prevents ordinary HP loss from wasting damage
        control before a fire or flooding event is actually visible.
        """
        self._ensure_target_focus()
        for key in ("t", "u", "y"):
            try:
                self.device.tap(key)
            except (KeyError, OSError, ValueError) as error:
                logger.warning("其他消耗品按键 %s 派发失败，继续尝试下一槽位: %s", key, error)
        self._record(
            "other_consumables",
            self._throttle_notch / self.MAX_NOTCH,
            0.0,
        )

    @property
    def last_injected_tick_ms(self):
        return getattr(self.device, "last_injected_tick_ms", None)

    @property
    def recent_injected_key_ticks_ms(self):
        return tuple(getattr(self.device, "recent_injected_key_ticks_ms", ()))

    @property
    def held_virtual_keys(self) -> frozenset:
        """Virtual-key codes this controller is holding on purpose.

        A/D steering is a held key, so the user-intervention monitor must not
        count it as the player holding a key (that paused the bot every time
        it steered by itself).
        """
        with self._rudder_lock:
            key = self._rudder_key
        return frozenset((VK[key],)) if key in VK else frozenset()

    def pause_automation(self):
        """Release the held rudder; leave the engine telegraph unchanged."""
        self.release_steering()
        self._record(
            "manual_intervention_pause",
            self._throttle_notch / self.MAX_NOTCH,
            0.0,
        )

    def note_automation_activity(self):
        """Mark focus-management key events as bot-generated input."""
        marker = getattr(self.device, "_mark_injected", None)
        if marker is not None:
            marker()

    def brake_at_shore(self):
        """Synchronize STOP from the astern limit; never accelerate into land."""
        self._ensure_target_focus()
        self.release_steering()
        self._stop_via_astern()
        logger.info("[操作] 贴岸停车")
        self._record("shore_stop", 0., 0.)

    def _stop_via_astern(self):
        for _ in range(self.MAX_NOTCH - self.FULL_ASTERN):
            self.device.tap("s")
        self.device.tap("w")  # On a surface ship STOP is one notch above BACK.
        self._throttle_notch = 0
        self._throttle_known = True

    def stop(self):
        """Deterministically establish STOP and neutral rudder from any state."""
        logger.info("[操作] 停车并回中")
        self.release_steering()
        self._ensure_target_focus()
        self.device.key_up("s")
        for _ in range(self.MAX_NOTCH * 2):
            self.device.tap("w")
        for _ in range(self.MAX_NOTCH):
            self.device.tap("s")
        self._throttle_notch = 0
        self._throttle_known = True
        # Release all movement keys even if an earlier injection was interrupted.
        for key in ("w", "s"):
            self.device.key_up(key)
        self._record("neutral_stop", 0.0, 0.0)
