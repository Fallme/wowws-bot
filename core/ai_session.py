"""AI takeover bridge for the battle bot.

Runs a loopback-only HTTP tool server inside the bot process. When AI
operation is armed, the deterministic driving rules are skipped and only
queued AI commands touch the input controller. Observation is independent
and keeps the latest analysis/screenshot available to tool clients.
"""
from __future__ import annotations

import json
import logging
import math
import os
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

SESSION_PATH = Path(__file__).resolve().parent.parent / "data" / "ai_session.json"
TOOL_SCHEMA = [
    {"name": "observe_state", "description": "Current battle state: phase, HP, speed, heading, ship and enemy minimap positions, contacts, distances, AI mode and lease.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "screenshot", "description": "Latest game frame as JPEG. view=full or minimap.",
     "inputSchema": {"type": "object", "properties": {
         "view": {"type": "string", "enum": ["full", "minimap"]},
         "max_width": {"type": "integer", "minimum": 320, "maximum": 2560}}}},
    {"name": "drive", "description": "Set engine telegraph (0..1) and rudder (-1..1, +right) for hold_ms; renewed every tick until expiry.",
     "inputSchema": {"type": "object", "required": ["throttle", "rudder"], "properties": {
         "throttle": {"type": "number", "minimum": 0, "maximum": 1},
         "rudder": {"type": "number", "minimum": -1, "maximum": 1},
         "hold_ms": {"type": "integer", "minimum": 100, "maximum": 3000}}}},
    {"name": "aim_relative", "description": "Move the camera by a bounded relative mouse step.",
     "inputSchema": {"type": "object", "required": ["dx", "dy"], "properties": {
         "dx": {"type": "integer", "minimum": -800, "maximum": 800},
         "dy": {"type": "integer", "minimum": -800, "maximum": 800}}}},
    {"name": "select_weapon", "description": "Select main battery or torpedoes.",
     "inputSchema": {"type": "object", "required": ["weapon"], "properties": {
         "weapon": {"type": "string", "enum": ["main", "torpedo"]}}}},
    {"name": "fire", "description": "Fire the current main battery.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "fire_torpedo", "description": "Launch torpedoes at the current aim.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "lock", "description": "Press X to lock the target under the reticle.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "consumable", "description": "Use a consumable slot.",
     "inputSchema": {"type": "object", "required": ["slot"], "properties": {
         "slot": {"type": "string", "enum": ["r", "t", "u", "y"]}}}},
    {"name": "stop", "description": "Stop the ship and disarm AI operation.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "heartbeat", "description": "Renew the AI control lease.", "inputSchema": {"type": "object", "properties": {}}},
]
TOOL_NAMES = {tool["name"] for tool in TOOL_SCHEMA}
STATE_TOOLS = {"observe_state", "screenshot", "heartbeat"}
logger = logging.getLogger("ai")


def _clamp(value, low, high):
    return max(low, min(high, value))


def _number(args, key, default=None):
    value = args.get(key, default)
    if value is None:
        raise ValueError(f"missing {key}")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"invalid {key}")
    return float(value)


@dataclass
class AICommand:
    name: str
    args: dict
    at: float


@dataclass
class AISession:
    bot: object
    token: str = ""
    port: int = 8898
    lease_seconds: float = 6.0
    disarm_seconds: float = 30.0
    _lock: threading.RLock = field(default_factory=threading.RLock)
    _observe: bool = False
    _operate: bool = False
    _queue: deque = field(default_factory=lambda: deque(maxlen=64))
    _state: dict = field(default_factory=dict)
    _frame: np.ndarray | None = None
    _frame_seq: int = 0
    _last_heartbeat: float = 0.0
    _client: str = ""
    _last_tool: str = ""
    _fault: str = ""
    _drive_throttle: float = 0.0
    _drive_rudder: float = 0.0
    _drive_until: float = 0.0
    _has_drive: bool = False
    _rate_times: deque = field(default_factory=lambda: deque(maxlen=16))
    _server: ThreadingHTTPServer | None = None
    _thread: threading.Thread | None = None
    _closed: bool = False

    # -------------------------------------------------------------- modes
    @property
    def observe(self) -> bool:
        with self._lock:
            return self._observe

    @property
    def operate(self) -> bool:
        with self._lock:
            return self._operate

    def set_modes(self, observe=None, operate=None) -> dict:
        with self._lock:
            if observe is not None:
                self._observe = bool(observe)
            if operate is not None:
                self._operate = bool(operate)
                if self._operate:
                    self._observe = True
                    self._last_heartbeat = time.monotonic()
            if not self._operate:
                self._release_inputs_locked()
            if not self._observe:
                self._state = {}
                self._frame = None
            return self.status()

    def status(self) -> dict:
        now = time.monotonic()
        with self._lock:
            return {
                "observe": self._observe,
                "operate": self._operate,
                "client": self._client,
                "heartbeat_age": round(now - self._last_heartbeat, 2) if self._last_heartbeat else None,
                "last_tool": self._last_tool,
                "fault": self._fault,
                "frame_seq": self._frame_seq,
            }

    def heartbeat(self, client: str = "") -> dict:
        with self._lock:
            self._last_heartbeat = time.monotonic()
            if client:
                self._client = str(client)[:64]
            if self._fault == "AI 心跳超时":
                self._fault = ""
        return self.status()

    # ------------------------------------------------------------- observe
    def publish(self, analysis, now: float | None = None) -> None:
        stamp = time.monotonic() if now is None else now
        state = self._state_from_analysis(analysis, stamp)
        with self._lock:
            self._state = state
            image = getattr(analysis, "image", None)
            if image is not None:
                self._frame = image
                self._frame_seq += 1

    def _state_from_analysis(self, analysis, now: float) -> dict:
        def pair(value):
            try:
                if value is None:
                    return None
                return [round(float(value[0]), 4), round(float(value[1]), 4)]
            except (TypeError, IndexError, ValueError):
                return None

        bot = self.bot
        return {
            "tick": getattr(bot, "tick", None),
            "ts": round(time.time(), 3),
            "in_battle": bool(getattr(analysis, "in_battle", False)),
            "ended": bool(getattr(analysis, "ended", False)),
            "health": getattr(analysis, "health", None),
            "health_recognized": bool(getattr(analysis, "health_recognized", False)),
            "speed_knots": getattr(analysis, "speed_knots", None),
            "ship": pair(getattr(analysis, "minimap_player_normalized", None)),
            "heading": pair(getattr(analysis, "minimap_heading", None)),
            "enemies": [pair(point) for point in (getattr(analysis, "enemies", None) or [])],
            "minimap_contacts": list(getattr(analysis, "minimap_contacts", None) or [])[:40],
            "nearest_enemy": pair(getattr(analysis, "nearest_enemy_normalized", None)),
            "minimap_distance_km": getattr(analysis, "minimap_distance_km", None),
            "target_distance_km": getattr(analysis, "target_distance_km", None),
            "target_viewport_point": pair(getattr(analysis, "target_viewport_point", None)),
            "reload_ready": bool(getattr(analysis, "reload_ready", False)),
            "island_distance": getattr(analysis, "island_distance", None),
            "island_avoidance_rudder": getattr(analysis, "island_avoidance_rudder", None),
            "torpedoes_incoming": bool(getattr(analysis, "torpedoes_incoming", False)),
            "capture_point_distance_km": getattr(analysis, "capture_point_distance_km", None),
            "inside_capture_point": bool(getattr(analysis, "inside_capture_point", False)),
            "movement_mode": getattr(bot, "_last_movement_mode", None),
            "movement_reason": getattr(bot, "last_movement_reason", ""),
            "ai": self.status(),
        }

    def state(self) -> dict:
        with self._lock:
            state = dict(self._state)
            state["ai"] = self.status()
            return state

    def screenshot(self, view: str = "full", max_width: int = 1600) -> bytes | None:
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
        if frame is None:
            return None
        if view == "minimap" and hasattr(self.bot, "vision"):
            try:
                crop = self.bot.vision.find_minimap(frame)
                if crop is not None and getattr(crop, "size", 0):
                    frame = crop
            except Exception:
                pass
        width = int(_clamp(int(max_width or 1600), 320, 2560))
        height, current = frame.shape[:2]
        if current > width:
            frame = cv2.resize(frame, (width, max(1, round(height * width / current))),
                               interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return encoded.tobytes() if ok else None

    # -------------------------------------------------------------- command
    def submit(self, name: str, args: dict | None = None) -> dict:
        args = dict(args or {})
        if name not in TOOL_NAMES:
            raise ValueError("unknown tool")
        normalized = self._validate(name, args)
        now = time.monotonic()
        with self._lock:
            if name in {"heartbeat"}:
                self._last_heartbeat = now
                self._last_tool = name
                return {"ok": True, "ai": self.status()}
            self._last_tool = name
            if name in STATE_TOOLS:
                return {"ok": True}
            if not self._operate or not self._observe:
                return {"ok": False, "code": "not_armed", "error": "AI operation is not armed"}
            if now - self._last_heartbeat > self.lease_seconds:
                return {"ok": False, "code": "lease_expired", "error": "AI heartbeat expired"}
            self._rate_times.append(now)
            recent = [stamp for stamp in self._rate_times if now - stamp <= 1.0]
            if len(recent) > 20:
                return {"ok": False, "code": "rate_limited", "error": "too many commands"}
            self._queue.append(AICommand(name, normalized, now))
        return {"ok": True, "queued": len(self._queue)}

    def _validate(self, name, args):
        if name in {"observe_state", "screenshot", "heartbeat", "fire", "fire_torpedo", "lock", "stop"}:
            if name == "screenshot":
                view = str(args.get("view", "full"))
                if view not in {"full", "minimap"}:
                    raise ValueError("invalid view")
                width = args.get("max_width", 1600)
                if isinstance(width, bool) or not isinstance(width, int):
                    raise ValueError("invalid max_width")
                return {"view": view, "max_width": int(_clamp(width, 320, 2560))}
            return {}
        if name == "drive":
            throttle = _clamp(_number(args, "throttle"), 0.0, 1.0)
            rudder = _clamp(_number(args, "rudder"), -1.0, 1.0)
            hold = args.get("hold_ms", 1000)
            if isinstance(hold, bool) or not isinstance(hold, (int, float)) or not math.isfinite(float(hold)):
                raise ValueError("invalid hold_ms")
            return {"throttle": throttle, "rudder": rudder,
                    "hold_ms": int(_clamp(float(hold), 100, 3000))}
        if name == "aim_relative":
            return {"dx": int(_clamp(_number(args, "dx"), -800, 800)),
                    "dy": int(_clamp(_number(args, "dy"), -800, 800))}
        if name == "select_weapon":
            weapon = str(args.get("weapon", ""))
            if weapon not in {"main", "torpedo"}:
                raise ValueError("invalid weapon")
            return {"weapon": weapon}
        if name == "consumable":
            slot = str(args.get("slot", "")).lower()
            if slot not in {"r", "t", "u", "y"}:
                raise ValueError("invalid slot")
            return {"slot": slot}
        raise ValueError("unknown tool")

    def tick(self, analysis, now: float) -> bool:
        """Return True when the AI owns this control tick."""
        if not self.observe:
            return False
        self.publish(analysis, now)
        if not self.operate:
            return False
        if self._manual_pause():
            self.release(clear_queue=True)
            return False
        age = now - self._last_heartbeat if self._last_heartbeat else float("inf")
        if age > self.disarm_seconds:
            with self._lock:
                self._operate = False
                self._fault = "AI 心跳超时，已停机"
                self._release_inputs_locked()
            logger.warning(
                "[AI] AI 操作员心跳超时，已停机并交回确定性驾驶")
            return False
        if age > self.lease_seconds:
            with self._lock:
                self._fault = "AI 心跳超时"
            # Hold the telegraph, centre the rudder, execute nothing.
            self._apply_drive(self._drive_throttle, 0.0)
            return True
        with self._lock:
            self._fault = ""
            commands = list(self._queue)
            self._queue.clear()
        for command in commands[:16]:
            try:
                self._apply(command, now)
                logger.info("AI 工具 %s", command.name)
            except Exception:
                logger.warning("AI 工具执行失败: %s", command.name, exc_info=True)
        if self._has_drive:
            if now < self._drive_until:
                self._apply_drive(self._drive_throttle, self._drive_rudder)
            else:
                self._apply_drive(self._drive_throttle, 0.0)
        return True

    def _apply(self, command: AICommand, now: float) -> None:
        name, args = command.name, command.args
        gamepad = self.bot.gamepad
        if name == "drive":
            self._drive_throttle = args["throttle"]
            self._drive_rudder = args["rudder"]
            self._drive_until = now + args["hold_ms"] / 1000.0
            self._has_drive = True
        elif name == "aim_relative":
            gamepad.aim_relative(args["dx"], args["dy"])
        elif name == "select_weapon":
            (gamepad.torpedo if args["weapon"] == "torpedo" else gamepad.main_gun)()
        elif name == "fire":
            gamepad.fire()
        elif name == "fire_torpedo":
            gamepad.fire_torpedo()
        elif name == "lock":
            gamepad.lock()
        elif name == "consumable":
            slot = args["slot"]
            if slot == "r":
                gamepad.damage_control()
            elif slot == "t":
                gamepad.heal()
            else:
                gamepad.use_other_consumables()
        elif name == "stop":
            self.release(clear_queue=True)
            gamepad.stop()

    def _apply_drive(self, throttle: float, rudder: float) -> None:
        try:
            self.bot.gamepad.set_movement(float(throttle), float(rudder))
        except Exception:
            pass

    def _manual_pause(self) -> bool:
        intervention = getattr(self.bot, "intervention", None)
        check = getattr(intervention, "command_generation_paused", None)
        if callable(check):
            try:
                return bool(check(controller=getattr(self.bot, "gamepad", None)))
            except TypeError:
                return bool(check())
            except Exception:
                return False
        return False

    def release(self, clear_queue: bool = True) -> None:
        with self._lock:
            self._operate = False
            self._fault = ""
            if clear_queue:
                self._queue.clear()
            self._release_inputs_locked()

    def _release_inputs_locked(self) -> None:
        self._drive_rudder = 0.0
        self._drive_until = 0.0
        gamepad = getattr(self.bot, "gamepad", None)
        release = getattr(gamepad, "pause_automation", None) if gamepad else None
        if callable(release):
            try:
                release()
            except Exception:
                pass

    # --------------------------------------------------------------- server
    def start(self) -> None:
        if self._server is not None or self._closed:
            return
        server = AIBridgeServer(("127.0.0.1", self.port), self)
        self.port = server.server_address[1]
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever,
                                        name="ai-bridge", daemon=True)
        self._thread.start()
        try:
            SESSION_PATH.parent.mkdir(parents=True, exist_ok=True)
            SESSION_PATH.write_text(json.dumps({
                "port": self.port, "token": self.token, "pid": os.getpid(),
                "started": time.time(),
            }), encoding="utf-8")
        except OSError:
            pass

    def stop(self) -> None:
        self._closed = True
        server, self._server = self._server, None
        if server is not None:
            try:
                server.shutdown()
                server.server_close()
            except Exception:
                pass
        try:
            SESSION_PATH.unlink(missing_ok=True)
        except OSError:
            pass


class AIBridgeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, session: AISession):
        super().__init__(address, AIBridgeHandler)
        self.session = session


class AIBridgeHandler(BaseHTTPRequestHandler):
    server_version = "WoWsAIBridge/1.0"

    def log_message(self, fmt, *args):
        pass

    def _authorized(self) -> bool:
        session = self.server.session
        token = self.headers.get("X-AI-Token", "")
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        return bool(session.token) and secrets.compare_digest(str(token), str(session.token))

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        length = min(int(self.headers.get("Content-Length") or 0), 16384)
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw or b"{}")
        if not isinstance(data, dict):
            raise ValueError("payload must be an object")
        return data

    def do_GET(self):
        path = urlparse(self.path).path.rstrip("/")
        if path == "/health":
            self._json(200, {"ok": True})
            return
        if not self._authorized():
            self._json(401, {"ok": False, "error": "unauthorized"})
            return
        session = self.server.session
        if path == "/state":
            self._json(200, session.state())
            return
        if path == "/tools":
            self._json(200, {"tools": TOOL_SCHEMA})
            return
        if path == "/screenshot":
            query = parse_qs(urlparse(self.path).query)
            view = (query.get("view", ["full"])[0] or "full")
            try:
                width = int(query.get("max_width", ["1600"])[0])
            except ValueError:
                width = 1600
            image = session.screenshot(view, width)
            if image is None:
                self._json(409, {"ok": False, "error": "no_frame"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(image)))
            self.end_headers()
            self.wfile.write(image)
            return
        self._json(404, {"ok": False, "error": "not_found"})

    def do_POST(self):
        path = urlparse(self.path).path.rstrip("/")
        if not self._authorized():
            self._json(401, {"ok": False, "error": "unauthorized"})
            return
        try:
            payload = self._body()
        except (ValueError, json.JSONDecodeError) as error:
            self._json(400, {"ok": False, "error": str(error)})
            return
        session = self.server.session
        try:
            if path == "/mode":
                observe = payload.get("observe")
                operate = payload.get("operate")
                if observe is None and operate is None:
                    self._json(400, {"ok": False, "error": "observe or operate required"})
                    return
                result = session.set_modes(
                    None if observe is None else bool(observe),
                    None if operate is None else bool(operate),
                )
                self._json(200, {"ok": True, "ai": result})
                return
            if path == "/heartbeat":
                self._json(200, {"ok": True, "ai": session.heartbeat(str(payload.get("client_id", "")))})
                return
            if path == "/log":
                text = str(payload.get("text") or "").strip()[:300]
                if text:
                    logger.info("[AI] %s", text)
                self._json(200, {"ok": True})
                return
            if path.startswith("/tools/"):
                name = path[len("/tools/"):]
                result = session.submit(name, payload)
                self._json(200 if result.get("ok") else 409, result)
                return
            self._json(404, {"ok": False, "error": "not_found"})
        except ValueError as error:
            self._json(400, {"ok": False, "error": str(error)})


def create_session(bot, *, port: int | None = None) -> AISession | None:
    if os.environ.get("WOWS_AI_ENABLE", "0").strip() != "1":
        return None
    try:
        chosen = int(port if port is not None else os.environ.get("WOWS_AI_PORT", "8898"))
    except ValueError:
        chosen = 8898
    token = os.environ.get("WOWS_AI_TOKEN") or secrets.token_hex(16)
    session = AISession(bot, token=token, port=chosen)
    try:
        session.start()
    except OSError:
        return None
    observe = os.environ.get("WOWS_AI_OBSERVE", "0").strip() == "1"
    operate = os.environ.get("WOWS_AI_OPERATE", "0").strip() == "1"
    if observe or operate:
        session.set_modes(observe=observe or operate, operate=operate)
    import atexit
    atexit.register(session.stop)
    return session
