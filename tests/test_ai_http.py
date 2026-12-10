"""AI bridge HTTP: token gate, state/screenshot and command endpoints."""
import json
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np

import core.ai_session as ai_module
from core.ai_session import AISession
class FakeGamepad:
    def __init__(self):
        self.moves = []
        self.calls = []

    def set_movement(self, throttle, rudder):
        self.moves.append((float(throttle), float(rudder)))

    def pause_automation(self):
        self.calls.append("pause")

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append(name)
            return True
        return record


def start_session(monkeypatch, tmp_path):
    monkeypatch.setattr(ai_module, "SESSION_PATH", tmp_path / "ai_session.json")
    bot = SimpleNamespace(
        gamepad=FakeGamepad(),
        vision=SimpleNamespace(find_minimap=lambda image: image),
        intervention=SimpleNamespace(command_generation_paused=lambda: False),
        tick=1, _last_movement_mode="route_transit", last_movement_reason="",
    )
    session = AISession(bot, token="tok", port=0)
    session.set_modes(observe=True, operate=False)
    analysis = SimpleNamespace(
        image=np.full((32, 48, 3), 90, np.uint8), in_battle=True, ended=False,
        health=0.7, health_recognized=True, speed_knots=12.0,
        minimap_player_normalized=(0.3, 0.4), minimap_heading=(0.0, 1.0),
        enemies=[], minimap_contacts=[], nearest_enemy_normalized=None,
        minimap_distance_km=None, target_distance_km=None,
        capture_point_distance_km=None, inside_capture_point=False,
    )
    session.publish(analysis, time.monotonic())
    session.start()
    return session


def request(session, path, *, token="tok", method="GET", payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["X-AI-Token"] = token
    req = urllib.request.Request(
        f"http://127.0.0.1:{session.port}{path}", data=body, method=method,
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, response.headers.get("Content-Type", ""), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("Content-Type", ""), error.read()


def test_token_is_required(monkeypatch, tmp_path):
    session = start_session(monkeypatch, tmp_path)
    try:
        status, _, _ = request(session, "/state", token=None)
        assert status == 401
        status, _, body = request(session, "/state")
        assert status == 200 and json.loads(body)["health"] == 0.7
    finally:
        session.stop()


def test_screenshot_and_tools(monkeypatch, tmp_path):
    session = start_session(monkeypatch, tmp_path)
    try:
        status, content_type, body = request(session, "/screenshot")
        assert status == 200 and content_type.startswith("image/jpeg")
        assert body[:2] == b"\xff\xd8"
        status, _, body = request(session, "/tools")
        names = {tool["name"] for tool in json.loads(body)["tools"]}
        assert {"observe_state", "drive", "fire_torpedo"} <= names
    finally:
        session.stop()


def test_mode_and_command_gate(monkeypatch, tmp_path):
    session = start_session(monkeypatch, tmp_path)
    try:
        status, _, body = request(session, "/tools/drive", method="POST",
                                  payload={"throttle": 1, "rudder": 1})
        assert status == 409 and json.loads(body)["code"] == "not_armed"
        status, _, body = request(session, "/mode", method="POST",
                                  payload={"observe": True, "operate": True})
        assert status == 200 and json.loads(body)["ai"]["operate"] is True
        status, _, body = request(session, "/heartbeat", method="POST",
                                  payload={"client_id": "test"})
        assert status == 200
        status, _, body = request(session, "/tools/drive", method="POST",
                                  payload={"throttle": 0.5, "rudder": 0.2})
        assert status == 200 and json.loads(body)["ok"] is True
    finally:
        session.stop()


def test_operator_log_lines_are_mirrored(monkeypatch, tmp_path, caplog):
    import logging
    session = start_session(monkeypatch, tmp_path)
    try:
        with caplog.at_level(logging.INFO, logger="ai"):
            status, _, body = request(
                session, "/log", method="POST",
                payload={"text": "观察(HP 50% 12.3kt) 建议: drive {...} — 前进"})
        assert status == 200 and json.loads(body)["ok"] is True
        assert any("建议" in record.getMessage() for record in caplog.records)
    finally:
        session.stop()
