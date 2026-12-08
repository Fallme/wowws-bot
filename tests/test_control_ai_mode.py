"""Console-side AI mode persistence and forwarding."""
import json
import time
from types import SimpleNamespace

import numpy as np

import control_server
import core.ai_session as ai_module
from core.ai_session import AISession


class FakeGamepad:
    def set_movement(self, *args):
        pass

    def pause_automation(self):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: True


def test_status_and_mode_forwarding(monkeypatch, tmp_path):
    session_path = tmp_path / "ai_session.json"
    config_path = tmp_path / "ai_config.json"
    monkeypatch.setattr(ai_module, "SESSION_PATH", session_path)
    monkeypatch.setattr(control_server, "AI_SESSION_PATH", session_path)
    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", config_path)

    bot = SimpleNamespace(
        gamepad=FakeGamepad(),
        vision=SimpleNamespace(find_minimap=lambda image: image),
        intervention=SimpleNamespace(command_generation_paused=lambda: False),
        tick=1, _last_movement_mode="idle", last_movement_reason="",
    )
    session = AISession(bot, token="tok", port=0)
    session.set_modes(observe=True, operate=False)
    analysis = SimpleNamespace(
        image=np.zeros((16, 16, 3), np.uint8), in_battle=True, ended=False,
        health=0.5, health_recognized=True, speed_knots=1.0,
        minimap_player_normalized=(0.5, 0.5), minimap_heading=(0.0, 1.0),
        enemies=[], minimap_contacts=[], nearest_enemy_normalized=None,
        minimap_distance_km=None, target_distance_km=None,
        capture_point_distance_km=None, inside_capture_point=False,
    )
    session.publish(analysis, time.monotonic())
    session.start()
    try:
        status = control_server.ai_status()
        assert status["connected"] is True
        assert status["ai"]["ai"]["observe"] is True

        result = control_server.ai_set_modes(True, True)
        assert result["configured"]["observe"] is True and result["configured"]["operate"] is True
        assert session.operate is True
        assert config_path.exists()
    finally:
        session.stop()


def test_ai_api_config_is_persisted_and_key_is_masked(monkeypatch, tmp_path):
    session_path = tmp_path / "ai_session.json"
    config_path = tmp_path / "ai_config.json"
    monkeypatch.setattr(control_server, "AI_SESSION_PATH", session_path)
    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", config_path)

    result = control_server.ai_update_config({
        "api_url": "https://api.example.com/v1",
        "api_key": "sk-secret",
        "models": "glm-4v，qwen-vl-max",
    })
    assert result["configured"]["api_url"] == "https://api.example.com/v1"
    assert result["configured"]["models"] == ["glm-4v", "qwen-vl-max"]
    assert result["configured"]["api_key_set"] is True
    assert "api_key" not in result["configured"]
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["api_key"] == "sk-secret"
    # Saving modes must not clobber the API settings.
    control_server.ai_set_modes(True, False)
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["api_url"] == "https://api.example.com/v1"
    assert saved["models"] == ["glm-4v", "qwen-vl-max"]
