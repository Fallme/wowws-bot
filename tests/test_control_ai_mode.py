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


def test_model_listing_reads_openai_compatible_endpoint(monkeypatch, tmp_path):
    import json as json_module
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = json_module.dumps({"data": [{"id": "glm-4v"}, {"id": "qwen-vl"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        names = control_server.ai_list_models(
            f"http://127.0.0.1:{server.server_address[1]}/v1", "key")
        assert names == ["glm-4v", "qwen-vl"]
    finally:
        server.shutdown()


def test_operator_start_requires_endpoint_and_model(monkeypatch, tmp_path):
    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", tmp_path / "ai_config.json")
    monkeypatch.setattr(control_server, "AI_OPERATOR_STATE", tmp_path / "op.json")
    try:
        control_server.operator_start()
    except ValueError as error:
        assert "模型" in str(error) or "接口地址" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_connectivity_check_reports_models_and_saves_them(monkeypatch, tmp_path):
    import json as json_module
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    config_path = tmp_path / "ai_config.json"
    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", config_path)
    control_server.save_ai_config({"api_url": "http://127.0.0.1:1/v1", "models": []})

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = json_module.dumps({"data": [{"id": "local-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        control_server.save_ai_config({
            "api_url": f"http://127.0.0.1:{server.server_address[1]}/v1",
            "models": [],
        })
        result = control_server.ai_check_connectivity()
        assert result["ok"] is True
        assert result["models"] == ["local-model"]
        assert control_server.load_ai_config()["models"] == ["local-model"]
    finally:
        server.shutdown()


def test_vision_test_sends_image_and_decision_request(monkeypatch, tmp_path):
    import json as json_module
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    config_path = tmp_path / "ai_config.json"
    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", config_path)
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            payload = json_module.loads(self.rfile.read(length) or b"{}")
            calls.append(payload)
            if len(calls) == 1:
                content = json_module.dumps({"scene": "battle", "mode": "coop",
                                             "own_ship_visible": True,
                                             "enemy_visible": True, "confidence": 0.9})
            else:
                content = json_module.dumps({"tool": "drive",
                                             "args": {"throttle": 1.0, "rudder": 0.2},
                                             "why": "前进"})
            body = json_module.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        control_server.save_ai_config({
            "api_url": f"http://127.0.0.1:{server.server_address[1]}/v1",
            "api_key": "k", "models": ["vision-model"],
        })
        result = control_server.ai_vision_test()
        assert result["ok"] is True
        assert result["vision"]["parsed"]["scene"] == "battle"
        assert result["decision"]["parsed"]["tool"] == "drive"
        first_message = calls[0]["messages"][1]["content"]
        assert any(part.get("type") == "image_url" for part in first_message)
    finally:
        server.shutdown()


def test_connectivity_falls_back_to_chat_when_models_is_missing(monkeypatch, tmp_path):
    import json as json_module
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", tmp_path / "ai_config.json")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = b'{"error":"not_found"}'
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = json_module.dumps({"choices": [{"message": {"content": "OK"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        control_server.save_ai_config({
            "api_url": f"http://127.0.0.1:{server.server_address[1]}/v1",
            "api_key": "k", "models": "custom-model",
        })
        result = control_server.ai_check_connectivity()
        assert result["ok"] is True
        assert result["via"] == "chat"
        assert result["configured_models"] == ["custom-model"]
    finally:
        server.shutdown()


def test_perception_setting_is_persisted(monkeypatch, tmp_path):
    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", tmp_path / "ai_config.json")
    result = control_server.ai_update_config({
        "api_url": "http://127.0.0.1:11434/v1", "models": "qwen2.5vl:7b",
        "perception": "vision"})
    assert result["configured"]["perception"] == "vision"
    assert control_server.load_ai_config()["perception"] == "vision"


def test_local_model_installer_updates_config(monkeypatch, tmp_path):
    import time as time_module

    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", tmp_path / "ai_config.json")
    monkeypatch.setattr(control_server, "LOCAL_MODEL_STATE", tmp_path / "local.json")
    saved = {}

    class FakeProc:
        stdout = ["pulling manifest", "success"]

        def wait(self):
            return 0

    monkeypatch.setattr(control_server, "_install_ollama", lambda state: True)
    monkeypatch.setattr(control_server, "_start_ollama", lambda state: True)
    monkeypatch.setattr(control_server.subprocess, "Popen",
                        lambda *args, **kwargs: FakeProc())
    monkeypatch.setattr(control_server, "save_ai_config",
                        lambda patch: saved.update(patch))

    started = control_server.start_local_model_install()
    assert started["ok"] is True
    deadline = time_module.time() + 3
    while time_module.time() < deadline and control_server.local_model_status()["phase"] != "done":
        time_module.sleep(0.05)
    status = control_server.local_model_status()
    assert status["phase"] == "done" and status["installed"] is True
    assert saved["models"] == [control_server.LOCAL_MODEL_NAME]
    assert saved["api_url"] == control_server.LOCAL_MODEL_URL


def test_dataset_status_counts_local_files(monkeypatch, tmp_path):
    turns = tmp_path / "ai_turns.jsonl"
    shots = tmp_path / "ai_shots"
    shots.mkdir()
    dataset = tmp_path / "dataset.jsonl"
    turns.write_text('{"type":"turn"}\n{"type":"review"}\n', encoding="utf-8")
    dataset.write_text('{"messages":[]}\n', encoding="utf-8")
    (shots / "a.jpg").write_bytes(b"x")
    monkeypatch.setattr(control_server, "AI_TURNS_PATH", turns)
    monkeypatch.setattr(control_server, "AI_SHOTS_DIR", shots)
    monkeypatch.setattr(control_server, "AI_DATASET_PATH", dataset)
    status = control_server.dataset_status()
    assert status["turns"] == 2 and status["shots"] == 1 and status["dataset"] == 1


def test_match_report_bundles_local_data_without_key(monkeypatch, tmp_path):
    import json as json_module
    import zipfile

    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", tmp_path / "ai_config.json")
    turns = tmp_path / "ai_turns.jsonl"
    shots = tmp_path / "ai_shots"
    shots.mkdir()
    import cv2
    import numpy as np
    image = shots / "shot.jpg"
    ok, encoded = cv2.imencode(".jpg", np.zeros((12, 16, 3), np.uint8))
    image.write_bytes(encoded.tobytes())
    dataset = tmp_path / "dataset.jsonl"
    report_dir = tmp_path / "reports"
    memory = tmp_path / "memory.json"
    memory.write_text('{"episodes":[]}', encoding="utf-8")
    turns.write_text(json_module.dumps({
        "type": "turn", "turn": 1, "screenshot": str(image),
    }) + "\n" + json_module.dumps({"type": "review", "round": 1, "turns": 1}) + "\n",
        encoding="utf-8")
    control_server.save_ai_config({"api_url": "http://x/v1", "api_key": "secret-key",
                                   "models": "m"})
    monkeypatch.setattr(control_server, "AI_TURNS_PATH", turns)
    monkeypatch.setattr(control_server, "AI_SHOTS_DIR", shots)
    monkeypatch.setattr(control_server, "AI_DATASET_PATH", dataset)
    monkeypatch.setattr(control_server, "AI_REPORT_DIR", report_dir)
    monkeypatch.setattr(control_server, "AI_MEMORY_PATH", memory)

    result = control_server.build_match_report()
    assert result["ok"] is True and result["screenshots"] == 1
    with zipfile.ZipFile(result["path"]) as archive:
        names = archive.namelist()
        summary = json_module.loads(archive.read("summary.json"))
    assert any(name.startswith("shots/") and name.endswith(".jpg") for name in names)
    assert "secret-key" not in json_module.dumps(summary)
    assert summary["reviews"][0]["round"] == 1


def test_submit_match_report_uploads_zip(monkeypatch, tmp_path):
    import json as json_module
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", tmp_path / "ai_config.json")
    monkeypatch.setattr(control_server, "AI_TURNS_PATH", tmp_path / "turns.jsonl")
    monkeypatch.setattr(control_server, "AI_SHOTS_DIR", tmp_path / "shots")
    monkeypatch.setattr(control_server, "AI_DATASET_PATH", tmp_path / "dataset.jsonl")
    monkeypatch.setattr(control_server, "AI_REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(control_server, "AI_MEMORY_PATH", tmp_path / "memory.json")
    (tmp_path / "shots").mkdir()
    (tmp_path / "turns.jsonl").write_text('{"type":"review","turns":1}\n', encoding="utf-8")
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            seen["zip"] = self.rfile.read(length)[:2]
            body = json_module.dumps({"ok": True, "id": "abc123"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("WOWS_REPORT_URL",
                           f"http://127.0.0.1:{server.server_address[1]}/report")
        result = control_server.submit_match_report()
        assert result["uploaded"] is True
        assert result["server_id"] == "abc123"
        assert seen["zip"] == b"PK"
    finally:
        server.shutdown()


def test_report_uses_latest_run_and_cleanup_removes_only_that_run(monkeypatch, tmp_path):
    import json as json_module
    import cv2
    import numpy as np

    turns = tmp_path / "turns.jsonl"
    shots = tmp_path / "shots"
    shots.mkdir()
    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", tmp_path / "ai_config.json")
    monkeypatch.setattr(control_server, "AI_TURNS_PATH", turns)
    monkeypatch.setattr(control_server, "AI_SHOTS_DIR", shots)
    monkeypatch.setattr(control_server, "AI_DATASET_PATH", tmp_path / "dataset.jsonl")
    monkeypatch.setattr(control_server, "AI_REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(control_server, "AI_MEMORY_PATH", tmp_path / "memory.json")
    ok, encoded = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
    old_shot = shots / "old.jpg"
    new_shot = shots / "new.jpg"
    old_shot.write_bytes(encoded.tobytes())
    new_shot.write_bytes(encoded.tobytes())
    turns.write_text(
        json_module.dumps({"type": "turn", "run_id": "run-old", "turn": 1,
                           "screenshot": str(old_shot)}) + "\n" +
        json_module.dumps({"type": "review", "run_id": "run-old", "round": 1}) + "\n" +
        json_module.dumps({"type": "turn", "run_id": "run-new", "turn": 1,
                           "screenshot": str(new_shot)}) + "\n" +
        json_module.dumps({"type": "review", "run_id": "run-new", "round": 1}) + "\n",
        encoding="utf-8")

    report = control_server.build_match_report()
    assert report["ok"] is True
    with __import__("zipfile").ZipFile(report["path"]) as archive:
        summary = json_module.loads(archive.read("summary.json"))
        payload = archive.read("turns.jsonl").decode()
    assert summary["run_id"] == "run-new"
    assert len([line for line in payload.splitlines() if line.strip()]) == 1
    assert old_shot.exists() and new_shot.exists()

    result = control_server.cleanup_run_records("run-new")
    assert result["removed_turns"] == 2
    assert old_shot.exists() and not new_shot.exists()
    remaining = turns.read_text(encoding="utf-8")
    assert "run-old" in remaining and "run-new" not in remaining


def test_connectivity_reports_only_the_configured_model(monkeypatch, tmp_path):
    import json as json_module
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", tmp_path / "ai_config.json")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = json_module.dumps({"data": [
                {"id": "cn:deepseek-v4.1-flash"},
                {"id": "cn:other-model"},
            ]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        control_server.save_ai_config({
            "api_url": f"http://127.0.0.1:{server.server_address[1]}/v1",
            "api_key": "k", "models": ["cn:deepseek-v4.1-flash"],
        })
        result = control_server.ai_check_connectivity()
        assert result["ok"] is True
        assert result["models"] == ["cn:deepseek-v4.1-flash"]
        assert result["configured_models"] == ["cn:deepseek-v4.1-flash"]
    finally:
        server.shutdown()


def test_observe_mode_also_starts_the_operator(monkeypatch, tmp_path):
    monkeypatch.setattr(control_server, "AI_CONFIG_PATH", tmp_path / "ai_config.json")
    monkeypatch.setattr(control_server, "_ai_session_file", lambda: {})
    monkeypatch.delenv("WOWS_AI_OPERATOR_DISABLE", raising=False)
    started, stopped = [], []
    monkeypatch.setattr(control_server, "operator_start",
                        lambda: started.append(1) or {"ok": True, "model": "m"})
    monkeypatch.setattr(control_server, "operator_stop",
                        lambda: stopped.append(1) or {"ok": True})

    control_server.ai_set_modes(True, False)
    assert started == [1] and stopped == []
    control_server.ai_set_modes(False, False)
    assert stopped == [1]
