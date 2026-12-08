"""MCP stdio adapter: initialize/list/call without a live bridge."""
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path


def load_module():
    path = Path(__file__).resolve().parent.parent / "tools" / "ai_mcp_server.py"
    spec = importlib.util.spec_from_file_location("ai_mcp_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(module, message):
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        module.handle(message)
    text = buffer.getvalue().strip()
    return json.loads(text) if text else None


def test_initialize_and_tool_list():
    module = load_module()
    result = run(module, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert result["result"]["serverInfo"]["name"] == "wows-ai-bridge"
    assert "战舰世界 AI 操作员技能" in result["result"]["instructions"]
    result = run(module, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {tool["name"] for tool in result["result"]["tools"]}
    assert {"observe_state", "screenshot", "drive", "fire"} <= names


def test_tool_call_proxies_to_bridge(monkeypatch):
    module = load_module()

    def fake_request(method, path, payload=None, timeout=5.0):
        assert method == "POST" and path == "/tools/drive"
        assert payload == {"throttle": 0.5, "rudder": 0.0}
        return json.dumps({"ok": True}).encode(), "application/json"

    monkeypatch.setattr(module, "_request", fake_request)
    result = run(module, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                          "params": {"name": "drive",
                                     "arguments": {"throttle": 0.5, "rudder": 0.0}}})
    assert result["result"]["isError"] is False
    assert json.loads(result["result"]["content"][0]["text"])["ok"] is True


def test_bridge_error_becomes_tool_error(monkeypatch):
    module = load_module()

    def fail(*_args, **_kwargs):
        raise RuntimeError("bridge down")

    monkeypatch.setattr(module, "_request", fail)
    result = run(module, {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                          "params": {"name": "observe_state", "arguments": {}}})
    assert result["result"]["isError"] is True
