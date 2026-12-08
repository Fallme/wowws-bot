"""Minimal MCP stdio server exposing the battle-bot AI bridge as tools.

Run: python tools/ai_mcp_server.py
The bot writes data/ai_session.json (port/token) when its AI bridge starts.
Only newline-delimited JSON-RPC on stdout; logs go to stderr.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSION_PATH = ROOT / "data" / "ai_session.json"
sys.path.insert(0, str(ROOT))

from core.ai_session import TOOL_SCHEMA  # noqa: E402


def _session():
    try:
        data = json.loads(SESSION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("port") or not data.get("token"):
        return None
    return data


def _request(method, path, payload=None, timeout=5.0):
    session = _session()
    if session is None:
        raise RuntimeError("AI bridge is not running (data/ai_session.json missing)")
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{session['port']}{path}", data=body, method=method,
        headers={"Content-Type": "application/json",
                 "X-AI-Token": str(session["token"])},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(), response.headers.get("Content-Type", "")


def _heartbeat_loop():
    while True:
        try:
            if _session() is not None:
                _request("POST", "/heartbeat",
                         {"client_id": os.environ.get("AI_CLIENT_ID", "mcp")}, timeout=2.0)
        except Exception:
            pass
        time.sleep(1.0)


def call_tool(name, arguments):
    arguments = arguments or {}
    if name == "observe_state":
        raw, _ = _request("GET", "/state")
        return [{"type": "text", "text": raw.decode("utf-8", "replace")}]
    if name == "screenshot":
        query = "?view=" + str(arguments.get("view", "full"))
        if arguments.get("max_width"):
            query += "&max_width=" + str(int(arguments["max_width"]))
        raw, _ = _request("GET", "/screenshot" + query)
        return [{"type": "image", "data": base64.b64encode(raw).decode("ascii"),
                 "mimeType": "image/jpeg"}]
    if name == "heartbeat":
        raw, _ = _request("POST", "/heartbeat",
                          {"client_id": arguments.get("client_id", "mcp")})
        return [{"type": "text", "text": raw.decode("utf-8", "replace")}]
    raw, _ = _request("POST", f"/tools/{name}", arguments)
    return [{"type": "text", "text": raw.decode("utf-8", "replace")}]


def respond(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle(message):
    method = message.get("method")
    request_id = message.get("id")
    if method == "initialize":
        try:
            instructions = (ROOT / "docs" / "ai_operator_skill.md").read_text(encoding="utf-8")
        except OSError:
            instructions = ""
        respond({"jsonrpc": "2.0", "id": request_id, "result": {
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "wows-ai-bridge", "version": "1.0.0"},
            "instructions": instructions,
        }})
        return
    if method in {"notifications/initialized", "notifications/cancelled"}:
        return
    if method == "ping":
        respond({"jsonrpc": "2.0", "id": request_id, "result": {}})
        return
    if method == "tools/list":
        respond({"jsonrpc": "2.0", "id": request_id,
                 "result": {"tools": TOOL_SCHEMA}})
        return
    if method == "tools/call":
        params = message.get("params") or {}
        name = params.get("name")
        try:
            content = call_tool(name, params.get("arguments"))
            result = {"content": content, "isError": False}
            if isinstance(content, list) and content and content[0].get("type") == "text":
                text = content[0].get("text", "")
                try:
                    if json.loads(text).get("ok") is False:
                        result["isError"] = True
                except ValueError:
                    pass
            respond({"jsonrpc": "2.0", "id": request_id, "result": result})
        except Exception as error:  # noqa: BLE001 - report as tool error
            respond({"jsonrpc": "2.0", "id": request_id, "result": {
                "content": [{"type": "text", "text": json.dumps(
                    {"ok": False, "error": str(error)}, ensure_ascii=False)}],
                "isError": True,
            }})
        return
    if request_id is not None:
        respond({"jsonrpc": "2.0", "id": request_id,
                 "error": {"code": -32601, "message": f"unknown method {method}"}})


def main():
    print("wows-ai-bridge MCP server ready", file=sys.stderr)
    threading.Thread(target=_heartbeat_loop, name="ai-heartbeat", daemon=True).start()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if isinstance(message, dict):
            handle(message)


if __name__ == "__main__":
    main()
