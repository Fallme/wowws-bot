"""Built-in AI operator: drives the battle bot through the local tool bridge.

Reads data/ai_config.json (OpenAI-compatible base URL, key, model list) and
docs/ai_operator_skill.md, then loops: state+screenshot -> model -> one JSON
action -> tool call. Stop by creating data/ai_operator.stop.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSION_PATH = ROOT / "data" / "ai_session.json"
CONFIG_PATH = ROOT / "data" / "ai_config.json"
STATE_PATH = ROOT / "data" / "ai_operator.json"
STOP_PATH = ROOT / "data" / "ai_operator.stop"
SKILL_PATH = ROOT / "docs" / "ai_operator_skill.md"
ALLOWED = {"observe_state", "screenshot", "drive", "aim_relative", "select_weapon",
           "fire", "fire_torpedo", "lock", "consumable", "stop", "heartbeat", "none"}


def log(message):
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def session():
    data = load_json(SESSION_PATH, {})
    if not isinstance(data, dict) or not data.get("port") or not data.get("token"):
        return None
    return data


def bridge(method, path, payload=None, timeout=6.0):
    info = session()
    if info is None:
        raise RuntimeError("AI bridge is not running")
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{info['port']}{path}", data=body, method=method,
        headers={"Content-Type": "application/json", "X-AI-Token": str(info["token"])},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(), response.headers.get("Content-Type", "")


def chat(api_url, api_key, model, messages, timeout=90.0):
    def once(max_tokens):
        request = urllib.request.Request(
            f"{api_url.rstrip('/')}/chat/completions",
            data=json.dumps({"model": model, "messages": messages,
                             "temperature": 0.2, "max_tokens": max_tokens}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {api_key}"} if api_key else {},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read() or b"{}")
        message = (data.get("choices") or [{}])[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content
                              if isinstance(part, dict))
        return str(content or "")

    reply = once(2200)
    if not reply.strip():
        # Reasoning models can burn the budget before emitting the answer.
        reply = once(4400)
    return reply


TOOL_ALIASES = {
    "fire_weapon": "fire", "fire_main": "fire", "fire_guns": "fire",
    "main_guns": "fire", "shoot": "fire", "attack": "fire",
    "move": "drive", "drive_forward": "drive", "steer": "drive",
    "throttle": "drive", "navigate": "drive",
    "launch_torpedo": "fire_torpedo", "torpedo": "fire_torpedo",
    "torpedo_launch": "fire_torpedo", "launch_torpedoes": "fire_torpedo",
    "lock_target": "lock", "target_lock": "lock",
    "wait": "none", "idle": "none", "observe": "none",
}


def parse_action(text):
    cleaned = re.sub(r"```(?:json)?", "", text or "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("模型没有返回 JSON 动作")
    data = json.loads(cleaned[start:end + 1])
    tool = TOOL_ALIASES.get(str(data.get("tool", "")).strip().lower(),
                            str(data.get("tool", "")).strip().lower())
    if tool not in ALLOWED:
        raise ValueError(f"未知工具 {tool!r}")
    args = data.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("args 必须是对象")
    return tool, args, str(data.get("why", ""))[:200]


def system_prompt(skill, tools):
    lines = [skill, "", "## 本机工具（每次只调用一个）"]
    for tool in tools:
        lines.append(f"- {tool['name']}: {tool.get('description', '')} "
                     f"参数 {json.dumps(tool.get('inputSchema', {}), ensure_ascii=False)}")
    lines.append("")
    lines.append("只回复一个 JSON：{\"tool\": \"...\", \"args\": {...}, \"why\": \"...\"}，不要解释、不要 Markdown。")
    return "\n".join(lines)


def heartbeat_loop():
    while not STOP_PATH.exists():
        try:
            bridge("POST", "/heartbeat", {"client_id": "operator"}, timeout=2.0)
        except Exception:
            pass
        time.sleep(1.5)


def write_state(model, loop):
    try:
        STATE_PATH.write_text(json.dumps({
            "pid": os.getpid(), "model": model, "updated": time.time(), "loop": loop,
        }), encoding="utf-8")
    except OSError:
        pass


def main():
    config = load_json(CONFIG_PATH, {})
    api_url = str(config.get("api_url", "")).strip()
    api_key = str(config.get("api_key", "")).strip()
    models = [str(item) for item in (config.get("models") or []) if str(item).strip()]
    if not api_url or not models:
        log("缺少接口地址或模型名称，退出")
        return 1
    try:
        skill = SKILL_PATH.read_text(encoding="utf-8")
        raw, _ = bridge("GET", "/tools")
        tools = json.loads(raw or b"{}").get("tools", [])
    except Exception as error:  # noqa: BLE001
        log(f"初始化失败: {error}")
        return 1
    system = system_prompt(skill, tools)
    threading.Thread(target=heartbeat_loop, name="operator-heartbeat",
                     daemon=True).start()
    model_index = 0
    last_error = ""
    loop = 0
    log(f"AI 操作员启动：{api_url} 模型 {models}")
    while not STOP_PATH.exists():
        loop += 1
        model = models[model_index % len(models)]
        write_state(model, loop)
        try:
            bridge("POST", "/heartbeat", {"client_id": "operator"})
            state_raw, _ = bridge("GET", "/state")
            state = json.loads(state_raw or b"{}")
            if not (state.get("ai") or {}).get("observe"):
                log("AI 观察未开启，等待")
                time.sleep(3.0)
                continue
            image_b64 = None
            try:
                shot, _ = bridge("GET", "/screenshot?view=full&max_width=1280")
                image_b64 = base64.b64encode(shot).decode("ascii")
            except Exception:
                pass
            user_content = [{"type": "text", "text": json.dumps({
                "state": state, "last_error": last_error,
            }, ensure_ascii=False)}]
            if image_b64:
                user_content.append({"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{image_b64}"}})
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ]
            try:
                reply = chat(api_url, api_key, model, messages)
            except urllib.error.HTTPError as error:
                # Some local models reject images; retry once as text only.
                if image_b64 and error.code in {400, 415, 422}:
                    messages[1]["content"] = user_content[:1]
                    reply = chat(api_url, api_key, model, messages)
                else:
                    raise
            tool, args, why = parse_action(reply)
            if tool == "none":
                log(f"{model} 观察等待：{why}")
                time.sleep(1.2)
                continue
            if tool == "observe_state":
                time.sleep(1.0)
                continue
            result, _ = bridge("POST", f"/tools/{tool}", args)
            payload = json.loads(result or b"{}")
            ok = bool(payload.get("ok"))
            last_error = "" if ok else json.dumps(payload, ensure_ascii=False)
            log(f"{model} -> {tool} {json.dumps(args, ensure_ascii=False)} "
                f"{'OK' if ok else 'FAIL ' + last_error} // {why}")
            if tool == "stop":
                break
            time.sleep(1.2)
        except Exception as error:  # noqa: BLE001
            last_error = str(error)
            log(f"{model} 失败: {error}")
            model_index += 1
            time.sleep(2.0)
    try:
        STATE_PATH.unlink(missing_ok=True)
    except OSError:
        pass
    log("AI 操作员退出")
    return 0


if __name__ == "__main__":
    sys.exit(main())
