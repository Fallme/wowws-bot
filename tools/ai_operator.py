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
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSION_PATH = ROOT / "data" / "ai_session.json"
CONFIG_PATH = ROOT / "data" / "ai_config.json"
STATE_PATH = ROOT / "data" / "ai_operator.json"
STOP_PATH = ROOT / "data" / "ai_operator.stop"
SKILL_PATH = ROOT / "docs" / "ai_operator_skill.md"
GAME_PROMPT_PATH = ROOT / "docs" / "ai_wows_prompt.md"
MEMORY_PATH = ROOT / "data" / "ai_memory.json"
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


def chat(api_url, api_key, model, messages, timeout=90.0, max_tokens=2200):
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

    reply = once(max_tokens)
    if not reply.strip():
        # Reasoning models can burn the budget before emitting the answer.
        reply = once(min(8000, max_tokens * 2))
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
    return tool, args, str(data.get("why", ""))[:200], str(data.get("thought", ""))[:800]


def _state_summary(state):
    contacts = state.get("minimap_contacts") or []
    return {
        "tick": state.get("tick"),
        "health": state.get("health"),
        "speed": state.get("speed_knots"),
        "ship": state.get("ship"),
        "heading": state.get("heading"),
        "nearest_enemy": state.get("nearest_enemy"),
        "distance_km": state.get("minimap_distance_km") or state.get("target_distance_km"),
        "island_distance": state.get("island_distance"),
        "enemies": len(contacts),
        "reason": state.get("movement_reason"),
        "zone": state.get("capture_zone_label"),
    }


class SashMemory:
    """Two-level memory adapted from Lumine 2's SASH (without KV-cache reuse)."""

    def __init__(self, path=MEMORY_PATH, episodes=15, recent=8, force_every=12):
        self.path = Path(path)
        self.episodes = deque(maxlen=max(1, episodes))
        self.recent = deque(maxlen=max(1, recent))
        self.force_every = max(1, force_every)
        self.steps_since_thought = 0
        self.last_state = None
        self.load()

    def load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for item in (data.get("episodes") or [])[-15:]:
            if isinstance(item, dict):
                self.episodes.append(item)
        self.steps_since_thought = int(data.get("steps_since_thought") or 0)

    def save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({
                "episodes": list(self.episodes),
                "steps_since_thought": self.steps_since_thought,
                "updated": time.time(),
            }, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def maybe_new_round(self, state):
        tick = state.get("tick")
        previous = (self.last_state or {}).get("tick")
        if isinstance(tick, int) and isinstance(previous, int) and tick + 5 < previous:
            # The bot tick counter restarted: a new battle. Keep long-term
            # episodes as lessons but drop the short-term frame window.
            self.recent.clear()
            self.steps_since_thought = 0
            self.save()

    def should_think(self, state, error):
        if error:
            return True
        if self.steps_since_thought >= self.force_every:
            return True
        previous = self.last_state or {}
        if not previous:
            return True
        health, old_health = state.get("health"), previous.get("health")
        if health is not None and old_health is not None and health <= old_health - 0.12:
            return True
        if state.get("torpedoes_incoming") and not previous.get("torpedoes_incoming"):
            return True
        reason = str(state.get("movement_reason") or "")
        old_reason = str(previous.get("movement_reason") or "")
        if reason != old_reason and any(word in reason for word in
                                        ("触岸", "搁浅", "避岛", "贴岸")):
            return True
        contacts = len(state.get("minimap_contacts") or [])
        old_contacts = len(previous.get("minimap_contacts") or [])
        if contacts != old_contacts:
            return True
        return False

    def record(self, state, tool, args, why, thought=""):
        self.steps_since_thought += 1
        entry = {"state": _state_summary(state), "tool": tool,
                 "args": args, "why": why}
        self.recent.append(entry)
        if str(thought or "").strip():
            self.episodes.append({**entry, "thought": str(thought)[:800],
                                  "at": time.strftime("%H:%M:%S")})
            self.recent.clear()
            self.steps_since_thought = 0
            self.save()
        self.last_state = state

    def context(self):
        episodes = [
            {"at": item.get("at", ""), "state": item.get("state"),
             "thought": item.get("thought"), "action": {
                 "tool": item.get("tool"), "args": item.get("args"),
                 "why": item.get("why")}}
            for item in self.episodes
        ]
        recent = [{"state": item.get("state"), "action": {
            "tool": item.get("tool"), "args": item.get("args"),
            "why": item.get("why")}} for item in self.recent]
        return {"episodes": episodes, "recent": recent}


def system_prompt(skill, game_prompt, tools, think, perception="ocr"):
    lines = [skill, "", game_prompt, "", "## 本机工具（每次只调用一个）"]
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
    perception = str(config.get("perception") or "ocr").strip().lower()
    if perception not in {"ocr", "vision"}:
        perception = "ocr"
    if not api_url or not models:
        log("缺少接口地址或模型名称，退出")
        return 1
    try:
        skill = SKILL_PATH.read_text(encoding="utf-8")
        game_prompt = GAME_PROMPT_PATH.read_text(encoding="utf-8")
        raw, _ = bridge("GET", "/tools")
        tools = json.loads(raw or b"{}").get("tools", [])
    except Exception as error:  # noqa: BLE001
        log(f"初始化失败: {error}")
        return 1
    memory = SashMemory()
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
                width = 1600 if perception == "vision" else 1280
                shot, _ = bridge("GET", f"/screenshot?view=full&max_width={width}")
                image_b64 = base64.b64encode(shot).decode("ascii")
            except Exception:
                pass
            memory.maybe_new_round(state)
            think = memory.should_think(state, last_error)
            state_key = "state_ocr_optional" if perception == "vision" else "state"
            user_content = [{"type": "text", "text": json.dumps({
                "memory": memory.context(),
                state_key: state,
                "last_error": last_error,
                "perception": perception,
                "mode": "think" if think else "act",
            }, ensure_ascii=False)}]
            if image_b64:
                user_content.append({"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{image_b64}"}})
            messages = [
                {"role": "system", "content": system_prompt(skill, game_prompt,
                                                              tools, think, perception)},
                {"role": "user", "content": user_content},
            ]
            try:
                reply = chat(api_url, api_key, model, messages,
                             max_tokens=2600 if think else 1400)
            except urllib.error.HTTPError as error:
                # Some local models reject images; retry once as text only.
                if image_b64 and error.code in {400, 415, 422}:
                    messages[1]["content"] = user_content[:1]
                    reply = chat(api_url, api_key, model, messages,
                                 max_tokens=2600 if think else 1400)
                else:
                    raise
            tool, args, why, thought = parse_action(reply)
            memory.record(state, tool, args, why, thought)
            if tool == "none":
                log(f"{model} 观察等待：{why}" + (f" // {thought[:60]}" if thought else ""))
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
                f"{'OK' if ok else 'FAIL ' + last_error} // {why}"
                + (f" [{thought[:60]}]" if thought else ""))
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
