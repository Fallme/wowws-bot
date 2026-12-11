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
import numpy as np
from collections import deque
from pathlib import Path

import cv2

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


def _clean_detect(value):
    """Keep the model's detection report short and printable."""
    if isinstance(value, str):
        return {"summary": value.strip()[:300]} if value.strip() else {}
    if not isinstance(value, dict):
        return {}
    report = {}
    for key, item in list(value.items())[:16]:
        name = str(key).strip()[:24]
        if isinstance(item, (dict, list)):
            text = json.dumps(item, ensure_ascii=False)
        else:
            text = str(item)
        text = " ".join(text.split())[:80]
        if name and text:
            report[name] = text
    return report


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
    scene = " ".join(str(data.get("scene", "")).split())[:60]
    detect = _clean_detect(data.get("detect") if "detect" in data
                           else data.get("detections"))
    return (tool, args, str(data.get("why", ""))[:200],
            str(data.get("thought", ""))[:800], scene, detect)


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


TRAIN_TURNS_PATH = ROOT / "data" / "ai_turns.jsonl"
TRAIN_SHOTS_DIR = ROOT / "data" / "ai_shots"
RETENTION_DAYS = max(1, int(os.environ.get("WOWS_AI_DATA_RETENTION_DAYS", "7")))
RUN_ID = (os.environ.get("WOWS_RUN_ID", "").strip()
          or time.strftime("op_%Y%m%d_%H%M%S"))


def _num_delta(new, old):
    try:
        if new is None or old is None:
            return None
        return round(float(new) - float(old), 3)
    except (TypeError, ValueError):
        return None


def _moved_norm(new, old):
    try:
        return round(((float(new[0]) - float(old[0])) ** 2 +
                      (float(new[1]) - float(old[1])) ** 2) ** 0.5, 4)
    except (TypeError, ValueError, IndexError):
        return None


def _filter_state(state):
    keys = ("tick", "in_battle", "health", "health_recognized", "speed_knots",
            "ship", "heading", "nearest_enemy", "minimap_distance_km",
            "target_distance_km", "target_viewport_point", "island_distance",
            "island_avoidance_rudder", "reload_ready", "torpedoes_incoming",
            "capture_point_distance_km", "inside_capture_point",
            "capture_zone_label", "movement_mode", "movement_reason")
    data = {key: state.get(key) for key in keys if key in state}
    contacts = state.get("minimap_contacts") or []
    data["contacts"] = contacts[:12]
    return data


class TrainingLogger:
    """Append-only turn log with delayed outcome backfill and round reviews."""

    def __init__(self, turns_path=TRAIN_TURNS_PATH, shots_dir=TRAIN_SHOTS_DIR,
                 max_shots=1000, save_every=5, perception="ocr",
                 retention_days=RETENTION_DAYS, run_id=None):
        self.turns_path = Path(turns_path)
        self.shots_dir = Path(shots_dir)
        self.max_shots = max(0, max_shots)
        self.save_every = max(1, save_every)
        self.perception = perception
        self.run_id = run_id or RUN_ID
        self.retention_days = max(1, int(retention_days))
        self.round_id = 0
        self.turn = 0
        self.pending = None
        self.stats = None
        self.last_tick = None
        self.last_in_battle = False
        self.shot_count = 0
        try:
            self.turns_path.parent.mkdir(parents=True, exist_ok=True)
            self.shots_dir.mkdir(parents=True, exist_ok=True)
            self._prune()
            self.shot_count = len(list(self.shots_dir.glob("*.jpg")))
        except OSError:
            pass

    def _prune(self):
        """Delete unsubmitted local data older than the retention window."""
        cutoff = time.time() - self.retention_days * 86400
        try:
            for shot in self.shots_dir.glob("*.jpg"):
                if shot.stat().st_mtime < cutoff:
                    shot.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            lines = self.turns_path.read_text(encoding="utf-8",
                                              errors="replace").splitlines()
        except OSError:
            return
        kept = []
        for line in lines[-20000:]:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            stamp = record.get("ts") or record.get("finished_at")
            if isinstance(stamp, (int, float)) and stamp < cutoff:
                continue
            kept.append(line)
        if len(kept) != len(lines):
            try:
                self.turns_path.write_text(chr(10).join(kept) + (chr(10) if kept else ""),
                                           encoding="utf-8")
            except OSError:
                pass

    def _append(self, record):
        try:
            with self.turns_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _new_stats(self, state):
        contacts = state.get("minimap_contacts") or []
        return {"hp_start": state.get("health"), "hp_end": state.get("health"),
                "enemy_start": len(contacts), "enemy_end": len(contacts),
                "turns": 0, "errors": 0, "grounding": 0,
                "started_at": time.time()}

    def observe(self, state):
        """Call once per turn before acting; returns a review on a new round."""
        tick = state.get("tick")
        in_battle = bool(state.get("in_battle"))
        new_round = False
        if self.round_id == 0 and in_battle:
            new_round = True
        elif isinstance(tick, int) and isinstance(self.last_tick, int) and tick + 5 < self.last_tick:
            new_round = True
        elif in_battle and not self.last_in_battle and self.last_tick is not None:
            new_round = True
        review = None
        if new_round:
            review = self._finish_round()
            self.round_id += 1
            self.turn = 0
            self.stats = self._new_stats(state)
        self.last_tick = tick
        self.last_in_battle = in_battle
        if self.stats is None:
            self.stats = self._new_stats(state)
        return review

    def _finish_round(self):
        if not self.stats or self.stats["turns"] == 0:
            return None
        review = {
            "type": "review", "run_id": self.run_id, "round": self.round_id,
            "turns": self.stats["turns"], "errors": self.stats["errors"],
            "grounding": self.stats["grounding"],
            "hp_start": self.stats["hp_start"], "hp_end": self.stats["hp_end"],
            "enemy_start": self.stats["enemy_start"],
            "enemy_end": self.stats["enemy_end"],
            "seconds": round(time.time() - self.stats["started_at"], 1),
            "finished_at": time.time(),
        }
        self._append(review)
        self.stats = None
        return review

    def log_turn(self, state, image_bytes, action, response, thought,
                 latency_ms, think):
        self._flush_pending(state)
        if self.stats is None:
            self.stats = self._new_stats(state)
        self.turn += 1
        self.stats["turns"] += 1
        if isinstance(response, dict) and response.get("ok") is False:
            self.stats["errors"] += 1
        reason = str(state.get("movement_reason") or "")
        if any(word in reason for word in ("触岸", "搁浅")):
            self.stats["grounding"] += 1
        self.stats["hp_end"] = state.get("health")
        self.stats["enemy_end"] = len(state.get("minimap_contacts") or [])
        shot = ""
        if (image_bytes and self.shot_count < self.max_shots
                and (think or self.turn % self.save_every == 0)):
            name = f"round{self.round_id:03d}_turn{self.turn:05d}.jpg"
            path = self.shots_dir / name
            try:
                encoded = self._compress(image_bytes)
                path.write_bytes(encoded if encoded else image_bytes)
                try:
                    shot = str(path.relative_to(ROOT)).replace("\\", "/")
                except ValueError:
                    shot = str(path).replace("\\", "/")
                self.shot_count += 1
            except OSError:
                shot = ""
        self.pending = {
            "type": "turn", "run_id": self.run_id,
            "round": self.round_id, "turn": self.turn,
            "ts": round(time.time(), 3), "perception": self.perception,
            "state": _filter_state(state),
            "action": {"tool": action.get("tool"), "args": action.get("args") or {},
                       "why": action.get("why", ""), "thought": thought or ""},
            "tool_response": response if isinstance(response, dict) else {},
            "latency_ms": latency_ms, "screenshot": shot,
        }

    @staticmethod
    def _compress(image_bytes):
        try:
            image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return None
            height, width = image.shape[:2]
            if width > 960:
                image = cv2.resize(image, (960, max(1, round(height * 960 / width))),
                                   interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            return encoded.tobytes() if ok else None
        except Exception:
            return None

    def _flush_pending(self, new_state):
        if not self.pending:
            return
        pending = self.pending
        previous = pending["state"]
        pending["result"] = {
            "hp_delta": _num_delta(new_state.get("health"), previous.get("health")),
            "enemy_delta": (len(new_state.get("minimap_contacts") or [])
                            - len(previous.get("contacts") or [])),
            "moved_norm": _moved_norm(new_state.get("ship"), previous.get("ship")),
            "speed_after": new_state.get("speed_knots"),
            "movement_reason_after": new_state.get("movement_reason"),
        }
        self._append(pending)
        self.pending = None

    def close(self, state=None):
        if state is not None:
            self._flush_pending(state)
        return self._finish_round()


def system_prompt(skill, game_prompt, tools, think, perception="ocr"):
    lines = [skill, "", game_prompt, "", "## 本机工具（每次只调用一个）"]
    for tool in tools:
        lines.append(f"- {tool['name']}: {tool.get('description', '')} "
                     f"参数 {json.dumps(tool.get('inputSchema', {}), ensure_ascii=False)}")
    lines.append("")
    lines.append(
        "每次先全面侦测画面：判断场景（战斗中/港口/结算/加载/菜单），把看到的一切"
        "（血量、敌舰数量与方位、距离、航向航速、起火/进水、鱼雷来袭、主炮与鱼雷装填、"
        "消耗品、岛屿/搁浅风险、点位、队友与飞机等）写进 detect；"
        "然后判断当前场景该做什么，只下发一个动作。"
    )
    lines.append(
        "只回复一个 JSON：{\"scene\": \"战斗中\", \"detect\": {\"hp\": \"63%\", "
        "\"敌人\": \"3 艘 11 点方向\"}, \"tool\": \"...\", \"args\": {...}, "
        "\"why\": \"...\"}，不要解释、不要 Markdown。"
    )
    return "\n".join(lines)


def bridge_log(text: str) -> None:
    """Mirror a short line into the bot's runtime log (console)."""
    try:
        bridge("POST", "/log", {"text": text})
    except Exception:
        pass


def _detect_brief(scene, detect):
    """One-line report of what the model says it sees this turn."""
    parts = []
    if scene:
        parts.append(f"场景={scene}")
    parts.extend(f"{key}={value}" for key, value in detect.items())
    return " · ".join(parts)[:280] or "模型未回报"


def _state_brief(state: dict) -> str:
    parts = []
    hp = state.get("health")
    if hp is not None:
        parts.append(f"HP {round(float(hp) * 100)}%")
    speed = state.get("speed_knots")
    if speed is not None:
        parts.append(f"{round(float(speed), 1)}kt")
    enemies = state.get("minimap_contacts")
    if enemies is not None:
        parts.append(f"敌舰 {len(enemies)}")
    distance = state.get("minimap_distance_km")
    if distance is not None:
        parts.append(f"最近 {round(float(distance), 1)}km")
    return " ".join(parts) or "状态读取中"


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
    trainer = TrainingLogger(perception=perception)
    last_state = None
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
            shot_bytes = None
            if perception == "vision":
                try:
                    shot_bytes, _ = bridge(
                        "GET", "/screenshot?view=full&max_width=1600")
                    image_b64 = base64.b64encode(shot_bytes).decode("ascii")
                except Exception:
                    pass
            last_state = state
            review = trainer.observe(state)
            if review:
                memory.episodes.append({
                    "at": time.strftime("%H:%M:%S"),
                    "state": {"round": review["round"], "turns": review["turns"]},
                    "thought": (f"对局复盘：{review['turns']} 轮，错误 {review['errors']} 次，"
                                f"触岸 {review['grounding']} 次，HP {review['hp_start']}→{review['hp_end']}，"
                                f"敌舰 {review['enemy_start']}→{review['enemy_end']}"),
                    "tool": "none", "args": {}, "why": "局末复盘",
                })
                memory.save()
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
            t_chat = time.time()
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
            model_latency_ms = round((time.time() - t_chat) * 1000)
            tool, args, why, thought, scene, detect = parse_action(reply)
            memory.record(state, tool, args, why, thought)
            operating = bool((state.get("ai") or {}).get("operate"))
            brief = _state_brief(state)
            observed = _detect_brief(scene, detect)
            if observed == "模型未回报" and brief != "状态读取中":
                observed = brief
            suggestion = f"{tool} {json.dumps(args, ensure_ascii=False)}".strip()
            if tool in {"none", "observe_state"} or not operating:
                # Observation only: never dispatch, but surface a short
                # analysis and the suggested action in the console log.
                trainer.log_turn(state, shot_bytes,
                                 {"tool": tool, "args": args, "why": why},
                                 {}, thought, model_latency_ms, think)
                line = (f"侦测({observed}) 建议: {suggestion} — {why}"
                        if tool not in {"none", "observe_state"}
                        else f"侦测({observed}) 等待 — {why}")
                bridge_log(line)
                log(f"{model} {line}"
                    + (f" [{thought[:60]}]" if thought else ""))
                time.sleep(1.2)
                continue
            result, _ = bridge("POST", f"/tools/{tool}", args)
            payload = json.loads(result or b"{}")
            ok = bool(payload.get("ok"))
            last_error = "" if ok else json.dumps(payload, ensure_ascii=False)
            trainer.log_turn(state, shot_bytes,
                             {"tool": tool, "args": args, "why": why},
                             payload, thought, model_latency_ms, think)
            status = "OK" if ok else "FAIL " + last_error
            line = f"侦测({observed}) 下发 {suggestion} → {status} — {why}"
            bridge_log(line)
            log(f"{model} {line}"
                + (f" [{thought[:60]}]" if thought else ""))
            if tool == "stop":
                break
            time.sleep(1.2)
        except Exception as error:  # noqa: BLE001
            last_error = str(error)
            log(f"{model} 失败: {error}")
            model_index += 1
            time.sleep(2.0)
    review = trainer.close(last_state)
    if review:
        memory.episodes.append({
            "at": time.strftime("%H:%M:%S"),
            "state": {"round": review["round"], "turns": review["turns"]},
            "thought": (f"对局复盘：{review['turns']} 轮，错误 {review['errors']} 次，"
                        f"触岸 {review['grounding']} 次，HP {review['hp_start']}→{review['hp_end']}"),
            "tool": "none", "args": {}, "why": "局末复盘",
        })
        memory.save()
    try:
        STATE_PATH.unlink(missing_ok=True)
    except OSError:
        pass
    log("AI 操作员退出")
    return 0


if __name__ == "__main__":
    sys.exit(main())
