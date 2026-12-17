"""Local HTTP control panel for the World of Warships automation runner."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import base64
import json
import logging
import os
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.error
import urllib.request
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import yaml

from core import updater
from core import telemetry
from core.calibration import CalibrationStore
from core.launcher import launcher_statuses, normalize_launch_client, last_launch_client, remember_launch_client
from core.window import find_game_window
from web_workflow import WebCalibrationWorkflow, game_status

logger = logging.getLogger("control")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "frontend"
DATA_DIR = BASE_DIR / "data"
DB_PATH = Path(os.environ.get("WOWS_CONTROL_DB", DATA_DIR / "control_panel.db"))
STATE_PATH = DATA_DIR / "runtime_state.json"
STOP_PATH = DATA_DIR / "stop.request"
PAUSE_PATH = DATA_DIR / "pause.request"
RESUME_PATH = DATA_DIR / "resume.request"
RUNNER_PID_PATH = DATA_DIR / "runner.pid"
LOG_PATH = DATA_DIR / "runtime.log"
CUSTOM_SHIP_PATH = DATA_DIR / "custom_ship.json"
CUSTOM_SHIP_PRESETS_PATH = DATA_DIR / "custom_ship_presets.json"
AI_SESSION_PATH = DATA_DIR / "ai_session.json"
AI_CONFIG_PATH = DATA_DIR / "ai_config.json"
AI_DEFAULT_PORT = int(os.environ.get("WOWS_AI_PORT", "8898"))
AI_OPERATOR_STATE = DATA_DIR / "ai_operator.json"
AI_OPERATOR_STOP = DATA_DIR / "ai_operator.stop"
AI_OPERATOR_LOG = DATA_DIR / "ai_operator.log"
AI_PRESET = {
    "name": "DeepSeek Harness",
    "api_url": "http://127.0.0.1:8080/v1",
    "api_key": "local",
    "models": [],
}
AI_SAMPLE_DIR = BASE_DIR / "assets" / "ai_samples"
LOCAL_MODEL_NAME = "qwen2.5vl:7b"
LOCAL_MODEL_URL = "http://127.0.0.1:11434/v1"
LOCAL_MODEL_STATE = DATA_DIR / "ai_local_model.json"
LOCAL_MODEL_LOCK = threading.Lock()
AI_TURNS_PATH = DATA_DIR / "ai_turns.jsonl"
AI_SHOTS_DIR = DATA_DIR / "ai_shots"
AI_DATASET_PATH = DATA_DIR / "ai_dataset_llamafactory.jsonl"
AI_MEMORY_PATH = DATA_DIR / "ai_memory.json"
AI_REPORT_DIR = DATA_DIR / "reports"
AUTO_UPDATE_LOCK = threading.Lock()
AUTO_UPDATE_STATE: dict = {"started": False, "result": None}


def start_auto_update() -> bool:
    with AUTO_UPDATE_LOCK:
        if AUTO_UPDATE_STATE["started"]:
            return False
        AUTO_UPDATE_STATE["started"] = True
        AUTO_UPDATE_STATE["result"] = None

    def run():
        try:
            AUTO_UPDATE_STATE["result"] = updater.apply_update()
        except Exception as error:  # noqa: BLE001
            AUTO_UPDATE_STATE["result"] = {"ok": False, "error": str(error)}
        finally:
            with AUTO_UPDATE_LOCK:
                AUTO_UPDATE_STATE["started"] = False

    threading.Thread(target=run, name="auto-update", daemon=True).start()
    return True


def load_ai_config() -> dict:
    try:
        data = json.loads(AI_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    models = data.get("models", [])
    if isinstance(models, str):
        models = [item.strip() for item in models.replace("，", ",").split(",")]
    if not isinstance(models, list):
        models = []
    perception = str(data.get("perception") or "ocr").strip().lower()
    return {
        "observe": bool(data.get("observe", False)),
        "operate": bool(data.get("operate", False)),
        "perception": perception if perception in {"ocr", "vision"} else "ocr",
        "api_url": str(data.get("api_url") or AI_PRESET["api_url"]).strip(),
        "api_key": str(data.get("api_key") or AI_PRESET["api_key"]).strip(),
        "models": [str(item).strip()[:80] for item in models if str(item).strip()][:8],
    }


def save_ai_config(patch: dict) -> dict:
    config = load_ai_config()
    config.update({key: value for key, value in patch.items() if value is not None})
    config["operate"] = bool(config["observe"] and config["operate"])
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        temp = AI_CONFIG_PATH.with_suffix(".tmp")
        temp.write_text(json.dumps(config), encoding="utf-8")
        temp.replace(AI_CONFIG_PATH)
    except OSError:
        logger.debug("AI 配置写入失败", exc_info=True)
    return config


def public_ai_config(config: dict | None = None) -> dict:
    config = load_ai_config() if config is None else config
    return {
        "observe": config["observe"],
        "operate": config["operate"],
        "perception": config["perception"],
        "api_url": config["api_url"],
        "api_key_set": bool(config["api_key"]),
        "models": config["models"],
    }


def _ai_session_file() -> dict:
    try:
        data = json.loads(AI_SESSION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _ai_request(method: str, path: str, payload: dict | None = None,
                timeout: float = 1.5):
    session = _ai_session_file()
    port, token = session.get("port"), session.get("token")
    if not isinstance(port, int) or not token:
        raise RuntimeError("ai bridge is not running")
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=body, method=method,
        headers={"Content-Type": "application/json", "X-AI-Token": str(token)},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
        return raw, response.headers.get("Content-Type", "")


def ai_status() -> dict:
    config = load_ai_config()
    session = _ai_session_file()
    status = {"configured": public_ai_config(config), "running": bool(session),
              "connected": False,
              "endpoint": f"http://127.0.0.1:{session.get('port')}" if session.get("port") else "",
              "ai": None, "error": "", "operator": operator_status(),
              "local_model": local_model_status(),
              "dataset": dataset_status()}
    if not session:
        return status
    try:
        raw, _ = _ai_request("GET", "/state", timeout=1.0)
        status["connected"] = True
        status["ai"] = json.loads(raw or b"{}")
    except (OSError, ValueError, RuntimeError, urllib.error.URLError) as error:
        status["error"] = str(error)
    return status


def ai_set_modes(observe: bool, operate: bool) -> dict:
    config = save_ai_config({"observe": bool(observe),
                             "operate": bool(observe and operate)})
    if _ai_session_file():
        try:
            _ai_request("POST", "/mode", {"observe": config["observe"],
                                          "operate": config["operate"]})
        except (OSError, RuntimeError, urllib.error.URLError) as error:
            logger.warning("AI 模式转发失败: %s", error)
    if os.environ.get("WOWS_AI_OPERATOR_DISABLE") != "1":
        try:
            if config["observe"] or config["operate"]:
                # Observation also runs the operator so the console log shows
                # one short analysis + suggested action per turn.
                result = operator_start()
                if config["operate"]:
                    _ai_log_note("AI 操作已开启：操作员接管驾驶，确定性 OCR 驾驶停用")
                else:
                    _ai_log_note("AI 观察已开启：每轮输出简短分析与建议，不接管驾驶")
                logger.info("AI 操作员启动: observe=%s operate=%s model=%s",
                            config["observe"], config["operate"],
                            result.get("model", ""))
            else:
                operator_stop()
                _ai_log_note("AI 已关闭：交回确定性驾驶")
        except ValueError as error:
            logger.warning("内置 AI 启动失败: %s", error)
    return ai_status()


def _ai_log_note(text: str) -> None:
    """Mirror a console-side AI notice into the running bot's log."""
    try:
        _ai_request("POST", "/log", {"text": text})
    except (OSError, RuntimeError, urllib.error.URLError):
        logger.debug("AI 日志转发失败", exc_info=True)


def ai_update_config(payload: dict) -> dict:
    models = payload.get("models", [])
    if isinstance(models, str):
        models = [item.strip() for item in models.replace("，", ",").split(",")]
    if not isinstance(models, list):
        raise ValueError("models must be a list or comma-separated string")
    models = [str(item).strip()[:80] for item in models if str(item).strip()][:8]
    api_url = str(payload.get("api_url", "") or "").strip()[:500]
    patch = {"api_url": api_url, "models": models}
    perception = str(payload.get("perception") or "").strip().lower()
    if perception in {"ocr", "vision"}:
        patch["perception"] = perception
    if payload.get("api_key") is not None:
        patch["api_key"] = str(payload.get("api_key") or "").strip()[:500]
    save_ai_config(patch)
    return ai_status()


def ai_list_models(api_url: str, api_key: str = "") -> list[str]:
    api_url = str(api_url or "").strip().rstrip("/")
    if not api_url:
        raise ValueError("api_url required")
    request = urllib.request.Request(
        f"{api_url}/models",
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
    )
    with urllib.request.urlopen(request, timeout=6) as response:
        data = json.loads(response.read() or b"{}")
    items = data.get("data", data if isinstance(data, list) else [])
    names = []
    for item in items if isinstance(items, list) else []:
        name = item.get("id") if isinstance(item, dict) else item
        if isinstance(name, str) and name.strip():
            names.append(name.strip()[:80])
    return names[:40]


def ai_check_connectivity() -> dict:
    config = load_ai_config()
    started = time.time()

    def failed(detail: str) -> dict:
        return {"ok": False, "api_url": config["api_url"],
                "latency_ms": round((time.time() - started) * 1000),
                "error": detail, "configured_models": config["models"]}

    try:
        names = ai_list_models(config["api_url"], config["api_key"])
    except urllib.error.HTTPError as error:
        if error.code not in {404, 405, 501}:
            return failed(_http_error_text(error))
        # Gateways often expose only /chat/completions; verify with a ping.
        try:
            reply = _ai_chat([{"role": "user", "content": "只回复 OK"}],
                             timeout=20.0, max_tokens=8)
        except Exception as ping_error:  # noqa: BLE001
            return failed(str(ping_error))
        if not config["models"]:
            return failed("网关不支持 /models，且未填写模型名称")
        return {"ok": True, "api_url": config["api_url"],
                "latency_ms": round((time.time() - started) * 1000),
                "models": [], "configured_models": config["models"],
                "via": "chat", "note": f"网关不提供 /models，已用对话接口验证：{reply[:40]}"}
    except (OSError, ValueError, urllib.error.URLError) as error:
        return failed(str(error))
    if names and not config["models"]:
        config = save_ai_config({"models": names[:8]})
    if not names and config["models"]:
        # An empty model list can hide quota/auth failures; verify with chat.
        try:
            reply = _ai_chat([{"role": "user", "content": "只回复 OK"}],
                             timeout=20.0, max_tokens=8)
        except Exception as ping_error:  # noqa: BLE001
            return failed(str(ping_error))
        return {"ok": True, "api_url": config["api_url"],
                "latency_ms": round((time.time() - started) * 1000),
                "models": [], "configured_models": config["models"],
                "via": "chat", "note": f"/models 为空，已用对话接口验证：{reply[:40]}"}
    return {"ok": True, "api_url": config["api_url"],
            "latency_ms": round((time.time() - started) * 1000),
            # Report the model actually in use; the full gateway catalogue is
            # only useful while no model has been chosen yet.
            "models": list(config["models"]) if config["models"] else names[:8],
            "configured_models": config["models"],
            "via": "models"}


def _http_error_text(error) -> str:
    try:
        raw = error.read()
    except Exception:
        raw = b""
    body = ""
    for encoding in ("utf-8", "gb18030", "latin-1"):
        try:
            body = raw.decode(encoding)[:300]
            break
        except UnicodeDecodeError:
            continue
    return f"HTTP {getattr(error, 'code', '?')}: {body or getattr(error, 'reason', '')}"


def _ai_chat(messages: list, timeout: float = 60.0, max_tokens: int = 1600) -> str:
    config = load_ai_config()
    if not config["api_url"] or not config["models"]:
        raise ValueError("请先填写接口地址和模型名称")
    request = urllib.request.Request(
        f"{config['api_url'].rstrip('/')}/chat/completions",
        data=json.dumps({"model": config["models"][0], "messages": messages,
                         "temperature": 0.1, "max_tokens": max_tokens}).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {config['api_key']}"} if config["api_key"] else {},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        raise ValueError(_http_error_text(error)) from error
    message = (data.get("choices") or [{}])[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content
                          if isinstance(part, dict))
    return str(content or "")


AI_TOOL_ALIASES = {
    "fire_weapon": "fire", "fire_main": "fire", "fire_guns": "fire",
    "main_guns": "fire", "shoot": "fire", "attack": "fire",
    "move": "drive", "drive_forward": "drive", "steer": "drive",
    "throttle": "drive", "navigate": "drive",
    "launch_torpedo": "fire_torpedo", "torpedo": "fire_torpedo",
    "torpedo_launch": "fire_torpedo", "launch_torpedoes": "fire_torpedo",
    "lock_target": "lock", "target_lock": "lock",
    "wait": "none", "idle": "none", "observe": "none",
}


def _normalize_ai_tool(name: str) -> str:
    key = str(name or "").strip().lower()
    return AI_TOOL_ALIASES.get(key, key)


def _ai_chat_retry(messages: list, max_tokens: int = 2000,
                   timeout: float = 90.0) -> str:
    """Reasoning models can exhaust the budget before emitting content."""
    reply = _ai_chat(messages, timeout=timeout, max_tokens=max_tokens)
    if not reply.strip():
        reply = _ai_chat(messages, timeout=timeout,
                         max_tokens=min(8000, max_tokens * 2))
    return reply


def _parse_ai_json(text: str) -> dict:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("未返回 JSON")
    data = json.loads(cleaned[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("JSON 不是对象")
    return data


def _sample_image_bytes(name: str) -> bytes | None:
    path = AI_SAMPLE_DIR / name
    try:
        return path.read_bytes()
    except OSError:
        return None


def ai_vision_test() -> dict:
    config = load_ai_config()
    if not config["api_url"] or not config["models"]:
        return {"ok": False, "error": "请先填写接口地址和模型名称",
                "vision": None, "decision": None}
    live = None
    try:
        raw, content_type = _ai_request("GET", "/screenshot?view=full&max_width=1280",
                                        timeout=2.0)
        if raw and (content_type.startswith("image/") or raw[:2] == b"\xff\xd8"):
            live = raw
    except (OSError, RuntimeError, urllib.error.URLError):
        pass
    image = live or _sample_image_bytes("battle.jpg")
    source = "live" if live else "battle_sample"
    vision = {"ok": False, "raw": "", "parsed": None, "latency_ms": None,
              "expected_scene": "battle", "image_source": source}
    if image:
        encoded = base64.b64encode(image).decode("ascii")
        prompt = (
            "这是《战舰世界》的截图。只输出一个 JSON，不要解释："
            '{"scene":"battle|port|results|unknown","mode":"coop|random|asymmetric|unknown",'
            '"own_ship_visible":true,"enemy_visible":true,"confidence":0.0}'
        )
        started = time.time()
        try:
            reply = _ai_chat_retry([
                {"role": "system", "content": "你是战舰世界画面识别器，只输出严格 JSON。"},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{encoded}"}},
                ]},
            ], max_tokens=4000, timeout=240.0)
            vision["latency_ms"] = round((time.time() - started) * 1000)
            vision["raw"] = reply[:600]
            vision["parsed"] = _parse_ai_json(reply)
            scene = str(vision["parsed"].get("scene", "")).lower()
            vision["ok"] = scene in {"battle", "port", "results", "unknown"}
        except Exception as error:  # noqa: BLE001
            vision["raw"] = str(error)[:600]
    decision = {"ok": False, "raw": "", "parsed": None, "latency_ms": None}
    state = {
        "in_battle": True, "health": 0.55, "speed_knots": 22.0,
        "ship": [0.42, 0.55], "heading": [1.0, 0.0],
        "minimap_contacts": [{"kind": "enemy", "position": [0.55, 0.58]}],
        "minimap_distance_km": 5.2, "island_distance": 0.18, "reload_ready": True,
    }
    tools = ["drive", "aim_relative", "select_weapon", "fire", "fire_torpedo",
             "lock", "consumable", "stop", "none"]
    tool_hints = ("drive{throttle,rudder,hold_ms}; aim_relative{dx,dy}; "
                  "select_weapon{weapon:\"main\"|\"torpedo\"}; fire{}; "
                  "fire_torpedo{}; lock{}; consumable{slot:r|t|u|y}; stop{}; none{}")
    required_args = {"drive": {"throttle", "rudder"}, "aim_relative": {"dx", "dy"},
                     "select_weapon": {"weapon"}, "consumable": {"slot"}}
    started = time.time()
    reply = None
    try:
        reply = _ai_chat_retry([
            {"role": "system", "content": "你是战舰世界操作员，只输出严格 JSON 动作。"},
            {"role": "user", "content": (
                f"当前状态 {json.dumps(state, ensure_ascii=False)}。"
                f"只输出一个动作 JSON：{{\"tool\":\"...\",\"args\":{{}},\"why\":\"...\"}}；"
                f"tool 必须严格是以下之一，不许自创名字：{', '.join(tools)}。"
                f"参数必须使用这里的字段名：{tool_hints}。")},
        ], max_tokens=6000, timeout=240.0)
        decision["latency_ms"] = round((time.time() - started) * 1000)
        decision["raw"] = reply[:600]
        parsed = _parse_ai_json(reply)
        tool = _normalize_ai_tool(parsed.get("tool", ""))
        parsed["tool"] = tool
        decision["parsed"] = parsed
        args = parsed.get("args", {})
        needed = required_args.get(tool, set())
        decision["ok"] = (tool in tools and isinstance(args, dict)
                          and needed <= set(args))
    except Exception as error:  # noqa: BLE001
        decision["raw"] = (str(reply)[:600] if reply else "") or str(error)[:600]
        decision["error"] = str(error)[:300]
    return {"ok": bool(vision["ok"] and decision["ok"]), "model": config["models"][0],
            "api_url": config["api_url"], "vision": vision, "decision": decision}


def _local_model_write(state: dict) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        LOCAL_MODEL_STATE.write_text(json.dumps(state, ensure_ascii=False),
                                     encoding="utf-8")
    except OSError:
        pass


def local_model_status() -> dict:
    try:
        data = json.loads(LOCAL_MODEL_STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return {"model": LOCAL_MODEL_NAME, "installed": bool(data.get("installed")),
            "running": bool(data.get("running")), "phase": data.get("phase", "idle"),
            "detail": data.get("detail", ""), "log_tail": data.get("log_tail", "")}


def _run_hidden(args, timeout=900):
    flags = 0x08000000 if os.name == "nt" else 0
    return subprocess.run(args, capture_output=True, text=True,
                          timeout=timeout, creationflags=flags)


def _install_ollama(state):
    if shutil.which("ollama"):
        return True
    state.update(phase="install", detail="正在安装 Ollama…")
    _local_model_write(state)
    try:
        result = _run_hidden(["winget", "install", "--id", "Ollama.Ollama", "-e",
                              "--silent", "--accept-package-agreements",
                              "--accept-source-agreements"], timeout=600)
        if result.returncode == 0:
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        installer = DATA_DIR / "OllamaSetup.exe"
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://ollama.com/download/OllamaSetup.exe", installer)
        result = _run_hidden([str(installer), "/S"], timeout=600)
        return result.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _start_ollama(state):
    import socket
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=1.0):
            return True
    except OSError:
        pass
    flags = 0x08000000 if os.name == "nt" else 0
    try:
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=flags)
    except OSError:
        return False
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", 11434), timeout=1.0):
                return True
        except OSError:
            time.sleep(1.0)
    return False


def start_local_model_install() -> dict:
    status = local_model_status()
    if status["phase"] in {"install", "pull"}:
        return {"ok": True, **status}
    with LOCAL_MODEL_LOCK:
        state = {"model": LOCAL_MODEL_NAME, "installed": status["installed"],
                 "running": True, "phase": "install", "detail": "准备安装…",
                 "log_tail": "", "updated": time.time()}
        _local_model_write(state)

    def run():
        lines = []

        def note(detail):
            state["detail"] = detail
            state["updated"] = time.time()
            state["log_tail"] = "\n".join(lines[-12:])
            _local_model_write(state)

        try:
            if not _install_ollama(state):
                state.update(running=False, phase="error",
                             detail="Ollama 安装失败，请手动安装后重试")
                _local_model_write(state)
                return
            note("Ollama 已安装，启动服务…")
            if not _start_ollama(state):
                state.update(running=False, phase="error", detail="Ollama 服务启动失败")
                _local_model_write(state)
                return
            note(f"开始下载模型 {LOCAL_MODEL_NAME}（约 5GB）…")
            state["phase"] = "pull"
            _local_model_write(state)
            flags = 0x08000000 if os.name == "nt" else 0
            proc = subprocess.Popen(["ollama", "pull", LOCAL_MODEL_NAME],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace",
                                    creationflags=flags)
            for line in proc.stdout or []:
                line = line.strip()
                if line:
                    lines.append(line)
                    note(line[:200])
            if proc.wait() != 0:
                state.update(running=False, phase="error", detail="模型下载失败")
                _local_model_write(state)
                return
            save_ai_config({"api_url": LOCAL_MODEL_URL, "api_key": "ollama",
                            "models": [LOCAL_MODEL_NAME]})
            state.update(running=False, phase="done", installed=True,
                         detail=f"已就绪：{LOCAL_MODEL_URL} · {LOCAL_MODEL_NAME}")
            _local_model_write(state)
        except Exception as error:  # noqa: BLE001
            state.update(running=False, phase="error", detail=str(error)[:300])
            _local_model_write(state)

    threading.Thread(target=run, name="local-vlm-install", daemon=True).start()
    return {"ok": True, "started": True, **local_model_status()}


def _count_lines(path: Path) -> int:
    try:
        return sum(1 for _ in path.open("r", encoding="utf-8", errors="replace"))
    except OSError:
        return 0


def dataset_status() -> dict:
    return {
        "turns": _count_lines(AI_TURNS_PATH),
        "shots": len(list(AI_SHOTS_DIR.glob("*.jpg"))) if AI_SHOTS_DIR.exists() else 0,
        "dataset": _count_lines(AI_DATASET_PATH),
        "dataset_path": str(AI_DATASET_PATH),
    }


def export_dataset() -> dict:
    flags = 0x08000000 if os.name == "nt" else 0
    try:
        result = subprocess.run(
            [sys.executable, str(BASE_DIR / "tools" / "ai_export_dataset.py")],
            capture_output=True, text=True, timeout=180,
            creationflags=flags, cwd=str(BASE_DIR))
    except (OSError, subprocess.SubprocessError) as error:
        return {"ok": False, "error": str(error)[:300]}
    line = (result.stdout or "").strip().splitlines()[-1:] or [""]
    count = 0
    if line and line[0].startswith("exported="):
        try:
            count = int(line[0].split()[0].split("=", 1)[1])
        except (IndexError, ValueError):
            count = 0
    return {"ok": result.returncode == 0, "count": count,
            "output": str(AI_DATASET_PATH),
            "log": ((result.stdout or "") + (result.stderr or ""))[-800:]}


def _compact_turn(record):
    state = record.get("state") or {}
    keep = {key: state.get(key) for key in (
        "health", "speed_knots", "ship", "heading", "island_distance",
        "minimap_distance_km", "target_distance_km", "movement_reason",
        "inside_capture_point", "capture_zone_label", "reload_ready",
        "torpedoes_incoming") if key in state}
    keep["enemies"] = len(state.get("contacts") or [])
    return {"round": record.get("round"), "turn": record.get("turn"),
            "ts": record.get("ts"), "perception": record.get("perception"),
            "state": keep, "action": record.get("action"),
            "tool_response": record.get("tool_response"),
            "result": record.get("result")}


def _report_image(source: Path) -> bytes | None:
    try:
        image = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8),
                             cv2.IMREAD_COLOR)
        if image is None:
            return None
        height, width = image.shape[:2]
        if width > 800:
            image = cv2.resize(image, (800, max(1, round(height * 800 / width))),
                               interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        return encoded.tobytes() if ok else None
    except OSError:
        return None


def build_match_report(max_turns=500, max_shots=10, max_mb=15) -> dict:
    """Package local review data for a user to attach to feedback manually."""
    import zipfile
    AI_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = AI_REPORT_DIR / f"wows_report_{stamp}.zip"
    config = load_ai_config()
    public_config = {k: v for k, v in public_ai_config(config).items()
                     if k != "api_key"}
    reviews, turns, shots = [], [], []
    try:
        lines = AI_TURNS_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    latest_run = ""
    for record in reversed(records):
        if record.get("run_id"):
            latest_run = str(record["run_id"])
            break
    if latest_run:
        records = [item for item in records if str(item.get("run_id") or "") == latest_run]
    for record in records[-max_turns:]:
        (reviews if record.get("type") == "review" else turns).append(record)
        shot = record.get("screenshot")
        if shot and len(shots) < max_shots:
            shots.append(shot)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_id": latest_run,
        "version": updater.local_version(),
        "config": public_config,
        "local_model": local_model_status(),
        "dataset": dataset_status(),
        "reviews": reviews[-50:],
        "turns": len(turns),
        "note": "不会主动搜集；仅在用户点击提交时上传本次运行的精简报告。",
    }
    included, total = 0, 0
    limit = max_mb * 1024 * 1024
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
        compact = [_compact_turn(item) for item in turns]
        archive.writestr("turns.jsonl",
                         chr(10).join(json.dumps(item, ensure_ascii=False) for item in compact))
        try:
            archive.writestr("memory.json", AI_MEMORY_PATH.read_text(encoding="utf-8"))
        except OSError:
            pass
        for shot in shots:
            source = (Path(shot) if Path(shot).is_absolute() else BASE_DIR / shot)
            if not source.exists():
                continue
            payload = _report_image(source)
            if not payload:
                continue
            if total + len(payload) > limit:
                break
            archive.writestr(f"shots/{included + 1:02d}.jpg", payload)
            total += len(payload)
            included += 1
    size_mb = round(path.stat().st_size / 1024 / 1024, 2)
    return {"ok": True, "path": str(path), "size_mb": size_mb,
            "screenshots": included, "turns": len(turns),
            "note": "报告仅在本机生成，可手动附加到反馈中"}


def submit_match_report() -> dict:
    report = build_match_report()
    if not report.get("ok"):
        return report
    url = (os.environ.get("WOWS_REPORT_URL", "").strip()
           or "https://aimemo.online/wows-telemetry/report")
    try:
        data = Path(report["path"]).read_bytes()
        request = urllib.request.Request(
            url, data=data, method="POST",
            headers={"Content-Type": "application/zip",
                     "X-Report-Version": updater.local_version()},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            answer = json.loads(response.read() or b"{}")
        report.update(uploaded=True, server=url, server_id=answer.get("id", ""))
    except Exception as error:  # noqa: BLE001
        report.update(uploaded=False, server=url, error=str(error)[:300])
    report["note"] = ("已上传最近一次运行报告，用于 bug 排查与训练" if report.get("uploaded")
                      else "上传失败，报告已保留在本机，可手动附加到反馈")
    return report


def cleanup_run_records(run_id: str) -> dict:
    """Delete this run's local turns and screenshots when the project exits."""
    if not run_id:
        return {"removed_turns": 0, "removed_shots": 0}
    try:
        lines = AI_TURNS_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    keep, removed_shots = [], []
    removed = 0
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            keep.append(line)
            continue
        if str(record.get("run_id") or "") == str(run_id):
            removed += 1
            shot = record.get("screenshot")
            if shot:
                removed_shots.append(shot)
        else:
            keep.append(line)
    try:
        AI_TURNS_PATH.write_text(chr(10).join(keep) + (chr(10) if keep else ""),
                                 encoding="utf-8")
    except OSError:
        pass
    deleted = 0
    for shot in removed_shots:
        path = Path(shot) if Path(shot).is_absolute() else BASE_DIR / shot
        try:
            path.unlink(missing_ok=True)
            deleted += 1
        except OSError:
            pass
    return {"removed_turns": removed, "removed_shots": deleted}


def operator_status() -> dict:
    try:
        data = json.loads(AI_OPERATOR_STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"running": False, "pid": None, "model": "", "updated": None,
                "log_tail": ""}
    updated = float(data.get("updated") or 0)
    running = bool(data.get("pid")) and (time.time() - updated) < 15
    tail = ""
    try:
        lines = AI_OPERATOR_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = "\n".join(lines[-12:])
    except OSError:
        pass
    return {"running": running, "pid": data.get("pid"), "model": data.get("model", ""),
            "updated": updated or None, "log_tail": tail}


def operator_start() -> dict:
    status = operator_status()
    if status["running"]:
        return {"ok": True, **status}
    config = load_ai_config()
    if not config["models"] and config["api_url"]:
        try:
            names = ai_list_models(config["api_url"], config["api_key"])[:8]
        except (OSError, ValueError, urllib.error.URLError) as error:
            raise ValueError(f"无法从 {config['api_url']} 读取模型列表: {error}")
        if names:
            config = save_ai_config({"models": names})
    if not config["api_url"] or not config["models"]:
        raise ValueError("请先填写 AI 接口地址和至少一个模型名称")
    AI_OPERATOR_STOP.unlink(missing_ok=True)
    log = open(AI_OPERATOR_LOG, "a", encoding="utf-8", buffering=1)
    flags = 0x08000000 if os.name == "nt" else 0
    process = subprocess.Popen(
        [sys.executable, str(BASE_DIR / "tools" / "ai_operator.py")],
        cwd=str(BASE_DIR), env=os.environ.copy(),
        stdout=log, stderr=subprocess.STDOUT,
        creationflags=flags,
    )
    try:
        AI_OPERATOR_STATE.write_text(json.dumps({
            "pid": process.pid, "model": config["models"][0],
            "started": time.time(), "updated": time.time(),
        }), encoding="utf-8")
    except OSError:
        pass
    return {"ok": True, "pid": process.pid, "running": True,
            "model": config["models"][0], "log_tail": ""}


def operator_stop() -> dict:
    AI_OPERATOR_STOP.write_text("stop", encoding="utf-8")
    status = operator_status()
    pid = status.get("pid")
    deadline = time.time() + 3.0
    while time.time() < deadline and operator_status()["running"]:
        time.sleep(0.2)
    if pid and operator_status()["running"] and os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                       capture_output=True, check=False,
                       creationflags=0x08000000)
    try:
        AI_OPERATOR_STATE.unlink(missing_ok=True)
    except OSError:
        pass
    return {"ok": True, "running": False}
SCREENSHOT_ROOT = BASE_DIR / "runtime" / "screenshots"
SCREENSHOT_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
CUSTOM_SHIP_LOCK = threading.Lock()
MODES = {
    "cooperative": "联合作战",
    "asymmetric": "非对称作战",
}
SUPPORTED_SHIPS = ("pommern", "napoli")
CUSTOM_SHIP_KEY = "custom"
RESOURCES = (
    "credits",
    "ship_xp",
    "commander_xp",
    "coal",
    "steel",
    "doubloons",
    "free_xp",
    "elite_xp",
)


class ElevationRequiredError(RuntimeError):
    """The verified game process has a higher Windows integrity level."""


class _TOKEN_ELEVATION(ctypes.Structure):
    _fields_ = (("TokenIsElevated", ctypes.wintypes.DWORD),)


def current_process_is_elevated() -> bool:
    if os.name != "nt":
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return False


def process_is_elevated(process_id: int) -> bool | None:
    """Return a process elevation flag, or ``None`` when it cannot be read."""
    if os.name != "nt" or not process_id:
        return False
    process_handle = 0
    token_handle = ctypes.wintypes.HANDLE()
    try:
        kernel32 = ctypes.windll.kernel32
        advapi32 = ctypes.windll.advapi32
        open_process = kernel32.OpenProcess
        open_process.argtypes = (
            ctypes.wintypes.DWORD,
            ctypes.wintypes.BOOL,
            ctypes.wintypes.DWORD,
        )
        open_process.restype = ctypes.wintypes.HANDLE
        process_handle = open_process(
            0x1000,  # PROCESS_QUERY_LIMITED_INFORMATION
            False,
            int(process_id),
        )
        if not process_handle:
            return None
        if not advapi32.OpenProcessToken(
            process_handle,
            0x0008,  # TOKEN_QUERY
            ctypes.byref(token_handle),
        ):
            return None
        elevation = _TOKEN_ELEVATION()
        returned = ctypes.wintypes.DWORD()
        if not advapi32.GetTokenInformation(
            token_handle,
            20,  # TokenElevation
            ctypes.byref(elevation),
            ctypes.sizeof(elevation),
            ctypes.byref(returned),
        ):
            return None
        return bool(elevation.TokenIsElevated)
    except (AttributeError, OSError, ValueError):
        return None
    finally:
        try:
            if token_handle.value:
                ctypes.windll.kernel32.CloseHandle(token_handle)
            if process_handle:
                ctypes.windll.kernel32.CloseHandle(process_handle)
        except (AttributeError, OSError):
            pass


def running_game_requires_elevation(
    *,
    window_finder=find_game_window,
    elevation_reader=process_is_elevated,
) -> bool:
    """Only flag a confirmed integrity mismatch with the verified game HWND."""
    if os.name != "nt" or current_process_is_elevated():
        return False
    windows = window_finder()
    if not windows:
        return False
    hwnd, _title, rect = max(
        windows,
        key=lambda item: max(0, item[2][2] - item[2][0])
        * max(0, item[2][3] - item[2][1]),
    )
    process_id = ctypes.wintypes.DWORD()
    user32 = ctypes.windll.user32
    get_thread_window = user32.GetWindowThreadProcessId
    # Without explicit argtypes the 64-bit HWND would be truncated to 32 bits.
    get_thread_window.argtypes = (
        ctypes.wintypes.HWND,
        ctypes.POINTER(ctypes.wintypes.DWORD),
    )
    get_thread_window.restype = ctypes.wintypes.DWORD
    get_thread_window(int(hwnd), ctypes.byref(process_id))
    return elevation_reader(int(process_id.value or 0)) is True


def request_elevated_control_server() -> bool:
    """Launch one elevated replacement after a confirmed input mismatch."""
    if os.name != "nt" or current_process_is_elevated():
        return False
    shell32 = ctypes.windll.shell32
    execute = shell32.ShellExecuteW
    execute.argtypes = (
        ctypes.wintypes.HWND,
        ctypes.wintypes.LPCWSTR,
        ctypes.wintypes.LPCWSTR,
        ctypes.wintypes.LPCWSTR,
        ctypes.wintypes.LPCWSTR,
        ctypes.c_int,
    )
    execute.restype = ctypes.wintypes.HINSTANCE
    script = str(Path(__file__).resolve())
    arguments = subprocess.list2cmdline(
        [script, "--no-browser", "--wait-for-port"]
    )
    result = execute(
        None,
        "runas",
        sys.executable,
        arguments,
        str(BASE_DIR),
        0,  # SW_HIDE; the browser is the user-facing console.
    )
    if int(result) <= 32:
        raise OSError("控制台需要管理员权限才能向当前游戏发送输入；请允许 UAC 提示")
    return True


def ensure_elevated_control_server() -> bool:
    """Run normally by default; keep explicit forced elevation for recovery."""
    if os.name != "nt" or os.environ.get("WOWS_PANEL_FORCE_ELEVATION") != "1":
        return True
    if current_process_is_elevated():
        return True
    return not request_elevated_control_server()


def run_flag(payload, key):
    value = payload.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"{key} 必须是 JSON 布尔值")
    return value


WINDOW_MODES = frozenset({"original", "max", "fixed1080"})
FIXED_WINDOW_SIZES = {"fixed1080": "1920x1080"}


def resolve_window_mode(payload):
    """Read the console's game-window policy, keeping the old boolean form."""
    mode = str(payload.get("window_mode", "") or "").strip().lower()
    if not mode:
        mode = "max" if run_flag(payload, "maximize_window") else "original"
    if mode == "fixed720":
        # The 1280x720 preset was removed; keep old saved tasks resumable.
        mode = "fixed1080"
    if mode not in WINDOW_MODES:
        raise ValueError("未知的游戏窗口模式")
    return mode


def window_mode_env(mode):
    """Translate the console policy into the worker's window environment."""
    return {
        "WOWS_MAXIMIZE_WINDOW": "1" if mode == "max" else "0",
        "WOWS_WINDOW_SIZE": FIXED_WINDOW_SIZES.get(mode, ""),
    }


def validate_custom_ship(payload, *, allow_empty_name=False):
    name = str(payload.get("custom_ship_name", "")).strip()
    if (
        (not name and not allow_empty_name)
        or len(name) > 64
        or any(character in name for character in "\r\n\t")
    ):
        raise ValueError("请输入完整的舰船名称（最多 64 个字符）")
    try:
        secondary_range = float(payload.get("custom_secondary_range", 0))
    except (TypeError, ValueError) as error:
        raise ValueError("副炮射程必须是数字") from error
    if not 1.0 <= secondary_range <= 30.0:
        raise ValueError("副炮射程必须在 1.0 到 30.0 km 之间")
    return name, secondary_range


def load_custom_ship():
    try:
        payload = json.loads(CUSTOM_SHIP_PATH.read_text(encoding="utf-8"))
        name, secondary_range = validate_custom_ship(
            payload,
            allow_empty_name=True,
        )
        return {"name": name, "secondary_range": secondary_range}
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {"name": "", "secondary_range": 10.0}


def save_custom_ship(name, secondary_range):
    with CUSTOM_SHIP_LOCK:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        temporary = CUSTOM_SHIP_PATH.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "custom_ship_name": name,
                    "custom_secondary_range": secondary_range,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary.replace(CUSTOM_SHIP_PATH)


def load_custom_ship_presets():
    """Load reusable custom-ship choices without trusting persisted JSON."""
    try:
        payload = json.loads(CUSTOM_SHIP_PRESETS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return []
    if not isinstance(payload, list):
        return []
    presets = []
    seen_ids = set()
    for item in payload[:50]:
        if not isinstance(item, dict):
            continue
        try:
            name, secondary_range = validate_custom_ship(
                {
                    "custom_ship_name": item.get("name", ""),
                    "custom_secondary_range": item.get("secondary_range", 0),
                }
            )
        except ValueError:
            continue
        preset_id = str(item.get("id", "")).strip()
        if (
            not preset_id
            or len(preset_id) > 40
            or not all(character.isalnum() or character in "-_" for character in preset_id)
            or preset_id in seen_ids
        ):
            continue
        seen_ids.add(preset_id)
        presets.append(
            {
                "id": preset_id,
                "name": name,
                "secondary_range": secondary_range,
            }
        )
    return presets


def resolve_custom_ship_for_run(payload):
    """Resolve the immutable custom ship selected for a new worker process.

    A preset id is authoritative over editable form fields and the last custom
    ship file.  This prevents stale data such as ``石见`` from replacing the
    preset the player actually clicked, such as ``冯·祖克霍夫``.
    """
    requested_preset_id = str(payload.get("custom_ship_preset_id", "")).strip()
    if not requested_preset_id:
        return validate_custom_ship(payload)
    preset = next(
        (
            item
            for item in load_custom_ship_presets()
            if item["id"] == requested_preset_id
        ),
        None,
    )
    if preset is None:
        raise ValueError("所选舰船预设不存在，请重新选择")
    return preset["name"], float(preset["secondary_range"])


def save_custom_ship_preset(name, secondary_range, preset_id=""):
    """Create or update a reusable custom ship and return the full list."""
    name, secondary_range = validate_custom_ship(
        {
            "custom_ship_name": name,
            "custom_secondary_range": secondary_range,
        }
    )
    requested_id = str(preset_id or "").strip()
    if requested_id and (
        len(requested_id) > 40
        or not all(character.isalnum() or character in "-_" for character in requested_id)
    ):
        raise ValueError("舰船预设编号无效")
    with CUSTOM_SHIP_LOCK:
        presets = load_custom_ship_presets()
        normalized_name = name.casefold()
        existing = next(
            (
                item
                for item in presets
                if item["id"] == requested_id
                or item["name"].casefold() == normalized_name
            ),
            None,
        )
        if existing is None:
            existing = {
                "id": uuid.uuid4().hex[:12],
                "name": name,
                "secondary_range": secondary_range,
            }
            presets.append(existing)
        else:
            existing["name"] = name
            existing["secondary_range"] = secondary_range
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        temporary = CUSTOM_SHIP_PRESETS_PATH.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(presets, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(CUSTOM_SHIP_PRESETS_PATH)
        return dict(existing), presets


def delete_custom_ship_preset(preset_id):
    """Delete one custom preset by its stable id; built-ins are never touched."""
    requested_id = str(preset_id or "").strip()
    if (
        not requested_id
        or len(requested_id) > 40
        or not all(character.isalnum() or character in "-_" for character in requested_id)
    ):
        raise ValueError("舰船预设编号无效")
    with CUSTOM_SHIP_LOCK:
        presets = load_custom_ship_presets()
        remaining = [item for item in presets if item["id"] != requested_id]
        if len(remaining) == len(presets):
            raise ValueError("未找到要删除的舰船预设")
        CUSTOM_SHIP_PRESETS_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = CUSTOM_SHIP_PRESETS_PATH.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(remaining, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(CUSTOM_SHIP_PRESETS_PATH)
        return remaining


class ControlStore:
    def __init__(self, path: Path = DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self._initialize()

    def _initialize(self):
        with self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    ship TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    limit_type TEXT NOT NULL,
                    limit_value REAL NOT NULL,
                    status TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    ended_at REAL
                );
                CREATE TABLE IF NOT EXISTS resource_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    round_no INTEGER NOT NULL DEFAULT 0,
                    credits INTEGER NOT NULL DEFAULT 0,
                    ship_xp INTEGER NOT NULL DEFAULT 0,
                    commander_xp INTEGER NOT NULL DEFAULT 0,
                    coal INTEGER NOT NULL DEFAULT 0,
                    steel INTEGER NOT NULL DEFAULT 0,
                    doubloons INTEGER NOT NULL DEFAULT 0,
                    free_xp INTEGER NOT NULL DEFAULT 0,
                    elite_xp INTEGER NOT NULL DEFAULT 0,
                    note TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'manual',
                    created_at REAL NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES runs(id)
                );
                CREATE TABLE IF NOT EXISTS battle_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    round_no INTEGER NOT NULL,
                    outcome TEXT NOT NULL DEFAULT 'unknown',
                    credits INTEGER NOT NULL DEFAULT 0,
                    ship_xp INTEGER NOT NULL DEFAULT 0,
                    free_xp INTEGER NOT NULL DEFAULT 0,
                    rewards_recognized INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    UNIQUE(run_id, round_no),
                    FOREIGN KEY(run_id) REFERENCES runs(id)
                );
                """
            )
            columns = {
                row[1]
                for row in self.connection.execute(
                    "PRAGMA table_info(resource_entries)"
                )
            }
            for column in ("ship_xp", "commander_xp"):
                if column not in columns:
                    self.connection.execute(
                        f"ALTER TABLE resource_entries ADD COLUMN {column} "
                        "INTEGER NOT NULL DEFAULT 0"
                    )
            if "source" not in columns:
                self.connection.execute(
                    "ALTER TABLE resource_entries ADD COLUMN source "
                    "TEXT NOT NULL DEFAULT 'manual'"
                )
            run_columns = {
                row[1]
                for row in self.connection.execute("PRAGMA table_info(runs)")
            }
            if "completed_rounds" not in run_columns:
                self.connection.execute(
                    "ALTER TABLE runs ADD COLUMN completed_rounds "
                    "INTEGER NOT NULL DEFAULT 0"
                )
            if "duration_seconds" not in run_columns:
                self.connection.execute(
                    "ALTER TABLE runs ADD COLUMN duration_seconds "
                    "REAL NOT NULL DEFAULT 0"
                )
            if "quick_battle" not in run_columns:
                self.connection.execute(
                    "ALTER TABLE runs ADD COLUMN quick_battle "
                    "INTEGER NOT NULL DEFAULT 0"
                )
            if "resume_config" not in run_columns:
                self.connection.execute(
                    "ALTER TABLE runs ADD COLUMN resume_config TEXT NOT NULL DEFAULT ''"
                )
            if "last_error" not in run_columns:
                self.connection.execute(
                    "ALTER TABLE runs ADD COLUMN last_error TEXT NOT NULL DEFAULT ''"
                )
            if "abandoned" not in run_columns:
                self.connection.execute(
                    "ALTER TABLE runs ADD COLUMN abandoned INTEGER NOT NULL DEFAULT 0"
                )
                # Before this distinction existed, 'stopped' was reached by
                # the explicit Terminate button. Do not silently offer those
                # historical tasks as the primary continuation target.
                self.connection.execute(
                    "UPDATE runs SET abandoned = 1 WHERE status = 'stopped'"
                )
            # Preserve useful history created before progress columns existed.
            self.connection.execute(
                """UPDATE runs SET completed_rounds = COALESCE(
                       (SELECT MAX(round_no) FROM resource_entries e
                        WHERE e.run_id = runs.id AND e.round_no > 0), 0)
                   WHERE completed_rounds = 0"""
            )
            self.connection.execute(
                """UPDATE runs SET duration_seconds = MAX(0, ended_at - started_at)
                   WHERE duration_seconds = 0 AND ended_at IS NOT NULL"""
            )
            # The saved settlement ledger is authoritative for the round count.
            # A crashed or resumed runner used to leave completed_rounds below
            # the rows actually recorded, so the dashboard showed too few 局.
            self.connection.execute(
                """UPDATE runs SET completed_rounds =
                     (SELECT COUNT(*) FROM battle_history h
                      WHERE h.run_id = runs.id)
                   WHERE completed_rounds <
                     (SELECT COUNT(*) FROM battle_history h
                      WHERE h.run_id = runs.id)"""
            )
            # Poll replays inflated the AUTOINCREMENT counters far past the
            # real row count; reset them to the highest live id.
            for table in ("battle_history", "resource_entries"):
                self.connection.execute(
                    f"""UPDATE sqlite_sequence
                        SET seq = (SELECT COALESCE(MAX(id), 0) FROM {table})
                        WHERE name = '{table}'
                          AND seq > (SELECT COALESCE(MAX(id), 0) FROM {table})"""
                )

    def close(self):
        with self.lock:
            self.connection.close()

    def create_run(
        self,
        run_id,
        ship,
        mode,
        limit_type,
        limit_value,
        *,
        quick_battle=False,
        resume_config=None,
    ):
        with self.lock, self.connection:
            self.connection.execute(
                """INSERT INTO runs
                   (id, ship, mode, limit_type, limit_value, status,
                    started_at, ended_at, completed_rounds, duration_seconds,
                    quick_battle, resume_config)
                   VALUES (?, ?, ?, ?, ?, 'running', ?, NULL, 0, 0, ?, ?)""",
                (
                    run_id,
                    ship,
                    mode,
                    limit_type,
                    limit_value,
                    time.time(),
                    1 if quick_battle else 0,
                    json.dumps(resume_config or {}, ensure_ascii=False),
                ),
            )

    def update_run_progress(self, run_id, completed_rounds, duration_seconds):
        if not run_id:
            return
        with self.lock, self.connection:
            self.connection.execute(
                """UPDATE runs SET completed_rounds = MAX(completed_rounds, ?),
                   duration_seconds = MAX(duration_seconds, ?)
                   WHERE id = ?""",
                (
                    max(0, int(completed_rounds or 0)),
                    max(0.0, float(duration_seconds or 0.0)),
                    run_id,
                ),
            )

    def update_run_quick_battle(self, run_id, quick_battle):
        if not run_id:
            return
        with self.lock, self.connection:
            self.connection.execute(
                "UPDATE runs SET quick_battle = ? WHERE id = ?",
                (1 if quick_battle else 0, run_id),
            )

    def get_run(self, run_id):
        with self.lock:
            row = self.connection.execute(
                "SELECT * FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def close_stale_running(self):
        """Mark orphaned running rows as stopped so Stop always has an effect."""
        with self.lock, self.connection:
            cursor = self.connection.execute(
                "UPDATE runs SET status = 'stopped', abandoned = 1, ended_at = ? "
                "WHERE status = 'running'",
                (time.time(),),
            )
            return cursor.rowcount

    def get_resume_candidate(self):
        """Only the most recently started task can own the main Continue key."""
        with self.lock:
            row = self.connection.execute(
                "SELECT * FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            if row is None or row["status"] not in {"failed", "stopped"} or row["abandoned"]:
                return None
            if row["limit_type"] == "rounds" and row["completed_rounds"] >= row["limit_value"]:
                return None
            if row["limit_type"] == "duration" and row["duration_seconds"] >= row["limit_value"] * 60:
                return None
            return dict(row)

    def abandon_run(self, run_id):
        with self.lock, self.connection:
            self.connection.execute(
                "UPDATE runs SET abandoned = 1 WHERE id = ?", (run_id,)
            )

    def reopen_run(self, run_id, resume_config=None):
        with self.lock, self.connection:
            cursor = self.connection.execute(
                """UPDATE runs SET status = 'running', ended_at = NULL,
                   last_error = '', resume_config = ?
                   WHERE id = ? AND status IN ('failed', 'stopped')
                   AND abandoned = 0""",
                (json.dumps(resume_config or {}, ensure_ascii=False), run_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("任务已无法接续，请刷新任务列表")

    def finish_run(self, run_id, status, *, error=""):
        with self.lock, self.connection:
            # The recorded settlement count is authoritative. A crashed or
            # resumed runner can report fewer rounds than its own ledger.
            self.connection.execute(
                """UPDATE runs SET status = ?, ended_at = ?, last_error = ?,
                   completed_rounds = MAX(completed_rounds,
                     (SELECT COUNT(*) FROM battle_history h
                      WHERE h.run_id = runs.id))
                   WHERE id = ?""",
                (status, time.time(), str(error or "")[:500], run_id),
            )

    def add_resources(self, run_id, round_no, values, note, *, source="manual"):
        amounts = [int(values.get(name, 0) or 0) for name in RESOURCES]
        with self.lock, self.connection:
            cursor = self.connection.execute(
                """INSERT INTO resource_entries
                   (run_id, round_no, credits, ship_xp, commander_xp,
                    coal, steel, doubloons, free_xp, elite_xp,
                    note, source, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    int(round_no or 0),
                    *amounts,
                    note[:200],
                    str(source)[:50],
                    time.time(),
                ),
            )
            return cursor.lastrowid

    def upsert_auto_rewards(self, run_id, round_no, values):
        """Record one OCR result per run/round without polling duplicates."""
        amounts = [int(values.get(name, 0) or 0) for name in RESOURCES]
        round_no = int(round_no or 0)
        if not run_id or round_no <= 0 or not any(amounts):
            return None
        with self.lock, self.connection:
            run = self.connection.execute(
                "SELECT quick_battle FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if run and bool(run["quick_battle"]):
                logger.info("快速战斗不写入收益: run=%s round=%s", run_id, round_no)
                return None
            existing = self.connection.execute(
                """SELECT id, credits, ship_xp, commander_xp, coal, steel,
                          doubloons, free_xp, elite_xp
                   FROM resource_entries
                   WHERE run_id = ? AND round_no = ? AND source = 'auto_result_ocr'
                   LIMIT 1""",
                (run_id, round_no),
            ).fetchone()
            if existing:
                current = [existing[name] for name in RESOURCES]
                if current != amounts:
                    self.connection.execute(
                        """UPDATE resource_entries SET
                           credits=?, ship_xp=?, commander_xp=?, coal=?, steel=?,
                           doubloons=?, free_xp=?, elite_xp=?
                           WHERE id=?""",
                        (*amounts, existing["id"]),
                    )
                # created_at marks the first observation of this settlement;
                # the control panel replays the whole ledger on every poll and
                # must not rewrite history timestamps.
                return existing["id"]
            cursor = self.connection.execute(
                """INSERT INTO resource_entries
                   (run_id, round_no, credits, ship_xp, commander_xp,
                    coal, steel, doubloons, free_xp, elite_xp,
                    note, source, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    round_no,
                    *amounts,
                    "结算页 OCR 自动统计",
                    "auto_result_ocr",
                    time.time(),
                ),
            )
            return cursor.lastrowid

    def upsert_battle_result(
        self,
        run_id,
        round_no,
        outcome,
        values=None,
        *,
        rewards_recognized=False,
    ):
        """Keep one auditable result row for every confirmed concluded battle."""
        round_no = int(round_no or 0)
        if not run_id or round_no <= 0:
            return None
        outcome = str(outcome or "unknown").strip().lower()
        if outcome not in {"victory", "defeat", "unknown"}:
            outcome = "unknown"
        values = values if isinstance(values, dict) else {}
        amounts = (
            max(0, int(values.get("credits", 0) or 0)),
            max(0, int(values.get("ship_xp", 0) or 0)),
            max(0, int(values.get("free_xp", 0) or 0)),
        )
        with self.lock, self.connection:
            run = self.connection.execute(
                "SELECT quick_battle FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if run and bool(run["quick_battle"]):
                logger.info("快速战斗不写入胜负/收益历史: run=%s round=%s", run_id, round_no)
                return None
            # The control panel replays the complete reward ledger on every
            # poll.  A UPSERT would bump the AUTOINCREMENT sequence and rewrite
            # created_at on each replay (the sequence had grown past 400k for a
            # few hundred rows).  Update only real changes instead.
            existing = self.connection.execute(
                """SELECT id, outcome, credits, ship_xp, free_xp,
                          rewards_recognized
                   FROM battle_history
                   WHERE run_id = ? AND round_no = ?""",
                (run_id, round_no),
            ).fetchone()
            if existing is not None:
                merged_outcome = (
                    existing["outcome"] if outcome == "unknown" else outcome
                )
                current = (
                    existing["credits"], existing["ship_xp"], existing["free_xp"],
                )
                recognized = 1 if rewards_recognized else 0
                if (
                    merged_outcome == existing["outcome"]
                    and current == amounts
                    and recognized == existing["rewards_recognized"]
                ):
                    return existing["id"]
                self.connection.execute(
                    """UPDATE battle_history SET
                       outcome=?, credits=?, ship_xp=?, free_xp=?,
                       rewards_recognized=?
                       WHERE id=?""",
                    (merged_outcome, *amounts, recognized, existing["id"]),
                )
                return existing["id"]
            cursor = self.connection.execute(
                """INSERT INTO battle_history
                   (run_id, round_no, outcome, credits, ship_xp, free_xp,
                    rewards_recognized, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    round_no,
                    outcome,
                    *amounts,
                    1 if rewards_recognized else 0,
                    time.time(),
                ),
            )
            return cursor.lastrowid

    def dashboard(self):
        with self.lock:
            totals = dict(
                self.connection.execute(
                    """SELECT COUNT(*) AS entries,
                    COALESCE(SUM(credits), 0) AS credits,
                    COALESCE(SUM(ship_xp), 0) AS ship_xp,
                    COALESCE(SUM(commander_xp), 0) AS commander_xp,
                    COALESCE(SUM(coal), 0) AS coal,
                    COALESCE(SUM(steel), 0) AS steel,
                    COALESCE(SUM(doubloons), 0) AS doubloons,
                    COALESCE(SUM(free_xp), 0) AS free_xp,
                    COALESCE(SUM(elite_xp), 0) AS elite_xp
                    FROM resource_entries e
                    JOIN runs r ON r.id = e.run_id
                    WHERE COALESCE(r.quick_battle, 0) = 0"""
                ).fetchone()
            )
            run_totals = dict(
                self.connection.execute(
                    """SELECT COUNT(*) AS tasks,
                    COALESCE(SUM(completed_rounds), 0) AS completed_rounds,
                    COALESCE(SUM(duration_seconds), 0) AS duration_seconds
                    FROM runs"""
                ).fetchone()
            )
            totals.update(run_totals)
            runs = [
                dict(row)
                for row in self.connection.execute(
                    """SELECT r.*,
                    COALESCE(SUM(CASE WHEN r.quick_battle = 0 THEN e.credits ELSE 0 END), 0) AS credits,
                    COALESCE(SUM(CASE WHEN r.quick_battle = 0 THEN e.ship_xp ELSE 0 END), 0) AS ship_xp,
                    COALESCE(SUM(CASE WHEN r.quick_battle = 0 THEN e.commander_xp ELSE 0 END), 0) AS commander_xp,
                    COALESCE(SUM(CASE WHEN r.quick_battle = 0 THEN e.coal ELSE 0 END), 0) AS coal,
                    COALESCE(SUM(CASE WHEN r.quick_battle = 0 THEN e.steel ELSE 0 END), 0) AS steel,
                    COALESCE(SUM(CASE WHEN r.quick_battle = 0 THEN e.doubloons ELSE 0 END), 0) AS doubloons,
                    COALESCE(SUM(CASE WHEN r.quick_battle = 0 THEN e.free_xp ELSE 0 END), 0) AS free_xp,
                    COALESCE(SUM(CASE WHEN r.quick_battle = 0 THEN e.elite_xp ELSE 0 END), 0) AS elite_xp,
                    (SELECT COUNT(*) FROM battle_history h
                     WHERE h.run_id = r.id AND h.outcome = 'victory') AS victories,
                    (SELECT COUNT(*) FROM battle_history h
                     WHERE h.run_id = r.id AND h.outcome = 'defeat') AS defeats
                    FROM runs r LEFT JOIN resource_entries e ON e.run_id = r.id
                    GROUP BY r.id ORDER BY r.started_at DESC LIMIT 20"""
                )
            ]
            history = [
                dict(row)
                for row in self.connection.execute(
                    """SELECT * FROM battle_history
                       ORDER BY created_at DESC LIMIT 100"""
                )
            ]
        return {"totals": totals, "runs": runs, "history": history}


class RunnerManager:
    def __init__(self, store: ControlStore):
        self.store = store
        self.process = None
        self.run_id = None
        self.log_stream = None
        self.lock = threading.Lock()

    @staticmethod
    def _pid_alive(pid):
        try:
            import win32api, win32con, win32process
            handle = win32api.OpenProcess(
                win32con.PROCESS_QUERY_INFORMATION, False, int(pid))
            try:
                code = win32process.GetExitCodeProcess(handle)
            finally:
                win32api.CloseHandle(handle)
            return code == 259  # STILL_ACTIVE
        except Exception:
            return False

    def _adopt_orphan(self):
        """Reattach to a runner left running by a panel restart."""
        try:
            pid = int(RUNNER_PID_PATH.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return
        if not self._pid_alive(pid):
            RUNNER_PID_PATH.unlink(missing_ok=True)
            return
        state = self._read_runtime_state()
        run_id = str(state.get("run_id") or "").strip()
        if not run_id:
            RUNNER_PID_PATH.unlink(missing_ok=True)
            return
        # A real handle is needed for wait()/signals; bind a lightweight
        # process object that targets the adopted PID instead.
        class _Adopted:
            def __init__(self, pid):
                self.pid = int(pid)
                self.returncode = None

            def poll(self):
                return None if RunnerManager._pid_alive(self.pid) else 0

            def wait(self, timeout=None):
                import time as _time
                deadline = _time.monotonic() + (timeout or 0)
                while RunnerManager._pid_alive(self.pid):
                    if timeout is not None and _time.monotonic() > deadline:
                        raise subprocess.TimeoutExpired(self.pid, timeout)
                    _time.sleep(0.1)
                self.returncode = 0
                return 0

            def send_signal(self, _sig):
                try:
                    import os as _os
                    _os.kill(self.pid, signal.SIGTERM)
                except OSError:
                    pass

            def terminate(self):
                try:
                    import os as _os
                    _os.kill(self.pid, signal.SIGTERM)
                except OSError:
                    pass

            def kill(self):
                try:
                    import os as _os
                    _os.kill(self.pid, signal.SIGKILL)
                except OSError:
                    pass
        self.process = _Adopted(pid)
        self.run_id = run_id
        logger.info("控制台重启：已接管仍在运行的任务 %s (pid=%s)", run_id, pid)

    def _reconcile(self):
        if self.process is not None and self.process.poll() is None:
            return
        if self.process is None:
            self._adopt_orphan()
            if self.process is not None:
                return
        runtime_state = self._read_runtime_state()
        if self.process is None:
            # The panel may have restarted after the worker wrote its final
            # state, before the panel got a chance to close the database row.
            run_id = runtime_state.get("run_id")
            final_state = runtime_state.get("state")
            if run_id and final_state in {"completed", "stopped", "failed"}:
                row = self.store.get_run(run_id)
                if row is not None and row.get("status") == "running":
                    self._save_runtime_progress(run_id, runtime_state)
                    self.store.finish_run(run_id, final_state, error=runtime_state.get("error"))
            return
        if runtime_state.get("run_id") != self.run_id:
            runtime_state = {}
        final_state = str(runtime_state.get("state") or "")
        status = (
            final_state
            if final_state in {"completed", "stopped", "failed"}
            else "completed"
            if self.process.returncode == 0
            else "failed"
        )
        if self.run_id:
            self._save_runtime_progress(self.run_id, runtime_state)
            error = runtime_state.get("error", "")
            if status == "failed" and not error:
                error = f"运行进程异常退出（退出码 {self.process.returncode}），详见归档日志"
            self.store.finish_run(self.run_id, status, error=error)
        RUNNER_PID_PATH.unlink(missing_ok=True)
        if self.log_stream:
            self.log_stream.close()
        if status == "failed" and self.run_id and LOG_PATH.exists():
            try:
                archive = DATA_DIR / "run_logs"
                archive.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(LOG_PATH, archive / f"{self.run_id}.log")
            except OSError:
                logger.warning("失败任务日志归档失败", exc_info=True)
        self.process = None
        self.log_stream = None

    def _save_runtime_progress(self, run_id, state):
        """Replay confirmed results even when the browser never polled."""
        if state.get("run_id") != run_id:
            return
        completed = int(state.get("completed_rounds") or 0)
        for reward_state in [*state.get("reward_history", []), state]:
            status = reward_state.get("rewards_status")
            if reward_state.get("run_id") != run_id or status not in {"recognized", "unrecognized"}:
                continue
            rewards = reward_state.get("last_rewards") or {}
            round_no = int(reward_state.get("rewards_round") or 0)
            if not isinstance(rewards, dict) or round_no <= 0:
                continue
            if status == "recognized":
                self.store.upsert_auto_rewards(run_id, round_no, rewards)
            self.store.upsert_battle_result(
                run_id, round_no, reward_state.get("last_outcome", "unknown"),
                rewards, rewards_recognized=status == "recognized",
            )
            # Older workers wrote the result just before increasing the count.
            completed = max(completed, round_no)
        self.store.update_run_progress(run_id, completed, state.get("elapsed_seconds", 0))

    @staticmethod
    def _read_runtime_state():
        if not STATE_PATH.exists():
            return {}
        try:
            snapshot = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            return snapshot if isinstance(snapshot, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _watch_stop_request(self, process):
        """Escalate a cooperative stop if the runner cannot exit promptly."""
        try:
            # The runner polls stop.request at every lifecycle gate and should
            # normally release controls in under a second. Do not leave an OCR
            # or stale-window loop owning the task for another 12 seconds.
            process.wait(timeout=3)
            return
        except subprocess.TimeoutExpired:
            pass
        if process.poll() is None:
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT)
                process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                if process.poll() is None:
                    process.terminate()

    def start(self, payload):
        with self.lock:
            self._reconcile()
            if self.process is not None:
                raise RuntimeError("已有任务正在运行")
            resume_run_id = str(payload.get("resume_run_id") or "").strip()
            resume_snapshot = self._read_runtime_state() if resume_run_id else {}
            if resume_run_id and self.store.get_run(resume_run_id) is not None:
                self._save_runtime_progress(resume_run_id, resume_snapshot)
            pending_run = self.store.get_resume_candidate()
            resume_row = None
            if resume_run_id:
                if pending_run is not None and pending_run["id"] != resume_run_id:
                    raise ValueError("请先继续或终止当前中断的任务")
                resume_row = self.store.get_run(resume_run_id)
                if (
                    resume_row is None
                    or resume_row["status"] not in {"failed", "stopped"}
                    or resume_row["abandoned"]
                ):
                    raise ValueError("仅能接续已停止或异常结束的任务")
                try:
                    saved = json.loads(resume_row.get("resume_config") or "{}")
                except (TypeError, json.JSONDecodeError):
                    saved = {}
                if not isinstance(saved, dict) or not saved:
                    # Older records did not save a launch profile. Rebuild it
                    # only when the current custom ship still matches exactly.
                    saved_ship = str(resume_row["ship"])
                    saved = {
                        "ship": saved_ship if saved_ship in load_ships() else CUSTOM_SHIP_KEY,
                        "mode": resume_row["mode"],
                        "limit_type": resume_row["limit_type"],
                        "limit_value": resume_row["limit_value"],
                        "quick_battle": bool(resume_row["quick_battle"]),
                        "ocr_device": "nvidia",
                        "launcher_client": last_launch_client(),
                    }
                    if saved["ship"] == CUSTOM_SHIP_KEY:
                        current_custom = load_custom_ship()
                        if current_custom["name"] != saved_ship:
                            raise ValueError("旧任务的自定义舰船配置已变化，无法安全接续")
                        saved["custom_ship_name"] = saved_ship
                        saved["custom_secondary_range"] = current_custom["secondary_range"]
                payload = saved
                if (
                    str(payload.get("mode")) != str(resume_row["mode"])
                    or str(payload.get("limit_type")) != str(resume_row["limit_type"])
                    or float(payload.get("limit_value", -1)) != float(resume_row["limit_value"])
                    or bool(payload.get("quick_battle", False)) != bool(resume_row["quick_battle"])
                ):
                    raise ValueError("历史任务配置不一致，无法接续")
            elif pending_run is not None:
                raise ValueError("上一组任务尚未终止，请点击继续；若要重开，请先点击终止任务")
            ship = str(payload.get("ship", "pommern")).strip().lower()
            mode = str(payload.get("mode", "asymmetric"))
            limit_type = str(payload.get("limit_type", "continuous"))
            limit_value = float(payload.get("limit_value", 0))
            quick_battle = run_flag(payload, "quick_battle")
            shutdown_when_done = run_flag(payload, "shutdown_when_done")
            ocr_device = str(payload.get("ocr_device", "nvidia"))
            if ocr_device not in {"cpu", "nvidia"}:
                raise ValueError("OCR 设备必须是 cpu 或 nvidia")
            launcher_client = normalize_launch_client(
                payload.get("launcher_client", last_launch_client())
            )
            close_game_when_done = run_flag(payload, "close_game_when_done")
            window_mode = resolve_window_mode(payload)
            ships = load_ships()
            custom_ship_name = ""
            custom_secondary_range = 0.0
            if ship == CUSTOM_SHIP_KEY:
                custom_ship_name, custom_secondary_range = resolve_custom_ship_for_run(
                    payload
                )
                save_custom_ship(custom_ship_name, custom_secondary_range)
            elif ship not in ships:
                raise ValueError("未知舰船配置")
            if mode not in MODES:
                raise ValueError("未知战斗模式")
            if limit_type not in {"rounds", "duration", "continuous"}:
                raise ValueError("限制类型必须是轮次、时间或持续运行")
            if limit_type == "continuous":
                limit_value = 0
            elif not 1 <= limit_value <= (100 if limit_type == "rounds" else 1440):
                raise ValueError("运行限制超出允许范围")
            if resume_row and (
                (limit_type == "rounds" and int(resume_row["completed_rounds"]) >= int(limit_value))
                or (limit_type == "duration" and float(resume_row["duration_seconds"]) >= limit_value * 60)
            ):
                raise ValueError("原任务目标已经达到，无需接续")
            if running_game_requires_elevation():
                raise ElevationRequiredError(
                    "检测到游戏以管理员权限运行，普通权限控制会被 Windows 拦截"
                )

            run_id = resume_run_id or uuid.uuid4().hex[:12]
            resume_config = {
                "ship": ship,
                "mode": mode,
                "limit_type": limit_type,
                "limit_value": limit_value,
                "quick_battle": quick_battle,
                "ocr_device": ocr_device,
                "launcher_client": launcher_client,
                "close_game_when_done": close_game_when_done,
                "shutdown_when_done": shutdown_when_done,
                "window_mode": window_mode,
            }
            if ship == CUSTOM_SHIP_KEY:
                resume_config.update({
                    "custom_ship_name": custom_ship_name,
                    "custom_secondary_range": custom_secondary_range,
                })
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            paths = (STOP_PATH, PAUSE_PATH, RESUME_PATH)
            if not resume_row:
                paths += (STATE_PATH,)
            for path in paths:
                if path.exists():
                    path.unlink()
            env = os.environ.copy()
            ai_config = load_ai_config()
            env.update(
                {
                    "WOWS_SHIP": ship,
                    "WOWS_OCR_DEVICE": ocr_device,
                    "WOWS_MODE": mode,
                    "WOWS_RUN_ID": run_id,
                    "WOWS_STATE_FILE": str(STATE_PATH),
                    "WOWS_STOP_FILE": str(STOP_PATH),
                    "WOWS_PAUSE_FILE": str(PAUSE_PATH),
                    "WOWS_RESUME_FILE": str(RESUME_PATH),
                    "WOWS_MAX_ROUNDS": str(int(limit_value)) if limit_type == "rounds" else "0",
                    "WOWS_DURATION_MINUTES": str(limit_value) if limit_type == "duration" else "0",
                    "WOWS_QUICK_BATTLE": "1" if quick_battle else "0",
                    **window_mode_env(window_mode),
                    "WOWS_INITIAL_COMPLETED_ROUNDS": str(int(resume_row["completed_rounds"])) if resume_row else "0",
                    "WOWS_INITIAL_ELAPSED_SECONDS": str(float(resume_row["duration_seconds"])) if resume_row else "0",
                    "WOWS_RESUME_EXISTING": "1" if resume_row else "0",
                    "WOWS_INITIAL_ROUND_STAGE": (
                        str(resume_snapshot.get("round_stage", "idle"))
                        if resume_row and resume_snapshot.get("run_id") == run_id
                        and int(resume_snapshot.get("completed_rounds") or 0) == resume_row["completed_rounds"]
                        else "idle"
                    ),
                    "WOWS_LAUNCHER_CLIENT": launcher_client,
                    "WOWS_CLOSE_GAME_WHEN_DONE": (
                        "1" if close_game_when_done else "0"
                    ),
                    "WOWS_SHUTDOWN_WHEN_DONE": "1" if shutdown_when_done else "0",
                    "WOWS_AI_ENABLE": "1",
                    "WOWS_AI_PORT": str(AI_DEFAULT_PORT),
                    "WOWS_AI_TOKEN": secrets.token_hex(16),
                    "WOWS_AI_PERCEPTION": ai_config["perception"],
                    "WOWS_AI_OBSERVE": "1" if ai_config["observe"] else "0",
                    "WOWS_AI_OPERATE": "1" if ai_config["operate"] else "0",
                    "WOWS_AI_API_URL": ai_config["api_url"],
                    "WOWS_AI_API_KEY": ai_config["api_key"],
                    "WOWS_AI_MODELS": ",".join(ai_config["models"]),
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONUTF8": "1",
                }
            )
            if ship == CUSTOM_SHIP_KEY:
                env["WOWS_CUSTOM_SHIP_NAME"] = custom_ship_name
                env["WOWS_CUSTOM_SECONDARY_RANGE"] = str(custom_secondary_range)
            else:
                env.pop("WOWS_CUSTOM_SHIP_NAME", None)
                env.pop("WOWS_CUSTOM_SECONDARY_RANGE", None)
            self.log_stream = LOG_PATH.open("w", encoding="utf-8")
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            creation_flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            # The Store-based venv python.exe re-launches the real interpreter
            # in a second process, and that child can allocate a console
            # window. pythonw never allocates one, and stdout is already
            # redirected to the log, so print() keeps working.
            interpreter = Path(sys.executable)
            windowless = interpreter.with_name("pythonw.exe")
            if windowless.is_file():
                interpreter = windowless
            try:
                self.process = subprocess.Popen(
                    [str(interpreter), str(BASE_DIR / "tools" / "run_with_ocr.py")],
                    cwd=BASE_DIR,
                    env=env,
                    stdout=self.log_stream,
                    stderr=subprocess.STDOUT,
                    creationflags=creation_flags,
                )
            except OSError:
                self.log_stream.close()
                self.log_stream = None
                raise
            self.run_id = run_id
            try:
                RUNNER_PID_PATH.write_text(str(self.process.pid), encoding="utf-8")
            except OSError:
                logger.debug("写入 runner PID 文件失败", exc_info=True)
            remember_launch_client(launcher_client)
            if resume_row:
                self.store.reopen_run(run_id, resume_config)
            else:
                self.store.create_run(
                    run_id,
                    custom_ship_name if ship == CUSTOM_SHIP_KEY else ship,
                    mode,
                    limit_type,
                    limit_value,
                    quick_battle=quick_battle,
                    resume_config=resume_config,
                )
            return {"run_id": run_id, "resumed": bool(resume_row)}

    def resume_finished(self, run_id):
        return self.start({"resume_run_id": run_id})

    def stop(self):
        with self.lock:
            self._reconcile()
            if self.process is None:
                # The runner may have died or been replaced while a running
                # row stayed behind; Stop must still clear that stale task.
                cleared = self.store.close_stale_running()
                candidate = self.store.get_resume_candidate()
                if candidate is not None:
                    self.store.abandon_run(candidate["id"])
                if cleared:
                    try:
                        STATE_PATH.write_text(json.dumps({
                            "state": "stopped",
                            "message": "已终止残留任务",
                            "run_id": "",
                            "updated_at": time.time(),
                        }, ensure_ascii=False), encoding="utf-8")
                    except Exception:
                        pass
                    return True
                return candidate is not None
            STOP_PATH.write_text("stop", encoding="utf-8")
            if self.run_id:
                self.store.abandon_run(self.run_id)
            threading.Thread(
                target=self._watch_stop_request,
                args=(self.process,),
                daemon=True,
            ).start()
            return True

    def resume(self):
        """Release either a Web pause or a keyboard-intervention hold."""
        with self.lock:
            self._reconcile()
            if self.process is None or STOP_PATH.exists():
                return False
            state = self._read_runtime_state()
            if not PAUSE_PATH.exists() and not (
                state.get("state") == "paused"
                or state.get("paused_by_user")
                or state.get("manual_intervention_latched")
                or state.get("manual_intervention_active")
                or state.get("movement_mode") == "manual_pause"
            ):
                # A stray resume request (e.g. a keyboard-activated button on
                # the console page) must not yank a happily running game back
                # in front. Only honour Continue while actually paused.
                logger.info("继续请求被忽略：当前不在暂停状态")
                return False
            # Publish before releasing the latch. Only the worker knows
            # which render window is bound and whether new input arrived.
            RESUME_PATH.write_text("resume", encoding="utf-8")
            PAUSE_PATH.unlink(missing_ok=True)
            return True

    def pause(self):
        """Cooperatively freeze new system commands without stopping the ship."""
        with self.lock:
            self._reconcile()
            if self.process is None or STOP_PATH.exists():
                return False
            RESUME_PATH.unlink(missing_ok=True)
            PAUSE_PATH.write_text("pause", encoding="utf-8")
            return True

    def status(self):
        with self.lock:
            self._reconcile()
            running = self.process is not None
            process_id = self.process.pid if self.process else None
            run_id = self.run_id
            state = self._read_runtime_state()
            if running and state.get("run_id") != run_id:
                state = {}
            if (running and state.get("started_at")
                    and state.get("state") not in {"completed", "stopped", "failed"}):
                state["elapsed_seconds"] = max(
                    float(state.get("elapsed_seconds") or 0.0),
                    time.time() - float(state["started_at"]),
                )
            if state.get("run_id"):
                self._save_runtime_progress(state["run_id"], state)
            if running and run_id:
                row = self.store.get_run(run_id)
                if row and int(state.get("completed_rounds") or 0) < row["completed_rounds"]:
                    state["completed_rounds"] = row["completed_rounds"]
                    state["current_round"] = max(int(state.get("current_round") or 0),
                                                 row["completed_rounds"] + 1)
            resume_candidate = None if running else self.store.get_resume_candidate()
        if not state:
            # The child writes its first runtime state only after the OCR
            # preflight finishes. Until then the UI must show a moving
            # "preparing" state instead of falling back to an idle label
            # that looks like the run never started.
            state = (
                {"state": "starting",
                 "message": "准备中：正在初始化 OCR 与画面捕获，请稍候"}
                if running else {"state": "idle", "message": "等待启动"}
            )
        defaults = {
            "completed_rounds": 0,
            "current_round": 0,
            "elapsed_seconds": 0.0,
            "route_phase": "unplanned",
            "route_progress": 0.0,
            "route_waypoint": 0,
            "route_arrived": False,
            "minimap_player": None,
            "navigation_target": None,
            "capture_zone_center": None,
            "capture_zone_radius": None,
            "capture_zone_label": "",
            "nearest_enemy": None,
            "minimap_enemy_count": 0,
            "minimap_contacts": [],
            "capture_zones": [],
            "minimap_islands": [],
            "other_consumables_ready": False,
            "navigation_source": "unknown",
            "stop_after_current": False,
            "manual_intervention_latched": False,
            "manual_intervention_active": False,
            "manual_intervention_seconds": 0.0,
            "manual_intervention_remaining_seconds": 0.0,
            "minimap_snapshot": "",
            "last_outcome": "unknown",
        }
        for key, value in defaults.items():
            state.setdefault(key, value)
        state_run_id = str(state.get("run_id") or run_id or "")
        if state_run_id and bool(state.get("quick_battle", False)):
            # Also repairs the most recent quick run created before the
            # database gained its explicit quick_battle column.
            self.store.update_run_quick_battle(state_run_id, True)
        web_paused = bool(running and PAUSE_PATH.exists())
        if running and not web_paused and RESUME_PATH.exists():
            # The runner can still be finishing an OCR pass. Show the
            # accepted request instead of immediately offering Continue again.
            state.update(state="recovering", message="已收到继续请求，等待重新识别当前画面",
                         paused_by_user=False, manual_intervention_active=False,
                         manual_intervention_latched=False, movement_mode="idle",
                         manual_intervention_remaining_seconds=0.0)
        state["terminating"] = bool(running and STOP_PATH.exists())
        # The runner reports temporary pauses (keyboard/foreground switch) in
        # its own state file. Checking only the web pause file overwrote that
        # flag with False, so the console kept showing 暂停 while the bot was
        # already paused and Continue was never offered.
        state["paused_by_user"] = bool(
            running and (
                web_paused or state.get("state") == "paused" or state.get("paused_by_user")
                or state.get("manual_intervention_active")
                or state.get("manual_intervention_latched")
                or state.get("movement_mode") == "manual_pause"
            )
        )
        if not running:
            # No live worker: a stale pause left in the state file must not
            # keep the console showing 继续 with a disabled Stop button.
            state["manual_intervention_active"] = False
            state["manual_intervention_latched"] = False
            if state.get("movement_mode") == "manual_pause":
                state["movement_mode"] = "idle"
        if web_paused:
            state["manual_intervention_latched"] = True
            state["movement_mode"] = "manual_pause"
            state["movement_reason"] = "网页手动暂停；保持当前船速和舵位，不再下发新指令"
        if not running and state.get("state") in {
            "starting",
            "launching_game",
            "entering_game",
            "preparing",
            "battle",
            "recovering",
            "requeueing",
            "returning",
            "collecting_rewards",
        }:
            state.update(
                {
                    "state": "stopped",
                    "message": "运行进程已结束，未保留活动控制",
                    "safety_state": "idle",
                    "movement_verified": False,
                    "target_distance_km": None,
                    "distance_source": "unknown",
                    "minimap_distance_km": None,
                    "distance_confidence": 0.0,
                    "target_track_id": "",
                    "ocr_status": "no_target",
                    "ocr_provider": "uninitialized",
                    "movement_mode": "idle",
                    "movement_reason": "",
                    "capture_point_distance_km": None,
                    "inside_capture_point": False,
                    "route_phase": "unplanned",
                    "route_progress": 0.0,
                    "route_waypoint": 0,
                    "route_arrived": False,
                    "minimap_player": None,
                    "navigation_target": None,
                    "capture_zone_center": None,
                    "capture_zone_radius": None,
                    "capture_zone_label": "",
                    "nearest_enemy": None,
                    "minimap_enemy_count": 0,
                    "navigation_source": "unknown",
                    "stop_after_current": False,
                }
            )
        if not running and state.get("state") in {"completed", "stopped"}:
            state.update(
                {
                    "error": "",
                    "movement_mode": "idle",
                    "movement_reason": "控制已安全释放",
                    "autopilot_enabled": False,
                    "autopilot_confirmed": False,
                    "rudder_indicator": "neutral",
                    "commanded_rudder": None,
                    "route_phase": "unplanned",
                    "route_progress": 0.0,
                    "route_waypoint": 0,
                    "route_arrived": False,
                    "inside_capture_point": False,
                    "stop_after_current": False,
                }
            )
        if resume_candidate is not None:
            # A fresh panel process may not have the old worker's state file.
            # The database is the durable source for the interrupted plan.
            same_run = state.get("run_id") == resume_candidate["id"]
            state["run_id"] = resume_candidate["id"]
            state["state"] = resume_candidate["status"]
            state["completed_rounds"] = max(
                int(state.get("completed_rounds") or 0) if same_run else 0,
                int(resume_candidate["completed_rounds"]),
            )
            state["current_round"] = state["completed_rounds"] + 1
            state["elapsed_seconds"] = max(
                float(state.get("elapsed_seconds") or 0) if same_run else 0,
                float(resume_candidate["duration_seconds"]),
            )
            state["max_rounds"] = (
                int(resume_candidate["limit_value"])
                if resume_candidate["limit_type"] == "rounds" else 0
            )
            state["duration_minutes"] = (
                float(resume_candidate["limit_value"])
                if resume_candidate["limit_type"] == "duration" else 0
            )
            state["ship_display_name"] = resume_candidate["ship"]
            state["mode"] = resume_candidate["mode"]
        state.update(
            {
                "running": running,
                "pid": process_id,
                "resume_candidate": {
                    "run_id": resume_candidate["id"],
                    "completed_rounds": resume_candidate["completed_rounds"],
                } if resume_candidate else None,
                # Keep the latest completed task selected across a control
                # panel restart; a new start replaces it with the new run id.
                "run_id": run_id or state.get("run_id"),
            }
        )
        state["calibration"] = CalibrationStore().status().to_dict()
        state["log"] = tail_log()
        return state


def load_ships():
    with (BASE_DIR / "config" / "ship.yaml").open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    return {
        key: {
            "name": value.get("display_name", value.get("name", key)),
            "type": value.get("type", ""),
            "nation": value.get("nation", ""),
            "secondary_range": value.get("secondary", {}).get("range", 0),
            "speed": value.get("navigation", {}).get("speed", 0),
        }
        for key, value in raw.items()
        if key in SUPPORTED_SHIPS
    }


def tail_log(lines=80):
    if not LOG_PATH.exists():
        return []
    try:
        return LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def screenshot_storage_status():
    """Report generated screenshot usage inside the project folder."""
    files = (
        [
            path
            for path in SCREENSHOT_ROOT.rglob("*")
            if path.is_file() and path.suffix.lower() in SCREENSHOT_SUFFIXES
        ]
        if SCREENSHOT_ROOT.exists()
        else []
    )
    return {
        "count": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "path": str(SCREENSHOT_ROOT.relative_to(BASE_DIR)),
    }


def clear_generated_screenshots():
    """Delete only image files below the fixed project screenshot root."""
    if RUNNER.status().get("running"):
        raise RuntimeError("自动任务运行中，不能清理截图")
    root = SCREENSHOT_ROOT.resolve()
    removed = 0
    reclaimed = 0
    if not root.exists():
        return {"removed": 0, "bytes": 0, **screenshot_storage_status()}
    for path in root.rglob("*"):
        resolved = path.resolve()
        if (
            path.is_file()
            and resolved.is_relative_to(root)
            and path.suffix.lower() in SCREENSHOT_SUFFIXES
        ):
            reclaimed += path.stat().st_size
            path.unlink()
            removed += 1
    for directory in sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        try:
            directory.rmdir()
        except OSError:
            pass
    return {
        "removed": removed,
        "bytes": reclaimed,
        **screenshot_storage_status(),
    }


STORE = ControlStore()
RUNNER = RunnerManager(STORE)
CALIBRATION = WebCalibrationWorkflow()


_EXIT_LOCK = threading.Lock()
_EXITING = False


def exit_control_server(server):
    """Stop the runner, close the listening socket and end this process.

    A plain ``server.shutdown`` can leave the TCP port in a stale state and
    the browser keeps retrying, which is what made 'exit' look broken.
    """
    global _EXITING
    with _EXIT_LOCK:
        if _EXITING:
            return
        _EXITING = True
    time.sleep(0.25)
    run_id = getattr(RUNNER, "run_id", None) or os.environ.get("WOWS_RUN_ID", "")
    try:
        RUNNER.stop()
    except Exception:
        logger.warning("退出控制台前停止任务失败", exc_info=True)
    process = getattr(RUNNER, "process", None)
    if process is not None:
        try:
            process.wait(timeout=3.5)
        except Exception:
            if process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=2)
                except Exception:
                    logger.warning("运行进程未能正常结束，已尝试强制终止", exc_info=True)
    try:
        cleanup_run_records(run_id)
    except Exception:
        logger.warning("退出前清理本次运行记录失败", exc_info=True)
    try:
        server.shutdown()
    except Exception:
        pass
    try:
        server.server_close()
    except Exception:
        pass
    port = ""
    try:
        port = server.server_address[1]
    except Exception:
        pass
    telemetry.flush()
    logger.info("控制台已退出%s，可以关闭网页", f"，端口 {port} 已释放" if port else "")
    os._exit(0)


def _exit_control_server(server):
    threading.Thread(target=exit_control_server, args=(server,), daemon=True).start()


class ControlHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format, *args):
        return

    def end_headers(self):
        # This is a local live-control surface. Do not keep an older app.js in
        # browser cache: Start must always change into Pause/Continue at once.
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def _json(self, payload, status=HTTPStatus.OK):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _payload(self):
        length = int(self.headers.get("Content-Length", 0))
        if length > 64_000:
            raise ValueError("请求体过大")
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/config":
            self._json(
                {
                    "ships": load_ships(),
                    "modes": MODES,
                    "custom_ship": load_custom_ship(),
                    "custom_ship_presets": load_custom_ship_presets(),
                    "calibration": CalibrationStore().status().to_dict(),
                    "game": game_status(),
                    "launchers": launcher_statuses(),
                    "last_launcher_client": last_launch_client(),
                    "control_elevated": current_process_is_elevated(),
                }
            )
            return
        if path == "/api/calibration":
            self._json(CalibrationStore().status().to_dict())
            return
        if path == "/api/calibration/session":
            self._json(CALIBRATION.status())
            return
        if path == "/api/game/status":
            self._json(game_status())
            return
        if path == "/api/status":
            self._json(RUNNER.status())
            return
        if path == "/api/dashboard":
            self._json(STORE.dashboard())
            return
        if path == "/api/update":
            query = parse_qs(urlparse(self.path).query)
            refresh = str((query.get("refresh") or ["0"])[0]).lower() in {
                "1", "true", "yes", "on",
            }
            try:
                result = updater.check_for_updates(force=refresh)
            except Exception as error:
                logger.warning("更新检查失败: %s", error)
                self._json({"error": str(error)})
                return
            result["prefs"] = updater.update_prefs()
            result["auto_update"] = dict(AUTO_UPDATE_STATE)
            if (result.get("update_available") and result["prefs"].get("auto_pull")
                    and not RUNNER.status().get("running")):
                result["auto_update"]["scheduled"] = start_auto_update()
            self._json(result)
            return
        if path == "/api/screenshots":
            self._json(screenshot_storage_status())
            return
        if path == "/api/ai/status":
            self._json(ai_status())
            return
        if path == "/api/ai/preset":
            self._json({"ok": True, "preset": AI_PRESET})
            return
        super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            payload = self._payload()
            if path == "/api/update/prefs":
                try:
                    prefs = updater.set_update_prefs(bool(payload.get("auto_pull")))
                except OSError as error:
                    self._json({"ok": False, "error": str(error)},
                               HTTPStatus.BAD_REQUEST)
                    return
                self._json({"ok": True, **prefs})
                return
            if path == "/api/ingame-browser/fix":
                try:
                    from core.ingame_browser import (
                        diagnose_ingame_browser,
                        ensure_ingame_browser_access,
                    )

                    result = ensure_ingame_browser_access(force=True)
                    self._json({
                        "ok": True,
                        **result,
                        "diagnose": diagnose_ingame_browser(),
                    })
                except Exception as error:
                    logger.exception("修复游戏内置浏览器失败")
                    self._json({"ok": False, "error": str(error)},
                               HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            if path == "/api/update/apply":
                if RUNNER.status().get("running"):
                    self._json({"ok": False, "error": "有任务正在运行，请先终止任务再更新"},
                               HTTPStatus.CONFLICT)
                    return
                self._json(updater.apply_update())
                return
            if path == "/api/ai/mode":
                observe = payload.get("observe")
                operate = payload.get("operate")
                if observe is None and operate is None:
                    self._json({"ok": False, "error": "observe or operate required"},
                               HTTPStatus.BAD_REQUEST)
                    return
                current = load_ai_config()
                observe = current["observe"] if observe is None else bool(observe)
                operate = current["operate"] if operate is None else bool(operate)
                self._json({"ok": True, **ai_set_modes(observe, operate)})
                return
            if path == "/api/ai/config":
                try:
                    result = ai_update_config(payload)
                except ValueError as error:
                    self._json({"ok": False, "error": str(error)},
                               HTTPStatus.BAD_REQUEST)
                    return
                self._json({"ok": True, **result})
                return
            if path == "/api/ai/models":
                try:
                    names = ai_list_models(str(payload.get("api_url", "")),
                                           str(payload.get("api_key", "")))
                except (ValueError, OSError, urllib.error.URLError) as error:
                    self._json({"ok": False, "error": str(error)},
                               HTTPStatus.BAD_GATEWAY)
                    return
                self._json({"ok": True, "models": names})
                return
            if path == "/api/ai/check":
                self._json(ai_check_connectivity())
                return
            if path == "/api/ai/report/export":
                self._json(build_match_report())
                return
            if path == "/api/ai/report/submit":
                self._json(submit_match_report())
                return
            if path == "/api/ai/dataset/export":
                self._json(export_dataset())
                return
            if path == "/api/ai/dataset/status":
                self._json(dataset_status())
                return
            if path == "/api/ai/local-model/install":
                self._json(start_local_model_install())
                return
            if path == "/api/ai/local-model/status":
                self._json(local_model_status())
                return
            if path == "/api/ai/vision-test":
                self._json(ai_vision_test())
                return
            if path == "/api/ai/operator/start":
                try:
                    result = operator_start()
                except ValueError as error:
                    self._json({"ok": False, "error": str(error)},
                               HTTPStatus.BAD_REQUEST)
                    return
                self._json(result)
                return
            if path == "/api/ai/operator/stop":
                self._json(operator_stop())
                return
            if path == "/api/run/start":
                self._json({"ok": True, **RUNNER.start(payload)}, HTTPStatus.CREATED)
                return
            if path == "/api/control/exit":
                self._json({"ok": True, "exiting": True})
                _exit_control_server(self.server)
                return
            if path == "/api/control/elevate":
                if RUNNER.status().get("running"):
                    raise RuntimeError("自动任务运行中，不能重启控制台权限")
                launched = request_elevated_control_server()
                self._json(
                    {
                        "ok": True,
                        "restarting": launched,
                        "control_elevated": current_process_is_elevated(),
                    },
                    HTTPStatus.ACCEPTED,
                )
                if launched:
                    threading.Timer(0.45, self.server.shutdown).start()
                return
            if path == "/api/custom-ship":
                name, secondary_range = validate_custom_ship(
                    payload,
                    allow_empty_name=True,
                )
                save_custom_ship(name, secondary_range)
                self._json({"ok": True})
                return
            if path == "/api/custom-ship-presets":
                name, secondary_range = validate_custom_ship(payload)
                preset, presets = save_custom_ship_preset(
                    name,
                    secondary_range,
                    payload.get("preset_id", ""),
                )
                self._json(
                    {"ok": True, "preset": preset, "presets": presets},
                    HTTPStatus.CREATED,
                )
                return
            if path == "/api/custom-ship-presets/delete":
                presets = delete_custom_ship_preset(payload.get("preset_id", ""))
                self._json({"ok": True, "presets": presets})
                return
            if path == "/api/log-overlay":
                interpreter = Path(sys.executable)
                windowless = interpreter.with_name("pythonw.exe")
                if windowless.is_file():
                    interpreter = windowless
                subprocess.Popen(
                    [str(interpreter), str(BASE_DIR / "tools" / "log_overlay.py")],
                    cwd=str(BASE_DIR),
                    close_fds=True,
                )
                self._json({"ok": True})
                return
            if path == "/api/run/stop":
                self._json({"ok": RUNNER.stop()})
                return
            if path == "/api/run/pause":
                self._json({"ok": RUNNER.pause()})
                return
            if path == "/api/run/resume":
                self._json({"ok": RUNNER.resume()})
                return
            if path == "/api/run/resume-finished":
                self._json({"ok": True, **RUNNER.resume_finished(payload.get("run_id"))}, HTTPStatus.CREATED)
                return
            if path == "/api/game/launch":
                self._json({"ok": True, **CALIBRATION.launch()})
                return
            if path == "/api/calibration/prepare":
                if RUNNER.status().get("running"):
                    raise RuntimeError("自动任务运行中，不能开始校准")
                self._json(
                    {"ok": True, **CALIBRATION.prepare(payload.get("ship", "pommern"))},
                    HTTPStatus.ACCEPTED,
                )
                return
            if path == "/api/calibration/action":
                self._json({"ok": True, **CALIBRATION.run_action()})
                return
            if path == "/api/calibration/confirm":
                confirmed = payload.get("confirmed")
                if not isinstance(confirmed, bool):
                    raise ValueError("confirmed 必须是布尔值")
                self._json({"ok": True, **CALIBRATION.confirm(confirmed)})
                return
            if path == "/api/calibration/cancel":
                self._json({"ok": True, **CALIBRATION.cancel()})
                return
            if path == "/api/resources":
                run_id = str(payload.get("run_id") or RUNNER.run_id or "")
                if not run_id:
                    raise ValueError("没有可关联的运行任务")
                entry_id = STORE.add_resources(
                    run_id,
                    payload.get("round_no", 0),
                    payload,
                    str(payload.get("note", "")),
                )
                self._json({"ok": True, "entry_id": entry_id}, HTTPStatus.CREATED)
                return
            if path == "/api/screenshots/clear":
                self._json({"ok": True, **clear_generated_screenshots()})
                return
            self._json({"error": "not_found"}, HTTPStatus.NOT_FOUND)
        except ElevationRequiredError as error:
            self._json(
                {"error": str(error), "code": "elevation_required"},
                HTTPStatus.CONFLICT,
            )
        except (ValueError, RuntimeError, json.JSONDecodeError) as error:
            self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)


_CONTROL_SERVER_MUTEX = None


def acquire_control_server_mutex():
    """Prevent two consoles from writing the same SQLite database.

    The control store is a single local SQLite file. Two console processes
    opening it concurrently can turn a transient disk error into a malformed
    database, so hold a per-session named mutex for the server lifetime.
    """
    global _CONTROL_SERVER_MUTEX
    if os.name != "nt":
        _CONTROL_SERVER_MUTEX = object()
        return _CONTROL_SERVER_MUTEX
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.wintypes.HANDLE
    kernel32.CreateMutexW.argtypes = (
        ctypes.wintypes.LPVOID,
        ctypes.wintypes.BOOL,
        ctypes.wintypes.LPCWSTR,
    )
    ctypes.set_last_error(0)
    handle = kernel32.CreateMutexW(
        None, False, "Local\woWsBotControlServerSingleInstance"
    )
    if not handle:
        return None
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        return None
    _CONTROL_SERVER_MUTEX = handle
    return handle


def main():
    if not ensure_elevated_control_server():
        return
    if acquire_control_server_mutex() is None:
        print("控制台已在运行；同一时间只允许一个控制台实例，避免数据库并发损坏")
        return 1
    host = os.environ.get("WOWS_PANEL_HOST", "127.0.0.1")
    # 8765 falls inside a Windows-reserved port block (Hyper-V/WSL dynamic
    # range 8753-8852) on some machines, which makes bind fail with
    # WinError 10013.  8899 is outside every observed reservation.
    port = int(os.environ.get("WOWS_PANEL_PORT", "8899"))
    wait_for_port = "--wait-for-port" in sys.argv
    deadline = time.monotonic() + (12.0 if wait_for_port else 0.0)
    while True:
        try:
            server = ThreadingHTTPServer((host, port), ControlHandler)
            break
        except OSError:
            if not wait_for_port or time.monotonic() >= deadline:
                raise
            time.sleep(0.2)
    url = f"http://{host}:{port}"
    print(f"战舰控制台已启动: {url}")
    updater.start_auto()
    telemetry.start()
    if (
        os.environ.get("WOWS_PANEL_NO_BROWSER") != "1"
        and "--no-browser" not in sys.argv
    ):
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        updater.stop_auto()
        telemetry.flush()
        server.server_close()


if __name__ == "__main__":
    main()
