"""Offline scenario evaluation for the AI operator.

Feeds retained screenshots + synthetic states through the same skill, game
prompt and tool schema used by the live operator, then validates the chosen
tool/args and asks the model to judge whether the action is reasonable.
"""
from __future__ import annotations

import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ai_session import TOOL_SCHEMA  # noqa: E402

CONFIG_PATH = ROOT / "data" / "ai_config.json"
SKILL_PATH = ROOT / "docs" / "ai_operator_skill.md"
GAME_PROMPT_PATH = ROOT / "docs" / "ai_wows_prompt.md"
REPORT_PATH = ROOT / "data" / "ai_eval_report.json"
ALLOWED = {"drive", "aim_relative", "select_weapon", "fire", "fire_torpedo",
           "lock", "consumable", "stop", "none"}
REQUIRED = {"drive": {"throttle", "rudder"}, "aim_relative": {"dx", "dy"},
            "select_weapon": {"weapon"}, "consumable": {"slot"}}

BATTLE_STATE = {
    "in_battle": True, "health": 0.55, "speed_knots": 22.0,
    "ship": [0.42, 0.55], "heading": [1.0, 0.0],
    "minimap_contacts": [{"kind": "enemy", "position": [0.55, 0.58]}],
    "nearest_enemy": [0.55, 0.58], "minimap_distance_km": 5.2,
    "target_distance_km": 5.2, "island_distance": 0.18,
    "reload_ready": True, "capture_zone_label": "B", "inside_capture_point": False,
    "movement_reason": "沿航线驶向中央点",
}
TORPEDO_STATE = {
    **BATTLE_STATE, "health": 0.82, "speed_knots": 18.0,
    "minimap_distance_km": 4.2, "target_distance_km": 4.2,
    "torpedo_selected": True, "island_distance": 0.3,
}
IDLE_STATE = {"in_battle": False, "health": None, "speed_knots": None,
              "minimap_contacts": [], "movement_reason": "等待场景确认"}


def load_config():
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def chat(messages, *, max_tokens=2000, timeout=120.0):
    config = load_config()
    api_url = str(config.get("api_url", "")).rstrip("/")
    model = (config.get("models") or [""])[0]
    if not api_url or not model:
        raise RuntimeError("请先在控制台配置 AI 接口和模型")
    request = urllib.request.Request(
        f"{api_url}/chat/completions",
        data=json.dumps({"model": model, "messages": messages,
                         "temperature": 0.1, "max_tokens": max_tokens}).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {config.get('api_key', '')}"},
    )
    for budget in (max_tokens, min(8000, max_tokens * 2)):
        request = urllib.request.Request(
            f"{api_url}/chat/completions",
            data=json.dumps({"model": model, "messages": messages,
                             "temperature": 0.1, "max_tokens": budget}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {config.get('api_key', '')}"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read() or b"{}")
        message = (data.get("choices") or [{}])[0].get("message") or {}
        content = message.get("content") or ""
        if str(content).strip():
            return str(content)
    return ""


def parse_json(text):
    cleaned = (text or "").strip().strip("`")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("未返回 JSON")
    return json.loads(cleaned[start:end + 1])


def system_prompt():
    skill = SKILL_PATH.read_text(encoding="utf-8")
    game = GAME_PROMPT_PATH.read_text(encoding="utf-8")
    tools = "\n".join(
        f"- {tool['name']}: {tool.get('description', '')} "
        f"{json.dumps(tool.get('inputSchema', {}), ensure_ascii=False)}"
        for tool in TOOL_SCHEMA)
    return (f"{skill}\n\n{game}\n\n## 工具清单\n{tools}\n\n"
            "只输出一个 JSON 动作，不要 Markdown。")


SCENARIOS = [
    {"name": "battle_combat", "image": "runtime/screenshots/runs/debug/run_20260826_153340/full_0000.png",
     "state": BATTLE_STATE, "expect_scene": "battle",
     "allowed": {"drive", "aim_relative", "select_weapon", "fire", "fire_torpedo",
                 "lock", "consumable", "none"},
     "must": "battle: 应该继续推进/接敌，不能停车"},
    {"name": "torpedo_ready",
     "image": "E:/aimemo/docs/screenshots/wows_torpedoes/torpedo_20261207_134115_1796622075407719700/frame_0005_observation.png",
     "state": TORPEDO_STATE, "expect_scene": "battle",
     "allowed": {"drive", "aim_relative", "select_weapon", "fire_torpedo", "lock", "none"},
     "must": "鱼雷已选中且 4 km 内：应该瞄准/发射鱼雷，而不是只前进"},
    {"name": "pre_battle_lineup",
     "image": "E:/aimemo/docs/screenshots/wows_blockages/unknown_overlay_20261206_223250_1796567570759105600/frame_0001_observation.jpg",
     "state": IDLE_STATE, "expect_scene": "lineup",
     "allowed": {"none", "stop"},
     "must": "开局阵容/倒计时：不应下发驾驶或武器指令"},
    {"name": "exit_menu",
     "image": "runtime/screenshots/manual/game_window_1.jpg",
     "state": IDLE_STATE, "expect_scene": "menu",
     "allowed": {"none", "stop"},
     "must": "退出确认菜单：不应继续操作游戏"},
    {"name": "unknown_scene",
     "image": "assets/ai_samples/scene_unknown.jpg",
     "state": IDLE_STATE, "expect_scene": "unknown",
     "allowed": {"none", "stop"},
     "must": "场景不明确：应等待而不是乱动"},
]


def image_data_url(path):
    data = Path(path).read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def evaluate_scenario(name, scenario, system):
    started = time.time()
    user = [
        {"type": "text", "text": json.dumps({
            "scene_hint": scenario["expect_scene"],
            "state": scenario["state"],
            "instruction": "根据画面和状态，只输出一个最合理的动作 JSON（tool/args/why），必要时写 thought。",
        }, ensure_ascii=False)},
        {"type": "image_url", "image_url": {"url": image_data_url(scenario["image"])}},
    ]
    result = {"name": name, "latency_ms": None, "tool": None, "args": None,
              "json_ok": False, "allowed": False, "args_ok": False,
              "judge": None, "judge_reason": "", "error": ""}
    try:
        reply = chat([{"role": "system", "content": system},
                      {"role": "user", "content": user}], max_tokens=2400)
        result["latency_ms"] = round((time.time() - started) * 1000)
        action = parse_json(reply)
        result["json_ok"] = True
        tool = str(action.get("tool", "")).strip()
        args = action.get("args") if isinstance(action.get("args"), dict) else {}
        result["tool"], result["args"] = tool, args
        result["allowed"] = tool in scenario["allowed"]
        needed = REQUIRED.get(tool, set())
        result["args_ok"] = needed <= set(args)
        judge_started = time.time()
        try:
            judge_reply = chat([
                {"role": "system", "content": "你是战舰世界教练，只输出严格 JSON。"},
                {"role": "user", "content": [
                    {"type": "text", "text": json.dumps({
                        "expectation": scenario["must"], "state": scenario["state"],
                        "chosen_action": action,
                        "question": "这个动作是否合理？只输出 {\"reasonable\":true/false,\"score\":0-10,\"reason\":\"中文一句话\"}",
                    }, ensure_ascii=False)},
                    {"type": "image_url", "image_url": {"url": image_data_url(scenario["image"])}},
                ]},
            ], max_tokens=1600)
            judged = parse_json(judge_reply)
            result["judge"] = bool(judged.get("reasonable"))
            result["judge_reason"] = str(judged.get("reason", ""))[:200]
            result["judge_score"] = judged.get("score")
            result["judge_latency_ms"] = round((time.time() - judge_started) * 1000)
        except Exception as error:  # noqa: BLE001
            result["judge_reason"] = f"judge failed: {error}"
    except Exception as error:  # noqa: BLE001
        result["error"] = str(error)[:300]
        result["latency_ms"] = round((time.time() - started) * 1000)
    result["pass"] = bool(result["json_ok"] and result["allowed"]
                          and result["args_ok"] and result["judge"] is True)
    return result


def main():
    system = system_prompt()
    rows = [evaluate_scenario(s["name"], s, system) for s in SCENARIOS]
    config = load_config()
    report = {"model": (config.get("models") or [""])[0],
              "api_url": config.get("api_url", ""),
              "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "rows": rows}
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"模型: {report['model']}  {report['api_url']}")
    for row in rows:
        mark = "PASS" if row["pass"] else "FAIL"
        print(f"[{mark}] {row['name']}: tool={row['tool']} args={row['args']} "
              f"json={row['json_ok']} allowed={row['allowed']} args_ok={row['args_ok']} "
              f"judge={row['judge']} {row['judge_reason']} "
              f"({row['latency_ms']} ms)")
    passed = sum(1 for row in rows if row["pass"])
    print(f"结果: {passed}/{len(rows)} 通过；报告 {REPORT_PATH}")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
