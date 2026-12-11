"""Built-in AI operator: JSON action parsing and prompt assembly."""
import importlib.util
import json
from pathlib import Path


def load_module():
    path = Path(__file__).resolve().parent.parent / "tools" / "ai_operator.py"
    spec = importlib.util.spec_from_file_location("ai_operator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_action_accepts_fenced_json():
    module = load_module()
    tool, args, why, thought, scene, detect = module.parse_action(
        '```json\n{"thought":"先转向","tool":"drive","args":{"throttle":1,"rudder":0.2},'
        '"why":"前进","scene":"战斗中","detect":{"hp":"63%","敌舰":3}}\n```')
    assert tool == "drive" and args["rudder"] == 0.2 and why == "前进"
    assert thought == "先转向"
    assert scene == "战斗中"
    assert detect == {"hp": "63%", "敌舰": "3"}


def test_parse_action_normalizes_common_tool_aliases():
    module = load_module()
    tool, args, why, _thought, _scene, detect = module.parse_action(
        '{"tool":"fire_weapon","args":{}}')
    assert tool == "fire"
    assert detect == {}
    tool, _, _, _, _, _ = module.parse_action('{"tool":"move","args":{"throttle":1}}')
    assert tool == "drive"


def test_parse_action_rejects_unknown_tool_and_missing_json():
    module = load_module()
    for text in ("not json", '{"tool":"teleport","args":{}}'):
        try:
            module.parse_action(text)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_system_prompt_lists_tools_and_json_contract():
    module = load_module()
    tools = [{"name": "drive", "description": "set throttle",
              "inputSchema": {"type": "object"}}]
    prompt = module.system_prompt("SKILL", "GAME", tools, True)
    assert "SKILL" in prompt and "drive" in prompt
    assert '"tool"' in prompt


def test_sash_memory_promotes_episodes_and_clears_recent(tmp_path):
    module = load_module()
    memory = module.SashMemory(path=tmp_path / "memory.json", recent=4, force_every=2)
    state = {"tick": 10, "health": .9, "speed_knots": 20,
             "minimap_contacts": [{"kind": "enemy"}], "movement_reason": ""}
    memory.record(state, "drive", {"throttle": 1}, "前进", "")
    memory.record(state, "drive", {"throttle": 1}, "前进", "发现敌舰，准备接敌")
    assert len(memory.episodes) == 1
    assert len(memory.recent) == 0
    assert memory.steps_since_thought == 0


def test_sash_memory_thinks_on_health_drop_and_enemy_change(tmp_path):
    module = load_module()
    memory = module.SashMemory(path=tmp_path / "memory.json")
    base = {"health": .9, "minimap_contacts": [{"kind": "enemy"}],
            "movement_reason": ""}
    memory.last_state = base
    assert memory.should_think({**base, "health": .7}, "") is True
    assert memory.should_think({**base, "minimap_contacts": []}, "") is True
    assert memory.should_think(base, "") is False


def test_sash_memory_persists_episodes(tmp_path):
    module = load_module()
    path = tmp_path / "memory.json"
    memory = module.SashMemory(path=path)
    memory.record({"health": .8}, "drive", {}, "前进", "保持航向")
    reloaded = module.SashMemory(path=path)
    assert len(reloaded.episodes) == 1
    assert reloaded.episodes[0]["thought"] == "保持航向"


def test_parse_action_sanitizes_the_detection_report():
    module = load_module()
    _tool, _args, _why, _thought, scene, detect = module.parse_action(json.dumps({
        "tool": "none",
        "scene": "  战斗中\n敌舰接近  ",
        "detect": {"hp": "63%\n", "敌舰": {"count": 3}, "空": ""},
    }))
    assert scene == "战斗中 敌舰接近"
    assert detect == {"hp": "63%", "敌舰": '{"count": 3}'}
    # A string report is folded into one field so nothing is dropped.
    *_, scene2, detect2 = module.parse_action(
        '{"tool":"none","scene":"港口","detect":"在港口，左侧船坞"}')
    assert scene2 == "港口"
    assert detect2 == {"summary": "在港口，左侧船坞"}


def test_detect_brief_is_one_short_line():
    module = load_module()
    line = module._detect_brief("战斗中", {"hp": "63%", "敌舰": "3 艘"})
    assert line == "场景=战斗中 · hp=63% · 敌舰=3 艘"
    assert module._detect_brief("", {}) == "模型未回报"
