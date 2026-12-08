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
    tool, args, why = module.parse_action(
        '```json\n{"tool":"drive","args":{"throttle":1,"rudder":0.2},"why":"前进"}\n```')
    assert tool == "drive" and args["rudder"] == 0.2 and why == "前进"


def test_parse_action_normalizes_common_tool_aliases():
    module = load_module()
    tool, args, why = module.parse_action('{"tool":"fire_weapon","args":{}}')
    assert tool == "fire"
    tool, _, _ = module.parse_action('{"tool":"move","args":{"throttle":1}}')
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
    prompt = module.system_prompt("SKILL", tools)
    assert "SKILL" in prompt and "drive" in prompt
    assert '"tool"' in prompt
