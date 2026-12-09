"""Export local AI turns into a LLaMA-Factory style vision dataset.

Input: data/ai_turns.jsonl (written by tools/ai_operator.py) and its local
screenshots. Output stays on this machine; nothing is uploaded.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TURNS_PATH = ROOT / "data" / "ai_turns.jsonl"
OUTPUT_PATH = ROOT / "data" / "ai_dataset_llamafactory.jsonl"
SKILL_PATH = ROOT / "docs" / "ai_operator_skill.md"
GAME_PROMPT_PATH = ROOT / "docs" / "ai_wows_prompt.md"


def system_prompt():
    try:
        skill = SKILL_PATH.read_text(encoding="utf-8")
        game = GAME_PROMPT_PATH.read_text(encoding="utf-8")
        return f"{skill}\n\n{game}"
    except OSError:
        return "你是战舰世界操作员，只输出 JSON 动作。"


def build_dataset(input_path=TURNS_PATH, output_path=OUTPUT_PATH, *, limit=None):
    input_path, output_path = Path(input_path), Path(output_path)
    system = system_prompt()
    written = 0
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as out:
            for line in input_path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("type") != "turn":
                    continue
                shot = record.get("screenshot") or ""
                image_path = ROOT / shot if shot else None
                if not image_path or not image_path.exists():
                    continue
                action = record.get("action") or {}
                if not action.get("tool"):
                    continue
                user_text = json.dumps({
                    "state": record.get("state"),
                    "instruction": "根据画面和状态选择下一个工具动作。",
                }, ensure_ascii=False)
                assistant = json.dumps({
                    "tool": action.get("tool"), "args": action.get("args") or {},
                    "why": action.get("why", ""),
                }, ensure_ascii=False)
                sample = {
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": "<image>" + user_text},
                        {"role": "assistant", "content": assistant},
                    ],
                    "images": [str(image_path)],
                }
                out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                written += 1
                if limit and written >= limit:
                    break
    except OSError as error:
        return 0, f"{error}"
    return written, str(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(TURNS_PATH))
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    limit = args.limit if args.limit > 0 else None
    written, output = build_dataset(args.input, args.output, limit=limit)
    print(f"exported={written} output={output}")
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
