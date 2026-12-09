"""Local training data: outcome backfill, round review and export."""
import importlib.util
import json
from pathlib import Path


def load_operator():
    path = Path(__file__).resolve().parent.parent / "tools" / "ai_operator.py"
    spec = importlib.util.spec_from_file_location("ai_operator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_export():
    path = Path(__file__).resolve().parent.parent / "tools" / "ai_export_dataset.py"
    spec = importlib.util.spec_from_file_location("ai_export_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def state(tick, health, enemies=1, reason=""):
    return {"tick": tick, "in_battle": True, "health": health,
            "ship": [0.4, 0.5], "minimap_contacts": [{"kind": "enemy"}] * enemies,
            "movement_reason": reason}


def test_logger_backfills_outcome_and_writes_round_review(tmp_path):
    module = load_operator()
    turns = tmp_path / "turns.jsonl"
    logger = module.TrainingLogger(turns_path=turns, shots_dir=tmp_path / "shots",
                                   save_every=1)
    first = state(10, .9)
    logger.observe(first)
    logger.log_turn(first, b"\xff\xd8shot", {"tool": "drive", "args": {}}, {"ok": True},
                    "", 120, True)
    second = state(11, .8, enemies=0)
    logger.observe(second)
    logger.log_turn(second, b"\xff\xd8shot", {"tool": "fire", "args": {}}, {"ok": False},
                    "开火失败", 90, False)
    review = logger.observe(state(1, 1.0))
    assert review and review["turns"] == 2
    assert review["errors"] == 1
    assert review["hp_start"] == .9 and review["hp_end"] == .8
    records = [json.loads(line) for line in turns.read_text(encoding="utf-8").splitlines()]
    turns_records = [r for r in records if r["type"] == "turn"]
    assert turns_records[0]["result"]["hp_delta"] == -0.1
    assert turns_records[0]["result"]["enemy_delta"] == -1
    assert turns_records[0]["screenshot"].endswith(".jpg")


def test_export_builds_llamafactory_samples(tmp_path, monkeypatch):
    module = load_export()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    shots = tmp_path / "data" / "ai_shots"
    shots.mkdir(parents=True)
    (shots / "round001_turn00001.jpg").write_bytes(b"\xff\xd8fake")
    turns = tmp_path / "data" / "ai_turns.jsonl"
    turns.write_text(json.dumps({
        "type": "turn", "round": 1, "turn": 1,
        "state": {"health": .8}, "screenshot": "data/ai_shots/round001_turn00001.jpg",
        "action": {"tool": "drive", "args": {"throttle": 1}, "why": "前进"},
        "tool_response": {"ok": True},
    }) + "\n", encoding="utf-8")
    output = tmp_path / "data" / "dataset.jsonl"
    count, path = module.build_dataset(turns, output)
    assert count == 1
    sample = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert sample["images"][0].endswith("round001_turn00001.jpg")
    assert "[0]" not in sample["messages"][2]["content"]
    assert json.loads(sample["messages"][2]["content"])["tool"] == "drive"
