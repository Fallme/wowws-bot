import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import bot as runtime
from bot import BattleBot
from core.events import RuntimeEvent
from core.tracking import PoseReacquisition
from core.trajectory import TrajectoryRecorder
from strategy.helm_model import MapMotion
from tools.review_voyage import Voyage
from tests.test_battle_navigation import FixtureDistanceReader, FixtureVision, RecordingGamepad


def test_jump_is_not_used_until_fresh_consistent_fixes_even_at_high_fps():
    gate = PoseReacquisition()
    def observe(point, now):
        return gate.update(point, now, (.2, .2), 0., 500, 50., .15)
    assert observe((.75, .75), 1.) == "rejected_jump"
    assert observe((.21, .2), 1.2) == "fresh"
    assert observe((.75, .75), 10.) == "rejected_jump"
    assert observe(None, 10.2) == "missing"
    answers = [observe((.75, .75), 11.+i/20) for i in range(15)]
    assert "reacquired" not in answers[:8] and "reacquired" in answers[8:]


def test_course_requires_travel_not_just_bow_or_pixel_noise():
    motion = MapMotion()
    for t, x in [(0., .2), (3., .201), (6., .21)]:
        motion.observe((x, .3), t, 50., pixel_span=500)
        if t < 6:
            assert motion.fresh_course(t) is None
    assert motion.fresh_course(6.) == pytest.approx((1., 0.))
    assert motion.fresh_course(12.) is None


def test_identical_crop_reclassified_as_grid_preserves_static_reference():
    vision = SimpleNamespace(minimap_bounds=(20, 20, 420, 420), minimap_bounds_source="ratio_fallback")
    bot = BattleBot(0, {}, vision=vision, gamepad=object(), distance_reader=object())
    bot._synchronize_minimap_geometry((400, 400))
    bot._battle_map_islands = [{"points": [[.2,.3],[.3,.3],[.3,.4]]}]
    vision.minimap_bounds_source = "grid"
    bot._synchronize_minimap_geometry((400, 400))
    assert bot._battle_map_islands and bot._map_epoch == 0


def test_versioned_replay_separates_unknown_empty_and_multiple_contacts(tmp_path):
    folder = tmp_path/"run_test"
    recorder = TrajectoryRecorder(folder, archive_root=tmp_path/"replays")
    contacts = [dict(kind="enemy", position=p) for p in [[.2,.28], [.83,.63]]]
    terrain = [dict(points=[[.18,.45],[.29,.44],[.25,.52]])]
    def event(i, topic, **p):
        recorder(RuntimeEvent(i, topic, 100+i, p))
    event(0, "battle.started", ship="Test", map_span_km=50)
    for i in range(5):
        epoch = int(i == 4)
        geometry = dict(epoch=epoch, shape=[280,280], bounds=[0,0,280,280], source="grid")
        recorder.observe_minimap(np.full((64,64,3), 48+i, np.uint8), epoch, i)
        event(i, "battle.tick", tick=i, observed_at=10+i, minimap_player=[.4+i*.002,.4],
              minimap_heading=[0,-1], heading_source="bow", ground_course=[1,0],
              minimap_contacts=contacts if i==1 else [], contact_scan="unavailable" if i==2 else "observed",
              map_geometry=None if i==2 else geometry, island_layer_state="confirmed", minimap_islands=terrain,
              pose_source="cached" if i==2 else "fresh", player_pose_cached=i==2)
    event(6, "battle.diagnostics_completed", round_number=3, outcome="victory")
    recorder.close()
    archive = tmp_path/"replays"/folder.name
    voyage = Voyage(archive)
    assert [p["enemies"] for p in voyage.points] == [[], contacts, None, [], []]
    assert [p["map_revision"] for p in voyage.points] == [1,1,None,1,2]
    assert voyage.points[2]["position"] is None and voyage.points[1]["heading_deg"] == 0
    assert voyage.points[1]["course_deg"] == 90
    assert not recorder.connected(voyage.points[3],voyage.points[4])
    assert voyage.layers[2]["islands"] == terrain
    assert len(list(archive.glob("minimap_*.png"))) == 2
    assert json.loads((archive/"replay.json").read_text())["round_number"] == 3
    x,y = [int(30+v*740) for v in contacts[0]["position"]]
    assert tuple(voyage.frame(1)[y,x]) == (50,60,240)
    assert tuple(voyage.frame(0)[y,x]) != (50,60,240)
    assert tuple(voyage.frame(3)[y,x]) != (50,60,240)


def test_archives_real_hud_crop_and_all_confirmed_contacts_without_game_input(tmp_path, monkeypatch):
    frame = cv2.imread(str(Path("tests/fixtures/live_battle.png")))
    monkeypatch.setattr(runtime, "DEFAULT_DEBUG_ROOT", tmp_path)
    bot = BattleBot(1, {"name":"fixture"}, vision=FixtureVision(frame), gamepad=RecordingGamepad(),
                    distance_reader=FixtureDistanceReader())
    bot.reset(preserve_movement=True)
    for _ in range(3):  # repeated screenshot for pipeline verification, not real motion
        analysis = bot.analyze()
        bot._finish_tick(analysis)
    run = bot.complete_round_diagnostics(1, outcome="offline_fixture")
    archive = tmp_path/"replays"/run.name
    voyage = Voyage(archive)
    last = voyage.points[-1]
    assert last["pose_source"] == "fresh" and last["heading_source"] == "bow"
    assert last["enemies"] and last["enemies"] == analysis.minimap_contacts
    layer = voyage.layers[last["map_revision"]]
    assert layer["islands"] and layer["island_state"] == "confirmed"
    crop = cv2.imread(str(archive/layer["image"]))
    x1,y1,x2,y2 = layer["geometry"]["bounds"]
    assert np.array_equal(crop, frame[y1:y2,x1:x2])
    assert voyage.frame(2).shape == (850,800,3)
