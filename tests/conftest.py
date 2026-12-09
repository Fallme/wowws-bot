import os

import pytest


@pytest.fixture(autouse=True)
def _no_frame_monitor(monkeypatch):
    """Tests patch time.monotonic; the 2 Hz sampler thread would consume it."""
    monkeypatch.setenv("WOWS_FRAME_MONITOR", "0")

@pytest.fixture(autouse=True)
def _no_telemetry(monkeypatch):
    """Unit tests must never send usage pulses or round counts."""
    monkeypatch.setenv("WOWS_TELEMETRY", "0")

@pytest.fixture(autouse=True)
def _isolated_hud_regions(monkeypatch, tmp_path):
    """Learned OCR regions stay in a temp file and never leak between tests."""
    import core.hud_layout as hud
    monkeypatch.setenv("WOWS_HUD_REGIONS", str(tmp_path / "hud_regions.json"))
    hud.reset_learned_regions()
    yield
    hud.reset_learned_regions()

@pytest.fixture(autouse=True)
def _no_ai_bridge(monkeypatch):
    """Tests constructing BattleBot must not bind the AI tool port."""
    monkeypatch.setenv("WOWS_AI_ENABLE", "0")
    monkeypatch.setenv("WOWS_AI_OPERATOR_DISABLE", "1")

@pytest.fixture(autouse=True)
def _three_map_attempts(monkeypatch):
    """Tests pin the historic three M-map attempts; production uses six."""
    import main
    monkeypatch.setattr(main, "TACTICAL_MAP_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(main, "OPENING_AUTOPILOT_CLICK_LIMIT", 3)
