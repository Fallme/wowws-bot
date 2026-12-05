import os

import pytest


@pytest.fixture(autouse=True)
def _no_frame_monitor(monkeypatch):
    """Tests patch time.monotonic; the 2 Hz sampler thread would consume it."""
    monkeypatch.setenv("WOWS_FRAME_MONITOR", "0")
