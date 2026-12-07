"""Anonymous usage pulses for the control panel.

Only a random install id, an event name and elapsed seconds are sent.
The collector hashes the id and stores daily aggregates.
"""
from __future__ import annotations

import json
import os
import threading
import time

from core import updater

_lock = threading.Lock()
_reporter: "UsageReporter | None" = None


def send(event: str, seconds: float = 0.0) -> bool:
    if not updater._telemetry_enabled():
        return False
    url = (os.environ.get("WOWS_HEARTBEAT_URL", "").strip()
           or updater.DEFAULT_HEARTBEAT_URL)
    payload = {
        "install_id": updater.install_id(),
        "event": event,
    }
    if seconds > 0:
        payload["seconds"] = round(min(float(seconds), 3600.0), 1)
    try:
        updater._http(
            url,
            method="POST",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            timeout=4.0,
        )
    except Exception:
        return False
    return True


class UsageReporter:
    def __init__(self, interval: float = 600.0):
        self.interval = max(60.0, float(interval))
        self._last_sent = time.monotonic()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        if self._thread is not None:
            return
        send("start")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.wait(self.interval):
            self.flush()

    def flush(self):
        now = time.monotonic()
        elapsed = max(0.0, now - self._last_sent)
        self._last_sent = now
        if elapsed >= 1:
            send("usage", elapsed)

    def stop(self):
        self._stop.set()
        self.flush()


def start() -> UsageReporter:
    global _reporter
    with _lock:
        if _reporter is None:
            _reporter = UsageReporter()
            _reporter.start()
        return _reporter


def flush() -> None:
    if _reporter is not None:
        _reporter.flush()