"""Anonymous telemetry collector: dedupe, counts and validation."""
import json
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from tools.telemetry_server import Handler, Store


@pytest.fixture
def collector(tmp_path):
    store = Store(tmp_path / "telemetry.db")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.store = store
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base
    server.shutdown()
    server.server_close()


def post(base, payload):
    request = urllib.request.Request(
        base + "/heartbeat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=3) as response:
        return json.load(response)


def stats(base):
    with urllib.request.urlopen(base + "/stats", timeout=3) as response:
        return json.load(response)


def test_same_install_counts_once_and_recent_installs_are_active(collector):
    first = post(collector, {
        "install_id": "a" * 32, "version": "1.0", "platform": "win32",
        "git_events": 3,
    })
    second = post(collector, {
        "install_id": "a" * 32, "version": "1.1", "platform": "win32",
        "git_events": 5,
    })
    post(collector, {"install_id": "b" * 32, "version": "1.0"})

    result = stats(collector)
    assert first["total"] == 1
    assert second["total"] == 1
    assert result["total"] == 2
    assert result["active_7d"] == 2
    assert result["active_30d"] == 2
    assert set(result) >= {"active_7d", "active_30d", "total",
                           "today_active", "usage_seconds", "starts",
                           "updates", "generated_at"}


def test_only_a_salted_hash_is_stored(tmp_path):
    database = tmp_path / "telemetry.db"
    store = Store(database)
    store.record({"install_id": "a" * 32, "version": "secret", "platform": "x",
                  "event": "usage", "seconds": 90}, time.time())

    raw = database.read_bytes()
    assert b"a" * 32 not in raw
    assert b"secret" not in raw
    with sqlite3.connect(database) as db:
        columns = [row[1] for row in db.execute("PRAGMA table_info(users)")]
        rows = db.execute("SELECT * FROM users").fetchall()
    assert columns == ["user_hash", "first_seen", "last_seen"]
    assert len(rows) == 1


def test_daily_usage_starts_and_updates_are_aggregated(collector):
    for payload in (
        {"install_id": "e" * 32, "event": "start"},
        {"install_id": "e" * 32, "event": "usage", "seconds": 600},
        {"install_id": "e" * 32, "event": "usage", "seconds": 300},
        {"install_id": "e" * 32, "event": "update"},
        {"install_id": "e" * 32, "event": "round_ok"},
        {"install_id": "e" * 32, "event": "round_ok"},
        {"install_id": "e" * 32, "event": "round_fail"},
    ):
        post(collector, payload)
    result = stats(collector)
    assert result["usage_seconds"] == 900
    assert result["starts"] == 1
    assert result["updates"] == 1
    assert result["rounds_ok"] == 2
    assert result["rounds_fail"] == 1
    assert result["today_active"] == 1

    with urllib.request.urlopen(collector + "/dashboard-data", timeout=3) as response:
        dashboard = json.load(response)
    assert dashboard["days"] == 30 and len(dashboard["series"]) == 30
    today = dashboard["series"][-1]
    assert today["users"] == 1
    assert today["seconds"] == 900
    assert today["starts"] == 1 and today["updates"] == 1
    assert today["rounds_ok"] == 2 and today["rounds_fail"] == 1


def test_invalid_install_id_is_rejected_without_storing(collector):
    with pytest.raises(urllib.error.HTTPError) as error:
        post(collector, {"install_id": "not-an-id"})
    assert error.value.code == 400
    assert stats(collector)["total"] == 0


def test_stale_install_is_not_in_active_counts(tmp_path):
    store = Store(tmp_path / "telemetry.db")
    store.record({"install_id": "c" * 32}, time.time() - 40 * 24 * 3600)
    store.record({"install_id": "d" * 32}, time.time())
    result = store.stats(time.time())
    assert result["total"] == 2
    assert result["active_7d"] == 1
    assert result["active_30d"] == 1

def test_people_and_person_times_counted_separately(collector):
    for _ in range(3):
        post(collector, {"install_id": "c" * 32, "event": "start"})
    post(collector, {"install_id": "d" * 32, "event": "start"})

    result = stats(collector)
    # Two installations (people) but four start events (person-times).
    assert result["total"] == 2
    assert result["starts"] == 4


def test_update_files_are_served_with_content_length(tmp_path):
    store = Store(tmp_path / "telemetry.db")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.store = store
    server.update_dir = tmp_path / "releases"
    server.update_dir.mkdir()
    (server.update_dir / "VERSION").write_text("2026.12.17.3\n", encoding="utf-8")
    (server.update_dir / "wowws_bot_windows.zip").write_bytes(b"PK\x03\x04test")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/update/VERSION", timeout=3) as response:
            assert response.read().decode().strip() == "2026.12.17.3"
            assert response.headers["Content-Length"] == "14"
        with urllib.request.urlopen(base + "/update/wowws_bot_windows.zip", timeout=3) as response:
            assert response.read() == b"PK\x03\x04test"
            assert response.headers["Content-Type"].startswith("application/zip")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + "/update/other.zip", timeout=3)
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
