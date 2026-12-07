"""Anonymous telemetry collector: dedupe, counts and validation."""
import json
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
    assert result["git_events"] == 5


def test_invalid_install_id_is_rejected_without_storing(collector):
    with pytest.raises(urllib.error.HTTPError) as error:
        post(collector, {"install_id": "not-an-id"})
    assert error.value.code == 400
    assert stats(collector)["total"] == 0


def test_stale_install_is_not_in_active_counts(tmp_path):
    store = Store(tmp_path / "telemetry.db")
    store.heartbeat({"install_id": "c" * 32}, time.time() - 40 * 24 * 3600)
    store.heartbeat({"install_id": "d" * 32}, time.time())
    result = store.stats(time.time())
    assert result["total"] == 2
    assert result["active_7d"] == 1
    assert result["active_30d"] == 1