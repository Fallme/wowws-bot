from __future__ import annotations

import json
import time

import pytest

from core import updater


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "DATA_DIR", tmp_path)
    monkeypatch.setattr(updater, "VERSION_PATH", tmp_path / "VERSION")
    monkeypatch.setattr(updater, "STATUS_PATH", tmp_path / "update_status.json")
    monkeypatch.setattr(updater, "INSTALL_ID_PATH", tmp_path / "install_id")
    monkeypatch.setattr(updater, "HEARTBEAT_STAMP_PATH", tmp_path / "heartbeat.json")
    monkeypatch.setattr(updater, "_STARTUP_CHECKED", False)
    monkeypatch.delenv("WOWS_HEARTBEAT_URL", raising=False)
    monkeypatch.delenv("WOWS_TELEMETRY_STATS_URL", raising=False)
    monkeypatch.delenv("WOWS_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("WOWS_UPDATE_CHECK_HOURS", raising=False)
    monkeypatch.delenv("WOWS_UPDATE_RETRY_MINUTES", raising=False)
    monkeypatch.setenv("WOWS_TELEMETRY", "0")


def _payload(latest: str = "2026.11.01.1", **extra):
    return {
        "current_version": "2026.11.01.1",
        "latest_version": latest,
        "update_available": latest != "2026.11.01.1",
        "local_ahead": False,
        "source": "test",
        "repo_url": "https://github.com/Fallme/wowws-bot",
        "commit": {},
        "github": {},
        "stats": {},
        "heartbeat": None,
        "error": "",
        "checked_at": time.time(),
        "cached": False,
        **extra,
    }


def test_version_state_compares_numeric_parts():
    assert updater.version_state("2026.10.31.1", "2026.11.01.1") == (True, False)
    assert updater.version_state("2026.11.02", "2026.11.01.1") == (False, True)
    assert updater.version_state("2026.11.01.1", "2026.11.01.1") == (False, False)
    assert updater.version_state("unknown", "2026.11.01.1") == (False, False)
    assert updater.version_state("2026.11.01.1", "unknown") == (False, False)


def test_install_id_is_stable_and_anonymous(tmp_path):
    first = updater.install_id()
    assert len(first) == 32
    assert all(char in "0123456789abcdef" for char in first)
    assert updater.install_id() == first
    assert (tmp_path / "install_id").read_text(encoding="utf-8") == first


def test_telemetry_is_opt_out_and_uses_the_public_collector(monkeypatch):
    calls = []

    def fake_http(url, **kwargs):
        calls.append((url, kwargs.get("data")))
        return b'{"ok":true}'

    monkeypatch.delenv("WOWS_TELEMETRY", raising=False)
    monkeypatch.delenv("WOWS_HEARTBEAT_URL", raising=False)
    monkeypatch.setattr(updater, "_http", fake_http)
    monkeypatch.setattr(updater, "_read_json", lambda _path: {})
    monkeypatch.setattr(updater, "_write_json", lambda *_args, **_kwargs: None)

    assert updater._send_heartbeat("1.0", 2) is True
    assert calls and calls[0][0] == updater.DEFAULT_HEARTBEAT_URL

    calls.clear()
    monkeypatch.setenv("WOWS_TELEMETRY", "0")
    assert updater._send_heartbeat("1.0", 2) is None
    assert calls == []


def test_telemetry_stats_default_to_the_public_collector(monkeypatch):
    seen = []

    def fake_http(url, **_kwargs):
        seen.append(url)
        return b'{"active_7d":2,"active_30d":5,"total":9}'

    monkeypatch.delenv("WOWS_TELEMETRY", raising=False)
    monkeypatch.delenv("WOWS_TELEMETRY_STATS_URL", raising=False)
    monkeypatch.setattr(updater, "_http", fake_http)
    stats = updater._telemetry_stats()
    assert seen == [updater.DEFAULT_STATS_URL]
    assert stats == {"active_7d": 2, "active_30d": 5, "total": 9}


def test_first_check_in_each_process_ignores_fresh_cache(monkeypatch):
    calls = []

    def fake_collect(force):
        calls.append(force)
        return _payload()

    monkeypatch.setattr(updater, "_collect", fake_collect)
    fresh = _payload(checked_at=time.time())
    (updater.STATUS_PATH).write_text(json.dumps(fresh), encoding="utf-8")

    first = updater.check_for_updates()
    assert calls == [False]
    assert first["cached"] is False

    second = updater.check_for_updates()
    assert calls == [False]
    assert second["cached"] is True

    monkeypatch.setattr(updater, "_STARTUP_CHECKED", False)
    third = updater.check_for_updates()
    assert calls == [False, False]
    assert third["cached"] is False


def test_force_bypasses_cache_even_after_startup(monkeypatch):
    calls = []
    monkeypatch.setattr(
        updater,
        "_collect",
        lambda force: calls.append(force) or _payload(cached=False),
    )
    updater.STATUS_PATH.write_text(json.dumps(_payload()), encoding="utf-8")
    updater.check_for_updates()
    result = updater.check_for_updates(force=True)
    assert calls == [False, True]
    assert result["cached"] is False


def test_collect_reports_update_and_persists_status(monkeypatch):
    updater.VERSION_PATH.write_text("2026.10.31.1\n", encoding="utf-8")
    monkeypatch.setattr(updater, "_remote_version", lambda: ("2026.11.01.1", "test"))
    monkeypatch.setattr(updater, "_latest_commit", lambda: {"message": "release"})
    monkeypatch.setattr(updater, "_github_traffic", lambda: {})
    monkeypatch.setattr(updater, "_telemetry_stats", lambda: {})
    monkeypatch.setattr(updater, "_send_heartbeat", lambda version, count=None: None)

    result = updater.check_for_updates()

    assert result["update_available"] is True
    assert result["local_ahead"] is False
    assert result["latest_version"] == "2026.11.01.1"
    assert result["error"] == ""
    saved = json.loads(updater.STATUS_PATH.read_text(encoding="utf-8"))
    assert saved["update_available"] is True
    assert saved["checked_at"] == result["checked_at"]


def test_network_failure_is_cached_briefly_then_retried(monkeypatch):
    calls = []
    monkeypatch.setattr(
        updater,
        "_collect",
        lambda force: calls.append(force) or _payload(
            latest="unknown", update_available=False, error="offline"
        ),
    )
    updater.STATUS_PATH.write_text(
        json.dumps(_payload(latest="unknown", update_available=False, error="offline")),
        encoding="utf-8",
    )
    updater.check_for_updates()
    cached = updater.check_for_updates()
    assert cached["cached"] is True
    assert cached["error"] == "offline"
    assert calls == [False]

    stale = _payload(latest="unknown", update_available=False, error="offline")
    stale["checked_at"] = time.time() - 20 * 60
    updater.STATUS_PATH.write_text(json.dumps(stale), encoding="utf-8")
    updater.check_for_updates()
    assert calls == [False, False]


def test_telemetry_stats_keep_people_and_person_times_separate(monkeypatch):
    def fake_http(url, **_kwargs):
        return (b'{"active_7d":9,"total":12,"today_active":3,'
                b'"starts":40,"updates":7,"rounds_ok":21}')

    monkeypatch.delenv("WOWS_TELEMETRY", raising=False)
    monkeypatch.setattr(updater, "_http", fake_http)
    stats = updater._telemetry_stats()
    # active_7d/total are unique installs (people); the rest are events.
    assert stats["active_7d"] == 9 and stats["total"] == 12
    assert stats["starts"] == 40 and stats["updates"] == 7
    assert stats["rounds_ok"] == 21 and stats["today_active"] == 3
