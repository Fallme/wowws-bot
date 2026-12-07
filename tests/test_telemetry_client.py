"""Client usage pulses send only id, event and seconds."""
from core import telemetry, updater


def test_round_event_sends_minimal_payload(monkeypatch):
    calls = []

    def fake_http(url, **kwargs):
        calls.append((url, kwargs.get("data")))
        return b"{}"

    monkeypatch.delenv("WOWS_TELEMETRY", raising=False)
    monkeypatch.delenv("WOWS_HEARTBEAT_URL", raising=False)
    monkeypatch.setattr(updater, "_http", fake_http)
    monkeypatch.setattr(updater, "install_id", lambda: "a" * 32)

    assert telemetry.send("round_ok")
    url, body = calls[0]
    assert url == updater.DEFAULT_HEARTBEAT_URL
    assert body.decode() == '{"install_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "event": "round_ok"}'


def test_disabled_telemetry_sends_nothing(monkeypatch):
    calls = []
    monkeypatch.setattr(updater, "_http", lambda *a, **k: calls.append(a))
    monkeypatch.setenv("WOWS_TELEMETRY", "0")
    assert telemetry.send("round_fail") is False
    assert calls == []