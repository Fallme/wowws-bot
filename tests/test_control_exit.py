"""The console exit path stops work, closes the socket and ends the process."""
import pytest

import control_server


def test_exit_stops_the_runner_and_releases_the_port(monkeypatch):
    events = []

    class Process:
        def __init__(self):
            self.returncode = 0

        def wait(self, timeout=None):
            events.append(("wait", timeout))

        def poll(self):
            return self.returncode

    class Runner:
        def __init__(self):
            self.process = Process()

        def stop(self):
            events.append("stop")

    class Server:
        server_address = ("127.0.0.1", 8899)

        def shutdown(self):
            events.append("shutdown")

        def server_close(self):
            events.append("close")

    def fake_exit(code):
        events.append(("exit", code))
        raise SystemExit(code)

    monkeypatch.setattr(control_server, "RUNNER", Runner())
    monkeypatch.setattr(control_server.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(control_server.os, "_exit", fake_exit)
    control_server._EXITING = False

    with pytest.raises(SystemExit) as stopped:
        control_server.exit_control_server(Server())

    assert stopped.value.code == 0
    assert events[0] == "stop"
    assert ("wait", 3.5) in events
    assert events.index("shutdown") < events.index("close")
    assert events[-1] == ("exit", 0)