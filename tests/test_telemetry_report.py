"""Trainer report uploads land in the reports directory."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from tools.telemetry_server import Handler


def test_report_zip_is_stored(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.report_dir = tmp_path / "reports"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        payload = b"PK\x03\x04fakezipdata"
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_address[1]}/wows-telemetry/report",
            data=payload, method="POST",
            headers={"Content-Type": "application/zip"})
        with urllib.request.urlopen(request, timeout=5) as response:
            answer = json.loads(response.read())
        assert answer["ok"] is True and answer["size"] == len(payload)
        files = list((tmp_path / "reports").glob("*.zip"))
        assert len(files) == 1 and files[0].read_bytes() == payload
    finally:
        server.shutdown()


def test_report_must_be_a_zip(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.report_dir = tmp_path / "reports"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_address[1]}/report",
            data=b"notzip", method="POST")
        try:
            urllib.request.urlopen(request, timeout=5)
        except urllib.error.HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError("expected 400")
    finally:
        server.shutdown()
