"""Anonymous activity collector for the WoWS control panel.

Stores only a random install id, program version, platform and a local
update-counter. No account, ship, battle or screenshot data is accepted.

Run:
    python3 tools/telemetry_server.py --host 127.0.0.1 --port 8092 \
        --db /var/lib/wows-telemetry/telemetry.db
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

INSTALL_ID = re.compile(r"[0-9a-f]{32}")
DAY = 24 * 60 * 60


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS installs (
                install_id TEXT PRIMARY KEY,
                first_seen REAL NOT NULL,
                last_seen REAL NOT NULL,
                version TEXT NOT NULL DEFAULT '',
                platform TEXT NOT NULL DEFAULT '',
                git_events INTEGER NOT NULL DEFAULT 0
            )"""
        )
        self.db.commit()

    def heartbeat(self, payload: dict, now: float) -> int:
        install_id = str(payload.get("install_id") or "").lower()
        if not INSTALL_ID.fullmatch(install_id):
            raise ValueError("invalid install_id")
        version = str(payload.get("version") or "")[:40]
        platform = str(payload.get("platform") or "")[:40]
        try:
            git_events = max(0, min(int(payload.get("git_events") or 0), 10**9))
        except (TypeError, ValueError):
            git_events = 0
        with self.lock:
            self.db.execute(
                """INSERT INTO installs(install_id, first_seen, last_seen, version, platform, git_events)
                   VALUES(?,?,?,?,?,?)
                   ON CONFLICT(install_id) DO UPDATE SET
                     last_seen=excluded.last_seen,
                     version=excluded.version,
                     platform=excluded.platform,
                     git_events=MAX(installs.git_events, excluded.git_events)""",
                (install_id, now, now, version, platform, git_events),
            )
            self.db.commit()
            row = self.db.execute("SELECT COUNT(*) FROM installs").fetchone()
        return int(row[0])

    def stats(self, now: float) -> dict:
        with self.lock:
            total, git_events, active7, active30 = self.db.execute(
                """SELECT COUNT(*), COALESCE(SUM(git_events),0),
                          COALESCE(SUM(CASE WHEN last_seen >= ? THEN 1 ELSE 0 END),0),
                          COALESCE(SUM(CASE WHEN last_seen >= ? THEN 1 ELSE 0 END),0)
                   FROM installs""",
                (now - 7 * DAY, now - 30 * DAY),
            ).fetchone()
        return {
            "active_7d": int(active7),
            "active_30d": int(active30),
            "total": int(total),
            "git_events": int(git_events),
            "generated_at": int(now),
        }


class Handler(BaseHTTPRequestHandler):
    server_version = "WowsTelemetry/1.0"

    def log_message(self, fmt, *args):
        pass

    def _json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path.rstrip("/") in {"/stats", "/wows-telemetry/stats"}:
            self._json(HTTPStatus.OK, self.server.store.stats(time.time()))
            return
        if self.path.rstrip("/") in {"/healthz", "/wows-telemetry/healthz"}:
            self._json(HTTPStatus.OK, {"ok": True})
            return
        self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self):
        if self.path.rstrip("/") not in {"/heartbeat", "/wows-telemetry/heartbeat"}:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 8192)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("payload must be an object")
            total = self.server.store.heartbeat(payload, time.time())
        except (ValueError, json.JSONDecodeError) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        self._json(HTTPStatus.OK, {"ok": True, "total": total})


def serve(host: str, port: int, db: Path):
    store = Store(db)
    server = ThreadingHTTPServer((host, port), Handler)
    server.store = store
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--db", default="data/telemetry.db")
    args = parser.parse_args()
    serve(args.host, args.port, Path(args.db))


if __name__ == "__main__":
    main()