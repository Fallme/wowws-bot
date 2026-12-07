"""Minimal anonymous usage counter for the WoWS control panel.

The client sends one random install id. The server hashes it with a local
secret and keeps only the hash plus first/last-seen timestamps, so the
database cannot be used to identify a machine. No version, ship, battle,
account or screenshot data is accepted or stored.

Run:
    python3 tools/telemetry_server.py --host 127.0.0.1 --port 8092 \
        --db /var/lib/wows-telemetry/telemetry.db
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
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
        self.salt = self._load_salt(path)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS users (
                user_hash TEXT PRIMARY KEY,
                first_seen REAL NOT NULL,
                last_seen REAL NOT NULL
            )"""
        )
        self.db.commit()

    @staticmethod
    def _load_salt(database: Path) -> bytes:
        salt_path = database.with_suffix(".salt")
        try:
            value = salt_path.read_text(encoding="ascii").strip()
        except OSError:
            value = ""
        if not re.fullmatch(r"[0-9a-f]{32}", value):
            value = secrets.token_hex(16)
            salt_path.write_text(value, encoding="ascii")
        return bytes.fromhex(value)

    def user_hash(self, install_id: str) -> str:
        return hashlib.sha256(self.salt + install_id.encode("ascii")).hexdigest()

    def heartbeat(self, payload: dict, now: float) -> int:
        install_id = str(payload.get("install_id") or "").lower()
        if not INSTALL_ID.fullmatch(install_id):
            raise ValueError("invalid install_id")
        user_hash = self.user_hash(install_id)
        with self.lock:
            self.db.execute(
                """INSERT INTO users(user_hash, first_seen, last_seen)
                   VALUES(?,?,?)
                   ON CONFLICT(user_hash) DO UPDATE SET last_seen=excluded.last_seen""",
                (user_hash, now, now),
            )
            self.db.commit()
            total = self.db.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        return int(total)

    def stats(self, now: float) -> dict:
        with self.lock:
            total, active7, active30 = self.db.execute(
                """SELECT COUNT(*),
                          COALESCE(SUM(CASE WHEN last_seen >= ? THEN 1 ELSE 0 END),0),
                          COALESCE(SUM(CASE WHEN last_seen >= ? THEN 1 ELSE 0 END),0)
                   FROM users""",
                (now - 7 * DAY, now - 30 * DAY),
            ).fetchone()
        return {
            "active_7d": int(active7),
            "active_30d": int(active30),
            "total": int(total),
            "generated_at": int(now),
        }


class Handler(BaseHTTPRequestHandler):
    server_version = "WowsTelemetry/1.1"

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
            length = min(int(self.headers.get("Content-Length") or 0), 4096)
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