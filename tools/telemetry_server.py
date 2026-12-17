"""Minimal anonymous usage counter and dashboard for the WoWS panel.

The client sends a random install id plus an event type (start / usage /
update) and elapsed seconds for usage. The server hashes the id with a
local secret and stores only the hash, timestamps and daily aggregates.
No account, ship, battle, screenshot, version or platform data is stored.

Run:
    python3 tools/telemetry_server.py --host 127.0.0.1 --port 8092 \
        --db /var/lib/wows-telemetry/telemetry.db
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

INSTALL_ID = re.compile(r"[0-9a-f]{32}")
DAY = 24 * 60 * 60
LOCAL_TZ = timezone(timedelta(hours=8))
DASHBOARD_PATH = Path(__file__).with_name("telemetry_dashboard.html")
REPORT_MAX_BYTES = 15 * 1024 * 1024
REPORT_MAX_TOTAL = 2 * 1024 * 1024 * 1024
REPORT_MAX_COUNT = 200


def local_day(now: float) -> str:
    return datetime.fromtimestamp(now, LOCAL_TZ).strftime("%Y-%m-%d")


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
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS daily (
                day TEXT NOT NULL,
                user_hash TEXT NOT NULL,
                seconds REAL NOT NULL DEFAULT 0,
                starts INTEGER NOT NULL DEFAULT 0,
                updates INTEGER NOT NULL DEFAULT 0,
                rounds_ok INTEGER NOT NULL DEFAULT 0,
                rounds_fail INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(day, user_hash)
            )"""
        )
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(daily)")}
        for column in ("rounds_ok", "rounds_fail"):
            if column not in columns:
                self.db.execute(
                    f"ALTER TABLE daily ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0"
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

    def record(self, payload: dict, now: float) -> int:
        install_id = str(payload.get("install_id") or "").lower()
        if not INSTALL_ID.fullmatch(install_id):
            raise ValueError("invalid install_id")
        event = str(payload.get("event") or "usage").lower()
        if event not in {"start", "usage", "update", "pulse", "round_ok", "round_fail"}:
            event = "usage"
        try:
            seconds = max(0.0, min(float(payload.get("seconds") or 0), 3600.0))
        except (TypeError, ValueError):
            seconds = 0.0
        user_hash = self.user_hash(install_id)
        day = local_day(now)
        with self.lock:
            self.db.execute(
                """INSERT INTO users(user_hash, first_seen, last_seen)
                   VALUES(?,?,?)
                   ON CONFLICT(user_hash) DO UPDATE SET last_seen=excluded.last_seen""",
                (user_hash, now, now),
            )
            self.db.execute(
                """INSERT INTO daily(day, user_hash, seconds, starts, updates, rounds_ok, rounds_fail)
                   VALUES(?,?,?,?,?,?,?)
                   ON CONFLICT(day, user_hash) DO UPDATE SET
                     seconds=daily.seconds+excluded.seconds,
                     starts=daily.starts+excluded.starts,
                     updates=daily.updates+excluded.updates,
                     rounds_ok=daily.rounds_ok+excluded.rounds_ok,
                     rounds_fail=daily.rounds_fail+excluded.rounds_fail""",
                (day, user_hash, seconds,
                 1 if event == "start" else 0,
                 1 if event == "update" else 0,
                 1 if event == "round_ok" else 0,
                 1 if event == "round_fail" else 0),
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
            today = local_day(now)
            today_users = self.db.execute(
                "SELECT COUNT(*) FROM daily WHERE day = ?", (today,)
            ).fetchone()[0]
            seconds, starts, updates, rounds_ok, rounds_fail = self.db.execute(
                """SELECT COALESCE(SUM(seconds),0), COALESCE(SUM(starts),0),
                          COALESCE(SUM(updates),0), COALESCE(SUM(rounds_ok),0),
                          COALESCE(SUM(rounds_fail),0) FROM daily"""
            ).fetchone()
        return {
            "active_7d": int(active7),
            "active_30d": int(active30),
            "total": int(total),
            "today_active": int(today_users),
            "usage_seconds": int(seconds),
            "starts": int(starts),
            "updates": int(updates),
            "rounds_ok": int(rounds_ok),
            "rounds_fail": int(rounds_fail),
            "generated_at": int(now),
        }

    def dashboard(self, now: float, days: int = 30) -> dict:
        summary = self.stats(now)
        today = datetime.fromtimestamp(now, LOCAL_TZ).date()
        start = (today - timedelta(days=days - 1)).isoformat()
        with self.lock:
            rows = self.db.execute(
                """SELECT day, COUNT(*), COALESCE(SUM(seconds),0),
                          COALESCE(SUM(starts),0), COALESCE(SUM(updates),0),
                          COALESCE(SUM(rounds_ok),0), COALESCE(SUM(rounds_fail),0)
                   FROM daily WHERE day >= ? GROUP BY day""",
                (start,),
            ).fetchall()
        by_day = {row[0]: row[1:] for row in rows}
        series = []
        for offset in range(days):
            day = (today - timedelta(days=days - 1 - offset)).isoformat()
            users, seconds, starts, updates, rounds_ok, rounds_fail = by_day.get(
                day, (0, 0, 0, 0, 0, 0))
            series.append({
                "day": day,
                "users": int(users),
                "seconds": int(seconds),
                "starts": int(starts),
                "updates": int(updates),
                "rounds_ok": int(rounds_ok),
                "rounds_fail": int(rounds_fail),
            })
        return {**summary, "days": days, "series": series}


class Handler(BaseHTTPRequestHandler):
    server_version = "WowsTelemetry/1.2"

    def log_message(self, fmt, *args):
        pass

    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict):
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        path = self.path.rstrip("/")
        if path in {"/stats", "/wows-telemetry/stats"}:
            self._json(HTTPStatus.OK, self.server.store.stats(time.time()))
            return
        if path in {"/dashboard-data", "/wows-telemetry/dashboard-data"}:
            self._json(HTTPStatus.OK, self.server.store.dashboard(time.time()))
            return
        if path in {"/dashboard", "/wows-telemetry/dashboard"}:
            try:
                body = DASHBOARD_PATH.read_bytes()
            except OSError:
                self._json(HTTPStatus.NOT_FOUND, {"error": "dashboard_missing"})
                return
            self._send(HTTPStatus.OK, body, "text/html; charset=utf-8")
            return
        if path in {"/healthz", "/wows-telemetry/healthz"}:
            self._json(HTTPStatus.OK, {"ok": True})
            return
        update_match = re.fullmatch(
            r"/(?:wows-telemetry/)?update/(wowws_bot_windows\.zip|VERSION)", path
        )
        if update_match:
            self._send_update_file(update_match.group(1))
            return
        self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def _send_update_file(self, name: str):
        update_dir = getattr(self.server, "update_dir", None)
        target = update_dir / name if update_dir else None
        if target is None or not target.is_file():
            self._json(HTTPStatus.NOT_FOUND, {"error": "update_missing"})
            return
        try:
            size = target.stat().st_size
            handle = open(target, "rb")
        except OSError:
            self._json(HTTPStatus.NOT_FOUND, {"error": "update_missing"})
            return
        content_type = ("application/zip" if name.endswith(".zip")
                        else "text/plain; charset=utf-8")
        with handle:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            shutil.copyfileobj(handle, self.wfile, 256 * 1024)

    def do_POST(self):
        path = self.path.rstrip("/")
        if path in {"/report", "/wows-telemetry/report"}:
            limit = REPORT_MAX_BYTES
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > limit:
                self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                           {"error": "report_too_large"})
                return
            data = self.rfile.read(length)
            if not data.startswith(b"PK"):
                self._json(HTTPStatus.BAD_REQUEST, {"error": "not_a_zip"})
                return
            digest = hashlib.sha256(data).hexdigest()[:12]
            directory = self.server.report_dir
            try:
                directory.mkdir(parents=True, exist_ok=True)
                name = f"{time.strftime('%Y%m%d_%H%M%S')}_{digest}.zip"
                (directory / name).write_bytes(data)
                reports = sorted(directory.glob("*.zip"),
                                 key=lambda item: item.stat().st_mtime, reverse=True)
                for stale in reports[REPORT_MAX_COUNT:]:
                    stale.unlink(missing_ok=True)
                reports = sorted(directory.glob("*.zip"),
                                 key=lambda item: item.stat().st_mtime, reverse=True)
                total = 0
                for index, item in enumerate(reports):
                    try:
                        total += item.stat().st_size
                    except OSError:
                        continue
                    if index >= REPORT_MAX_COUNT or total > REPORT_MAX_TOTAL:
                        item.unlink(missing_ok=True)
            except OSError as error:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR,
                           {"error": f"store_failed: {error}"})
                return
            self._json(HTTPStatus.OK, {"ok": True, "id": digest, "size": len(data)})
            return
        if path not in {"/heartbeat", "/wows-telemetry/heartbeat"}:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 4096)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("payload must be an object")
            total = self.server.store.record(payload, time.time())
        except (ValueError, json.JSONDecodeError) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        self._json(HTTPStatus.OK, {"ok": True, "total": total})


def serve(host: str, port: int, db: Path):
    store = Store(db)
    server = ThreadingHTTPServer((host, port), Handler)
    server.report_dir = Path(os.environ.get("WOWS_REPORT_DIR")
                             or db.parent / "reports")
    server.store = store
    server.update_dir = Path(os.environ.get("WOWS_UPDATE_DIR")
                             or db.parent / "releases")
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