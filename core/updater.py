"""Repository update checks and optional anonymous activity heartbeat."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any

logger = logging.getLogger("updater")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VERSION_PATH = BASE_DIR / "VERSION"
STATUS_PATH = DATA_DIR / "update_status.json"
INSTALL_ID_PATH = DATA_DIR / "install_id"
HEARTBEAT_STAMP_PATH = DATA_DIR / "heartbeat.json"
UPDATE_PREFS_PATH = DATA_DIR / "update_prefs.json"
DEFAULT_HEARTBEAT_URL = "https://aimemo.online/wows-telemetry/heartbeat"
DEFAULT_STATS_URL = "https://aimemo.online/wows-telemetry/stats"
DEFAULT_REPO = "Fallme/wowws-bot"
DEFAULT_UPDATE_MIRROR = "https://aimemo.online/wows-telemetry/update"
USER_AGENT = "wowws-bot-updater/1.0"

_LOCK = threading.Lock()
_STOP = threading.Event()
_THREAD: threading.Thread | None = None
_STARTUP_CHECKED = False


def repo_slug() -> str:
    return (os.environ.get("WOWS_UPDATE_REPO") or DEFAULT_REPO).strip() or DEFAULT_REPO


def repo_url() -> str:
    return f"https://github.com/{repo_slug()}"


def update_mirror_url() -> str:
    return (os.environ.get("WOWS_UPDATE_MIRROR") or DEFAULT_UPDATE_MIRROR).strip().rstrip("/")


def local_version() -> str:
    try:
        value = VERSION_PATH.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return "unknown"
    return value.splitlines()[0].strip() if value else "unknown"


def _version_key(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", str(value or "")))


def version_state(current: str, latest: str) -> tuple[bool, bool]:
    """Return (update_available, local_ahead) for two version strings."""
    if not latest or latest == "unknown":
        return False, False
    current_key = _version_key(current)
    latest_key = _version_key(latest)
    if current_key and latest_key and current_key != latest_key:
        return latest_key > current_key, latest_key < current_key
    if current == "unknown":
        return False, False
    return latest != current, False


def install_id() -> str:
    try:
        value = INSTALL_ID_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        value = ""
    if not re.fullmatch(r"[0-9a-f]{32}", value or ""):
        value = uuid.uuid4().hex
        try:
            INSTALL_ID_PATH.parent.mkdir(parents=True, exist_ok=True)
            INSTALL_ID_PATH.write_text(value, encoding="utf-8")
        except OSError:
            logger.debug("无法保存匿名安装编号", exc_info=True)
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        logger.debug("无法保存更新检查结果", exc_info=True)


def _http(url: str, *, method: str = "GET", data: bytes | None = None,
          headers: dict[str, str] | None = None, timeout: float = 5.0) -> bytes:
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"User-Agent": USER_AGENT, **(headers or {})},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _remote_version() -> tuple[str, str]:
    repo = repo_slug()
    errors = []
    token = _github_token()
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    mirror = update_mirror_url()
    if mirror:
        try:
            value = _http(f"{mirror}/VERSION", timeout=5.0).decode("utf-8", "replace").strip()
            if value:
                return value.splitlines()[0].strip(), "aimemo-mirror"
        except (OSError, urllib.error.URLError):
            pass
    # The contents API is the most reliable source on networks where
    # raw.githubusercontent.com or jsDelivr is throttled.
    for url in (
        f"https://api.github.com/repos/{repo}/contents/VERSION?ref=main",
        f"https://ghproxy.net/https://api.github.com/repos/{repo}/contents/VERSION?ref=main",
    ):
        try:
            payload = json.loads(_http(url, headers=headers, timeout=5.0))
            content = payload.get("content") or ""
            value = base64.b64decode(content).decode("utf-8", "replace").strip()
        except (
            OSError,
            urllib.error.URLError,
            json.JSONDecodeError,
            ValueError,
        ) as error:
            errors.append(f"github-api: {error}")
            continue
        if value:
            return value.splitlines()[0].strip(), "github-api"
        errors.append("github-api: empty")
    attempts = (
        (f"https://cdn.jsdelivr.net/gh/{repo}@main/VERSION", "jsdelivr"),
        (f"https://raw.githubusercontent.com/{repo}/main/VERSION", "github-raw"),
        (
            f"https://ghproxy.net/https://raw.githubusercontent.com/{repo}/main/VERSION",
            "ghproxy",
        ),
    )
    for url, source in attempts:
        try:
            value = _http(url, timeout=5.0).decode("utf-8", "replace").strip()
        except (OSError, urllib.error.URLError) as error:
            errors.append(f"{source}: {error}")
            continue
        if value:
            return value.splitlines()[0].strip(), source
        errors.append(f"{source}: empty")
    raise RuntimeError("; ".join(errors) or "no update source")


def _latest_commit() -> dict[str, Any]:
    repo = repo_slug()
    token = _github_token()
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    attempts = (
        f"https://api.github.com/repos/{repo}/commits/main",
        f"https://ghproxy.net/https://api.github.com/repos/{repo}/commits/main",
    )
    for url in attempts:
        try:
            payload = json.loads(_http(url, headers=headers, timeout=5.0))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
            logger.debug("提交信息读取失败: %s", error)
            continue
        commit = payload.get("commit") or {}
        author = commit.get("author") or {}
        return {
            "sha": payload.get("sha", ""),
            "message": (commit.get("message") or "").splitlines()[0][:160],
            "date": author.get("date", ""),
            "url": payload.get("html_url", repo_url()),
        }
    return {}


def _github_token() -> str:
    token = os.environ.get("WOWS_GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        return (DATA_DIR / "github_token").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _github_traffic() -> dict[str, Any]:
    token = _github_token()
    if not token:
        return {}
    repo = repo_slug()
    headers = {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}"}
    result: dict[str, Any] = {}
    for key, path in (("clones", "traffic/clones"), ("views", "traffic/views")):
        try:
            payload = json.loads(_http(
                f"https://api.github.com/repos/{repo}/{path}",
                headers=headers,
                timeout=5.0,
            ))
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            continue
        result[f"{key}_count_14d"] = int(payload.get("count") or 0)
        result[f"{key}_unique_14d"] = int(payload.get("uniques") or 0)
    return result


def _telemetry_enabled() -> bool:
    return os.environ.get("WOWS_TELEMETRY", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def _telemetry_stats() -> dict[str, Any]:
    if not _telemetry_enabled():
        return {}
    url = (os.environ.get("WOWS_TELEMETRY_STATS_URL", "").strip()
           or DEFAULT_STATS_URL)
    if not url:
        return {}
    try:
        payload = json.loads(_http(url, timeout=5.0))
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
        logger.debug("活跃统计读取失败: %s", error)
        return {}
    result = {}
    # People come from the server's unique-install table; the counters below
    # are events (person-times) and are labelled as such in the console.
    for key in ("active_7d", "active_30d", "total", "today_active",
                "starts", "updates", "rounds_ok", "rounds_fail"):
        try:
            if payload.get(key) is not None:
                result[key] = int(payload[key])
        except (TypeError, ValueError):
            pass
    return result


def _send_heartbeat(version: str, count: int | None = None) -> bool | None:
    if not _telemetry_enabled():
        return None
    url = (os.environ.get("WOWS_HEARTBEAT_URL", "").strip()
           or DEFAULT_HEARTBEAT_URL)
    if not url:
        return None
    interval = float(os.environ.get("WOWS_HEARTBEAT_HOURS", "12"))
    stamp = _read_json(HEARTBEAT_STAMP_PATH)
    now = time.time()
    if count == stamp.get("git_events") and now - float(stamp.get("sent_at") or 0) < max(3600.0, interval * 3600):
        return bool(stamp.get("sent_at"))
    payload = json.dumps(
        {
            # Only the random local id and the event type are transmitted.
            # Version, platform and counters stay on the user's machine.
            "install_id": install_id(),
            "event": "update",
        },
        ensure_ascii=False,
    ).encode("utf-8")
    try:
        _http(
            url,
            method="POST",
            data=payload,
            headers={"Content-Type": "application/json"},
            timeout=4.0,
        )
    except (OSError, urllib.error.URLError) as error:
        logger.debug("匿名活跃心跳发送失败: %s", error)
        return False
    _write_json(HEARTBEAT_STAMP_PATH, {"sent_at": now, "version": version, "git_events": count})
    return True


def _collect(force: bool) -> dict[str, Any]:
    current = local_version()
    latest = ""
    source = ""
    error = ""
    try:
        latest, source = _remote_version()
    except RuntimeError as exc:
        error = str(exc)
    update_available, local_ahead = version_state(current, latest)
    commit = _latest_commit()
    github = _github_traffic()
    stats = _telemetry_stats()
    from core.git_activity import git_activity
    try:
        stats["local_git_events"] = git_activity(BASE_DIR, DATA_DIR, extra_event="release:"+latest if update_available else None)
    except (OSError, sqlite3.Error):
        logger.debug("本机 Git 计数暂不可用", exc_info=True)
    heartbeat = _send_heartbeat(current, stats.get("local_git_events"))
    payload = {
        "current_version": current,
        "latest_version": latest or "unknown",
        "update_available": update_available,
        "local_ahead": local_ahead,
        "source": source,
        "repo_url": repo_url(),
        "commit": commit,
        "github": github,
        "stats": stats,
        "heartbeat": heartbeat,
        "error": error,
        "checked_at": time.time(),
        "cached": False,
    }
    _write_json(STATUS_PATH, {**payload, "cached": False})
    return payload


def update_prefs() -> dict[str, Any]:
    data = _read_json(UPDATE_PREFS_PATH)
    return {"auto_pull": bool(data.get("auto_pull", False))}


def set_update_prefs(auto_pull: bool) -> dict[str, Any]:
    prefs = {"auto_pull": bool(auto_pull)}
    _write_json(UPDATE_PREFS_PATH, prefs)
    return prefs


def _system_proxy() -> str | None:
    """Read the Windows system HTTP proxy (Clash/V2Ray etc. set this)."""
    if os.name != "nt":
        return None
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
        ) as key:
            enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
            if not int(enabled or 0):
                return None
            server, _ = winreg.QueryValueEx(key, "ProxyServer")
    except (OSError, ValueError):
        return None
    server = str(server or "").strip()
    if not server:
        return None
    if "=" in server:
        parts = dict(part.split("=", 1) for part in server.split(";") if "=" in part)
        server = (parts.get("https") or parts.get("http") or "").strip()
    if not server:
        return None
    return server if "://" in server else f"http://{server}"


def _proxy_candidates() -> list[str]:
    """Explicit env, Windows system proxy, standard proxy env, common ports."""
    values: list[str] = []
    explicit = os.environ.get("WOWS_GIT_PROXY", "").strip()
    if explicit:
        values.append(explicit)
    system = _system_proxy()
    if system:
        values.append(system)
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        value = os.environ.get(name, "").strip()
        if value and value.lower() != "none":
            values.append(value if "://" in value else f"http://{value}")
    for port in (7897, 7890, 10809, 10808, 1080, 8080, 8888):
        values.append(f"http://127.0.0.1:{port}")
    seen, unique = set(), []
    for value in values:
        normalized = value.rstrip("/")
        if normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
    return unique


def _proxy_listening(proxy_url: str) -> bool:
    try:
        without_scheme = proxy_url.split("://", 1)[-1].rstrip("/")
        host, _, port = without_scheme.partition(":")
        with socket.create_connection((host, int(port)), timeout=0.5):
            return True
    except (OSError, ValueError):
        return False


def _git(args: list[str], *, env=None, timeout: float = 120.0):
    flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
    return subprocess.run(["git", "-C", str(BASE_DIR), *args],
                          capture_output=True, text=True, timeout=timeout,
                          env=env, creationflags=flags)


MAX_ARCHIVE_BYTES = 200 * 1024 * 1024
PROTECTED_UPDATE_DIRS = {
    ".git", ".venv", "venv", "env", "data", "runtime", "dist", "local_ext",
    ".claude", "snapshots", "debug", "training_assets", "credentials",
}


def _archive_urls() -> list[str]:
    custom = os.environ.get("WOWS_UPDATE_ARCHIVE_URLS", "").strip()
    urls: list[str] = []
    if custom:
        urls.extend(part for part in re.split(r"[,\s]+", custom) if part)
    mirror = update_mirror_url()
    if mirror:
        urls.append(f"{mirror}/wowws_bot_windows.zip")
    repo = repo_slug()
    github = f"https://github.com/{repo}/archive/refs/heads/main.zip"
    api = f"https://api.github.com/repos/{repo}/zipball/main"
    urls.extend((github, f"https://ghproxy.net/{github}", api, f"https://ghproxy.net/{api}"))
    seen: set[str] = set()
    unique: list[str] = []
    for url in urls:
        if url not in seen:
            seen.add(url)
            unique.append(url)
    return unique


def _download_archive(destination: Path) -> str:
    """Download the main-branch source archive, trying direct and ghproxy URLs."""
    errors: list[str] = []
    proxies: list[str | None] = [None]
    fallback = [p for p in _proxy_candidates() if _proxy_listening(p)]
    if fallback:
        proxies.append(fallback[0])
    for proxy in proxies:
        for url in _archive_urls():
            try:
                if proxy:
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler(
                        {"http": proxy, "https": proxy}))
                else:
                    opener = urllib.request.build_opener()
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                chunks: list[bytes] = []
                total = 0
                with opener.open(request, timeout=45.0) as response:
                    while True:
                        chunk = response.read(256 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_ARCHIVE_BYTES:
                            raise ValueError("更新包过大")
                        chunks.append(chunk)
                data = b"".join(chunks)
                if data[:2] != b"PK":
                    raise ValueError("返回内容不是 ZIP 更新包")
                destination.write_bytes(data)
                return url
            except (OSError, urllib.error.URLError, ValueError) as error:
                errors.append(f"{url}: {error}")
    raise RuntimeError("; ".join(errors[-4:]) or "没有可用的更新包来源")


def _extract_release_archive(zip_path: Path, destination: Path) -> Path:
    """Safely extract an archive whose files may share one top-level folder."""
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        top_parts: set[str] = set()
        for info in members:
            name = info.filename.replace("\\", "/")
            pure = Path(name)
            if pure.is_absolute() or ".." in pure.parts:
                raise ValueError(f"更新包包含非法路径: {name}")
            if pure.parts:
                top_parts.add(pure.parts[0])
        prefix = next(iter(top_parts)) if len(top_parts) == 1 else ""
        for info in members:
            name = info.filename.replace("\\", "/")
            pure = Path(name)
            if prefix and pure.parts and pure.parts[0] == prefix:
                relative = Path(*pure.parts[1:]) if len(pure.parts) > 1 else Path()
            else:
                relative = pure
            if not relative.parts:
                continue
            target = destination / relative
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, open(target, "wb") as output:
                shutil.copyfileobj(source, output)
    if not any(destination.glob("*/VERSION")) and not (destination / "VERSION").is_file():
        candidates = [path.parent for path in destination.rglob("VERSION")]
        if candidates:
            return candidates[0]
        raise ValueError("更新包缺少 VERSION 文件")
    if (destination / "VERSION").is_file():
        return destination
    return next(destination.glob("*/VERSION")).parent


def _apply_archive_tree(source_root: Path, base_dir: Path) -> list[str]:
    updated: list[str] = []
    for path in source_root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(source_root)
        if relative.parts[0].casefold() in PROTECTED_UPDATE_DIRS:
            continue
        target = base_dir / relative
        try:
            if target.is_file() and target.read_bytes() == path.read_bytes():
                continue
        except OSError:
            pass
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".wows-update-tmp")
        shutil.copyfile(path, temporary)
        os.replace(temporary, target)
        updated.append(relative.as_posix())
    return updated


def _apply_archive_update() -> dict[str, Any]:
    """Update a ZIP/extracted install (no .git) from the GitHub source archive."""
    before = local_version()
    try:
        with tempfile.TemporaryDirectory(prefix="wowws-update-") as temporary:
            archive_path = Path(temporary) / "update.zip"
            try:
                source_url = _download_archive(archive_path)
            except (OSError, urllib.error.URLError, RuntimeError) as error:
                return {"ok": False, "error": f"下载更新包失败: {error}"}
            extract_dir = Path(temporary) / "extract"
            extract_dir.mkdir()
            try:
                source_root = _extract_release_archive(archive_path, extract_dir)
            except (OSError, zipfile.BadZipFile, ValueError) as error:
                return {"ok": False, "error": f"更新包无效: {error}"}
            if not (source_root / "main.py").is_file():
                return {"ok": False, "error": "更新包缺少 main.py"}
            try:
                archive_version = (source_root / "VERSION").read_text(
                    encoding="utf-8", errors="replace").strip().splitlines()[0].strip()
            except (OSError, IndexError):
                archive_version = ""
            available, local_ahead = version_state(before, archive_version)
            if archive_version and not available:
                output = ("本地版本领先，保持本地版本" if local_ahead
                          else "已是最新版本")
                return {"ok": True, "before": before, "after": before,
                        "changed": False, "local_ahead": 1 if local_ahead else 0,
                        "restart_required": False, "output": output}
            updated = _apply_archive_tree(source_root, BASE_DIR)
    except (OSError, subprocess.SubprocessError) as error:
        return {"ok": False, "error": f"部署更新包失败: {error}"}
    after = local_version()
    return {"ok": True, "before": before, "after": after,
            "old_commit": "", "new_commit": "",
            "changed": bool(updated) or before != after,
            "files_updated": len(updated), "source": source_url,
            "restart_required": True,
            "output": f"已从更新包部署 {len(updated)} 个文件（{archive_version}），请重启控制台"}


def apply_update() -> dict[str, Any]:
    """Bring the checkout to origin/main, or keep it when local is ahead.

    Policy:
    - Local commits ahead of origin are never discarded: a developer checkout
      stays as it is (and the console says so) instead of being pulled down.
    - Otherwise the checkout is synchronised to exactly what git has. Tracked
      or untracked local edits are first saved with ``git stash -u`` so the
      reset never loses them.
    """
    if not (BASE_DIR / ".git").exists():
        return _apply_archive_update()
    try:
        status = _git(["status", "--porcelain"], timeout=30)
    except (OSError, subprocess.SubprocessError) as error:
        return {"ok": False, "error": f"git 不可用: {error}"}
    if status.returncode != 0:
        return {"ok": False, "error": (status.stderr or "git status 失败").strip()[:400]}
    dirty = bool(status.stdout.strip())
    before = local_version()
    try:
        old = _git(["rev-parse", "HEAD"], timeout=30).stdout.strip()
        fetch = _git(["fetch", "origin", "main"])
        if fetch.returncode != 0:
            # Try any reachable local/system proxy automatically; users do not
            # need to configure anything for Clash/V2Ray-style clients.
            for proxy in [p for p in _proxy_candidates() if _proxy_listening(p)][:3]:
                env = os.environ.copy()
                env["http.proxy"] = proxy
                env["https.proxy"] = proxy
                fetch = _git(["fetch", "origin", "main"], env=env, timeout=45.0)
                if fetch.returncode == 0:
                    logger.info("更新通过本地代理拉取成功: %s", proxy)
                    break
        if fetch.returncode != 0:
            return {"ok": False, "error": (fetch.stderr or "git fetch 失败").strip()[:600]}

        def commit_count(revision: str) -> int:
            counted = _git(["rev-list", "--count", revision], timeout=30)
            try:
                return int((counted.stdout or "0").strip() or 0)
            except ValueError:
                return 0

        behind = commit_count("HEAD..origin/main")
        ahead = commit_count("origin/main..HEAD")
        if ahead:
            # Never pull a developer checkout down: local-only commits win.
            return {"ok": True, "before": before, "after": before,
                    "old_commit": old[:12], "new_commit": old[:12],
                    "changed": False, "local_ahead": ahead,
                    "restart_required": False,
                    "output": (f"本地领先 {ahead} 个提交，保持本地版本，"
                               "未从 Git 覆盖；如已决定推送请先 push")}
        if not behind:
            return {"ok": True, "before": before, "after": before,
                    "old_commit": old[:12], "new_commit": old[:12],
                    "changed": False, "restart_required": True,
                    "output": "已是最新版本"}

        stamp = time.strftime("%Y%m%d-%H%M%S")
        stashed = False
        if dirty:
            saved = _git(["stash", "push", "-u", "-m", f"自动更新备份 {stamp}"],
                         timeout=120)
            if saved.returncode != 0:
                return {"ok": False,
                        "error": ("本地改动无法自动备份（git stash 失败），已停止同步: "
                                  + (saved.stderr or saved.stdout or "").strip()[:300])}
            stashed = True
        reset = _git(["reset", "--hard", "origin/main"], timeout=120)
        if reset.returncode != 0:
            return {"ok": False, "stashed": stashed,
                    "error": ("同步到 Git 版本失败（本地改动已备份到 git stash）: "
                              + (reset.stderr or reset.stdout or "").strip()[:300])}
        new = _git(["rev-parse", "HEAD"], timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        return {"ok": False, "error": f"执行 git 更新失败: {error}"}
    after = local_version()
    return {"ok": True, "before": before, "after": after,
            "old_commit": old[:12], "new_commit": new[:12],
            "changed": bool(old and new and old != new), "restart_required": True,
            "stashed": stashed, "backup_stash": "git stash pop 可找回" if stashed else "",
            "output": ("已同步到 Git 版本"
                       + ("；本地改动已存入 git stash" if stashed else ""))}


def check_for_updates(*, force: bool = False) -> dict[str, Any]:
    """Return cached or fresh update information.

    Normal deployments check at most once per WOWS_UPDATE_CHECK_HOURS (6h).
    Failures retry after WOWS_UPDATE_RETRY_MINUTES (15m) instead of hammering
    the repository.
    """
    global _STARTUP_CHECKED
    with _LOCK:
        cached = _read_json(STATUS_PATH)
        now = time.time()
        checked_at = float(cached.get("checked_at") or 0)
        age = now - checked_at if checked_at else float("inf")
        ttl = max(0.25, float(os.environ.get("WOWS_UPDATE_CHECK_HOURS", "6"))) * 3600
        startup = not _STARTUP_CHECKED
        if cached and not force and not startup:
            retry = age < max(300.0, float(
                os.environ.get("WOWS_UPDATE_RETRY_MINUTES", "15")
            ) * 60)
            if age < ttl and (not cached.get("error") or retry):
                return {**cached, "cached": True}
        result = _collect(force)
        _STARTUP_CHECKED = True
        return result


def _auto_loop() -> None:
    if _STOP.wait(1.0):
        return
    while not _STOP.is_set():
        try:
            check_for_updates(force=False)
        except Exception:
            logger.debug("后台更新检查失败", exc_info=True)
        ttl = max(0.25, float(os.environ.get("WOWS_UPDATE_CHECK_HOURS", "6"))) * 3600
        if _STOP.wait(ttl):
            return


def start_auto() -> None:
    global _THREAD
    if _THREAD is not None and _THREAD.is_alive():
        return
    _STOP.clear()
    _THREAD = threading.Thread(target=_auto_loop, name="update-check", daemon=True)
    _THREAD.start()


def stop_auto() -> None:
    _STOP.set()
