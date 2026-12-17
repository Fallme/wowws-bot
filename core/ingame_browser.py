"""Make the World of Warships in-game CEF browser work on any Windows PC.

The in-game browser follows the Windows system proxy.  When a local proxy
(often Clash/mihomo) sends Wargaming domains to a slow or dead upstream node,
the game's CEF log reports SSL handshake failures / ERR_CONNECTION_CLOSED and
pages such as the Armory never finish loading even though the same domains
are reachable directly.  This helper detects that failure in the game's own
CEF log and makes the browser domains bypass the proxy:

* adds wildcard entries for the same domains to the Windows proxy override
  list whenever a system proxy is enabled and direct TLS succeeds — this works
  with any proxy program (Clash, v2rayN, ...) and needs no Clash config;
* if a Clash/mihomo config is found in common locations, also prepends
  ``DOMAIN-SUFFIX,...,DIRECT`` rules and reloads it (helps TUN mode);
* when no proxy fix applies (for example a PC with no proxy at all) and the
  game's CEF cache may be corrupt, rotates ``profile/cef_cache`` aside so the
  game rebuilds it.

Every step is idempotent and best-effort: errors are logged and never stop
the bot or the game.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
from pathlib import Path
import re
import socket
import ssl
import sys
import time
import urllib.parse
import urllib.request

logger = logging.getLogger("ingame_browser")

BROWSER_DOMAIN_SUFFIXES = (
    "worldofwarships.asia",
    "worldofwarships.com",
    "worldofwarships.eu",
    "wowsgame.cn",
    "wgcdn.co",
)
PROBE_HOSTS = ("armory.worldofwarships.asia", "wows-web-static.wgcdn.co")
CEF_FAILURE_MARKERS = (
    "SSL handshake failed",
    "net_error -100",
    "ERR_CONNECTION_CLOSED",
    "Armory not loaded",
)
INTERNET_SETTINGS_KEY = r"Software\Microsoft\Windows\CurrentVersion\Internet Settings"
CLASH_CONFIG_DIR_NAMES = (
    "io.github.clash-verge-rev.clash-verge-rev",
    "clash-verge-rev",
    "clash-verge",
    "clash",
    "mihomo",
    "io.github.clash-verge-rev",
)
CLASH_CONFIG_FILES = ("clash-verge.yaml", "config.yaml")
BACKUP_SUFFIX = ".bak-wows-browser"


def proxy_bypass_entries() -> tuple[str, ...]:
    return tuple(f"*.{suffix}" for suffix in BROWSER_DOMAIN_SUFFIXES)


def clash_direct_rules() -> tuple[str, ...]:
    return tuple(f"DOMAIN-SUFFIX,{suffix},DIRECT" for suffix in BROWSER_DOMAIN_SUFFIXES)


def merge_proxy_override(existing: str, entries=proxy_bypass_entries()) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for item in str(existing or "").split(";"):
        value = item.strip()
        if not value:
            continue
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        parts.append(value)
    for entry in entries:
        value = str(entry).strip()
        if not value or value.casefold() in seen:
            continue
        seen.add(value.casefold())
        parts.append(value)
    return ";".join(parts)


def cef_log_has_network_failures(log_path: Path | None, max_bytes: int = 131072) -> bool:
    if log_path is None:
        return False
    try:
        with open(log_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            tail = handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return False
    return any(marker in tail for marker in CEF_FAILURE_MARKERS)


def game_root_from_executable(executable: Path | str | None) -> Path | None:
    if not executable:
        return None
    path = Path(executable)
    try:
        path = path.resolve()
    except OSError:
        return None
    if path.is_file():
        path = path.parent
    for candidate in (path, *path.parents):
        if (
            (candidate / "profile").is_dir()
            or (candidate / "game_info.xml").is_file()
            or (candidate / "WorldOfWarships.exe").is_file()
            or (candidate / "WorldOfWarships64.exe").is_file()
        ):
            return candidate
    return None


def find_game_profile_dir(game_directory: Path | str | None = None) -> Path | None:
    explicit = game_directory or os.environ.get("WOWS_GAME_DIR") or os.environ.get("WOWS_GAME_EXE")
    root = game_root_from_executable(explicit) if explicit else None
    if root is None:
        try:
            from core.launcher import (
                find_steam_game_executable,
                find_wgc_game_executable,
                wgc_game_directory,
            )
        except Exception:
            return None
        executable = None
        try:
            executable = find_wgc_game_executable()
            if executable is not None:
                root = wgc_game_directory(executable)
        except Exception:
            root = None
        if root is None:
            try:
                executable = find_steam_game_executable()
            except Exception:
                executable = None
            root = game_root_from_executable(executable)
    if root is None:
        return None
    profile = root / "profile"
    return profile if profile.is_dir() else None


def windows_proxy_settings() -> dict:
    if sys.platform != "win32":
        return {"enabled": False, "server": "", "override": ""}
    import winreg

    def read(name):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, INTERNET_SETTINGS_KEY) as key:
                value, _ = winreg.QueryValueEx(key, name)
                return value
        except OSError:
            return None

    enabled = read("ProxyEnable")
    server = read("ProxyServer")
    override = read("ProxyOverride")
    return {
        "enabled": bool(enabled),
        "server": str(server or ""),
        "override": str(override or ""),
    }


def patch_windows_proxy_override(entries=proxy_bypass_entries()) -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    changed = False
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, INTERNET_SETTINGS_KEY) as key:
        try:
            current, _ = winreg.QueryValueEx(key, "ProxyOverride")
            current_text = str(current or "")
        except OSError:
            current_text = ""
        merged = merge_proxy_override(current_text, entries)
        if merged != current_text.strip():
            winreg.SetValueEx(key, "ProxyOverride", 0, winreg.REG_SZ, merged)
            changed = True
    if changed:
        try:
            wininet = ctypes.windll.wininet
            wininet.InternetSetOptionW(0, 39, None, 0)  # SETTINGS_CHANGED
            wininet.InternetSetOptionW(0, 37, None, 0)  # REFRESH
        except Exception:
            logger.debug("刷新系统代理设置失败", exc_info=True)
    return changed


def windows_auto_config_url() -> str:
    if sys.platform != "win32":
        return ""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, INTERNET_SETTINGS_KEY) as key:
            value, _ = winreg.QueryValueEx(key, "AutoConfigURL")
            return str(value or "")
    except OSError:
        return ""


def reset_cef_cache(profile_dir: Path | None) -> bool:
    """Move profile/cef_cache aside so the game rebuilds a fresh CEF profile."""
    if profile_dir is None:
        return False
    cache_dir = profile_dir / "cef_cache"
    if not cache_dir.is_dir():
        return False
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = profile_dir / f"cef_cache.bak-wows-browser-{stamp}"
    try:
        cache_dir.rename(target)
        return True
    except OSError:
        logger.debug("无法重置 CEF 缓存（游戏可能仍在运行）", exc_info=True)
        return False


def probe_direct(host: str, timeout: float = 5.0) -> bool:
    """True when a direct TLS handshake (no proxy) to host succeeds."""
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    try:
        with socket.create_connection((host, 443), timeout=timeout) as sock:
            with context.wrap_socket(sock, server_hostname=host):
                return True
    except Exception:
        return False


def clash_config_candidates() -> list[Path]:
    roots: list[Path] = []
    appdata = os.environ.get("APPDATA")
    local = os.environ.get("LOCALAPPDATA")
    home = os.environ.get("USERPROFILE") or os.environ.get("HOME")
    for base in (appdata, local):
        if not base:
            continue
        for directory in CLASH_CONFIG_DIR_NAMES:
            roots.append(Path(base) / directory)
    if home:
        config_home = Path(home) / ".config"
        for directory in CLASH_CONFIG_DIR_NAMES:
            roots.append(config_home / directory)
    return _existing_clash_configs(roots)


def _existing_clash_configs(roots: list[Path]) -> list[Path]:
    found: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for name in CLASH_CONFIG_FILES:
            candidate = root / name
            if candidate.is_file() and candidate not in found:
                found.append(candidate)
    return found


def _parse_clash_credentials(text: str) -> tuple[str, str]:
    controller = ""
    secret = ""
    for line in text.splitlines():
        match = re.match(r"^external-controller:\s*(.+?)\s*$", line)
        if match and not controller:
            controller = match.group(1).strip().strip("'\"")
        match = re.match(r"^secret:\s*(.+?)\s*$", line)
        if match and not secret:
            secret = match.group(1).strip().strip("'\"")
    if controller.startswith("0.0.0.0:"):
        controller = "127.0.0.1:" + controller.rsplit(":", 1)[1]
    elif controller.startswith(":"):
        controller = "127.0.0.1" + controller
    return controller, secret


def insert_rules_into_mihomo_yaml(path: Path, rules=clash_direct_rules()) -> bool:
    text = path.read_text(encoding="utf-8")
    missing = [rule for rule in rules if rule not in text]
    if not missing:
        return False
    lines = text.splitlines(keepends=True)
    header_index = None
    for index, line in enumerate(lines):
        if re.match(r"^rules:\s*$", line):
            header_index = index
            break
    if header_index is None:
        return False
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if not backup.exists():
        try:
            backup.write_text(text, encoding="utf-8")
        except OSError:
            logger.debug("无法备份 Clash 配置", exc_info=True)
    inserted = [f"- {rule}\n" for rule in missing]
    lines[header_index + 1:header_index + 1] = inserted
    path.write_text("".join(lines), encoding="utf-8")
    return True


def reload_clash_config(config_path: Path, controller: str, secret: str, timeout: float = 4.0) -> bool:
    if not controller:
        return False
    url = f"http://{controller}/configs?force=true"
    request = urllib.request.Request(
        url,
        data=json.dumps({"path": str(config_path.resolve())}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {secret}"} if secret else {}),
        },
        method="PUT",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= int(response.status) < 300
    except Exception as error:
        logger.debug("重载 Clash 配置失败: %s", error)
        return False


def add_rules_to_enhancement_yaml(text: str, rules=clash_direct_rules()) -> str:
    """Insert rules into a Clash Verge rules-enhancement file's ``prepend`` list."""
    missing = [rule for rule in rules if rule not in text]
    if not missing:
        return text
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if re.match(r"^prepend:\s*\[\s*\]\s*$", line):
            replacement = ["prepend:\n"] + [f"  - {rule}\n" for rule in missing]
            lines[index:index + 1] = replacement
            return "".join(lines)
        if re.match(r"^prepend:\s*$", line):
            insert_at = index + 1
            while insert_at < len(lines):
                candidate = lines[insert_at]
                if candidate.strip() and not candidate.startswith((" ", "\t", "#")):
                    break
                insert_at += 1
            lines[insert_at:insert_at] = [f"  - {rule}\n" for rule in missing]
            return "".join(lines)
    return text


def _active_profile_options(base_dir: Path) -> dict[str, str]:
    profiles_path = base_dir / "profiles.yaml"
    try:
        text = profiles_path.read_text(encoding="utf-8")
    except OSError:
        return {}
    current_match = re.search(r"^current:\s*(\S+)\s*$", text, flags=re.MULTILINE)
    if not current_match:
        return {}
    current = current_match.group(1).strip().strip("'\"")
    lines = text.splitlines()
    in_profile = False
    in_option = False
    options: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("- uid:"):
            uid = stripped.split(":", 1)[1].strip().strip("'\"")
            in_profile = uid == current
            in_option = False
            continue
        if not in_profile:
            continue
        if re.match(r"^\s{2}option:\s*$", line):
            in_option = True
            continue
        if in_option:
            if stripped and not line.startswith("    "):
                in_option = False
                continue
            match = re.match(r"^\s{4}([A-Za-z_]+):\s*(\S*)\s*$", line)
            if match and match.group(2) and match.group(2) != "null":
                options[match.group(1)] = match.group(2).strip("'\"")
    return options


def patch_clash_profile_enhancement(config_path: Path, rules=clash_direct_rules()) -> str:
    """Persist DIRECT rules in the active Clash Verge profile enhancement.

    Returns a short action string ("rules_profile", "script", or "").
    """
    base_dir = config_path.parent
    profiles_dir = base_dir / "profiles"
    if not profiles_dir.is_dir():
        return ""
    options = _active_profile_options(base_dir)
    script_name = options.get("script")
    if script_name:
        script_path = profiles_dir / script_name
        if not script_path.is_file() and not script_path.suffix:
            script_path = profiles_dir / f"{script_name}.js"
        try:
            script_text = script_path.read_text(encoding="utf-8")
        except OSError:
            script_text = ""
        compact = re.sub(r"\s+", "", script_text)
        if all(
            re.sub(r"\s+", "", rule) in compact
            for rule in rules
        ):
            return ""
    rules_name = options.get("rules")
    if not rules_name:
        return ""
    rules_path = profiles_dir / rules_name
    if not rules_path.is_file() and not rules_path.suffix:
        rules_path = profiles_dir / f"{rules_name}.yaml"
    try:
        existing = rules_path.read_text(encoding="utf-8")
    except OSError:
        return ""
    updated = add_rules_to_enhancement_yaml(existing, rules)
    if updated == existing:
        return ""
    try:
        rules_path.write_text(updated, encoding="utf-8")
        return "rules_profile"
    except OSError:
        logger.debug("无法写入 Clash 规则增强文件", exc_info=True)
        return ""


def _repair_clash(rules=clash_direct_rules(), *, apply: bool = True) -> list[str]:
    actions: list[str] = []
    for config_path in clash_config_candidates():
        try:
            text = config_path.read_text(encoding="utf-8")
        except OSError:
            continue
        controller, secret = _parse_clash_credentials(text)
        if apply:
            changed = insert_rules_into_mihomo_yaml(config_path, rules)
            if changed and reload_clash_config(config_path, controller, secret):
                actions.append("clash_rules")
            elif changed:
                actions.append("clash_rules_unreloaded")
            enhancement = patch_clash_profile_enhancement(config_path, rules)
            if enhancement == "rules_profile":
                actions.append("clash_profile_rules")
        break
    return actions


def ensure_ingame_browser_access(
    *,
    game_directory: Path | str | None = None,
    force: bool = False,
    apply: bool = True,
    probe=None,
) -> dict:
    if probe is None:
        probe = probe_direct
    result: dict = {"repaired": False, "actions": [], "reason": "", "summary": ""}
    profile = find_game_profile_dir(game_directory)
    log_path = profile / "debug.log" if profile else None
    failures = cef_log_has_network_failures(log_path)
    if not failures and not force:
        result["reason"] = "no_cef_failures"
        return result
    if not failures and force and log_path is None and game_directory is None:
        # Nothing to diagnose and no explicit target; still allow proxy repair.
        pass
    actions: list[str] = []
    actions.extend(_repair_clash(apply=apply))
    direct_ok = probe(PROBE_HOSTS[0])
    proxy = windows_proxy_settings()
    if apply and proxy.get("enabled") and direct_ok:
        entries = proxy_bypass_entries()
        if patch_windows_proxy_override():
            actions.append("windows_proxy_bypass")
        elif all(entry.casefold() in str(proxy.get("override", "")).casefold() for entry in entries):
            actions.append("windows_proxy_bypass_present")
    proxy_fixed = any(
        a in actions
        for a in (
            "clash_rules",
            "clash_rules_unreloaded",
            "clash_profile_rules",
            "windows_proxy_bypass",
            "windows_proxy_bypass_present",
        )
    )
    if apply and not proxy_fixed and direct_ok and (force or failures):
        if reset_cef_cache(profile):
            actions.append("cef_cache_reset")
    result["actions"] = actions
    result["direct_ok"] = bool(direct_ok)
    result["failures"] = bool(failures)
    if actions:
        result["repaired"] = True
        labels = {
            "clash_rules": "已在 Clash 配置中为 WoWS 浏览器域名添加直连规则并重载",
            "clash_rules_unreloaded": "已写入 Clash 直连规则，但重载接口未响应",
            "clash_profile_rules": "已写入 Clash Verge 配置增强（重启后仍保留）",
            "windows_proxy_bypass": "已将 WoWS 浏览器域名加入 Windows 代理忽略列表（无需 Clash，对所有系统代理生效）",
            "windows_proxy_bypass_present": "Windows 代理忽略列表已包含 WoWS 浏览器域名",
            "cef_cache_reset": "已备份并重建游戏内置浏览器缓存（cef_cache）",
        }
        result["summary"] = "；".join(labels.get(a, a) for a in actions)
    else:
        result["reason"] = "nothing_to_fix" if not apply else "no_change_needed"
        if not direct_ok:
            result["summary"] = "无法直连 WoWS 浏览器域名，请检查网络或代理 TUN 设置"
        elif proxy.get("enabled"):
            result["summary"] = "未发现可自动修复的代理或缓存问题"
        else:
            result["summary"] = "未发现代理问题，且没有可重置的 CEF 缓存"
    return result


def diagnose_ingame_browser(game_directory: Path | str | None = None) -> dict:
    profile = find_game_profile_dir(game_directory)
    log_path = profile / "debug.log" if profile else None
    proxy = windows_proxy_settings()
    clash = [str(path) for path in clash_config_candidates()]
    return {
        "profile": str(profile) if profile else "",
        "debug_log": str(log_path) if log_path else "",
        "cef_failures": cef_log_has_network_failures(log_path),
        "system_proxy_enabled": bool(proxy.get("enabled")),
        "system_proxy": proxy.get("server", ""),
        "proxy_override": proxy.get("override", ""),
        "auto_config_url": windows_auto_config_url(),
        "cef_cache": str(profile / "cef_cache") if profile else "",
        "cef_cache_exists": bool(profile and (profile / "cef_cache").is_dir()),
        "direct_armory": probe_direct(PROBE_HOSTS[0]),
        "direct_wgcdn": probe_direct(PROBE_HOSTS[1]),
        "clash_configs": clash,
        "clash_rules_present": any(
            all(rule in Path(path).read_text(encoding="utf-8", errors="ignore") for rule in clash_direct_rules())
            for path in clash
        ) if clash else False,
    }
