"""Regression tests for the cross-PC in-game CEF browser repair helper."""

from __future__ import annotations

import core.ingame_browser as ingame_browser


def test_merge_proxy_override_appends_once_and_keeps_existing_entries():
    existing = "localhost;127.*;<local>"
    merged = ingame_browser.merge_proxy_override(existing, ["*.wgcdn.co"])
    assert merged == "localhost;127.*;<local>;*.wgcdn.co"
    assert ingame_browser.merge_proxy_override(merged, ["*.wgcdn.co"]) == merged


def test_cef_failure_detection_reads_only_the_log_tail(tmp_path):
    log = tmp_path / "debug.log"
    log.write_text("normal line\n", encoding="utf-8")
    assert not ingame_browser.cef_log_has_network_failures(log)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("[ERROR:ssl_client_socket_impl.cc(996)] handshake failed; net_error -100\n")
    assert ingame_browser.cef_log_has_network_failures(log)

    noisy = tmp_path / "old_failure.log"
    noisy.write_text("[ERROR:ssl_client_socket_impl.cc(996)] handshake failed\n", encoding="utf-8")
    with noisy.open("a", encoding="utf-8") as handle:
        handle.write("ok\n" * 30000)
    assert not ingame_browser.cef_log_has_network_failures(noisy, max_bytes=2048)


def test_clash_rules_inserted_at_top_once_and_backup_kept(tmp_path):
    config = tmp_path / "clash-verge.yaml"
    original = "mode: rule\nrules:\n- MATCH,Proxy\n"
    config.write_text(original, encoding="utf-8")

    assert ingame_browser.insert_rules_into_mihomo_yaml(config)
    updated = config.read_text(encoding="utf-8")
    lines = updated.splitlines()
    assert lines[1] == "rules:"
    assert lines[2] == "- DOMAIN-SUFFIX,worldofwarships.asia,DIRECT"
    assert "- DOMAIN-SUFFIX,wgcdn.co,DIRECT" in lines
    assert lines.index("- MATCH,Proxy") > lines.index("- DOMAIN-SUFFIX,wgcdn.co,DIRECT")
    assert config.with_name(config.name + ingame_browser.BACKUP_SUFFIX).read_text(encoding="utf-8") == original

    assert not ingame_browser.insert_rules_into_mihomo_yaml(config)
    assert config.read_text(encoding="utf-8") == updated


def test_enhancement_yaml_prepend_supports_list_and_inline_empty():
    text = "prepend:\n  - DOMAIN,a,Proxy\nappend: []\n"
    updated = ingame_browser.add_rules_to_enhancement_yaml(
        text, ("DOMAIN-SUFFIX,worldofwarships.asia,DIRECT",)
    )
    assert "  - DOMAIN,a,Proxy\n  - DOMAIN-SUFFIX,worldofwarships.asia,DIRECT\n" in updated
    assert "append: []" in updated
    assert ingame_browser.add_rules_to_enhancement_yaml(
        updated, ("DOMAIN-SUFFIX,worldofwarships.asia,DIRECT",)
    ) == updated

    inline = "prepend: []\nappend: []\n"
    replaced = ingame_browser.add_rules_to_enhancement_yaml(
        inline, ("DOMAIN-SUFFIX,wgcdn.co,DIRECT",)
    )
    assert "prepend:\n  - DOMAIN-SUFFIX,wgcdn.co,DIRECT\nappend: []\n" == replaced


def test_repair_applies_clash_and_windows_bypass_when_cef_log_failed(tmp_path, monkeypatch):
    profile = tmp_path / "game" / "profile"
    profile.mkdir(parents=True)
    (profile / "debug.log").write_text(
        "[1217/004408.425:ERROR:ssl_client_socket_impl.cc(996)] handshake failed; "
        "returned -1, SSL error code 1, net_error -100\n",
        encoding="utf-8",
    )
    clash_dir = tmp_path / "clash"
    clash_dir.mkdir()
    config = clash_dir / "clash-verge.yaml"
    config.write_text(
        "mode: rule\nexternal-controller: 127.0.0.1:9097\nsecret: s\nrules:\n- MATCH,Proxy\n",
        encoding="utf-8",
    )
    profiles = clash_dir / "profiles"
    profiles.mkdir()
    (profiles / "rules.yaml").write_text(
        "prepend:\n  - DOMAIN,x,Proxy\nappend: []\n", encoding="utf-8"
    )
    (clash_dir / "profiles.yaml").write_text(
        "current: p1\nitems:\n- uid: p1\n  type: remote\n  option:\n    rules: rules.yaml\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(ingame_browser, "find_game_profile_dir", lambda *_: profile)
    monkeypatch.setattr(ingame_browser, "clash_config_candidates", lambda: [config])
    reloads = []
    monkeypatch.setattr(
        ingame_browser, "reload_clash_config",
        lambda path, controller, secret: reloads.append((str(path), controller, secret)) or True,
    )
    monkeypatch.setattr(ingame_browser, "probe_direct", lambda *a, **k: True)
    monkeypatch.setattr(
        ingame_browser, "windows_proxy_settings",
        lambda: {"enabled": True, "server": "127.0.0.1:7897", "override": "localhost"},
    )
    bypass_calls = []
    monkeypatch.setattr(
        ingame_browser, "patch_windows_proxy_override",
        lambda entries=None: bypass_calls.append(entries) or True,
    )

    result = ingame_browser.ensure_ingame_browser_access()
    assert result["repaired"]
    assert set(result["actions"]) == {
        "clash_rules", "clash_profile_rules", "windows_proxy_bypass",
    }
    assert "DOMAIN-SUFFIX,worldofwarships.asia,DIRECT" in config.read_text(encoding="utf-8")
    assert "DOMAIN-SUFFIX,wgcdn.co,DIRECT" in (profiles / "rules.yaml").read_text(encoding="utf-8")
    assert reloads == [(str(config), "127.0.0.1:9097", "s")]
    assert len(bypass_calls) == 1


def test_repair_skips_without_cef_failures_unless_forced(tmp_path, monkeypatch):
    profile = tmp_path / "game" / "profile"
    profile.mkdir(parents=True)
    (profile / "debug.log").write_text("clean log\n", encoding="utf-8")
    monkeypatch.setattr(ingame_browser, "find_game_profile_dir", lambda *_: profile)
    monkeypatch.setattr(ingame_browser, "clash_config_candidates", lambda: [])
    called = []
    monkeypatch.setattr(
        ingame_browser, "patch_windows_proxy_override",
        lambda *a, **k: called.append(True) or True,
    )
    monkeypatch.setattr(ingame_browser, "probe_direct", lambda *a, **k: True)
    monkeypatch.setattr(
        ingame_browser, "windows_proxy_settings",
        lambda: {"enabled": True, "server": "127.0.0.1:7897", "override": ""},
    )

    result = ingame_browser.ensure_ingame_browser_access()
    assert result["reason"] == "no_cef_failures"
    assert not result["repaired"]
    assert called == []

    forced = ingame_browser.ensure_ingame_browser_access(force=True)
    assert forced["repaired"]
    assert called


def test_failed_clash_reload_is_reported_and_direct_failure_skips_bypass(tmp_path, monkeypatch):
    profile = tmp_path / "game" / "profile"
    profile.mkdir(parents=True)
    (profile / "debug.log").write_text("net_error -100\n", encoding="utf-8")
    clash_dir = tmp_path / "clash"
    clash_dir.mkdir()
    config = clash_dir / "clash-verge.yaml"
    config.write_text(
        "external-controller: 127.0.0.1:9097\nsecret: ''\nrules:\n- MATCH,Proxy\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ingame_browser, "find_game_profile_dir", lambda *_: profile)
    monkeypatch.setattr(ingame_browser, "clash_config_candidates", lambda: [config])
    monkeypatch.setattr(ingame_browser, "reload_clash_config", lambda *a, **k: False)
    monkeypatch.setattr(ingame_browser, "probe_direct", lambda *a, **k: False)
    monkeypatch.setattr(
        ingame_browser, "windows_proxy_settings",
        lambda: {"enabled": True, "server": "127.0.0.1:7897", "override": ""},
    )
    bypass_calls = []
    monkeypatch.setattr(
        ingame_browser, "patch_windows_proxy_override",
        lambda *a, **k: bypass_calls.append(True) or True,
    )

    result = ingame_browser.ensure_ingame_browser_access()
    assert "clash_rules_unreloaded" in result["actions"]
    assert "windows_proxy_bypass" not in result["actions"]
    assert bypass_calls == []


def test_non_clash_pc_uses_windows_proxy_bypass_only(tmp_path, monkeypatch):
    profile = tmp_path / "game" / "profile"
    profile.mkdir(parents=True)
    (profile / "debug.log").write_text("ERR_CONNECTION_CLOSED\n", encoding="utf-8")
    monkeypatch.setattr(ingame_browser, "find_game_profile_dir", lambda *_: profile)
    monkeypatch.setattr(ingame_browser, "clash_config_candidates", lambda: [])
    monkeypatch.setattr(ingame_browser, "probe_direct", lambda *a, **k: True)
    monkeypatch.setattr(
        ingame_browser, "windows_proxy_settings",
        lambda: {"enabled": True, "server": "127.0.0.1:10809", "override": "localhost"},
    )
    bypass_calls = []
    monkeypatch.setattr(
        ingame_browser, "patch_windows_proxy_override",
        lambda entries=None: bypass_calls.append(entries) or True,
    )

    result = ingame_browser.ensure_ingame_browser_access()
    assert result["repaired"]
    assert result["actions"] == ["windows_proxy_bypass"]
    assert len(bypass_calls) == 1
    assert "Clash" not in result["summary"].split("（")[0] or "无需 Clash" in result["summary"]


def test_no_proxy_pc_resets_cef_cache_when_failures_present(tmp_path, monkeypatch):
    profile = tmp_path / "game" / "profile"
    cache = profile / "cef_cache"
    cache.mkdir(parents=True)
    (cache / "Local State").write_text("{}", encoding="utf-8")
    (profile / "debug.log").write_text("Armory not loaded\n", encoding="utf-8")
    monkeypatch.setattr(ingame_browser, "find_game_profile_dir", lambda *_: profile)
    monkeypatch.setattr(ingame_browser, "clash_config_candidates", lambda: [])
    monkeypatch.setattr(ingame_browser, "probe_direct", lambda *a, **k: True)
    monkeypatch.setattr(
        ingame_browser, "windows_proxy_settings",
        lambda: {"enabled": False, "server": "", "override": ""},
    )

    result = ingame_browser.ensure_ingame_browser_access()
    assert result["repaired"]
    assert result["actions"] == ["cef_cache_reset"]
    assert not cache.exists()
    backups = list(profile.glob("cef_cache.bak-wows-browser-*"))
    assert len(backups) == 1
    assert (backups[0] / "Local State").read_text(encoding="utf-8") == "{}"


def test_existing_proxy_bypass_reports_present_without_rewrite(tmp_path, monkeypatch):
    profile = tmp_path / "game" / "profile"
    profile.mkdir(parents=True)
    (profile / "debug.log").write_text("net_error -100\n", encoding="utf-8")
    entries = ingame_browser.proxy_bypass_entries()
    override = ingame_browser.merge_proxy_override("localhost", entries)
    monkeypatch.setattr(ingame_browser, "find_game_profile_dir", lambda *_: profile)
    monkeypatch.setattr(ingame_browser, "clash_config_candidates", lambda: [])
    monkeypatch.setattr(ingame_browser, "probe_direct", lambda *a, **k: True)
    monkeypatch.setattr(
        ingame_browser, "windows_proxy_settings",
        lambda: {"enabled": True, "server": "127.0.0.1:7897", "override": override},
    )
    monkeypatch.setattr(
        ingame_browser, "patch_windows_proxy_override",
        lambda entries=None: False,
    )

    result = ingame_browser.ensure_ingame_browser_access()
    assert result["repaired"]
    assert result["actions"] == ["windows_proxy_bypass_present"]


def test_header_button_and_endpoint_are_wired():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    html = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    script = (root / "frontend" / "browser-fix.js").read_text(encoding="utf-8")
    server = (root / "control_server.py").read_text(encoding="utf-8")
    assert 'id="browserFixChip"' in html
    assert 'src="/browser-fix.js' in html
    assert "/api/ingame-browser/fix" in script
    assert 'path == "/api/ingame-browser/fix"' in server
