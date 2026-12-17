"""Safe auto-update: refuse non-git, dirty trees and unreachable remotes."""
import subprocess

from core import updater


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, text=True)


def make_repo(path):
    git(path, "init", "-q")
    git(path, "config", "user.email", "test@example.com")
    git(path, "config", "user.name", "Test")
    (path / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    git(path, "add", "VERSION")
    git(path, "commit", "-q", "-m", "init")


def test_non_git_install_updates_from_archive(tmp_path, monkeypatch):
    import zipfile

    (tmp_path / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("old\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "keep.json").write_text('{"user": true}', encoding="utf-8")
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    monkeypatch.setattr(updater, "VERSION_PATH", tmp_path / "VERSION")

    def fake_download(destination):
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("wowws-bot-main/VERSION", "1.0.1\n")
            archive.writestr("wowws-bot-main/main.py", "new\n")
            archive.writestr("wowws-bot-main/core/new.py", "x = 1\n")
            archive.writestr("wowws-bot-main/data/keep.json", '{"bad": true}')
        return "https://example.test/archive.zip"

    monkeypatch.setattr(updater, "_download_archive", fake_download)
    result = updater.apply_update()
    assert result["ok"] is True and result["changed"] is True
    assert result["before"] == "1.0.0" and result["after"] == "1.0.1"
    assert (tmp_path / "main.py").read_text(encoding="utf-8") == "new\n"
    assert (tmp_path / "core" / "new.py").read_text(encoding="utf-8") == "x = 1\n"
    assert (tmp_path / "data" / "keep.json").read_text(encoding="utf-8") == '{"user": true}'
    assert "1.0.1" in result["output"]


def test_non_git_archive_with_same_version_keeps_files(tmp_path, monkeypatch):
    import zipfile

    (tmp_path / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("local\n", encoding="utf-8")
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    monkeypatch.setattr(updater, "VERSION_PATH", tmp_path / "VERSION")

    def fake_download(destination):
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("repo-main/VERSION", "1.0.0\n")
            archive.writestr("repo-main/main.py", "remote\n")
        return "https://example.test/archive.zip"

    monkeypatch.setattr(updater, "_download_archive", fake_download)
    result = updater.apply_update()
    assert result["ok"] is True and result["changed"] is False
    assert result["output"] == "已是最新版本"
    assert (tmp_path / "main.py").read_text(encoding="utf-8") == "local\n"


def test_archive_rejects_path_traversal(tmp_path):
    import zipfile

    archive_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../evil.txt", "x")
    try:
        updater._extract_release_archive(archive_path, tmp_path / "out")
    except ValueError as error:
        assert "非法路径" in str(error)
    else:
        raise AssertionError("path traversal must be rejected")


def test_dirty_tree_without_a_remote_still_reports_fetch_failure(
        tmp_path, monkeypatch):
    make_repo(tmp_path)
    (tmp_path / "VERSION").write_text("1.0.1\n", encoding="utf-8")
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    monkeypatch.setenv("WOWS_GIT_PROXY", "http://127.0.0.1:9")
    monkeypatch.setattr(updater, "_proxy_candidates", lambda: [])
    result = updater.apply_update()
    assert result["ok"] is False and result["error"]


def test_clean_repo_without_remote_reports_fetch_failure(tmp_path, monkeypatch):
    make_repo(tmp_path)
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    monkeypatch.setenv("WOWS_GIT_PROXY", "http://127.0.0.1:9")
    monkeypatch.setattr(updater, "_proxy_candidates", lambda: [])
    result = updater.apply_update()
    assert result["ok"] is False
    assert result["error"]


def fake_git(monkeypatch, *, behind=1, ahead=0, dirty=False,
             stash_ok=True, reset_ok=True):
    calls = []

    class Result:
        returncode = 0
        stderr = ""

        def __init__(self, stdout="", returncode=0, stderr=""):
            self.stdout, self.returncode, self.stderr = stdout, returncode, stderr

    done = {"reset": False}

    def run(args, **_kwargs):
        calls.append(list(args))
        if args[0] == "status":
            return Result("M VERSION" if dirty else "")
        if args[0] == "fetch":
            return Result("")
        if args[0] == "rev-list":
            return Result(str(behind if args[2] == "HEAD..origin/main" else ahead))
        if args[0] == "stash":
            return Result("", 0 if stash_ok else 1, "" if stash_ok else "stash fail")
        if args[0] == "reset":
            done["reset"] = True
            return Result("", 0 if reset_ok else 1, "" if reset_ok else "reset fail")
        if args[0] == "merge":
            raise AssertionError("mirror sync must not fast-forward")
        if args[0] == "rev-parse":
            return Result("def456" if done["reset"] else "abc123")
        return Result("abc123")

    monkeypatch.setattr(updater, "_git", run)
    return calls


def test_local_ahead_is_never_pulled_down(tmp_path, monkeypatch):
    make_repo(tmp_path)
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    calls = fake_git(monkeypatch, behind=2, ahead=3)
    result = updater.apply_update()
    assert result["ok"] is True and result["changed"] is False
    assert result["local_ahead"] == 3
    assert "保持本地" in result["output"]
    assert not any(call[0] in {"reset", "stash", "merge"} for call in calls)


def test_dirty_checkout_syncs_to_git_with_a_stash_backup(tmp_path, monkeypatch):
    make_repo(tmp_path)
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    calls = fake_git(monkeypatch, behind=1, ahead=0, dirty=True)
    result = updater.apply_update()
    assert result["ok"] is True and result["changed"] is True
    assert result["stashed"] is True
    kinds = [call[0] for call in calls]
    assert kinds.index("stash") < kinds.index("reset")
    assert ["reset", "--hard", "origin/main"] in calls


def test_stash_failure_stops_before_the_reset(tmp_path, monkeypatch):
    make_repo(tmp_path)
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    calls = fake_git(monkeypatch, behind=1, dirty=True, stash_ok=False)
    result = updater.apply_update()
    assert result["ok"] is False and "备份" in result["error"]
    assert not any(call[0] == "reset" for call in calls)


def test_failed_reset_reports_the_backup(tmp_path, monkeypatch):
    make_repo(tmp_path)
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    fake_git(monkeypatch, behind=1, dirty=True, reset_ok=False)
    result = updater.apply_update()
    assert result["ok"] is False and result["stashed"] is True
    assert "stash" in result["error"]


def test_up_to_date_checkout_reports_no_change(tmp_path, monkeypatch):
    make_repo(tmp_path)
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)

    class Result:
        returncode = 0
        stderr = ""

        def __init__(self, stdout=""):
            self.stdout = stdout

    def fake_git(args, **_kwargs):
        if args[0] == "status":
            return Result("")
        if args[0] == "fetch":
            return Result("")
        if args[0] == "rev-list":
            return Result("0\n")
        if args[0] == "merge":
            raise AssertionError("nothing to fast-forward")
        return Result("abc123\n")

    monkeypatch.setattr(updater, "_git", fake_git)
    result = updater.apply_update()
    assert result["ok"] is True and result["changed"] is False
    assert result["output"] == "已是最新版本"
