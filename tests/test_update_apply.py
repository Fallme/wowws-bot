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


def test_non_git_directory_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    result = updater.apply_update()
    assert result["ok"] is False and "git" in result["error"]


def test_dirty_working_tree_is_refused(tmp_path, monkeypatch):
    make_repo(tmp_path)
    (tmp_path / "VERSION").write_text("1.0.1\n", encoding="utf-8")
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    result = updater.apply_update()
    assert result["ok"] is False and "未提交" in result["error"]


def test_clean_repo_without_remote_reports_fetch_failure(tmp_path, monkeypatch):
    make_repo(tmp_path)
    monkeypatch.setattr(updater, "BASE_DIR", tmp_path)
    monkeypatch.setenv("WOWS_GIT_PROXY", "http://127.0.0.1:9")
    monkeypatch.setattr(updater, "_proxy_candidates", lambda: [])
    result = updater.apply_update()
    assert result["ok"] is False
    assert result["error"]


def test_diverged_history_asks_for_an_ai_merge(tmp_path, monkeypatch):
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
            return Result("2\n" if args[2] == "HEAD..origin/main" else "3\n")
        if args[0] == "merge":
            raise AssertionError("a diverged history must not be ff-merged")
        return Result("abc123\n")

    monkeypatch.setattr(updater, "_git", fake_git)
    result = updater.apply_update()
    assert result["ok"] is False
    assert "3" in result["error"] and "2" in result["error"]
    assert "AI" in result["error"]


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
