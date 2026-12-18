"""AGENTS.md 第七节：合并级别按实际改动路径判定，取最严的一级；每条规则配一个反例。"""

import subprocess

import pytest

from tools import merge_scope


@pytest.mark.parametrize("path, expected", [
    ("model/net.py", "ordinary"),
    ("recipes/smoke.json", "ordinary"),
    ("tests/test_vk.py", "ordinary"),
    ("README.md", "ordinary"),
    ("launcher/core.py", "protected"),
    ("evaluator/cli.py", "protected"),
    ("panel_io/integrity.py", "protected"),
    ("adapters/yambda.py", "protected"),
    ("PROTECTED_VERSION", "protected"),
    ("contracts/00_constitution.md", "owner"),
    (".github/workflows/audit.yml", "owner"),
    ("tools/merge_scope.py", "owner"),
    ("AGENTS.md", "owner"),
    ("./contracts/README.md", "owner"),
])
def test_level(path, expected):
    assert merge_scope.level(path) == expected


def test_lookalike_paths_are_not_promoted_or_demoted():
    # 前缀相同但不是同一目录或文件的路径，不能借名升降级。
    assert merge_scope.level("launcher_extra/x.py") == "ordinary"
    assert merge_scope.level("docs/AGENTS.md") == "ordinary"
    assert merge_scope.level("github/workflows/x.yml") == "ordinary"
    assert merge_scope.level("tools/merge_scope.py.bak") == "ordinary"


def test_mixed_change_takes_strictest_level():
    result = merge_scope.classify(["model/net.py", "launcher/core.py"])
    assert result["level"] == "protected"
    assert merge_scope.classify(["model/net.py", "launcher/core.py", ".github/x.yml"])["level"] == "owner"


def test_empty_diff_is_refused():
    with pytest.raises(ValueError, match="读不到改动文件"):
        merge_scope.classify([])


def test_rename_counts_both_paths(tmp_path):
    # 把受保护文件改名移出受保护目录，旧路径仍按受保护改动判定。
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "launcher").mkdir()
    (tmp_path / "launcher" / "core.py").write_text("x = 1\n" * 20)
    git("add", "-A")
    git("commit", "-qm", "base")
    git("mv", "launcher/core.py", "orchestration.py")
    git("commit", "-qm", "move")
    import os
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        files = merge_scope.changed("HEAD~1", "HEAD")
    finally:
        os.chdir(cwd)
    assert set(files) == {"launcher/core.py", "orchestration.py"}
    assert merge_scope.classify(files)["level"] == "protected"
