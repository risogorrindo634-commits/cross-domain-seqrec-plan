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
    ("tools/publish.py", "protected"),
    ("tools/bundle.py", "protected"),
    ("tools/offline.py", "protected"),
    ("tools/env_policy.py", "protected"),
    ("pyproject.toml", "protected"),
    ("tools/doctor.py", "protected"),
    ("tools/check.py", "owner"),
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


def test_protected_package_change_needs_version_bump():
    assert merge_scope.classify(["launcher/core.py"])["version_bump_missing"] is True
    assert merge_scope.classify(["launcher/core.py", "PROTECTED_VERSION"])["version_bump_missing"] is False
    # 发布链和白名单不在 PROTECTED_SHA256SUMS 里，不要求加版本号。
    assert merge_scope.classify(["tools/publish.py"])["version_bump_missing"] is False
    assert merge_scope.classify(["model/net.py"])["version_bump_missing"] is False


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


def test_runs_without_business_dependencies():
    # 审计工作流不装依赖：判定脚本不能经 panel_io 的 __init__ 带进 pandas 等包。
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    code = "import sys, tools.merge_scope; bad = {'pandas', 'numpy', 'pyarrow', 'torch'} & set(sys.modules); assert not bad, bad"
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)


@pytest.mark.parametrize("before, after, ok", [
    ("2\n", "3\n", True),
    (None, "1", True),        # 基线还没有版本文件时从 1 起
    ("2", "2", False),        # 没加
    ("3", "2", False),        # 降号
    ("2", "4", False),        # 跳号：00§5.2#2@1.3 要求加一
    ("2", "2.1", False),      # 小数不是「加一」
    ("2", "03", False),       # 前导零不是规范整数
    ("2", "", False),
    ("x", "3", False),        # 基线格式坏了不能当 0 处理
])
def test_version_must_increase_by_exactly_one(before, after, ok):
    assert merge_scope.bumped(before, after) is ok


def test_touched_version_file_still_checked_by_content():
    # 只改了 PROTECTED_VERSION 这个路径不够，内容必须恰好加一。
    files = ["launcher/core.py", "PROTECTED_VERSION"]
    assert merge_scope.classify(files, ("2", "3"))["version_bump_missing"] is False
    assert merge_scope.classify(files, ("3", "2"))["version_bump_missing"] is True
    assert merge_scope.classify(files, ("2", "2"))["version_bump_missing"] is True


def test_mandate_is_protected():
    # 预算计量的单写者不在受保护包目录里，但改它就是改写计量（00§5.2#10@1.3）。
    assert merge_scope.level("tools/mandate.py") == "protected"


def test_versions_read_from_merge_base_and_head(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "PROTECTED_VERSION").write_text("2\n")
    (tmp_path / "launcher").mkdir()
    (tmp_path / "launcher" / "core.py").write_text("x = 1\n")
    git("add", "-A")
    git("commit", "-qm", "base")
    git("branch", "base")
    (tmp_path / "launcher" / "core.py").write_text("x = 2\n")
    (tmp_path / "PROTECTED_VERSION").write_text("1\n")
    git("commit", "-qam", "downgrade")
    monkeypatch.chdir(tmp_path)
    assert merge_scope.versions("base", "HEAD") == ("2\n", "1\n")
    result = merge_scope.classify(merge_scope.changed("base", "HEAD"), merge_scope.versions("base", "HEAD"))
    assert result["version_bump_missing"] is True
