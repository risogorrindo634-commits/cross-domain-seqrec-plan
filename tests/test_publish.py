"""00§5.1@1.1 外网档发布工具：生成的可信目录能按正式口径核过，且不碰仓库；每条拒绝配一个反例。"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from panel_io import integrity
from tools import offline, publish

ROOT = Path(__file__).resolve().parents[1]
PINS = {**{d: "1.0" for d in integrity.WHITELIST_DISTS if d != "torch-npu"}, "typing-extensions": "4.12.2"}


def _env(npu=None, cann=None) -> integrity.Environment:
    fields = {"os": "Linux", "arch": "x86_64", "glibc": "2.39", "python": "3.11.9", "npu": npu, "cann": cann}
    return integrity.Environment(fields=fields, packages={**PINS, "pytest": "8.0"})


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """一个只含契约集和两个受保护文件的小仓库。实际环境固定，测试不依赖本机装了什么。"""
    repo = tmp_path / "repo"
    for name in integrity.CONTRACT_SET_FILES:
        dest = repo / "contracts" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / "contracts" / name).read_bytes())
    for name in ("panel_io/integrity.py", "evaluator/__init__.py"):
        dest = repo / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())
    for args in (["init", "-q"], ["add", "."],
                 ["-c", "user.name=test", "-c", "user.email=test@invalid", "commit", "-qm", "rel"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    monkeypatch.setattr(publish, "_load_integrity", lambda root: integrity)
    monkeypatch.setattr(integrity, "actual_environment", _env)
    monkeypatch.setattr(publish, "closure", lambda roots: dict(sorted(PINS.items())))
    return repo


def _writable(path: Path) -> bool:
    return bool(path.stat().st_mode & 0o222)


def test_external_release_verifies_formally_and_leaves_repo_alone(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "trusted"
    result = publish.external(repo, "HEAD", "7", out)
    assert result["profile"] == "external" and result["protected_package"] == "7"
    report = integrity.check(out, formal=True)
    assert report.status == "verified" and report.env.profile == "external"
    lock = (out / "contracts" / "ENV_LOCK").read_text()
    assert "# npu: none" in lock and "# cann: none" in lock and "torch-npu" not in lock
    # 仓库里不出现任何附件：契约目录仍由人管（00§7），工具只写 --out。
    assert not (repo / "contracts" / "SHA256SUMS").exists() and not (repo / "PROTECTED_SHA256SUMS").exists()
    assert not any(_writable(p) for p in [out, *out.rglob("*")])


def test_release_comes_from_the_commit_not_the_worktree(repo: Path, tmp_path: Path) -> None:
    (repo / "evaluator" / "__init__.py").write_text("# 未提交的改动\n")
    out = tmp_path / "trusted"
    publish.external(repo, "HEAD", "1", out)
    assert (out / "evaluator" / "__init__.py").read_bytes() == (ROOT / "evaluator" / "__init__.py").read_bytes()


def test_existing_trust_dir_is_not_overwritten(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "trusted"
    out.mkdir()
    with pytest.raises(ValueError, match="不覆盖"):
        publish.external(repo, "HEAD", "1", out)


def test_npu_without_cann_is_refused(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """有卡但探测不到 CANN：不替人编版本。"""
    monkeypatch.setattr(integrity, "actual_environment", lambda: _env(npu="Ascend910B4"))
    with pytest.raises(ValueError, match="CANN"):
        publish.external(repo, "HEAD", "1", tmp_path / "trusted")


def test_missing_whitelist_dependency_is_refused(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(publish, "closure", lambda roots: {k: v for k, v in PINS.items() if k != "lightgbm"})
    with pytest.raises(ValueError, match="lightgbm"):
        publish.external(repo, "HEAD", "1", tmp_path / "trusted")


def test_tampered_trust_dir_fails_check(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "trusted"
    publish.external(repo, "HEAD", "1", out)
    target = out / "evaluator" / "__init__.py"
    os.chmod(target.parent, 0o755)
    os.chmod(target, 0o644)
    target.write_text("# 改过\n")
    with pytest.raises(integrity.IntegrityError, match="摘要不符"):
        integrity.check(out, formal=True)


def test_devlock_is_accepted_only_as_development(tmp_path: Path) -> None:
    raw = publish.dev_lock()
    fields, pins = offline.read_lock(raw, "development")
    assert fields["profile"] == "development" and pins
    with pytest.raises(ValueError):
        offline.read_lock(raw, "release")
