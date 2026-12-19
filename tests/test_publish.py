"""00§5.1@1.1 外网档发布工具：生成的可信目录能按正式口径核过，且不碰仓库；每条拒绝配一个反例。"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from panel_io import integrity
from tools import doctor, offline, publish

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


def test_only_a_verified_external_cpu_release_skips_the_npu_dependency(repo, tmp_path, monkeypatch):
    out = tmp_path / "trusted"
    publish.external(repo, "HEAD", "qa", out)
    monkeypatch.setattr(doctor, "_load_integrity", lambda root: integrity)
    assert doctor._inspect_integrity(out)[1]
    assert not doctor._inspect_integrity(repo)[1]
    monkeypatch.setattr(integrity, "actual_environment", lambda: _env(npu="Ascend", cann="8.0"))
    check, cpu = doctor._inspect_integrity(out)
    assert check.status == "fail" and not cpu


@pytest.mark.parametrize("profile", ["external", "intranet"])
def test_npu_release_cannot_skip_the_extension(repo, tmp_path, monkeypatch, profile):
    env = _env(npu="Ascend", cann="8.0")
    env.packages["torch-npu"] = "2.0"
    monkeypatch.setattr(integrity, "actual_environment", lambda: env)
    monkeypatch.setattr(publish, "closure", lambda roots: {n: env.packages[n] for n in roots})
    out = tmp_path / "trusted"
    publish.external(repo, "HEAD", "qa", out)
    monkeypatch.setattr(doctor, "_load_integrity", lambda root: integrity)
    if profile == "intranet":
        # 用相同环境模拟独立输入的回网档，外网工具不会签发它。
        c = out / "contracts"
        lock, sums = c / "ENV_LOCK", c / "SHA256SUMS"
        for p in (lock, sums):
            p.chmod(0o600)
        old = integrity.sha256_file(lock)
        lock.write_bytes(lock.read_bytes().replace(b"external", b"intranet"))
        sums.write_text(sums.read_text().replace(old, integrity.sha256_file(lock)))
    check, cpu = doctor._inspect_integrity(out)
    assert check.status == "pass" and not cpu
    del env.packages["torch-npu"]
    check, cpu = doctor._inspect_integrity(out)
    assert check.status == "fail" and not cpu


def test_broken_npu_installation_remains_a_warning_even_in_cpu_mode(monkeypatch):
    from types import SimpleNamespace
    def pretend(name):
        if name == "torch_npu":
            raise ImportError("扩展不可用")
        return SimpleNamespace()
    monkeypatch.setattr(doctor.importlib, "import_module", pretend)
    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda name: None)
    assert doctor.check_dependencies(cpu_release=True).status == "pass"
    assert doctor.check_dependencies().status == "warn"
    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda name: object())
    assert doctor.check_dependencies(cpu_release=True).status == "warn"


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


@pytest.mark.parametrize("component", ["torch-npu", "cann"])
def test_uncertain_device_does_not_issue_a_cpu_release(repo, tmp_path, monkeypatch, component):
    env = _env(cann="8.0" if component == "cann" else None)
    if component == "torch-npu":
        env.packages[component] = "2.0"
        def broken(name):
            raise ImportError(name)
        monkeypatch.setattr(publish.importlib, "import_module", broken)
    monkeypatch.setattr(integrity, "actual_environment", lambda: env)
    with pytest.raises(ValueError, match="无法确认 NPU"):
        publish.external(repo, "HEAD", "1", tmp_path / "trusted")
    assert not (tmp_path / "trusted").exists()


def test_installed_extension_with_verified_zero_devices_is_pinned(monkeypatch):
    from types import SimpleNamespace
    env = _env()
    env.packages["torch-npu"] = "2.0"
    monkeypatch.setattr(integrity, "actual_environment", lambda: env)
    monkeypatch.setattr(publish, "closure", lambda roots: {k: env.packages[k] for k in roots})
    torch = SimpleNamespace(npu=SimpleNamespace(device_count=lambda: 0))
    monkeypatch.setattr(publish.importlib, "import_module", lambda name: torch)
    lock = publish.external_lock(integrity)
    assert b"torch-npu==2.0" in lock and b"# npu: none" in lock
    torch.npu.device_count = lambda: 1
    with pytest.raises(ValueError, match="无法确认 NPU"):
        publish.external_lock(integrity)


def test_closure_distinguishes_required_and_optional_dependencies(monkeypatch):
    from types import SimpleNamespace
    root = SimpleNamespace(version="1", requires=['extra_dep; extra == "demo"', 'conditional; os_name == "nt"'])
    monkeypatch.setattr(publish, "_installed", lambda: {"top": root})
    assert publish.closure(("top",)) == {"top": "1"}
    root.requires.append("missing_dist >= 2")
    with pytest.raises(ValueError, match="missing-dist"):
        publish.closure(("top",))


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


def test_release_to_bundle_preserves_external_profile(repo, tmp_path):
    """00§5.1：不能在打包时把发布档位混为无来源的 release 字样。"""
    from argparse import Namespace
    from tools import bundle

    for name in ("train.py", "predict.py"):
        (repo / name).write_text("")
    subprocess.run(["git", "add", "train.py", "predict.py"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@invalid",
                    "commit", "-qm", "entry"], cwd=repo, check=True)
    trust = tmp_path / "trusted"
    result = publish.external(repo, "HEAD", "7", trust)
    target = tmp_path / "code.zip"
    built = bundle.build(Namespace(kind="code", serial=1, repo=repo, rev="HEAD", release=trust, out=target))
    info = offline.verify(target, built["sha256"])
    assert info["release_profile"] == result["profile"] == "external"
    assert info["env_id"] == result["env_id"] and info["profile"] == "release"


def test_publish_cannot_write_into_source_or_alias(repo, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(repo, target_is_directory=True)
    for root in (repo, alias):
        with pytest.raises(ValueError, match="仓库外"):
            publish.external(repo, "HEAD", "1", root / "forbidden")
        assert not (repo / "forbidden").exists()


def test_failed_verification_does_not_leave_a_release(repo, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("00§5.1：核验失败")
    monkeypatch.setattr(integrity, "check", fail)
    target = tmp_path / "refused"
    with pytest.raises(ValueError, match="核验失败"):
        publish.external(repo, "HEAD", "1", target)
    assert not target.exists()


def test_devlock_refuses_an_existing_link(repo, tmp_path, monkeypatch):
    target = tmp_path / "missing"
    link = tmp_path / "dev.lock"
    link.symlink_to(target)
    assert publish.main(["devlock", "--out", str(link)]) == 2
    assert not target.exists()
    monkeypatch.setattr(publish, "repo_root", lambda: repo)
    assert publish.main(["devlock", "--out", str(repo / "local.lock")]) == 2
    assert not (repo / "local.lock").exists()


def test_wrong_integrity_version_cannot_verify_publication(repo, tmp_path):
    (repo / "panel_io/integrity.py").write_text("# 另一版核验器")
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@invalid",
                    "commit", "-qam", "changed"], cwd=repo, check=True)
    with pytest.raises(ValueError, match="核验器"):
        publish.external(repo, "HEAD", "2", tmp_path / "wrong")


def test_optional_code_bundle_pins_the_reviewed_commit(repo, tmp_path, monkeypatch, capsys):
    import json

    for name in ("train.py", "predict.py"):
        (repo / name).write_text("")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    commit = ["git", "-c", "user.name=test", "-c", "user.email=test@invalid", "commit"]
    subprocess.run(commit + ["-qm", "entry"], cwd=repo, check=True)
    prepare = publish.external

    def advance(*args, **kwargs):
        result = prepare(*args, **kwargs)
        (repo / "train.py").write_text("# 尚未复核的新提交")
        subprocess.run(commit + ["-qam", "next"], cwd=repo, check=True)
        return result

    monkeypatch.setattr(publish, "external", advance)
    target, trust = tmp_path / "code.zip", tmp_path / "trusted"
    argv = ["external", "--repo", str(repo), "--protected-version", "8", "--out", str(trust), "--code-out"]
    assert publish.main([*argv, str(trust / "nested.zip")]) == 2
    assert not trust.exists()
    assert publish.main([*argv, str(target)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["commit"] == info["code"]["commit"] != publish._git(repo, "rev-parse", "HEAD").decode().strip()
    assert offline.verify(target, info["code"]["sha256"])["env_id"] == info["env_id"]


def test_protected_version_comes_from_the_reviewed_commit(repo: Path) -> None:
    """00§5.2#2@1.3：版本号在受审提交内确定，发布时不用人填；显式给的必须与提交一致。"""
    with pytest.raises(ValueError, match="没有 PROTECTED_VERSION"):
        publish.committed_version(repo, "HEAD")
    assert publish.committed_version(repo, "HEAD", "legacy") == "legacy"
    (repo / "PROTECTED_VERSION").write_text("5\n")
    for args in (["add", "."], ["-c", "user.name=test", "-c", "user.email=test@invalid", "commit", "-qm", "v5"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    assert publish.committed_version(repo, "HEAD") == "5"
    assert publish.committed_version(repo, "HEAD", "5") == "5"
    with pytest.raises(ValueError, match="不一致"):
        publish.committed_version(repo, "HEAD", "6")
    # 旧提交里没有这个文件，不能拿新提交的版本号去冒充。
    with pytest.raises(ValueError, match="没有 PROTECTED_VERSION"):
        publish.committed_version(repo, "HEAD~1")


def test_devices_publish_only_from_clean_main_and_real_hardware(repo, tmp_path, monkeypatch):
    """00§5.3：从部署方镜像固定版本，无手填发布号或人工确认，CPU 和待合分支不能冒充。"""
    main = publish._git(repo, "rev-parse", "HEAD").decode().strip()
    publish._git(repo, "update-ref", "refs/remotes/origin/main", main)
    assert publish.device_commit(repo, "HEAD") == publish.device_commit(repo, main) == main
    with pytest.raises(ValueError, match="主干"):
        publish.device_commit(repo, "1"*40)
    with pytest.raises(ValueError, match="昇腾"):
        publish.external(repo, main, "7", tmp_path/"cpu", devices=True)
    assert not (tmp_path/"cpu").exists()
    env = _env("Ascend 910B", "8.5")
    env.packages["torch-npu"] = "2.0"
    monkeypatch.setattr(integrity, "actual_environment", lambda: env)
    monkeypatch.setattr(publish, "closure", lambda roots: {n: env.packages[n] for n in roots})
    with pytest.raises(ValueError, match="验收包"):
        publish.external(repo, main, "acceptance-test", tmp_path/"test", devices=True)
    result = publish.external(repo, main, "7", tmp_path/"ascend", devices=True)
    assert result["profile"] == "external" and result["commit"] == main
    (repo/"change").write_text("未合入")
    with pytest.raises(ValueError, match="主干"):
        publish.device_commit(repo, "HEAD")
    publish._git(repo, "add", "change")
    publish._git(repo, "-c", "user.name=test", "-c", "user.email=test@invalid", "commit", "-qm", "next")
    with pytest.raises(ValueError, match="主干"):
        publish.device_commit(repo, "HEAD")
