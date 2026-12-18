"""07§1、§6：代码包和环境包的交付边界及反例。"""

import hashlib
import json
import subprocess
import zipfile

import pytest

from tools import bundle, doctor, offline
from tools.env_policy import WRITABLE_DIRS


LOCK = b"# profile: development\n# os: Linux\n# arch: aarch64\n# python: 3.12.1\nnumpy==1.0\n"


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ["train.py", "predict.py", "ledger/usage.py", "recipes/first.json", "rsi/cli.py",
                 "recipes/auto/draft.json", "tests/test_demo.py", "tools/m9_fixture.py", "out/leak.json"]:
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(name.encode() + b"\r\n")
    for args in [["init", "-q"], ["-c", "core.autocrlf=false", "add", "."],
                 ["-c", "user.name=test", "-c", "user.email=test@invalid", "commit", "-qm", "M9"]]:
        subprocess.run(["git", *args], cwd=repo, check=True)
    (tmp_path / "dev.lock").write_bytes(LOCK)
    return repo


def code(repo, suffix, *, serial=1):
    archive = repo.parent / f"{suffix}.zip"
    args = ["code", "--repo", str(repo), "--dev-lock", str(repo.parent / "dev.lock"),
            "--serial", str(serial), "--out", str(archive)]
    assert bundle.main(args) == 0
    return archive


def test_commit_is_the_only_code_input(repo):
    first = code(repo, "first")
    (repo / "train.py").write_text("未提交的实验")
    (repo / "recipes/unreleased.json").write_text("不应出现")
    second = code(repo, "second")
    assert first.read_bytes() == second.read_bytes()
    digest = offline.file_hash(first)
    info = offline.verify(first, digest)
    assert info["env_id"] == hashlib.sha256(LOCK).hexdigest()
    assert info["profile"] == "development"
    assert set(info["blobs"]) == {"train.py", "predict.py", "ledger/usage.py", "recipes/first.json"}
    assert set(info["files"]) == set(info["blobs"]) | {"development.lock"}
    with zipfile.ZipFile(first) as z:
        assert z.read("train.py") == b"train.py\r\n"
    with pytest.raises(ValueError, match="摘要"):
        offline.verify(first, "0" * 64)
    with zipfile.ZipFile(second, "a") as z:
        z.writestr("extra", b"")
    with pytest.raises(ValueError):
        offline.verify(second, offline.file_hash(second))


@pytest.mark.parametrize("name", ["../x", "/root", "a//b", "a/./b", "a\\b", "a/../x", ".installed.json", "c:/z"])
def test_archive_paths_are_explicit(name):
    with pytest.raises(ValueError, match="07§6"):
        offline.safe_name(name)


def test_install_is_exclusive_and_does_not_fall_back_to_host(repo, tmp_path):
    archive = code(repo, "code")
    digest = offline.file_hash(archive)
    root = tmp_path / "install"
    dest = offline.install(archive, digest, root)
    try:
        with pytest.raises(ValueError, match="先安装环境包"):
            offline.switch(root, dest.name)
        assert not (root / "current").exists()
        with pytest.raises(FileExistsError):
            offline.install(archive, digest, root)
        assert not (dest.stat().st_mode & 0o222)
    finally:
        for p in [dest, *dest.rglob("*")]:
            if p.is_dir():
                p.chmod(0o755)


def test_unknown_lock_and_masquerading_as_a_release_are_refused(tmp_path):
    for bad in (LOCK + b"--index-url file\n", LOCK + b"numpy==2.0\n", LOCK.replace(b"==", b">="),
                LOCK.replace(b"development", b"release")):
        with pytest.raises(ValueError):
            offline.read_lock(bad, "development")
    with pytest.raises(ValueError):
        offline.read_lock(LOCK, "release")
    with pytest.raises(ValueError, match="00§5.1"):
        bundle.release(tmp_path, {})


def test_wheel_must_cover_every_pin_without_external_links(tmp_path):
    mother = tmp_path / "runtime"
    (mother / "bin").mkdir(parents=True)
    exe = mother / "bin/python3"
    exe.write_bytes(b"")
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    with zipfile.ZipFile(wheels / "demo.whl", "w") as z:
        z.writestr("demo-1.dist-info/METADATA", "Name: demo\nVersion: 1\n")
        z.writestr("demo/vendor/example.dist-info/METADATA", "Name: example\nVersion: 2\n")
    assert set(bundle.environment(mother, wheels, {"demo": "1"})) == {"wheels/demo.whl", "python/bin/python3"}
    for pins in ({"demo": "1", "other": "1"}, {"demo": "2"}, {}):
        with pytest.raises(ValueError, match="07§1.3"):
            bundle.environment(mother, wheels, pins)
    (mother / "outside").symlink_to(wheels / "demo.whl")
    with pytest.raises(ValueError, match="07§1.4"):
        bundle.environment(mother, wheels, {"demo": "1"})


def test_read_only_code_and_probes_are_independent(tmp_path, capsys):
    old = tmp_path / "contracts/.doctor_write_probe"
    old.parent.mkdir()
    old.write_text("已有文件")
    assert doctor.check_readonly_mount(tmp_path).status == "warn"
    assert old.read_text() == "已有文件"
    assert "ledger" not in WRITABLE_DIRS and "recipes/auto" in WRITABLE_DIRS
    outside = tmp_path / "other"
    outside.mkdir()
    (tmp_path / "recipes").symlink_to(outside)
    assert not doctor.check_writable_allowlist(tmp_path).ok
    assert not (outside / "auto").exists()
    assert doctor.main(["--integrity-only"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "development"
    assert doctor.main(["--integrity-only", "--strict"]) != 0
    assert "00§5.1" in capsys.readouterr().err


def test_offline_lock_ignores_non_platform_comments_and_allows_spaced_npu():
    raw = (
        b"# profile: external\n# glibc: 2.34\n# cann: 8.1\n"
        b"# note: first\n"
        b"# note: second\n"
        b"# os: Linux\n"
        b"# arch: aarch64\n"
        b"# python: 3.12.1\n"
        b"# npu: Ascend 910B4\n"
        b"numpy==1.0\n"
    )
    fields, pins = offline.read_lock(raw, "release")
    assert fields["npu"] == "Ascend 910B4"
    assert "note" not in fields
    assert pins == {"numpy": "1.0"}


def test_offline_run_writes_banner_to_stderr_and_preserves_exit_code(repo, tmp_path, capfd):
    archive = code(repo, "code_run")
    digest = offline.file_hash(archive)
    root = tmp_path / "install"
    folder = offline.install(archive, digest, root)
    env_id = offline.verify(archive, digest)["env_id"]
    env_dir = root / "envs" / env_id
    (env_dir / "venv/bin").mkdir(parents=True)
    fake_py = env_dir / "venv/bin/python3"
    fake_py.write_text("#!/bin/sh\necho '{\"ok\": true}'\nexit 1\n")
    fake_py.chmod(0o755)
    (env_dir / "development.lock").write_bytes(LOCK)
    (env_dir / ".installed.json").write_bytes(
        offline.canonical({"kind": "env", "env_id": env_id, "profile": "development", "lock": "development.lock"})
    )
    (root / "current").symlink_to(folder)
    capfd.readouterr()  # 清掉上面 bundle.main 打印的构建输出
    try:
        rc = offline.run(root, "doctor", ["--json", f"--work-root={tmp_path / 'w'}"])
        captured = capfd.readouterr()
        assert rc == 1
        assert json.loads(captured.err)["env_id"] == env_id
        assert json.loads(captured.out) == {"ok": True}
    finally:
        for p in [folder, *folder.rglob("*")]:
            if p.is_dir():
                p.chmod(0o755)


def test_panel_spec_allows_zero_static_columns(tmp_path):
    """01§4、01§7：没有静态列时不应提供 static.parquet，panel_spec 须正常放行并拒绝多余 static.parquet。"""
    from rsi import guard, schema

    view = tmp_path.resolve() / "A00"
    (view / "features").mkdir(parents=True)
    meta = {
        "contract_version": "1.0",
        "dataset": "synth",
        "anchor": "A00",
        "feature_end": 11,
        "columns": [{"name": "c_000", "kind": "numeric", "transform": "none"}],
        "static": [],
        "tasks": [{"name": "churn", "label_start": 12, "label_end": 15, "available_at": 15,
                   "eval_users": {"sha256": "a" * 64}}],
    }
    (view / "meta.json").write_bytes(schema.canonical(meta))
    (view / "features/part-00000.parquet").write_bytes(b"feat")
    (view / "labels.parquet").write_bytes(b"lbl")
    files = {
        "meta.json": schema.file_hash(view / "meta.json"),
        "features/part-00000.parquet": schema.file_hash(view / "features/part-00000.parquet"),
        "labels.parquet": schema.file_hash(view / "labels.parquet"),
    }
    receipt = {"validated": "synth/A00", "role": "train", "files": files}
    (view / "receipt.json").write_bytes(schema.canonical(receipt))

    spec = guard.panel_spec(tmp_path.resolve(), "synth/A00", "train", "churn")
    assert spec["panel"] == "synth/A00"

    # 反例：meta["static"] 为空却夹带 static.parquet 必须拒绝
    (view / "static.parquet").write_bytes(b"extra")
    files["static.parquet"] = schema.file_hash(view / "static.parquet")
    (view / "receipt.json").write_bytes(schema.canonical(receipt))
    with pytest.raises(schema.Blocked):
        guard.panel_spec(tmp_path.resolve(), "synth/A00", "train", "churn")


def test_indented_lock_fields_cannot_change_profile():
    indented = b"\n".join(b"  " + line + b"  " for line in LOCK.splitlines())
    assert offline.read_lock(indented, "development") == offline.read_lock(LOCK, "development")
    with pytest.raises(ValueError, match="03§2"):
        offline.read_lock(indented.replace(b"development", b"unknown"), "release")


@pytest.mark.parametrize("profile,npu,cann", [
    ("external", "none", "none"), ("external", "Ascend 910B4", "8.5"),
    ("intranet", "Ascend 910B4", "8.5"),
])
def test_archive_kind_and_release_profile_are_separate(profile, npu, cann):
    raw = LOCK.replace(b"development", profile.encode()) + (
        f"# glibc: 2.34\n# npu: {npu}\n# cann: {cann}\n").encode()
    assert offline.read_lock(raw, "release")[0]["profile"] == profile
    with pytest.raises(ValueError):
        offline.read_lock(raw, "development")


@pytest.mark.parametrize("profile,npu,cann", [
    ("intranet", "none", "none"), ("external", "none", "8.5"), ("external", "Ascend", "none"),
    ("development", "none", "none"), ("release", "none", "none"), ("", "none", "none"),
])
def test_missing_or_invalid_release_profile(profile, npu, cann):
    raw = LOCK.replace(b"development", profile.encode()) + (
        f"# glibc: 2.34\n# npu: {npu}\n# cann: {cann}\n").encode()
    with pytest.raises(ValueError):
        offline.read_lock(raw, "release")


def _commit(repo):
    subprocess.run(["git", "-c", "core.autocrlf=false", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@invalid", "-c", "commit.gpgsign=false",
                    "commit", "-qm", "合成交付边界"], cwd=repo, check=True)


def test_proposal_binds_identical_python_files_from_git_and_installed_code(repo, tmp_path):
    """07§1：从同一提交建包再离线安装，宿主与目标端的交付源码摘要必须一致。"""
    from rsi import guard, schema
    from tools.env_policy import DELIVERED_DIRS, READONLY_DIRS

    for directory in DELIVERED_DIRS:
        if directory not in READONLY_DIRS and directory != "recipes":
            module = repo / directory / "__init__.py"
            module.parent.mkdir(parents=True, exist_ok=True)
            module.write_bytes(b"")
    for rel in ("model/m9_fixture.py", "tools/sub/m9_fixture.py", "tools/doctor.py", "recipes/README.md"):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(rel.encode())
    _commit(repo)
    archive = code(repo, "checkout")
    dest = offline.install(archive, offline.file_hash(archive), tmp_path / "paired")
    try:
        expected = guard.code_digest(dest.resolve())
        assert guard.code_digest(repo.resolve()) == expected
        assert not (dest / "tools/m9_fixture.py").exists() and not (dest / "recipes/README.md").exists()
        assert not (dest / "recipes/auto").exists() and not (dest / "rsi").exists()
        for rel in ("tools/m9_fixture.py", "recipes/auto/draft.json", "rsi/cli.py"):
            (repo / rel).write_text("演练器单独更新")
            assert guard.code_digest(repo.resolve()) == expected
        for rel in ("train.py", "predict.py", "model/m9_fixture.py", "tools/sub/m9_fixture.py",
                    "tools/doctor.py", "ledger/usage.py"):
            path = repo / rel
            old = path.read_bytes()
            path.write_bytes(old + b"\n")
            assert guard.code_digest(repo.resolve()) != expected
            path.write_bytes(old)
        fixture = repo / "tools/m9_fixture.py"
        fixture.unlink()
        fixture.symlink_to("doctor.py")
        with pytest.raises(schema.Blocked, match="链接"):
            guard.code_digest(repo.resolve())
        _commit(repo)
        with pytest.raises(ValueError, match="链接"):
            bundle.source(repo, "HEAD")
    finally:
        for path in [dest, *dest.rglob("*")]:
            if path.is_dir():
                path.chmod(0o755)


def test_reject_python_disguised_as_recipe(repo):
    (repo / "recipes/extra.py").write_text("跳过配方核对")
    _commit(repo)
    with pytest.raises(ValueError, match="00§6"):
        bundle.source(repo, "HEAD")


def test_queue_policy_delivery(repo):
    """00§5.1：只交付已登记的声明文件，不放宽到任意启动器数据。"""
    directory = repo/"launcher"
    directory.mkdir(exist_ok=True)
    (directory/"queue.json").write_bytes(b'{"order":"listed","backoff":30}')
    _commit(repo)
    assert "launcher/queue.json" in bundle.source(repo, "HEAD")[1]
    (directory/"extra.json").write_bytes(b'{}')
    _commit(repo)
    with pytest.raises(ValueError, match="00§6"):
        bundle.source(repo, "HEAD")
