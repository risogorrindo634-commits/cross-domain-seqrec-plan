"""00§5.1、07§1.5：在调用目标包的首个命令前，宿主必须独立核对交付字节与权限。"""

from pathlib import Path
import os
from types import SimpleNamespace

import pytest

from rsi import guard, schema


def _write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return {"sha256": schema.file_hash(path), "mode": 420, "size": len(body)}


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    """文件仅为临时目录中的占位字节。没有正式签章，不模拟任一成功的设备核验。"""
    base = tmp_path.resolve()
    code, trust = base / "abcdef0-2", base / "publication"
    name = "runtime.lock"
    files = {name: _write(code / name, b"lock\n")}
    for rel in guard._attachments():
        content = b"lock\n" if rel.name == "ENV_LOCK" else rel.name.encode()
        files[rel.as_posix()] = _write(code / rel, content)
        _write(trust / rel, content)
    for directory in ("launcher", "evaluator", "panel_io", "adapters", "tools"):
        key = f"{directory}/__init__.py"
        files[key] = _write(code / key, b"")
    files["tools/doctor.py"] = _write(code / "tools/doctor.py", b"")
    env_id = files[name]["sha256"]
    env = base / "envs" / env_id
    common = {"format": 1, "lock": name, "profile": "release", "release_profile": "external", "env_id": env_id}
    schema.save(code / ".installed.json", dict(common, kind="code", version=code.name,
                                               commit="abcdef0" + "0" * 33, files=files))
    schema.save(env / ".installed.json", dict(common, kind="env", files={name: _write(env / name, b"lock\n")}))
    (env / "venv").mkdir()
    monkeypatch.setattr(guard, "sys", SimpleNamespace(prefix=str(env / "venv"), executable="python3"))
    writable = set()
    monkeypatch.setattr(os, "access", lambda path, flag: path in writable if flag == os.W_OK else True)
    calls = []

    def observe(cmd, root):
        calls.append((cmd, root))
        raise schema.Blocked("03§2：测试在设备检查前终止", "POLICY_BLOCKED")

    monkeypatch.setattr(guard, "_capture", observe)
    return code, env, trust, writable, calls


def _change_marker(root: Path, **changes):
    marker = root / ".installed.json"
    schema.save(marker, {**schema.read(marker), **changes}, replace=True)


@pytest.mark.parametrize("formal", [True, False])
def test_release_never_downgrades_when_flag_omitted(deployment, formal):
    code, _, trust, _, calls = deployment
    with pytest.raises(schema.Blocked, match="设备检查"):
        guard.preflight(code, formal=formal, trust=trust)
    assert len(calls) == 1
    args, cwd = calls[0]
    assert cwd == code and args[-3:] == ["tools.doctor", "--integrity-only", "--strict"]


@pytest.mark.parametrize("case", ["no_trust", "same_tree", "binding", "writable_tool", "writable_sum", "extra",
                                  "writable_marker", "changed_tool", "link", "profile", "commit", "version",
                                  "code_lock", "env_lock", "outside_lock", "env_marker", "env_manifest", "alias"])
def test_reject_before_target_code_runs(deployment, case):
    code, env, trust, writable, calls = deployment
    first = guard._attachments()[0]
    if case == "no_trust":
        trust = None
    elif case == "same_tree":
        trust = code
    elif case == "binding":
        (trust / first).write_bytes(b"changed")
    elif case == "writable_tool":
        writable.add(code / "tools/doctor.py")
    elif case == "writable_sum":
        writable.add(trust / first)
    elif case == "extra":
        (code / "new.py").write_bytes(b"")
    elif case == "writable_marker":
        writable.add(code / ".installed.json")
    elif case == "changed_tool":
        (code / "tools/doctor.py").write_bytes(b"changed")
    elif case == "link":
        (trust / first).unlink()
        (trust / first).symlink_to(code / first)
    elif case == "profile":
        _change_marker(code, profile="development")
    elif case == "commit":
        _change_marker(code, commit="0" * 40)
    elif case == "version":
        _change_marker(code, version="abcdef0-1")
    elif case == "code_lock":
        (code / "runtime.lock").write_bytes(b"changed")
    elif case == "env_lock":
        (env / "runtime.lock").write_bytes(b"changed")
    elif case == "outside_lock":
        _change_marker(env, lock="../runtime.lock")
    elif case == "env_marker":
        _change_marker(env, profile="development")
    elif case == "env_manifest":
        _change_marker(env, files={"runtime.lock": {"sha256": "0" * 64}})
    else:
        (trust / first).unlink()
        (trust / first).hardlink_to(code / first)
    with pytest.raises(schema.Blocked):
        guard.preflight(code, trust=trust)
    assert calls == []


@pytest.mark.parametrize("missing", guard._attachments())
def test_release_without_an_attachment_is_not_development(deployment, missing):
    code, _, _, _, calls = deployment
    (code / missing).unlink()
    files = schema.read(code / ".installed.json")["files"]
    del files[missing.as_posix()]
    _change_marker(code, files=files)
    with pytest.raises(schema.Blocked, match="三份发布附件"):
        guard.preflight(code)
    assert calls == []


def test_release_attachment_must_match_both_installed_locks(deployment):
    code, _, trust, _, calls = deployment
    lock = guard._attachments()[1]
    (trust / lock).write_bytes(b"different\n")
    files = schema.read(code / ".installed.json")["files"]
    files[lock.as_posix()] = _write(code / lock, b"different\n")
    _change_marker(code, files=files)
    with pytest.raises(schema.Blocked, match="安装环境锁"):
        guard.preflight(code, formal=True, trust=trust)
    assert calls == []


@pytest.mark.parametrize("profile", [None, "intranet", "development"])
def test_environment_release_profile_must_match_code_before_loading(deployment, profile):
    code, env, trust, _, calls = deployment
    _change_marker(env, release_profile=profile)
    with pytest.raises(schema.Blocked, match="档位"):
        guard.preflight(code, formal=True, trust=trust)
    assert calls == []


def test_checked_lock_profile_must_match_install_markers(deployment, monkeypatch):
    code, _, trust, _, _ = deployment
    env_id = schema.read(code / ".installed.json")["env_id"]
    monkeypatch.setattr(guard, "_integrity", lambda *a, **kw: {"env": {"profile": "intranet", "env_id": env_id}})
    with pytest.raises(schema.Blocked, match="档位"):
        guard.preflight(code, formal=True, trust=trust)


@pytest.mark.parametrize("name", ["tools/m9_fixture.py", "recipes/auto/trial.json", "recipes/extra.py",
                                   "rsi/cli.py", "rsi/policy.example.json"])
def test_host_only_file_cannot_enter_installed_code_even_with_record(deployment, name):
    code, _, trust, _, calls = deployment
    files = schema.read(code / ".installed.json")["files"]
    files[name] = _write(code / name, b"")
    _change_marker(code, files=files)
    with pytest.raises(schema.Blocked, match="交付范围"):
        guard.preflight(code, formal=True, trust=trust)
    assert not calls
