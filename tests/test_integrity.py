"""00§5.1 的双清单哈希核对：每条规则配一个故意违规的反例。

全部在 tmp_path 里造一个假的仓库根，不碰本仓的 contracts/（只读，红线 1）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from panel_io import integrity
from panel_io.integrity import (
    CONTRACT_SET_FILES,
    CONTRACT_SUMS,
    ENV_FIELDS,
    ENV_LOCK,
    PROTECTED_SUMS,
    WHITELIST_DISTS,
    Environment,
    IntegrityError,
    check,
    require,
)

#: 假仓库里锁定的环境，和下面的 ACTUAL 逐项相等。
LOCK_FIELDS = {
    "os": "Linux", "arch": "aarch64", "glibc": "2.34", "python": "3.11.9",
    "npu": "Ascend910B4", "cann": "8.0.RC2",
}
LOCK_PINS = {**{d: "1.0" for d in WHITELIST_DISTS}, "typing-extensions": "4.12.2"}


def _lock_text(
    fields: dict[str, str] = LOCK_FIELDS, pins: dict[str, str] = LOCK_PINS, profile: str | None = "intranet"
) -> str:
    head = ([f"# profile: {profile}"] if profile else []) + [f"# {k}: {v}" for k, v in fields.items()]
    body = [f"{k}=={v}" for k, v in pins.items()]
    return "\n".join(["# 已知冲突：无", *head, *body]) + "\n"


def _actual(**over: str | None) -> Environment:
    fields: dict[str, str | None] = {**LOCK_FIELDS}
    packages = {**LOCK_PINS, "pytest": "8.3.0"}  # 锁外的包不算错
    for k, v in over.items():
        if k in ENV_FIELDS:
            fields[k] = v
        elif v is None:
            packages.pop(k, None)
        else:
            packages[k] = v
    return Environment(fields=fields, packages=packages)


ACTUAL = _actual()
_REAL_PROBE = integrity.actual_environment


@pytest.fixture(autouse=True)
def _fixed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认把实际环境固定成 ACTUAL，测试不依赖跑测试的这台机器。"""
    monkeypatch.setattr(integrity, "actual_environment", lambda: ACTUAL)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(path: Path, data: str | bytes) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = data.encode("utf-8") if isinstance(data, str) else data
    path.write_bytes(raw)
    return raw


def _contract_sums(root: Path, version: str = "1.0", *, skip: str | None = None) -> None:
    lines = [f"# contract-set {version}"]
    for name in (*CONTRACT_SET_FILES, ENV_LOCK):
        if name == skip:
            continue
        lines.append(f"{_sha((root / 'contracts' / name).read_bytes())}  {name}")
    _write(root / "contracts" / CONTRACT_SUMS, "\n".join(lines) + "\n")


def _protected_sums(root: Path, version: str = "1", *, skip: str | None = None) -> None:
    lines = [f"# protected-package {version}"]
    for rel in sorted(integrity.protected_files(root)):
        if rel == skip:
            continue
        lines.append(f"{_sha((root / rel).read_bytes())}  {rel}")
    _write(root / PROTECTED_SUMS, "\n".join(lines) + "\n")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """一个两份清单都正确的假仓库。"""
    for name in CONTRACT_SET_FILES:
        _write(tmp_path / "contracts" / name, f"# {name}\n\n版本 1.0 · 2026-12-17 · 契约集 · 代理只读\n\n正文\n")
    _write(tmp_path / "contracts" / ENV_LOCK, _lock_text())
    _write(tmp_path / "contracts" / "06_lessons.md", "不属于契约集，不登记\n")
    _write(tmp_path / "evaluator" / "__init__.py", "")
    _write(tmp_path / "evaluator" / "samples" / "cases.json", "{}\n")
    _write(tmp_path / "panel_io" / "__init__.py", "")
    _write(tmp_path / "adapters" / "__init__.py", "")
    _write(tmp_path / "evaluator" / "__pycache__" / "x.cpython-311.pyc", b"\0")
    _write(tmp_path / "model" / "net.py", "# 模型包不受保护\n")
    _contract_sums(tmp_path)
    _protected_sums(tmp_path)
    return tmp_path


# ------------------------------------------------------------------ 正例


def test_both_lists_verified(repo: Path) -> None:
    report = check(repo)
    assert report.status == "verified"
    assert report.contract.version == "1.0" and report.contract.n_files == 7
    assert report.env.env_id == _sha((repo / "contracts" / ENV_LOCK).read_bytes())
    assert report.env.n_packages == len(LOCK_PINS) and report.env.n_unlocked_installed == 1
    assert report.protected.version == "1"
    assert report.protected.n_files == 4  # __pycache__ 不计
    assert json.loads(json.dumps(report.to_json()))["status"] == "verified"
    assert check(repo, formal=True).status == "verified"


def test_non_protected_files_may_change(repo: Path) -> None:
    """模型包和 06、07 不在两份清单里，改了不触发核对失败。"""
    _write(repo / "model" / "net.py", "# 改过\n")
    _write(repo / "contracts" / "06_lessons.md", "改过\n")
    assert check(repo).status == "verified"


def test_star_separator_is_accepted(repo: Path) -> None:
    """`sha256sum -b` 输出的 `<摘要> *<路径>` 也认。"""
    p = repo / PROTECTED_SUMS
    p.write_text(p.read_text().replace("  ", " *"))
    assert check(repo).status == "verified"


# ------------------------------------------------------------------ 缺清单：开发或拒绝


@pytest.mark.parametrize("missing", ["contract", "protected", "env_lock", "all"])
def test_missing_list_is_development_only(repo: Path, missing: str) -> None:
    if missing in ("contract", "all"):
        (repo / "contracts" / CONTRACT_SUMS).unlink()
    if missing in ("protected", "all"):
        (repo / PROTECTED_SUMS).unlink()
    if missing in ("env_lock", "all"):
        (repo / "contracts" / ENV_LOCK).unlink()
        if missing == "env_lock":
            _contract_sums(repo, skip=ENV_LOCK)
            # 清单少登记 ENV_LOCK 本身就是错，所以这里只看 ENV_LOCK 那条路径：删清单
            (repo / "contracts" / CONTRACT_SUMS).unlink()
    report = check(repo)
    assert report.status == "development"
    assert report.notes and "开发用途" in report.notes[0]
    with pytest.raises(IntegrityError, match="正式运行缺少"):
        check(repo, formal=True)


def test_missing_list_does_not_hide_mismatch_in_other(repo: Path) -> None:
    """一份缺、另一份不一致：照样拒绝，开发模式不是绕过核对的口子。"""
    (repo / PROTECTED_SUMS).unlink()
    _write(repo / "contracts" / "02_eval_contract.md", "被改过\n")
    with pytest.raises(IntegrityError, match="02_eval_contract.md：摘要不符"):
        check(repo)


# ------------------------------------------------------------------ contracts/SHA256SUMS 的反例


def test_tampered_contract_file(repo: Path) -> None:
    p = repo / "contracts" / "01_data_contract.md"
    p.write_text(p.read_text() + "顺手修个错字\n")
    with pytest.raises(IntegrityError, match="01_data_contract.md：摘要不符"):
        check(repo)


def test_tampered_env_lock(repo: Path) -> None:
    _write(repo / "contracts" / ENV_LOCK, _lock_text() + "# 改过\n")
    with pytest.raises(IntegrityError, match="ENV_LOCK：摘要不符"):
        check(repo)


def test_contract_file_missing_on_disk(repo: Path) -> None:
    (repo / "contracts" / "05_transfer_contract.md").unlink()
    with pytest.raises(IntegrityError, match="05_transfer_contract.md：缺失"):
        check(repo)


def test_contract_list_must_name_env_lock(repo: Path) -> None:
    _contract_sums(repo, skip=ENV_LOCK)
    with pytest.raises(IntegrityError, match="ENV_LOCK：清单未登记"):
        check(repo)


def test_contract_list_must_not_name_reference_docs(repo: Path) -> None:
    """06、07 独立维护，不属于契约集（00§3），登记进来算错。"""
    p = repo / "contracts" / CONTRACT_SUMS
    extra = f"{_sha((repo / 'contracts' / '06_lessons.md').read_bytes())}  06_lessons.md\n"
    p.write_text(p.read_text() + extra)
    with pytest.raises(IntegrityError, match="06_lessons.md：不属于契约集"):
        check(repo)


def test_contract_header_version_must_match_list(repo: Path) -> None:
    """清单登记 1.1，六个文件的头部还是 1.0：版本号没有同步改（00§7#2）。"""
    _contract_sums(repo, version="1.1")
    with pytest.raises(IntegrityError, match="头部版本 1.0 与清单登记的契约集版本 1.1 不符"):
        check(repo)


# ------------------------------------------------------------------ PROTECTED_SHA256SUMS 的反例


def test_tampered_protected_file(repo: Path) -> None:
    _write(repo / "evaluator" / "__init__.py", "THRESHOLD = 0\n")
    with pytest.raises(IntegrityError, match="evaluator/__init__.py：摘要不符"):
        check(repo)


def test_tampered_protected_data_file(repo: Path) -> None:
    """验收样例这类非 .py 文件也受保护。"""
    _write(repo / "evaluator" / "samples" / "cases.json", '{"changed": true}\n')
    with pytest.raises(IntegrityError, match="cases.json：摘要不符"):
        check(repo)


def test_unlisted_file_in_protected_package(repo: Path) -> None:
    """多一个文件也算不一致（07§1.5）。"""
    _write(repo / "panel_io" / "bypass.py", "")
    with pytest.raises(IntegrityError, match="panel_io/bypass.py：未登记"):
        check(repo)


def test_listed_protected_file_deleted(repo: Path) -> None:
    (repo / "adapters" / "__init__.py").unlink()
    with pytest.raises(IntegrityError, match="adapters/__init__.py：缺失"):
        check(repo)


def test_protected_list_outside_scope(repo: Path) -> None:
    p = repo / PROTECTED_SUMS
    extra = f"{_sha((repo / 'model' / 'net.py').read_bytes())}  model/net.py\n"
    p.write_text(p.read_text() + extra)
    with pytest.raises(IntegrityError, match="model/net.py：不在受保护包范围内"):
        check(repo)


def test_symlink_in_protected_package(repo: Path) -> None:
    target = repo / "model" / "net.py"
    (repo / "panel_io" / "link.py").symlink_to(target)
    with pytest.raises(IntegrityError, match="panel_io/link.py"):
        check(repo)


# ------------------------------------------------------------------ 清单格式


@pytest.mark.parametrize(
    "body, message",
    [
        ("{h}  evaluator/__init__.py\n", "缺少版本行"),
        ("# protected-package 1\n", "没有登记任何文件"),
        ("# contract-set 1.0\n{h}  evaluator/__init__.py\n", "版本类型应为 protected-package"),
        ("# protected-package 1\n# protected-package 2\n{h}  evaluator/__init__.py\n", "登记了两次版本"),
        ("# protected-package 1\n{H}  evaluator/__init__.py\n", "格式不对"),
        ("# protected-package 1\n{h} evaluator/__init__.py\n", "格式不对"),
        ("# protected-package 1\n{h}  /etc/passwd\n", "非相对路径"),
        ("# protected-package 1\n{h}  evaluator/../model/net.py\n", "不规范的路径"),
        ("# protected-package 1\n{h}  evaluator/__init__.py\n{h}  evaluator/__init__.py\n", "重复登记"),
    ],
)
def test_malformed_protected_list(repo: Path, body: str, message: str) -> None:
    h = _sha(b"")
    _write(repo / PROTECTED_SUMS, body.format(h=h, H=h.upper()))
    with pytest.raises(IntegrityError, match=message):
        check(repo)


# ------------------------------------------------------------------ 入口行为


def test_require_exits_on_mismatch(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(repo / "evaluator" / "__init__.py", "x = 1\n")
    with pytest.raises(SystemExit) as exc:
        require("panel-eval", root=repo)
    assert exc.value.code == 2
    assert "摘要不符" in capsys.readouterr().err


def test_require_warns_on_stderr_in_development(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (repo / PROTECTED_SUMS).unlink()
    report = require("rsi.run", root=repo)
    out = capsys.readouterr()
    assert report.status == "development"
    assert out.out == "" and "开发用途" in out.err


def test_this_repo_has_no_lists_yet() -> None:
    """本仓的两份清单还没随发布包到位：只能是开发用途，正式模式拒绝。

    清单到位后这条会失败，提醒把它改成 verified 的断言。
    """
    root = integrity.repo_root()
    assert not (root / "contracts" / CONTRACT_SUMS).exists()
    assert check(root).status == "development"
    with pytest.raises(IntegrityError):
        check(root, formal=True)


def test_evaluator_cli_runs_check(capsys: pytest.CaptureFixture[str]) -> None:
    from evaluator import cli

    assert cli.main(["samples"]) == 0
    assert "00§5.1" in capsys.readouterr().err


def test_evaluator_cli_formal_refuses_without_lists(tmp_path: Path) -> None:
    from evaluator import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(
            ["compare", "--panel", str(tmp_path), "--task", "t", "--candidate", str(tmp_path),
             "--reference", str(tmp_path), "--formal"]
        )
    assert exc.value.code == 2


def test_doctor_reports_integrity(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools import doctor

    load = doctor._load_integrity

    def patched(root: Path):
        mod = load(root)
        mod.actual_environment = lambda: mod.Environment(fields=dict(ACTUAL.fields), packages=dict(ACTUAL.packages))
        return mod

    monkeypatch.setattr(doctor, "_load_integrity", patched)
    # 假仓库里没有 integrity.py，doctor 按路径加载，所以放一份本仓的进去，再重算受保护清单。
    _write(repo / "panel_io" / "integrity.py", (integrity.repo_root() / "panel_io" / "integrity.py").read_bytes())
    _protected_sums(repo)
    assert doctor.check_integrity(repo).status == "pass"
    _write(repo / "panel_io" / "integrity.py", b"# tampered\n" + (repo / "panel_io" / "integrity.py").read_bytes())
    assert doctor.check_integrity(repo).status == "fail"
    (repo / PROTECTED_SUMS).unlink()
    assert doctor.check_integrity(repo).status == "warn"


_WRITE_ATTRS = {"write_text", "write_bytes", "unlink", "rename", "replace", "mkdir", "rmdir", "touch", "chmod"}


def _write_calls(src: str) -> list[str]:
    """源码里所有可能写文件的调用。只读模式的 `.open()` 放过，裸 `open()` 和关键字写模式一律算。"""
    import ast

    bad: list[str] = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr in _WRITE_ATTRS:
                bad.append(f"{node.lineno}: {func.attr}")
            elif func.attr == "open":
                if isinstance(func.value, ast.Name) and func.value.id == "os":
                    bad.append(f"{node.lineno}: os.open")
                    continue
                modes = [a.value for a in node.args if isinstance(a, ast.Constant)]
                modes += [kw.value.value for kw in node.keywords if kw.arg == "mode" and isinstance(kw.value, ast.Constant)]
                if any(m not in ("r", "rb") for m in modes):
                    bad.append(f"{node.lineno}: open{tuple(modes)}")
            elif isinstance(func.value, ast.Name) and func.value.id == "shutil":
                bad.append(f"{node.lineno}: shutil.{func.attr}")
        elif isinstance(func, ast.Name) and func.id == "open":
            bad.append(f"{node.lineno}: open")
    return bad


def test_integrity_module_never_writes() -> None:
    """doctor 的只读目录扫描豁免了 integrity.py（它要读 contracts/），豁免的前提是它不写任何文件。"""
    from tools.env_policy import READONLY_READERS

    for rel in READONLY_READERS:
        assert _write_calls((integrity.repo_root() / rel).read_text(encoding="utf-8")) == [], rel


@pytest.mark.parametrize(
    "src",
    [
        "Path('contracts/SHA256SUMS').write_text('x')\n",
        "p.open('w')\n",
        "p.open(mode='w')\n",
        "os.open('x', 0)\n",
        "shutil.copy('a', 'b')\n",
        "open('contracts/ENV_LOCK', 'a')\n",
        "p.unlink()\n",
    ],
)
def test_write_scan_catches_writes(src: str) -> None:
    """反例：上面那条扫描真能抓到写调用。"""
    assert _write_calls(src)


# ------------------------------------------------------------------ ENV_LOCK 与实际环境（03§2）


@pytest.mark.parametrize(
    "over, message",
    [
        ({"os": "Windows"}, "os：锁定 Linux，实际 Windows"),
        ({"arch": "x86_64"}, "arch：锁定 aarch64，实际 x86_64"),
        ({"glibc": "2.39"}, "glibc：锁定 2.34，实际 2.39"),
        ({"glibc": None}, "glibc：锁定 2.34，实际无法确认"),
        ({"python": "3.11.10"}, "python：锁定 3.11.9，实际 3.11.10"),
        ({"npu": None}, "npu：锁定 Ascend910B4，实际无法确认"),
        ({"cann": None}, "cann：锁定 8.0.RC2，实际无法确认"),
        ({"numpy": "2.0.0"}, "numpy：锁定 1.0，实际 2.0.0"),
        ({"torch": "1.0+cpu"}, "torch：锁定 1.0，实际 1.0\\+cpu"),
        ({"typing-extensions": None}, "typing-extensions：锁定 4.12.2，实际未安装"),
    ],
)
def test_environment_mismatch_refuses(repo: Path, over: dict, message: str) -> None:
    with pytest.raises(IntegrityError, match="03§2：实际环境与 ENV_LOCK 不一致.*" + message):
        check(repo, actual=_actual(**over))


def test_environment_mismatch_refuses_without_hash_lists(repo: Path) -> None:
    """清单没到也照样核对环境：开发模式不是绕过核对的口子。"""
    (repo / "contracts" / CONTRACT_SUMS).unlink()
    (repo / PROTECTED_SUMS).unlink()
    with pytest.raises(IntegrityError, match="python"):
        check(repo, actual=_actual(python="3.13.0"))


def test_package_names_are_normalized(repo: Path) -> None:
    """锁里写 Scikit_Learn、实际装的是 scikit-learn：同一个包。"""
    pins = {**LOCK_PINS}
    pins.pop("scikit-learn")
    pins["Scikit_Learn"] = "1.0"
    _write(repo / "contracts" / ENV_LOCK, _lock_text(pins=pins))
    _contract_sums(repo)
    assert check(repo).status == "verified"


def test_spaced_npu_device_name_is_parsed(repo: Path) -> None:
    """部分环境下设备名含空格（如 Ascend 910B4），ENV_LOCK 应正常解析并逐字比对。"""
    fields = {**LOCK_FIELDS, "npu": "Ascend 910B4"}
    _write(repo / "contracts" / ENV_LOCK, _lock_text(fields=fields))
    _contract_sums(repo)
    assert check(repo, actual=_actual(npu="Ascend 910B4")).status == "verified"


@pytest.mark.parametrize("target", ["contracts/SHA256SUMS", "PROTECTED_SHA256SUMS", "contracts/ENV_LOCK"])
def test_symlinked_manifest_or_env_lock_is_refused(repo: Path, tmp_path: Path, target: str) -> None:
    """清单文件或 ENV_LOCK 本身是符号链接时必须拒绝（00§5.1、03§2）。"""
    path = repo / target
    moved = tmp_path / ("moved_" + path.name)
    moved.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(moved)
    with pytest.raises(IntegrityError, match="符号链接"):
        check(repo)


def test_symlinked_protected_top_dir_is_refused(repo: Path, tmp_path: Path) -> None:
    """受保护包顶层目录本身是符号链接时必须拒绝（00§5.1）。"""
    import shutil

    moved = tmp_path / "moved_adapters"
    shutil.move(str(repo / "adapters"), str(moved))
    (repo / "adapters").symlink_to(moved)
    with pytest.raises(IntegrityError, match="符号链接"):
        check(repo)


@pytest.mark.parametrize(
    "text, message",
    [
        (_lock_text() + "numpy>=1.0\n", "不是 `名字==版本`"),
        (_lock_text() + "-e .\n", "不是 `名字==版本`"),
        (_lock_text() + "numpy==1.0 ; python_version<'3.12'\n", "不是 `名字==版本`"),
        (_lock_text() + "numpy==1.1\n", "重复锁定"),
        (_lock_text() + "# python: 3.12\n", "重复写了 python"),
        (_lock_text(fields={k: v for k, v in LOCK_FIELDS.items() if k != "cann"}), "缺少平台字段 cann"),
        (_lock_text(pins={k: v for k, v in LOCK_PINS.items() if k != "lightgbm"}), "没有锁定白名单依赖 lightgbm"),
    ],
)
def test_malformed_env_lock(repo: Path, text: str, message: str) -> None:
    _write(repo / "contracts" / ENV_LOCK, text)
    _contract_sums(repo)
    with pytest.raises(IntegrityError, match=message):
        check(repo)


def test_whitelist_matches_env_policy() -> None:
    """integrity 不 import tools，白名单另抄一份；这里保证两份一致。"""
    from tools.env_policy import DEPENDENCIES

    assert set(WHITELIST_DISTS) == {integrity.normalize_dist(d.dist_name) for d in DEPENDENCIES}


def test_actual_environment_probe_on_this_machine() -> None:
    """真探测一次本机：六个字段都有键，包名都已规范化。"""
    env = _REAL_PROBE()
    assert set(env.fields) == set(ENV_FIELDS)
    assert env.fields["python"] and env.fields["os"] and env.fields["arch"]
    assert env.fields["cann"] == integrity._detect_cann()
    assert env.packages and all(k == integrity.normalize_dist(k) for k in env.packages)
    assert "pytest" in env.packages


# ---- 03§2@1.1：档位与无 NPU 的外网档 ----

NO_NPU = {**LOCK_FIELDS, "npu": "none", "cann": "none"}


def _lock_repo(tmp_path: Path, text: str) -> Path:
    _write(tmp_path / "contracts" / ENV_LOCK, text)
    return tmp_path


def test_external_lock_without_npu_matches_a_machine_without_npu(tmp_path: Path) -> None:
    repo = _lock_repo(tmp_path, _lock_text(fields=NO_NPU, profile="external"))
    env = integrity.verify_env_lock(repo, _actual(npu=None, cann=None))
    assert env is not None and env.profile == "external"


def test_intranet_profile_is_reported(tmp_path: Path) -> None:
    repo = _lock_repo(tmp_path, _lock_text())
    env = integrity.verify_env_lock(repo, ACTUAL)
    assert env is not None and env.profile == "intranet"


def test_external_lock_without_npu_refuses_a_machine_with_npu(tmp_path: Path) -> None:
    """锁写 none 而实际探测到卡：环境与锁不符，不能当成「没写就不查」。"""
    repo = _lock_repo(tmp_path, _lock_text(fields=NO_NPU, profile="external"))
    with pytest.raises(IntegrityError, match="npu：锁定 none，实际 Ascend910B4"):
        integrity.verify_env_lock(repo, ACTUAL)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (_lock_text(profile=None), "须写明档位"),
        (_lock_text(profile="release"), "须写明档位"),
        (_lock_text(fields=NO_NPU, profile="intranet"), "回网档须写明内网的 NPU"),
        (_lock_text(fields={**LOCK_FIELDS, "npu": "none"}, profile="external"), "须同时为 none"),
        (_lock_text(fields={**NO_NPU, "glibc": "none"}, profile="external"), "glibc 必须写实际值"),
    ],
)
def test_bad_profile_or_none_is_refused(tmp_path: Path, text: str, match: str) -> None:
    repo = _lock_repo(tmp_path, text)
    with pytest.raises(IntegrityError, match=match):
        integrity.verify_env_lock(repo, _actual(npu=None, cann=None))


@pytest.mark.parametrize("runtime", ["8.5.2", "8.5.1", None, 852, "未知", "缺失"])
def test_cann_requires_consistent_components(monkeypatch, runtime):
    from types import SimpleNamespace
    versions = dict(CANN="8.5.2", TOOLKIT="8.5.2", RUNTIME=runtime)
    if runtime == "缺失":
        del versions["RUNTIME"]
    module = SimpleNamespace(get_cann_version=versions.__getitem__)
    monkeypatch.setattr(integrity.importlib, "import_module", lambda name: module)
    assert integrity._detect_cann() == ("8.5.2" if runtime == "8.5.2" else None)


@pytest.mark.parametrize("invalid", ["unknown", "0.0.0", "8.5.2\n", None, 123])
def test_cann_rejects_matching_placeholders(monkeypatch, invalid):
    from types import SimpleNamespace
    module = SimpleNamespace(get_cann_version=lambda name: invalid)
    monkeypatch.setattr(integrity.importlib, "import_module", lambda name: module)
    assert integrity._detect_cann() is None


def test_queue_boundary(repo):
    """00§5.1：普通策略只允许固定的数据文件，不能借同名模块加载代码。"""
    _write(repo/"launcher/queue.json", '{"order":"listed","backoff":30}')
    assert check(repo).status == "verified"
    _write(repo/"launcher/queue.py", "x=1")
    with pytest.raises(IntegrityError, match="未登记"):
        check(repo)
