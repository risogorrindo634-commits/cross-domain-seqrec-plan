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
    ENV_LOCK,
    PROTECTED_SUMS,
    IntegrityError,
    check,
    require,
)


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
    _write(tmp_path / "contracts" / ENV_LOCK, "python 3.11\n")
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


@pytest.mark.parametrize("missing", ["contract", "protected", "both"])
def test_missing_list_is_development_only(repo: Path, missing: str) -> None:
    if missing in ("contract", "both"):
        (repo / "contracts" / CONTRACT_SUMS).unlink()
    if missing in ("protected", "both"):
        (repo / PROTECTED_SUMS).unlink()
    report = check(repo)
    assert report.status == "development"
    assert report.notes and "开发用途" in report.notes[0]
    with pytest.raises(IntegrityError, match="00§5.1：正式运行缺少"):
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
    _write(repo / "contracts" / ENV_LOCK, "python 3.12\n")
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


def test_doctor_reports_integrity(repo: Path) -> None:
    from tools import doctor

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
    """源码里所有可能写文件的调用。只读模式的 `.open()` 放过，裸 `open()` 一律算。"""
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
                modes = [a.value for a in node.args if isinstance(a, ast.Constant)]
                if any(m not in ("r", "rb") for m in modes):
                    bad.append(f"{node.lineno}: open{tuple(modes)}")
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
        "open('contracts/ENV_LOCK', 'a')\n",
        "p.unlink()\n",
    ],
)
def test_write_scan_catches_writes(src: str) -> None:
    """反例：上面那条扫描真能抓到写调用。"""
    assert _write_calls(src)
