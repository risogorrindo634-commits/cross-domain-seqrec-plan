"""环境自检（M0，契约 03 §1、§2、§5，05 §3）。

doctor 的每一项都要能在"该报"的时候真的报出来。所以这组测试大多造一个假的仓库根，
往里塞一个明知违规的文件，再断言对应那一项变成 fail。只盯真仓库跑一遍是不够的——
真仓库是干净的，一个坏掉的检查器在上面也全绿。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools import doctor, env_policy
from tools.env_policy import (
    ALLOWED_IMPORTS,
    BUSINESS_PACKAGES,
    DEPENDENCIES,
    READONLY_DIRS,
    WRITABLE_DIRS,
)


def _fake_repo(tmp_path: Path, module_src: str, *, pkg: str = "panel_io") -> Path:
    """一个只有 contracts/ 和一个业务模块的假仓库根。"""
    (tmp_path / "contracts").mkdir(parents=True)
    (tmp_path / "contracts" / "01_data_contract.md").write_text("占位", encoding="utf-8")
    d = tmp_path / pkg
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("", encoding="utf-8")
    (d / "offender.py").write_text(module_src, encoding="utf-8")
    return tmp_path


# --------------------------------------------------------------------------- #
# 真仓库上的整体结果
# --------------------------------------------------------------------------- #


def test_real_repo_has_no_failures() -> None:
    checks = doctor.run_checks()
    failed = [c.name for c in checks if c.status == "fail"]
    assert failed == []
    assert all(c.ok for c in checks)


def test_warnings_are_not_failures_unless_strict() -> None:
    """开发机上 contracts/ 可写、按需依赖没装，这两条是警告，不该让自检退出非零。"""
    lenient = doctor.run_checks()
    warned = [c for c in lenient if c.status == "warn"]
    assert warned, "开发机上至少有『只读挂载』这一条警告，否则这个测试什么也没验到"
    assert all(c.ok for c in lenient)

    strict = doctor.run_checks(strict=True)
    assert [c.name for c in strict if c.status == "fail"] == [c.name for c in warned]
    assert not all(c.ok for c in strict)


def test_every_check_is_covered_by_run_checks() -> None:
    names = {c.name for c in doctor.run_checks()}
    assert names >= {
        "python 版本",
        "依赖白名单（03 §2）",
        "只 import 白名单内的依赖",
        "只读挂载",
        "没有代码写只读目录",
        "可写白名单",
        "不写死路径、不读环境变量（03 §1）",
    }


# --------------------------------------------------------------------------- #
# import 白名单（03 §2、§5）
# --------------------------------------------------------------------------- #


def test_a_third_party_import_outside_the_allowlist_fails(tmp_path: Path) -> None:
    root = _fake_repo(tmp_path, "import pytest\n")
    check = doctor.check_imports(root)
    assert check.status == "fail"
    assert any("import pytest" in item for item in check.items)


def test_an_uninstalled_third_party_import_still_fails(tmp_path: Path) -> None:
    """装不上的名字不当标准库放过——不然它只会在换机器之后才炸。"""
    root = _fake_repo(tmp_path, "import requests\n")
    check = doctor.check_imports(root)
    assert check.status == "fail"
    assert any("requests" in item for item in check.items)


def test_whitelisted_and_stdlib_and_own_imports_pass(tmp_path: Path) -> None:
    root = _fake_repo(
        tmp_path,
        "import json\nimport numpy as np\nimport pandas as pd\nfrom panel_io import meta\n",
    )
    assert doctor.check_imports(root).status == "pass"
    assert "numpy" in ALLOWED_IMPORTS and "pandas" in ALLOWED_IMPORTS


def test_from_imports_are_seen_too(tmp_path: Path) -> None:
    root = _fake_repo(tmp_path, "from pluggy import HookimplMarker\n")
    check = doctor.check_imports(root)
    assert check.status == "fail"
    assert any("pluggy" in item for item in check.items)


# --------------------------------------------------------------------------- #
# 只读目录（05 §3）
# --------------------------------------------------------------------------- #


def test_missing_contracts_dir_is_a_failure(tmp_path: Path) -> None:
    assert doctor.check_readonly_mount(tmp_path).status == "fail"


def test_writable_contracts_is_a_warning_not_a_failure(tmp_path: Path) -> None:
    (tmp_path / "contracts").mkdir()
    check = doctor.check_readonly_mount(tmp_path)
    assert check.status == "warn"
    assert "只读挂载" in check.items[0]
    assert READONLY_DIRS == ("contracts",)


def test_code_touching_a_readonly_path_is_reported(tmp_path: Path) -> None:
    root = _fake_repo(tmp_path, 'PATH = "contracts/01_data_contract.md"\n')
    check = doctor.check_no_writes_to_readonly(root)
    assert check.status == "warn"
    assert any("01_data_contract" in item for item in check.items)


def test_docstrings_mentioning_contracts_are_not_flagged(tmp_path: Path) -> None:
    """文档字符串里到处都写着契约节号，扫它只会得到噪声。"""
    root = _fake_repo(tmp_path, '"""见 contracts/01_data_contract.md 的 §9。"""\n\nX = 1\n')
    assert doctor.check_no_writes_to_readonly(root).status == "pass"


def test_tools_is_not_scanned_for_readonly_mentions() -> None:
    """策略本身要写出这些目录的名字，扫 tools/ 得到的全是假阳性。"""
    assert "tools" not in BUSINESS_PACKAGES
    assert doctor.check_no_writes_to_readonly(doctor.repo_root()).status == "pass"


# --------------------------------------------------------------------------- #
# 可写白名单与硬编码路径（03 §1）
# --------------------------------------------------------------------------- #


def test_writable_allowlist_creates_the_directories(tmp_path: Path) -> None:
    check = doctor.check_writable_allowlist(tmp_path)
    assert check.status == "pass"
    for name in WRITABLE_DIRS:
        assert (tmp_path / name).is_dir()
    assert not list((tmp_path / WRITABLE_DIRS[0]).iterdir()), "探测文件要删干净"


def test_absolute_paths_are_reported(tmp_path: Path) -> None:
    root = _fake_repo(tmp_path, 'PANEL = "/data/panel/yambda"\n')
    check = doctor.check_no_hardcoded_paths(root)
    assert check.status == "fail"
    assert any("/data/panel/yambda" in item for item in check.items)


def test_windows_drive_letters_are_reported(tmp_path: Path) -> None:
    root = _fake_repo(tmp_path, 'PANEL = "D:\\\\panel"\n')
    assert doctor.check_no_hardcoded_paths(root).status == "fail"


def test_reading_the_environment_is_reported(tmp_path: Path) -> None:
    root = _fake_repo(tmp_path, "import os\n\nPANEL = os.environ['PANEL_DIR']\n")
    check = doctor.check_no_hardcoded_paths(root)
    assert check.status == "fail"
    assert any("os.environ" in item for item in check.items)

    root2 = _fake_repo(tmp_path / "second", "import os\n\nPANEL = os.getenv('PANEL_DIR')\n")
    assert doctor.check_no_hardcoded_paths(root2).status == "fail"


def test_relative_paths_are_fine(tmp_path: Path) -> None:
    root = _fake_repo(tmp_path, 'OUT = "out/runs"\nSUFFIX = ".parquet"\n')
    assert doctor.check_no_hardcoded_paths(root).status == "pass"


# --------------------------------------------------------------------------- #
# 依赖与昇腾
# --------------------------------------------------------------------------- #


def test_required_dependencies_are_present_here() -> None:
    check = doctor.check_dependencies()
    assert check.status in ("pass", "warn")  # fail 只在 numpy/pandas 缺了才出现
    required = [d.import_name for d in DEPENDENCIES if d.required]
    assert required == ["numpy", "pandas"]


def test_every_dependency_is_on_the_import_allowlist() -> None:
    assert {d.import_name for d in DEPENDENCIES} == set(ALLOWED_IMPORTS)


def test_npu_section_skips_without_torch_npu() -> None:
    checks = doctor.check_npu()
    assert len(checks) == 1
    assert checks[0].status == "skip"
    assert all(c.ok for c in checks)


def test_the_op_probe_list_is_not_empty() -> None:
    """风险 3 的那张算子表本身就是产出之一，空表等于没查。"""
    assert len(doctor.NPU_OPS_TO_PROBE) >= 3
    for op, why in doctor.NPU_OPS_TO_PROBE:
        assert op and why


# --------------------------------------------------------------------------- #
# 命令行
# --------------------------------------------------------------------------- #


def test_cli_json_output_is_machine_readable() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "tools.doctor", "--json"],
        cwd=doctor.repo_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(proc.stdout)
    names = [c["name"] for c in doc["checks"]]
    assert "python 版本" in names


def test_cli_strict_exits_non_zero_while_warnings_stand() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "tools.doctor", "--strict"],
        cwd=doctor.repo_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


# --------------------------------------------------------------------------- #
# 仓库根上的两个入口也要扫（M3）
# --------------------------------------------------------------------------- #


def test_entry_modules_are_scanned_for_imports(tmp_path: Path) -> None:
    """`train.py` / `predict.py` 在仓库根上，不属于任何包，但它们是业务代码。

    03 §1 对读写范围的要求恰恰最该查入口。早一版的扫描只看包目录，于是入口里写什么
    都没人管。
    """
    root = _fake_repo(tmp_path, "import pandas\n")
    (root / "train.py").write_text("import requests\n", encoding="utf-8")
    check = doctor.check_imports(root)
    assert check.status == "fail"
    assert any("train.py" in item and "requests" in item for item in check.items)


def test_entry_modules_are_scanned_for_hardcoded_paths(tmp_path: Path) -> None:
    root = _fake_repo(tmp_path, "X = 1\n")
    (root / "predict.py").write_text('PANEL = "/mnt/data/panel"\n', encoding="utf-8")
    check = doctor.check_no_hardcoded_paths(root)
    assert check.status == "fail"
    assert any("predict.py" in item for item in check.items)


def test_clean_entry_modules_pass(tmp_path: Path) -> None:
    root = _fake_repo(tmp_path, "X = 1\n")
    (root / "train.py").write_text("import argparse\nfrom pathlib import Path\n", encoding="utf-8")
    (root / "predict.py").write_text("import json\n", encoding="utf-8")
    assert doctor.check_imports(root).status == "pass"
    assert doctor.check_no_hardcoded_paths(root).status == "pass"


def test_the_two_entries_exist_in_the_real_repo() -> None:
    """03 §1：新仓对外只提供两个入口。扫描列表和仓库里的文件要对上。"""
    root = doctor.repo_root()
    for name in env_policy.ENTRY_MODULES:
        assert (root / name).is_file(), f"03 §1 要求的入口 {name} 不在仓库里"
