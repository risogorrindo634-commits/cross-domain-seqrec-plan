"""在隔离目录中检验真实 pytest 的退出状态，覆盖收集期与运行期。"""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("source", "strict", "expected"),
    [
        ('pytest.importorskip("missing_bridge_package_for_test")', True, 1),
        ('def test_missing(): pytest.skip("03 §2：缺少可选依赖")', True, 1),
        ('def test_missing(): pytest.skip("03 §2：缺少可选依赖")', False, 0),
        ("def test_ok(): pass", True, 0),
    ],
)
def test_full_suite_exit_status(tmp_path, source, strict, expected):
    shutil.copyfile(Path(__file__).with_name("conftest.py"), tmp_path / "conftest.py")
    # 另保留一个实际执行的用例，防止空套件本来的非零状态造成误判。
    (tmp_path / "test_present.py").write_text("def test_present(): pass\n")
    (tmp_path / "test_optional.py").write_text("import pytest\n" + source + "\n")
    args = [sys.executable, "-m", "pytest", "-q", "-rs", "--confcutdir=."]
    if strict:
        args.append("--require-full-suite")
    run = subprocess.run(
        args,
        cwd=tmp_path,
        env=dict(os.environ, PYTEST_ADDOPTS="", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"),
        capture_output=True,
        text=True,
    )
    assert run.returncode == expected, run.stdout + run.stderr
    assert ("完整验收有 1 个" in run.stdout) == (expected == 1)
