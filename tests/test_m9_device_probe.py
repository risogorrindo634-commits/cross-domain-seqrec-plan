"""03§1.1、§2：空沙箱内的物理与逻辑卡映射，测试不加载真实驱动。"""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from launcher import device_probe


@pytest.mark.parametrize("fault", [
    "正常", "无卡", "多卡", "逻辑号错误", "不可用", "多挂载", "缺管理节点", "错误槽位", "普通文件",
    "树", "树可用卡", "树多挂载",
])
def test_device_binding(tmp_path, monkeypatch, fault):
    cpu = fault.startswith("树")
    dev = tmp_path / "dev"
    dev.mkdir()
    nodes = [] if cpu else ["davinci7", "davinci_manager", "devmm_svm", "hisi_hdc"]
    if fault == "缺管理节点":
        nodes.remove("hisi_hdc")
    if fault == "错误槽位":
        nodes[0] = "davinci3"
    if fault in ("多挂载", "树多挂载"):
        nodes.append("davinci1")
    for name in nodes:
        (dev / name).touch()
    monkeypatch.setattr(Path, "is_char_device", lambda path: fault != "普通文件")
    calls = []
    runtime = SimpleNamespace(device_count=lambda: {"无卡": 0, "多卡": 2}.get(fault, 1),
                              is_available=lambda: fault not in ("不可用", "树"),
                              set_device=calls.append, current_device=lambda: int(fault == "逻辑号错误"))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=runtime, empty=lambda n, device: calls.append(device)))
    monkeypatch.setitem(sys.modules, "lightgbm", SimpleNamespace())
    monkeypatch.setattr(device_probe.integrity, "_detect_npu", lambda: "设备")
    monkeypatch.setattr(device_probe.integrity, "_detect_cann", lambda: "8.5.2")
    report = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["probe", str(dev), "cpu" if cpu else "7", str(report)])
    status = device_probe.main()
    if fault in ("正常", "树"):
        assert status == 0 and calls == ([] if cpu else [0, "npu:0"])
        assert report.read_bytes() == device_probe.canonical(dict(
            slot=None if cpu else 7, npu=None if cpu else "设备", cann=None if cpu else "8.5.2"))
    else:
        assert status in (10, 11) and not report.exists() and "npu:0" not in calls
