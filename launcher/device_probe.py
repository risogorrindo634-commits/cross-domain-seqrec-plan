"""03§1.1、§2：在与正式任务相同的空沙箱内验证设备。由人发起的独立开发会话起草，待复核。"""

from pathlib import Path
import sys

from launcher.core import canonical
from panel_io import integrity


def _check(dev, slot):
    """只允许选定的计算节点。由运行时确认逻辑编号和真实的设备上下文。"""
    expected = set() if slot is None else {"davinci" + str(slot), "davinci_manager", "devmm_svm", "hisi_hdc"}
    names = {p.name for p in dev.iterdir() if p.name.startswith(("davinci", "devmm", "hisi_hdc"))}
    if names != expected or any(not (dev / name).is_char_device() for name in names):
        return 10, None
    import pyarrow.parquet  # noqa: F401 — 两类任务都要能在隔离环境里读列式文件
    import torch

    if slot is None:
        import lightgbm  # noqa: F401 — 在消耗树试验名额前确认动态依赖齐备
        if getattr(torch, "npu", None) is not None and torch.npu.is_available():
            return 11, None
        return 0, dict(slot=None, npu=None, cann=None)

    import torch_npu  # noqa: F401 — 显式注册，不能静默回退到 CPU
    if torch.npu.device_count() != 1 or not torch.npu.is_available():
        return 11, None
    torch.npu.set_device(0)
    if torch.npu.current_device() != 0:
        return 11, None
    # 只枚举卡无法发现部分驱动拒绝。分配极小的空张量，不读取面板或运行训练。
    torch.empty(1, device="npu:0")
    return 0, dict(slot=slot, npu=integrity._detect_npu(), cann=integrity._detect_cann())


def main():
    dev, slot, output = sys.argv[1:]
    status, report = _check(Path(dev), None if slot == "cpu" else int(slot))
    if status == 0:
        # 不向外转发子进程的环境、日志或任意路径。零退出码本身不能证明探针执行过。
        with Path(output).open("xb") as file:
            file.write(canonical(report))
    return status
