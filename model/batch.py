"""numpy 批 → torch 张量。模型层的入口就在这里。

`panel_io` 刻意不 import torch：M1 的校验器和 M2 的评测器要能在没有 torch 的机器上跑，
那是它们全部价值所在（技术实现方案 reader 一节）。所以 `PanelBatch` 里是 numpy 数组，
转张量放在模型层的第一步，**形状和字段名一字不改**。

`pad_mask` 是为昇腾定形准备的（NPU 上变长批会反复触发重新编译）。补位行不参与 loss、
不参与指标，这一条在 `masked_mean` 和 `model/loop.py` 里各自落实一次。
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from panel_io.reader import PanelBatch


class TensorBatch(NamedTuple):
    """批的张量形式。字段名与 `PanelBatch` 一致，`user_id` 留在 CPU 上不转。"""

    user_id: np.ndarray  # (B,) str，只用来写预测文件
    numeric: torch.Tensor  # (B, P, Cn) float32
    enum: torch.Tensor  # (B, P, Ce) int64
    hist_value: torch.Tensor  # (B, P, Ch) float32
    hist_known: torch.Tensor  # (B, P, Ch) float32，0/1
    present: torch.Tensor  # (B, P, 1) float32
    static_num: torch.Tensor  # (B, Sn) float32
    static_enum: torch.Tensor  # (B, Se) int64
    label: torch.Tensor | None  # (B,) 或 (B, 1 + 辅助任务数)，主任务在首列
    pad_mask: torch.Tensor  # (B,) float32，1 = 真实用户

    @property
    def batch_size(self) -> int:
        return int(self.pad_mask.shape[0])

    @property
    def n_periods(self) -> int:
        return int(self.present.shape[1])


def to_tensors(batch: PanelBatch, *, device: torch.device | str = "cpu") -> TensorBatch:
    """把一个 `PanelBatch` 搬成张量。dtype 按批的契约钉死，不靠推断。"""
    dev = torch.device(device)

    def f32(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)

    def i64(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64)).to(dev)

    label = None
    if batch.label is not None:
        label = f32(batch.label)
    return TensorBatch(
        user_id=batch.user_id,
        numeric=f32(batch.numeric),
        enum=i64(batch.enum),
        hist_value=f32(batch.hist_value),
        hist_known=f32(batch.hist_known),
        present=f32(batch.present),
        static_num=f32(batch.static_num),
        static_enum=i64(batch.static_enum),
        label=label,
        pad_mask=f32(batch.pad_mask),
    )


def masked_mean(x: torch.Tensor, mask: torch.Tensor, *, dim: int, eps: float = 1e-6) -> torch.Tensor:
    """按掩码求均值。全 0 掩码时返回 0，不返回 nan。

    缺席期（`present = 0`）上数值列是 0、枚举列是保留编码，拿它们一起平均等于把"这一期
    没有记录"读成"这一期是 0"。所以池化一律按 `present` 加权。
    """
    weighted = (x * mask).sum(dim=dim)
    denom = mask.sum(dim=dim).clamp_min(eps)
    return weighted / denom
