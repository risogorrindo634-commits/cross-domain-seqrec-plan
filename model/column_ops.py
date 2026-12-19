"""列轴的等价计算路径。保留原权重格式、列分块与训练目标（03 §3）。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _use_matrix(x: torch.Tensor) -> bool:
    """昇腾上同一输入也可能遇到重复索引累加和卷积权重梯度的归约顺序漂移。"""
    return x.device.type == "npu"


def _membership(ids: torch.Tensor, groups: int, dtype: torch.dtype) -> torch.Tensor:
    # 只展开当前分块的列和语义组，既不按用户复制，也不生成逐样本的列间注意力。
    index = torch.arange(groups, device=ids.device, dtype=ids.dtype)
    return (ids[:, None] == index[None, :]).to(dtype)


def group_lookup(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """每列取所属组的向量。反向时相同组的多列共享一次矩阵归约。"""
    if not _use_matrix(table):
        return table.index_select(0, ids)
    return _membership(ids, table.shape[0], table.dtype) @ table


def group_sum(tokens: torch.Tensor, ids: torch.Tensor, groups: int) -> torch.Tensor:
    """按组求和，保留空组。分母仍由跨块合并后的总列数决定。"""
    b, p, c, d = tokens.shape
    if not _use_matrix(tokens):
        return tokens.new_zeros((b, p, groups, d)).index_add(2, ids, tokens)
    columns = tokens.permute(2, 0, 1, 3).reshape(c, b * p * d)
    sums = _membership(ids, groups, tokens.dtype).T @ columns
    return sums.reshape(groups, b, p, d).permute(1, 2, 0, 3)


def temporal_conv(x: torch.Tensor, depthwise: nn.Conv1d, pointwise: nn.Conv1d,
                  *, causal: bool = False) -> torch.Tensor:
    """沿周期做步长 1 的卷积。逐期状态只在左侧补零，不能复用对称补零的快速路径。"""
    b, p, c, d = x.shape
    if not causal and not _use_matrix(x):
        flat = x.permute(0, 2, 3, 1).reshape(b * c, d, p)
        out = pointwise(depthwise(flat))
        return out.reshape(b, c, d, p).permute(0, 3, 1, 2).contiguous()

    # 03 §3：复用同一套深度卷积、逐点卷积参数。按核的位置逐项加，核的左右方向
    # 与 Conv1d 一致。避免先堆成 (B, P, c, d_col, kernel) 再做乘法（03 §4.1）。
    width = depthwise.kernel_size[0]
    half = width // 2
    left, right = (width - 1, 0) if causal else (half, half)
    padded = F.pad(x, (0, 0, 0, 0, left, right)) if half else x
    values = depthwise.bias
    for i in range(width):
        values = values + padded[:, i:i + p] * depthwise.weight[:, 0, i]
    return F.linear(values, pointwise.weight[:, :, 0], pointwise.bias)
