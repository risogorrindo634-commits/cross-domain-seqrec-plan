"""把一格原始取值变成一个列令牌（token）。三类周期列各一个嵌入器，加静态列一个。

这个文件是方案 要改的（一）的正面回答。原来的输入层是「700 列过一层线性投影到 d=128」，
而 04 §2.3 说新模型真正缺的那点信息**集中在少数几列单周数值靠近标签阈值的位置**——一层
把所有列混在一起的稠密投影正好把这种结构抹平。所以这里每一列有自己的参数，一列的取值
先变成自己的 `d_col` 维向量，之后才跨列混合。

数值列用分段线性编码（PLE，On Embeddings for Numerical Features in Tabular Deep
Learning，2022）：阈值附近的分辨率就是它专治的东西。分段点来自 `model/norm.py` 的
`QuantileBins`，按归一化后的分位数取。

`n_bins = 0` 不是「关掉」，是**段 1 要的对照**：此时一列的取值只过一个按列的 1→d_col
线性，等于「每列一个标量投影」，用来和分段线性比。
"""

from __future__ import annotations

import math

import torch
from torch import nn

from model.errors import ModelError


def _small(*shape: int, fan_in: int) -> torch.Tensor:
    """按 fan_in 定方差的初始化。按列建参数时 `nn.Linear` 的默认初始化用不上。"""
    std = 1.0 / math.sqrt(max(fan_in, 1))
    return torch.empty(*shape).normal_(0.0, std)


class PiecewiseLinearEmbedding(nn.Module):
    """数值列的分段线性嵌入。分段点按 train 人群的分位数取（`QuantileBins`）。

    `forward` 收到的 `x` 已经 log1p（这是 meta 里声明的 `transform`，适配器做的）并按位置
    归一化过。每一列先变成 `n_bins` 个斜坡：

        ramp_t = clamp((x − e_t) / (e_{t+1} − e_t), 0, 1)

    于是落在第 t 段里的值，前 t 段是 1、第 t 段是一个小数、后面是 0——这就是分段线性的
    那条折线，阈值附近的位置被保住了。最外两个分段点之外是饱和的（全 1 或全 0），所以
    离群值不会把参数拽歪。

    再按列乘自己的 `(n_bins, d_col)` 权重。**按列**是重点：700 列共用一个矩阵就又回到
    方案批评的那个结构了。

    `present = 0` 的格子不走嵌入，换成一个学出来的「缺席」向量：那里的数值列填的是 0，
    嵌入 0 会被读成「这一期真的是 0」，和 审视（三）要堵的是同一个洞。
    """

    def __init__(self, n_cols: int, n_bins: int, d_col: int) -> None:
        super().__init__()
        if n_cols < 0 or d_col <= 0:
            raise ModelError(f"n_cols/d_col 不合法：{n_cols}/{d_col}")
        self.n_cols = n_cols
        self.n_bins = n_bins
        self.d_col = d_col
        n_feat = n_bins if n_bins > 0 else 1  # 0 段就是「每列一个标量投影」的对照
        self.n_feat = n_feat
        self.weight = nn.Parameter(_small(max(n_cols, 1), n_feat, d_col, fan_in=n_feat))
        self.bias = nn.Parameter(torch.zeros(max(n_cols, 1), d_col))
        self.absent = nn.Parameter(torch.zeros(d_col))

    def features(self, x: torch.Tensor, edges: torch.Tensor | None) -> torch.Tensor:
        """(B, P, c) → (B, P, c, n_feat)。`n_bins = 0` 时就是取值本身。"""
        if self.n_bins <= 0:
            return x.unsqueeze(-1)
        if edges is None:
            raise ModelError("n_bins > 0 却没有分段点：先拟合 norm.bins（norm_stats 第二遍）")
        lo = edges[:, :-1].reshape(1, 1, -1, self.n_bins)
        hi = edges[:, 1:].reshape(1, 1, -1, self.n_bins)
        width = (hi - lo).clamp_min(1e-6)
        return ((x.unsqueeze(-1) - lo) / width).clamp(0.0, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        present: torch.Tensor,
        edges: torch.Tensor | None,
        cols: slice | None = None,
    ) -> torch.Tensor:
        """(B, P, c) → (B, P, c, d_col)。`cols` 是列轴上的分块，参数跟着切。"""
        if self.n_cols == 0:
            return x.new_zeros((*x.shape[:2], 0, self.d_col))
        sl = cols if cols is not None else slice(0, self.n_cols)
        weight = self.weight[sl]
        bias = self.bias[sl]
        feat = self.features(x, None if edges is None else edges[sl])
        out = torch.einsum("bpcf,cfd->bpcd", feat, weight) + bias.view(1, 1, -1, self.d_col)
        gate = present.unsqueeze(-1)  # (B, P, 1, 1)
        return gate * out + (1.0 - gate) * self.absent.view(1, 1, 1, -1)


class EnumEmbedding(nn.Module):
    """枚举列：一列一张表，保留编码 `n_values` 是「缺席 / 未知」那一行（01 §6）。

    表是一个大的 `nn.Parameter` 加按列的偏移，查表用 `index_select`——**不用
    `nn.Embedding` 的 `padding_idx`，也不用稀疏梯度**：方案 昇腾四件实事（二）把这两样
    列为会静默落回主机的疑点。
    """

    def __init__(self, n_values: tuple[int, ...], d_col: int) -> None:
        super().__init__()
        self.n_values = tuple(int(v) for v in n_values)
        self.d_col = d_col
        rows = [v + 1 for v in self.n_values]  # +1 是保留编码那一行
        offsets = [0]
        for r in rows:
            offsets.append(offsets[-1] + r)
        self.register_buffer("offsets", torch.tensor(offsets[:-1], dtype=torch.long))
        self.register_buffer("limits", torch.tensor(self.n_values, dtype=torch.long))
        self.total_rows = offsets[-1]
        self.table = nn.Parameter(_small(max(self.total_rows, 1), d_col, fan_in=d_col))

    @property
    def n_cols(self) -> int:
        return len(self.n_values)

    def forward(self, codes: torch.Tensor, cols: slice | None = None) -> torch.Tensor:
        """(B, P, c) int64 → (B, P, c, d_col)。"""
        if self.n_cols == 0:
            return self.table.new_zeros((*codes.shape[:2], 0, self.d_col))
        sl = cols if cols is not None else slice(0, self.n_cols)
        offsets = self.offsets[sl].view(1, 1, -1)
        limits = self.limits[sl].view(1, 1, -1)
        # 越界的编码夹到保留编码上。格式本身由 01 §10 的校验器挡，这里是热路径，不再查一遍。
        idx = codes.clamp(min=0).minimum(limits) + offsets
        flat = self.table.index_select(0, idx.reshape(-1))
        return flat.view(*idx.shape, self.d_col)


class HistLabelEmbedding(nn.Module):
    """历史标签列：两个通道（取值、是否已知），按列一个 2→d_col 的线性。

    `hist_known = 0` 是「标签未知」，01 §6 要求它和负例分开表示，04 §5.3 说把未知当负例
    是一类真实错误。所以这里**不能**只喂取值：两个通道一起进，模型自己学未知该怎么算。
    """

    def __init__(self, n_cols: int, d_col: int) -> None:
        super().__init__()
        self.n_cols = n_cols
        self.d_col = d_col
        self.weight = nn.Parameter(_small(max(n_cols, 1), 2, d_col, fan_in=2))
        self.bias = nn.Parameter(torch.zeros(max(n_cols, 1), d_col))

    def forward(
        self, value: torch.Tensor, known: torch.Tensor, cols: slice | None = None
    ) -> torch.Tensor:
        """(B, P, c) ×2 → (B, P, c, d_col)。"""
        if self.n_cols == 0:
            return value.new_zeros((*value.shape[:2], 0, self.d_col))
        sl = cols if cols is not None else slice(0, self.n_cols)
        feat = torch.stack([value * known, known], dim=-1)  # 未知时取值通道归零
        out = torch.einsum("bpcf,cfd->bpcd", feat, self.weight[sl])
        return out + self.bias[sl].view(1, 1, -1, self.d_col)


class StaticEncoder(nn.Module):
    """静态列（`s_*`）→ 一个 (B, d) 向量，从读出层进。

    不广播成 P 份列令牌：静态列不随周期变，广播等于白占 P 倍显存。01 §10 保证静态列的
    `available_at ≤ feature_end`，所以读它不越截止期。

    数值静态列先按 `norm.static` 的统计量归一化（和周期列同一条 `norm_stats` 登记），
    再进线性层：注册天数和消费金额差几个数量级，不归一化的话第一步就被大数吃掉。
    """

    def __init__(self, n_numeric: int, enum_n_values: tuple[int, ...], d_model: int) -> None:
        super().__init__()
        self.n_numeric = n_numeric
        self.enum = EnumEmbedding(enum_n_values, d_model)
        self.proj = nn.Linear(max(n_numeric, 1), d_model) if n_numeric > 0 else None

    @property
    def has_anything(self) -> bool:
        return self.n_numeric > 0 or self.enum.n_cols > 0

    def forward(self, static_num: torch.Tensor, static_enum: torch.Tensor) -> torch.Tensor:
        """(B, Sn) + (B, Se) → (B, d)。两边都空时返回 0。"""
        b = static_num.shape[0]
        out = None
        if self.proj is not None and self.n_numeric > 0:
            out = self.proj(static_num)
        if self.enum.n_cols > 0:
            codes = static_enum.unsqueeze(1)  # (B, 1, Se)，借用周期列那条路
            emb = self.enum(codes).squeeze(1).sum(dim=1)  # (B, d)
            out = emb if out is None else out + emb
        if out is None:
            return static_num.new_zeros((b, self.enum.d_col))
        return out


__all__ = [
    "EnumEmbedding",
    "HistLabelEmbedding",
    "PiecewiseLinearEmbedding",
    "StaticEncoder",
]
