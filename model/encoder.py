"""第一条轴：**每列自己的时间编码**，输出 `(B, P, C, d_col)`，列轴可分块。

方案 要改的（一）的两条轴里的第一条。做法照 PatchTST（2023）：列与列之间独立编码、
参数共享，沿 P 跑一个很小的深度可分离一维卷积（kernel 3，2 层）。参数共享的理由是宽表：
700 列各一套编码器要 700 倍参数，而「同一列在 P 个周期上怎么演化」这件事在列之间是同一类
规律。列与列的区别交给列 id 嵌入和语义组嵌入。

**卷积沿 P 双向，不做因果掩码。** 窗口内的每一个周期都在 `feature_end` 之前（01 §9），
所以沿 P 往后看不越任何截止期。真正的截止期在读取那一层，由 `UsageLedger` 守。

**列轴分块在这里。** 方案（第 101、216 行）要求 `PanelReader` 和 `ColumnTemporalEncoder`
都接一个 `column_chunks`，从 M4 就有。分块省的不是输出，而是编码器内部那几份
`(B, P, c, d_col)` 中间量：两层、每层一个深度卷积加一个逐点卷积再加激活，反向要留住的
副本不止一份。配上 `model/mixer.py` 里按列加性的混合，整个 `(B, P, C, d_col)` 从头到尾
不会被整块物化，峰值从 C 降到 C / chunks。

算子都挑过（方案 昇腾四件实事（二））：`conv1d`、`matmul`、`index_select`、`softmax`、
逐元素运算。没有融合注意力、没有 `padding_idx`、没有稀疏梯度、没有布尔高级索引。
"""

from __future__ import annotations

import torch
from torch import nn

from model.columns import ColumnPlan
from model.embed import EnumEmbedding, HistLabelEmbedding, PiecewiseLinearEmbedding
from model.errors import ModelError
from panel_io.reader import chunk_slices


def peak_token_bytes(
    batch_size: int, n_periods: int, n_tokens: int, d_col: int, column_chunks: int = 1, *, bytes_per: int = 4
) -> int:
    """一块列令牌中间量占多少字节。M4 第三条验收（700 列显存在卡内）要的那个数。

    这是**一个**张量的大小，不是峰值：编码器两层里每层都要留住自己的输出给反向，
    分段线性的斜坡也要留，所以实测峰值是这个数的若干倍。方案第 101 行给的 2.4 GB 就是
    按「若干份」算的——单张 (512, 26, 700, 8) float32 是 0.28 GiB，乘上反向要留的那几份
    才到 GB 量级。分块把这个数整体除以 chunks，所以它是估算显存时唯一要盯的量。
    """
    if min(batch_size, n_periods, d_col) <= 0 or n_tokens <= 0:
        return 0
    chunks = max(int(column_chunks), 1)
    per_chunk = (n_tokens + chunks - 1) // chunks
    return int(batch_size) * int(n_periods) * int(per_chunk) * int(d_col) * int(bytes_per)


class ColumnTemporalEncoder(nn.Module):
    """每列自己的时间编码，输入输出都是 `(B, P, c, d_col)`。列之间参数共享。

    每层是：LayerNorm → 深度可分离卷积（depthwise kernel 3 + pointwise 1×1）→ GELU →
    残差。前置 LayerNorm 而不是后置，是因为两层很浅、前置更好训，也省一个标度的自由度。
    """

    def __init__(self, d_col: int = 8, kernel: int = 3, n_layers: int = 2) -> None:
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ModelError(f"kernel 要是正奇数（卷积两边对称补零），得到 {kernel}")
        if n_layers < 0:
            raise ModelError(f"n_layers 不能是负数，得到 {n_layers}")
        self.d_col = d_col
        self.kernel = kernel
        self.n_layers = n_layers
        self.norms = nn.ModuleList(nn.LayerNorm(d_col) for _ in range(n_layers))
        self.depthwise = nn.ModuleList(
            nn.Conv1d(d_col, d_col, kernel, padding=kernel // 2, groups=d_col)
            for _ in range(n_layers)
        )
        self.pointwise = nn.ModuleList(nn.Conv1d(d_col, d_col, 1) for _ in range(n_layers))
        self.act = nn.GELU()

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, P, c, d_col) → (B, P, c, d_col)。"""
        if self.n_layers == 0 or tokens.shape[2] == 0:
            return tokens
        b, p, c, d = tokens.shape
        h = tokens
        for norm, dw, pw in zip(self.norms, self.depthwise, self.pointwise):
            x = norm(h)
            # (B, P, c, d) → (B·c, d, P)：卷积沿 P，列只是批里的一行
            x = x.permute(0, 2, 3, 1).reshape(b * c, d, p)
            x = pw(dw(x))
            x = x.reshape(b, c, d, p).permute(0, 3, 1, 2)
            # 昇腾 GELU 要求输入连续，转置后显式整理内存。
            h = h + self.act(x.contiguous())
        return h


class ColumnTokenEncoder(nn.Module):
    """把一批原始列变成列令牌，再过时间编码。`PanelNet` 里的 `enc.*`（按域那一组）。

    列轴的顺序钉死为：数值列 → 枚举列 → 历史标签列（见 `ColumnPlan`）。换了顺序权重就
    对不上，所以它是输入契约的一部分。

    列 id 嵌入和语义组嵌入都在这里加（方案 要改的（一）第 1 条）。语义组嵌入是方案
    要改的（二）里「按语义组对齐」那条便宜的改法的接口：组表来自 meta 的 `group` 字段，
    跨域共享的是**组**而不是列。
    """

    def __init__(self, plan: ColumnPlan, *, d_col: int, kernel: int, n_layers: int, n_bins: int) -> None:
        super().__init__()
        self.plan = plan
        self.d_col = d_col
        self.ple = PiecewiseLinearEmbedding(plan.n_numeric, n_bins, d_col)
        self.enums = EnumEmbedding(plan.enum_n_values, d_col)
        self.hist = HistLabelEmbedding(plan.n_hist, d_col)
        self.col_embedding = nn.Parameter(torch.zeros(max(plan.n_tokens, 1), d_col))
        self.group_embedding = nn.Parameter(torch.zeros(max(plan.n_groups, 1), d_col))
        self.register_buffer(
            "token_group_ids", torch.tensor(plan.token_group_ids or [0], dtype=torch.long)
        )
        self.temporal = ColumnTemporalEncoder(d_col=d_col, kernel=kernel, n_layers=n_layers)

    # --------------------------------------------------------------- 列轴分块

    def chunks(self, column_chunks: int) -> list[slice]:
        """列轴的分块。用的是 `panel_io.reader.chunk_slices`，和读取器同一条规则。

        同一个函数、各自的轴：读取器切的是数值列，这里切的是「数值 + 枚举 + 历史标签」
        三类拼起来的列令牌轴。两层各写一遍切法，迟早会切出两种，于是消融结果不可比
        （`PanelReader.column_chunk_slices` 的注释说的就是这件事）。
        """
        return chunk_slices(self.plan.n_tokens, column_chunks)

    def _kind_slice(self, sl: slice, start: int, count: int) -> slice | None:
        """列令牌轴上的一段，落在某一类列里的那一截（相对该类的下标）。"""
        lo = max(sl.start, start)
        hi = min(sl.stop, start + count)
        if hi <= lo:
            return None
        return slice(lo - start, hi - start)

    # ------------------------------------------------------------------ 前向

    def tokens(self, batch, numeric_norm: torch.Tensor, edges: torch.Tensor | None, sl: slice) -> torch.Tensor:
        """列轴上 `sl` 这一段的列令牌，`(B, P, c, d_col)`，已过时间编码。"""
        plan = self.plan
        parts: list[torch.Tensor] = []
        n_num, n_enum, n_hist = plan.n_numeric, plan.n_enum, plan.n_hist

        part = self._kind_slice(sl, 0, n_num)
        if part is not None:
            parts.append(self.ple(numeric_norm[:, :, part], batch.present, edges, part))
        part = self._kind_slice(sl, n_num, n_enum)
        if part is not None:
            parts.append(self.enums(batch.enum[:, :, part], part))
        part = self._kind_slice(sl, n_num + n_enum, n_hist)
        if part is not None:
            parts.append(
                self.hist(batch.hist_value[:, :, part], batch.hist_known[:, :, part], part)
            )

        if not parts:
            return numeric_norm.new_zeros((numeric_norm.shape[0], numeric_norm.shape[1], 0, self.d_col))
        tokens = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
        ids = self.token_group_ids[sl]
        tokens = tokens + self.col_embedding[sl].view(1, 1, -1, self.d_col)
        tokens = tokens + self.group_embedding.index_select(0, ids).view(1, 1, -1, self.d_col)
        return self.temporal(tokens)


__all__ = ["ColumnTemporalEncoder", "ColumnTokenEncoder", "peak_token_bytes"]
