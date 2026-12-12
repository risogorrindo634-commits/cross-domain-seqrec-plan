"""第二条轴：**跨列混合**，把 `(B, P, C, d_col)` 压到 `(B, P, d)`。

方案 要改的（一）的第二条轴，参照 iTransformer（2024）/ FT-Transformer（2021）的「每列
成词、在列轴上注意」。这里和那两篇有一处必须偏离，理由是算得过来：

> 真正的列×列自注意力在这张表上放不下。C = 700、B = 512、P = 26，一张注意力矩阵是
> 512 × 26 × 700 × 700 × 4 B ≈ 26 TB。

所以列轴上的注意力写成**池化型**的：每个头一个学出来的查询向量，沿列轴 softmax，把 C 个
列令牌聚成一个向量。代价是列与列之间不能互相看（没有 C × C 的交互），换来的是 O(C) 的
显存和下面这条更要紧的性质：

**它按列可加，所以可以分块。** softmax 的归一化用在线（流式）写法：维护一个跑动的最大值
和分母，一块一块地累加。这和一次性算完**是同一个函数**，差别只有浮点加法的顺序，所以
方案 风险 2 要的「不分块的对照」比的是速度和显存，不是两个不同的模型。

值向量取**恒等**（列令牌本身），投影放在池化之后。共享的线性投影和加权求和可交换：
`Σ_j w_j (W t_j) = W (Σ_j w_j t_j)`，两种写法数学上一样，而放在后面省掉一个
`(B, P, C, d_model)` 的中间量——那个量比列令牌本身还大 16 倍（d_model / d_col），是这一层
真正的显存大头。

除了注意力池化，还并了一条**按语义组的均值池化**。两个理由：方案 要改的（二）说按语义组
对齐是让跨域迁移在机制上成立的那个便宜改法，这里把组做成结构；而且注意力塌掉（所有权重
压到一列上）时，一条朴素的组均值是个下限，不至于整层失效。
"""

from __future__ import annotations

import math

import torch
from torch import nn

from model.columns import ColumnPlan
from model.embed import EnumEmbedding, StaticEncoder
from model.errors import ModelError

#: 在线 softmax 的初始最大值。exp(−1e30 − 有限数) 在 float32 下是 0，不会出 nan。
NEG_INF = -1.0e30


class DomainMixer(nn.Module):
    """两条输入路共有的部分：静态列编码器。

    静态列（`s_*`）是按域的——列的含义两个域不对齐（方案 要改的（二）），所以它必须落在
    `PARAM_GROUPS` 的 `projection` 组里，也就是参数名要以 `mix.` 开头。放在这个基类里，
    两条输入路（两条轴、一次投影对照）就都带着它，参数名也一样，换路不影响 `--init`。
    """

    def __init__(self, plan: ColumnPlan, d_model: int) -> None:
        super().__init__()
        self.static = StaticEncoder(plan.n_static_numeric, plan.static_enum_n_values, d_model)


class ColumnMixer(DomainMixer):
    """`(B, P, C, d_col)` → `(B, P, d_model)`。`PanelNet` 里的 `mix.*`（按域那一组）。

    两条池化并起来过一个线性：注意力池化 `n_heads × d_col` 维，语义组均值
    `n_groups × d_col` 维。

    头数取 `d_model // d_col`（至少 1）：这样注意力那一路的宽度正好和主体一样宽，不会在
    这里卡一个比主体更窄的瓶颈。它不是 recipe 字段——`n_heads` 那个字段是主体注意力的
    头数，两者没有理由绑在一起，而 AGENTS.md 说 M4 不该再动一次接口。
    """

    def __init__(self, plan: ColumnPlan, *, d_col: int, d_model: int) -> None:
        super().__init__(plan, d_model)
        self.plan = plan
        self.d_col = d_col
        self.d_model = d_model
        self.n_heads = max(d_model // d_col, 1)
        self.n_groups = plan.n_groups
        self.query = nn.Parameter(torch.empty(self.n_heads, d_col).normal_(0.0, 1.0 / math.sqrt(d_col)))
        width = self.n_heads * d_col + self.n_groups * d_col
        self.out = nn.Linear(width, d_model)
        self.register_buffer(
            "token_group_ids", torch.tensor(plan.token_group_ids or [0], dtype=torch.long)
        )
        counts = torch.zeros(max(self.n_groups, 1))
        for g in plan.token_group_ids:
            counts[g] += 1.0
        self.register_buffer("group_counts", counts.clamp_min(1.0))

    def scores(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, P, c, d_col) → (B, P, c, n_heads)，未归一化的注意力分数。"""
        return torch.einsum("bpcd,hd->bpch", tokens, self.query) / math.sqrt(self.d_col)

    def combine(self, attended: torch.Tensor, grouped: torch.Tensor) -> torch.Tensor:
        """(B, P, H, d_col) + (B, P, G, d_col) → (B, P, d_model)。"""
        b, p = attended.shape[:2]
        flat = torch.cat([attended.reshape(b, p, -1), grouped.reshape(b, p, -1)], dim=-1)
        return self.out(flat)


def chunk_partials(enc, mixer: ColumnMixer, batch, numeric_norm, edges, sl: slice):
    """一块列的全部贡献，**只跟这一块有关**：`(chunk_max, w_sum, att, grp)`。

    每一项都以这一块自己的最大值为基准，不碰跨块的跑动状态。这样写有两个好处：合并的
    算术集中在一处（下面的 `mix_columns`），而且这一块可以整个重算——重算要的输入必须
    跟别的块无关，否则 `torch.utils.checkpoint` 在反向里重建不出同一个值。

    形状：`chunk_max` `w_sum` 是 (B, P, H)，`att` 是 (B, P, H, d_col)，`grp` 是
    (B, P, G, d_col)。四个都与这一块有几列无关，所以 `(B, P, c, d_col)` 这张大的可以
    出了这个函数就扔。
    """
    tokens = enc.tokens(batch, numeric_norm, edges, sl)  # (B, P, c, d_col)
    logits = mixer.scores(tokens)  # (B, P, c, H)
    chunk_max = logits.amax(dim=2)  # (B, P, H)
    weight = torch.exp(logits - chunk_max.unsqueeze(2))
    att = torch.einsum("bpch,bpcd->bphd", weight, tokens)
    g = max(mixer.n_groups, 1)
    grp = tokens.new_zeros((*tokens.shape[:2], g, tokens.shape[3]))
    grp = grp.index_add(2, mixer.token_group_ids[sl], tokens)
    return chunk_max, weight.sum(dim=2), att, grp


def mix_columns(
    enc, mixer: ColumnMixer, batch, numeric_norm, edges, chunks, *, recompute: bool = False
) -> torch.Tensor:
    """按列分块地走完「列令牌 → 时间编码 → 跨列混合」，返回 `(B, P, d_model)`。

    整个 `(B, P, C, d_col)` 从头到尾不被整块物化：一次只有一块活着，混合的结果直接累加。
    这就是方案第 216 行要的那件事——分块点在列轴，而且 `PanelReader` 和编码器用的是同一份
    切法（`panel_io.reader.chunk_slices`）。

    合并用在线（流式）softmax：每一块按自己的最大值算好，再按两边最大值的差缩放后相加。
    这与一次性算完是同一个函数，差别只有浮点加法的顺序。

    `recompute = True` 时每一块包在 `torch.utils.checkpoint` 里：前向不留这一块的中间量，
    反向再算一遍。为什么需要这个开关，见 `PanelNet.memory_estimate` 的注释——分块本身只
    压住**前向**的峰值，反向要用的中间量每一块都还活着，所以训练时省下的远少于块数。
    块函数里没有 dropout、没有随机性，重算出来的是同一个值。
    """
    b, p = numeric_norm.shape[0], numeric_norm.shape[1]
    device, dtype = numeric_norm.device, numeric_norm.dtype
    h, g, d = mixer.n_heads, max(mixer.n_groups, 1), mixer.d_col

    run_max = torch.full((b, p, h), NEG_INF, device=device, dtype=dtype)
    denom = torch.zeros((b, p, h), device=device, dtype=dtype)
    attended = torch.zeros((b, p, h, d), device=device, dtype=dtype)
    grouped = torch.zeros((b, p, g, d), device=device, dtype=dtype)

    for sl in chunks:
        if sl.stop - sl.start <= 0:
            continue
        if recompute and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            chunk_max, w_sum, att, grp = checkpoint(
                chunk_partials,
                enc,
                mixer,
                batch,
                numeric_norm,
                edges,
                sl,
                use_reentrant=False,
            )
        else:
            chunk_max, w_sum, att, grp = chunk_partials(
                enc, mixer, batch, numeric_norm, edges, sl
            )
        new_max = torch.maximum(run_max, chunk_max)
        old_scale = torch.exp(run_max - new_max)
        new_scale = torch.exp(chunk_max - new_max)
        denom = denom * old_scale + w_sum * new_scale
        attended = attended * old_scale.unsqueeze(-1) + att * new_scale.unsqueeze(-1)
        grouped = grouped + grp
        run_max = new_max

    attended = attended / denom.clamp_min(1e-30).unsqueeze(-1)
    grouped = grouped / mixer.group_counts.view(1, 1, -1, 1)
    return mixer.combine(attended, grouped)


class SingleProjection(DomainMixer):
    """段 1 的对照：**一次投影**，也就是方案原来的输入层。

    数值列 + `present` + 历史标签（取值、是否已知）拼成一个向量，一层线性压到 d。方案
    要改的（一）批评的就是这个结构：700 列在第一层被混在一起，04 §2.3 指的「某一列、
    某一周、某个值附近」的结构被抹平。它留在这里是因为段 1 的终止条件要和它比
    （「相对段 0 不到 +0.002 就停下重想输入层」），没有对照就没有那个数。

    枚举列仍然查表后求和：整数编码进不了线性层，这一点两条路都一样，不是对照的差异来源。
    """

    def __init__(self, plan: ColumnPlan, *, d_model: int) -> None:
        super().__init__(plan, d_model)
        self.plan = plan
        self.d_model = d_model
        width = plan.n_numeric + 1 + 2 * plan.n_hist
        if width <= 0:
            raise ModelError("一次投影的对照需要至少一列输入")
        self.proj = nn.Linear(width, d_model)
        self.enums = EnumEmbedding(plan.enum_n_values, d_model)

    def forward(self, batch, numeric_norm: torch.Tensor) -> torch.Tensor:
        """(B, P, …) → (B, P, d_model)。"""
        parts = [numeric_norm * batch.present, batch.present]
        if self.plan.n_hist > 0:
            parts.extend([batch.hist_value * batch.hist_known, batch.hist_known])
        out = self.proj(torch.cat(parts, dim=-1))
        if self.plan.n_enum > 0:
            out = out + self.enums(batch.enum).sum(dim=2)
        return out


__all__ = [
    "NEG_INF",
    "ColumnMixer",
    "DomainMixer",
    "SingleProjection",
    "chunk_partials",
    "mix_columns",
]
