"""PWM 首阶段，单个主标签监督的周期 × 字段组模型（01 §6、§9、§10，04 §2）。

字段到组的映射只依赖不透明列标识及声明的元数据。按组累加发生在列分块内，
组间交互发生在完整组均值上。因果版的状态仅使用已揭晓信息，双向版仅作窗口末监督对照。
没有预训练入口、树信号、用户标识嵌入或数据集专用分支。
"""
from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from model.batch import TensorBatch
from model.column_ops import group_lookup, group_sum
from model.columns import ColumnPlan
from model.config import ModelConfig, recipe_sha256
from model.encoder import ColumnTokenEncoder
from model.errors import ModelError
from model.mixer import DomainMixer
from model.norm import MIN_BIN_WIDTH


# 04 §4：按训练标准差的倍数分段。沿用现有直方图的 ±8 范围，靠近中心时分得更细。
_GRID = (-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0)
# 只吸收单精度下两个边界相减的误差。最小宽度由训练端的分位数拟合决定。
_TIGHT = MIN_BIN_WIDTH + 2e-6


def _select(values, indices):
    return tuple(values[i] for i in indices)


def _layout(plan: ColumnPlan):
    """按列标识而非到达顺序建参数。静态支路维持原接口和整张面板的指纹核对。"""
    if (not plan.n_tokens or len(set(plan.token_names)) != plan.n_tokens
            or len(set(plan.groups)) != plan.n_groups):
        raise ModelError("01 §5、§6：PWM 需要非空周期列轴、唯一字段标识和唯一的组名")
    if (len(plan.hist_reveal_lags) != plan.n_hist
            or any(type(i) is not int or i < 0 for i in plan.hist_reveal_lags)):
        raise ModelError("01 §10：每个历史标签都须声明非负的揭晓时延")
    names = tuple(sorted(plan.groups))
    remap = tuple(names.index(g) for g in plan.groups)
    changes = {"groups": names}
    orders = {}
    for kind in ("numeric", "enum", "hist"):
        keys = getattr(plan, kind)
        order = tuple(sorted(range(len(keys)), key=keys.__getitem__))
        orders[kind] = order
        changes[kind] = _select(keys, order)
        ids = kind + "_group_ids"
        changes[ids] = _select(remap, _select(getattr(plan, ids), order))
    changes["enum_n_values"] = _select(plan.enum_n_values, orders["enum"])
    changes["hist_reveal_lags"] = _select(plan.hist_reveal_lags, orders["hist"])
    return replace(plan, **changes), orders


def _group_ids(plan: ColumnPlan, mode: str) -> tuple[int, ...]:
    # 语义嵌入在三条臂都保留。只切换聚合方式，且不为元数据里未使用的组造空令牌。
    active = sorted(set(plan.token_group_ids))
    if mode == "single":
        return (0,) * plan.n_tokens
    if mode == "semantic":
        return tuple(active.index(i) for i in plan.token_group_ids)
    # 03 §3：同样组数、最多相差一列。用标识的稳定摘要打散相邻列，不猜测名称含义。
    count = len(active) if len(active) > 1 else min(4, plan.n_tokens)
    keys = sorted(plan.token_names, key=lambda key: recipe_sha256({"pwm_field": key}))
    mapping = {key: i % count for i, key in enumerate(keys)}
    return tuple(mapping[key] for key in plan.token_names)


class _WindowEmbedding(nn.Module):
    """01 §6、§9：相邻两个不重叠窗口，每个数值列独立映射到原令牌空间。"""

    def __init__(self, plan: ColumnPlan, cfg: ModelConfig):
        super().__init__()
        self.mode = cfg.pwm_window
        self.span = cfg.pwm_span
        if plan.n_numeric < 1 or plan.n_periods <= self.span:
            raise ModelError("01 §6、04 §4：分窗对照需要数值列，且至少能看到上一个窗口的一期")
        lag = torch.arange(plan.n_periods)
        age = lag[:, None] - lag[None, :]
        self.register_buffer("recent", ((age >= 0) & (age < self.span)).float(), persistent=False)
        # 零初始化使新增路径首次前向等于父项，也不额外消耗父项的初始化随机数。
        # 矩阵按 _layout 后的列序索引。三个模式的每列容量、可见截止和缺席处理相同。
        self.weight = nn.Parameter(torch.zeros(plan.n_numeric, 4, cfg.d_col))

    def features(self, values, present):
        """输入是按训练期位置标准化的数值。变化量描述标准化值，不能解释成原始播放降幅。"""
        # 01 §9：每一行只读截至当期的 span 个位置。前窗取完整结果向后移，不循环回绕。
        # 观察数是独立输入。全缺席与真实全零即使均值相同，也具有不同覆盖率。
        visible = present > 0
        data = torch.where(visible, values.clamp(-8.0, 8.0), 0.0)
        sums = self.recent @ torch.cat((data, visible.to(data.dtype)), dim=-1)
        counts = sums[..., -1:]
        mean = sums[..., :-1] / counts.clamp_min(1.0)
        coverage = (counts / self.span).expand_as(mean)

        def previous(x):
            return torch.cat((torch.zeros_like(x[:, :self.span]), x[:, :-self.span]), dim=1)

        older, past = previous(mean), previous(coverage)
        signal = older
        if self.mode != "level":
            change = mean - older
            if self.mode == "relative":
                change = change / (1.0 + mean.abs() + older.abs())
            # 缺一侧就不能算变动。三臂都保留相同的可见水平，不把失访解释成下降。
            signal = torch.where((coverage > 0) & (past > 0), change, older)
        return torch.stack((mean, signal, coverage, past), dim=-1)

    def forward(self, normalized, present, sl):
        features = self.features(normalized[..., sl], present)
        return torch.einsum("bpcf,cfd->bpcd", features, self.weight[sl])


class PwmMixer(DomainMixer):
    """保留到同期注意力之前的组令牌，形状为 (B, P, G, D)。"""

    def __init__(self, plan: ColumnPlan, cfg: ModelConfig):
        super().__init__(plan, cfg.d_model)
        self.plan, orders = _layout(plan)
        self.cfg = cfg
        for kind, order in orders.items():
            idx = None if order == tuple(range(len(order))) else torch.tensor(order, dtype=torch.long)
            self.register_buffer(kind + "_order", idx, persistent=False)
        self.assignments = _group_ids(self.plan, cfg.pwm_grouping)
        self.groups = max(self.assignments) + 1
        kinds = [0] * plan.n_numeric + [1] * plan.n_enum + [2] * plan.n_hist
        self.register_buffer("kinds", torch.tensor(kinds), persistent=False)
        self.register_buffer("ids", torch.tensor(self.assignments), persistent=False)
        # 组大小在建模时就已知，无须设备侧直方图或动态输出尺寸。
        sizes = [0.0] * self.groups
        for group in self.assignments:
            sizes[group] += 1.0
        counts = torch.tensor(sizes, dtype=torch.float32)
        self.register_buffer("counts", counts.view(1, 1, -1, 1), persistent=False)
        # 01 §10：在第 t 期送入原第 t - lag 期的标签。越界位置视为未知，不回填到发生期。
        lags = torch.tensor(self.plan.hist_reveal_lags, dtype=torch.long)
        source = torch.arange(plan.n_periods)[:, None] - lags[None, :]
        self.register_buffer("source", source.clamp_min(0), persistent=False)
        self.register_buffer("revealed", source >= 0, persistent=False)
        self.types = nn.Parameter(torch.empty(3, cfg.d_col).normal_(0, 0.02))
        self.cell = nn.Sequential(nn.Linear(cfg.d_col, cfg.d_col), nn.GELU())
        self.out = nn.Linear(cfg.d_col, cfg.d_model)
        self.presence = nn.Linear(1, cfg.d_model, bias=False)
        self.window = _WindowEmbedding(self.plan, cfg) if cfg.pwm_span else None
        grid = None
        if cfg.pwm_grid != "default":
            if not self.plan.n_numeric:
                raise ModelError("01 §6、04 §4：分段对照必须包含数值列")
            grid = torch.tensor(_GRID, dtype=torch.float32).repeat(self.plan.n_numeric, 1)
        self.register_buffer("grid", grid, persistent=False)
        # 保存结构摘要。不把物理顺序保存成可覆盖本地输入索引的权重。
        self.register_buffer("signature", torch.tensor(list(bytes.fromhex(recipe_sha256(self.audit()))),
                                                       dtype=torch.uint8))

    def audit(self) -> dict:
        """03 §1：可从配置复核每个不透明字段的归属、类型、时延及编码表。"""
        c = self.cfg
        record = {"version": 1, "plan": self.plan.to_json(), "group_ids": list(self.assignments),
                  "grouping": c.pwm_grouping, "bridge": c.pwm, "state": c.pwm_state,
                  "causal": c.pwm_causal, "heads": c.n_heads, "norm_shrink": c.norm_shrink}
        # 03 §1：两种选择不改变权重形状。仅凭形状会把不同实验互相加载。
        if c.pwm_bridge_mean or c.pwm_readout_mean:
            record.update(version=2, bridge_mean=c.pwm_bridge_mean, readout_mean=c.pwm_readout_mean)
        if c.pwm_span:
            record.update(version=3, window=c.pwm_window, span=c.pwm_span)
        if c.pwm_grid != "default":
            record.update(version=4, grid=c.pwm_grid, fixed_edges=list(_GRID))
            if c.pwm_grid == "sparse":
                record.update(tight_width=_TIGHT, min_tight=4)
        return record

    def _edges(self, edges):
        """01 §9：只在已经拟合的列统计上决定分段，不参考本批用户或时间后缀。"""
        if self.grid is None:
            return edges
        if self.cfg.pwm_grid == "fixed":
            return self.grid
        if edges is None or edges.shape != self.grid.shape:
            raise ModelError("01 §9、04 §4：按列回退缺少对应八段的训练分位点")
        # 至少一半的区间仅有最小宽度时，分位数可能把变化挤在少数斜坡上。
        # 一次为整列作决定，所有位置和分块共用。不能将窄区间数量解释成零值率。
        tight = (edges[:, 1:] - edges[:, :-1] <= _TIGHT).to(edges.dtype)
        return torch.where(tight.sum(1, keepdim=True) >= 4, self.grid, edges)

    def numeric(self, x: torch.Tensor) -> torch.Tensor:
        # 两次训练统计拟合、编码和捷径必须使用完全相同的排列。
        return x if self.numeric_order is None else x.index_select(2, self.numeric_order.to(x.device))

    def _visible(self, batch: TensorBatch, enc: ColumnTokenEncoder) -> TensorBatch:
        enum = batch.enum
        if self.plan.n_enum:
            if self.enum_order is not None:
                enum = enum.index_select(2, self.enum_order)
            enum = torch.where(batch.present > 0, enum, enc.enums.limits.view(1, 1, -1))
        value, known = batch.hist_value, batch.hist_known
        if self.plan.n_hist:
            if self.hist_order is not None:
                value = value.index_select(2, self.hist_order)
                known = known.index_select(2, self.hist_order)
            index = self.source.unsqueeze(0).expand_as(known)
            known = torch.gather(known, 1, index) * self.revealed
            # 01 §6：缺席期也可以有已知历史标签。屏蔽未知值，防止占位值进入算术路径。
            value = torch.where(known > 0, torch.gather(value, 1, index), 0.0)
        return batch._replace(enum=enum, hist_known=known, hist_value=value)

    def _part(self, enc, batch, normalized, edges, sl):
        x = enc.tokens(batch, normalized, edges, sl)
        if self.window is not None and sl.start < self.plan.n_numeric:
            # 01 §10：分块可能跨越数值与枚举边界。枚举和历史标签保持原来的可见性和编码。
            end = min(sl.stop, self.plan.n_numeric)
            correction = self.window(normalized, batch.present, slice(sl.start, end))
            length = end - sl.start
            updated = x[:, :, :length] + correction
            x = updated if end == sl.stop else torch.cat((updated, x[:, :, length:]), dim=2)
        tokens = self.cell(x + group_lookup(self.types, self.kinds[sl]))
        return group_sum(tokens, self.ids[sl], self.groups)

    def forward(self, enc: ColumnTokenEncoder, batch: TensorBatch, normalized, edges, chunks):
        edges = self._edges(edges)
        batch = self._visible(batch, enc)
        groups = normalized.new_zeros((*normalized.shape[:2], self.groups, self.cfg.d_col))
        for sl in chunks:
            if sl.start == sl.stop:
                continue
            if self.cfg.recompute_chunks and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                # 把切片按值传给重算，避免反向时捕获循环最后一块。
                part = checkpoint(self._part, enc, batch, normalized, edges, sl, use_reentrant=False)
            else:
                part = self._part(enc, batch, normalized, edges, sl)
            groups = groups + part
        # 01 §6：真实零值与缺席分开。枚举未知有自己的保留行，数值单元不允许为空。
        return self.out(groups / self.counts) + self.presence(batch.present).unsqueeze(2)

class _Attention(nn.Module):
    """通用算子实现，注意力分数在单精度上归一化。每个查询至少可访问自身。"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.width = d // self.heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, blocked: torch.Tensor | None = None):
        b, length, d = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, length, 3, self.heads, self.width)
        q, k, v = (a.transpose(1, 2) for a in qkv.unbind(2))
        score = (q.float() @ k.float().transpose(-1, -2)) * (self.width ** -0.5)
        if blocked is not None:
            score = score.masked_fill(blocked, float("-inf"))
        y = self.drop(torch.softmax(score, dim=-1)).to(v.dtype) @ v
        return self.drop(self.proj(y.transpose(1, 2).reshape(b, length, d)))


def _state(x, learned, group_mean=False):
    """04 §2：均值只含字段组。保留的末位 STATE 参与同期交互，但不占均值的分母。"""
    if not learned:
        return x.mean(dim=2)
    if group_mean:
        return x[:, :, :-1].mean(dim=2)
    return x[:, :, -1]


class _Block(nn.Module):
    """同期充分交互，再改变跨期通路。两种注意力的参数彼此独立。"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.field = _Attention(cfg)
        self.bridge = _Attention(cfg)
        d = cfg.d_model
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(),
                                nn.Linear(4 * d, d), nn.Dropout(cfg.dropout))

    def forward(self, x, blocked):
        b, p, t, d = x.shape
        x = x + self.field(x.reshape(b * p, t, d)).reshape(b, p, t, d)
        if self.cfg.pwm == "block":
            x = x + self.bridge(x.reshape(b, p * t, d), blocked).reshape(b, p, t, d)
        else:
            # 组永远拿不到另一期的组令牌。去掉 STATE 时以组均值传递同宽消息。
            summary = _state(x, self.cfg.pwm_state, self.cfg.pwm_bridge_mean)
            x = x + self.bridge(summary, blocked).unsqueeze(2)
        return x + self.ff(x)


class PwmBody(nn.Module):
    """状态序列 (B, P, D)。仅在整块注意力对照中构造 (P×T)² 掩码。"""

    def __init__(self, cfg: ModelConfig, periods: int, groups: int):
        super().__init__()
        self.cfg = cfg
        self.position = nn.Parameter(torch.zeros(periods, cfg.d_model))
        self.state = nn.Parameter(torch.zeros(cfg.d_model)) if cfg.pwm_state else None
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.n_layers))
        self.final = nn.LayerNorm(cfg.d_model)
        self.tokens = groups + int(cfg.pwm_state)
        axis = torch.arange(periods)
        if cfg.pwm == "block":
            axis = axis.repeat_interleave(self.tokens)
        blocked = None
        if cfg.pwm == "local":
            blocked = axis[:, None] != axis[None, :]
        elif cfg.pwm_causal:
            # 列下标为被访问者，同一期任意令牌可双向交互，未来整块不可达。
            blocked = axis[:, None] < axis[None, :]
        self.register_buffer("blocked", blocked, persistent=False)

    def cost(self, batch_size: int):
        """03 §4.1：主体乘加量与分数张量大小。排除逐列编码、归一化、激活、读出及反向。"""
        p, d = self.position.shape
        t = self.tokens
        length = p * t if self.cfg.pwm == "block" else p
        # 两条通路的分数都为单精度。分数求和仅供比较，前向不一定同时持有两者。
        entries = p * t ** 2 + length ** 2
        return dict(tokens_per_period=t, bridge_length=length,
                    body_macs_per_user=self.cfg.n_layers * ((12 * p * t + 4 * length) * d ** 2 + 2 * d * entries),
                    score_bytes_per_layer=batch_size * self.cfg.n_heads * entries * 4,
                    note="理论乘加仅含主体线性层及注意力矩阵乘。分数张量字节数不能代替实测峰值。")

    def forward(self, groups: torch.Tensor) -> torch.Tensor:
        x = groups
        if self.state is not None:
            x = torch.cat([x, self.state.expand(*x.shape[:2], 1, -1)], dim=2)
        x = x + self.position[None, :, None, :]
        for block in self.blocks:
            x = block(x, self.blocked)
        return self.final(_state(x, self.state is not None, self.cfg.pwm_readout_mean))
