"""按位置的归一化统计量，和分段线性嵌入的分段点。

这两样东西放在同一个文件、同一个参数组（`PARAM_GROUPS` 的 `norm`），是因为技术实现方案
说得很明确：**分段点和归一化统计量是同一类东西，都算 `norm_stats`，走同一条登记**
（`UsageLedger.open_features(..., use='norm_stats')`），所以不增加新的泄漏通道。它们也
一起落在「永远重拟合、不继承」那一条里：继承过来等于把旧面板的分布和它的截止期带进来。

拟合要读两遍特征：

1. 第一遍用双精度累加，出按位置的均值与方差；
2. 第二遍把**归一化之后**的值灌进一个定格直方图，从 CDF 上读分位数当分段点。

两遍都在同一个 `norm_stats` 读取器上跑，`data_usage` 因此还是一条。为什么是直方图而不是
收集全量值：03 §4.1 要求数据按分片流式读、不得一次性装入，而 10 万到 500 万用户乘 P 乘
C 的值根本放不下。直方图的格子是整数计数，相加精确，所以**分位数与批的顺序无关**——这对
03 §3 的 1e-4 复现是白送的一条保障。
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from model.errors import ModelError

#: 直方图的范围与格数。范围按归一化后的尺度取 ±8：std 已经除掉了，落在 ±8 之外的是
#: 极端离群值，它们会被夹进两端的格子里。分段线性嵌入在最外两个分段点之外本来就饱和，
#: 所以夹进来不会把别的分段点推歪。
GRID_LIMIT = 8.0
GRID_BINS = 2048

#: 分段点之间的最小间距（归一化尺度）。常数列上所有分位数相等，不撑开就会出现除以 0。
MIN_BIN_WIDTH = 1e-2


class QuantileBins(nn.Module):
    """分段线性嵌入的分段点：按列取分位数，跨位置合并。

    **按列、跨位置合并，不按位置分别取。** 两条理由：归一化已经把位置之间的差异吃掉了，
    同一个归一化值在不同位置该有同样的分辨率；而按位置取的话每个位置只有 1/P 的样本，
    方案在 要改的（三）里已经说过逐位置的估计会抖。

    `counts` 是只在 CPU 上拟合用的临时张量，不随模型上卡，也不进 `state_dict`。
    真正要存的只有 `edges`。
    """

    def __init__(self, n_cols: int, n_bins: int) -> None:
        super().__init__()
        if n_bins < 0:
            raise ModelError(f"n_bins 不能是负数，得到 {n_bins}")
        self.n_cols = n_cols
        self.n_bins = n_bins
        self.register_buffer("edges", torch.zeros(n_cols, max(n_bins + 1, 0)))
        self.register_buffer("fitted", torch.zeros(1))
        # 直方图和分位数计算在主机上用双精度，避免随 .to(device) 搬到昇腾卡。
        self.counts = torch.zeros(n_cols, GRID_BINS, dtype=torch.float64, device="cpu")

    @property
    def enabled(self) -> bool:
        return self.n_bins > 0 and self.n_cols > 0

    @property
    def is_fitted(self) -> bool:
        return bool(self.fitted.item() > 0)

    # ------------------------------------------------------------------ 拟合

    @torch.no_grad()
    def reset(self) -> None:
        self.counts.zero_()
        self.fitted.zero_()

    @torch.no_grad()
    def accumulate(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        """把一批归一化后的值灌进直方图。

        `x` 是 (B, P, C)，`weight` 是 (B, P, 1) 的 0/1：只统计 `present = 1` 且
        `pad_mask = 1` 的格子。缺席期的 0 和补位行都不是观测。
        """
        if not self.enabled:
            return
        width = 2.0 * GRID_LIMIT / GRID_BINS
        idx = torch.floor((x + GRID_LIMIT) / width).clamp_(0, GRID_BINS - 1).to(torch.int64)
        w = weight.expand_as(x).reshape(-1).to(torch.float64)
        flat = (
            torch.arange(self.n_cols, device=x.device).view(1, 1, -1).expand_as(idx).reshape(-1)
            * GRID_BINS
            + idx.reshape(-1)
        )
        self.counts.view(-1).index_add_(0, flat, w)

    @torch.no_grad()
    def finalize(self) -> None:
        """从 CDF 上读分段点。

        首末两个分段点取「第一个 / 最后一个非空格子」的外沿，中间的按 CDF 线性插值。
        首末单独算是因为用 `searchsorted` 取 q=0 和 q=1 会落到空格子上，除以 0。
        """
        if not self.enabled:
            self.fitted.fill_(1.0)
            return
        width = 2.0 * GRID_LIMIT / GRID_BINS
        left = -GRID_LIMIT + width * torch.arange(GRID_BINS, dtype=torch.float64)
        counts = self.counts
        total = counts.sum(dim=1)  # (C,)
        cum = counts.cumsum(dim=1)
        nonempty = counts > 0
        order = torch.arange(GRID_BINS, dtype=torch.int64)
        big = torch.full_like(order, GRID_BINS)
        first = torch.where(nonempty, order.view(1, -1), big.view(1, -1)).min(dim=1).values
        last = torch.where(nonempty, order.view(1, -1), torch.full_like(big, -1).view(1, -1)).max(
            dim=1
        ).values

        edges = torch.zeros(self.n_cols, self.n_bins + 1, dtype=torch.float64)
        # 中间的分段点：第 i 个取分位数 i / n_bins
        if self.n_bins > 1:
            qs = torch.arange(1, self.n_bins, dtype=torch.float64) / float(self.n_bins)
            targets = total.unsqueeze(1) * qs.unsqueeze(0)  # (C, n_bins-1)
            idx = torch.searchsorted(cum.contiguous(), targets.contiguous(), right=True)
            idx = idx.clamp_(0, GRID_BINS - 1)
            prev = torch.where(
                idx > 0, cum.gather(1, (idx - 1).clamp_min(0)), torch.zeros_like(targets)
            )
            here = counts.gather(1, idx).clamp_min(1.0)
            frac = ((targets - prev) / here).clamp_(0.0, 1.0)
            edges[:, 1 : self.n_bins] = left[idx] + frac * width
        edges[:, 0] = left[first.clamp_max(GRID_BINS - 1)]
        edges[:, self.n_bins] = left[last.clamp_min(0)] + width

        # 一个观测都没有的列：给一份对称的缺省分段，别留一排 0
        empty = total <= 0
        if bool(empty.any()):
            fallback = torch.linspace(-1.0, 1.0, self.n_bins + 1, dtype=torch.float64)
            edges[empty] = fallback

        # 强制单调且至少隔开 MIN_BIN_WIDTH：常数列上所有分位数相等，不撑开会除以 0。
        # e'_t = cummax(e_t - t·w) + t·w，于是 e'_t − e'_{t−1} ≥ w，而且 e'_t ≥ e_t。
        step = MIN_BIN_WIDTH * torch.arange(self.n_bins + 1, dtype=torch.float64).view(1, -1)
        edges = torch.cummax(edges - step, dim=1).values + step

        self.edges.copy_(edges.to(self.edges.dtype))
        self.fitted.fill_(1.0)

    def forward(self) -> torch.Tensor:  # pragma: no cover - 只为了接口齐整
        return self.edges


class FeatureNormalizer(nn.Module):
    """静态列用的按列均值方差。没有位置这一维，所以比上面那个简单得多。

    和周期列同一条 `norm_stats` 登记：静态列的 `available_at ≤ feature_end`（01 §10 在
    查），所以它的截止期也是面板的 `feature_end`，不新增泄漏通道。
    """

    def __init__(self, n_cols: int) -> None:
        super().__init__()
        self.n_cols = n_cols
        self.register_buffer("mean", torch.zeros(max(n_cols, 1)))
        self.register_buffer("std", torch.ones(max(n_cols, 1)))

    @torch.no_grad()
    def set_from(self, count: torch.Tensor, total: torch.Tensor, total_sq: torch.Tensor) -> None:
        if self.n_cols == 0:
            return
        n = count.clamp_min(1.0)
        mean = total / n
        var = (total_sq / n - mean * mean).clamp_min(0.0)
        self.mean.copy_(mean.to(self.mean))
        self.std.copy_(var.sqrt().clamp_min(1e-6).to(self.std))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_cols == 0:
            return x
        return (x - self.mean.view(1, -1)) / self.std.view(1, -1)


class PerPositionNormalizer(nn.Module):
    """按窗口内位置 0…P−1 拟合，**不**按数据集周期号；向合并估计收缩 `shrink`。

    按位置而不按周期号是方案 要改的（三）里专门点出来的：按周期号拟合的统计量，换个锚点
    就对不上，而且它的截止期是那个周期号，不是面板的 `feature_end`。按位置拟合的统计量
    跨锚点可比，截止期就是面板自己的 `feature_end`。

    `shrink` 是向"所有位置合并起来"的那个估计收缩：靠后的位置样本少（用户缺席、历史标签
    按可用期遮掉），单独估的方差大。

    `bins` 挂在这里，所以它的参数名以 `norm.` 开头，落在「永远重拟合、不继承」那一组里
    （见 `model/config.py` 的 `NEVER_INHERITED`）。
    """

    def __init__(
        self,
        n_cols: int,
        n_periods: int,
        shrink: float = 0.5,
        *,
        n_bins: int = 0,
        n_static: int = 0,
    ) -> None:
        super().__init__()
        if not 0.0 <= shrink <= 1.0:
            raise ModelError(f"shrink 必须在 0…1，得到 {shrink}")
        self.n_cols = n_cols
        self.n_periods = n_periods
        self.shrink = shrink
        self.register_buffer("mean", torch.zeros(n_periods, n_cols))
        self.register_buffer("std", torch.ones(n_periods, n_cols))
        self.register_buffer("fitted", torch.zeros(1))
        self.bins = QuantileBins(n_cols, n_bins)
        self.static = FeatureNormalizer(n_static)

    @torch.no_grad()
    def fit_from_batches(self, batches: Iterable) -> None:
        """单遍双精度累加，流式。`batches` 是 `TensorBatch` 的可迭代对象。

        只统计 `present = 1` 且 `pad_mask = 1` 的格子：缺席期的 0 和补位行都不是观测。
        """
        ns = self.static.n_cols
        count = torch.zeros(self.n_periods, max(self.n_cols, 1), dtype=torch.float64)
        total = torch.zeros(self.n_periods, max(self.n_cols, 1), dtype=torch.float64)
        total_sq = torch.zeros(self.n_periods, max(self.n_cols, 1), dtype=torch.float64)
        s_count = torch.zeros(max(ns, 1), dtype=torch.float64)
        s_total = torch.zeros(max(ns, 1), dtype=torch.float64)
        s_total_sq = torch.zeros(max(ns, 1), dtype=torch.float64)
        for batch in batches:
            # 统计量在 CPU 上累加：这一遍是拟合，不是训练，而卡上的显存是稀缺的那一头
            w = (batch.present * batch.pad_mask.view(-1, 1, 1)).detach().cpu()  # (B, P, 1)
            if self.n_cols > 0:
                x = batch.numeric.detach().cpu().double()  # (B, P, C)
                count += w.sum(dim=0)
                total += (x * w).sum(dim=0)
                total_sq += (x * x * w).sum(dim=0)
            if ns > 0:
                sx = batch.static_num.detach().cpu().double()  # (B, Sn)
                sw = batch.pad_mask.detach().cpu().view(-1, 1)
                s_count += sw.expand_as(sx).sum(dim=0)
                s_total += (sx * sw).sum(dim=0)
                s_total_sq += (sx * sx * sw).sum(dim=0)
        self.static.set_from(s_count, s_total, s_total_sq)
        if self.n_cols == 0:
            self.fitted.fill_(1.0)
            return
        n = count.clamp_min(1.0)
        mean = total / n
        var = (total_sq / n - mean * mean).clamp_min(0.0)

        pooled_n = count.sum(dim=0).clamp_min(1.0)
        pooled_mean = total.sum(dim=0) / pooled_n
        pooled_var = (total_sq.sum(dim=0) / pooled_n - pooled_mean * pooled_mean).clamp_min(0.0)

        # 样本越少、收得越狠：w = n / (n + shrink * P)，shrink = 0 时不收缩
        strength = self.shrink * float(self.n_periods)
        weight = count / (count + strength) if strength > 0 else torch.ones_like(count)
        mean = weight * mean + (1.0 - weight) * pooled_mean.unsqueeze(0)
        var = weight * var + (1.0 - weight) * pooled_var.unsqueeze(0)
        # 一个位置上一个观测都没有时，退回合并估计
        empty = count <= 0
        mean = torch.where(empty, pooled_mean.unsqueeze(0).expand_as(mean), mean)
        var = torch.where(empty, pooled_var.unsqueeze(0).expand_as(var), var)

        self.mean.copy_(mean.to(self.mean))
        self.std.copy_(var.sqrt().clamp_min(1e-6).to(self.std))
        self.fitted.fill_(1.0)

    @torch.no_grad()
    def fit_bins_from_batches(self, batches: Iterable) -> None:
        """第二遍：把归一化后的值灌进直方图，再读分段点。

        必须在 `fit_from_batches` 之后跑：分段点取的是**归一化之后**的尺度。
        """
        if not self.bins.enabled:
            self.bins.finalize()
            return
        if not self.is_fitted:
            raise ModelError("分段点要在归一化统计量之后拟合：先 fit_from_batches 再 fit_bins_from_batches")
        self.bins.reset()
        # 模型可能已经在卡上。两份统计量只取回一次，和直方图、输入批一起在主机计算。
        mean = self.mean.cpu().unsqueeze(0)
        std = self.std.cpu().unsqueeze(0)
        for batch in batches:
            x = (batch.numeric.detach().cpu() - mean) / std
            w = (batch.present * batch.pad_mask.view(-1, 1, 1)).detach().cpu()
            self.bins.accumulate(x, w)
        self.bins.finalize()

    @property
    def is_fitted(self) -> bool:
        return bool(self.fitted.item() > 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_cols == 0:
            return x
        return (x - self.mean.unsqueeze(0)) / self.std.unsqueeze(0)


__all__ = [
    "GRID_BINS",
    "GRID_LIMIT",
    "MIN_BIN_WIDTH",
    "FeatureNormalizer",
    "PerPositionNormalizer",
    "QuantileBins",
]
