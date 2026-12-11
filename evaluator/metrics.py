"""单个模型的点指标（契约 02 §3）。

四件事，口径都按契约逐字来：

- **AUC**：同分的一对样本记 0.5。
- **AP**：与 `sklearn.metrics.average_precision_score` 的定义相同，
  即 `Σ (R_n − R_{n−1}) · P_n`，按不同分数从高到低逐个阈值累加。
- **阈值 0.5**：精确率、召回率、lift（精确率 ÷ 正例率）。
- **Top-k%**，k ∈ {1, 5, 10}：选 m = ⌈k·N/100⌉ 人，边界同分的按 `USER_ID` 字符串升序补入。

两处为什么自己实现而不调 sklearn：第一，要带权重算，而配对 bootstrap 一轮要算 2000 次，
每次都重排序太慢；第二，02 §8 要求和内网工具逐项对齐到 1e-9，口径必须看得见、改得动。
AP 的定义仍然盯着 sklearn，`tests/test_metrics.py` 里有手算的对照值。

权重就是 bootstrap 的重采样次数，所以到处都是"带权"的版本；不传权重时全 1。
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np


class MetricError(ValueError):
    """算不出来，而不是算出一个难看的数。带上是 02 的哪一节。"""


@dataclass(frozen=True)
class ThresholdMetrics:
    """阈值 0.5 上的三个数（02 §3）。`precision` 在没人被选中时是 None。"""

    threshold: float
    n_selected: int
    precision: float | None
    recall: float
    lift: float | None


@dataclass(frozen=True)
class TopKMetrics:
    """Top-k% 的报告项（02 §3）。`n_tied_at_boundary` 是与边界同分的人数。"""

    k: float
    m: int
    boundary_score: float
    n_tied_at_boundary: int
    precision: float
    recall: float
    lift: float


@dataclass(frozen=True)
class PointMetrics:
    """02 §3 的全部点指标。"""

    n: int
    n_positive: int
    positive_rate: float
    auc: float
    ap: float
    threshold: ThresholdMetrics
    topk: dict[float, TopKMetrics]


def _prepare(
    y: Sequence[float] | np.ndarray,
    score: Sequence[float] | np.ndarray,
    weight: Sequence[float] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(score, dtype=np.float64)
    if y_arr.shape != s_arr.shape:
        raise MetricError(f"标签 {y_arr.shape} 与分数 {s_arr.shape} 长度不一致")
    if y_arr.size == 0:
        raise MetricError("02 §3：没有样本可算")
    bad = ~np.isin(y_arr, (0.0, 1.0))
    if bad.any():
        raise MetricError(f"02 §2.1：标签只保留 0 和 1，出现了 {np.unique(y_arr[bad])[:5]}")
    if not np.isfinite(s_arr).all():
        raise MetricError("02 §1：分数必须是有限数")
    w_arr = np.ones_like(y_arr) if weight is None else np.asarray(weight, dtype=np.float64)
    if w_arr.shape != y_arr.shape:
        raise MetricError("权重与标签长度不一致")
    if (w_arr < 0).any():
        raise MetricError("权重不能为负")
    return y_arr, s_arr, w_arr


def _by_score(
    y: np.ndarray, score: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按分数升序分组，返回（不同分数、该分数上的正例权重、负例权重）。

    权重全为 0 的分数档要丢掉。bootstrap 里一个用户可能一次都没被抽中，它那一档就是
    0 权重；留着的话 AP 在那一档上算 0 ÷ 0，整个 AP 变成 NaN，而 AUC 看起来却完全正常。
    丢掉这些档对两个指标都没有影响：0 权重本来就不贡献任何一对样本。
    """
    order = np.argsort(score, kind="mergesort")
    s, yy, ww = score[order], y[order], w[order]
    uniq, start = np.unique(s, return_index=True)
    wp = np.add.reduceat(ww * yy, start)
    wn = np.add.reduceat(ww * (1.0 - yy), start)
    keep = (wp + wn) > 0.0
    return uniq[keep], wp[keep], wn[keep]


def weighted_auc(y, score, weight=None) -> float:
    """带权 AUC，同分记 0.5（02 §3）。

    等价于带权的 Mann-Whitney U：对每一个正例分数，数它上方的负例权重，加上同分负例
    权重的一半。按不同分数分组之后是 O(n log n)，不用展开成两两配对。
    """
    y_arr, s_arr, w_arr = _prepare(y, score, weight)
    _, wp, wn = _by_score(y_arr, s_arr, w_arr)
    total_p, total_n = wp.sum(), wn.sum()
    if total_p <= 0 or total_n <= 0:
        raise MetricError("02 §2.3：只有一类标签时 AUC 没有定义")
    below = np.cumsum(wn) - wn
    return float((wp * (below + 0.5 * wn)).sum() / (total_p * total_n))


def weighted_ap(y, score, weight=None) -> float:
    """带权 AP，定义同 `sklearn.metrics.average_precision_score`（02 §3）。"""
    y_arr, s_arr, w_arr = _prepare(y, score, weight)
    _, wp, wn = _by_score(y_arr, s_arr, w_arr)
    total_p = wp.sum()
    if total_p <= 0:
        raise MetricError("02 §2.3：没有正例时 AP 没有定义")
    # 阈值从高到低：每个阈值上 tps / fps 是"分数 ≥ 该阈值"的权重和
    tps = np.cumsum(wp[::-1])
    fps = np.cumsum(wn[::-1])
    precision = tps / (tps + fps)
    recall = tps / total_p
    d_recall = np.diff(recall, prepend=0.0)
    return float((d_recall * precision).sum())


def threshold_metrics(y, score, weight=None, *, threshold: float = 0.5) -> ThresholdMetrics:
    """阈值 0.5 的精确率、召回率、lift（02 §3）。lift = 精确率 ÷ 正例率。"""
    y_arr, s_arr, w_arr = _prepare(y, score, weight)
    total_w = w_arr.sum()
    total_p = (w_arr * y_arr).sum()
    if total_w <= 0:
        raise MetricError("02 §3：权重全为 0")
    positive_rate = total_p / total_w
    selected = s_arr >= threshold
    w_sel = (w_arr * selected).sum()
    tp = (w_arr * selected * y_arr).sum()
    precision = float(tp / w_sel) if w_sel > 0 else None
    recall = float(tp / total_p) if total_p > 0 else 0.0
    lift = None if precision is None or positive_rate <= 0 else float(precision / positive_rate)
    return ThresholdMetrics(
        threshold=float(threshold),
        n_selected=int(round(w_sel)),
        precision=precision,
        recall=recall,
        lift=lift,
    )


def topk_count(k: float, n: int) -> int:
    """m = ⌈k·N/100⌉，按十进制精确计算后向上取整（02 §3）。

    用 `Fraction` 而不是浮点：`int(np.ceil(1 * 200 / 100))` 这类写法在某些 N 上会因为
    二进制表示多取或少取一个人，而选中人数直接决定 lift。
    """
    if n < 0:
        raise MetricError("N 不能为负")
    m = int(-(-(Fraction(str(k)) * n) // 100))  # 向上取整
    return max(0, min(n, m))


def topk_metrics(y, score, user_id: Sequence[str], *, k: float, weight=None) -> TopKMetrics:
    """Top-k%（02 §3）。边界同分的按 `USER_ID` 字符串升序依次补入，直到选满 m 人。

    权重只参与指标本身，不参与"选谁"：选人是按人头的，m 由 N 决定。带权时 N 取权重和
    四舍五入后的整数——bootstrap 里只用点估计的 `d_lift5`，这个口径够用，而且不会把
    "选 m 人"变成"选 m 份权重"。
    """
    y_arr, s_arr, w_arr = _prepare(y, score, weight)
    uid = np.asarray([str(u) for u in user_id], dtype=object)
    if uid.shape != y_arr.shape:
        raise MetricError("user_id 与标签长度不一致")
    n = int(y_arr.size)
    m = topk_count(k, n)
    if m == 0:
        raise MetricError(f"02 §3：Top-{k}% 在 N = {n} 上选不到人")

    # 第 m 高的分数就是边界分数
    boundary = float(np.sort(s_arr)[::-1][m - 1])
    above = s_arr > boundary
    tied = s_arr == boundary
    n_above = int(above.sum())
    need = m - n_above
    chosen = above.copy()
    if need > 0:
        tied_idx = np.flatnonzero(tied)
        # 同分的按 USER_ID 字符串升序补入
        tied_sorted = tied_idx[np.argsort(uid[tied_idx], kind="mergesort")]
        chosen[tied_sorted[:need]] = True

    total_p = (w_arr * y_arr).sum()
    total_w = w_arr.sum()
    if total_p <= 0:
        raise MetricError("02 §3：没有正例时 Top-k% 的 lift 没有定义")
    w_sel = (w_arr * chosen).sum()
    tp = (w_arr * chosen * y_arr).sum()
    precision = float(tp / w_sel) if w_sel > 0 else 0.0
    positive_rate = float(total_p / total_w)
    return TopKMetrics(
        k=float(k),
        m=m,
        boundary_score=boundary,
        n_tied_at_boundary=int(tied.sum()),
        precision=precision,
        recall=float(tp / total_p),
        lift=precision / positive_rate,
    )


#: 02 §3 规定的三档。
TOPK_LEVELS: tuple[float, ...] = (1.0, 5.0, 10.0)


def point_metrics(y, score, user_id: Sequence[str], weight=None) -> PointMetrics:
    """02 §3 的全部点指标，一次算完。"""
    y_arr, s_arr, w_arr = _prepare(y, score, weight)
    total_w = w_arr.sum()
    total_p = (w_arr * y_arr).sum()
    return PointMetrics(
        n=int(y_arr.size),
        n_positive=int(round(total_p)),
        positive_rate=float(total_p / total_w) if total_w > 0 else 0.0,
        auc=weighted_auc(y_arr, s_arr, w_arr),
        ap=weighted_ap(y_arr, s_arr, w_arr),
        threshold=threshold_metrics(y_arr, s_arr, w_arr),
        topk={k: topk_metrics(y_arr, s_arr, user_id, k=k, weight=w_arr) for k in TOPK_LEVELS},
    )
