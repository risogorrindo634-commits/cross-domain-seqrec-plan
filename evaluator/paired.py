"""配对比较（契约 02 §4）：候选 a 对对照 b，按用户做配对 bootstrap。

口径逐条照契约：

- 默认重采样 1000 次，种子 0；
- 每次重采样从 N 个用户中有放回地抽 N 次，权重就是被抽中的次数；
- **a 和 b 用同一组权重**（这是"配对"的全部含义，也是它比两个独立区间灵敏得多的原因）；
- 带权算 AUC 和 AP，同分规则同 §3，再求 Δ = a − b；
- 输出点估计、95% 百分位区间、区间是否不含 0、Δ ≤ 0 的比例，以及 Top-5% lift 之差
  （只有点估计，不算区间）。

两处契约没写、这里定下来的事：

1. **退化的重采样**。某一次重采样可能只抽到一类标签，AUC 没有定义。这里跳过那一次并
   计入 `n_degenerate`，而不是记 0.5 或记 0——记成一个数会把区间往中间拉。正例率 3%
   的小人群上这件事会真的发生，所以 `n_degenerate` 要进报告。
2. **抽权重的实现**。用多项分布一次抽出权重，等价于"抽 N 个下标再数次数"，但快得多。
   02 §8 只要求两边区间端点差不超过 0.0005，不要求逐位一致，所以这个选择是允许的。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np

from evaluator.metrics import MetricError, topk_metrics, weighted_ap, weighted_auc


@dataclass(frozen=True)
class PairedResult:
    """一对种子的配对比较结果。`ci_*` 是 95% 百分位区间（2.5% 和 97.5% 分位）。"""

    d_auc: float
    d_ap: float
    ci_auc: tuple[float, float]
    ci_ap: tuple[float, float]
    excludes_zero: bool
    frac_le_zero: float
    d_lift5: float
    n: int = 0
    n_boot: int = 1000
    n_degenerate: int = 0
    seed_a: int | None = None
    seed_b: int | None = None
    note: str = ""

    def to_json(self) -> dict:
        d = asdict(self)
        d["ci_auc"] = list(self.ci_auc)
        d["ci_ap"] = list(self.ci_ap)
        return d


@dataclass
class BootstrapWeights:
    """重采样权重的来源。拆出来是为了让"同一组权重"这件事在代码里看得见。"""

    n: int
    n_boot: int = 1000
    seed: int = 0
    _weights: np.ndarray | None = field(default=None, repr=False)

    def __iter__(self):
        if self._weights is None:
            rng = np.random.default_rng(self.seed)
            self._weights = rng.multinomial(self.n, np.full(self.n, 1.0 / self.n), size=self.n_boot)
        return iter(self._weights)


def paired_bootstrap(
    y,
    score_a,
    score_b,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    user_id: Sequence[str] | None = None,
    seed_a: int | None = None,
    seed_b: int | None = None,
) -> PairedResult:
    """02 §4 的配对比较。`y`、`score_a`、`score_b` 按同一个用户顺序对齐。

    `user_id` 只给 Top-5% 的同分补入用（02 §3）。不传时用下标的字符串，结果仍然确定，
    但和正式比较的口径不同——正式路径一律由 `compare.py` 传进来。
    """
    y_arr = np.asarray(y, dtype=np.float64)
    a = np.asarray(score_a, dtype=np.float64)
    b = np.asarray(score_b, dtype=np.float64)
    if not (y_arr.shape == a.shape == b.shape):
        raise MetricError(f"长度不一致：标签 {y_arr.shape}、候选 {a.shape}、对照 {b.shape}")
    n = int(y_arr.size)
    uid = [str(i) for i in range(n)] if user_id is None else [str(u) for u in user_id]

    d_auc = weighted_auc(y_arr, a) - weighted_auc(y_arr, b)
    d_ap = weighted_ap(y_arr, a) - weighted_ap(y_arr, b)
    lift_a = topk_metrics(y_arr, a, uid, k=5.0).lift
    lift_b = topk_metrics(y_arr, b, uid, k=5.0).lift

    diffs_auc: list[float] = []
    diffs_ap: list[float] = []
    degenerate = 0
    for w in BootstrapWeights(n=n, n_boot=n_boot, seed=seed):
        # 同一组权重同时喂给 a 和 b，这就是"配对"
        if (w * y_arr).sum() <= 0 or (w * (1.0 - y_arr)).sum() <= 0:
            degenerate += 1
            continue
        diffs_auc.append(weighted_auc(y_arr, a, w) - weighted_auc(y_arr, b, w))
        diffs_ap.append(weighted_ap(y_arr, a, w) - weighted_ap(y_arr, b, w))

    if not diffs_auc:
        raise MetricError(
            f"02 §4：{n_boot} 次重采样全部只抽到一类标签（N = {n}），区间算不出来。"
            " 人群太小或正例太少，先看覆盖报告"
        )
    auc_arr = np.asarray(diffs_auc)
    ap_arr = np.asarray(diffs_ap)
    lo, hi = (float(x) for x in np.percentile(auc_arr, [2.5, 97.5]))
    ap_lo, ap_hi = (float(x) for x in np.percentile(ap_arr, [2.5, 97.5]))
    return PairedResult(
        d_auc=float(d_auc),
        d_ap=float(d_ap),
        ci_auc=(lo, hi),
        ci_ap=(ap_lo, ap_hi),
        excludes_zero=bool(lo > 0.0 or hi < 0.0),
        frac_le_zero=float(np.mean(auc_arr <= 0.0)),
        d_lift5=float(lift_a - lift_b),
        n=n,
        n_boot=n_boot,
        n_degenerate=degenerate,
        seed_a=seed_a,
        seed_b=seed_b,
    )


def from_interval(
    d_auc: float,
    ci_auc: tuple[float, float],
    *,
    d_ap: float = 0.0,
    ci_ap: tuple[float, float] | None = None,
    d_lift5: float = 0.0,
    note: str = "",
) -> PairedResult:
    """直接用一个区间造一个 `PairedResult`。

    02 §8 的判定样例给的是区间和均值，不是预测文件——这是整份契约里唯一一处把验收标准
    直接给出来的地方。判定层只吃 `PairedResult`，所以这些样例不碰数据就能跑，这也是
    M2 能排在任何模型代码之前的原因。
    """
    lo, hi = ci_auc
    return PairedResult(
        d_auc=d_auc,
        d_ap=d_ap,
        ci_auc=(lo, hi),
        ci_ap=ci_ap if ci_ap is not None else (d_ap, d_ap),
        excludes_zero=bool(lo > 0.0 or hi < 0.0),
        frac_le_zero=1.0 if hi <= 0.0 else (0.0 if lo >= 0.0 else float("nan")),
        d_lift5=d_lift5,
        note=note or "由区间直接构造（02 §8 的判定样例）",
    )
