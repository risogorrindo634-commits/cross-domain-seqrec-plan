"""判定（契约 02 §6）：方向结论四档，问题结论三档。

这一层故意和指标层分开：它只吃 `PairedResult`，不碰预测文件，也不碰面板。好处有两个。
02 §8 的七个判定样例给的是区间和均值，于是这七条能当单测直接跑；而 M2 可以排在任何模型
代码之前完成，后面每一个数字都由一个已经验收过的判定器来判。

三个门槛的来历，写在一起免得日后被当成可调参数：

- `σ₀` 取**对照**各种子 AUC 的样本标准差（02 §6.1），不是候选的，也不是两者合并的。
- `T = max(2σ₀, 0.003)`。0.003 这个地板来自 06§1#1 的跨期波动，不是统计量。
- `δ` 默认 0.002，**必须在看到任何结果之前登记**，之后不能改（02 §6.3）。所以它属于
  问题登记（`Expect`），不属于判定函数的默认参数。

"持平"的意思是"有证据说明差距在门槛以内"，不是"没有显著差异"。区间宽到跨出 ±T 的，
只能算证据不足——这一条是契约 0.3 版专门加的，别退回二分法。
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean
from typing import Literal, Sequence

from evaluator.paired import PairedResult

Direction = Literal["更高", "更低", "持平", "证据不足"]
Verdict = Literal["通过", "未通过", "证据不足"]
ExpectKind = Literal["更高", "不低于", "只报方向"]

#: 02 §6.1：任何一方不足 3 个种子，结论一律是证据不足，不再往下判定。
MIN_SEEDS = 3

#: 02 §6.1：门槛的地板。
T_FLOOR = 0.003

#: 02 §6.3：不低于问题的退化幅度缺省值。登记时可以改，看到结果之后不行。
DEFAULT_DELTA = 0.002


@dataclass(frozen=True)
class Expect:
    """一个问题的事前期望（02 §6.3）。登记在 `ledger/questions.json` 里。"""

    kind: ExpectKind
    delta: float = DEFAULT_DELTA

    def __post_init__(self) -> None:
        if self.kind == "不低于" and not self.delta > 0:
            raise ValueError("不低于问题的 δ 必须是正数")


def threshold(sigma0: float) -> float:
    """T = max(2σ₀, 0.003)（02 §6.1）。"""
    if sigma0 < 0:
        raise ValueError("σ₀ 不能为负")
    return max(2.0 * sigma0, T_FLOOR)


def sigma0_from(reference_aucs: Sequence[float]) -> float:
    """σ₀ 取对照各种子 AUC 的**样本**标准差（02 §6.1），分母 n−1。"""
    n = len(reference_aucs)
    if n < 2:
        raise ValueError("算 σ₀ 至少要 2 个种子的对照 AUC")
    mean = fmean(reference_aucs)
    return (sum((x - mean) ** 2 for x in reference_aucs) / (n - 1)) ** 0.5


def _enough_seeds(pairs: Sequence[PairedResult], n_seeds_cand: int | None, n_seeds_ref: int | None) -> bool:
    counts = [len(pairs)]
    if n_seeds_cand is not None:
        counts.append(n_seeds_cand)
    if n_seeds_ref is not None:
        counts.append(n_seeds_ref)
    if len(pairs) < MIN_SEEDS or any(n != len(pairs) for n in counts):
        return False
    # 02 §8 的区间样例不携带编号。真实配对必须逐一同号，并且每个种子只出现一次。
    if all(p.seed_a is None and p.seed_b is None for p in pairs):
        return True
    return (all(type(p.seed_a) is int and type(p.seed_b) is int and p.seed_a == p.seed_b for p in pairs)
            and len({p.seed_a for p in pairs}) == len(pairs))


def direction(
    pairs: Sequence[PairedResult],
    sigma0: float,
    *,
    n_seeds_cand: int | None = None,
    n_seeds_ref: int | None = None,
) -> Direction:
    """方向结论四档（02 §6.2）。

    "每一对"指每一对种子配对的 ΔAUC 区间，"平均"指各配对点估计的平均。
    """
    if not _enough_seeds(pairs, n_seeds_cand, n_seeds_ref):
        return "证据不足"
    T = threshold(sigma0)
    mean_auc = fmean(p.d_auc for p in pairs)
    mean_ap = fmean(p.d_ap for p in pairs)

    if all(p.ci_auc[0] > 0.0 for p in pairs) and mean_auc >= T and mean_ap > 0.0:
        return "更高"
    if all(p.ci_auc[1] < 0.0 for p in pairs) and mean_auc <= -T and mean_ap < 0.0:
        return "更低"
    if all(-T <= p.ci_auc[0] and p.ci_auc[1] <= T for p in pairs):
        return "持平"
    return "证据不足"


def question_verdict(
    expect: Expect,
    pairs: Sequence[PairedResult],
    sigma0: float,
    *,
    n_seeds_cand: int | None = None,
    n_seeds_ref: int | None = None,
) -> Verdict | Direction:
    """问题结论（02 §6.3）。期望是"只报方向"时，返回的是方向结论。

    用于决定候选是否晋级、是否入网的，只有"通过"算数；"证据不足"等同于没有通过。
    """
    if expect.kind == "只报方向":
        return direction(pairs, sigma0, n_seeds_cand=n_seeds_cand, n_seeds_ref=n_seeds_ref)
    if not _enough_seeds(pairs, n_seeds_cand, n_seeds_ref):
        return "证据不足"
    T = threshold(sigma0)
    if expect.kind == "更高":
        if direction(pairs, sigma0, n_seeds_cand=n_seeds_cand, n_seeds_ref=n_seeds_ref) == "更高":
            return "通过"
        # 每一对的区间上界 < T：已经能排除"好到门槛以上"
        if all(p.ci_auc[1] < T for p in pairs):
            return "未通过"
        return "证据不足"
    # 不低于
    if all(p.ci_auc[0] >= -expect.delta for p in pairs):
        return "通过"
    if all(p.ci_auc[1] < -expect.delta for p in pairs):
        return "未通过"
    return "证据不足"


@dataclass(frozen=True)
class Judgement:
    """判定的全过程，进 `comparison.json`。报告里要能看出结论是怎么来的。"""

    direction: Direction
    verdict: Verdict | Direction
    sigma0: float
    threshold: float
    delta: float
    mean_d_auc: float | None
    mean_d_ap: float | None
    n_pairs: int
    n_seeds_cand: int | None
    n_seeds_ref: int | None
    expect: ExpectKind
    reason: str

    def to_json(self) -> dict:
        return {
            "direction": self.direction,
            "verdict": self.verdict,
            "sigma0": self.sigma0,
            "threshold": self.threshold,
            "delta": self.delta,
            "mean_d_auc": self.mean_d_auc,
            "mean_d_ap": self.mean_d_ap,
            "n_pairs": self.n_pairs,
            "n_seeds_candidate": self.n_seeds_cand,
            "n_seeds_reference": self.n_seeds_ref,
            "expect": self.expect,
            "reason": self.reason,
        }


def judge(
    pairs: Sequence[PairedResult],
    sigma0: float,
    expect: Expect,
    *,
    n_seeds_cand: int | None = None,
    n_seeds_ref: int | None = None,
) -> Judgement:
    """判一次，并把理由写出来。"""
    T = threshold(sigma0)
    dir_ = direction(pairs, sigma0, n_seeds_cand=n_seeds_cand, n_seeds_ref=n_seeds_ref)
    verdict = question_verdict(
        expect, pairs, sigma0, n_seeds_cand=n_seeds_cand, n_seeds_ref=n_seeds_ref
    )
    # 两组种子不一致时没有合法的配对均值。JSON 用 null，避免输出非数或伪造零差值。
    mean_auc = fmean(p.d_auc for p in pairs) if pairs else None
    mean_ap = fmean(p.d_ap for p in pairs) if pairs else None

    if not _enough_seeds(pairs, n_seeds_cand, n_seeds_ref):
        reason = (
            f"02 §6.1：两侧须使用相同的至少 3 个不同种子，现在候选 {n_seeds_cand or len(pairs)} 个、"
            f"对照 {n_seeds_ref or len(pairs)} 个、配对 {len(pairs)} 对"
        )
    elif dir_ == "更高":
        reason = f"每一对区间下界都 > 0，平均 ΔAUC {mean_auc:+.4f} ≥ T = {T:.4f}，平均 ΔAP {mean_ap:+.4f} > 0"
    elif dir_ == "更低":
        reason = f"每一对区间上界都 < 0，平均 ΔAUC {mean_auc:+.4f} ≤ −T = {-T:.4f}，平均 ΔAP {mean_ap:+.4f} < 0"
    elif dir_ == "持平":
        reason = f"每一对区间都落在 ±T = {T:.4f} 以内：有证据说明差距在门槛以内"
    else:
        reason = (
            f"平均 ΔAUC {mean_auc:+.4f}、平均 ΔAP {mean_ap:+.4f}，T = {T:.4f}；"
            "区间跨出门槛或两个指标方向不一致"
        )
    return Judgement(
        direction=dir_,
        verdict=verdict,
        sigma0=sigma0,
        threshold=T,
        delta=expect.delta,
        mean_d_auc=mean_auc,
        mean_d_ap=mean_ap,
        n_pairs=len(pairs),
        n_seeds_cand=n_seeds_cand,
        n_seeds_ref=n_seeds_ref,
        expect=expect.kind,
        reason=reason,
    )
