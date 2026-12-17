"""把一次比较从头走到底，产出 `comparison.json`。

顺序是契约定的，不能调：**先覆盖，再候选截止期，再对照截止期，最后才算指标和判定**。
把指标提到前面会出现一种很糟的情形——报告里有一组漂亮的数，底下一行小字写着"本次不
判定"，而人只会记住那组数。所以覆盖不过就只有覆盖报告，候选越界就只有拒判理由。

五种结局，`mode` 字段直接写出来：

| mode | 什么情况 | 有指标吗 | 有判定吗 | 能登记吗 |
| --- | --- | --- | --- | --- |
| `judged` | 三条前提都过 | 有 | 有 | 能 |
| `coverage_failed` | 02 §2.2 覆盖不过 | 没有 | 没有 | 不能 |
| `refused` | 候选越界（02 §6 前提 2） | 没有 | 没有 | 不能 |
| `reference_only` | 对照越界（02 §6 前提 3） | 有，标为参考 | 没有 | 不能 |
| `diagnostic` | `--diagnostic` 排障口径（02 §2.3） | 有 | 没有 | 不能 |

前提 2 还包含读取记录的核对（02§6：签名、绑定、推理未挂标签、与自报对照），由
`evaluator/access.py` 做，结果以 `AccessReport` 传进来。核对不过按候选/对照各自越界处理；
开发阶段拿不到记录或密钥时只记 note，但 `registrable` 一律压成 False——没有签名记录的
结论只作参考，不能用于晋级（02§6 前提 2、00§2#3）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from evaluator.metrics import PointMetrics, point_metrics
from evaluator.paired import PairedResult, paired_bootstrap
from evaluator.predictions import (
    CoverageReport,
    LabelSet,
    PredictionSet,
    check_coverage,
    load_eval_users,
    load_labels,
    load_predictions,
)
from evaluator.access import AccessReport
from evaluator.premise import PremiseFailure, RunDir, View, premise_checks
from evaluator.verdict import Expect, Judgement, judge, sigma0_from
from panel_io.meta import PanelMeta
from panel_io.tables import PanelSource

Mode = Literal["judged", "coverage_failed", "refused", "reference_only", "diagnostic"]


def _metrics_json(m: PointMetrics) -> dict[str, Any]:
    return {
        "n": m.n,
        "n_positive": m.n_positive,
        "positive_rate": m.positive_rate,
        "auc": m.auc,
        "ap": m.ap,
        "threshold_0.5": {
            "n_selected": m.threshold.n_selected,
            "precision": m.threshold.precision,
            "recall": m.threshold.recall,
            "lift": m.threshold.lift,
        },
        "topk": {
            f"{k:g}%": {
                "m": t.m,
                "boundary_score": t.boundary_score,
                "n_tied_at_boundary": t.n_tied_at_boundary,
                "precision": t.precision,
                "recall": t.recall,
                "lift": t.lift,
            }
            for k, t in m.topk.items()
        },
    }


@dataclass
class Comparison:
    """一次比较的全部结果。`to_json()` 就是 `comparison.json` 的内容。"""

    mode: Mode
    panel: str
    task: str
    view: View
    coverage: CoverageReport | None = None
    premise_failures: tuple[PremiseFailure, ...] = ()
    #: 读取记录的核对结果（候选、对照各一份）。空元组表示这次比较根本没做这项核对。
    access: tuple[AccessReport, ...] = ()
    #: 00§5.1、03§2 的完整性核对状态。只有 `"verified"` 且双侧读取记录都 `verified` 才能登记。
    integrity_status: str = "development"
    candidate_metrics: tuple[PointMetrics, ...] = ()
    reference_metrics: tuple[PointMetrics, ...] = ()
    pairs: tuple[PairedResult, ...] = ()
    judgement: Judgement | None = None
    n_seeds_candidate: int = 0
    n_seeds_reference: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def registrable(self) -> bool:
        """只有 `judged`、00§5.1 核对通过，且候选与对照双侧读取记录均 `verified`，才能登记（02 §2.3、§6、00§5.1）。"""
        if (self.mode != "judged" or self.view != "oot" or self.integrity_status != "verified"
                or self.premise_failures or len(self.access) != 2 or not self.pairs):
            return False
        return ({r.side for r in self.access} == {"candidate", "reference"}
                and all(r.verified and not r.failures for r in self.access))

    @property
    def reference_is_informational(self) -> bool:
        return self.mode == "reference_only"

    def to_json(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "panel": self.panel,
            "task": self.task,
            "view": self.view,
            "registrable": self.registrable,
            "reference_is_informational": self.reference_is_informational,
            "coverage": None if self.coverage is None else self.coverage.to_json(),
            "premise_failures": [f.to_json() for f in self.premise_failures],
            "access": [r.to_json() for r in self.access],
            "n_seeds": {"candidate": self.n_seeds_candidate, "reference": self.n_seeds_reference},
            "metrics": {
                "candidate": [_metrics_json(m) for m in self.candidate_metrics],
                "reference": [_metrics_json(m) for m in self.reference_metrics],
            },
            "pairs": [p.to_json() for p in self.pairs],
            "judgement": None if self.judgement is None else self.judgement.to_json(),
            "notes": self.notes,
        }

    def summary(self) -> str:
        if self.mode == "coverage_failed":
            assert self.coverage is not None
            return self.coverage.summary()
        if self.mode == "refused":
            return "02 §6 前提 2：候选的数据用途越界，拒绝判定"
        if self.mode == "reference_only":
            return "02 §6 前提 3：对照越界，指标只作参考，不给结论；正式比较要用同一截止期重训的对照"
        if self.mode == "diagnostic":
            return "02 §2.3 排障口径：按交集计算，不登记、不参与判定"
        assert self.judgement is not None
        line = f"方向结论：{self.judgement.direction}；问题结论：{self.judgement.verdict}（{self.judgement.reason}）"
        if not self.registrable:
            if self.integrity_status != "verified":
                line += "；当前为开发核对状态，结论只作参考，不可登记（00§5.1）"
            else:
                line += "。本次口径、种子或读取记录不满足登记条件（02§6）"
        return line


def _pair_up(
    eval_users: list[str],
    labels: LabelSet,
    cand: Sequence[PredictionSet],
    ref: Sequence[PredictionSet],
    *,
    n_boot: int,
    seed: int,
    seeds_cand: Sequence[int],
    seeds_ref: Sequence[int],
) -> list[PairedResult]:
    """02 §6.1 规则 1：按同号匹配。不能截断较长的一侧，也不能按位置配对。"""
    if (len(seeds_cand) != len(cand) or len(seeds_ref) != len(ref)
            or any(type(s) is not int for s in (*seeds_cand, *seeds_ref))
            or len(set(seeds_cand)) != len(cand) or len(set(seeds_ref)) != len(ref)
            or set(seeds_cand) != set(seeds_ref)):
        return []
    by_seed = dict(zip(seeds_ref, ref, strict=True))
    y = labels.take(eval_users)
    out: list[PairedResult] = []
    for number, a in zip(seeds_cand, cand, strict=True):
        b = by_seed[number]
        out.append(
            paired_bootstrap(
                y,
                a.take(eval_users),
                b.take(eval_users),
                n_boot=n_boot,
                seed=seed,
                user_id=eval_users,
                seed_a=number,
                seed_b=number,
            )
        )
    return out


def compare(
    meta: PanelMeta,
    source: PanelSource,
    candidate: RunDir,
    reference: RunDir,
    *,
    task: str,
    expect: Expect,
    view: View = "oot",
    n_boot: int = 1000,
    seed: int = 0,
    diagnostic: bool = False,
    candidate_predictions: Sequence[PredictionSet] | None = None,
    reference_predictions: Sequence[PredictionSet] | None = None,
    access: Sequence[AccessReport] = (),
    integrity_status: str = "development",
) -> Comparison:
    """跑一次完整比较。`candidate_predictions` 给了就不再从磁盘读（给测试用）。"""
    comp = Comparison(
        mode="judged",
        panel=meta.panel_id,
        task=task,
        view=view,
        n_seeds_candidate=candidate.n_seeds,
        n_seeds_reference=reference.n_seeds,
        access=tuple(access),
        integrity_status=integrity_status,
    )
    labels = load_labels(meta, source, task)
    if labels.n_dropped:
        comp.notes.append(f"02 §2.1：标签里有 {labels.n_dropped} 个 0/1 以外的取值，已计数后剔除")

    cand_preds = list(
        candidate_predictions
        if candidate_predictions is not None
        else [load_predictions(p, task) for p in candidate.prediction_paths]
    )
    ref_preds = list(
        reference_predictions
        if reference_predictions is not None
        else [load_predictions(p, task) for p in reference.prediction_paths]
    )
    if not cand_preds or not ref_preds:
        raise ValueError("候选和对照都至少要有一个种子的预测")
    for name, preds in (("候选", cand_preds), ("对照", ref_preds)):
        dups = sum(p.n_duplicate_rows for p in preds)
        empties = sum(p.n_empty_ids for p in preds)
        if dups:
            comp.notes.append(f"02 §2.1：{name}的预测里有 {dups} 行重复（取值相同，保留第一条）")
        if empties:
            comp.notes.append(f"02 §2.1：{name}的预测里有 {empties} 行空 USER_ID，已剔除")

    if diagnostic:
        return _diagnostic(comp, labels, cand_preds, ref_preds)

    # ---- 前提 1：覆盖（02 §2.2）。不过就只出覆盖报告。
    eval_users = load_eval_users(meta, source, task)
    comp.coverage = check_coverage(eval_users, labels, cand_preds[0], ref_preds[0])
    # 先逐份查覆盖。即便一侧种子数较多，末尾的缺预测也须给出覆盖报告。
    for i in range(1, max(len(cand_preds), len(ref_preds))):
        if not comp.coverage.ok:
            break
        extra_cand = cand_preds[i] if i < len(cand_preds) else cand_preds[0]
        extra_ref = ref_preds[i] if i < len(ref_preds) else ref_preds[0]
        more = check_coverage(eval_users, labels, extra_cand, extra_ref)
        if not more.ok:
            comp.coverage = more
            break
    if not comp.coverage.ok:
        comp.mode = "coverage_failed"
        return comp
    if comp.coverage.extra_candidate or comp.coverage.extra_reference:
        comp.notes.append(
            f"02 §2.2：清单以外的预测忽略不计（候选 {comp.coverage.extra_candidate} 条、"
            f"对照 {comp.coverage.extra_reference} 条）"
        )

    missing_label = [u for u in eval_users if u not in labels.labels.index]
    if missing_label:
        raise ValueError(
            f"01 §8：应评用户清单里有 {len(missing_label)} 个用户在 labels 里没有 0/1 标签，"
            f"第一个是 {missing_label[0]}；清单本来就是按『标签非空』生成的"
        )

    # ---- 前提 2、3：时间截止（02 §6）
    failures = premise_checks(candidate, reference, meta, view)
    verified = {r.side for r in comp.access if r.verified}
    if verified:
        # 读取记录通过核对的那一侧，截止期以记录为准（可见即已读，03§1.1 第 2 条），
        # `data_usage` 的职责只剩与记录对照——那一步启动器在训练结束时做过并签名记下。
        # 所以不再因为预测目录里没有 train_report.json 而判 missing_usage：产物按 03§1.1
        # 分目录，训练报告在训练那次的 `--out` 里，不在预测目录里。
        failures = [f for f in failures if not (f.kind == "missing_usage" and f.side in verified)]
    for r in comp.access:
        failures.extend(r.failures)
        comp.notes.extend(r.notes)
    comp.premise_failures = tuple(failures)
    cand_bad = [f for f in failures if f.side == "candidate"]
    ref_bad = [f for f in failures if f.side == "reference"]
    if cand_bad:
        comp.mode = "refused"
        return comp

    # ---- 指标
    y = labels.take(eval_users)
    comp.candidate_metrics = tuple(point_metrics(y, p.take(eval_users), eval_users) for p in cand_preds)
    comp.reference_metrics = tuple(point_metrics(y, p.take(eval_users), eval_users) for p in ref_preds)

    if ref_bad:
        comp.mode = "reference_only"
        comp.notes.append(
            "02 §6 前提 3：对照越界，以上指标标为参考。未来数据可能让对照变好，也可能因为"
            "分布漂移让它变差，偏差方向无法确定。要回答『候选是否优于这个对照』，必须把对照"
            "按同一截止期重训再比"
        )
        return comp

    # ---- 配对比较与判定
    comp.pairs = tuple(
        _pair_up(
            eval_users,
            labels,
            cand_preds,
            ref_preds,
            n_boot=n_boot,
            seed=seed,
            seeds_cand=candidate.seeds,
            seeds_ref=reference.seeds,
        )
    )
    degenerate = sum(p.n_degenerate for p in comp.pairs)
    if degenerate:
        comp.notes.append(
            f"配对 bootstrap 里有 {degenerate} 次重采样只抽到一类标签，已跳过（见 paired.py 的说明）"
        )

    ref_aucs = [m.auc for m in comp.reference_metrics]
    if len(ref_aucs) >= 2:
        sigma0 = sigma0_from(ref_aucs)
    else:
        sigma0 = 0.0
        comp.notes.append(
            "对照只有 1 个种子，σ₀ 算不出来，门槛退到地板 T = 0.003；"
            "按 02 §6.1 规则 1，结论一律是证据不足"
        )
    comp.judgement = judge(
        comp.pairs,
        sigma0,
        expect,
        n_seeds_cand=candidate.n_seeds or len(cand_preds),
        n_seeds_ref=reference.n_seeds or len(ref_preds),
    )
    return comp


def _diagnostic(
    comp: Comparison,
    labels: LabelSet,
    cand_preds: Sequence[PredictionSet],
    ref_preds: Sequence[PredictionSet],
) -> Comparison:
    """02 §2.3 排障口径：候选、对照、标签三方按 USER_ID 取交集。不登记、不判定。"""
    comp.mode = "diagnostic"
    shared = sorted(cand_preds[0].users & ref_preds[0].users & set(labels.labels.index))
    if not shared:
        raise ValueError("02 §2.3：三方交集为空")
    y = labels.take(shared)
    if len(np.unique(y)) < 2:
        raise ValueError("02 §2.3：交集里只有一类标签")
    comp.candidate_metrics = tuple(point_metrics(y, p.take(shared), shared) for p in cand_preds)
    comp.reference_metrics = tuple(point_metrics(y, p.take(shared), shared) for p in ref_preds)
    only_cand = len(cand_preds[0].users - ref_preds[0].users)
    only_ref = len(ref_preds[0].users - cand_preds[0].users)
    comp.notes.append(
        f"02 §2.3：交集 {len(shared)} 人；只在候选有预测的 {only_cand} 人，只在对照有的 {only_ref} 人。"
        " 排障模式不能登记，也不参与判定"
    )
    return comp
