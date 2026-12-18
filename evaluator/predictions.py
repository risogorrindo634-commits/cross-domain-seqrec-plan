"""预测文件与评测人群（契约 02 §1、§2）。

读入的几条规矩都很小，但每一条都对应一种真实事故：

- `USER_ID` 一律按字符串处理、去首尾空白、空 ID 剔除。数字型 ID 一旦被当成整数读，
  `007` 和 `7` 就成了同一个人，而且两边文件的类型往往不一样。
- 同一个 `USER_ID` 出现多次：取值都相同只保留第一条并记下重复行数；**取值不同直接
  报错，不做合并**。平均一下看起来无害，但那是在悄悄改候选的分数。
- 标签只保留 0 和 1，其他取值计数后剔除。
- 分数必须是 [0, 1] 内的有限数，否则直接报错。

正式比较的人群是固定清单（02 §2.2），不是三方交集。交集口径只在 `--diagnostic` 下用，
而且不能登记、不参与判定（02 §2.3）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from panel_io.meta import PanelMeta
from panel_io.tables import PanelSource

#: 覆盖报告里列出的缺失用户个数上限（02 §2.2）。
MISSING_EXAMPLES = 20


class PredictionError(ValueError):
    """预测文件读不进来。带上是 02 的哪一节。"""


@dataclass
class PredictionSet:
    """一个模型在一个任务上的分数。`scores` 以 `USER_ID` 字符串为索引。"""

    task: str
    scores: pd.Series
    source: str
    n_rows: int = 0
    n_duplicate_rows: int = 0
    n_empty_ids: int = 0

    @property
    def users(self) -> set[str]:
        return set(self.scores.index)

    def take(self, user_ids: list[str]) -> np.ndarray:
        """按给定顺序取分数。缺人就报错——覆盖检查应该在这之前拦住。"""
        missing = [u for u in user_ids if u not in self.scores.index]
        if missing:
            raise PredictionError(
                f"02 §2.2：{self.source} 缺 {len(missing)} 个应评用户，第一个是 {missing[0]}"
            )
        return self.scores.reindex(user_ids).to_numpy(dtype=np.float64)


def _result_files(path: Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise PredictionError(f"02 §1：{path} 既不是目录也不是文件")
    files = sorted(path.glob("result_*.csv"))
    if not files:
        raise PredictionError(f"02 §1：{path} 里没有 result_<i>.csv")
    return files


def load_predictions(path: Path, task: str) -> PredictionSet:
    """读 `result_<i>.csv`（或单个 CSV），按 02 §1、§2.1 清理。"""
    return _read_predictions(_result_files(path), task, path)


def _read_predictions(files, task, path):
    """02§1：本地文件与独立执行端传来的只读文件共用解析和校验。"""
    frames: list[pd.DataFrame] = []
    for f in files:
        frame = pd.read_csv(f, dtype={"USER_ID": str})
        if "USER_ID" not in frame.columns:
            raise PredictionError(f"02 §1：{f.name} 没有 USER_ID 列")
        if task not in frame.columns:
            raise PredictionError(
                f"02 §1：{f.name} 没有以任务名命名的分数列 {task!r}，有的是 {list(frame.columns)}"
            )
        frames.append(frame[["USER_ID", task]])
    raw = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    n_rows = len(raw)

    ids = raw["USER_ID"].astype(str).str.strip()
    empty = ids.eq("") | ids.isin(("nan", "None"))
    n_empty = int(empty.sum())
    raw = raw.loc[~empty].copy()
    raw["USER_ID"] = ids.loc[~empty]

    scores = pd.to_numeric(raw[task], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        n_bad = int((~np.isfinite(scores)).sum())
        raise PredictionError(f"02 §1：{path} 里有 {n_bad} 个非有限分数")
    out_of_range = (scores < 0.0) | (scores > 1.0)
    if out_of_range.any():
        bad = np.unique(scores[out_of_range])[:5]
        raise PredictionError(f"02 §1：分数必须在 [0, 1]，出现了 {bad}")
    raw[task] = scores

    duplicated = raw["USER_ID"].duplicated(keep=False)
    n_duplicate_rows = 0
    if duplicated.any():
        grouped = raw.loc[duplicated].groupby("USER_ID")[task].nunique()
        conflicting = grouped[grouped > 1]
        if len(conflicting):
            names = list(conflicting.index[:5])
            raise PredictionError(
                f"02 §2.1：这些 USER_ID 出现多次且取值不同，不做合并：{names}"
                f"（共 {len(conflicting)} 个）"
            )
        n_duplicate_rows = int(duplicated.sum() - raw.loc[duplicated, "USER_ID"].nunique())
        raw = raw.drop_duplicates(subset="USER_ID", keep="first")

    series = pd.Series(raw[task].to_numpy(dtype=np.float64), index=raw["USER_ID"].to_numpy(), name=task)
    return PredictionSet(
        task=task,
        scores=series,
        source=str(path),
        n_rows=n_rows,
        n_duplicate_rows=n_duplicate_rows,
        n_empty_ids=n_empty,
    )


@dataclass
class LabelSet:
    """评测用的标签。`labels` 以 `USER_ID` 为索引，只含 0 和 1。"""

    task: str
    labels: pd.Series
    n_dropped: int = 0

    def take(self, user_ids: list[str]) -> np.ndarray:
        return self.labels.reindex(user_ids).to_numpy(dtype=np.float64)


def load_labels(meta: PanelMeta, source: PanelSource, task: str) -> LabelSet:
    """从面板的 labels 表取某个任务的标签，按 02 §2.1 只保留 0 和 1。"""
    if task not in meta.tasks:
        raise PredictionError(f"锚点 {meta.panel_id} 没有任务 {task!r}")
    labels = source.labels()
    if labels is None:
        raise PredictionError(f"01 §4：锚点 {meta.panel_id} 没有 labels 表，没法评测")
    if task not in labels.columns:
        raise PredictionError(f"01 §8：labels 里没有任务列 {task!r}")
    ids = labels["user_id"].astype(str).str.strip()
    values = pd.to_numeric(labels[task], errors="coerce").to_numpy(dtype=np.float64)
    keep = np.isin(values, (0.0, 1.0))
    return LabelSet(
        task=task,
        labels=pd.Series(values[keep], index=ids.to_numpy()[keep], name=task),
        n_dropped=int((~keep).sum()),
    )


def load_eval_users(meta: PanelMeta, source: PanelSource, task: str) -> list[str]:
    """读应评用户清单，并核对 sha256 与 meta 一致（02 §2.2）。

    这里的哈希核对**不是**要求 1 去掉的那种：去掉的是 `contracts/` 的完整性核对，
    而这一条核对的是"评测人群还是当初固定的那一份"。清单一换，所有轮次的结论就不再
    回答同一个问题（01 §8），所以它必须留着。
    """
    spec = meta.tasks[task].eval_users
    frame = source.eval_users(task)
    if frame is None:
        raise PredictionError(f"01 §4：任务 {task} 没有应评用户清单（{spec.file}）")
    digest = source.eval_users_sha256(task)
    if digest is not None and digest != spec.sha256:
        raise PredictionError(
            f"02 §2.2：应评用户清单的 sha256 与 meta 不一致"
            f"（清单 {digest[:12]}…，meta {spec.sha256[:12]}…）。"
            " 清单在查看任何候选预测之前就该固定，之后不得修改（01 §8）"
        )
    users = [str(u).strip() for u in frame["user_id"]]
    if len(set(users)) != len(users):
        raise PredictionError(f"01 §8：任务 {task} 的应评用户清单里有重复用户")
    return users


@dataclass
class CoverageReport:
    """02 §2.2 的覆盖报告。不通过时只输出它，不算指标、不判定、不登记。"""

    n_eval_users: int
    missing_candidate: int
    missing_reference: int
    missing_positives: int
    missing_examples: list[str] = field(default_factory=list)
    extra_candidate: int = 0
    extra_reference: int = 0

    @property
    def ok(self) -> bool:
        return self.missing_candidate == 0 and self.missing_reference == 0

    def to_json(self) -> dict:
        return {
            "n_eval_users": self.n_eval_users,
            "missing_candidate": self.missing_candidate,
            "missing_reference": self.missing_reference,
            "missing_positives": self.missing_positives,
            "missing_examples": self.missing_examples,
            "extra_candidate": self.extra_candidate,
            "extra_reference": self.extra_reference,
            "ok": self.ok,
        }

    def summary(self) -> str:
        if self.ok:
            return f"覆盖通过：{self.n_eval_users} 个应评用户，双方都齐"
        return (
            f"02 §2.2 覆盖不通过：候选缺 {self.missing_candidate} 人、"
            f"对照缺 {self.missing_reference} 人，缺失用户中有 {self.missing_positives} 个正例"
        )


def check_coverage(
    eval_users: list[str],
    labels: LabelSet,
    candidate: PredictionSet,
    reference: PredictionSet,
) -> CoverageReport:
    """候选和对照都必须覆盖清单上的每一个用户（02 §2.2）。

    清单以外的预测忽略不计，只报告条数。
    """
    listed = set(eval_users)
    missing_cand = listed - candidate.users
    missing_ref = listed - reference.users
    missing = missing_cand | missing_ref
    pos = labels.labels.reindex(sorted(missing)).fillna(0.0) if missing else pd.Series(dtype="float64")
    return CoverageReport(
        n_eval_users=len(eval_users),
        missing_candidate=len(missing_cand),
        missing_reference=len(missing_ref),
        missing_positives=int(pos.sum()) if len(pos) else 0,
        missing_examples=sorted(missing)[:MISSING_EXAMPLES],
        extra_candidate=len(candidate.users - listed),
        extra_reference=len(reference.users - listed),
    )
