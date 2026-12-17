"""判定的三条前提（契约 02 §6）。

1. 覆盖检查通过（02 §2.2，在 `predictions.py`）。
2. **候选**的时间截止检查通过。
3. **对照**的时间截止检查通过。

第 2 条和第 3 条的后果不一样，这是 0.4 版专门改的：候选越界就拒绝判定；对照越界则
照常算指标、标为"参考"，但不给方向结论和问题结论，也不能用于晋级或入网。理由契约写
得很清楚——未来数据可能让对照变好，也可能因为分布漂移让它变差，偏差方向无法确定。

截止期按 01 §9 算：读特征取面板的 `feature_end`，读标签取该任务的 `available_at`，
`--init` 继承那个模型登记的全部截止期。两种口径的差别只有一条：内部口径允许用 e 这个
锚点自己 `train` 用户的标签。

有一处契约没规定，这里按技术实现方案的问题说明 1 定了暂行口径：**跨数据集的 `cutoff`
不可比**。Yambda 的周期 19 和 VK 的周期 19 没有任何关系，拿两个整数比大小是错的。
所以跨数据集的用途要自报它所属数据集的开发锚点（`source_dev_anchor_end`），按那个比；
没报就当缺项处理。这条要写进结果说明，等契约定了再换。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

from panel_io.meta import PanelMeta

View = Literal["oot", "internal"]

#: 03 §1 规定的 `use` 取值。
VALID_USES = ("pretrain", "norm_stats", "finetune", "early_stop", "inherited")


class PremiseError(ValueError):
    """前提检查本身没法做（报告缺失、格式不对）。"""


@dataclass(frozen=True)
class DataUse:
    """`train_report.json` 里 `data_usage` 的一项（03 §1）。"""

    panel: str
    use: str
    reads: str
    cutoff: int
    split: str | None = None
    #: 本仓扩展（问题说明 1）：这项用途属于哪个数据集。缺省从 `panel` 的前缀推。
    dataset: str | None = None
    #: 本仓扩展（问题说明 1）：跨数据集时，源域自身的开发锚点周期号。
    source_dev_anchor_end: int | None = None
    #: 继承链上的来源，只用于报告。
    inherited_from: str | None = None

    @property
    def dataset_name(self) -> str:
        if self.dataset:
            return self.dataset
        return self.panel.split("/")[0] if "/" in self.panel else self.panel

    def describe(self) -> str:
        bits = f"{self.panel} {self.use} reads={self.reads} cutoff={self.cutoff}"
        if self.split:
            bits += f" split={self.split}"
        if self.inherited_from:
            bits += f"（继承自 {self.inherited_from}）"
        return bits


def parse_data_usage(entries: Iterable[Mapping[str, Any]], *, _from: str | None = None) -> list[DataUse]:
    """把 `data_usage` 读成扁平的列表，`from_init` 的继承链一并展开（03 §1）。"""
    out: list[DataUse] = []
    for entry in entries:
        if "from_init" in entry:
            nested = entry.get("data_usage") or []
            if not isinstance(nested, list):
                raise PremiseError("03 §1：from_init 项里的 data_usage 必须是列表")
            out.extend(parse_data_usage(nested, _from=str(entry["from_init"])))
            continue
        missing = [k for k in ("panel", "use", "reads", "cutoff") if k not in entry]
        if missing:
            raise PremiseError(f"03 §1：data_usage 项缺字段 {missing}：{dict(entry)}")
        out.append(
            DataUse(
                panel=str(entry["panel"]),
                use=str(entry["use"]),
                reads=str(entry["reads"]),
                cutoff=int(entry["cutoff"]),
                split=None if entry.get("split") is None else str(entry["split"]),
                dataset=None if entry.get("dataset") is None else str(entry["dataset"]),
                source_dev_anchor_end=None
                if entry.get("source_dev_anchor_end") is None
                else int(entry["source_dev_anchor_end"]),
                inherited_from=_from,
            )
        )
    return out


@dataclass(frozen=True)
class PremiseFailure:
    """一条前提不满足。`kind` 决定后果：候选越界拒判，对照越界只出参考结果。"""

    kind: Literal[
        "missing_usage",
        "out_of_bounds",
        "bad_use",
        "incomparable_cutoff",
        # 以下四种来自读取记录的核对（02§6 前提 2，见 `evaluator/access.py`）
        "no_access_log",
        "bad_access_log",
        "label_in_inference",
        "self_report_mismatch",
    ]
    side: Literal["candidate", "reference"]
    detail: str

    def to_json(self) -> dict:
        return {"kind": self.kind, "side": self.side, "detail": self.detail}


@dataclass
class RunDir:
    """一个配置的一组种子。每个种子一个目录，里面有 `train_report.json` 和预测。

    契约没规定这层目录怎么摆（03 §1 只管 `train` 的 `--out`），所以这里定一个约定：

        <run_root>/seed_<i>/train_report.json
        <run_root>/seed_<i>/result_0.csv        或 predictions/result_*.csv

    `data_usage` 直接给也行，这样 02 §8 的前提样例不必落文件。
    """

    name: str
    seeds: tuple[int, ...] = ()
    usage: tuple[DataUse, ...] = ()
    #: 每个种子的预测路径，按 `seeds` 对齐。
    prediction_paths: tuple[Path, ...] = ()
    reports: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    @property
    def n_seeds(self) -> int:
        return len(self.seeds)


def _limit_for(use: DataUse, anchor: PanelMeta, view: View) -> tuple[int, str] | None:
    """这项用途的截止期上限，以及上限的来历。返回 None 表示这项被明确豁免。"""
    same_dataset = use.dataset_name == anchor.dataset
    if not same_dataset:
        if use.source_dev_anchor_end is None:
            return None  # 由调用方当作"不可比"处理
        return use.source_dev_anchor_end, "源域自身的开发锚点（本仓暂行口径，问题说明 1）"
    e = anchor.anchor_period
    if (
        view == "internal"
        and use.reads.startswith("labels:")
        and use.panel == anchor.panel_id
        and use.split == "train"
    ):
        return None  # 01 §9：内部口径允许 e 这个锚点自己 train 用户的标签
    return e, f"锚点 e = {e}"


def check_cutoffs(
    usage: Iterable[DataUse],
    anchor: PanelMeta,
    *,
    side: Literal["candidate", "reference"],
    view: View = "oot",
) -> list[PremiseFailure]:
    """按 01 §9 逐条检查数据用途的截止期（02 §6 前提 2、3）。

    `data_usage` 缺项与越界同样处理（03 §1 最后一句、02 §6）。
    """
    uses = list(usage)
    if not uses:
        return [
            PremiseFailure(
                "missing_usage",
                side,
                "03 §1：train_report.json 里没有 data_usage；按 02 §6，缺项与越界同样处理",
            )
        ]
    out: list[PremiseFailure] = []
    for use in uses:
        if use.use not in VALID_USES:
            out.append(
                PremiseFailure(
                    "bad_use",
                    side,
                    f"03 §1：use 只能是 {VALID_USES}，得到 {use.use!r}（{use.describe()}）",
                )
            )
        limit = _limit_for(use, anchor, view)
        if limit is None:
            if use.dataset_name != anchor.dataset:
                out.append(
                    PremiseFailure(
                        "incomparable_cutoff",
                        side,
                        f"问题说明 1：{use.describe()} 属于数据集 {use.dataset_name}，"
                        f"与评测锚点的 {anchor.dataset} 不是同一套周期号，cutoff 不可比；"
                        " 这项用途要登记 source_dev_anchor_end 才能检查",
                    )
                )
            continue
        cap, why = limit
        if use.cutoff > cap:
            out.append(
                PremiseFailure(
                    "out_of_bounds",
                    side,
                    f"01 §9：{use.describe()} 的截止期 {use.cutoff} 晚于{why} = {cap}"
                    + ("；预训练语料越过锚点在两种口径下都算违规" if use.use == "pretrain" else ""),
                )
            )
    return out


def premise_checks(
    cand: RunDir,
    ref: RunDir,
    anchor: PanelMeta,
    view: View = "oot",
) -> list[PremiseFailure]:
    """02 §6 的前提 2 和前提 3。前提 1（覆盖）在 `predictions.check_coverage`。"""
    return [
        *check_cutoffs(cand.usage, anchor, side="candidate", view=view),
        *check_cutoffs(ref.usage, anchor, side="reference", view=view),
    ]
