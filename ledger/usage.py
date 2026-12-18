"""`data_usage` 由读数据的那条路自己登记（契约 03 §1、01 §9）。

03 §1 把填写 `data_usage` 交给人：「新仓的训练代码负责如实填写」。而 02 §6 说缺项等同
越界。靠人记得填，早晚漏一条，评测器拒判，而且很难查。

所以这一层把它做成结构上的不变量：**拿不到 `UsageLedger`，就拿不到 `PanelReader`。**
`train.py` 里没有别的构造 `PanelReader` 的路径（`tests/test_usage_ledger.py` 有一条静态
扫描在守这件事）。谁想绕过去，要么改代码被看见，要么 `train_report.json` 缺项、评测器
当场拒判。对 Agent 层尤其要紧：它提不出一个「读了但没登记」的试验。

三道闸门，都在这个文件里：

1. **`split == 'test'` 读标签直接抛错**（01 §8 规则 2）。这是 M3 的验收之一。
   `PanelReader` 自己不拦——评测器要读 test 标签、`predict` 要在 test 用户上打分，
   拦在那一层会把它们一起挡住。
2. **只认登记过的面板**（03 §1：只从显式传入的参数读取）。`register` 由入口在解析完
   `--panel` / `--pretrain-panel` 之后调用；没登记的面板，`open_*` 不给读。
3. **读特征的那条路不碰标签表**。`PanelReader` 一旦带上 `task`，`_select_users` 就会去
   读 labels 表，于是「读特征」能成为一条绕过闸门 1 的暗道。所以 `open_features` 把
   `task` 和 `split` 钉死为 `None`。

两处和契约文本不同，都是有意的：

- **`use` 枚举里没有 `early_stop`。** 03 §1 列了它，但按技术实现方案 审视（二），早停
  去掉了：固定训满 epoch、取最后权重。方案的原话是「让它从类型层面就不可能出现」。
  01 §8 规则 2 是*允许*在 train 里哈希切验证集，不是要求，所以这是改方案不改契约。
  验证集仍然切（报告里要有验证指标），但它和训练集同属一次 `finetune` 读取：同一个
  面板、同一个 `split`、同一个截止期，登记成一条。
- **`DataUse` 多一个 `dataset` 字段**（方案 问题说明 1）。跨数据集的 `cutoff` 不可比，
  评测器只在同一个 `dataset` 内比数值。契约改之前这是我们这边的暂行口径。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from panel_io.meta import PanelMeta
from panel_io.reader import PanelReader, UserFilter
from panel_io.tables import PanelSource, ParquetSource

#: 读特征的用途（01 §9：截止期取面板的 `feature_end`）。
#:
#: `inference` 不在 03 §1 的 `use` 枚举里，因为那个枚举是给 `train_report.json` 的
#: `data_usage` 用的，而 `predict` 不写 `data_usage`（03 §1 只要求它记最晚截止期）。
#: 它在这里是为了让 `predict` 的那次读取有个诚实的名字：`predict` 也只能通过账本拿
#: 读取器，总得说清自己读的是什么。`train` 从不用它。
FeatureUse = Literal["pretrain", "norm_stats", "inference"]

#: 读标签的用途（01 §9：截止期取该任务的 `available_at`）。
#: 只有 `finetune` 一项——`early_stop` 按 审视（二）去掉了，见本文件开头。
LabelUse = Literal["finetune"]

FEATURE_USES: tuple[str, ...] = ("pretrain", "norm_stats", "inference")

#: 只有这几个能出现在 `train_report.json` 的 `data_usage` 里（03 §1）。
TRAIN_USES: frozenset[str] = frozenset({"pretrain", "norm_stats", "finetune"})
LABEL_USES: tuple[str, ...] = ("finetune",)

#: 训练代码不得读的切分（01 §8 规则 2）。
FORBIDDEN_LABEL_SPLITS: tuple[str, ...] = ("test",)

#: `train_report.json` 里 `data_usage` 的文件名，`inherit` 从 `--init` 目录读它。
TRAIN_REPORT_FILE = "train_report.json"


class LedgerError(RuntimeError):
    """登记或读取违反了契约。错误文本带上是哪一条。"""


@dataclass(frozen=True)
class DataUse:
    """一条数据用途（03 §1 的 `data_usage` 列表项）。"""

    panel: str  # `<dataset>/<anchor>`
    use: str  # pretrain / norm_stats / finetune
    reads: str  # 'features' 或 'labels:<task>'
    cutoff: int  # 01 §9
    dataset: str  # 本仓扩展，问题说明 1：跨数据集的 cutoff 不可比
    split: str | None = None

    @property
    def key(self) -> tuple[str, str, str, int, str | None]:
        """去重用的身份。同一个面板、同一用途、同一截止期读两遍，登记一条。"""
        return (self.panel, self.use, self.reads, self.cutoff, self.split)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "panel": self.panel,
            "use": self.use,
            "reads": self.reads,
            "cutoff": self.cutoff,
            "dataset": self.dataset,
        }
        if self.split is not None:
            out["split"] = self.split
        return out


@dataclass(frozen=True)
class InheritedUse:
    """从 `--init` 继承的那一整份（03 §1 的 `from_init` 项、01 §9 第三行）。"""

    from_init: str
    data_usage: tuple[dict[str, Any], ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "from_init": self.from_init,
            "use": "inherited",
            "data_usage": [dict(d) for d in self.data_usage],
        }


@dataclass(frozen=True)
class UnsafeRead:
    """一次绕过账本的读取（方案 风险 1）。用过就在报告里盖戳，结果自己带着污点。"""

    path: str
    reason: str

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "reason": self.reason}


@dataclass
class _Registered:
    meta: PanelMeta
    source: PanelSource
    label: str  # 登记时的来源说明，报错时用来指回命令行参数


class UsageLedger:
    """所有面板读取都经过这里，于是每一次读都自己登记了。

    用法：入口解析完命令行之后，把每个面板 `register` 进来，之后只用 `open_features`
    和 `open_labels` 拿读取器。

        ledger = UsageLedger()
        meta = ledger.register(anchor_dir, role="--panel")
        reader = ledger.open_labels(meta, task="churn", use="finetune", split="train")
        report["data_usage"] = ledger.to_json()
    """

    def __init__(self, *, allow_unsafe_read: bool = False) -> None:
        self._panels: dict[str, _Registered] = {}
        self._uses: list[DataUse] = []
        self._inherited: list[InheritedUse] = []
        self._unsafe: list[UnsafeRead] = []
        self._reads: list[dict[str, Any]] = []
        self.allow_unsafe_read = allow_unsafe_read

    # ------------------------------------------------------------- 登记面板

    def register(
        self,
        anchor_dir: Path | None = None,
        *,
        role: str = "--panel",
        meta: PanelMeta | None = None,
        source: PanelSource | None = None,
    ) -> PanelMeta:
        """登记一个可读的面板，返回它的 `meta`。

        `anchor_dir` 是常规用法。`meta` + `source` 是给测试和内存面板用的同一条路，
        不额外开一个旁门：登记的动作一样，闸门也一样。
        """
        if meta is None or source is None:
            if anchor_dir is None:
                raise LedgerError("要么给 anchor_dir，要么同时给 meta 和 source")
            anchor_dir = Path(anchor_dir)
            if not anchor_dir.is_dir():
                raise LedgerError(f"03 §1：{role} 指向的 {anchor_dir} 不是目录")
            meta = PanelMeta.load(anchor_dir, allow_view=True)
            source = ParquetSource(anchor_dir)
        existing = self._panels.get(meta.panel_id)
        if existing is not None and existing.source is not source:
            raise LedgerError(
                f"面板 {meta.panel_id} 已经按 {existing.label} 登记过了，"
                f"不要用 {role} 再登记一次同名的另一份"
            )
        self._panels[meta.panel_id] = _Registered(meta=meta, source=source, label=role)
        return meta

    @property
    def registered(self) -> tuple[str, ...]:
        return tuple(sorted(self._panels))

    def source_of(self, meta: PanelMeta) -> PanelSource:
        """登记过的面板的数据源。入口用它跑 01 §10 的校验，不绕开账本另开一条读路径。"""
        return self._resolve(meta).source

    def _resolve(self, meta: PanelMeta) -> _Registered:
        entry = self._panels.get(meta.panel_id)
        if entry is None:
            raise LedgerError(
                f"03 §1：面板 {meta.panel_id} 没有登记过，不得读取。"
                f" 模型只能读 --panel / --pretrain-panel / --init 给出的数据；"
                f" 已登记的是 {list(self.registered)}"
            )
        if entry.meta != meta:
            raise LedgerError("01 §9：已登记面板的元数据不能替换")
        return entry

    # --------------------------------------------------------------- 读特征

    def open_features(
        self,
        meta: PanelMeta,
        use: FeatureUse,
        *,
        user_filter: UserFilter | None = None,
        batch_size: int = 256,
        seed: int = 0,
        shuffle: bool = False,
        pad_last: bool = True,
        column_chunks: int = 1,
    ) -> PanelReader:
        """只读特征。截止期取面板的 `feature_end`（01 §9）。

        `task` 和 `split` 不是参数：带上 `task` 的读取器会去读 labels 表，那就成了绕过
        标签闸门的一条暗道。要读标签就走 `open_labels`，在那里过闸。
        """
        if use not in FEATURE_USES:
            raise LedgerError(f"03 §1：读特征的 use 只能是 {FEATURE_USES}，得到 {use!r}")
        entry = self._resolve(meta)
        reader = PanelReader(
            None,
            meta,
            source=entry.source,
            task=None,
            split=None,
            user_filter=user_filter,
            batch_size=batch_size,
            seed=seed,
            shuffle=shuffle,
            pad_last=pad_last,
            column_chunks=column_chunks,
        )
        self._record(
            DataUse(
                panel=meta.panel_id,
                use=use,
                reads="features",
                cutoff=meta.feature_end,
                dataset=meta.dataset,
            ),
            reader,
        )
        return reader

    # --------------------------------------------------------------- 读标签

    def open_labels(
        self,
        meta: PanelMeta,
        task: str,
        use: LabelUse,
        split: str,
        *,
        auxiliary: tuple[str, ...] = (),
        user_filter: UserFilter | None = None,
        batch_size: int = 256,
        seed: int = 0,
        shuffle: bool = False,
        stream_order: str = "default",
        pad_last: bool = True,
        column_chunks: int = 1,
    ) -> PanelReader:
        """读某个任务某个切分的标签。截止期取该任务的 `available_at`（01 §9）。

        `split == 'test'` 直接抛错（01 §8 规则 2）。这是 M3 的验收之一。
        """
        if use not in LABEL_USES:
            raise LedgerError(
                f"03 §1：读标签的 use 只能是 {LABEL_USES}，得到 {use!r}。"
                " 早停按技术实现方案 审视（二）去掉了，所以没有 'early_stop' 这一项"
            )
        if split in FORBIDDEN_LABEL_SPLITS:
            raise LedgerError(
                f"01 §8 规则 2：不得读取 {split!r} 的标签。"
                " 训练代码只能读 split = 'train'；要在 train 里再切一份验证集，"
                " 按 user_id 的确定性哈希切（panel_io.hashing 的 'val_split' 用途）"
            )
        if split is None:
            raise LedgerError("01 §8 规则 2：读标签必须明确 split，不接受不限定的读取")
        if split != "train":
            raise LedgerError("01 §8 规则 2：只能读取 train 标签")
        entry = self._resolve(meta)
        if task not in meta.tasks:
            raise LedgerError(
                f"锚点 {meta.panel_id} 没有任务 {task!r}；有的是 {sorted(meta.tasks)}"
            )
        if task in auxiliary or len(set(auxiliary)) != len(auxiliary):
            raise LedgerError("01 §8：主辅任务不能重复")
        # 01 §9：每条样本以自己所属面板主任务的可用期为界。别的锚点发布的
        # 标签不能让本窗提前解禁。缺失或迟到的任务不读列、不记账、不产生梯度。
        limit = meta.tasks[task].available_at
        visible = tuple(
            name if name in meta.tasks and meta.tasks[name].available_at <= limit else None
            for name in auxiliary
        )
        reader = PanelReader(
            None,
            meta,
            source=entry.source,
            task=task,
            auxiliary=visible,
            split=split,
            user_filter=user_filter,
            batch_size=batch_size,
            seed=seed,
            shuffle=shuffle,
            stream_order=stream_order,
            pad_last=pad_last,
            column_chunks=column_chunks,
        )
        for name in (task, *visible):
            if name is not None:
                self._record(
                    DataUse(
                        panel=meta.panel_id, use=use, reads=f"labels:{name}",
                        cutoff=meta.tasks[name].available_at, dataset=meta.dataset, split=split,
                    ),
                    reader,
                )
        return reader

    # ----------------------------------------------------------------- 继承

    def inherit(self, init_dir: Path) -> InheritedUse:
        """把 `--init` 模型的整个 `data_usage` 原样挂进来（01 §9 第三行）。

        原样是关键：继承来的那一份不重新算截止期，也不合并进自己的列表，`from_init`
        那一项照抄。评测器按 02 §6 查的时候要能看出哪些截止期是继承来的。
        """
        init_dir = Path(init_dir)
        report = init_dir / TRAIN_REPORT_FILE
        if not report.is_file():
            raise LedgerError(
                f"03 §1：--init 指向的 {init_dir} 里没有 {TRAIN_REPORT_FILE}，"
                " 继承不到它登记的数据用途；02 §6 里缺项等同越界"
            )
        payload = json.loads(report.read_text(encoding="utf-8"))
        usage = payload.get("data_usage")
        if not isinstance(usage, list):
            raise LedgerError(f"03 §1：{report} 里没有 data_usage 列表")
        inherited = InheritedUse(from_init=str(init_dir), data_usage=tuple(usage))
        self._inherited.append(inherited)
        return inherited

    # ------------------------------------------------------- 绕过账本的读取

    def unsafe_read(self, path: Path | str, reason: str) -> None:
        """登记一次绕过账本的读取（方案 风险 1）。

        账本作为唯一读路径是有摩擦的：适配器调试、临时看一眼数据都得绕它走。所以留这个
        开关，但凡用过就在 `train_report.json` 里盖戳——结果自己带着污点，不靠人记。
        """
        if not self.allow_unsafe_read:
            raise LedgerError(
                "要绕过账本读数据，得显式打开 --unsafe-read。"
                " 用过之后 train_report.json 里会盖戳，这一次的结果不能用来晋级"
            )
        if not reason.strip():
            raise LedgerError("--unsafe-read 的每一次读取都要写明理由，戳上要看得出读了什么")
        self._unsafe.append(UnsafeRead(path=str(path), reason=reason.strip()))

    @property
    def unsafe_reads(self) -> tuple[UnsafeRead, ...]:
        return tuple(self._unsafe)

    # ----------------------------------------------------------------- 输出

    def _record(self, use: DataUse, reader: PanelReader) -> None:
        if all(use.key != existing.key for existing in self._uses):
            self._uses.append(use)
        self._reads.append(
            {
                "panel": use.panel,
                "use": use.use,
                "reads": use.reads,
                "split": use.split,
                "n_users": reader.n_users,
                "order_fingerprint": reader.order_fingerprint(),
            }
        )

    @property
    def uses(self) -> tuple[DataUse, ...]:
        return tuple(self._uses)

    @property
    def reads(self) -> tuple[dict[str, Any], ...]:
        """每一次实际读取，不去重。进报告的 `reads` 字段，用来对账。

        `data_usage` 是去重后的用途清单（契约格式），`reads` 是实际读了几次、每次多少
        用户、读取顺序的指纹（03 §3）。两者对不上就说明有读取没过账本。
        """
        return tuple(dict(r) for r in self._reads)

    def to_json(self) -> list[dict[str, Any]]:
        """03 §1 的 `data_usage`。顺序就是第一次读到的顺序。"""
        out = [u.to_json() for u in self._uses]
        out.extend(i.to_json() for i in self._inherited)
        return out

    def latest_cutoff(self) -> int | None:
        """自己登记的和继承来的里面最晚的截止期（`predict_report.json` 要这个）。"""
        cutoffs = [u.cutoff for u in self._uses]
        for inherited in self._inherited:
            cutoffs.extend(
                int(d["cutoff"]) for d in inherited.data_usage if isinstance(d.get("cutoff"), int)
            )
            for d in inherited.data_usage:
                nested = d.get("data_usage")
                if isinstance(nested, list):
                    cutoffs.extend(
                        int(n["cutoff"]) for n in nested if isinstance(n.get("cutoff"), int)
                    )
        return max(cutoffs) if cutoffs else None

    def stamp(self) -> dict[str, Any]:
        """报告里 `ledger` 那一段。`unsafe_read` 非空就是那个戳。"""
        return {
            "registered_panels": list(self.registered),
            "reads": list(self.reads),
            "unsafe_read": [u.to_json() for u in self._unsafe],
        }


def latest_cutoff_in(data_usage: Sequence[Mapping[str, Any]]) -> int | None:
    """从一份读进来的 `data_usage` 里取最晚截止期，含 `from_init` 的嵌套那一层。"""
    cutoffs: list[int] = []
    for item in data_usage:
        value = item.get("cutoff")
        if isinstance(value, int) and not isinstance(value, bool):
            cutoffs.append(value)
        nested = item.get("data_usage")
        if isinstance(nested, list):
            inner = latest_cutoff_in(nested)
            if inner is not None:
                cutoffs.append(inner)
    return max(cutoffs) if cutoffs else None
