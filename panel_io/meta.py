"""`meta.json` 的内存表示（契约 01 §5）。

这里把 `meta.json` 读成不可变对象，计算结构指纹，并在读取时拒绝结构性错误
（缺字段、取值不在枚举里、列名重复）。**跨字段的一致性检查不在这里**，在
`panel_io/validate.py`：那一层要能逐条报出"违反 01 的哪一条"，而这一层只要读得进来。

两处本仓扩展，都来自技术实现方案，不是契约里的字段：

- `ColumnSpec.group`：跨域共享的语义组，给按列编码分组用。
- `PanelMeta.split_source` 与 `PanelMeta.fitted`：问题说明 3 和问题说明 6。
  桥数据集的 `split` 是适配器造的（01 §8 规则 1 在外网做不到），要如实登记；
  适配器侧的拟合产物（簇中心、标签阈值、分位数分段点）有自己的截止期，契约里没有
  地方登记它，先登记在这里，`validate` 就能把它从约定变成校验项。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

ColumnKind = Literal["numeric", "enum", "hist_label"]
Transform = Literal["none", "log1p", "signed_log1p"]
Negatives = Literal["explicit", "complement_of_list"]
EvalUsersSource = Literal["all_test_labeled", "reference_covered"]
BackfillAction = Literal["dropped", "replaced"]
PeriodUnit = Literal["day", "week", "month"]

#: 01 §4 规定的目录结构。
FEATURES_DIR = "features"
STATIC_FILE = "static.parquet"
LABELS_FILE = "labels.parquet"
EVAL_USERS_DIR = "eval_users"
META_FILE = "meta.json"


class MetaError(ValueError):
    """`meta.json` 读不进来。带上是 01 的哪一节。"""


def _require(d: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise MetaError(f"01 §5：{where} 缺字段 {key!r}")
    return d[key]


def _enum(value: Any, allowed: tuple[str, ...], where: str) -> str:
    if value not in allowed:
        raise MetaError(f"01 §5：{where} 取值 {value!r} 不在 {allowed} 里")
    return str(value)


def _int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MetaError(f"01 §5：{where} 必须是整数，得到 {value!r}")
    return value


@dataclass(frozen=True)
class ColumnSpec:
    """一个周期列（`c_*` 数值、`c_*` 枚举或 `h_*` 历史标签）。"""

    name: str
    kind: ColumnKind
    transform: str | None = None
    n_values: int | None = None
    window: int | None = None
    reveal_lag: int | None = None
    negatives: str | None = None
    group: str | None = None  # 本仓扩展

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "ColumnSpec":
        name = str(_require(d, "name", "columns[]"))
        kind = _enum(_require(d, "kind", f"columns[{name}]"), ("numeric", "enum", "hist_label"), f"columns[{name}].kind")
        spec = cls(
            name=name,
            kind=kind,  # type: ignore[arg-type]
            transform=d.get("transform"),
            n_values=None if d.get("n_values") is None else _int(d["n_values"], f"columns[{name}].n_values"),
            window=None if d.get("window") is None else _int(d["window"], f"columns[{name}].window"),
            reveal_lag=None
            if d.get("reveal_lag") is None
            else _int(d["reveal_lag"], f"columns[{name}].reveal_lag"),
            negatives=d.get("negatives"),
            group=d.get("group"),
        )
        if spec.kind == "numeric" and spec.transform is not None:
            _enum(spec.transform, ("none", "log1p", "signed_log1p"), f"columns[{name}].transform")
        if spec.kind == "enum" and spec.n_values is None:
            raise MetaError(f"01 §5：enum 列 {name} 必须给 n_values")
        if spec.kind == "hist_label":
            if spec.window is None or spec.reveal_lag is None:
                raise MetaError(f"01 §5：hist_label 列 {name} 必须给 window 和 reveal_lag")
            if spec.negatives is not None:
                _enum(spec.negatives, ("explicit", "complement_of_list"), f"columns[{name}].negatives")
        return spec


@dataclass(frozen=True)
class StaticSpec:
    """一个静态列（`s_*`）。`available_at` 是这一列取值的可用期（01 §5）。"""

    name: str
    kind: Literal["numeric", "enum"]
    available_at: int
    transform: str | None = None
    n_values: int | None = None

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "StaticSpec":
        name = str(_require(d, "name", "static[]"))
        kind = _enum(_require(d, "kind", f"static[{name}]"), ("numeric", "enum"), f"static[{name}].kind")
        spec = cls(
            name=name,
            kind=kind,  # type: ignore[arg-type]
            available_at=_int(_require(d, "available_at", f"static[{name}]"), f"static[{name}].available_at"),
            transform=d.get("transform"),
            n_values=None if d.get("n_values") is None else _int(d["n_values"], f"static[{name}].n_values"),
        )
        if spec.kind == "enum" and spec.n_values is None:
            raise MetaError(f"01 §5：静态 enum 列 {name} 必须给 n_values")
        return spec


@dataclass(frozen=True)
class BackfillNote:
    """一条回填列的处理记录（01 §3.1）。`source_index` 是适配器内部编号，不是字段名。"""

    source_index: int
    action: BackfillAction

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "BackfillNote":
        return cls(
            source_index=_int(_require(d, "source_index", "backfilled[]"), "backfilled[].source_index"),
            action=_enum(_require(d, "action", "backfilled[]"), ("dropped", "replaced"), "backfilled[].action"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class EvalUsersSpec:
    """应评用户清单的登记项（01 §8）。清单一旦固定，任何一轮评测都不得改。"""

    file: str
    source: EvalUsersSource
    n: int
    sha256: str
    excluded: int = 0
    excluded_positives: int = 0

    @classmethod
    def from_json(cls, d: Mapping[str, Any], task: str) -> "EvalUsersSpec":
        where = f"tasks[{task}].eval_users"
        return cls(
            file=str(_require(d, "file", where)),
            source=_enum(  # type: ignore[arg-type]
                _require(d, "source", where), ("all_test_labeled", "reference_covered"), f"{where}.source"
            ),
            n=_int(_require(d, "n", where), f"{where}.n"),
            sha256=str(_require(d, "sha256", where)),
            excluded=_int(d.get("excluded", 0), f"{where}.excluded"),
            excluded_positives=_int(d.get("excluded_positives", 0), f"{where}.excluded_positives"),
        )


@dataclass(frozen=True)
class TaskSpec:
    """一个任务（01 §5）。`available_at` 是标签可用期，评测器按它查截止期。"""

    name: str
    label_start: int
    label_end: int
    available_at: int
    eval_users: EvalUsersSpec | None
    n_population: int | None = None
    positive_rate: float | None = None

    @classmethod
    def from_json(cls, d: Mapping[str, Any], *, projected=False) -> "TaskSpec":
        name = str(_require(d, "name", "tasks[]"))
        return cls(
            name=name,
            label_start=_int(_require(d, "label_start", f"tasks[{name}]"), f"tasks[{name}].label_start"),
            label_end=_int(_require(d, "label_end", f"tasks[{name}]"), f"tasks[{name}].label_end"),
            available_at=_int(_require(d, "available_at", f"tasks[{name}]"), f"tasks[{name}].available_at"),
            eval_users=None if projected else EvalUsersSpec.from_json(_require(d, "eval_users", f"tasks[{name}]"), name),
            n_population=None
            if d.get("n_population") is None
            else _int(d["n_population"], f"tasks[{name}].n_population"),
            positive_rate=None if d.get("positive_rate") is None else float(d["positive_rate"]),
        )


@dataclass(frozen=True)
class FittedArtifact:
    """适配器侧的一个拟合产物（本仓扩展，问题说明 6）。

    `max_period` 是拟合用到的最晚数据集周期号。簇中心、标签阈值、分位数分段点都算。
    `validate` 检查它不晚于本锚点的 `feature_end`——一个在周期 0–16 上拟合的簇中心
    用在锚点 12 上就是未来信息，而 `train_report.json` 看起来会完全干净。
    """

    name: str
    max_period: int
    sha256: str | None = None

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "FittedArtifact":
        name = str(_require(d, "name", "fitted[]"))
        return cls(
            name=name,
            max_period=_int(_require(d, "max_period", f"fitted[{name}]"), f"fitted[{name}].max_period"),
            sha256=None if d.get("sha256") is None else str(d["sha256"]),
        )


@dataclass(frozen=True)
class PanelMeta:
    """一个锚点目录的 `meta.json`。"""

    contract_version: str
    dataset: str
    anchor: str
    period_unit: PeriodUnit
    n_periods: int
    feature_start: int
    feature_end: int
    columns: tuple[ColumnSpec, ...]
    static: tuple[StaticSpec, ...] = ()
    backfilled: tuple[BackfillNote, ...] = ()
    tasks: Mapping[str, TaskSpec] = field(default_factory=dict)
    split_source: str = "provider"  # 本仓扩展，问题说明 3：桥上填 'adapter'
    fitted: tuple[FittedArtifact, ...] = ()  # 本仓扩展，问题说明 6
    #: `backfilled` 这个键在 meta 里到底有没有出现。01 §10 要求"已填写"，
    #: 空列表合法、整个键缺失不合法，所以这两种情况必须分得开。
    has_backfilled_key: bool = True
    # 01§5：只在采用新投影协议的面板校验版本，保留旧面板缺省值。
    schema_version: str | None = None

    # --------------------------------------------------------------- 派生量

    @property
    def panel_id(self) -> str:
        """`<dataset>/<anchor>`，就是 `data_usage` 里 `panel` 字段的写法（03 §1）。"""
        return f"{self.dataset}/{self.anchor}"

    @property
    def anchor_period(self) -> int:
        """锚点周期 e。01 §5：`feature_end` 就是锚点周期。"""
        return self.feature_end

    def period_number(self, period: int) -> int:
        """面板内的 `period`（0…P−1）换成数据集周期号 g。"""
        return self.feature_start + period

    def columns_of(self, kind: ColumnKind) -> tuple[ColumnSpec, ...]:
        return tuple(c for c in self.columns if c.kind == kind)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    def column(self, name: str) -> ColumnSpec:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    # ----------------------------------------------------------------- 读入

    @classmethod
    def from_json(cls, d: Mapping[str, Any], *, projected=False) -> "PanelMeta":
        columns = tuple(ColumnSpec.from_json(c) for c in _require(d, "columns", "meta"))
        names = [c.name for c in columns]
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise MetaError(f"01 §5：columns 里有重复列名 {dup}")
        statics = tuple(StaticSpec.from_json(s) for s in d.get("static", []))
        static_names = [s.name for s in statics]
        if len(set(static_names)) != len(static_names):
            raise MetaError("01 §5：static 里有重复列名")
        tasks_json = d.get("tasks", [])
        if isinstance(tasks_json, Mapping):  # 容一下按名字组织的写法
            tasks_json = [{**v, "name": k} for k, v in tasks_json.items()]
        if projected and (not tasks_json or any(set(t) != {"name", "label_start", "label_end", "available_at"}
                                                for t in tasks_json)):
            raise MetaError("01§5：受限视图不得携带任务统计或标签摘要")
        tasks = tuple(TaskSpec.from_json(t, projected=projected) for t in tasks_json)
        task_names = [t.name for t in tasks]
        if len(set(task_names)) != len(task_names):
            raise MetaError("01 §5：tasks 里有重复任务名")
        return cls(
            contract_version=str(_require(d, "contract_version", "meta")),
            dataset=str(_require(d, "dataset", "meta")),
            anchor=str(_require(d, "anchor", "meta")),
            period_unit=_enum(  # type: ignore[arg-type]
                _require(d, "period_unit", "meta"), ("day", "week", "month"), "meta.period_unit"
            ),
            n_periods=_int(_require(d, "n_periods", "meta"), "meta.n_periods"),
            feature_start=_int(_require(d, "feature_start", "meta"), "meta.feature_start"),
            feature_end=_int(_require(d, "feature_end", "meta"), "meta.feature_end"),
            columns=columns,
            static=statics,
            backfilled=tuple(BackfillNote.from_json(b) for b in d.get("backfilled", [])),
            tasks={t.name: t for t in tasks},
            split_source=str(d.get("split_source", "provider")),
            fitted=tuple(FittedArtifact.from_json(f) for f in d.get("fitted", [])),
            has_backfilled_key="backfilled" in d,
            schema_version=d.get("schema_version"),
        )

    @classmethod
    def load(cls, anchor_dir: Path, *, allow_view=False) -> "PanelMeta":
        path = Path(anchor_dir) / META_FILE
        if not path.is_file():
            raise MetaError(f"01 §4：{path} 不存在")
        data = json.loads(path.read_text(encoding="utf-8"))
        # 01§5：只有模型入口与启动器允许加载投影。完整面板始终强制登记名单。
        projected = (allow_view and data.get("dataset") == "yambda_5b"
                     and data.get("contract_version") == "1.1" and data.get("schema_version") == "panel-2"
                     and (path.parent / "receipt.json").is_file())
        return cls.from_json(data, projected=projected)


def meta_fingerprint(meta: PanelMeta) -> str:
    """面板的结构指纹：列定义、窗口长度、静态列。

    进 `config.json`。一份权重是按某一组列、某个窗口长度训出来的，拿到列定义不同的面板上
    装回去，形状对得上也不该用——这个指纹就是用来当场发现这件事的。
    """
    h = hashlib.sha256()
    h.update(f"P={meta.n_periods}|unit={meta.period_unit}".encode())
    # 冻结向量的坐标系必须跨训练、预测完全一致，列名相同不足以保证这一点。
    from panel_io import taste
    if taste.is_development_layout(meta) or any(c.group == taste.GROUP for c in meta.columns):
        h.update(taste.check_frozen(meta).encode())
    if any(c.group == "日曲目" for c in meta.columns):
        from panel_io.item_context import check_context
        h.update(check_context(meta).encode())
    for c in meta.columns:
        h.update(f"\n{c.name}|{c.kind}|{c.transform}|{c.n_values}|{c.window}|{c.reveal_lag}|{c.group}".encode())
    for s in meta.static:
        h.update(f"\ns:{s.name}|{s.kind}|{s.n_values}".encode())
    return h.hexdigest()
