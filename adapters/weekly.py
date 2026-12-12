"""「用户 × 数据集周」中间表，以及读它时的截止期登记。

落地（`adapters.land`）把原始事件按周聚合成一张长表，每行一个（用户，周），只存用户在那周
**有事件**的行。出面板（`adapters.build_panel`）再按锚点切窗、补缺席行、改列名。

目录结构：

    <weekly_dir>/
      weekly.parquet        user_id, week, 各聚合列（原始尺度，未做 transform）
      weekly_meta.json      数据集名、列定义、周数、落地时的核对结果、来源清单的版本

**截止期怎么守。** 契约 03 §1 的 `data_usage` 管的是模型读了哪些**面板**；`UsageLedger`
的 API 也只认面板（`register` 要一个 `meta.json`）。适配器读的是面板之前的东西，接不进
那本账，于是这一层自己记一本小账：`WeeklyStore.read` 必须说明用途和要读的周区间，读完
登记一条。出面板时，`adapters.panel` 把「特征只读到 `feature_end`、标签只读标签窗口」写成
断言，再把这本账原样落进锚点目录的 `adapter_reads.json`，谁都能对账。面板写好以后，读回
那一遍走的就是 `UsageLedger` 本身。

这正是技术实现方案第六条问题说明说的那个空白：适配器侧的读取没有地方登记。这里先把
「读了哪几周」记下来；拟合产物（簇中心、阈值）的截止期走 meta 的 `fitted`，由 M5 填。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

WEEKLY_FILE = "weekly.parquet"
WEEKLY_META = "weekly_meta.json"
SECONDS_PER_WEEK = 7 * 24 * 3600

ReadPurpose = Literal["features", "population", "labels"]


class WeeklyError(RuntimeError):
    """中间表读写出错，或者一次读取越过了截止期。"""


@dataclass(frozen=True)
class WeeklyColumn:
    """中间表里的一列。`name` 是适配器内部的可读名，进面板时换成不透明编号（方案「面板构造」）。

    - `kind`：`numeric` 或 `enum`（01 §6）。
    - `transform`：进面板时做的变换，按 01 §5 声明在 meta 里。中间表存原始尺度。
    - `n_values`：enum 的取值个数；缺席行在面板里填 `n_values`（01 §6）。
    - `group`：本仓扩展的语义组（`ColumnSpec.group`），给按列编码分组用。
    """

    name: str
    kind: Literal["numeric", "enum"] = "numeric"
    transform: str = "none"
    n_values: int | None = None
    group: str | None = None
    note: str = ""


@dataclass
class WeeklyRead:
    """一次读取的登记。"""

    purpose: str
    first_week: int
    last_week: int
    columns: tuple[str, ...]
    why: str

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["columns"] = list(self.columns)
        return d


@dataclass
class WeeklyStore:
    """一份落好的中间表。只能用 `read` 取数据，取一次登记一次。"""

    root: Path
    meta: dict[str, Any]
    reads: list[WeeklyRead] = field(default_factory=list)

    # ------------------------------------------------------------- 打开

    @classmethod
    def open(cls, root: Path) -> "WeeklyStore":
        root = Path(root)
        meta_path = root / WEEKLY_META
        if not meta_path.is_file() or not (root / WEEKLY_FILE).is_file():
            raise WeeklyError(f"{root} 不是落好的中间表（缺 {WEEKLY_META} 或 {WEEKLY_FILE}）；先跑 adapters.land")
        return cls(root=root, meta=json.loads(meta_path.read_text(encoding="utf-8")))

    @property
    def dataset(self) -> str:
        return str(self.meta["dataset"])

    @property
    def n_weeks(self) -> int:
        return int(self.meta["n_weeks"])

    @property
    def columns(self) -> tuple[WeeklyColumn, ...]:
        return tuple(WeeklyColumn(**c) for c in self.meta["columns"])

    def column(self, name: str) -> WeeklyColumn:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    # ------------------------------------------------------------- 读

    def read(
        self,
        first_week: int,
        last_week: int,
        *,
        purpose: ReadPurpose,
        why: str,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """读 `first_week…last_week`（含两端）的行。区间越界直接报错，不截断。"""
        if not 0 <= first_week <= last_week < self.n_weeks:
            raise WeeklyError(
                f"{self.dataset} 只有周 0…{self.n_weeks - 1}，要读 {first_week}…{last_week}；"
                "锚点表排不下时要整体重排，不要让读取静默截断（方案「锚点排布」）"
            )
        names = list(columns) if columns is not None else [c.name for c in self.columns]
        unknown = sorted(set(names) - {c.name for c in self.columns})
        if unknown:
            raise WeeklyError(f"中间表里没有这些列：{unknown}")
        import pyarrow.parquet as pq

        table = pq.read_table(
            self.root / WEEKLY_FILE,
            columns=["user_id", "week", *names],
            filters=[("week", ">=", first_week), ("week", "<=", last_week)],
        )
        frame = table.to_pandas()
        self.reads.append(
            WeeklyRead(purpose=purpose, first_week=first_week, last_week=last_week, columns=tuple(names), why=why)
        )
        return frame

    def reads_json(self) -> list[dict[str, Any]]:
        return [r.to_json() for r in self.reads]


# ---------------------------------------------------------------- 写


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_store(
    root: Path,
    *,
    dataset: str,
    columns: Sequence[WeeklyColumn],
    frames: Sequence[pd.DataFrame],
    n_weeks: int,
    checks: dict[str, Any],
    source: dict[str, Any] | None,
) -> Path:
    """把若干块聚合结果拼成一张中间表落盘。

    每块是 `user_id, week, <列…>`，块与块之间不重叠（一个（用户，周）只在一块里）。拼完按
    `(user_id, week)` 排好再写，读的一方可以假定这个顺序。
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    names = [c.name for c in columns]
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["user_id", "week", *names])
    dup = frame.duplicated(["user_id", "week"])
    if dup.any():
        raise WeeklyError(f"聚合结果里有 {int(dup.sum())} 个重复的（用户，周）；分块边界没处理对")
    frame = frame.sort_values(["user_id", "week"], kind="stable").reset_index(drop=True)
    out = pd.DataFrame({"user_id": frame["user_id"].astype(str), "week": frame["week"].astype(np.int16)})
    for c in columns:
        out[c.name] = frame[c.name].astype(np.int16 if c.kind == "enum" else np.float32)
    bad = [c.name for c in columns if c.kind == "numeric" and not np.isfinite(out[c.name].to_numpy()).all()]
    if bad:
        raise WeeklyError(f"这些列出现了非有限值：{bad}；聚合公式有除零（01 §6 要求数值列全部有限）")
    # 按 (user_id, week) 排序写；读一个周区间靠 pyarrow 的过滤，几千万行以内一遍扫得完
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), root / WEEKLY_FILE, row_group_size=1_000_000)
    meta = {
        "dataset": dataset,
        "n_weeks": int(n_weeks),
        "n_rows": int(len(out)),
        "n_users": int(out["user_id"].nunique()),
        "columns": [asdict(c) for c in columns],
        "checks": checks,
        "source": source,
        "weekly_sha256": file_sha256(root / WEEKLY_FILE),
    }
    (root / WEEKLY_META).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return root


# ---------------------------------------------------------------- 两边共用的小件


def week_fingerprints(week: np.ndarray, keys: Sequence[np.ndarray], n_weeks: int) -> list[str]:
    """每周一个与行序无关的指纹，用来查「整周重复」（04 §6.2）。

    做法：每行的若干键拼成一个 64 位哈希，按周求和取模。两周逐行相同则指纹相同；只是行序
    不同也相同。哈希碰撞的概率在这个规模上可以忽略，而且只用来报警，不用来合并。
    """
    acc = np.zeros(n_weeks, dtype=np.uint64)
    cnt = np.zeros(n_weeks, dtype=np.int64)
    if len(week):
        h = np.full(len(week), np.uint64(0xCBF29CE484222325), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for k in keys:
                h ^= k.astype(np.uint64)
                h *= np.uint64(0x100000001B3)
                h ^= h >> np.uint64(29)
        np.add.at(acc, week, h)
        np.add.at(cnt, week, 1)
    return [f"{int(c)}:{int(a):016x}" for a, c in zip(acc, cnt)]


def merge_fingerprints(parts: Sequence[list[str]]) -> list[str]:
    """分块算的指纹合起来：行数相加，哈希和按 2^64 取模相加。"""
    if not parts:
        return []
    out = []
    for cols in zip(*parts):
        total_rows = 0
        total_hash = 0
        for item in cols:
            rows, hx = item.split(":")
            total_rows += int(rows)
            total_hash = (total_hash + int(hx, 16)) % (1 << 64)
        out.append(f"{total_rows}:{total_hash:016x}")
    return out


def duplicate_weeks(fingerprints: Sequence[str]) -> list[tuple[int, int]]:
    """指纹完全相同的周对。空周（0 行）不算。"""
    seen: dict[str, int] = {}
    dups: list[tuple[int, int]] = []
    for w, fp in enumerate(fingerprints):
        if fp.startswith("0:"):
            continue
        if fp in seen:
            dups.append((seen[fp], w))
        else:
            seen[fp] = w
    return dups


def user_key(ids: np.ndarray) -> np.ndarray:
    """数值用户 ID → 定宽十位字符串。uint32 最多十位，补零后字符串序就是数值序，
    01 §6 要求 features 按 `user_id` 排序，这样两种排序不会打架。"""
    return np.char.zfill(np.asarray(ids, dtype=np.uint64).astype(str), 10).astype(object)


def shares(codes: np.ndarray, group_index: np.ndarray, n_groups: int, n_codes: int) -> np.ndarray:
    """每组里各个取值的占比，形状 `(n_groups, n_codes)`。超出 `0…n_codes−1` 的取值归到最后一格。"""
    codes = np.clip(np.asarray(codes, dtype=np.int64), 0, n_codes - 1)
    counts = np.zeros((n_groups, n_codes), dtype=np.float64)
    np.add.at(counts, (group_index, codes), 1.0)
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)


def argmax_code(share_matrix: np.ndarray) -> np.ndarray:
    """占比最高的取值；并列取编号小的（`argmax` 的定义），保证确定性。"""
    return share_matrix.argmax(axis=1).astype(np.int16)
