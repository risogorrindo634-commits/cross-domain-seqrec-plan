"""按用户成批读面板。批的形状就是模型的输入契约。

两处和技术实现方案不同，都是有意的，写在这里备查：

- **批里是 numpy 数组，不是 torch 张量。** 方案里 `PanelBatch` 的字段标的是 `Tensor`。
  真要在这一层造张量，`panel_io` 就得 import torch，于是校验器和评测器在没有 torch 的
  机器上都跑不起来——而 M1、M2 的全部价值就在于它们不需要 torch、不需要数据、不需要
  昇腾卡。所以转张量放在模型层的入口（M4），形状和字段名一字不改。
- **`present` 一定在批里**（审视（三））。`present = 0` 的行上数值列是 0、枚举列是保留
  编码，模型分不清"这一期真的是 0"和"这一期没有记录"，除非把 `present` 本身喂进去。

`pad_mask` 是为昇腾定形准备的：NPU 上变长批会反复触发重新编译，所以最后一批补齐到
`batch_size`，补位行用 `pad_mask = 0` 标出来，不参与 loss 也不参与指标。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, NamedTuple, Sequence

import numpy as np
import pandas as pd

from panel_io.hashing import Purpose, keep_fraction
from panel_io.meta import PanelMeta
from panel_io.tables import PanelSource, ParquetSource


def chunk_slices(n: int, chunks: int) -> list[slice]:
    """把长度 `n` 的一根轴切成 `chunks` 段，尽量均分。空轴返回一段空切片。

    这是**全仓唯一一份**列轴切法（方案第 216 行：`PanelReader` 和
    `ColumnTemporalEncoder` 都要接 `column_chunks`）。模型层按自己的轴调它，但调的是同
    一个函数——两层各写一遍，迟早切出两种，于是分块与不分块的消融结果不可比。
    """
    if chunks <= 0:
        raise ValueError("chunks 必须是正数")
    if chunks <= 1 or n <= 0:
        return [slice(0, max(n, 0))]
    edges = np.linspace(0, n, chunks + 1).round().astype(int)
    out = [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    return out or [slice(0, n)]


class PanelBatch(NamedTuple):
    """一批用户。B 是批大小，P 是窗口长度，C* 是各类列数。"""

    user_id: np.ndarray  # (B,) str
    numeric: np.ndarray  # (B, P, Cn) float32
    enum: np.ndarray  # (B, P, Ce) int64
    hist_value: np.ndarray  # (B, P, Ch) float32，空值填 0
    hist_known: np.ndarray  # (B, P, Ch) float32，0/1
    present: np.ndarray  # (B, P, 1) float32
    static_num: np.ndarray  # (B, Sn) float32
    static_enum: np.ndarray  # (B, Se) int64
    label: np.ndarray | None  # (B,) 或 (B, 1 + 辅助任务数)，主任务在首列
    pad_mask: np.ndarray  # (B,) float32，1 = 真实用户，0 = 补位

    @property
    def batch_size(self) -> int:
        return int(self.pad_mask.shape[0])

    @property
    def n_real(self) -> int:
        return int(self.pad_mask.sum())


@dataclass(frozen=True)
class UserFilter:
    """低资源阶梯的子采样。嵌套：1% ⊂ 10% ⊂ 100%（见 panel_io/hashing.py）。

    `complement = True` 取补集，用来切验证集的另一半（01 §8 规则 2 允许在 `train` 里按
    `user_id` 的确定性哈希再切一份验证集）。两个读取器——`fraction = f` 和同样的
    `fraction = f` 加 `complement = True`——正好把人群分成不重不漏的两份。
    """

    fraction: float = 1.0
    purpose: Purpose = "ladder"
    extra_salt: str = ""
    complement: bool = False
    eligible: frozenset[str] | None = None

    def keep(self, user_id: str) -> bool:
        if self.eligible is not None and user_id not in self.eligible:
            return False
        inside = keep_fraction(user_id, self.fraction, self.purpose, extra_salt=self.extra_salt)
        return (not inside) if self.complement else inside


class PanelReader:
    """一个锚点、一个任务、一个切分上的批迭代器。

    注意：这里**不**拦 `split = 'test'`。01 §8 规则 2 禁止的是模型读 test 标签，而
    评测器要读、`predict` 要在 test 用户上打分。那道闸门在 M3 的 `UsageLedger` 上：
    拿不到 `UsageLedger` 就拿不到 `PanelReader`，而 `UsageLedger.open_labels` 对
    `split == 'test'` 直接抛错。放在这里会把评测器也一起挡住。
    """

    def __init__(
        self,
        anchor_dir: Path | None,
        meta: PanelMeta,
        *,
        source: PanelSource | None = None,
        task: str | None = None,
        auxiliary: tuple[str | None, ...] = (),
        split: str | None = None,
        user_filter: UserFilter | None = None,
        batch_size: int = 256,
        seed: int = 0,
        shuffle: bool = False,
        pad_last: bool = True,
        column_chunks: int = 1,
    ) -> None:
        if source is None:
            if anchor_dir is None:
                raise ValueError("要么给 anchor_dir，要么给 source")
            source = ParquetSource(Path(anchor_dir))
        if task is not None and task not in meta.tasks:
            raise KeyError(f"锚点 {meta.panel_id} 没有任务 {task!r}；有的是 {sorted(meta.tasks)}")
        if auxiliary and (task is None or split != "train"):
            raise ValueError("01 §8 规则 2：辅助任务必须跟随主任务的训练切分")
        if batch_size <= 0:
            raise ValueError("batch_size 必须是正数")
        if column_chunks <= 0:
            raise ValueError("column_chunks 必须是正数")

        self.meta = meta
        self.source = source
        self.task = task
        self.auxiliary = auxiliary
        self.split = split
        self.user_filter = user_filter
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.pad_last = pad_last
        self.column_chunks = column_chunks

        self._numeric = meta.columns_of("numeric")
        self._enum = meta.columns_of("enum")
        self._hist = meta.columns_of("hist_label")
        self._static_num = tuple(s for s in meta.static if s.kind == "numeric")
        self._static_enum = tuple(s for s in meta.static if s.kind == "enum")

        self._users = self._select_users()
        self._order = self._order_users()
        self._tables = self._build_tables()

    # ------------------------------------------------------------- 选用户

    def _labels(self):
        if self.task is None and self.split is None:
            return None
        if self.split == "train" and isinstance(self.source, ParquetSource):
            tasks = tuple(name for name in (self.task, *self.auxiliary) if name is not None)
            return self.source.training_labels(tasks)
        return self.source.labels()

    def _select_users(self) -> list[str]:
        features = self.source.features()
        users = pd.unique(features["user_id"].astype(str))
        keep = set(users)
        labels = self._labels()
        if self.split is not None:
            if labels is None:
                raise ValueError(f"要按 split = {self.split!r} 读，但这个锚点没有 labels 表")
            keep &= set(labels.loc[labels["split"].astype(str) == self.split, "user_id"].astype(str))
        if self.task is not None:
            if labels is None:
                raise ValueError(f"要读任务 {self.task!r} 的标签，但这个锚点没有 labels 表")
            in_population = labels[self.task].notna().to_numpy()
            keep &= set(labels.loc[in_population, "user_id"].astype(str))
        if self.user_filter is not None:
            keep = {u for u in keep if self.user_filter.keep(u)}
        return [u for u in users if u in keep]

    def _order_users(self) -> list[str]:
        if not self.shuffle:
            return list(self._users)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(self._users))
        return [self._users[i] for i in idx]

    # --------------------------------------------------------------- 取数

    def _build_tables(self) -> dict[str, np.ndarray]:
        """把长表按 (user, period) 摊成稠密数组，一次做完，之后只切片。

        真实规模下这里要换成按分片流式读（03 §4.1：数据按分片流式读，不得一次性全部
        装入）。合成面板和单测的规模下，一次摊开更简单也更快。
        """
        features = self.source.features()
        features = features[features["user_id"].astype(str).isin(set(self._order))]
        features = features.sort_values(["user_id", "period"], kind="stable")
        users_sorted = list(pd.unique(features["user_id"].astype(str)))
        row_of = {u: i for i, u in enumerate(users_sorted)}
        n_users, P = len(users_sorted), self.meta.n_periods

        def dense(names: Sequence[str], dtype, fill) -> np.ndarray:
            out = np.full((n_users, P, len(names)), fill, dtype=dtype)
            if not names:
                return out
            values = features[list(names)].to_numpy(dtype="float64", na_value=np.nan)
            rows = features["user_id"].astype(str).map(row_of).to_numpy()
            cols = features["period"].to_numpy()
            out[rows, cols, :] = values.astype(dtype) if dtype != np.int64 else values
            return out

        present = np.zeros((n_users, P, 1), dtype=np.float32)
        rows = features["user_id"].astype(str).map(row_of).to_numpy()
        cols = features["period"].to_numpy()
        present[rows, cols, 0] = features["present"].to_numpy().astype(np.float32)

        numeric = dense([c.name for c in self._numeric], np.float32, 0.0)
        hist_raw = dense([c.name for c in self._hist], np.float32, np.nan)
        enum_raw = dense([c.name for c in self._enum], np.float64, np.nan)
        # 枚举列：缺行按保留编码 n_values 填（01 §6），再转 int64
        enum = np.empty_like(enum_raw, dtype=np.int64)
        for j, col in enumerate(self._enum):
            reserved = float(col.n_values or 0)
            enum[:, :, j] = np.nan_to_num(enum_raw[:, :, j], nan=reserved).astype(np.int64)

        hist_known = (~np.isnan(hist_raw)).astype(np.float32)
        hist_value = np.nan_to_num(hist_raw, nan=0.0).astype(np.float32)

        static = self.source.static()
        static_num = np.zeros((n_users, len(self._static_num)), dtype=np.float32)
        static_enum = np.zeros((n_users, len(self._static_enum)), dtype=np.int64)
        if static is not None and (self._static_num or self._static_enum):
            s = static[static["user_id"].astype(str).isin(set(users_sorted))].copy()
            s["_row"] = s["user_id"].astype(str).map(row_of)
            s = s.sort_values("_row")
            if self._static_num:
                static_num = s[[c.name for c in self._static_num]].to_numpy(dtype=np.float32)
            if self._static_enum:
                static_enum = s[[c.name for c in self._static_enum]].to_numpy(dtype=np.int64)

        label = None
        if self.task is not None:
            labels = self._labels()
            assert labels is not None
            lab = labels[labels["user_id"].astype(str).isin(set(users_sorted))].copy()
            lab["_row"] = lab["user_id"].astype(str).map(row_of)
            lab = lab.sort_values("_row")
            label = lab[self.task].to_numpy(dtype="float64", na_value=np.nan).astype(np.float32)
            if self.auxiliary:
                # 01 §9：按本锚点登记的任务读列。不可见任务不取值，保留固定头位置。
                label = np.column_stack([label] + [
                    np.full_like(label, np.nan) if name is None
                    else lab[name].to_numpy(dtype=np.float32, na_value=np.nan)
                    for name in self.auxiliary
                ])

        return {
            "users": np.array(users_sorted, dtype=object),
            "row_of": row_of,  # type: ignore[dict-item]
            "numeric": numeric,
            "enum": enum,
            "hist_value": hist_value,
            "hist_known": hist_known,
            "present": present,
            "static_num": static_num,
            "static_enum": static_enum,
            "label": label,  # type: ignore[dict-item]
        }

    # --------------------------------------------------------------- 迭代

    @property
    def selected_users(self) -> frozenset[str]:
        """只返回已通过切分和任务过滤的用户，供 01 §9 统计量拟合复用。"""
        return frozenset(self._users)

    @property
    def n_users(self) -> int:
        return len(self._order)

    def column_chunk_slices(self) -> list[slice]:
        """数值列轴的分块。模型层（M4）按这个切，读取器只负责给出唯一一份定义。

        700 列宽表上 `(B, P, C, d_col)` 的中间量按方案估约 2.4 GB，所以分块是必须的；
        两层各算一遍迟早会算出两种切法，于是消融结果不可比。切法本身在 `chunk_slices`
        里，模型层（`model/encoder.py`）调的是同一个函数。
        """
        return chunk_slices(len(self._numeric), self.column_chunks)

    def order_fingerprint(self) -> str:
        """读取顺序的指纹，进 `train_report.json`（03 §3：读取顺序由种子决定并写入报告）。"""
        h = hashlib.sha256()
        h.update(f"{self.meta.panel_id}|{self.task}|{self.split}|{self.batch_size}|{self.seed}".encode())
        h.update(f"|shuffle={int(self.shuffle)}|pad_last={int(self.pad_last)}".encode())
        for u in self._order:
            h.update(b"\n")
            h.update(str(u).encode("utf-8"))
        return h.hexdigest()

    def __len__(self) -> int:
        if self.batch_size <= 0:
            return 0
        full, rest = divmod(self.n_users, self.batch_size)
        return full + (1 if rest else 0)

    def __iter__(self) -> Iterator[PanelBatch]:
        t = self._tables
        row_of: dict[str, int] = t["row_of"]  # type: ignore[assignment]
        label = t["label"]
        for start in range(0, self.n_users, self.batch_size):
            chunk = self._order[start : start + self.batch_size]
            rows = np.array([row_of[u] for u in chunk], dtype=np.int64)
            n_real = len(chunk)
            pad = self.batch_size - n_real if self.pad_last else 0
            if pad > 0:
                rows = np.concatenate([rows, np.zeros(pad, dtype=np.int64)])
            pad_mask = np.concatenate(
                [np.ones(n_real, dtype=np.float32), np.zeros(max(pad, 0), dtype=np.float32)]
            )
            user_id = np.array(list(chunk) + [""] * max(pad, 0), dtype=object)
            batch_label = None
            if label is not None:
                batch_label = np.asarray(label)[rows].astype(np.float32)
                if pad > 0:
                    batch_label[n_real:] = 0.0
            yield PanelBatch(
                user_id=user_id,
                numeric=t["numeric"][rows],
                enum=t["enum"][rows],
                hist_value=t["hist_value"][rows],
                hist_known=t["hist_known"][rows],
                present=t["present"][rows],
                static_num=t["static_num"][rows],
                static_enum=t["static_enum"][rows],
                label=batch_label,
                pad_mask=pad_mask,
            )
