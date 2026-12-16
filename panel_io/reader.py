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
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, NamedTuple, Sequence

import numpy as np
import pandas as pd

from panel_io.bridge import uses_feature_parts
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
        stream_order: str = "default",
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
        if stream_order not in ("default", "shard", "global"):
            raise ValueError("03 §3：未知的分片训练读序")
        if stream_order != "default" and (
            not isinstance(source, ParquetSource) or not shuffle or split != "train" or task is None
            or not uses_feature_parts(meta)
        ):
            raise ValueError("01 §8、03 §3：自定义读序只支持洗牌的整人分片训练标签视图")
        self.stream_order = stream_order
        self._staged = None
        self._staged_order: np.ndarray | None = None
        self.shuffle = shuffle
        self.pad_last = pad_last
        self.column_chunks = column_chunks

        self._numeric = meta.columns_of("numeric")
        self._enum = meta.columns_of("enum")
        self._hist = meta.columns_of("hist_label")
        self._static_num = tuple(s for s in meta.static if s.kind == "numeric")
        self._static_enum = tuple(s for s in meta.static if s.kind == "enum")

        # 桥视图由适配器保证按整人分片，特征只在迭代到该片时解码。
        self._index = None
        if isinstance(source, ParquetSource) and uses_feature_parts(meta):
            self._index = source.user_index(meta.n_periods)
        self._users = self._select_users()
        self._order = self._order_users()
        if self._index is None:
            self._tables = self._build_tables()
        else:
            self._ordered_labels = self._aligned_labels(self._order)
            self._init_parts()

    # ------------------------------------------------------------- 选用户

    def _labels(self):
        if self.task is None and self.split is None:
            return None
        if self.split == "train" and isinstance(self.source, ParquetSource):
            tasks = tuple(name for name in (self.task, *self.auxiliary) if name is not None)
            return self.source.training_labels(tasks)
        return self.source.labels()

    def _select_users(self) -> list[str]:
        if self._index is None:
            users = pd.unique(self.source.features()["user_id"].astype(str))
        else:
            users = [u for _, part in self._index for u in part]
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
        if self.stream_order == "global":
            # 03 §3：全局排列只依赖种子和筛选后的原顺序，不以标签值分组。
            idx = np.random.default_rng(self.seed).permutation(len(self._users))
            return [self._users[i] for i in idx]
        if self._index is not None:
            # 先洗分片顺序，再洗片内用户，避免全局置乱导致每批随机读上百个文件。
            rng = np.random.default_rng(self.seed)
            parts = list(self._index)
            if self.shuffle:
                rng.shuffle(parts)
            keep = set(self._users)
            self._blocks: list[tuple[Path, np.ndarray]] = []
            order = []
            for path, users in parts:
                rows = np.array([i for i, u in enumerate(users) if u in keep], dtype=np.int64)
                if len(rows):
                    if self.shuffle:
                        rng.shuffle(rows)
                    self._blocks.append((path, rows))
                    order.extend(users[i] for i in rows)
            return order
        if not self.shuffle:
            return list(self._users)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(self._users))
        return [self._users[i] for i in idx]

    # --------------------------------------------------------------- 取数

    def _aligned_labels(self, users: list[str]) -> np.ndarray | None:
        if self.task is None:
            return None
        labels = self._labels()
        assert labels is not None
        lab = labels.set_index("user_id").loc[users]
        label = lab[self.task].to_numpy(dtype=np.float32, na_value=np.nan)
        if not self.auxiliary:
            return label
        # 01 §9：不可见任务不取值，保留固定头位置。
        return np.column_stack([label] + [
            np.full_like(label, np.nan) if name is None
            else lab[name].to_numpy(dtype=np.float32, na_value=np.nan)
            for name in self.auxiliary
        ])

    def check_label_order(self, positions: tuple[int, ...]) -> None:
        """01 §8：只在已登记的训练人群中核对嵌套标签，不另读表。"""
        labels = self._ordered_labels if self._index is not None else self._tables["label"]
        if (self.split != "train" or labels is None or labels.ndim != 2 or not positions
                or min(positions) < 0 or max(positions) >= labels.shape[1]):
            raise ValueError("01 §8：有序标签须来自同一训练视图中登记的多个任务")
        values = labels[:, positions]
        if not np.isin(values, (0, 1)).all() or (np.diff(values, axis=1) < 0).any():
            raise ValueError("01 §8：有序阈值标签缺失、非二值或违背单调性")

    def _build_tables(self) -> dict[str, np.ndarray]:
        """把长表按 (user, period) 摊成稠密数组，一次做完，之后只切片。

        合成和其他非分片布局保留原来的稠密读取。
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

        label = self._aligned_labels(users_sorted)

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

    def _init_parts(self) -> None:
        """01 §6、§7：静态表只排一次索引。逐期特征留在分片里。"""
        self._static_rows = None
        if self.meta.static:
            static = self.source.static()
            if static is None or "user_id" not in static or static["user_id"].isna().any():
                raise ValueError("01 §7：缺少静态表或静态用户标识")
            ids = pd.Index(static["user_id"].astype(str))
            if not ids.is_unique:
                raise ValueError("01 §7：静态特征有重复用户")
            self._static_rows = ids.get_indexer(self._order)
            if (self._static_rows < 0).any():
                raise ValueError("01 §7：静态特征未覆盖全部所选用户")

        periods = self.meta.n_periods
        self._names = ["present", *(c.name for c in (*self._numeric, *self._enum, *self._hist))]
        # 纯数值布局保留原浮点矩阵。混合布局按人打包，避免把大枚举先转为单精度。
        # 以整人对齐，奇数周期也能向 torch 交付以整数个元素为步幅的枚举视图。
        self._mixed = bool(self._enum or self._hist)
        if self._mixed:
            self._row_shape = ()
            self._row_dtype = np.dtype([
                ("enum", np.int64, (periods, len(self._enum))),
                ("numeric", np.float32, (periods, len(self._numeric))),
                ("hist", np.float32, (periods, len(self._hist))),
                ("present", np.float32, (periods, 1)),
            ], align=True)
        else:
            self._row_shape = (periods, len(self._names))
            self._row_dtype = np.dtype(np.float32)

    def _read_part(self, path: Path) -> np.ndarray:
        """01 §6：历史未知保留空值到出批，不能根据 present 擅自填负例。"""
        frame = pd.read_parquet(path, columns=self._names)
        if not self._mixed:
            return frame.to_numpy(dtype=np.float32).reshape(-1, *self._row_shape)
        periods = self.meta.n_periods
        rows = np.zeros(len(frame) // periods, dtype=self._row_dtype)
        rows["present"][:, :, 0] = frame["present"].to_numpy(np.float32).reshape(-1, periods)
        for field, columns in (("numeric", self._numeric), ("hist", self._hist)):
            if columns:
                values = frame[[c.name for c in columns]].to_numpy(dtype=np.float32, na_value=np.nan)
                rows[field] = values.reshape(-1, periods, len(columns))
        for j, col in enumerate(self._enum):
            rows["enum"][:, :, j] = frame[col.name].to_numpy(dtype=np.int64).reshape(-1, periods)
        return rows

    def _static_batch(self, start: int, n: int, size: int) -> tuple[np.ndarray, np.ndarray]:
        numeric = np.zeros((size, len(self._static_num)), dtype=np.float32)
        enum = np.zeros((size, len(self._static_enum)), dtype=np.int64)
        if self._static_rows is not None:
            table = self.source.static()
            assert table is not None
            data = table.iloc[self._static_rows[start:start + n]]
            if self._static_num:
                numeric[:n] = data[[s.name for s in self._static_num]].to_numpy(dtype=np.float32)
            for j, col in enumerate(self._static_enum):
                enum[:n, j] = data[col.name].to_numpy(dtype=np.int64)
        return numeric, enum

    @contextmanager
    def stage_features(self, directory: Path) -> Iterator[None]:
        """03 §4.1：只留一片特征，按种子指定的行序散写，随后逐批顺读。"""
        if self.stream_order == "default":
            raise ValueError("03 §1：只有显式分片训练读序能申请训练临时文件")
        with self._stage_rows(directory):
            yield

    def _check_validation(self) -> None:
        selection = self.user_filter
        if (
            self.split != "train" or self.task is None or self.auxiliary
            or self.stream_order != "default" or self.shuffle
            or selection is None or selection.purpose != "val_split" or selection.complement
        ):
            raise ValueError("01 §8、03 §1：只允许未洗牌的训练侧验证用户和单一主任务")

    @contextmanager
    def stage_validation(self, directory: Path) -> Iterator[None]:
        """复用训练侧哈希留出的特征。顺序、标签和补位仍由该读取器提供。"""
        self._check_validation()
        with self._stage_rows(directory):
            yield

    @contextmanager
    def stage_training(
        self, directory: Path, *, stats: PanelReader, validation: PanelReader | None = None,
    ) -> Iterator[None]:
        """01 §8、03 §3、§4.1：同一窗的特征块只解码一次，三种读序保持独立。

        统计量的读取器只得到不含用户标识和标签的特征文件及行号，按它原来的批次
        求均值、方差与直方图。验证用户写入另一份文件，不能参与拟合。
        """
        selection = self.user_filter
        if (
            self.stream_order == "default" or self.split != "train" or self.task is None
            or selection is None or selection.purpose != "val_split" or not selection.complement
        ):
            raise ValueError("01 §8、03 §1：联合暂存只允许分片训练侧的哈希补集")
        if (
            stats.source is not self.source or stats.meta is not self.meta or stats._staged is not None
            or stats.task is not None or stats.split is not None or stats.auxiliary or stats.shuffle
            or stats.user_filter != UserFilter(eligible=self.selected_users)
            or stats.selected_users != self.selected_users
        ):
            raise ValueError("01 §8、§9：归一化必须是同源同窗、恰好覆盖训练用户的无标签特征")
        if validation is not None:
            validation._check_validation()
            if (
                validation.source is not self.source or validation.meta is not self.meta
                or validation.task != self.task or validation._staged is not None
                or validation.user_filter != replace(selection, complement=False)
                or not self.selected_users.isdisjoint(validation.selected_users)
            ):
                raise ValueError("01 §8、03 §1：验证必须是同窗同任务且与训练互补的哈希留出")

        with self._stage_rows(directory, validation):
            positions = {u: i for i, u in enumerate(self._order)}
            stats._staged_order = np.fromiter((positions[u] for u in stats._order), dtype=np.int64)
            del positions
            stats._staged = self._staged
            try:
                yield
            finally:
                stats._staged = None
                stats._staged_order = None

    @contextmanager
    def _stage_rows(self, directory: Path, validation: PanelReader | None = None) -> Iterator[None]:
        """03 §4.1：每片只解码一次，按各自的用户清单分流到独立文件。"""
        if self._index is None or self._staged is not None:
            raise ValueError("03 §1：只有尚未暂存的分片读取器能申请临时文件")
        row_bytes = np.empty((1, *self._row_shape), dtype=self._row_dtype).nbytes
        readers = (self,) if validation is None else (self, validation)
        with ExitStack() as stack:
            # 文件句柄只能来自当前训练的作用域，不能传入现成文件。
            outputs = [stack.enter_context(tempfile.TemporaryFile(dir=directory, buffering=0)) for _ in readers]
            destinations = {
                u: (output, i * row_bytes)
                for reader, output in zip(readers, outputs, strict=True)
                for i, u in enumerate(reader._order)
            }
            if len(destinations) != sum(r.n_users for r in readers):
                raise ValueError("01 §6、§8：暂存清单中出现重复用户")
            for path, users in self._index:
                rows = [(j, destinations.pop(u)) for j, u in enumerate(users) if u in destinations]
                if not rows:
                    continue
                block = np.ascontiguousarray(self._read_part(path))
                if len(block) != len(users):
                    raise ValueError("01 §6：用户索引与暂存特征人数不一致")
                for index, (output, position) in rows:
                    output.seek(position)
                    if output.write(block[index:index + 1]) != row_bytes:
                        raise OSError("03 §4.1：训练特征临时文件没有写入完整用户")
                del block
            if destinations or any(
                out.seek(0, 2) != row_bytes * r.n_users for r, out in zip(readers, outputs, strict=True)
            ):
                raise ValueError("01 §6：暂存特征人数与洗牌后的清单不一致")
            del destinations
            for reader, output in zip(readers, outputs, strict=True):
                reader._staged = output
            try:
                yield
            finally:
                for reader in readers:
                    reader._staged = None

    def _staged_batches(self) -> Iterator[PanelBatch]:
        if self._staged is None:
            raise ValueError("03 §1：自定义读序必须在本次暂存的作用域内迭代")
        for start in range(0, self.n_users, self.batch_size):
            n = min(self.n_users - start, self.batch_size)
            rows = np.empty((n, *self._row_shape), dtype=self._row_dtype)
            if self._staged_order is None:
                self._staged.seek(start * rows[0].nbytes)
                if self._staged.readinto(rows) != rows.nbytes:
                    raise OSError("03 §4.1：训练特征临时文件在批次中途截断")
            else:
                # 只重排当前批，避免把整个训练面板加载到主机内存。
                row_bytes = rows[0].nbytes
                for i, pos in enumerate(self._staged_order[start:start + n]):
                    self._staged.seek(int(pos) * row_bytes)
                    if self._staged.readinto(rows[i:i + 1]) != row_bytes:
                        raise OSError("03 §4.1：归一化特征临时文件在用户行中途截断")
            yield self._stream_batch(rows, start)

    def _stream_batches(self) -> Iterator[PanelBatch]:
        """03 §4.1：只保留当前分片和不足一批的尾部。整窗只补齐一次。"""
        size = self.batch_size
        pending = None
        start = 0
        for path, rows in self._blocks:
            values = self._read_part(path)[rows]
            if pending is not None:
                values = np.concatenate((pending, values))
            boundary = len(values) // size * size
            for offset in range(0, boundary, size):
                yield self._stream_batch(values[offset:offset + size], start)
                start += size
            pending = values[boundary:].copy() if boundary != len(values) else None
            del values
        if pending is not None:
            yield self._stream_batch(pending, start)

    def _stream_batch(self, values: np.ndarray, start: int) -> PanelBatch:
        n, periods = len(values), self.meta.n_periods
        size = self.batch_size if self.pad_last else n
        if n < size:
            padded = np.zeros((size, *self._row_shape), dtype=self._row_dtype)
            padded[:n] = values
            if self._mixed:
                padded["hist"][n:] = np.nan
            values = padded
        if self._mixed:
            numeric, present, enum = values["numeric"], values["present"], values["enum"]
            raw = values["hist"]
            hist_known = (~np.isnan(raw)).astype(np.float32)
            hist_value = np.nan_to_num(raw, nan=0.0)
        else:
            numeric, present = values[:, :, 1:], values[:, :, :1]
            enum = np.empty((size, periods, 0), dtype=np.int64)
            hist_value = np.empty((size, periods, 0), dtype=np.float32)
            hist_known = np.empty_like(hist_value)
        static_num, static_enum = self._static_batch(start, n, size)
        label = None
        if self._ordered_labels is not None:
            label = np.zeros((size, *self._ordered_labels.shape[1:]), dtype=np.float32)
            label[:n] = self._ordered_labels[start:start + n]
        return PanelBatch(
            user_id=np.array(self._order[start:start + n] + [""] * (size - n), dtype=object),
            numeric=numeric, present=present, enum=enum,
            hist_value=hist_value, hist_known=hist_known,
            static_num=static_num, static_enum=static_enum,
            label=label, pad_mask=(np.arange(size) < n).astype(np.float32),
        )

    def __iter__(self) -> Iterator[PanelBatch]:
        if self._staged is not None or self.stream_order != "default":
            yield from self._staged_batches()
            return
        if self._index is not None:
            yield from self._stream_batches()
            return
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


def training_population(readers: Sequence[PanelReader]) -> dict:
    """只汇总已过账、排除验证用户后的训练主标签，不再访问面板或输出用户明细。"""
    from collections import Counter

    if not readers or len({r.meta.panel_id for r in readers}) != len(readers):
        raise ValueError("01 §8：训练人群汇总要求至少一个不重复的锚点")
    first = readers[0]
    selected = first.user_filter
    if selected is None or selected.purpose != "val_split" or not selected.complement:
        raise ValueError("01 §8：只能汇总按验证哈希取补集的训练人群")
    if any(
        r.split != "train" or r.task is None or r.task != first.task
        or r.meta.dataset != first.meta.dataset or r.user_filter != selected or not r.n_users
        for r in readers
    ):
        raise ValueError("01 §8：需要同数据集、同主任务、同切分的非空训练人群")
    # 每个窗每人一行。只在训练窗内计数，不能把来自其他窗的出现次数传入网络。
    counts = Counter(u for r in readers for u in r._users)
    groups = Counter(counts.values())
    positives: Counter[int] = Counter()
    anchors = []
    for r in readers:
        # 全局洗牌后的分片标签跟随读取顺序，稠密表标签仍按表内的排序排列。
        if r._index is not None:
            users, labels = r._order, r._ordered_labels
        else:
            users, labels = r._tables["users"], r._tables["label"]
        if labels is None or len(users) != len(labels) or len(users) != r.n_users:
            raise ValueError("01 §8：训练主标签与用户数不一致")
        y = labels[:, 0] if labels.ndim == 2 else labels
        if y.ndim != 1 or not np.isin(y, (0, 1)).all():
            raise ValueError("01 §8：训练人群中的主标签必须是已知的二值")
        ids = np.flatnonzero(y)
        positives.update(counts[users[j]] for j in ids)
        anchors.append(dict(panel=r.meta.panel_id, rows=len(y), positive=len(ids),
                            positive_rate=len(ids) / len(y)))
    rows = sum(counts.values())
    positive = sum(positives.values())
    return dict(
        task=first.task, users=len(counts), rows=rows, positive=positive,
        positive_rate=positive / rows, anchors=anchors,
        by_windows=[
            dict(windows=k, users=n, rows=n * k, positive=positives[k],
                 positive_rate=positives[k] / (n * k))
            for k, n in sorted(groups.items())
        ],
    )
