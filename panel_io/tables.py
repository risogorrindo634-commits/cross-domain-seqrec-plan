"""面板的表来源：从哪里拿到 features / static / labels / eval_users。

拆这一层出来有个具体原因：01 §10 的校验规则是**对表的**规则，不是对 parquet 的规则。
把"怎么拿到表"和"表对不对"分开之后，每条规则都能用内存里构造的坏表直接测，不必先
落一个 parquet 文件；而 parquet 的读写只剩一个薄实现，坏不到哪里去。

两个实现：

- `ParquetSource`：01 §4 的目录结构，真实面板走这条。按需 import pyarrow。
- `FrameSource`：内存表，合成面板生成器和校验器测试走这条。

`eval_users_sha256` 两边同一个口径：按**用户 ID 列表**算规范化摘要，不按文件字节算。
早一版按来源分了两种算法，结果同一个面板写到磁盘上就通不过自己的校验器。01 §8 要钉住
的是"评测人群还是当初固定的那一份"，换 pyarrow 版本或压缩方式会让文件字节变而人群没
变，所以摘要只认用户 ID。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Protocol, runtime_checkable

import pandas as pd

from panel_io.meta import (
    EVAL_USERS_DIR,
    FEATURES_DIR,
    LABELS_FILE,
    META_FILE,
    STATIC_FILE,
    PanelMeta,
)


class PanelIOError(RuntimeError):
    """表读不进来（文件缺失、依赖缺失、格式不是表）。"""


def canonical_user_digest(user_ids: Iterable[str]) -> str:
    """用户 ID 列表的规范化摘要：按字符串升序、换行连接、UTF-8、sha256。

    只用于内存面板。磁盘上的清单按 01 §8 用文件字节的 sha256。
    """
    joined = "\n".join(sorted(str(u) for u in user_ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@runtime_checkable
class PanelSource(Protocol):
    """校验器和读取器只认这个接口。"""

    def features(self) -> pd.DataFrame: ...

    def static(self) -> pd.DataFrame | None: ...

    def labels(self) -> pd.DataFrame | None: ...

    def eval_users(self, task: str) -> pd.DataFrame | None: ...

    def eval_users_sha256(self, task: str) -> str | None: ...

    def describe(self) -> str: ...


class FrameSource:
    """内存表来源。合成面板、校验器测试、评测器样例都用它。"""

    def __init__(
        self,
        features: pd.DataFrame,
        *,
        static: pd.DataFrame | None = None,
        labels: pd.DataFrame | None = None,
        eval_users: Mapping[str, pd.DataFrame] | None = None,
        eval_users_sha256: Mapping[str, str] | None = None,
        name: str = "<内存面板>",
    ) -> None:
        self._features = features
        self._static = static
        self._labels = labels
        self._eval_users = dict(eval_users or {})
        self._digests = dict(eval_users_sha256 or {})
        self._name = name

    def features(self) -> pd.DataFrame:
        return self._features

    def static(self) -> pd.DataFrame | None:
        return self._static

    def labels(self) -> pd.DataFrame | None:
        return self._labels

    def eval_users(self, task: str) -> pd.DataFrame | None:
        return self._eval_users.get(task)

    def eval_users_sha256(self, task: str) -> str | None:
        if task in self._digests:
            return self._digests[task]
        frame = self._eval_users.get(task)
        if frame is None:
            return None
        return canonical_user_digest(frame["user_id"])

    def describe(self) -> str:
        return self._name


class ParquetSource:
    """01 §4 的目录结构。读是惰性的，读过一次就缓存。"""

    def __init__(self, anchor_dir: Path) -> None:
        self.root = Path(anchor_dir)
        self._cache: dict[str, pd.DataFrame | None] = {}
        self._indices: dict[int, list[tuple[Path, list[str]]]] = {}

    # --------------------------------------------------------------- 内部

    @staticmethod
    def _read_parquet(path: Path) -> pd.DataFrame:
        try:
            return pd.read_parquet(path)
        except ImportError as exc:  # pragma: no cover - 取决于环境
            raise PanelIOError(
                f"读 {path.name} 需要 pyarrow（03 §2 白名单内），但它没装。"
                " 装上 pyarrow，或者用 FrameSource 走内存表。"
            ) from exc

    def _cached(self, key: str, loader) -> pd.DataFrame | None:
        if key not in self._cache:
            self._cache[key] = loader()
        return self._cache[key]

    # --------------------------------------------------------------- 接口

    def feature_parts(self) -> list[Path]:
        root = self.root / FEATURES_DIR
        if not root.is_dir():
            raise PanelIOError(f"01 §4：{root} 不存在")
        files = sorted(root.glob("*.parquet"))
        if not files:
            raise PanelIOError(f"01 §4：{root} 里没有 parquet 分片")
        return files

    def user_index(self, periods: int) -> list[tuple[Path, list[str]]]:
        """03 §4.1：只缓存用户定位信息。联合训练的每个读取器各自持有顺序和行掩码。"""
        import numpy as np

        if periods not in self._indices:
            index = []
            previous = None
            for path in self.feature_parts():
                frame = pd.read_parquet(path, columns=["user_id", "period"])
                ids = frame.user_id.to_numpy()
                users = ids[::periods]
                if (not np.array_equal(ids, np.repeat(users, periods))
                        or not np.array_equal(frame.period, np.tile(np.arange(periods), len(users)))
                        or np.any(users[1:] <= users[:-1])
                        or (len(users) and previous is not None and users[0] <= previous)):
                    raise PanelIOError("01 §6：流式分片须按完整用户与连续周期严格排序")
                if len(users):
                    index.append((path, users.tolist()))
                    previous = users[-1]
            self._indices[periods] = index
        return self._indices[periods]

    def features(self) -> pd.DataFrame:
        def load() -> pd.DataFrame:
            frames = [self._read_parquet(p) for p in self.feature_parts()]
            return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)

        frame = self._cached("features", load)
        assert frame is not None
        return frame

    def static(self) -> pd.DataFrame | None:
        path = self.root / STATIC_FILE
        return self._cached("static", lambda: self._read_parquet(path) if path.is_file() else None)

    def labels(self) -> pd.DataFrame | None:
        path = self.root / LABELS_FILE
        return self._cached("labels", lambda: self._read_parquet(path) if path.is_file() else None)

    def training_labels(self, tasks: tuple[str, ...]) -> pd.DataFrame | None:
        """01 §8、§9：训练时在文件层投影获准的列，未发布的辅助列不能随主标签进内存。"""
        path = self.root / LABELS_FILE
        if not path.is_file():
            return None
        return self._cached(
            "train:" + json.dumps(tasks),
            lambda: pd.read_parquet(path, columns=["user_id", "split", *tasks],
                                    filters=[("split", "==", "train")]),
        )

    def eval_users(self, task: str) -> pd.DataFrame | None:
        path = self.root / EVAL_USERS_DIR / f"{task}.parquet"
        return self._cached(
            f"eval_users:{task}", lambda: self._read_parquet(path) if path.is_file() else None
        )

    def eval_users_sha256(self, task: str) -> str | None:
        """口径与内存表完全一致：按用户 ID 算，不按文件字节算。见模块开头的说明。"""
        frame = self.eval_users(task)
        return None if frame is None else canonical_user_digest(frame["user_id"])

    def describe(self) -> str:
        return str(self.root)


def open_panel(anchor_dir: Path) -> tuple[PanelMeta, ParquetSource]:
    """读 `meta.json` 并打开同目录的表。"""
    anchor_dir = Path(anchor_dir)
    return PanelMeta.load(anchor_dir), ParquetSource(anchor_dir)


def write_panel(
    anchor_dir: Path,
    meta_json: Mapping[str, object],
    source: PanelSource,
    *,
    tasks: Iterable[str] = (),
) -> Path:
    """把一个面板按 01 §4 的结构写到磁盘。只给合成面板生成器用。

    要 pyarrow。真实适配器自己决定怎么写，不必走这里。
    """
    anchor_dir = Path(anchor_dir)
    (anchor_dir / FEATURES_DIR).mkdir(parents=True, exist_ok=True)
    try:
        source.features().to_parquet(anchor_dir / FEATURES_DIR / "part-00000.parquet", index=False)
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise PanelIOError("写 parquet 需要 pyarrow（03 §2 白名单内），但它没装。") from exc
    static = source.static()
    if static is not None:
        static.to_parquet(anchor_dir / STATIC_FILE, index=False)
    labels = source.labels()
    if labels is not None:
        labels.to_parquet(anchor_dir / LABELS_FILE, index=False)
    for task in tasks:
        frame = source.eval_users(task)
        if frame is None:
            continue
        (anchor_dir / EVAL_USERS_DIR).mkdir(parents=True, exist_ok=True)
        frame.to_parquet(anchor_dir / EVAL_USERS_DIR / f"{task}.parquet", index=False)
    (anchor_dir / META_FILE).write_text(
        json.dumps(meta_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return anchor_dir
