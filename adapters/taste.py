"""在首窗词表上分别汇总全部与有效播放。周表内嵌拟合记录，后续窗口不能更新坐标。"""

import json
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from panel_io.bridge import YAMBDA_LARGE
from panel_io.item_context import DIM
from panel_io.taste import END, FIELDS, check_digest

METADATA = b"early_item_context"


def _record(data):
    if not isinstance(data, dict):
        raise ValueError("01 §9：曲目冻结记录必须是对象")
    weeks = data.get("weeks")
    if (data.get("name") != "item_context" or data.get("dataset") != YAMBDA_LARGE
            or type(data.get("max_period")) is not int or data["max_period"] != END
            or not isinstance(weeks, list) or len(weeks) != END + 1
            or any(type(n) is not int or n <= 0 for n in weeks)
            or data.get("events") != sum(weeks)):
        raise ValueError("01 §9：曲目预训练必须完整覆盖 5b 首窗且只截至其末周")
    return dict(name="item_context", max_period=END, sha256=check_digest(data.get("sha256")))


def read_record(weekly):
    schema = pq.read_schema(weekly)
    raw = (schema.metadata or {}).get(METADATA)
    if raw is None or not set(FIELDS).issubset(schema.names):
        raise ValueError("01 §3、§9：周表缺少曲目列或冻结记录")
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ValueError("01 §9：曲目冻结记录不是合法的 JSON") from exc
    return _record(data), data["weeks"]


@dataclass
class FrozenItems:
    keys: object
    vectors: np.ndarray
    weeks: list[int]
    metadata: bytes
    seen: np.ndarray

    @classmethod
    def load(cls, folder):
        # 准备端复用既有文件摘要和数据档位检查。树的读取入口不依赖训练后端。
        from adapters.context_panel import load_context
        from adapters.item_ssl import SEED

        data = json.loads((folder / "fit.json").read_text())
        ref = _record(data)
        keys, table, fitted = load_context(folder, END, dataset=YAMBDA_LARGE)
        if (ref != fitted or data.get("seed") != SEED or not len(keys)
                or data.get("items") != len(keys) or keys.dtype != np.int64
                or keys[0] < 0 or not keys.is_monotonic_increasing or table.dtype != np.float32):
            raise ValueError("01 §9：首窗曲目词表、种子或权重类型不符合拟合记录")
        # 去中心时每首曲目权重相同，零向量占位项不参与均值。
        vectors = table[:-1]
        vectors -= vectors.mean(0, dtype=np.float64).astype(np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), np.float32(1e-6))
        info = dict(ref, dataset=YAMBDA_LARGE, weeks=data["weeks"], events=data["events"])
        return cls(keys, table, data["weeks"], json.dumps(info).encode(), np.zeros(len(keys), bool))

    def pool(self, rows, weeks, items, ratios, size):
        """调用方每个用户周有且只有一个行号。新曲只进入覆盖率的分母。"""
        out = np.zeros((size, len(FIELDS)), dtype=np.float32)
        if not len(rows):
            return out
        if (not np.isfinite(items).all() or (items < 0).any() or (items != np.floor(items)).any()
                or not np.isfinite(ratios).all() or (ratios < 0).any() or (np.diff(rows) < 0).any()):
            raise ValueError("01 §3：收听的曲目编号、播放比例或用户周行序异常")
        idx = self.keys.get_indexer(items)
        known = idx >= 0
        early = weeks <= END
        if not known[early].all():
            raise ValueError("01 §9：冻结词表遗漏首窗内的收听曲目")
        self.seen[idx[early]] = True
        good = ratios >= 50
        pos = np.r_[0, 1 + np.flatnonzero(np.diff(rows))]

        def count(mask):
            return np.add.reduceat(mask.astype(np.int64), pos)

        total = np.diff(np.r_[pos, len(rows)])
        valid, seen, both = count(good), count(known), count(known & good)
        # get_indexer 的 -1 指向 load_context 追加的零向量，不回退到真实曲目。
        v = self.vectors[idx]
        all_plays = np.add.reduceat(v, pos, axis=0, dtype=np.float64)
        v[~good] = 0
        qualified = np.add.reduceat(v, pos, axis=0, dtype=np.float64)
        out[rows[pos]] = np.column_stack((
            all_plays / np.maximum(seen[:, None], 1),
            qualified / np.maximum(both[:, None], 1),
            seen / total, both / np.maximum(valid, 1), both / np.maximum(seen, 1),
        ))
        return out


def check(values, weeks, listens, qualified):
    """从占比还原两项整数覆盖数，和独立分母相互校验。"""
    if values.shape != (len(weeks), len(FIELDS)) or not np.isfinite(values).all():
        raise ValueError("01 §3：早期曲目的方向或覆盖率缺失")
    a, b, ratio = values[:, -3:].T
    n = np.rint(a * listens)
    q = np.rint(b * qualified)
    early = weeks <= END
    if (
        (values[:, -3:] < 0).any() or (values[:, -3:] > 1).any()
        or (q > n).any() or (n - q > listens - qualified).any()
        or not np.array_equal(n[early], listens[early])
        or not np.array_equal(q[early], qualified[early])
        or not np.allclose(a, n / np.maximum(listens, 1), atol=0, rtol=1e-6)
        or not np.allclose(b, q / np.maximum(qualified, 1), atol=0, rtol=1e-6)
        or not np.allclose(ratio, q / np.maximum(n, 1), atol=0, rtol=1e-6)
    ):
        raise ValueError("01 §3、§9：全部、有效与已知曲目覆盖量不一致")
    for block, denom in ((values[:, :DIM], n), (values[:, DIM:2 * DIM], q)):
        if block[denom == 0].any() or (np.linalg.norm(block, axis=1) > 1 + 1e-5).any():
            raise ValueError("01 §3：曲目均值超过单位球或无已知收听时非零")
