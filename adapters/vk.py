"""VK 周文件先按用户固定抽样，再对第 0–11 周的训练用户拟合视频时长簇。"""

import argparse
import json
from collections import Counter
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from adapters.panels import split_of
from panel_io.hashing import keep_fraction

FLAGS = ("like", "dislike", "share", "bookmark", "click_on_author", "open_comments")
FIELDS = (
    "events",
    "long",
    "qualified",
    *FLAGS,
    "seconds",
    "mean_time",
    "completion",
    "std_completion",
    "duration",
    "short_cluster",
    "medium_cluster",
    "long_cluster",
    "last_cluster",
)


def cohort(ids, bucket=0):
    """整数混合后固定取八分之一，与训练、验证切分无关。"""
    if bucket not in (0, 1, 2, 3):
        raise ValueError("06 §3.2：仅登记用户桶 0 至 3")
    x = ids.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return ((x ^ (x >> 31)) & 7) == bucket


def durations(items):
    table = pq.read_table(items, columns=["item_id", "duration"])
    if not table.num_rows or any(a.null_count for a in table.columns):
        raise ValueError("01 §6：物品表为空或编号、时长缺失")
    keys, d = [a.to_numpy() for a in table.columns]
    if keys.dtype.kind not in "iu" or (keys < 0).any() or len(np.unique(keys)) != len(keys):
        raise ValueError("01 §6：物品编号必须是非负且不重复的整数")
    if d.dtype.kind not in "iu" or (d <= 0).any() or int(d.max()) > np.iinfo(np.int64).max:
        raise ValueError("01 §6：时长必须是有符号 64 位范围内的正整数秒")
    # 不能把长视频截成八位。零仅作未匹配哨兵，常用的八位原表无需额外扩宽。
    lut = np.zeros(int(keys.max()) + 1, dtype=d.dtype)
    lut[keys] = d
    return lut


def sample(file, week, lut, out, bucket=0):
    path = out / f"part-{week:02}.parquet"
    cols = ["user_id", "item_id", "timespent", *FLAGS]
    writer = None
    hist = Counter()
    try:
        for b in pq.ParquetFile(file).iter_batches(batch_size=1048576, columns=cols, use_threads=False):
            if any(c.null_count for c in b.columns):
                raise ValueError("01 §6：交互字段缺失")
            mask = cohort(b.column(0).to_numpy(), bucket)
            u, i, t, *flags = [c.to_numpy(zero_copy_only=False)[mask] for c in b.columns]
            if (
                i.dtype.kind not in "iu"
                or (i < 0).any()
                or (i >= len(lut)).any()
                or (lut[i] == 0).any()
            ):
                raise ValueError("01 §6：物品未匹配有效时长")
            if (
                t.dtype.kind not in "iu"
                or (t < 0).any()
                or (len(t) and int(t.max()) > np.iinfo(np.int64).max)
            ):
                raise ValueError("01 §6：观看秒数必须是有符号 64 位范围内的非负整数")
            d = lut[i]
            if bucket == 0 and week <= 11:
                # 仅使用训练侧用户，验证及未来事件不能影响簇边界。
                keys, inv = np.unique(u, return_inverse=True)
                fit = np.array([fit_user(int(k)) for k in keys], dtype=bool)
                # 按实际秒数计频，稀有长视频不会撑大所有周的直方图。
                values, counts = np.unique(d[fit[inv]], return_counts=True)
                hist.update(dict(zip(values.tolist(), counts.tolist(), strict=True)))
            data = pa.table(dict(uid=u, duration=d, seconds=t, **dict(zip(FLAGS, flags, strict=True))))
            if writer is None:
                writer = pq.ParquetWriter(path, data.schema, use_dictionary=False)
            writer.write_table(data)
    finally:
        if writer is not None:
            writer.close()
    if not path.exists() or not pq.ParquetFile(path).metadata.num_rows:
        raise ValueError("01 §3：周文件为空")
    print("完成抽样", week, flush=True)
    return hist


# 同一用户在多个批次反复出现，哈希资格只依赖编号。
@lru_cache(maxsize=180000)
def fit_user(uid):
    user = f"u{uid:010}"
    return split_of(user, "vk") == "train" and not keep_fraction(user, 0.25, "val_split")


def centers(histograms):
    """按曝光频次加权的一维四簇聚类，簇编号按时长递增。"""
    if set(histograms) != set(range(12)):
        raise ValueError("01 §9：时长簇只能拟合第 0 至 11 周")
    counts = Counter()
    for hist in histograms.values():
        if isinstance(hist, np.ndarray):
            # 兼容原有按秒下标排列的密集直方图。
            hist = {int(k): int(hist[k]) for k in np.flatnonzero(hist)}
        counts.update(hist)
    seconds = sorted(counts)
    x = np.array(seconds, dtype=np.float64)
    w = np.array([counts[k] for k in seconds], dtype=np.float64)
    c = np.array([8.0, 25.0, 60.0, 150.0])
    for _ in range(100):
        labels = np.argmin(abs(x[:, None] - c), axis=1)
        mass = np.bincount(labels, weights=w, minlength=4)
        if not mass.all():
            raise ValueError("01 §9：时长聚类存在空簇")
        new = np.bincount(labels, weights=w * x, minlength=4) / mass
        if np.allclose(new, c):
            return new
        c = new
    raise ValueError("01 §9：时长聚类未收敛")


def summarize(path, week, c):
    data = pq.read_table(path, use_threads=False)
    keys, inv = np.unique(data["uid"].to_numpy(), return_inverse=True)
    d = data["duration"].to_numpy().astype(np.int64)
    # 整数秒向上取半，避免乘二溢出。重复观看时完成率封顶为一。
    t = data["seconds"].to_numpy().astype(np.int64)
    r = np.minimum(t / d, 1.0)

    def total(x):
        return np.bincount(inv, weights=x)

    n = np.bincount(inv)
    avg = total(r) / n
    clusters = np.searchsorted((c[:-1] + c[1:]) / 2, d)
    values = [
        n,
        total(t > 10),
        total(t >= d // 2 + d % 2),
        *(total(data[k].to_numpy()) for k in FLAGS),
        total(t),
        total(t) / n,
        avg,
        np.sqrt(np.maximum(0, total(r * r) / n - avg * avg)),
        total(d) / n,
        *(total(clusters == k) / n for k in range(4)),
    ]
    return pd.DataFrame(
        dict(
            uid=keys, week=week, **{k: v.astype(np.float32) for k, v in zip(FIELDS, values, strict=True)}
        )
    )


def aggregate(events, items, out, workers, frozen=None, neural=False, confirm=False):
    if confirm and (neural or frozen is None):
        raise ValueError("01 §9：独立确认要求冻结簇，不能混用其他样本")
    if neural and frozen is None:
        raise ValueError("01 §9：纯网络复核必须复用首轮时长簇")
    out.mkdir(parents=True, exist_ok=False)
    weeks = range(26)
    files = [events / ("train" if w < 25 else "validation") / f"week_{w:02}.parquet" for w in weeks]
    if not all(p.is_file() for p in files):
        raise ValueError("01 §3：缺少训练或验证周")
    # 复核样本固定为另一桶，簇定义只从首轮读取，绝不在复核人群重新拟合。
    bucket = 3 if confirm else (2 if neural else int(frozen is not None))
    if frozen is not None:
        info = json.loads(frozen.read_text())
        c = np.asarray(info["centers"], dtype=float)
        if (
            info["max_period"] != 11
            or c.shape != (4,)
            or not np.isfinite(c).all()
            or not (np.diff(c) > 0).all()
        ):
            raise ValueError("01 §9：首轮冻结簇的拟合期或中心错误")
    lut = durations(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        hist = list(pool.map(lambda w: sample(files[w], w, lut, out, bucket), weeks))
        if frozen is None:
            c = centers(dict(enumerate(hist[:12])))
        frames = list(pool.map(lambda w: summarize(out / f"part-{w:02}.parquet", w, c), weeks))
    weekly = pd.concat(frames, ignore_index=True).sort_values(["uid", "week"])
    weekly.to_parquet(out / "weekly.parquet", index=False)
    info = dict(
        centers=c.tolist(),
        max_period=11,
        users=int(weekly.uid.nunique()),
        events=int(weekly.events.astype("int64").sum()),
    )
    if frozen is None:
        (out / "clusters.json").write_text(json.dumps(info, indent=2))
    else:
        (out / "clusters.json").write_bytes(frozen.read_bytes())
        (out / "holdout.json").write_text(json.dumps(dict(info, bucket=bucket), indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("events", "items", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--frozen", type=Path, help="只在复核时传入首轮的时长簇文件")
    p.add_argument("--neural", action="store_true", help="使用纯网络独立复核桶")
    p.add_argument("--confirm", action="store_true", help="B03 单网独立确认，桶 3")
    aggregate(**vars(p.parse_args()))
