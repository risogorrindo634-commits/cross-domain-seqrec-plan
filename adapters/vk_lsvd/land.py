"""VK-LSVD 落地：一个周文件一批，按（用户，周）聚合。

ur0.01 每周约 1600 万行，一个周文件整读进来再聚合，内存够用；一个（用户，周）的行只会在
同一个文件里，所以不需要像 Yambda 那样跨批留尾巴。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adapters.download import load_manifest
from adapters.weekly import (
    WeeklyColumn,
    WeeklyError,
    argmax_code,
    duplicate_weeks,
    shares,
    user_key,
    week_fingerprints,
    write_store,
)

SUBSAMPLE = "ur0.01"
ITEMS_FILE = "metadata/items_metadata.parquet"
#: 数据卡给的取值个数。多留一格给「超出范围」，见 adapters.vk_lsvd 的说明第 3 条。
N_PLACE, N_PLATFORM, N_AGENT = 24, 11, 29
#: 方案：timespent 超过 10 秒算一次「看了」。
TIMESPENT_SECONDS = 10
#: 方案：完成率 ≥ 0.5 算 VK 侧的 Listen+。
COMPLETION_POSITIVE = 0.5
#: 完成率 = timespent / duration。timespent 是多次观看累计（论文），1 秒的视频看 255 秒会得到
#: 255；求均值和标准差时截到 10，免得少数极短视频主导一个人的均值。≥ 0.5 的判定不受影响。
COMPLETION_CLIP = 10.0

_FLAGS = ("like", "dislike", "share", "bookmark", "click_on_author", "open_comments")
_READ_COLUMNS = ["user_id", "item_id", "place", "platform", "agent", "timespent", *_FLAGS]
_WEEK_RE = re.compile(r"week_(\d+)\.parquet$")


def columns() -> tuple[WeeklyColumn, ...]:
    """86 个数值列加 3 个枚举列。"""
    cols: list[WeeklyColumn] = [
        WeeklyColumn("n_interactions", transform="log1p", group="count"),
        WeeklyColumn("n_watched_10s", transform="log1p", group="count"),
        WeeklyColumn("n_complete_half", transform="log1p", group="count", note="完成率 ≥ 0.5，VK 侧的 Listen+"),
    ]
    cols += [WeeklyColumn(f"n_{f}", transform="log1p", group="count") for f in _FLAGS]
    cols += [
        WeeklyColumn("timespent_total", transform="log1p", group="duration"),
        WeeklyColumn("timespent_mean", transform="log1p", group="duration"),
        WeeklyColumn("completion_mean", group="duration", note=f"截到 {COMPLETION_CLIP}"),
        WeeklyColumn("completion_std", group="duration"),
        WeeklyColumn("duration_mean", transform="log1p", group="duration"),
        WeeklyColumn("n_distinct_authors", transform="log1p", group="diversity", note="替代恒为常数的「不同视频数」"),
        WeeklyColumn("distinct_authors_per_interaction", group="diversity"),
        WeeklyColumn("top_author_share", group="diversity"),
        WeeklyColumn("author_repeat_mean", transform="log1p", group="repeat"),
        WeeklyColumn("author_repeat_max", transform="log1p", group="repeat"),
    ]
    for name, k in (("place", N_PLACE), ("platform", N_PLATFORM), ("agent", N_AGENT)):
        cols += [WeeklyColumn(f"{name}_share_{i:02d}", group="source") for i in range(k)]
        cols.append(WeeklyColumn(f"{name}_share_other", group="source", note=f"取值 ≥ {k}"))
    cols += [
        WeeklyColumn("main_place", kind="enum", n_values=N_PLACE + 1, group="source"),
        WeeklyColumn("main_platform", kind="enum", n_values=N_PLATFORM + 1, group="source"),
        WeeklyColumn("main_agent", kind="enum", n_values=N_AGENT + 1, group="source"),
    ]
    return tuple(cols)


def week_files(raw_dir: Path) -> dict[int, Path]:
    """train 0–24 加 validation 25，按周号索引。周号不连续直接报错。"""
    base = Path(raw_dir) / "subsamples" / SUBSAMPLE
    found: dict[int, Path] = {}
    for sub in ("train", "validation"):
        for p in sorted((base / sub).glob("week_*.parquet")):
            m = _WEEK_RE.search(p.name)
            if m:
                w = int(m.group(1))
                if w in found:
                    raise WeeklyError(f"周 {w} 有两个文件：{found[w]} 和 {p}")
                found[w] = p
    if not found:
        raise WeeklyError(f"{base} 下没有周文件；先跑 python3 -m adapters.download vk_lsvd --out …")
    expected = list(range(max(found) + 1))
    if sorted(found) != expected:
        raise WeeklyError(f"周文件不连续：缺 {sorted(set(expected) - set(found))}")
    return found


class _ItemTable:
    """item_id → (author_id, duration)。约 2000 万个物品，排好序后用二分查。"""

    def __init__(self, path: Path) -> None:
        import pyarrow.parquet as pq

        t = pq.read_table(path, columns=["item_id", "author_id", "duration"]).to_pandas()
        t = t.sort_values("item_id", kind="stable")
        self.ids = t["item_id"].to_numpy(dtype=np.int64)
        self.author = t["author_id"].to_numpy(dtype=np.int64)
        self.duration = t["duration"].to_numpy(dtype=np.float64)

    def lookup(self, items: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = np.searchsorted(self.ids, items)
        pos = np.clip(pos, 0, len(self.ids) - 1)
        hit = self.ids[pos] == items
        # 查不到作者的视频，各自算一个「作者」（用负的 item_id），不把它们合成一个大作者
        author = np.where(hit, self.author[pos], -items - 1)
        duration = np.where(hit, self.duration[pos], np.nan)
        return author, duration, hit


def aggregate_week(df: pd.DataFrame, week: int, items: _ItemTable) -> tuple[pd.DataFrame, int]:
    """一个周文件 → 每个用户一行。返回（聚合表，查不到元数据的行数）。"""
    df = df.sort_values("user_id", kind="stable").reset_index(drop=True)
    uid = df["user_id"].to_numpy(dtype=np.int64)
    n = len(uid)
    new_group = np.ones(n, dtype=bool)
    if n > 1:
        new_group[1:] = uid[1:] != uid[:-1]
    gi = np.cumsum(new_group) - 1
    ng = int(gi[-1]) + 1 if n else 0
    first = np.flatnonzero(new_group)
    author, duration, hit = items.lookup(df["item_id"].to_numpy(dtype=np.int64))
    spent = df["timespent"].to_numpy(dtype=np.float64)
    completion = np.where(duration > 0, spent / np.where(duration > 0, duration, 1.0), np.nan)

    def cnt(mask: np.ndarray) -> np.ndarray:
        return np.bincount(gi, weights=mask.astype(np.float64), minlength=ng)

    out: dict[str, np.ndarray] = {}
    n_int = np.bincount(gi, minlength=ng).astype(np.float64)
    out["n_interactions"] = n_int
    out["n_watched_10s"] = cnt(spent > TIMESPENT_SECONDS)
    out["n_complete_half"] = cnt(np.nan_to_num(completion, nan=0.0) >= COMPLETION_POSITIVE)
    for f in _FLAGS:
        out[f"n_{f}"] = cnt(df[f].to_numpy().astype(bool))
    out["timespent_total"] = np.bincount(gi, weights=spent, minlength=ng)
    out["timespent_mean"] = out["timespent_total"] / np.maximum(n_int, 1.0)
    has_c = ~np.isnan(completion)
    c = np.where(has_c, np.minimum(completion, COMPLETION_CLIP), 0.0)
    n_c = cnt(has_c)
    mean_c = np.bincount(gi, weights=c, minlength=ng) / np.maximum(n_c, 1.0)
    mean_c2 = np.bincount(gi, weights=c * c, minlength=ng) / np.maximum(n_c, 1.0)
    out["completion_mean"] = np.where(n_c > 0, mean_c, 0.0)
    out["completion_std"] = np.where(n_c > 0, np.sqrt(np.maximum(mean_c2 - mean_c**2, 0.0)), 0.0)
    d = np.where(has_c, duration, 0.0)
    out["duration_mean"] = np.where(n_c > 0, np.bincount(gi, weights=d, minlength=ng) / np.maximum(n_c, 1.0), 0.0)

    per_author = pd.DataFrame({"g": gi, "a": author}).groupby(["g", "a"], sort=False).size()
    by_g = per_author.groupby(level=0)
    n_auth = np.zeros(ng)
    top = np.zeros(ng)
    if len(per_author):
        n_auth[by_g.size().index.to_numpy()] = by_g.size().to_numpy()
        top[by_g.max().index.to_numpy()] = by_g.max().to_numpy()
    out["n_distinct_authors"] = n_auth
    out["distinct_authors_per_interaction"] = n_auth / np.maximum(n_int, 1.0)
    out["top_author_share"] = top / np.maximum(n_int, 1.0)
    out["author_repeat_mean"] = n_int / np.maximum(n_auth, 1.0)
    out["author_repeat_max"] = top

    for name, k in (("place", N_PLACE), ("platform", N_PLATFORM), ("agent", N_AGENT)):
        sh = shares(df[name].to_numpy(dtype=np.int64), gi, ng, k + 1)
        for i in range(k):
            out[f"{name}_share_{i:02d}"] = sh[:, i]
        out[f"{name}_share_other"] = sh[:, k]
        out[f"main_{name}"] = argmax_code(sh)

    frame = pd.DataFrame({"user_id": user_key(uid[first]), "week": np.full(ng, week, dtype=np.int64)})
    for col in columns():
        frame[col.name] = out[col.name].astype(np.int16 if col.kind == "enum" else np.float32)
    return frame, int(np.count_nonzero(~hit))


def land(raw_dir: Path, out_dir: Path, *, max_rows_per_week: int | None = None, log=print) -> dict[str, Any]:
    """`<raw_dir>/subsamples/ur0.01/{train,validation}/week_XX.parquet` → `<out_dir>` 中间表。"""
    import pyarrow.parquet as pq

    raw_dir = Path(raw_dir)
    files = week_files(raw_dir)
    items_path = raw_dir / ITEMS_FILE
    if not items_path.is_file():
        raise WeeklyError(f"{items_path} 不存在；作者和时长列要用它")
    items = _ItemTable(items_path)
    n_weeks = max(files) + 1
    frames: list[pd.DataFrame] = []
    rows_per_week: list[int] = []
    fps: list[str] = []
    unmatched = 0
    for w in range(n_weeks):
        pf = pq.ParquetFile(files[w])
        missing = sorted(set(_READ_COLUMNS) - set(pf.schema_arrow.names))
        if missing:
            raise WeeklyError(f"{files[w].name} 缺字段 {missing}")
        df = pf.read(columns=_READ_COLUMNS).to_pandas()
        if max_rows_per_week is not None:
            df = df.iloc[:max_rows_per_week]
        rows_per_week.append(len(df))
        fps.append(
            week_fingerprints(
                np.zeros(len(df), dtype=np.int64),
                [df["user_id"].to_numpy(), df["item_id"].to_numpy()],
                1,
            )[0]
        )
        agg, miss = aggregate_week(df, w, items)
        unmatched += miss
        frames.append(agg)
        log(f"  周 {w:02d}：{len(df):,} 行，{len(agg):,} 个用户")
    manifest = load_manifest(raw_dir)
    byte_dups: list[tuple[int, int]] = []
    if manifest:
        by_sha: dict[str, int] = {}
        for f in manifest["files"]:
            m = _WEEK_RE.search(f["path"])
            if m and f.get("sha256"):
                w = int(m.group(1))
                if f["sha256"] in by_sha:
                    byte_dups.append((by_sha[f["sha256"]], w))
                by_sha[f["sha256"]] = w
    dups = duplicate_weeks(fps)
    checks = {
        "raw_rows": int(sum(rows_per_week)),
        "truncated_at_max_rows_per_week": max_rows_per_week,
        "timestamp": {
            "field": None,
            "meaning": "数据里没有时间戳字段；周期号就是周文件编号，精度一周，无时区可言。周内只有行序。",
        },
        "rows_per_week": rows_per_week,
        "week_fingerprints": fps,
        "duplicate_weeks": dups,
        "byte_identical_week_files": byte_dups,
        "rows_without_item_metadata": unmatched,
    }
    if dups or byte_dups:
        raise WeeklyError(f"有逐行相同的周：{dups or byte_dups}（04 §6.2）；适配器不静默合并，先查原始数据")
    write_store(
        out_dir,
        dataset="vk_lsvd",
        columns=columns(),
        frames=frames,
        n_weeks=n_weeks,
        checks=checks,
        source=manifest,
    )
    return checks
