"""Yambda 落地：流式读 `multi_event.parquet`，按（用户，周）聚合。

4.8 亿行不能一次装进内存（03 §4.1 也要求分片流式读）。文件按 `(uid, timestamp)` 排好，
所以按批读、把每批最后一个用户的行留到下一批，每次处理的都是**完整的用户**：会话、
间隔、重复这些要看一个人前后事件的列才算得对。顺序不对会直接报错，因为这条假设一破，
上面三类列就静默算错。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from adapters.download import load_manifest
from adapters.weekly import (
    SECONDS_PER_WEEK,
    WeeklyColumn,
    WeeklyError,
    argmax_code,
    duplicate_weeks,
    merge_fingerprints,
    shares,
    user_key,
    week_fingerprints,
    write_store,
)

RAW_FILE = "flat/500m/multi_event.parquet"
EVENT_TYPES: tuple[str, ...] = ("listen", "like", "dislike", "unlike", "undislike")
#: 方案「固定周聚合列」：会话按间隔超过 30 分钟切。
SESSION_GAP_SECONDS = 30 * 60
#: Listen+ 的口径（方案）：played_ratio_pct ≥ 50。数据卡也说「播放超过一半算听过」。
LISTEN_PLUS_PCT = 50
#: 论文：约 11 个月（300 天训练 + 30 分钟间隔 + 1 天测试）。单位判别用的合理区间。
EXPECTED_SPAN_DAYS = (200, 400)
#: 主导时段的枚举：一天切 6 段，每段 4 小时（方案「枚举列」：本周主导的小时段 0 到 5）。
HOUR_BLOCKS = 6

_COUNTS = ("listen", "listen_plus", "like", "dislike", "unlike", "undislike")


def columns() -> tuple[WeeklyColumn, ...]:
    """65 个数值列加 1 个枚举列，和方案「固定周聚合列」表的 Yambda 一栏逐组对应。"""
    cols: list[WeeklyColumn] = []
    for c in _COUNTS:
        cols.append(WeeklyColumn(f"n_{c}", transform="log1p", group="count"))
    cols += [
        WeeklyColumn("listen_seconds", transform="log1p", group="duration", note="Σ played_ratio × track_length"),
        WeeklyColumn("played_ratio_mean", group="duration", note="played_ratio_pct / 100 的均值，可大于 1（重播）"),
        WeeklyColumn("played_ratio_std", group="duration"),
        WeeklyColumn("track_length_mean", transform="log1p", group="duration"),
        WeeklyColumn("n_distinct_tracks", transform="log1p", group="diversity"),
        WeeklyColumn("distinct_per_listen", group="diversity"),
        WeeklyColumn("top_track_share", group="diversity"),
        WeeklyColumn("repeat_mean", transform="log1p", group="repeat", note="每首不同音轨本周被听的次数的均值"),
        WeeklyColumn("repeat_max", transform="log1p", group="repeat"),
    ]
    for c in _COUNTS:
        cols.append(WeeklyColumn(f"n_{c}_organic", transform="log1p", group="source"))
        cols.append(WeeklyColumn(f"n_{c}_algorithmic", transform="log1p", group="source"))
    cols += [
        WeeklyColumn("n_sessions", transform="log1p", group="session"),
        WeeklyColumn("events_per_session", transform="log1p", group="session"),
        WeeklyColumn("session_seconds_mean", transform="log1p", group="session"),
        WeeklyColumn("session_seconds_max", transform="log1p", group="session"),
    ]
    cols += [WeeklyColumn(f"hour_share_{h:02d}", group="rhythm", note="相对 T_start 的相位") for h in range(24)]
    cols += [WeeklyColumn(f"dow_share_{d}", group="rhythm", note="相对 T_start 的相位") for d in range(7)]
    cols += [
        WeeklyColumn("gap_log_mean", group="interval", note="相邻事件间隔 log1p 秒，已是对数尺度"),
        WeeklyColumn("gap_log_median", group="interval"),
        WeeklyColumn("gap_log_max", group="interval"),
    ]
    cols.append(WeeklyColumn("main_hour_block", kind="enum", n_values=HOUR_BLOCKS, group="rhythm"))
    return tuple(cols)


# ---------------------------------------------------------------- 时间戳单位


@dataclass(frozen=True)
class TimestampUnit:
    seconds_per_unit: int  # 1：已经是秒；5：存的是 5 秒格
    max_raw: int
    span_days: float
    how: str


def detect_timestamp_unit(max_raw: int, forced: str = "auto") -> TimestampUnit:
    """按最大时间戳判单位：存的是秒，还是 5 秒格。两种都不像约 11 个月就报错。"""
    lo, hi = EXPECTED_SPAN_DAYS
    if forced in ("seconds", "5s"):
        spu = 1 if forced == "seconds" else 5
        return TimestampUnit(spu, max_raw, max_raw * spu / 86400, f"命令行指定 {forced}")
    as_seconds = max_raw / 86400
    as_bins = max_raw * 5 / 86400
    if lo <= as_seconds <= hi:
        return TimestampUnit(1, max_raw, as_seconds, f"最大值按秒算是 {as_seconds:.1f} 天，落在 {lo}–{hi} 天")
    if lo <= as_bins <= hi:
        return TimestampUnit(5, max_raw, as_bins, f"最大值按 5 秒格算是 {as_bins:.1f} 天，落在 {lo}–{hi} 天")
    raise WeeklyError(
        f"时间戳最大值 {max_raw}：按秒是 {as_seconds:.1f} 天，按 5 秒格是 {as_bins:.1f} 天，"
        f"都不在论文说的约 11 个月（{lo}–{hi} 天）里。先核对数据，或用 --timestamp-unit 指定"
    )


def max_timestamp(path: Path) -> int:
    """优先用 parquet 的列统计（不读数据）；没有统计再扫一遍时间戳列。"""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    idx = pf.schema_arrow.get_field_index("timestamp")
    best: int | None = None
    md = pf.metadata
    for i in range(md.num_row_groups):
        stats = md.row_group(i).column(idx).statistics
        if stats is None or not stats.has_min_max:
            best = None
            break
        best = int(stats.max) if best is None else max(best, int(stats.max))
    if best is not None:
        return best
    out = 0
    for batch in pf.iter_batches(columns=["timestamp"], batch_size=5_000_000):
        out = max(out, int(pc.max(batch.column(0)).as_py() or 0))
    return out


# ---------------------------------------------------------------- 一块完整用户的聚合


def _event_codes(values: pd.Series) -> np.ndarray:
    """`event_type` → 0…4。字典编码或字符串都认；数字编码含义不明，直接报错。"""
    if pd.api.types.is_integer_dtype(values):
        raise WeeklyError("event_type 是整数编码，数据卡只给了字符串取值，无法确定映射；先核对数据")
    s = values.astype(str).str.lower()
    codes = np.full(len(s), -1, dtype=np.int8)
    for i, name in enumerate(EVENT_TYPES):
        codes[(s == name).to_numpy()] = i
    if (codes < 0).any():
        bad = sorted(set(s[codes < 0].unique().tolist()))[:5]
        raise WeeklyError(f"event_type 出现数据卡里没有的取值 {bad}")
    return codes


def aggregate_chunk(
    df: pd.DataFrame, *, seconds_per_unit: int, week_offset: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """一块完整用户的事件 → 每个（用户，周）一行。返回（聚合表，每行事件的周号，事件类型编码）。"""
    uid = df["uid"].to_numpy(dtype=np.int64)
    ts = df["timestamp"].to_numpy(dtype=np.int64) * seconds_per_unit + week_offset
    if len(uid) > 1:
        du = np.diff(uid)
        dt = np.diff(ts)
        if (du < 0).any() or ((du == 0) & (dt < 0)).any():
            raise WeeklyError("multi_event 没有按 (uid, timestamp) 升序；会话、间隔、重复列会静默算错，停下")
    if (ts < 0).any():
        raise WeeklyError("时间戳加上 week_offset 之后出现负数")
    week = ts // SECONDS_PER_WEEK
    et = _event_codes(df["event_type"])
    organic = df["is_organic"].to_numpy(dtype=np.int64) == 1
    ratio = pd.to_numeric(df["played_ratio_pct"], errors="coerce").to_numpy(dtype=np.float64)
    length = pd.to_numeric(df["track_length_seconds"], errors="coerce").to_numpy(dtype=np.float64)
    item = df["item_id"].to_numpy(dtype=np.int64)

    n = len(uid)
    new_group = np.ones(n, dtype=bool)
    if n > 1:
        new_group[1:] = (uid[1:] != uid[:-1]) | (week[1:] != week[:-1])
    gi = np.cumsum(new_group) - 1
    ng = int(gi[-1]) + 1 if n else 0
    first = np.flatnonzero(new_group)

    def cnt(mask: np.ndarray) -> np.ndarray:
        return np.bincount(gi, weights=mask.astype(np.float64), minlength=ng)

    is_listen = et == 0
    masks = {
        "listen": is_listen,
        "listen_plus": is_listen & (np.nan_to_num(ratio, nan=0.0) >= LISTEN_PLUS_PCT),
        "like": et == 1,
        "dislike": et == 2,
        "unlike": et == 3,
        "undislike": et == 4,
    }
    out: dict[str, np.ndarray] = {}
    for name, m in masks.items():
        out[f"n_{name}"] = cnt(m)
        out[f"n_{name}_organic"] = cnt(m & organic)
        out[f"n_{name}_algorithmic"] = out[f"n_{name}"] - out[f"n_{name}_organic"]

    n_listen = out["n_listen"]
    r = np.where(is_listen, np.nan_to_num(ratio / 100.0, nan=0.0), 0.0)
    ln = np.where(is_listen, np.nan_to_num(length, nan=0.0), 0.0)
    safe = np.maximum(n_listen, 1.0)
    out["listen_seconds"] = np.bincount(gi, weights=r * ln, minlength=ng)
    mean_r = np.bincount(gi, weights=r, minlength=ng) / safe
    mean_r2 = np.bincount(gi, weights=r * r, minlength=ng) / safe
    out["played_ratio_mean"] = np.where(n_listen > 0, mean_r, 0.0)
    out["played_ratio_std"] = np.where(n_listen > 0, np.sqrt(np.maximum(mean_r2 - mean_r**2, 0.0)), 0.0)
    out["track_length_mean"] = np.where(n_listen > 0, np.bincount(gi, weights=ln, minlength=ng) / safe, 0.0)

    # 多样性与重复：只看 listen
    lis = pd.DataFrame({"g": gi[is_listen], "item": item[is_listen]})
    per_track = lis.groupby(["g", "item"], sort=False).size()
    by_g = per_track.groupby(level=0)
    n_distinct = np.zeros(ng)
    top = np.zeros(ng)
    if len(per_track):
        n_distinct[by_g.size().index.to_numpy()] = by_g.size().to_numpy()
        top[by_g.max().index.to_numpy()] = by_g.max().to_numpy()
    has = n_listen > 0
    out["n_distinct_tracks"] = n_distinct
    out["distinct_per_listen"] = np.where(has, n_distinct / safe, 0.0)
    out["top_track_share"] = np.where(has, top / safe, 0.0)
    out["repeat_mean"] = np.where(n_distinct > 0, n_listen / np.maximum(n_distinct, 1.0), 0.0)
    out["repeat_max"] = top

    # 会话与间隔：组内相邻事件
    gap = np.zeros(n, dtype=np.float64)
    if n > 1:
        gap[1:] = ts[1:] - ts[:-1]
    gap[new_group] = np.nan  # 每组第一条没有前一条
    new_session = new_group | (np.nan_to_num(gap, nan=0.0) > SESSION_GAP_SECONDS)
    sid = np.cumsum(new_session) - 1
    n_sess_total = int(sid[-1]) + 1 if n else 0
    sess_first = np.flatnonzero(new_session)
    sess_last = np.r_[sess_first[1:] - 1, n - 1] if n else np.array([], dtype=np.int64)
    sess_dur = (ts[sess_last] - ts[sess_first]).astype(np.float64) if n else np.array([])
    sess_group = gi[sess_first] if n else np.array([], dtype=np.int64)
    n_events = np.bincount(gi, minlength=ng).astype(np.float64)
    n_sessions = np.bincount(sess_group, minlength=ng).astype(np.float64)
    out["n_sessions"] = n_sessions
    out["events_per_session"] = n_events / np.maximum(n_sessions, 1.0)
    out["session_seconds_mean"] = np.bincount(sess_group, weights=sess_dur, minlength=ng) / np.maximum(n_sessions, 1.0)
    smax = np.zeros(ng)
    if n_sess_total:
        np.maximum.at(smax, sess_group, sess_dur)
    out["session_seconds_max"] = smax

    lg = pd.Series(np.log1p(gap)).groupby(gi)
    out["gap_log_mean"] = np.nan_to_num(lg.mean().reindex(range(ng)).to_numpy(), nan=0.0)
    out["gap_log_median"] = np.nan_to_num(lg.median().reindex(range(ng)).to_numpy(), nan=0.0)
    out["gap_log_max"] = np.nan_to_num(lg.max().reindex(range(ng)).to_numpy(), nan=0.0)

    hour = (ts % 86400) // 3600
    hs = shares(hour, gi, ng, 24)
    for h in range(24):
        out[f"hour_share_{h:02d}"] = hs[:, h]
    ds = shares((ts // 86400) % 7, gi, ng, 7)
    for d in range(7):
        out[f"dow_share_{d}"] = ds[:, d]
    out["main_hour_block"] = argmax_code(hs.reshape(ng, HOUR_BLOCKS, 24 // HOUR_BLOCKS).sum(axis=2))

    frame = pd.DataFrame({"user_id": user_key(uid[first]), "week": week[first].astype(np.int64)})
    for c in columns():
        frame[c.name] = out[c.name].astype(np.int16 if c.kind == "enum" else np.float32)
    return frame, week, et


# ---------------------------------------------------------------- 流式主循环

_READ_COLUMNS = ["uid", "item_id", "timestamp", "is_organic", "event_type", "played_ratio_pct", "track_length_seconds"]


def _complete_user_chunks(path: Path, batch_rows: int, max_rows: int | None) -> Iterator[pd.DataFrame]:
    """按批读，把每批最后一个用户的行留到下一批，产出的每块都是完整用户。"""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    missing = sorted(set(_READ_COLUMNS) - set(pf.schema_arrow.names))
    if missing:
        raise WeeklyError(f"{path.name} 缺字段 {missing}；数据卡写的是 {_READ_COLUMNS}")
    carry: pd.DataFrame | None = None
    seen = 0
    for batch in pf.iter_batches(columns=_READ_COLUMNS, batch_size=batch_rows):
        df = batch.to_pandas()
        if max_rows is not None and seen + len(df) > max_rows:
            df = df.iloc[: max_rows - seen]
        seen += len(df)
        if carry is not None and len(carry):
            df = pd.concat([carry, df], ignore_index=True)
        if not len(df):
            continue
        last = df["uid"].iloc[-1]
        cut = int(np.searchsorted(df["uid"].to_numpy(), last, side="left"))
        if cut == 0:  # 整批都是同一个用户
            carry = df
        else:
            carry = df.iloc[cut:].reset_index(drop=True)
            yield df.iloc[:cut].reset_index(drop=True)
        if max_rows is not None and seen >= max_rows:
            break
    if carry is not None and len(carry):
        yield carry


def land(
    raw_dir: Path,
    out_dir: Path,
    *,
    batch_rows: int = 5_000_000,
    max_rows: int | None = None,
    timestamp_unit: str = "auto",
    week_offset_seconds: int = 0,
    log=print,
) -> dict[str, Any]:
    """`<raw_dir>/flat/500m/multi_event.parquet` → `<out_dir>` 中间表。返回落地核对结果。"""
    raw_dir = Path(raw_dir)
    path = raw_dir / RAW_FILE
    if not path.is_file():
        raise WeeklyError(f"{path} 不存在；先跑 python3 -m adapters.download yambda --out …")
    unit = detect_timestamp_unit(max_timestamp(path), timestamp_unit)
    log(f"时间戳：{unit.how}，按 {unit.seconds_per_unit} 秒/单位")
    n_weeks = int((unit.max_raw * unit.seconds_per_unit + week_offset_seconds) // SECONDS_PER_WEEK) + 1

    frames: list[pd.DataFrame] = []
    fps: list[list[str]] = []
    rows_per_week = np.zeros(n_weeks, dtype=np.int64)
    not_mult5 = 0
    n_rows = 0
    for chunk in _complete_user_chunks(path, batch_rows, max_rows):
        raw_ts = chunk["timestamp"].to_numpy(dtype=np.int64)
        if unit.seconds_per_unit == 1:
            not_mult5 += int(np.count_nonzero(raw_ts % 5))
        agg, week, codes = aggregate_chunk(chunk, seconds_per_unit=unit.seconds_per_unit, week_offset=week_offset_seconds)
        frames.append(agg)
        rows_per_week += np.bincount(week, minlength=n_weeks)[:n_weeks]
        within = (raw_ts * unit.seconds_per_unit + week_offset_seconds) % SECONDS_PER_WEEK
        fps.append(
            week_fingerprints(
                week,
                [chunk["uid"].to_numpy(), chunk["item_id"].to_numpy(), within, codes],
                n_weeks,
            )
        )
        n_rows += len(chunk)
        log(f"  已聚合 {n_rows:,} 行")
    fingerprints = merge_fingerprints(fps)
    dups = duplicate_weeks(fingerprints)
    checks = {
        "raw_rows": n_rows,
        "truncated_at_max_rows": max_rows,
        "timestamp": {
            "field": "timestamp",
            "meaning": "距数据集第一条事件的时间（论文 3.3 节公式），无时区、无日历锚点",
            "seconds_per_unit": unit.seconds_per_unit,
            "max_raw": unit.max_raw,
            "span_days": round(unit.span_days, 2),
            "unit_detected_by": unit.how,
            "rows_not_multiple_of_5s": not_mult5 if unit.seconds_per_unit == 1 else None,
            "week_offset_seconds": week_offset_seconds,
        },
        "rows_per_week": rows_per_week.tolist(),
        "week_fingerprints": fingerprints,
        "duplicate_weeks": dups,
    }
    if dups:
        raise WeeklyError(f"这些周逐行相同：{dups}（04 §6.2）；适配器不静默合并，先查原始数据")
    write_store(
        out_dir,
        dataset="yambda",
        columns=columns(),
        frames=frames,
        n_weeks=n_weeks,
        checks=checks,
        source=load_manifest(raw_dir),
    )
    return checks
