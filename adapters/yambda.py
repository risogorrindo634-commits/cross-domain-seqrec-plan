"""Yambda 合并事件流转用户周表。时间戳是按五秒取整的相对秒数。"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import threading

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from panel_io import repertoire as profile

WEEK = 7 * 86400
WEEKS = 32  # 只到 A03 的标签末周，不构造锁定面板
FIELDS = (
    "events",
    "listens",
    "qualified",
    "tracks",
    "days",
    "likes",
    "dislikes",
    "unlikes",
    "undislikes",
    "organic_ratio",
    "played_ratio",
    "seconds",
    "recency_hours",
    "qualified_ratio",
)


def _check_development_events(batch):
    """01§3、§8、§9：不要把空值、负值或小数标识静默转换为另一个用户或曲目。"""
    required = {"uid", "timestamp", "item_id", "event_type", "is_organic",
                "played_ratio_pct", "track_length_seconds"}
    if len(batch.schema.names) != len(required) or set(batch.schema.names) != required:
        raise ValueError("01§3、§9：首轮开发事件缺项或混入未经核对的列")
    for name in ("uid", "timestamp", "item_id", "is_organic"):
        field = batch.column(name)
        if field.null_count or not pa.types.is_integer(field.type):
            raise ValueError(f"01§3、§9：事件列 {name} 必须为非空整数")
        # 用户和曲目均按公开平表的无符号 32 位编号处理。位移拼接前先检查范围。
        high = 1 if name == "is_organic" else 2**32 - 1
        if len(field) and (pc.min(field).as_py() < 0 or pc.max(field).as_py() > high):
            raise ValueError(f"01§3、§9：事件列 {name} 超出范围")
    if batch.column("event_type").null_count:
        raise ValueError("01§3：开发事件类型缺失")


def summarize(batch, *, detail=False, listens=False, sessions=False, repertoire=False, interval=False,
              early_items=None, first_round=False):
    """输入只含完整用户。按周计数，曲目数按用户、周和物品联合去重。"""

    def col(name):
        return batch.column(name).to_numpy(zero_copy_only=False)

    if type(first_round) is not bool or (first_round and (
            not interval or not repertoire or early_items is None or listens or sessions)):
        raise ValueError("01§3、§9：首轮五窗只能使用冻结曲目、复听及时距的联合数据")
    if first_round:
        _check_development_events(batch)
    if early_items is not None and not interval:
        raise ValueError("01 §3：早期曲目必须与播放时距和复听明细共同生成")
    if interval:
        if not repertoire or col("timestamp").dtype.kind not in "iu":
            raise ValueError("01 §3：播放时距需要复听周表和整数相对秒")
    u, t = col("uid").astype(np.int64), col("timestamp").astype(np.int64)
    if np.any(u[1:] < u[:-1]) or np.any((u[1:] == u[:-1]) & (t[1:] < t[:-1])):
        raise ValueError("01 §3：事件没有按用户及相对时间排序")
    if np.any(t < 0) or np.any(u < 0):
        raise ValueError("01 §3：相对时间或用户编号为负")
    wk = t // WEEK
    if first_round and np.any(wk >= WEEKS):
        raise ValueError("01§2.1、§9：首轮输入超出开发事件边界")
    key = (u << 16) + wk
    start = np.r_[0, 1 + np.flatnonzero(np.diff(key))]
    end = np.r_[start[1:], len(t)]
    event = batch.column("event_type")
    flags = [
        pc.equal(event, name).to_numpy(zero_copy_only=False)
        for name in ("listen", "like", "dislike", "unlike", "undislike")
    ]
    if not np.logical_or.reduce(flags).all():
        raise ValueError("01 §3：发现未登记的事件类型")
    listen = flags[0]
    ratio = np.where(listen, col("played_ratio_pct"), 0)
    duration = np.where(listen, col("track_length_seconds"), 0)
    if first_round and any(
        value.dtype.kind not in "iuf" or (value < 0).any() or (value > bound).any()
        or not np.array_equal(value, value.round())
        for value, bound in ((ratio, 2**16 - 1), (duration, 2**32 - 1))
    ):
        raise ValueError("01§3、§8：收听字段须为有效整数，允许有重复播放的比例超过 100")
    if not (np.isfinite(ratio).all() and np.isfinite(duration).all()):
        raise ValueError("01 §3：收听缺少时长或播放比例")

    def sums(x):
        return np.add.reduceat(x, start)

    n = sums(listen)
    q = sums(listen & (ratio >= 50))
    row = np.repeat(np.arange(len(start), dtype=np.int64), end - start)
    pairs = np.unique((row[listen] << 32) + col("item_id")[listen].astype(np.int64))
    tracks = np.bincount(pairs >> 32, minlength=len(start))
    days = sums(np.r_[True, np.diff(t // 86400) != 0] | np.r_[True, np.diff(key) != 0])
    values = (
        end - start,
        n,
        q,
        tracks,
        days,
        *(sums(f) for f in flags[1:]),
        sums(col("is_organic")) / (end - start),
        sums(ratio) / np.maximum(n, 1),
        sums(duration.astype(float) * ratio / 100),
        ((wk[start] + 1) * WEEK - t[end - 1]) / 3600,
        q / np.maximum(n, 1),
    )
    extra = {}
    if repertoire and (listens or sessions):
        raise ValueError("01 §3：复听周表不能追加收听尾序列或兴趣会话序列")
    if detail or listens or sessions or repertoire:
        from adapters.intraweek import summarize_detail
        extra = summarize_detail(t, row, listen, listen & (ratio >= 50),
                                 duration.astype(float) * ratio / 100, len(start))
    if repertoire:
        from adapters.repertoire import counts, _last_week

        # 只对获批的开发窗口生成明细。旧版仍以第 19 周为界。
        last = _last_week(first_round)
        good = listen & (ratio >= 50) & (wk <= last)
        values_by_day = counts(
            u[good], row[good], t[good], col("item_id")[good], ratio[good],
            duration[good], col("is_organic")[good], len(start), development=first_round,
        )
        extra.update(zip(profile.FIELDS, values_by_day.T, strict=True))
        if interval:
            from adapters.interval import counts as interval_counts

            # 取全部收听，短听可影响下一条的间隔。喜欢等反馈不参与相邻关系。
            past = listen & (wk <= last)
            gaps = interval_counts(
                u[past], row[past], t[past], duration[past], ratio[past],
                col("is_organic")[past], len(start), development=first_round,
            )
            extra.update(zip(profile.INTERVAL_FIELDS, gaps.T, strict=True))
            if early_items is not None:
                from panel_io import taste

                pooled = early_items.pool(row[past], wk[past], col("item_id")[past], ratio[past], len(start))
                extra.update(zip(taste.FIELDS, pooled.T, strict=True))
    if sessions:
        from adapters.session import summarize as summarize_sessions
        extra.update(summarize_sessions(u[listen], t[listen], row[listen], col("item_id")[listen],
                                        ratio[listen], duration[listen], col("is_organic")[listen], len(start)))
    if listens:
        from adapters.listens import tail_events
        extra.update(tail_events(row, t, listen, ratio, duration, col("is_organic"),
                                 col("item_id"), len(start)))
    return pa.table(
        dict(
            uid=u[start],
            week=wk[start],
            **extra,
            **{k: v.astype(np.float32) for k, v in zip(FIELDS, values, strict=True)},
        )
    )


def aggregate(path, out, batch_size=524288, *, detail=False, listens=False, sessions=False,
              repertoire=False, interval=False, early_items=None, first_round=False, workers=1):
    """保留每批末用户，防止跨批次拆开同一用户。先按时间过滤再计算特征。"""
    if type(workers) is not int or not 1 <= workers <= 16 or (workers > 1 and first_round is not True):
        raise ValueError("01§3、03§4：只有首轮独立准备支持并行，线程数应在 1 至 16 之间")
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".partial")
    tail = []
    writer = None
    previous = -1
    if type(first_round) is not bool or (first_round and (early_items is None or not interval or not repertoire)):
        raise ValueError("01§3、§9：首轮排布要求冻结首窗曲目")
    weeks = profile.WEEKS if repertoire and not first_round else WEEKS
    covered = np.zeros(weeks, dtype=np.int64)
    frozen = None
    if early_items is not None:
        from adapters.taste import FrozenItems, METADATA

        if not interval or not repertoire or listens or sessions:
            raise ValueError("01 §3：早期曲目只能追加在带时距的复听周表中")
        frozen = FrozenItems.load(early_items)
        totals = np.zeros(weeks, dtype=np.int64)

    # 01§9：曲目坐标固定，只共用只读权重。每个线程单独保管索引缓存及到访位图。
    local = threading.local()
    bitmaps = []
    pending = deque()

    def initialize():
        local.items = replace(frozen, keys=frozen.keys.copy(deep=True), seen=np.zeros_like(frozen.seen))
        bitmaps.append(local.items.seen)

    def compute(b):
        items = frozen if workers == 1 else local.items
        return summarize(b, detail=detail, listens=listens, sessions=sessions,
                         repertoire=repertoire, interval=interval, early_items=items, first_round=first_round)

    def write(table):
        nonlocal previous, writer
        if frozen is not None:
            table = table.replace_schema_metadata({METADATA: frozen.metadata})
            np.add.at(totals, table["week"].to_numpy(), table["listens"].to_numpy().astype(np.int64))
        if table["uid"][0].as_py() <= previous:
            raise ValueError("01 §3：跨批用户乱序")
        previous = table["uid"][-1].as_py()
        np.add.at(covered, table["week"].to_numpy(), table["events"].to_numpy().astype(np.int64))
        if writer is None:
            writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
        writer.write_table(table)

    pool = ThreadPoolExecutor(max_workers=workers, initializer=initialize) if workers > 1 else None

    def emit(b):
        if b.num_rows == 0:
            return
        if pool is None:
            write(compute(b))
            return
        # 先分完整用户再并行。只由主线程按读取顺序写出，避免改变分片顺序及复现指纹。
        pending.append(pool.submit(compute, b))
        if len(pending) >= 2 * workers:
            write(pending.popleft().result())

    try:
        for b in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
            # 保护端接收的是已获准、独立截断的事件。越界直接拒绝，不用过滤来掩盖错挂源。
            if first_round:
                time = b.column("timestamp")
                if (time.null_count or not pa.types.is_integer(time.type)
                        or pc.any(pc.greater_equal(time, weeks * WEEK)).as_py()):
                    raise ValueError("01§2.1、§9：开发事件尚未在授权边界截断")
            b = b.filter(pc.less(b.column("timestamp"), weeks * WEEK))
            if b.num_rows == 0:
                continue
            # 只在新批次内查找末用户。超长用户跨多批时不反复拼表、复制整段用户编号。
            b = pa.Table.from_batches([b])
            ids = b.column("uid").to_numpy()
            cut = int(np.searchsorted(ids, ids[-1]))
            if cut:
                tail.append(b.slice(0, cut))
            # 整批只有一个新用户时也要送出上一人的完整尾批。
            if cut or (tail and tail[-1]["uid"][-1].as_py() != ids[-1]):
                emit(pa.concat_tables(tail))
                tail.clear()
            tail.append(b.slice(cut))
        if tail:
            emit(pa.concat_tables(tail))
        while pending:
            write(pending.popleft().result())
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if writer is not None:
            writer.close()
    for seen in bitmaps:
        frozen.seen |= seen
    if (covered == 0).any():
        raise ValueError("01 §3：存在整周没有事件，无法确认标签窗")
    if frozen is not None and (not frozen.seen.all() or totals[:len(frozen.weeks)].tolist() != frozen.weeks):
        raise ValueError("01 §9：事件源的首窗曲目或逐周收听量与冻结词表不符")
    temp.replace(out)
    if not first_round:
        print(out, covered.tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("events", type=Path)
    p.add_argument("weekly", type=Path)
    p.add_argument("--detail", action="store_true", help="追加周内日序列和会话摘要")
    p.add_argument("--listens", action="store_true", help="同时保留周末尾收听序列和曲目编码")
    p.add_argument("--sessions", action="store_true", help="保留兴趣、质量和真实会话事件")
    p.add_argument("--repertoire", action="store_true", help="按过去 28 天复听日数分组，只准备早期四窗")
    p.add_argument("--interval", action="store_true", help="与 --repertoire 同用，分解周内相邻收听时距")
    p.add_argument("--early-items", type=Path, help="带时距的 5b 复听周表使用首窗末冻结的曲目目录")
    a = p.parse_args()
    aggregate(a.events, a.weekly, detail=a.detail, listens=a.listens, sessions=a.sessions,
              repertoire=a.repertoire, interval=a.interval, early_items=a.early_items)
