"""把相对秒和当前曲的播放量对齐。只比较同一用户周内相邻的两次收听。"""

import numpy as np

from panel_io.repertoire import INTERVAL_BUCKETS, INTERVAL_COUNTS, INTERVAL_FIELDS
from adapters.repertoire import _last_week

WEEK_SECONDS = 7 * 86400


def _integer(x):
    # 原始比例可能超过 100，不能截断。空值与小数不能静默当成零或截整。
    if (
        x.ndim != 1 or x.dtype.kind not in "biuf" or not np.isfinite(x).all()
        or (x < 0).any() or (x > np.iinfo(np.int32).max).any()
        or (x.dtype.kind == "f" and not np.array_equal(x, x.round()))
    ):
        raise ValueError("01 §3、§6：播放时距需要非负整秒、整数比例和合法的来源")
    return x.astype(np.int64, copy=False)


def counts(uid, row, time, duration, ratio, organic, n, *, development=False):
    """保留同秒原顺序。开头或间隔达半小时算新段，首条不引用上一段。"""
    if (
        n < 0 or len({len(v) for v in (uid, row, time, duration, ratio, organic)}) != 1
        or uid.ndim != 1 or uid.dtype.kind not in "iu" or (uid < 0).any()
        or row.ndim != 1 or row.dtype.kind not in "iu" or (row < 0).any() or (row >= n).any()
    ):
        raise ValueError("01 §3：时距输入没有对齐用户周")
    t, length, p, source = map(_integer, (time, duration, ratio, organic))
    last = _last_week(development)
    if not len(row):
        return np.zeros((n, len(INTERVAL_FIELDS)), dtype=np.float32)
    same = uid[1:] == uid[:-1]
    week = t // WEEK_SECONDS
    if (
        (week > last).any() or (source > 1).any()
        or (uid[1:] < uid[:-1]).any() or (same & (t[1:] < t[:-1])).any()
        or (row[1:] < row[:-1]).any()
        or not np.array_equal(row[1:] == row[:-1], same & (week[1:] == week[:-1]))
    ):
        raise ValueError("01 §3、§9：时距输入乱序、越窗、串组或来源异常")

    gap = np.diff(t, prepend=t[0])
    first = np.r_[True, row[1:] != row[:-1]] | (gap >= 1800)
    # 以百分之一秒计量，先扩宽再相乘。±5 秒是考虑原始时间量化的闭区间。
    delta = 100 * gap - length * p
    bucket = np.select([first, gap == 0, delta < -500, delta <= 500], [0, 1, 2, 3], default=4)
    q = p >= 50
    previous = np.r_[False, q[:-1]] & ~first
    width = len(INTERVAL_BUCKETS)
    key = row.astype(np.int64) * width + bucket
    result = np.column_stack([
        np.bincount(key, weights=v, minlength=n * width)
        for v in (None, q, q & (source == 1), p >= 90, p < 10, previous)
    ]).reshape(n, -1)
    if (result > 2**24).any():
        raise ValueError("01 §6：时距计数超过单精度精确整数范围")
    return result.astype(np.float32)


def check(values, listens, qualified, sessions, *, organic_qualified=None):
    """独立对账周总量和周内会话数，防止错列或把标签期的收听带入特征。"""
    if (
        values.shape != (len(listens), len(INTERVAL_FIELDS))
        or any(x.shape != (len(listens),) for x in (listens, qualified, sessions))
        or not np.isfinite(values).all() or (values < 0).any() or (values > 2**24).any()
        or not np.array_equal(values, values.round())
    ):
        raise ValueError("01 §6：播放时距计数或列宽非法")
    a = values.reshape(len(values), len(INTERVAL_BUCKETS), len(INTERVAL_COUNTS))
    play, q, organic, full, short, previous = a.transpose(2, 0, 1)
    if (
        not np.array_equal(play.sum(1), listens) or not np.array_equal(q.sum(1), qualified)
        or not np.array_equal(play[:, 0], sessions) or (previous[:, 0] != 0).any()
        or (q > play).any() or (organic > q).any() or (full > q).any()
        or (short > play - q).any() or (previous > play).any()
        or (previous.sum(1) > qualified).any()
        or (organic_qualified is not None and not np.array_equal(organic.sum(1), organic_qualified))
    ):
        raise ValueError("01 §6：播放时距与周总量、有效量或会话边界不一致")
