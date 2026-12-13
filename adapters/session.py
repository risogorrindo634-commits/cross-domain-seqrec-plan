"""基于按时间排序的收听事件提取复听轨迹、质量和真实会话尾部。"""

import numpy as np
import pandas as pd

from adapters.yambda import WEEK
from panel_io.session import BASELINE, WIDTH, SESSIONS, STEPS, CHANNELS

FIELDS = tuple(f"session_{i}" for i in range(WIDTH - BASELINE))


def summarize(uid, time, row, item, ratio, duration, organic, n_rows):
    """按用户周切会话。同秒保持原顺序，反馈已在调用侧过滤。"""
    out = np.zeros((n_rows, len(FIELDS)), np.float32)
    if len(row):
        first = np.r_[True, np.diff(row) != 0]
        gap = np.where(first, 0, np.diff(time, prepend=time[0]))
        start = first | (gap >= 1800)
        session = start.cumsum() - 1
        heads = np.flatnonzero(start)
        ends = np.r_[heads[1:], len(row)]
        sid = row[heads]
        n = np.bincount(row, minlength=n_rows)
        ns = np.bincount(sid, minlength=n_rows)

        def avg(values):
            return np.bincount(row, weights=values, minlength=n_rows) / np.maximum(n, 1)

        # 只看同一用户此前最近一次同曲收听。跨周滞后在构建锚点时再遮掉窗口外部分。
        prev = (
            pd.Series(time)
            .groupby([uid, item], sort=False)
            .shift(fill_value=-1)
            .to_numpy()
        )
        lag = time // WEEK - prev // WEEK
        repeat = (prev >= 0) & (lag == 0)
        for k in range(4):
            out[:, k] = avg((prev >= 0) & (lag == k))
        out[:, 4] = avg(repeat & (time - prev < 1800))
        out[:, 5] = avg(repeat & (ratio >= 90))
        out[:, 6] = avg(repeat & (time - prev >= 86400))
        out[:, 7] = avg(repeat & (time % WEEK >= 4 * 86400))

        # 低播放比例是跳过的代理量，不能据此断定用户实际执行了跳过操作。
        low = ratio < 20
        streak_start = np.maximum.accumulate(
            np.where(start | ~low, np.arange(len(row)), -1)
        )
        run = (np.arange(len(row)) - streak_start + low[streak_start]) * low
        out[:, 8] = avg(low)
        out[:, 9] = avg(ratio >= 90)
        out[:, 10] = avg(low & (organic != 0))
        out[:, 11] = avg((ratio >= 90) & (organic != 0))
        np.maximum.at(out[:, 12], row, run)
        for j, val in enumerate((low[heads], low[ends - 1], run[ends - 1] >= 2), 13):
            out[:, j] = np.bincount(sid, weights=val, minlength=n_rows) / np.maximum(
                ns, 1
            )

        # 右对齐会话和事件。首通道为间隔秒数加一，零专用于空槽。
        which = SESSIONS + session - ns.cumsum()[row]
        pos = STEPS + np.arange(len(row)) - ends[session]
        take = (which >= 0) & (pos >= 0)
        slots = out[:, 16:].reshape(n_rows, SESSIONS, STEPS, CHANNELS)
        slots[row[take], which[take], pos[take]] = np.column_stack(
            (
                np.where(start[take], 0, gap[take]) + 1,
                ratio[take],
                duration[take],
                organic[take],
                repeat[take],
            )
        )
    return dict(zip(FIELDS, out.T, strict=True))


def mask_lags(values):
    """第 k 周前的复听来源只有在当前窗口内才可用。"""
    for k in (1, 2, 3):
        values[:, :k, k] = 0
