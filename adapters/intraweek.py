"""从 Yambda 相对秒构造周内日序列和会话摘要，用户周的边界由原适配器提供。"""

import numpy as np

DAILY = tuple(
    f"{key}_{day}" for key in ("plays", "complete", "time") for day in range(7)
)
SESSIONS = (
    "sessions",
    "singletons",
    "longest_plays",
    "last_plays",
    "longest_span",
    "last_span",
    "max_gap",
    "last_gap",
)


def summarize_detail(t, row, listen, qualified, seconds, n_rows):
    """只使用收听事件，反馈不延长会话。相对周切断跨周间隔，日号相对周首计算。"""
    rows, times = row[listen], t[listen]
    index = rows * 7 + (times // 86400) % 7
    blocks = [
        np.bincount(index, weights=w, minlength=n_rows * 7).reshape(n_rows, 7)
        for w in (None, qualified[listen], seconds[listen])
    ]
    stats = np.zeros((n_rows, len(SESSIONS)), dtype=np.float64)
    if times.size:
        gaps = np.diff(times, prepend=times[0])
        gaps[1:][rows[1:] != rows[:-1]] = 0
        new = np.r_[True, rows[1:] != rows[:-1]] | (gaps >= 1800)
        start = np.flatnonzero(new)
        end = np.r_[start[1:], len(times)]
        size = end - start
        span = times[end - 1] - times[start]
        group = rows[start]
        last = np.r_[group[1:] != group[:-1], True]
        ids = group[last]
        stats[:, 0] = np.bincount(group, minlength=n_rows)
        stats[:, 1] = np.bincount(group[size == 1], minlength=n_rows)
        np.maximum.at(stats[:, 2], group, size)
        stats[ids, 3] = size[last]
        np.maximum.at(stats[:, 4], group, span)
        stats[ids, 5] = span[last]
        np.maximum.at(stats[:, 6], rows, gaps)
        stats[ids, 7] = gaps[end[last] - 1]
    return dict(
        zip(
            DAILY + SESSIONS,
            np.column_stack([*blocks, stats]).astype(np.float32).T,
            strict=True,
        )
    )
