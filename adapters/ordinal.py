"""在原主任务人群中发布额外阈值标签，和收听次数严格按整数比较。"""

import numpy as np
import pandas as pd

from panel_io.repertoire import EXTRA, LAST_FEATURE


def thresholds(q, e):
    if q.ndim != 2 or e < 3 or q.shape[1] < e + 5 or e > LAST_FEATURE:
        raise ValueError("01 §8、§9：阈值辅助任务的观察区间残缺或日期非法")
    x = q[:, e - 3 : e + 5]
    if (
        not np.isfinite(x).all()
        or (x < 0).any()
        or (x > 2**24).any()
        or not np.array_equal(x, np.round(x))
    ):
        raise ValueError("01 §8：阈值辅助任务必须使用原有效收听的非负整数计数")
    h, f = np.split(x.astype(np.int64), 2, axis=1)
    h, f = h.sum(1), f.sum(1)
    return {
        f"ratio_{k:02}": pd.array(
            np.where(h < 20, np.nan, 16 * f < k * h), dtype="Int8"
        )
        for k in EXTRA
    }
