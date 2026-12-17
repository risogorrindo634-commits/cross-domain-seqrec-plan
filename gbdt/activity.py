"""04 §3：桥数据逐周合格行为次数的近期、趋势和缺席统计。"""

import numpy as np


def qualified_summary(log_counts):
    """对齐既有树对照的四列，不使用锚点后的行为或任何标签。"""
    q = np.expm1(log_counts)
    h = q[:, -4:].sum(1)
    return np.column_stack([h, q[:, -1], (h + 1) / (q[:, -8:-4].sum(1) + 1), (q == 0).sum(1)])
