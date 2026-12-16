"""在树进程中补齐神经网络可用的固定汇总。只用 NumPy，不加载网络和学习参数。"""

import numpy as np

from panel_io.repertoire import BASE, WIDTH

N_STATS = 272


def _activity(logs):
    """同一人的四周总量、变化、集中度及分群先验。"""
    q = np.expm1(logs).reshape(-1, 3, 4)
    total = q.sum(2)
    levels = np.log1p(total)
    change = np.column_stack((np.diff(levels, axis=1), levels[:, 2] - levels[:, 0]))
    share = q / (1 + total[:, :, None])
    relative = logs - np.log1p(total[:, -1:] / 4)
    zero = (q == 0).mean(2, dtype=np.float32)
    concentration = (share ** 2).sum(2)
    level = 0.5 * (levels[:, -1] - 4.6)
    burst = 3 * (concentration[:, -1] - 0.42)
    return np.column_stack((
        levels, change, share.reshape(len(q), 12), relative, zero, concentration,
        level, burst, change[:, 1], change[:, 2], share[:, -1, -1], share[:, -1, -2:].sum(1),
        (q > 0).mean((1, 2), dtype=np.float32), (q[:, -1] > 0).mean(1, dtype=np.float32),
        -level - burst, -level + burst, level - burst, level + burst,
    ))


def summarize(values, present):
    """只看前 281 列。四个时间窗、四档复听各取十三个值和一个非空标记。"""
    n = len(values)
    if values.shape != (n, 12, WIDTH) or present.shape != (n, 12, 1):
        raise ValueError("01 §3：固定统计只读十二周复听面板与出席标记")
    activity = _activity(values[:, :, 2] * present[:, :, 0])
    logged = values[:, 4:, BASE:] * present[:, 4:]
    history = np.expm1(logged).round().reshape(n, 56, 4, 7)
    features, flags = [], []
    for a, b in ((0, 28), (28, 56), (49, 56), (55, 56)):
        part = history[:, a:b]
        q, source, full, titles, repeated, peak, seconds = part.sum(1).transpose(2, 0, 1)
        daily = part[:, :, :, 0]
        active = (daily > 0).sum(1, dtype=np.float32)
        fields = (
            np.log1p(q) / 6, np.log1p(titles) / 6, np.log1p(seconds) / 10,
            np.log1p(q / (b - a)) / 4,
            *(k / (1 + q) for k in (source, full, titles, repeated, peak)),
            q / (1 + q.sum(1, keepdims=True)), active / (b - a),
            np.log1p(q / (1 + active)) / 4, (daily ** 2).sum(1) / (1 + q) ** 2,
        )
        features.append(np.stack(fields, axis=-1).reshape(n, 52))
        flags.append((q > 0).astype(np.float32))
    result = np.column_stack((activity, *features, *flags))
    if result.shape != (n, N_STATS) or not np.isfinite(result).all():
        raise ValueError("01 §6：固定汇总列数或内容非法")
    return result
