"""每个用户周保留末尾十二次收听，按时间右对齐，空位不借用其他周的记录。"""

import numpy as np

from panel_io.listens import MODULI, SLOTS

SIGNALS = ("age", "ratio", "duration", "organic", "gap")
EVENTS = tuple(f"{k}_{i}" for k in SIGNALS for i in range(SLOTS))
ITEMS = tuple(f"track_{m}_{i}" for m in MODULI for i in range(SLOTS))


def tail_events(row, time, listen, ratio, duration, organic, item, n_rows):
    """同秒沿用源顺序。间隔以秒加一编码，零表示周内没有前驱。"""
    idx = np.flatnonzero(listen)
    group = row[idx]
    end = np.bincount(group, minlength=n_rows).cumsum()
    pos = SLOTS + np.arange(len(idx)) - end[group]
    keep = pos >= 0
    where = group[keep], pos[keep]
    gaps = np.zeros(len(idx), dtype=np.int64)
    gaps[1:] = np.where(np.diff(group) == 0, np.diff(time[idx]) + 1, 0)
    j = idx[keep]
    codes = item[j].astype(np.int64)
    if np.any(codes < 0) or np.any(codes >= MODULI[0] * MODULI[1]):
        raise ValueError("01 §3：曲目编号超出双余数联合编码范围")
    values = (604800 - time[j] % 604800, ratio[j], duration[j], organic[j], gaps[keep])
    out = {}
    for name, value in zip(SIGNALS, values, strict=True):
        block = np.zeros((n_rows, SLOTS), dtype=np.float32)
        block[where] = value
        out.update({f"{name}_{i}": v for i, v in enumerate(block.T)})
    for m in MODULI:
        block = np.full((n_rows, SLOTS), m, dtype=np.int32)
        block[where] = codes % m
        out.update({f"track_{m}_{i}": v for i, v in enumerate(block.T)})
    return out


def checked_items(frame):
    """校验右对齐、缺失位置、时间次序和两组曲目编码。"""
    from panel_io.listens import CARDINALITIES

    ages = frame[list(EVENTS[:SLOTS])].to_numpy()
    mask = np.arange(SLOTS) >= SLOTS - frame.listens.to_numpy()[:, None]
    ids = frame[list(ITEMS)].to_numpy()
    if (
        not np.array_equal(ages > 0, mask)
        or np.any((np.diff(ages) > 0) & mask[:, :-1])
        or (ages > 604800).any()
        or not np.isfinite(ids).all()
        or (ids != np.floor(ids)).any()
        or (ids < 0).any()
        or (ids > CARDINALITIES).any()
        or not np.array_equal(ids < CARDINALITIES, np.tile(mask, (1, len(MODULI))))
    ):
        raise ValueError("01 §6：收听事件顺序、数量或曲目占位不一致")
    return ids.astype(np.int32)
