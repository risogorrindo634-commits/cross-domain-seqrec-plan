"""当日的曲目集中度，按该用户在此前二十八日内听过的不同日数分组。"""

import numpy as np

from panel_io.repertoire import FIELDS, LAST_FEATURE


def _last_week(development):
    # 01§9：只允许旧三窗和首轮七窗的固定截止期，禁止调用者传任意数字拓展范围。
    if type(development) is not bool:
        raise ValueError("01§3、§9：复听截止期必须来自已登记的排布")
    return 27 if development else LAST_FEATURE


def prior_days(person, item, day, *, development=False):
    """每首曲目的同日事件已合并。不同曲目组间留足空隙，保证回看不会串组。"""
    if not (len(person) == len(item) == len(day)) or not len(day):
        raise ValueError("01 §3：历史曲目键为空或未对齐")
    if (day < 0).any() or (day >= (_last_week(development) + 1) * 7).any():
        raise ValueError("01 §3：训练侧回看的日期越界")
    if (person[1:] < person[:-1]).any() or (
        (person[1:] == person[:-1]) & (item[1:] < item[:-1])
    ).any():
        raise ValueError("01 §3：复听日期须按用户和曲目分组排序")
    change = np.r_[True, (person[1:] != person[:-1]) | (item[1:] != item[:-1])]
    k = change.cumsum(dtype=np.int64) * 256 + day
    if np.any(np.diff(k) <= 0):
        raise ValueError("01 §3：同曲同日尚未合并或日期乱序")
    return np.arange(len(day)) - np.searchsorted(k, k - 28, side="left")


def counts(uid, row, time, item, ratio, duration, organic, n, *, development=False):
    """行号对准原始周表，仅在同一个用户、曲目和自然日内合并收听。"""
    vectors = (uid, row, time, item, ratio, duration, organic)
    if (
        any(x.ndim != 1 for x in vectors)
        or len({len(x) for x in vectors}) != 1
        or any(x.dtype.kind not in "iu" for x in (uid, row, time, item))
        or (uid < 0).any()
        or (time < 0).any()
        or (time >= (_last_week(development) + 1) * 7 * 86400).any()
        or n < 0
        or not np.isfinite(ratio).all()
        or not np.isfinite(duration).all()
        or (duration < 0).any()
        or not np.isin(organic, [0, 1]).all()
        or (row < 0).any()
        or (row >= n).any()
        or (ratio < 50).any()
        or (item < 0).any()
    ):
        raise ValueError("01 §3：个人曲库输入未对齐或有效收听非法")
    if not len(row):
        return np.zeros((n, len(FIELDS)), np.float32)
    if (
        (row[1:] < row[:-1]).any()
        or (uid[1:] < uid[:-1]).any()
        or np.any((uid[1:] == uid[:-1]) & (time[1:] < time[:-1]))
    ):
        raise ValueError("01 §3：个人曲库输入必须按完整用户和时间排序")
    day = time.astype(np.int64) // 86400
    # 同一周在原事件中可能有空行，但有效事件不能跨用户或周共用一行。
    if not np.array_equal(
        row[1:] != row[:-1], (uid[1:] != uid[:-1]) | (day[1:] // 7 != day[:-1] // 7)
    ):
        raise ValueError("01 §3：复听汇总行号与用户周不一致")
    ix = np.lexsort((day, item, uid))
    u, it, d = uid[ix], item[ix], day[ix]
    first = np.r_[True, (u[1:] != u[:-1]) | (it[1:] != it[:-1]) | (d[1:] != d[:-1])]
    left = np.flatnonzero(first)
    index = ix[left]
    freq = np.diff(np.r_[left, len(ix)])
    prior = prior_days(u[left], it[left], d[left], development=development)
    band = np.searchsorted([1, 2, 4], prior, side="right")
    slot = row[index].astype(np.int64) * 7 + day[index] % 7
    source = np.add.reduceat(organic[ix].astype(np.int64), left)
    complete = np.add.reduceat((ratio[ix] >= 90).astype(np.int64), left)
    seconds = np.add.reduceat(
        (duration[ix].astype(np.float64) * ratio[ix].astype(np.float64) / 100).round(),
        left,
    )

    def profile(groups):
        keys = slot * 4 + groups
        width = n * 7 * 4
        peak = np.zeros(width, dtype=np.int64)
        np.maximum.at(peak, keys, freq)
        sums = [
            np.bincount(keys, weights=x, minlength=width)
            for x in (freq, source, complete, None, freq * (freq >= 3))
        ]
        sec = np.bincount(keys, weights=seconds, minlength=width)
        return np.column_stack((*sums, peak, sec)).reshape(n, -1)

    out = profile(band)
    if (out > 2**24).any():
        raise ValueError("01 §3：日曲目汇总超过精确整数范围")
    return out.astype(np.float32)


def check(values, qualified):
    if (
        values.ndim != 2
        or qualified.ndim != 2
        or values.shape != (len(qualified), len(FIELDS))
        or qualified.shape != (len(values), 7)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 2**24).any()
        or not np.array_equal(values, values.round())
    ):
        raise ValueError("01 §6：跨日曲库列宽或计数不合法")
    v = values.reshape(-1, 7, 4, 7)
    count = v[:, :, :, 0]
    if (
        not np.array_equal(count.sum(2), qualified)
        or (v[:, :, :, 1:6] > count[:, :, :, None]).any()
        or not np.array_equal(count > 0, v[:, :, :, 3] > 0)
        or not np.array_equal(count > 0, v[:, :, :, 5] > 0)
    ):
        raise ValueError("01 §6：曲库分组、每日有效数或非空组不一致")
