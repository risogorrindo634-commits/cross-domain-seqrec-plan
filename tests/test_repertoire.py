"""历史日期边界、同日去重、用户隔离、按日汇总和完整性。"""

import numpy as np
import pytest

from adapters.repertoire import check, counts, prior_days


def build(u, d, i):
    u = np.array(u)
    d = np.array(d)
    row = np.cumsum(np.r_[True, (u[1:] != u[:-1]) | (d[1:] // 7 != d[:-1] // 7)]) - 1
    x = counts(
        u,
        row,
        d * 86400,
        np.array(i),
        np.full(len(i), 90),
        np.full(len(i), 100),
        np.ones(len(i)),
        row[-1] + 1,
    )
    q = np.bincount(row * 7 + d % 7, minlength=(row[-1] + 1) * 7).reshape(-1, 7)
    check(x, q)
    return x.reshape(-1, 7, 4, 7), q


def test_days():
    days = np.array([0, 1, 2, 3, 28, 29, 58, 0, 28, 0])
    n = prior_days(np.array([0] * 9 + [1]), np.array([3] * 7 + [5] * 3), days)
    assert n.tolist() == [0, 1, 2, 3, 4, 4, 0, 0, 1, 0]
    x, _q = build(
        [0] * 10 + [1], [0, 0, 0, 1, 2, 3, 28, 28, 28, 28, 28], [2] * 8 + [3, 3, 2]
    )
    assert x[0, 0, 0, 0] == 3 and x[0, 0, 0, 4] == 3
    assert x[0, 1, 1, 0] == 1 and x[0, 2, 2, 0] == 1
    assert x[1, 0, 3, 0] == 2 and x[1, 0, 0, 0] == 2 and x[2, 0, 0, 0] == 1
    assert x[1, 0, 3, 6] == 180


def test_shift_and_future():
    u, d, i = [0] * 5, [0, 1, 1, 1, 1], [1, 1, 2, 2, 2]
    x, q = build(u, d, i)
    y, _r = build(u + [0, 0], d + [7, 14], i + [2, 1])
    assert np.array_equal(x, y[:1])
    assert x[0, 1, 1, 0] == 1 and x[0, 1, 0, 0] == 3
    assert x[0, 1, 0, 4] == 3 and x[0, 1, 1, 4] == 0
    with pytest.raises(ValueError):
        check(x.reshape(1, -1), q + 1)
    x[0, 1, 1, 3] += 1
    with pytest.raises(ValueError):
        check(x.reshape(1, -1), q)


def test_empty():
    z = np.array([], dtype=np.int64)
    v = counts(z, z, z, z, z, z, z, 3)
    check(v, np.zeros((3, 7)))
    assert v.shape == (3, 196) and not v.any()


@pytest.mark.parametrize(
    "key,value",
    [
        ("uid", np.array([3, 1])),
        ("time", np.array([1, 0])),
        ("item", np.array([0, -1])),
        ("time", np.array([0, 140 * 86400])),
        ("ratio", np.array([49, 100])),
        ("organic", np.array([2, 1])),
        ("time", np.array([-1, 0])),
        ("item", np.array([1.0, 2.0])),
        ("row", np.array([1, 1])),
        ("time", np.array([0, 7 * 86400])),
        ("time", np.array([0, 1.5])),
        ("duration", np.array([0.0, np.nan])),
    ],
)
def test_invalid(key, value):
    z = np.zeros(2, dtype=np.int64)
    data = {
        "uid": z,
        "row": z,
        "time": z,
        "item": z,
        "ratio": z + 50,
        "duration": z + 120,
        "organic": z,
        "n": 1,
    }
    data[key] = value
    with pytest.raises(ValueError):
        counts(**data)


def test_original_columns_and_expansion():
    pa = pytest.importorskip("pyarrow")

    from adapters.yambda import summarize

    b = pa.record_batch(
        {
            "uid": [1, 1, 1, 2],
            "timestamp": [0, 86400, 86401, 0],
            "event_type": ["listen"] * 4,
            "played_ratio_pct": [100, 50, 49, 94],
            "track_length_seconds": [180] * 4,
            "is_organic": [0, 1, 0, 1],
            "item_id": [1, 1, 1, 2],
        }
    )
    a = summarize(b)
    wide = summarize(b, repertoire=True)
    assert wide.select(a.column_names).equals(a)
    assert wide.num_columns == a.num_columns + 29 + 196
