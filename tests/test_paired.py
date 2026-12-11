"""配对比较（02 §4）。

这一层最容易出的错是"没真的配对"：如果 a 和 b 用了不同的重采样权重，区间会宽得多，
于是真实的小提升全被判成证据不足。所以第一条测试就盯这件事。
"""

from __future__ import annotations

import numpy as np
import pytest

from evaluator.metrics import weighted_auc
from evaluator.paired import BootstrapWeights, from_interval, paired_bootstrap


@pytest.fixture
def data():
    rng = np.random.default_rng(11)
    n = 600
    y = rng.integers(0, 2, n).astype(float)
    base = np.clip(0.4 + 0.15 * y + rng.normal(0, 0.25, n), 0, 1)
    better = np.clip(base + 0.05 * y, 0, 1)
    users = [f"u{i:04d}" for i in range(n)]
    return y, better, base, users


def test_point_estimates_match_the_metrics(data) -> None:
    y, a, b, users = data
    r = paired_bootstrap(y, a, b, n_boot=200, user_id=users)
    assert r.d_auc == pytest.approx(weighted_auc(y, a) - weighted_auc(y, b))


def test_pairing_is_tighter_than_unpaired(data) -> None:
    """配对的意义：a 和 b 吃同一组权重，共同的抽样噪声被抵掉，区间窄得多。"""
    y, a, b, users = data
    paired = paired_bootstrap(y, a, b, n_boot=300, seed=0, user_id=users)
    width_paired = paired.ci_auc[1] - paired.ci_auc[0]

    # 故意不配对：两边各用一组权重
    rng = np.random.default_rng(0)
    diffs = []
    n = len(y)
    for _ in range(300):
        wa = rng.multinomial(n, np.full(n, 1 / n))
        wb = rng.multinomial(n, np.full(n, 1 / n))
        diffs.append(weighted_auc(y, a, wa) - weighted_auc(y, b, wb))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    assert width_paired < (hi - lo) / 2, "配对后的区间应当明显更窄，否则权重没真的共用"


def test_same_scores_give_a_zero_centred_interval(data) -> None:
    y, a, _, users = data
    r = paired_bootstrap(y, a, a, n_boot=100, user_id=users)
    assert r.d_auc == pytest.approx(0.0)
    assert r.ci_auc == (pytest.approx(0.0), pytest.approx(0.0))
    assert r.excludes_zero is False
    assert r.frac_le_zero == pytest.approx(1.0)


def test_clear_improvement_excludes_zero(data) -> None:
    y, a, b, users = data
    r = paired_bootstrap(y, a, b, n_boot=300, user_id=users)
    assert r.d_auc > 0
    assert r.ci_auc[0] > 0
    assert r.excludes_zero is True
    assert r.frac_le_zero < 0.05


def test_seed_decides_the_interval(data) -> None:
    y, a, b, users = data
    one = paired_bootstrap(y, a, b, n_boot=200, seed=0, user_id=users)
    same = paired_bootstrap(y, a, b, n_boot=200, seed=0, user_id=users)
    other = paired_bootstrap(y, a, b, n_boot=200, seed=1, user_id=users)
    assert one.ci_auc == same.ci_auc
    assert one.ci_auc != other.ci_auc
    # 默认种子是 0（02 §4）
    assert paired_bootstrap(y, a, b, n_boot=200, user_id=users).ci_auc == one.ci_auc


def test_default_is_one_thousand_resamples(data) -> None:
    y, a, b, users = data
    assert paired_bootstrap(y, a, b, user_id=users).n_boot == 1000


def test_weights_are_shared_and_sum_to_n() -> None:
    weights = list(BootstrapWeights(n=50, n_boot=7, seed=0))
    assert len(weights) == 7
    assert all(w.sum() == 50 for w in weights)
    # 同一个对象迭代两次给出同一组权重，这是"a 和 b 用同一组"的实现保证
    bw = BootstrapWeights(n=50, n_boot=3, seed=0)
    assert np.array_equal(np.array(list(bw)), np.array(list(bw)))


def test_degenerate_resamples_are_skipped_not_scored() -> None:
    """正例极少时，有些重采样只抽到一类标签。那几次要跳过并计数，不能记成一个数。"""
    y = np.array([1.0] + [0.0] * 29)
    rng = np.random.default_rng(2)
    a = rng.random(30)
    b = rng.random(30)
    r = paired_bootstrap(y, a, b, n_boot=200, user_id=[f"u{i:02d}" for i in range(30)])
    assert r.n_degenerate > 0
    assert r.n_boot == 200


def test_length_mismatch_is_an_error() -> None:
    with pytest.raises(Exception):
        paired_bootstrap([0, 1], [0.1, 0.2], [0.1])


def test_from_interval_is_only_for_the_contract_samples() -> None:
    """02 §8 的样例给的是区间，不是预测文件，所以判定层要能直接吃区间。"""
    r = from_interval(0.006, (0.004, 0.008), d_ap=0.004)
    assert r.excludes_zero is True
    assert r.d_auc == 0.006
    assert "02 §8" in r.note
    assert from_interval(-0.007, (-0.009, -0.005)).excludes_zero is True
    assert from_interval(-0.005, (-0.012, 0.002)).excludes_zero is False
