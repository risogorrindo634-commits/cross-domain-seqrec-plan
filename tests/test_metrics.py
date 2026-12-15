"""点指标（02 §3）。

对照值是手算的，不是从实现里反推的——这组测试的全部意义就在这一点上。AP 的两个值
对着 sklearn 文档里那个经典例子算（`average_precision_score([0,0,1,1],[0.1,0.4,0.35,0.8])
= 0.8333`、`roc_auc_score` 同例 `= 0.75`），这样即使环境里没装 sklearn，口径也钉住了。
"""

from __future__ import annotations

import numpy as np
import pytest

from evaluator.metrics import (
    MetricError,
    point_metrics,
    threshold_metrics,
    topk_count,
    topk_metrics,
    weighted_ap,
    weighted_auc,
)

Y = [0, 0, 1, 1]
S = [0.1, 0.4, 0.35, 0.8]


def test_auc_matches_the_hand_computed_value() -> None:
    assert weighted_auc(Y, S) == pytest.approx(0.75)


def test_ap_matches_sklearn_definition() -> None:
    """Σ (R_n − R_{n−1}) · P_n = 0.5·1 + 0.5·(2/3) = 0.8333…"""
    assert weighted_ap(Y, S) == pytest.approx(0.8333333333333333)


def test_auc_counts_ties_as_half() -> None:
    """同分的一对样本记 0.5（02 §3）。全同分就是 0.5。"""
    assert weighted_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    # 一个正例、两个负例，正例与其中一个同分：(1 + 0.5) / 2
    assert weighted_auc([0, 0, 1], [0.1, 0.5, 0.5]) == pytest.approx(0.75)


def test_auc_is_invariant_to_order() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = rng.random(500)
    idx = rng.permutation(500)
    assert weighted_auc(y, s) == pytest.approx(weighted_auc(y[idx], s[idx]), abs=1e-12)


def test_weights_are_equivalent_to_duplicating_rows() -> None:
    """权重 = bootstrap 的重采样次数，所以它必须和"把行复制几遍"完全一致。"""
    y = [0, 1, 0, 1, 1]
    s = [0.1, 0.9, 0.4, 0.6, 0.2]
    w = [1, 3, 2, 1, 0]
    y_rep = [v for v, c in zip(y, w) for _ in range(c)]
    s_rep = [v for v, c in zip(s, w) for _ in range(c)]
    assert weighted_auc(y, s, w) == pytest.approx(weighted_auc(y_rep, s_rep), abs=1e-12)
    assert weighted_ap(y, s, w) == pytest.approx(weighted_ap(y_rep, s_rep), abs=1e-12)


def test_single_class_is_an_error_not_a_number() -> None:
    """02 §2.3：只有一类标签时报错。给个 0.5 会让报告里出现一个没有意义的数。"""
    with pytest.raises(MetricError, match="只有一类"):
        weighted_auc([1, 1, 1], [0.1, 0.2, 0.3])
    with pytest.raises(MetricError, match="没有正例"):
        weighted_ap([0, 0], [0.1, 0.2])


def test_non_binary_labels_are_rejected() -> None:
    with pytest.raises(MetricError, match="02 §2.1"):
        weighted_auc([0, 1, 2], [0.1, 0.2, 0.3])


def test_non_finite_scores_are_rejected() -> None:
    with pytest.raises(MetricError, match="02 §1"):
        weighted_auc([0, 1], [0.1, float("nan")])


# ---------------------------------------------------------------- 阈值 0.5


def test_threshold_metrics() -> None:
    y = [1, 1, 0, 0, 0]
    s = [0.9, 0.4, 0.6, 0.2, 0.1]
    m = threshold_metrics(y, s)
    assert m.n_selected == 2  # 0.9 和 0.6
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.lift == pytest.approx(0.5 / 0.4)  # 精确率 ÷ 正例率


def test_threshold_with_nobody_selected() -> None:
    """没人过阈值时精确率没有定义，报 None 而不是 0。"""
    m = threshold_metrics([0, 1], [0.1, 0.2])
    assert m.n_selected == 0
    assert m.precision is None and m.lift is None
    assert m.recall == pytest.approx(0.0)


# ----------------------------------------------------------------- Top-k%


@pytest.mark.parametrize(
    "k,n,expected",
    [
        (1.0, 100, 1),
        (1.0, 101, 2),  # ⌈1.01⌉
        (5.0, 81234, 4062),  # ⌈4061.7⌉
        (10.0, 95, 10),  # ⌈9.5⌉
        (1.0, 1, 1),
        (5.0, 20, 1),
    ],
)
def test_topk_count_is_exact(k: float, n: int, expected: int) -> None:
    """m = ⌈k·N/100⌉，按十进制精确计算（02 §3）。浮点写法会在某些 N 上差一个人。"""
    assert topk_count(k, n) == expected


def test_topk_weights_change_metrics_only() -> None:
    # 02 §3。权重和为 10，仍按四人中的前两人计算。最高分用户权重为零。
    users = ["a", "b", "c", "d"]
    metric = topk_metrics([0, 1, 0, 1], [4, 3, 2, 1], users, k=50, weight=[0, 1, 6, 3])
    assert metric.m == 2
    assert metric.boundary_score == 3
    assert metric.precision == 1
    assert metric.recall == pytest.approx(0.25)
    assert metric.lift == pytest.approx(2.5)


def test_topk_breaks_ties_by_user_id_ascending() -> None:
    """边界同分的按 USER_ID 字符串升序补入，直到选满 m 人（02 §3）。

    10 个人取 Top-10% = 1 人，而最高分有三个人并列：按 ID 升序只能是 a01。
    """
    users = [f"a{i:02d}" for i in range(10)]
    scores = [0.9, 0.5, 0.9, 0.1, 0.2, 0.3, 0.4, 0.9, 0.6, 0.7]
    #        a00   a01  a02  a03  a04  a05  a06  a07  a08  a09
    y = [0, 0, 0, 0, 0, 0, 0, 1, 0, 1]
    m = topk_metrics(y, scores, users, k=10.0)
    assert m.m == 1
    assert m.boundary_score == pytest.approx(0.9)
    assert m.n_tied_at_boundary == 3
    # 选中的是 a00（升序第一个），它是负例，所以精确率 0
    assert m.precision == pytest.approx(0.0)


def test_topk_selects_above_boundary_first() -> None:
    users = [f"u{i:02d}" for i in range(20)]
    scores = [0.99, 0.98] + [0.5] * 18
    y = [1, 1] + [0] * 18
    m = topk_metrics(y, scores, users, k=10.0)
    assert m.m == 2
    assert m.precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(1.0)
    assert m.lift == pytest.approx(1.0 / 0.1)


def test_topk_lift_ceiling_falls_with_positive_rate() -> None:
    """正例率越高，lift 的上限越低（02 §7 的提醒）。"""
    users = [f"u{i:03d}" for i in range(100)]
    scores = [1.0 - i / 100 for i in range(100)]
    low = topk_metrics([1] * 2 + [0] * 98, scores, users, k=5.0)
    high = topk_metrics([1] * 50 + [0] * 50, scores, users, k=5.0)
    assert low.lift > high.lift
    assert high.lift == pytest.approx(1.0 / 0.5)


# ------------------------------------------------------------------- 汇总


def test_point_metrics_covers_all_of_section_3() -> None:
    rng = np.random.default_rng(3)
    n = 400
    users = [f"u{i:04d}" for i in range(n)]
    y = rng.integers(0, 2, n)
    s = np.clip(0.5 + 0.2 * y + rng.normal(0, 0.2, n), 0, 1)
    m = point_metrics(y, s, users)
    assert m.n == n
    assert 0.5 < m.auc < 1.0
    assert set(m.topk) == {1.0, 5.0, 10.0}
    assert m.topk[1.0].m <= m.topk[5.0].m <= m.topk[10.0].m
    assert m.positive_rate == pytest.approx(y.mean())
    assert m.threshold.threshold == 0.5


def test_zero_weight_rows_do_not_poison_ap() -> None:
    """bootstrap 里没被抽中的用户权重是 0。那一档留着会让 AP 算 0 ÷ 0 变成 NaN。

    这个 bug 只在带权时出现，而且 AUC 看起来完全正常，所以单盯 AUC 发现不了。
    """
    y = [0, 1, 0, 1]
    s = [0.1, 0.2, 0.3, 0.4]
    w = [1, 1, 0, 2]
    ap = weighted_ap(y, s, w)
    assert np.isfinite(ap)
    # 第三个用户没被抽中，所以这一组等价于把它整行删掉
    assert ap == pytest.approx(weighted_ap([0, 1, 1], [0.1, 0.2, 0.4], [1, 1, 2]))
    assert weighted_auc(y, s, w) == pytest.approx(weighted_auc([0, 1, 1], [0.1, 0.2, 0.4], [1, 1, 2]))
