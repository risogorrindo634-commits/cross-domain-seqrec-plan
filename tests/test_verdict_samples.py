"""M2 的验收：02 §8 的七个判定样例全部复现。

契约里那张表是整份契约唯一一处把验收标准直接给出来的地方。这组测试就是把表照抄一遍，
然后要求评测器给出**完全相同**的结论——三列都对，不是只对方向那一列。
"""

from __future__ import annotations

import pytest

from evaluator.paired import from_interval
from evaluator.samples import load_judgement_samples
from evaluator.verdict import (
    DEFAULT_DELTA,
    T_FLOOR,
    Expect,
    direction,
    judge,
    question_verdict,
    sigma0_from,
    threshold,
)

SAMPLES = load_judgement_samples()
IDS = [s.id for s in SAMPLES]


def test_all_seven_samples_are_loaded() -> None:
    assert IDS == ["A", "B", "C", "D", "E", "F", "G"]


@pytest.mark.parametrize("sample", SAMPLES, ids=IDS)
def test_sample_mean_matches_the_table(sample) -> None:
    """点估计按区间中点取，三个中点的平均要等于表里的『平均 ΔAUC』（四舍五入到 4 位）。

    对不上说明中点这个解读是错的，那整组样例的结论都不能信。
    """
    mean = sum(p.d_auc for p in sample.pairs) / len(sample.pairs)
    assert round(mean, 4) == round(sample.mean_d_auc, 4)


@pytest.mark.parametrize("sample", SAMPLES, ids=IDS)
def test_direction(sample) -> None:
    got = direction(
        sample.pairs,
        sample.sigma0,
        n_seeds_cand=sample.n_seeds_candidate,
        n_seeds_ref=sample.n_seeds_reference,
    )
    assert got == sample.direction, f"样例 {sample.id}：{sample.why}"


@pytest.mark.parametrize("sample", SAMPLES, ids=IDS)
def test_expect_higher(sample) -> None:
    got = question_verdict(
        Expect("更高"),
        sample.pairs,
        sample.sigma0,
        n_seeds_cand=sample.n_seeds_candidate,
        n_seeds_ref=sample.n_seeds_reference,
    )
    assert got == sample.expect_higher, f"样例 {sample.id}：{sample.why}"


@pytest.mark.parametrize("sample", SAMPLES, ids=IDS)
def test_expect_not_lower(sample) -> None:
    got = question_verdict(
        Expect("不低于", delta=sample.delta),
        sample.pairs,
        sample.sigma0,
        n_seeds_cand=sample.n_seeds_candidate,
        n_seeds_ref=sample.n_seeds_reference,
    )
    assert got == sample.expect_not_lower, f"样例 {sample.id}：{sample.why}"


@pytest.mark.parametrize("sample", SAMPLES, ids=IDS)
def test_judgement_carries_its_reason(sample) -> None:
    j = judge(
        sample.pairs,
        sample.sigma0,
        Expect("更高"),
        n_seeds_cand=sample.n_seeds_candidate,
        n_seeds_ref=sample.n_seeds_reference,
    )
    assert j.direction == sample.direction
    assert j.verdict == sample.expect_higher
    assert j.threshold == pytest.approx(0.003)
    assert j.reason and "§" in j.reason or j.reason


# ------------------------------------------------------------------- 门槛本身


def test_threshold_formula() -> None:
    """T = max(2σ₀, 0.003)。样例里 σ₀ = 0.0005，所以 T 踩在地板上。"""
    assert threshold(0.0005) == pytest.approx(T_FLOOR)
    assert threshold(0.0) == pytest.approx(T_FLOOR)
    assert threshold(0.01) == pytest.approx(0.02)
    with pytest.raises(ValueError):
        threshold(-0.001)


def test_sigma0_is_the_sample_std_of_the_reference() -> None:
    """02 §6.1：σ₀ 取对照各种子 AUC 的样本标准差（分母 n−1）。"""
    assert sigma0_from([0.700, 0.701, 0.702]) == pytest.approx(0.001)
    with pytest.raises(ValueError):
        sigma0_from([0.7])


def test_default_delta_is_registered_not_guessed() -> None:
    """δ 默认 0.002，但它属于问题登记：看到结果之后不能改（02 §6.3）。"""
    assert DEFAULT_DELTA == 0.002
    assert Expect("不低于").delta == 0.002
    with pytest.raises(ValueError):
        Expect("不低于", delta=0.0)


def test_direction_only_returns_a_direction() -> None:
    pairs = tuple(from_interval(0.006, (0.004, 0.008), d_ap=0.004) for _ in range(3))
    assert question_verdict(Expect("只报方向"), pairs, 0.0005) == "更高"


def test_two_pairs_is_never_enough() -> None:
    """不足 3 个种子一律不判定，哪怕区间漂亮得不能再漂亮（02 §6.1）。"""
    pairs = tuple(from_interval(0.05, (0.04, 0.06), d_ap=0.04) for _ in range(2))
    assert direction(pairs, 0.0005) == "证据不足"
    assert question_verdict(Expect("更高"), pairs, 0.0005) == "证据不足"


def test_three_pairs_but_two_candidate_seeds_is_not_enough() -> None:
    """配对数够、种子数不够也不行：一个种子被用了两次，不是 3 个独立种子。"""
    pairs = tuple(from_interval(0.006, (0.004, 0.008), d_ap=0.004) for _ in range(3))
    assert direction(pairs, 0.0005, n_seeds_cand=2) == "证据不足"
    assert direction(pairs, 0.0005, n_seeds_ref=2) == "证据不足"
    assert direction(pairs, 0.0005, n_seeds_cand=3, n_seeds_ref=3) == "更高"


def test_wide_interval_inside_threshold_is_not_a_tie() -> None:
    """『持平』是有证据说差距在门槛以内，不是『没显著差异』（02 §6.2 那段话）。"""
    wide = tuple(from_interval(0.0, (-0.02, 0.02), d_ap=0.0) for _ in range(3))
    assert direction(wide, 0.0005) == "证据不足"
    narrow = tuple(from_interval(0.0, (-0.001, 0.001), d_ap=0.0) for _ in range(3))
    assert direction(narrow, 0.0005) == "持平"


def test_sigma0_can_lift_the_threshold_above_the_floor() -> None:
    """对照本身抖得厉害时，门槛跟着抬高：2σ₀ 盖过 0.003 这个地板。

    同一组区间，σ₀ = 0.0005 时判『更高』，σ₀ = 0.005 时 T = 0.010，三对区间整个落在
    ±T 以内，于是判『持平』——按 02 §6.2，这是"有证据说明差距在门槛以内"，不是
    "证据不足"。同一份数据换个对照就换结论，这正是契约把 σ₀ 绑在对照上的后果。
    """
    pairs = tuple(from_interval(0.006, (0.004, 0.008), d_ap=0.004) for _ in range(3))
    assert direction(pairs, 0.0005) == "更高"
    assert direction(pairs, 0.005) == "持平"
    assert question_verdict(Expect("更高"), pairs, 0.005) == "未通过"
    # 区间再宽一点就连『持平』也说不上了
    wider = tuple(from_interval(0.006, (-0.012, 0.024), d_ap=0.004) for _ in range(3))
    assert direction(wider, 0.005) == "证据不足"
