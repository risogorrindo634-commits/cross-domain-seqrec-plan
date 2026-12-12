"""M1 的验收：01 §10 每一项都有一个故意违规的反例被抓住。

写法是"拿正例改坏一处"：`BREAKAGES` 里每一项只动一个地方，并声明它该触发哪条规则。
`test_every_rule_has_a_negative` 盯着规则登记表，新增规则时如果忘了写反例，这个测试
会失败——这正是 M1 验收要的那条保证。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from panel_io.synth import SynthConfig, SynthPanel, make_panel
from panel_io.validate import RULES, validate_source


@pytest.fixture
def clean() -> SynthPanel:
    return make_panel(SynthConfig(seed=7))


def test_clean_panel_has_no_violations(clean: SynthPanel) -> None:
    """正例：合法面板上一条违规都不报。

    规则写反方向（把合法判成违规）比漏判更难发现，所以这条放在最前面。
    """
    assert validate_source(clean.meta(), clean.source()) == []


def test_clean_panel_is_reproducible() -> None:
    a = make_panel(SynthConfig(seed=3))
    b = make_panel(SynthConfig(seed=3))
    pd.testing.assert_frame_equal(a.features, b.features)
    assert a.meta_json == b.meta_json


def test_a_panel_with_label_signal_is_still_legal() -> None:
    """`label_signal` 只改标签取值，面板必须照样合法（M3 的 selftest 用它）。

    信号本身也要验到：按 `c_000` 的用户均值排序，AUC 应当明显高于 0.5。不然 selftest
    的"特征接到了预测头上"那一条会以一个和接线无关的理由通过或失败。
    """
    from evaluator.metrics import weighted_auc

    panel = make_panel(SynthConfig(n_users=200, positive_rate=0.3, label_signal=0.85, seed=11))
    assert validate_source(panel.meta(), panel.source()) == []

    present = panel.features[panel.features["present"] == 1]
    means = present.groupby(present["user_id"].astype(str))["c_000"].mean()
    labels = panel.labels.set_index(panel.labels["user_id"].astype(str))["churn"]
    joined = pd.DataFrame({"score": means, "y": labels}).dropna()
    auc = weighted_auc(joined["y"].to_numpy(dtype="float64"), joined["score"].to_numpy(dtype="float64"))
    assert auc > 0.8, f"信号没造进去，按特征均值排序的 AUC 只有 {auc:.3f}"


def test_label_signal_defaults_to_no_signal() -> None:
    """缺省 0.0：标签与特征独立。校验器的正例不该带信号，否则反例里多一处不同。"""
    from evaluator.metrics import weighted_auc

    panel = make_panel(SynthConfig(n_users=200, positive_rate=0.3, seed=11))
    present = panel.features[panel.features["present"] == 1]
    means = present.groupby(present["user_id"].astype(str))["c_000"].mean()
    labels = panel.labels.set_index(panel.labels["user_id"].astype(str))["churn"]
    joined = pd.DataFrame({"score": means, "y": labels}).dropna()
    auc = weighted_auc(joined["y"].to_numpy(dtype="float64"), joined["score"].to_numpy(dtype="float64"))
    assert 0.35 < auc < 0.65, f"默认面板上标签应该和特征无关，得到 AUC {auc:.3f}"


# --------------------------------------------------------------- 反例的改法


def _drop_declared_column(p: SynthPanel) -> None:
    p.features = p.features.drop(columns=["c_000"])


def _user_id_not_string(p: SynthPanel) -> None:
    p.features["user_id"] = np.arange(len(p.features))


def _missing_one_row(p: SynthPanel) -> None:
    """某个用户少一行，period 不连续。"""
    target = p.features.index[(p.features["user_id"] == "u005") & (p.features["period"] == 4)]
    p.features = p.features.drop(index=target)


def _window_length_mismatch(p: SynthPanel) -> None:
    p.meta_json["n_periods"] = p.meta_json["n_periods"] + 1


def _numeric_nan(p: SynthPanel) -> None:
    p.features.loc[3, "c_000"] = np.nan


def _numeric_nonzero_when_absent(p: SynthPanel) -> None:
    idx = p.features.index[p.features["present"] == 0][0]
    p.features.loc[idx, "c_000"] = np.float32(1.5)


def _enum_null(p: SynthPanel) -> None:
    p.features.loc[2, "c_003"] = np.nan


def _enum_absent_not_reserved(p: SynthPanel) -> None:
    idx = p.features.index[p.features["present"] == 0][0]
    p.features.loc[idx, "c_003"] = np.float32(0.0)


def _enum_out_of_range(p: SynthPanel) -> None:
    idx = p.features.index[p.features["present"] == 1][0]
    p.features.loc[idx, "c_003"] = np.float32(99.0)


def _enum_fractional(p: SynthPanel) -> None:
    idx = p.features.index[p.features["present"] == 1][0]
    p.features.loc[idx, "c_003"] = np.float32(1.5)


def _hist_label_not_masked(p: SynthPanel) -> None:
    """g + reveal_lag > feature_end 的取值没置空：这是最直接的一条标签泄漏。"""
    meta = p.meta()
    lag = meta.column("h_000").reveal_lag or 0
    g = meta.feature_start + p.features["period"].to_numpy()
    idx = p.features.index[(g + lag) > meta.feature_end][0]
    p.features.loc[idx, "h_000"] = np.float32(1.0)


def _hist_label_bad_value(p: SynthPanel) -> None:
    idx = p.features.index[p.features["h_000"].notna()][0]
    p.features.loc[idx, "h_000"] = np.float32(0.5)


def _reveal_lag_below_window(p: SynthPanel) -> None:
    for col in p.meta_json["columns"]:
        if col["kind"] == "hist_label":
            col["reveal_lag"] = col["window"] - 1
            return
    raise AssertionError("合成面板里没有 hist_label 列")


def _negatives_not_declared(p: SynthPanel) -> None:
    for col in p.meta_json["columns"]:
        if col["kind"] == "hist_label":
            col.pop("negatives")
            return
    raise AssertionError("合成面板里没有 hist_label 列")


def _static_available_too_late(p: SynthPanel) -> None:
    p.meta_json["static"][0]["available_at"] = p.meta_json["feature_end"] + 1


def _label_start_not_after_feature_end(p: SynthPanel) -> None:
    p.meta_json["tasks"][0]["label_start"] = p.meta_json["feature_end"]


def _available_at_before_label_end(p: SynthPanel) -> None:
    task = p.meta_json["tasks"][0]
    task["available_at"] = task["label_end"] - 1


def _bad_split_value(p: SynthPanel) -> None:
    assert p.labels is not None
    p.labels.loc[0, "split"] = "holdout"


def _label_user_not_in_features(p: SynthPanel) -> None:
    assert p.labels is not None
    extra = pd.DataFrame({"user_id": ["u999"], "split": ["train"], "churn": pd.array([1], dtype="Int8")})
    p.labels = pd.concat([p.labels, extra], ignore_index=True)


def _test_split_all_positive(p: SynthPanel) -> None:
    """test 里只有正例：02 的配对比较在这种人群上没有意义，§10 直接拦住。"""
    assert p.labels is not None
    mask = p.labels["split"] == "test"
    p.labels.loc[mask, "churn"] = pd.array([1] * int(mask.sum()), dtype="Int8")


def _eval_users_digest_mismatch(p: SynthPanel) -> None:
    p.meta_json["tasks"][0]["eval_users"]["sha256"] = "0" * 64


def _eval_users_count_mismatch(p: SynthPanel) -> None:
    """清单少一个人，meta 的人数和 sha256 都不再对得上（01 §8：清单固定后不得改）。"""
    task = p.meta_json["tasks"][0]["name"]
    p.eval_users[task] = p.eval_users[task].iloc[1:].reset_index(drop=True)


def _eval_users_not_all_test_labeled(p: SynthPanel) -> None:
    """source 登记 all_test_labeled，却少收了一个合格用户。"""
    task = p.meta_json["tasks"][0]["name"]
    p.eval_users[task] = p.eval_users[task].iloc[1:].reset_index(drop=True)
    p.refresh_eval_users_digest()


def _backfilled_key_missing(p: SynthPanel) -> None:
    p.meta_json.pop("backfilled")


def _fitted_beyond_anchor(p: SynthPanel) -> None:
    """在锚点之后的周期上拟合的簇中心：未来信息，而其他规则一条都不会报。"""
    p.meta_json["fitted"][0]["max_period"] = p.meta_json["feature_end"] + 1


#: (改法, 该触发的 rule_id, 一句话说明)
BREAKAGES: list[tuple] = [
    (_drop_declared_column, "columns_match", "meta 声明的列表里没有"),
    (_user_id_not_string, "columns_match", "user_id 不是字符串"),
    (_missing_one_row, "periods", "某个用户少一行，period 不连续"),
    (_window_length_mismatch, "periods", "feature_end − feature_start + 1 ≠ n_periods"),
    (_numeric_nan, "numeric_finite", "numeric 列出现 NaN"),
    (_numeric_nonzero_when_absent, "numeric_finite", "present = 0 的行不为 0"),
    (_enum_null, "enum_values", "enum 列为空"),
    (_enum_absent_not_reserved, "enum_values", "present = 0 的行不等于 n_values"),
    (_enum_out_of_range, "enum_values", "enum 取值超出 0…n_values"),
    (_enum_fractional, "enum_integer", "enum 列出现非整数"),
    (_hist_label_not_masked, "hist_label", "没按可用期遮掉历史标签"),
    (_hist_label_bad_value, "hist_label", "hist_label 出现 0/1 以外的取值"),
    (_reveal_lag_below_window, "hist_label", "reveal_lag < window"),
    (_negatives_not_declared, "hist_label", "negatives 没填"),
    (_static_available_too_late, "static_available", "静态列 available_at > feature_end"),
    (_label_start_not_after_feature_end, "task_windows", "label_start ≤ feature_end"),
    (_available_at_before_label_end, "task_windows", "available_at < label_end"),
    (_bad_split_value, "labels_consistency", "split 出现第三种取值"),
    (_label_user_not_in_features, "labels_consistency", "labels 里有 features 没有的用户"),
    (_test_split_all_positive, "labels_consistency", "test 里只有正例"),
    (_eval_users_digest_mismatch, "eval_users", "清单 sha256 与 meta 不一致"),
    (_eval_users_count_mismatch, "eval_users", "清单人数与 meta 不一致"),
    (_eval_users_not_all_test_labeled, "eval_users", "all_test_labeled 却漏了合格用户"),
    (_backfilled_key_missing, "backfilled_declared", "meta 里没填 backfilled"),
    (_fitted_beyond_anchor, "fitted_cutoff", "拟合产物用到锚点之后的周期"),
]


@pytest.mark.parametrize(
    "break_it,rule_id,why",
    BREAKAGES,
    ids=[f"{rule_id}:{why}" for _, rule_id, why in BREAKAGES],
)
def test_breakage_is_caught(clean: SynthPanel, break_it, rule_id: str, why: str) -> None:
    broken = clean.copy()
    break_it(broken)
    violations = validate_source(broken.meta(), broken.source())
    hit = [v for v in violations if v.rule_id == rule_id]
    assert hit, f"{why}：期待 {rule_id} 报警，实际报的是 {[v.rule_id for v in violations]}"
    # 契约里的规则必须报出 01 的节号，这样报错本身就是查契约的索引；
    # 本仓扩展的规则必须自报是扩展，免得被当成契约的要求。
    section = next(r.section for r in RULES if r.rule_id == rule_id)
    if section.startswith("01 §"):
        assert all(v.rule.startswith("01 §") for v in hit)
    else:
        assert all("本仓扩展" in v.rule for v in hit)


def test_every_rule_has_a_negative() -> None:
    """每条由校验器负责的规则都至少有一个反例。漏了就在这里挡住。"""
    covered = {rule_id for _, rule_id, _ in BREAKAGES}
    enforced = {r.rule_id for r in RULES if r.checked_by == "validator"}
    assert enforced - covered == set(), f"这些规则还没有反例：{sorted(enforced - covered)}"


def test_hist_label_from_present_is_left_to_the_adapter(clean: SynthPanel) -> None:
    """01 §10 里唯一一条不由校验器判的规则。

    契约原话：校验器只检查格式，01 §6 三个样例的验收由适配器的测试负责。所以把
    `h_*` 改成"present 一减就能推出来"的样子，校验器**不**该报警——这一条的反例
    在适配器那边（M5、M7）。
    """
    broken = clean.copy()
    meta = broken.meta()
    lag = meta.column("h_000").reveal_lag or 0
    g = meta.feature_start + broken.features["period"].to_numpy()
    visible = (g + lag) <= meta.feature_end
    broken.features.loc[visible, "h_000"] = (
        1.0 - broken.features.loc[visible, "present"].to_numpy()
    ).astype(np.float32)
    violations = validate_source(broken.meta(), broken.source())
    assert [v for v in violations if v.rule_id == "hist_not_from_present"] == []
    assert any(r.rule_id == "hist_not_from_present" and r.checked_by == "adapter" for r in RULES)


def test_violation_text_names_the_column() -> None:
    """报错要能直接定位：哪一列、哪一条。"""
    broken = make_panel(SynthConfig(seed=11))
    _numeric_nan(broken)
    violations = validate_source(broken.meta(), broken.source())
    assert any("c_000" in v.detail for v in violations)
