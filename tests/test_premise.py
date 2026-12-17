"""三条前提与五种结局（契约 02 §6、§2.2、§2.3，验收样例在 02 §8 末尾）。

这一组测试的重点不是"算得对不对"，而是**什么情况下不该出数**。02 §8 末尾给了三个
前提样例（P1/P2/P3），这里让它们真的走一遍 `compare()`，并逐条断言该有的东西有、
不该有的东西没有：覆盖不过就只有覆盖报告，候选越界就只有拒判理由，对照越界才有指标
但没有结论。

时间口径按 01 §9：训练用的面板锚点在前（周期 11），评测锚点在后（周期 23），这样一个
正常的候选的所有截止期都能 ≤ e。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluator.access import AccessReport
from evaluator.compare import compare
from evaluator.predictions import PredictionError, PredictionSet, load_predictions
from evaluator.premise import (
    PremiseError,
    PremiseFailure,
    RunDir,
    check_cutoffs,
    parse_data_usage,
    premise_checks,
)
from evaluator.samples import load_premise_samples
from evaluator.verdict import Expect
from panel_io.synth import SynthConfig, make_panel

TASK = "churn"
#: 评测锚点的 e。n_periods=24、feature_start=0 → feature_end = 23。
E = 23


def _panel():
    """评测锚点。用户多一些，好让 bootstrap 不至于一抽就只剩一类标签。"""
    return make_panel(SynthConfig(n_users=80, n_periods=24, anchor="A01", seed=3))


def _eval_users(panel) -> list[str]:
    return [str(u) for u in panel.eval_users[TASK]["user_id"]]


def _labels_of(panel, users: list[str]) -> np.ndarray:
    assert panel.labels is not None
    frame = panel.labels.set_index(panel.labels["user_id"].astype(str))
    return pd.to_numeric(frame.loc[users, TASK], errors="coerce").to_numpy(dtype=np.float64)


def _preds(panel, users: list[str], *, strength: float, seed: int, name: str) -> PredictionSet:
    """按标签掺一点噪声造分数。strength 越大越准。"""
    y = _labels_of(panel, users)
    rng = np.random.default_rng(seed)
    raw = strength * y + (1.0 - strength) * rng.random(len(users))
    scores = np.clip(raw, 0.0, 1.0)
    return PredictionSet(
        task=TASK,
        scores=pd.Series(scores, index=np.array(users, dtype=object), name=TASK),
        source=name,
    )


def _ok_usage() -> list[dict]:
    """一个守规矩的候选：在早一个锚点上训练，标签截止期也早于评测锚点。"""
    return [
        {"panel": "synth/A00", "use": "pretrain", "reads": "features", "cutoff": 11},
        {
            "panel": "synth/A00",
            "use": "finetune",
            "reads": f"labels:{TASK}",
            "cutoff": 15,
            "split": "train",
        },
    ]


def _late_usage() -> list[dict]:
    """同一份用途，但标签截止期越过了评测锚点。"""
    bad = _ok_usage()
    bad[1]["cutoff"] = E + 4
    return bad


def _run(name: str, usage: list[dict], n_seeds: int = 3) -> RunDir:
    return RunDir(
        name=name,
        seeds=tuple(range(n_seeds)),
        usage=tuple(parse_data_usage(usage)),
    )


# --------------------------------------------------------------------------- #
# 02 §8 末尾的三个前提样例
# --------------------------------------------------------------------------- #


def test_p1_coverage_failure_yields_only_a_coverage_report() -> None:
    """P1：候选缺 1 个应评用户 → 只输出覆盖报告，不计算指标、不判定、不登记。"""
    panel = _panel()
    users = _eval_users(panel)
    cand = _preds(panel, users, strength=0.7, seed=11, name="cand")
    ref = _preds(panel, users, strength=0.4, seed=12, name="ref")
    dropped = users[0]
    cand.scores = cand.scores.drop(index=dropped)

    comp = compare(
        panel.meta(),
        panel.source(),
        _run("cand", _ok_usage()),
        _run("ref", _ok_usage()),
        task=TASK,
        expect=Expect("更高"),
        candidate_predictions=[cand],
        reference_predictions=[ref],
    )

    assert comp.mode == "coverage_failed"
    assert comp.registrable is False
    assert comp.coverage is not None and comp.coverage.ok is False
    assert comp.coverage.missing_candidate == 1
    assert comp.coverage.missing_reference == 0
    assert dropped in comp.coverage.missing_examples
    # 不该有的东西一个都没有
    assert comp.candidate_metrics == ()
    assert comp.reference_metrics == ()
    assert comp.pairs == ()
    assert comp.judgement is None
    assert "覆盖不通过" in comp.summary()


def test_p2_candidate_out_of_bounds_refuses_to_judge() -> None:
    """P2：候选有一项数据用途越界 → 拒绝判定，并列出越界的用途和截止期。"""
    panel = _panel()
    users = _eval_users(panel)
    comp = compare(
        panel.meta(),
        panel.source(),
        _run("cand", _late_usage()),
        _run("ref", _ok_usage()),
        task=TASK,
        expect=Expect("更高"),
        candidate_predictions=[_preds(panel, users, strength=0.9, seed=21, name="cand")],
        reference_predictions=[_preds(panel, users, strength=0.3, seed=22, name="ref")],
    )

    assert comp.mode == "refused"
    assert comp.registrable is False
    # 覆盖查过了，才轮到截止期——顺序不能反
    assert comp.coverage is not None and comp.coverage.ok is True
    assert comp.candidate_metrics == ()
    assert comp.judgement is None
    bad = [f for f in comp.premise_failures if f.side == "candidate"]
    assert [f.kind for f in bad] == ["out_of_bounds"]
    assert str(E + 4) in bad[0].detail and str(E) in bad[0].detail
    assert "候选" in comp.summary()


def test_p3_reference_out_of_bounds_gives_metrics_but_no_verdict() -> None:
    """P3：对照越界 → 照常输出指标并标为"参考"，不给方向结论和问题结论。"""
    panel = _panel()
    users = _eval_users(panel)
    comp = compare(
        panel.meta(),
        panel.source(),
        _run("cand", _ok_usage()),
        _run("ref", _late_usage()),
        task=TASK,
        expect=Expect("更高"),
        candidate_predictions=[_preds(panel, users, strength=0.9, seed=31, name="cand")],
        reference_predictions=[_preds(panel, users, strength=0.3, seed=32, name="ref")],
    )

    assert comp.mode == "reference_only"
    assert comp.registrable is False
    assert comp.reference_is_informational is True
    assert len(comp.candidate_metrics) == 1 and len(comp.reference_metrics) == 1
    assert np.isfinite(comp.candidate_metrics[0].auc)
    # 有指标，但没有配对、没有结论
    assert comp.pairs == ()
    assert comp.judgement is None
    assert [f.side for f in comp.premise_failures] == ["reference"]
    assert any("重训" in n for n in comp.notes)


def test_premise_samples_are_the_three_cases_above() -> None:
    """把 02 §8 那张表和上面三个测试钉在一起，改一边就会露出来。"""
    cases = {c["id"]: c for c in load_premise_samples()}
    assert set(cases) == {"P1", "P2", "P3"}
    assert cases["P1"]["mode"] == "coverage_failed"
    assert cases["P2"]["mode"] == "refused"
    assert cases["P3"]["mode"] == "reference_only"


# --------------------------------------------------------------------------- #
# 三条前提都过
# --------------------------------------------------------------------------- #


def test_all_premises_pass_gives_a_registrable_judgement() -> None:
    panel = _panel()
    users = _eval_users(panel)
    comp = compare(
        panel.meta(),
        panel.source(),
        _run("cand", _ok_usage()),
        _run("ref", _ok_usage()),
        task=TASK,
        expect=Expect("更高"),
        candidate_predictions=[_preds(panel, users, strength=0.9, seed=100 + i, name=f"c{i}") for i in range(3)],
        reference_predictions=[_preds(panel, users, strength=0.3, seed=200 + i, name=f"r{i}") for i in range(3)],
        n_boot=120,
        access=[
            AccessReport(side="candidate", status="verified"),
            AccessReport(side="reference", status="verified"),
        ],
        integrity_status="verified",
    )

    assert comp.mode == "judged"
    assert comp.registrable is True
    assert comp.premise_failures == ()
    assert len(comp.pairs) == 3
    assert comp.judgement is not None
    # 候选是按标签造的，对照几乎是噪声，方向应该站得住
    assert comp.judgement.direction == "更高"
    assert comp.judgement.verdict == "通过"
    doc = comp.to_json()
    assert doc["registrable"] is True
    assert doc["judgement"]["direction"] == "更高"
    assert len(doc["metrics"]["candidate"]) == 3


def test_one_reference_seed_cannot_support_a_verdict() -> None:
    """02 §6.1 规则 1：对照只有 1 个种子，σ₀ 算不出来，结论一律是证据不足。"""
    panel = _panel()
    users = _eval_users(panel)
    comp = compare(
        panel.meta(),
        panel.source(),
        _run("cand", _ok_usage(), n_seeds=1),
        _run("ref", _ok_usage(), n_seeds=1),
        task=TASK,
        expect=Expect("更高"),
        candidate_predictions=[_preds(panel, users, strength=0.9, seed=41, name="cand")],
        reference_predictions=[_preds(panel, users, strength=0.3, seed=42, name="ref")],
        n_boot=80,
    )
    assert comp.mode == "judged"
    assert comp.judgement is not None
    assert comp.judgement.direction == "证据不足"
    assert comp.judgement.verdict == "证据不足"
    assert any("σ₀" in n for n in comp.notes)


# --------------------------------------------------------------------------- #
# 截止期检查本身（01 §9）
# --------------------------------------------------------------------------- #


def test_missing_data_usage_counts_as_out_of_bounds() -> None:
    """03 §1 最后一句：缺项与越界同样处理。"""
    panel = _panel()
    failures = check_cutoffs([], panel.meta(), side="candidate")
    assert [f.kind for f in failures] == ["missing_usage"]
    assert "data_usage" in failures[0].detail


def test_oot_forbids_the_anchor_own_train_labels_but_internal_allows_them() -> None:
    """01 §9：两种口径只差这一条——内部口径允许 e 这个锚点自己 train 用户的标签。"""
    panel = _panel()
    meta = panel.meta()
    usage = parse_data_usage(
        [
            {
                "panel": meta.panel_id,
                "use": "finetune",
                "reads": f"labels:{TASK}",
                "cutoff": meta.tasks[TASK].available_at,
                "split": "train",
            }
        ]
    )
    assert meta.tasks[TASK].available_at > E  # 否则这个测试什么也没验到

    oot = check_cutoffs(usage, meta, side="candidate", view="oot")
    assert [f.kind for f in oot] == ["out_of_bounds"]

    internal = check_cutoffs(usage, meta, side="candidate", view="internal")
    assert internal == []


def test_internal_view_does_not_excuse_test_split_labels() -> None:
    """豁免只给 train 用户。test 用户的标签在两种口径下都不能读。"""
    panel = _panel()
    meta = panel.meta()
    usage = parse_data_usage(
        [
            {
                "panel": meta.panel_id,
                "use": "finetune",
                "reads": f"labels:{TASK}",
                "cutoff": meta.tasks[TASK].available_at,
                "split": "test",
            }
        ]
    )
    assert [f.kind for f in check_cutoffs(usage, meta, side="candidate", view="internal")] == [
        "out_of_bounds"
    ]


def test_pretrain_beyond_the_anchor_is_a_violation_in_both_views() -> None:
    panel = _panel()
    meta = panel.meta()
    usage = parse_data_usage(
        [{"panel": meta.panel_id, "use": "pretrain", "reads": "features", "cutoff": E + 1}]
    )
    for view in ("oot", "internal"):
        failures = check_cutoffs(usage, meta, side="candidate", view=view)
        assert [f.kind for f in failures] == ["out_of_bounds"], view
        assert "预训练语料" in failures[0].detail


def test_cross_dataset_cutoff_needs_its_own_anchor() -> None:
    """问题说明 1 的暂行口径：跨数据集的周期号不可比，要自报源域的开发锚点。"""
    panel = _panel()
    meta = panel.meta()

    unreported = parse_data_usage(
        [{"panel": "vk/A00", "use": "pretrain", "reads": "features", "cutoff": 19}]
    )
    failures = check_cutoffs(unreported, meta, side="candidate")
    assert [f.kind for f in failures] == ["incomparable_cutoff"]
    assert "source_dev_anchor_end" in failures[0].detail

    within = parse_data_usage(
        [
            {
                "panel": "vk/A00",
                "use": "pretrain",
                "reads": "features",
                "cutoff": 19,
                "source_dev_anchor_end": 19,
            }
        ]
    )
    assert check_cutoffs(within, meta, side="candidate") == []

    beyond = parse_data_usage(
        [
            {
                "panel": "vk/A00",
                "use": "pretrain",
                "reads": "features",
                "cutoff": 20,
                "source_dev_anchor_end": 19,
            }
        ]
    )
    bad = check_cutoffs(beyond, meta, side="candidate")
    assert [f.kind for f in bad] == ["out_of_bounds"]
    assert "源域自身的开发锚点" in bad[0].detail


def test_unknown_use_is_reported() -> None:
    panel = _panel()
    usage = parse_data_usage(
        [{"panel": "synth/A00", "use": "distill", "reads": "features", "cutoff": 11}]
    )
    failures = check_cutoffs(usage, panel.meta(), side="candidate")
    assert [f.kind for f in failures] == ["bad_use"]


def test_from_init_chain_is_flattened_and_still_checked() -> None:
    """03 §1：`--init` 继承那个模型登记的全部截止期，继承来的也要查。"""
    uses = parse_data_usage(
        [
            {"panel": "synth/A01", "use": "finetune", "reads": "features", "cutoff": 20},
            {
                "from_init": "runs/base",
                "data_usage": [
                    {"panel": "synth/A00", "use": "pretrain", "reads": "features", "cutoff": 99}
                ],
            },
        ]
    )
    assert len(uses) == 2
    inherited = [u for u in uses if u.inherited_from][0]
    assert inherited.inherited_from == "runs/base"
    assert "继承自 runs/base" in inherited.describe()
    panel = _panel()
    failures = check_cutoffs(uses, panel.meta(), side="candidate")
    assert [f.kind for f in failures] == ["out_of_bounds"]
    assert "继承自 runs/base" in failures[0].detail


def test_data_usage_missing_a_field_is_an_error_not_a_pass() -> None:
    with pytest.raises(PremiseError, match="缺字段"):
        parse_data_usage([{"panel": "synth/A00", "use": "pretrain", "reads": "features"}])


def test_premise_checks_reports_both_sides() -> None:
    panel = _panel()
    failures = premise_checks(
        _run("cand", _late_usage()),
        _run("ref", _late_usage()),
        panel.meta(),
    )
    assert sorted({f.side for f in failures}) == ["candidate", "reference"]


# --------------------------------------------------------------------------- #
# 排障口径（02 §2.3）
# --------------------------------------------------------------------------- #


def test_diagnostic_mode_uses_the_intersection_and_never_judges() -> None:
    panel = _panel()
    users = _eval_users(panel)
    cand = _preds(panel, users, strength=0.8, seed=51, name="cand")
    ref = _preds(panel, users, strength=0.4, seed=52, name="ref")
    cand.scores = cand.scores.drop(index=users[:3])
    ref.scores = ref.scores.drop(index=users[-2:])

    comp = compare(
        panel.meta(),
        panel.source(),
        _run("cand", _late_usage()),  # 越界也照算，因为这是排障
        _run("ref", _ok_usage()),
        task=TASK,
        expect=Expect("更高"),
        diagnostic=True,
        candidate_predictions=[cand],
        reference_predictions=[ref],
    )

    assert comp.mode == "diagnostic"
    assert comp.registrable is False
    assert comp.judgement is None
    assert comp.coverage is None  # 排障不走覆盖这一关
    assert comp.candidate_metrics[0].n == len(users) - 5
    assert any("交集" in n for n in comp.notes)


# --------------------------------------------------------------------------- #
# 预测文件读入（02 §1、§2.1）
# --------------------------------------------------------------------------- #


def test_predictions_round_trip_through_csv(tmp_path: Path) -> None:
    panel = _panel()
    users = _eval_users(panel)
    seed_dir = tmp_path / "seed_0"
    seed_dir.mkdir()
    preds = _preds(panel, users, strength=0.7, seed=61, name="mem")
    frame = pd.DataFrame({"USER_ID": users, TASK: preds.scores.reindex(users).to_numpy()})
    frame.to_csv(seed_dir / "result_0.csv", index=False)

    loaded = load_predictions(seed_dir, TASK)
    assert loaded.users == set(users)
    assert loaded.take(users) == pytest.approx(preds.take(users))
    assert loaded.n_duplicate_rows == 0 and loaded.n_empty_ids == 0


def test_duplicate_rows_are_dropped_when_they_agree_and_rejected_when_they_do_not(
    tmp_path: Path,
) -> None:
    same = tmp_path / "same.csv"
    same.write_text("USER_ID,churn\nu1,0.2\nu1,0.2\nu2,0.9\n", encoding="utf-8")
    loaded = load_predictions(same, TASK)
    assert loaded.n_rows == 3
    assert loaded.n_duplicate_rows == 1
    assert set(loaded.users) == {"u1", "u2"}

    clash = tmp_path / "clash.csv"
    clash.write_text("USER_ID,churn\nu1,0.2\nu1,0.3\n", encoding="utf-8")
    with pytest.raises(PredictionError, match="取值不同"):
        load_predictions(clash, TASK)


def test_empty_ids_are_dropped_and_counted(tmp_path: Path) -> None:
    f = tmp_path / "r.csv"
    f.write_text("USER_ID,churn\nu1,0.2\n ,0.4\nu2,0.6\n", encoding="utf-8")
    loaded = load_predictions(f, TASK)
    assert loaded.n_empty_ids == 1
    assert set(loaded.users) == {"u1", "u2"}


def test_scores_outside_the_unit_interval_are_rejected(tmp_path: Path) -> None:
    f = tmp_path / "r.csv"
    f.write_text("USER_ID,churn\nu1,1.4\n", encoding="utf-8")
    with pytest.raises(PredictionError, match=r"\[0, 1\]"):
        load_predictions(f, TASK)


def test_missing_score_column_names_what_it_found(tmp_path: Path) -> None:
    f = tmp_path / "r.csv"
    f.write_text("USER_ID,score\nu1,0.4\n", encoding="utf-8")
    with pytest.raises(PredictionError, match="churn"):
        load_predictions(f, TASK)


def test_eval_users_digest_must_match_meta() -> None:
    """清单一换，所有轮次的结论就不再回答同一个问题（01 §8）。"""
    panel = _panel()
    users = _eval_users(panel)
    source = panel.source(eval_users_sha256={TASK: "0" * 64})
    with pytest.raises(PredictionError, match="sha256"):
        compare(
            panel.meta(),
            source,
            _run("cand", _ok_usage()),
            _run("ref", _ok_usage()),
            task=TASK,
            expect=Expect("更高"),
            candidate_predictions=[_preds(panel, users, strength=0.8, seed=71, name="c")],
            reference_predictions=[_preds(panel, users, strength=0.4, seed=72, name="r")],
        )


# --------------------------------------------------------------------------- #
# 02 §6 前提 2 的读取记录一侧（核对本身在 tests/test_access_log.py）
# --------------------------------------------------------------------------- #


def _judged(panel, users, *, access=()):
    return compare(
        panel.meta(),
        panel.source(),
        _run("cand", _ok_usage()),
        _run("ref", _ok_usage()),
        task=TASK,
        expect=Expect("更高"),
        candidate_predictions=[_preds(panel, users, strength=0.8, seed=81, name="c")],
        reference_predictions=[_preds(panel, users, strength=0.4, seed=82, name="r")],
        access=access,
    )


def test_absent_access_log_keeps_the_numbers_but_blocks_registration() -> None:
    """开发档拿不到读取记录：照常出数，但结论不可登记（02§6 前提 2、00§2#3）。"""
    panel = _panel()
    users = _eval_users(panel)
    comp = _judged(
        panel,
        users,
        access=[
            AccessReport(side="candidate", status="absent", notes=["没有 --key"]),
            AccessReport(side="reference", status="absent"),
        ],
    )
    assert comp.mode == "judged"
    assert comp.judgement is not None
    assert comp.registrable is False, "没有签名记录的结论不能用于晋级"
    assert "没有 --key" in comp.notes
    assert "只作参考" in comp.summary()
    assert comp.to_json()["access"][0]["status"] == "absent"


def test_failed_access_log_on_candidate_refuses_to_judge() -> None:
    """候选的读取记录核对不过 → 和越界一样拒判，没有指标、没有结论。"""
    panel = _panel()
    users = _eval_users(panel)
    comp = _judged(
        panel,
        users,
        access=[
            AccessReport(
                side="candidate",
                status="failed",
                failures=(PremiseFailure("bad_access_log", "candidate", "签名不符"),),
            ),
            AccessReport(side="reference", status="verified"),
        ],
    )
    assert comp.mode == "refused"
    assert comp.candidate_metrics == () and comp.judgement is None
    assert [f.kind for f in comp.premise_failures] == ["bad_access_log"]


def test_failed_access_log_on_reference_only_yields_reference_numbers() -> None:
    panel = _panel()
    users = _eval_users(panel)
    comp = _judged(
        panel,
        users,
        access=[
            AccessReport(side="candidate", status="verified"),
            AccessReport(
                side="reference",
                status="failed",
                failures=(PremiseFailure("label_in_inference", "reference", "推理挂了标签"),),
            ),
        ],
    )
    assert comp.mode == "reference_only"
    assert comp.registrable is False
    assert comp.reference_metrics != ()


def test_verified_access_log_registers_and_waives_missing_data_usage() -> None:
    """读取记录通过核对且完整性核对通过时，预测目录里没有 train_report.json 不再算缺项（截止期以记录为准）。"""
    panel = _panel()
    users = _eval_users(panel)
    empty = RunDir(name="cand", seeds=(0,), usage=())
    comp = compare(
        panel.meta(),
        panel.source(),
        empty,
        _run("ref", _ok_usage(), n_seeds=1),
        task=TASK,
        expect=Expect("更高"),
        candidate_predictions=[_preds(panel, users, strength=0.8, seed=91, name="c")],
        reference_predictions=[_preds(panel, users, strength=0.4, seed=92, name="r")],
        access=[
            AccessReport(side="candidate", status="verified"),
            AccessReport(side="reference", status="verified"),
        ],
        integrity_status="verified",
    )
    assert comp.mode == "judged" and comp.registrable is True
    assert [f.kind for f in comp.premise_failures] == []


def test_missing_data_usage_still_refuses_without_a_verified_log() -> None:
    """反过来：没有读取记录兜底时，缺 data_usage 仍按 02§6 拒判。"""
    panel = _panel()
    users = _eval_users(panel)
    comp = compare(
        panel.meta(),
        panel.source(),
        RunDir(name="cand", seeds=(0,), usage=()),
        _run("ref", _ok_usage()),
        task=TASK,
        expect=Expect("更高"),
        candidate_predictions=[_preds(panel, users, strength=0.8, seed=93, name="c")],
        reference_predictions=[_preds(panel, users, strength=0.4, seed=94, name="r")],
        access=[AccessReport(side="candidate", status="absent")],
    )
    assert comp.mode == "refused"
    assert "missing_usage" in {f.kind for f in comp.premise_failures}


def test_development_integrity_blocks_registration_even_with_verified_access_logs() -> None:
    """00§5.1：开发核对状态下即使双侧读取记录都签名有效，也不得标为可登记。"""
    panel = _panel()
    users = _eval_users(panel)
    comp = compare(
        panel.meta(),
        panel.source(),
        _run("cand", _ok_usage()),
        _run("ref", _ok_usage()),
        task=TASK,
        expect=Expect("更高"),
        candidate_predictions=[_preds(panel, users, strength=0.8, seed=95, name="c")],
        reference_predictions=[_preds(panel, users, strength=0.4, seed=96, name="r")],
        access=[
            AccessReport(side="candidate", status="verified"),
            AccessReport(side="reference", status="verified"),
        ],
        integrity_status="development",
    )
    assert comp.mode == "judged"
    assert comp.registrable is False
    assert "开发核对状态" in comp.summary()


@pytest.mark.parametrize(
    "access",
    [
        (),
        (AccessReport(side="candidate", status="verified"),),
        (AccessReport(side="reference", status="verified"),),
    ],
)
def test_empty_or_single_side_access_blocks_registration(access: tuple[AccessReport, ...]) -> None:
    """02§6 前提 2/3：未传读取记录或只核对了一侧时，不得静默标为可登记。"""
    panel = _panel()
    users = _eval_users(panel)
    comp = compare(
        panel.meta(),
        panel.source(),
        _run("cand", _ok_usage()),
        _run("ref", _ok_usage()),
        task=TASK,
        expect=Expect("更高"),
        candidate_predictions=[_preds(panel, users, strength=0.8, seed=97, name="c")],
        reference_predictions=[_preds(panel, users, strength=0.4, seed=98, name="r")],
        access=access,
        integrity_status="verified",
    )
    assert comp.mode == "judged"
    assert comp.registrable is False


def _seed_comparison(left, right, *, view="oot", extra=(), missing_last=False):
    """02 §6.1：故意让两侧分数相差很大，错误配对也必须只得到证据不足。"""
    panel = _panel()
    users = _eval_users(panel)
    usage = _run("cand", _ok_usage()).usage
    a = [_preds(panel, users, strength=0.99, seed=100+i, name=f"a{i}") for i in left]
    b = [_preds(panel, users, strength=0.02, seed=200+i, name=f"b{i}") for i in right]
    if missing_last:
        a[-1] = _preds(panel, users[:-1], strength=0.99, seed=119, name="incomplete")
    return compare(panel.meta(), panel.source(), RunDir(name="c", seeds=left, usage=usage),
                   RunDir(name="r", seeds=right, usage=usage), task=TASK, expect=Expect("更高"),
                   view=view, candidate_predictions=a, reference_predictions=b, n_boot=45,
                   access=(*extra, AccessReport(side="candidate", status="verified"),
                           AccessReport(side="reference", status="verified")), integrity_status="verified")


@pytest.mark.parametrize("left,right", [
    ((17, 29, 43), (17, 29, 47)), ((17, 29, 43, 47), (17, 29, 43)),
    ((17, 29, 29), (17, 29, 29)), ((17, 29, 43), (18, 30, 44)),
])
def test_seed_values_must_be_identical_and_distinct(left, right):
    import json
    comp = _seed_comparison(left, right)
    assert comp.judgement.verdict == comp.judgement.direction == "证据不足"
    assert comp.pairs == () and not comp.registrable
    assert "种子" in comp.judgement.reason
    json.dumps(comp.to_json(), allow_nan=False)


def test_pairs_follow_seed_numbers_even_in_different_order():
    comp = _seed_comparison((17, 29, 43), (29, 43, 17))
    assert [(p.seed_a, p.seed_b) for p in comp.pairs] == [(17, 17), (29, 29), (43, 43)]
    assert comp.registrable


def test_all_seed_outputs_are_checked_for_coverage():
    comp = _seed_comparison((17, 29, 43, 47), (17, 29, 43), missing_last=True)
    assert comp.mode == "coverage_failed" and comp.judgement is None


def test_duplicate_access_reports_and_internal_diagnosis_are_not_registrable():
    seeds = (17, 29, 43)
    assert not _seed_comparison(seeds, seeds, extra=(AccessReport(side="candidate", status="absent"),)).registrable
    assert not _seed_comparison(seeds, seeds, view="internal").registrable
