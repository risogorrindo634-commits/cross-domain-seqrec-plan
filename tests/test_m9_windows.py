"""首轮窗口只验证时间几何和数据方声明，不把日历长度当成开机授权（01§2、02§5）。"""

import json

import pytest

from rsi.schema import Blocked
from rsi.windows import main, verify


def _summary(n=32):
    return {"dataset": "yambda_5b", "task": "drop_50", "data_version": "synthetic",
            "complete_weeks": list(range(n)), "negatives_observable": True,
            "available_at": {str(e): e+4 for e in range(11, n-12, 2)}}


def test_first_development_pair_and_boundary():
    summary = _summary()
    result = verify(summary)
    assert result["latest_supervision"] == 23 and result["training_ends"] == [11, 13, 15, 17, 19]
    assert result["judgement_ends"] == [23, 27]
    assert not result["training_authorized"] and not result["registrable"]
    assert [(w["feature_start"], w["feature_end"], w["label_start"], w["label_end"])
            for w in result["windows"][-2:]] == [(12, 23, 24, 27), (16, 27, 28, 31)]
    summary["available_at"]["11"] = 23
    updated = verify(summary)
    assert updated["plan_sha256"] == result["plan_sha256"]
    assert updated["evidence_sha256"] != result["evidence_sha256"]


def test_shorter_horizon_is_another_problem(tmp_path, capsys):
    path = tmp_path.resolve() / "dev.json"
    path.write_text(json.dumps(_summary(28)))
    assert main(["--evidence", str(path)]) == 2
    assert not capsys.readouterr().out
    assert main(["--profile", "three", "--evidence", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["training_ends"] == [11, 13, 15] and result["judgement_ends"] == [19, 23]
    assert result["plan_sha256"] != verify(_summary())["plan_sha256"]
    assert not result["training_authorized"]


@pytest.mark.parametrize("change", [
    {"data_version": ""}, {"dataset": "other"}, {"task": "other"}, {"negatives_observable": 1},
    {"negatives_observable": False}, {"extra": "不可见"}, {"available_at": {"19": 23}},
    {"complete_weeks": list(range(31))}, {"complete_weeks": list(range(33))},
    {"complete_weeks": [False] + list(range(1, 32))},
    {"complete_weeks": [0] + list(range(31))}, {"complete_weeks": list(range(32))[::-1]},
])
def test_bad_summary(change):
    with pytest.raises(Blocked):
        verify({**_summary(), **change})


@pytest.mark.parametrize("end,available", [(19, 24), (11, 24), (17, 20), (19, 23.0), (15, True)])
def test_early_delayed_or_non_integer_supervision(end, available):
    summary = _summary()
    summary["available_at"][str(end)] = available
    with pytest.raises(Blocked):
        verify(summary)
