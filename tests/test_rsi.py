"""RSI 只读评测结果，任何试验都不能越过数据或预算边界。"""

from copy import deepcopy
import pytest
from m8_replay.check import decide, guard
from m8_replay.run import freeze, reserve


def test_canaries():
    good = dict(mode="judged", view="oot", judgement=dict(direction="更高", verdict="通过"))
    assert decide(good).startswith("保留候选")
    assert decide(good, True).startswith("预算耗尽")
    assert decide(dict(good, mode="reference_only")).startswith("拒判")
    uncertain = deepcopy(good)
    uncertain["judgement"].update(direction="证据不足", verdict="证据不足")
    assert decide(uncertain).startswith("证据不足")
    assert decide(good) == decide(deepcopy(good))
    panel = "yambda_500m/A02"
    report = dict(
        panels=[panel],
        seed=17,
        task="drop_50",
        data_usage=[
            dict(panel=panel, use="norm_stats", reads="features", cutoff=19),
            dict(panel=panel, use="finetune", reads="labels:drop_50", split="train", cutoff=23),
        ],
    )
    guard(report, 17, "500m")
    for key, value in [("split", "test"), ("cutoff", 99)]:
        bad = deepcopy(report)
        bad["data_usage"][1][key] = value
        with pytest.raises(ValueError):
            guard(bad, 17, "500m")
    for key, value in [("seed", 29), ("task", "wrong"), ("data_usage", [])]:
        with pytest.raises(ValueError):
            guard({**report, key: value}, 17, "500m")


def test_budget_and_replay(tmp_path):
    freeze(tmp_path, {"seed": 17})
    freeze(tmp_path, {"seed": 17})
    with pytest.raises(ValueError):
        freeze(tmp_path, {"seed": 43})
    failed = [dict(state="failed", seconds=5)]
    assert reserve(failed, 10, 2) == 5
    with pytest.raises(RuntimeError):
        reserve(failed, 5, 2)
    with pytest.raises(RuntimeError):
        reserve(failed, 9, 1)
    with pytest.raises(RuntimeError):
        reserve([dict(state="running")], 9, 2)


def test_feedback_never_dispatches():
    from m8_replay.check import feedback
    from m8_replay.run import recipes

    plan = dict(recipes=recipes("500m"), budget_seconds=10, question="YAM-DROP-001")
    trials = [dict(arm="linear", seconds=3), dict(arm="ple", seconds=5)]

    def replay(direction, verdict, budget=10):
        comp = dict(mode="judged", view="oot", judgement=dict(direction=direction, verdict=verdict))
        return feedback(comp, dict(plan, budget_seconds=budget), trials, "abc")

    yes = replay("更高", "通过")
    assert yes == replay("更高", "通过")
    assert yes["next_change"] == {"use_shortcut": False}
    for item in [
        replay("持平", "未通过"),
        replay("证据不足", "证据不足"),
        replay("更低", "未通过"),
        replay("更高", "通过", 8),
    ]:
        assert item["next_change"] is None and not item["auto_start"]
        assert item["baseline"] == "linear"
    assert not yes["auto_start"]


def test_partial_receipt_cannot_skip_training(tmp_path):
    from m8_replay.run import verify_trial, digest

    plan = dict(seeds=[17])
    event = dict(
        arm="linear",
        seed=17,
        id=digest([plan, "linear", 17]),
        plan_sha=digest(plan),
        state="done",
        files={},
    )
    with pytest.raises(RuntimeError):
        verify_trial(event, plan, "linear", 17, tmp_path)


def test_failed_launch_is_billed_and_not_retried(tmp_path, monkeypatch):
    from argparse import Namespace
    from m8_replay.run import train_pair, atomic, read
    import subprocess

    for name, role in [("A02", "train"), ("A03", "inference")]:
        d = tmp_path / name
        d.mkdir()
        atomic(d / "receipt.json", dict(role=role, validated=f"yambda_50m/{name}"))
    args = Namespace(
        out=tmp_path / "runs",
        scale="50m",
        train=tmp_path / "A02",
        predict=tmp_path / "A03",
        version="test",
        image="test",
        budget=100,
        pilot=False,
    )

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "train")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        train_pair(args)
    with pytest.raises(RuntimeError):
        train_pair(args)
    (trial,) = read(args.out / "trials.json")
    assert trial["state"] == "failed" and trial["seconds"] > 0


def test_cost_rollup_counts_failures_and_locked_review(tmp_path):
    from m8_replay.audit import summarize
    from m8_replay.run import atomic, digest

    plan = dict(question="YAM-DROP-001", lineage={"linear": None, "ple": "linear"}, scale="500m")
    atomic(tmp_path / "plan.json", plan)

    def event(arm, seed):
        return dict(
            plan_sha=digest(plan),
            id=digest([plan, arm, seed]),
            arm=arm,
            seed=seed,
            seconds=2,
            state="failed" if arm == "linear" else "done",
        )

    trials = [event("linear", 1)] + [event("ple", i) for i in range(50)]
    atomic(tmp_path / "trials.json", trials)
    costs = summarize([tmp_path])
    assert costs["total"]["seconds"] == 102 and costs["total"]["failed"] == 1
    assert costs["arms"]["ple"]["own"]["starts"] == 50
    assert costs["arms"]["ple"]["needs_locked_review"]
    with pytest.raises(ValueError):
        summarize([tmp_path, tmp_path])
    trials[0]["state"] = "running"
    atomic(tmp_path / "trials.json", trials)
    with pytest.raises(ValueError):
        summarize([tmp_path])


def test_parallel_failure_settles_wave_without_retry(tmp_path, monkeypatch):
    """并发失败时已启动的同批作业均要计费，后续批不能启动。"""
    import threading
    import subprocess
    from argparse import Namespace
    from m8_replay.run import train_pair, atomic, read

    for name, role in [("A02", "train"), ("A03", "inference")]:
        d = tmp_path / name
        d.mkdir()
        atomic(d / "receipt.json", dict(role=role, validated=f"yambda_500m/{name}"))
    args = Namespace(
        out=tmp_path / "runs",
        scale="500m",
        train=tmp_path / "A02",
        predict=tmp_path / "A03",
        version="test",
        image="test",
        budget=100,
        pilot=False,
        slots=4,
    )
    slots = set()
    barrier = threading.Barrier(4, timeout=10)

    def fail(cmd, **kwargs):
        assert kwargs["timeout"] <= 100 / 6
        slots.add(cmd[1])
        barrier.wait()
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        train_pair(args)
    assert slots == {f"ASCEND_RT_VISIBLE_DEVICES={i}" for i in range(4)}
    events = read(args.out / "trials.json")
    assert len(events) == 4 and all(e["state"] == "failed" and e["seconds"] > 0 for e in events)
    with pytest.raises(RuntimeError):
        train_pair(args)
