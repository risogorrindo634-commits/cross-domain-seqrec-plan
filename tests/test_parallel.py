"""独立训练的逻辑卡隔离、任务接续、异常记账和重入校验。"""

import subprocess
import threading
from copy import deepcopy
from pathlib import Path

import pytest

from panel_io.synth import SynthConfig, make_panel
from panel_io.views import export_view
from m8_replay import parallel
from m8_replay.run import atomic, read


@pytest.fixture
def args(tmp_path):
    pytest.importorskip("pyarrow")
    make_panel(SynthConfig(n_users=120)).write(tmp_path / "full")
    export_view(tmp_path / "full", tmp_path / "train", training=True)
    path = tmp_path / "a file.json"
    atomic(path, {"name": "check", "train": {"epochs": 1}})
    return parallel.parser().parse_args(
        [
            "--panel",
            str(tmp_path / "train"),
            "--task",
            "churn",
            "--recipe",
            f"A={path}",
            "--recipe",
            f"B={Path('recipes/smoke.json')}",
            "--seeds",
            "17",
            "29",
            "--slots",
            "1",
            "5",
            "--out",
            str(tmp_path / "out"),
            "--version",
            "test",
        ]
    )


def complete(folder, plan, seed):
    spec = plan["recipes"][folder.parent.name]
    cfg = spec["config"]
    usages = spec["usage"]
    rows = [{k: u.get(k) for k in ("panel", "reads", "use", "split")} for u in [*usages, usages[0]]]
    ledger = {"unsafe_read": False, "reads": rows, "registered_panels": sorted(plan["panels"])}
    report = {
        "device": "npu:0",
        "devices": 1,
        "recipe": cfg,
        "recipe_sha256": cfg["sha256"],
        "seed": seed,
        "task": plan["task"],
        "panels": plan["panels"],
        "early_stopping": {"enabled": False},
        "epochs": [{}] * cfg["train"]["epochs"],
        "model": {"meta_fingerprint": "meta"},
        "ledger": ledger,
        "data_usage": usages,
    }
    atomic(folder / "train_report.json", report)
    atomic(
        folder / "config.json",
        {
            "model": cfg["model"],
            "panel": plan["panels"][-1],
            "task": plan["task"],
            "meta_fingerprint": "meta",
        },
    )
    (folder / "model.safetensors").write_bytes(b"fixture")
    (folder / "train.log").write_text("训练结束")


def test_dispatch_and_reentry(args, monkeypatch):
    plan = parallel.plan_for(args)
    release = threading.Event()
    started = threading.Event()
    busy = set()
    lock = threading.Lock()

    def launch(_, folder, slot, seed):
        with lock:
            assert slot not in busy
            busy.add(slot)
        arm = folder.parent.name
        if (arm, seed) == ("A", 17):
            started.set()
            assert release.wait(10)
        elif seed == 29:
            assert started.wait(10)
            release.set()
        complete(folder, plan, seed)
        with lock:
            busy.remove(slot)

    monkeypatch.setattr(parallel, "launch", launch)
    rows = parallel.run(args)
    assert not busy and len(rows) == 4
    assert [[r["arm"], r["seed"]] for r in rows] == plan["jobs"]
    assert {r["slot"] for r in rows} == {1, 5}
    assert rows[0]["slot"] != rows[2]["slot"]
    assert all(r["state"] == "done" and r["card_hours"] > 0 for r in rows)
    args.slots = [2]
    monkeypatch.setattr(parallel, "launch", lambda *a: pytest.fail("07§3：已完成的任务不应重发"))
    assert parallel.run(args) == rows
    (args.out / "A/seed_17/model.safetensors").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="产物变化"):
        parallel.run(args)


@pytest.mark.parametrize(
    "name,value",
    [
        ("seeds", [-1]),
        ("slots", [-1, 0]),
        ("slots", [2, 2]),
        ("seeds", [17, 17]),
        ("version", " "),
        ("timeout", 7201),
        ("timeout", 0),
        ("recipe", ["../x=recipes/smoke.json"]),
        ("recipe", ["no-name"]),
        ("recipe", ["A=recipes/smoke.json", "A=recipes/smoke.json"]),
        ("recipe", ["A=recipes/smoke.json", "B=recipes/smoke.json"]),
        ("recipe", ["A=recipes/joint_T.json"]),
    ],
)
def test_bad_plan(args, name, value):
    setattr(args, name, value)
    with pytest.raises(ValueError):
        parallel.run(args)
    assert not args.out.exists()


def test_panel_boundaries(args):
    good = args.panel[0]
    args.panel = [good, good]
    with pytest.raises(ValueError, match="锚点"):
        parallel.run(args)
    args.panel = [good.parent / "full"]
    with pytest.raises(ValueError, match="训练视图"):
        parallel.run(args)
    args.panel = [good]
    args.out = good / "out"
    with pytest.raises(ValueError, match="分开"):
        parallel.run(args)
    assert not args.out.exists()


def test_cli_device(args, tmp_path, monkeypatch):
    def fake_run(cmd, **kw):
        assert cmd[:2] == ["env", "ASCEND_RT_VISIBLE_DEVICES=5"]
        assert "-m" in cmd and "train" in cmd and "--require-npu" in cmd
        assert "--unsafe-read" not in cmd and "--init" not in cmd
        assert cmd[cmd.index("--panel") + 1] == str(args.panel[0])
        assert cmd[cmd.index("--seed") + 1] == "29"
        assert kw["cwd"] == parallel.SOURCE_ROOT
        assert kw["timeout"] == 7200 and kw["check"] and not kw.get("shell")

    monkeypatch.setattr(subprocess, "run", fake_run)
    parallel.launch(args, tmp_path, 5, 29)


def test_stops_on_failure(args, monkeypatch):
    args.slots = [0]

    def fail(*a):
        raise subprocess.TimeoutExpired("train", 5)

    monkeypatch.setattr(parallel, "launch", fail)
    with pytest.raises(subprocess.TimeoutExpired):
        parallel.run(args)
    (row,) = read(args.out / "trials.json")
    assert row["state"] == "failed" and row["seconds"] > 0
    with pytest.raises(RuntimeError, match="已有调用"):
        parallel.run(args)
    args.seeds = [43]
    with pytest.raises(ValueError, match="计划已冻结"):
        parallel.run(args)


def test_changed_ledger(args):
    plan = parallel.plan_for(args)
    folder = args.out / "A/seed_17"
    folder.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="没有运行记录"):
        parallel.pending_jobs(args.out, plan, [])
    atomic(folder / "recipe.json", plan["recipes"]["A"]["raw"])
    complete(folder, plan, 17)
    path = folder / "train_report.json"
    report = read(path)
    for key, val in (
        ("device", "cpu"),
        ("seed", 29),
        ("panels", []),
        ("recipe_sha256", "invalid"),
        ("unsafe_read", {}),
        ("early_stopping", {"enabled": True}),
        ("epochs", []),
    ):
        atomic(path, {**report, key: val})
        with pytest.raises(ValueError, match="训练设备"):
            parallel.check_result(folder, plan, "A", 17)
    for target in ("test", "cutoff", "missing", "extra"):
        bad = deepcopy(report)
        if target == "test":
            bad["ledger"]["reads"][0]["split"] = "test"
        if target == "cutoff":
            bad["data_usage"][0]["cutoff"] += 1
        if target == "missing":
            bad["ledger"]["reads"].pop()
        if target == "extra":
            bad["data_usage"].append(bad["data_usage"][0])
        atomic(path, bad)
        with pytest.raises(ValueError, match="截止期"):
            parallel.check_result(folder, plan, "A", 17)


def test_late_auxiliary():
    m = make_panel(SynthConfig(n_users=100, tasks=("primary", "late"))).meta()
    from dataclasses import replace

    m = replace(m, tasks={**m.tasks, "late": replace(m.tasks["late"], available_at=88)})
    uses = parallel._usage([m], ("primary", "late", "missing"))
    assert [r["reads"] for r in uses] == ["labels:primary", "features"]


def test_limit_then_resume(args, monkeypatch):
    plan = parallel.plan_for(args)
    calls = []

    def launch(_, folder, slot, seed):
        calls.append((folder.parent.name, seed, slot))
        complete(folder, plan, seed)

    monkeypatch.setattr(parallel, "launch", launch)
    args.max_new = 1
    original = parallel.run(args)
    assert len(original) == 1
    args.max_new = None
    args.slots = [0]
    rows = parallel.run(args)
    assert rows[:1] == original and calls == [("A", 17, 1), ("B", 17, 0), ("A", 29, 0), ("B", 29, 0)]
    args.version = "changed"
    with pytest.raises(ValueError, match="计划已冻结"):
        parallel.run(args)


def test_slot_failure_keeps_others_running(args, monkeypatch):
    plan = parallel.plan_for(args)

    def launch(_, folder, slot, seed):
        if folder.parent.name == "A" and seed == 17:
            raise subprocess.CalledProcessError(1, "train")
        complete(folder, plan, seed)

    monkeypatch.setattr(parallel, "launch", launch)
    with pytest.raises(subprocess.CalledProcessError):
        parallel.run(args)
    rows = read(args.out / "trials.json")
    assert [r["state"] for r in rows] == ["failed", "done", "done", "done"]
    assert all(r["slot"] != rows[0]["slot"] for r in rows[1:])


def test_replaced_view(args, monkeypatch):
    args.slots = [1]

    def launch(*unused):
        atomic(args.panel[0] / "receipt.json", {})

    monkeypatch.setattr(parallel, "launch", launch)
    with pytest.raises(ValueError, match="视图的回执"):
        parallel.run(args)
    (row,) = read(args.out / "trials.json")
    assert row["state"] == "failed"


@pytest.mark.parametrize("filename", ["plan.json", "trials.json", "plan.tmp", "trials.tmp", ".lock", "A"])
def test_refuse_links(args, tmp_path, filename):
    args.out.mkdir()
    (args.out / filename).symlink_to(tmp_path / "target")
    with pytest.raises(ValueError, match="符号链接"):
        parallel.run(args)
    assert not (tmp_path / "target").exists()


@pytest.mark.parametrize(
    "change", ["duplicate", "reordered", "running", "hours", "slot", "wrong_weight", "config"]
)
def test_broken_history(args, monkeypatch, change):
    plan = parallel.plan_for(args)
    monkeypatch.setattr(parallel, "launch", lambda _, folder, slot, seed: complete(folder, plan, seed))
    events = parallel.run(args)
    folder = args.out / "A/seed_17"
    if change == "duplicate":
        events.append(events[0])
    elif change == "reordered":
        events.reverse()
    elif change == "running":
        events[0]["state"] = "running"
    elif change == "hours":
        events[0]["card_hours"] += 1
    elif change == "slot":
        events[0]["slot"] = -1
    elif change == "wrong_weight":
        (folder / "model.safetensors").unlink()
    else:
        f = folder / "config.json"
        atomic(f, {**read(f), "panel": "x"})
    atomic(args.out / "trials.json", events)
    with pytest.raises((ValueError, RuntimeError)):
        parallel.run(args)


def test_lock_and_bad_limit(args):
    args.max_new = 0
    with pytest.raises(ValueError, match="上限"):
        parallel.run(args)
    args.max_new = None
    with parallel.exclusive(args.out), pytest.raises(BlockingIOError):
        parallel.run(args)


def test_claim_failure_aborts_queue(args, monkeypatch):
    def fail_on_recipe(path, data):
        if path.name == "recipe.json":
            raise OSError("模拟磁盘写入失败")
        atomic(path, data)

    monkeypatch.setattr(parallel, "atomic", fail_on_recipe)
    monkeypatch.setattr(parallel, "launch", lambda *a: pytest.fail("07§3：计划写入失败不能再启动"))
    with pytest.raises(OSError, match="模拟"):
        parallel.run(args)
    assert list(args.out.glob("*/seed_*")) == [args.out / "A/seed_17"]
    (row,) = read(args.out / "trials.json")
    assert row["state"] == "failed" and "模拟" in row["error"] and row["card_hours"] == 0


def test_unnamed_recipe(args, tmp_path):
    source = tmp_path / "no-name.json"
    atomic(source, {"train": {"epochs": 1}})
    args.recipe = [f"test={source}"]
    spec = parallel.plan_for(args)["recipes"]["test"]
    copy = tmp_path / "recipe.json"
    atomic(copy, spec["raw"])
    assert spec["config"] == parallel.load_recipe(copy, tasks=("churn",)).to_json()
    assert spec["config"]["sha256"] == parallel.load_recipe(source, tasks=("churn",)).sha256


def test_joint_auxiliary(args, tmp_path):
    pytest.importorskip("torch")
    args.panel = []
    for idx in (0, 2):
        cfg = SynthConfig(
            n_users=150,
            n_numeric=3,
            n_enum=0,
            n_static_numeric=0,
            n_static_enum=0,
            n_hist=0,
            anchor=f"R{idx}",
            feature_start=idx,
            tasks=("churn", "aux"),
        )
        panel = make_panel(cfg)
        panel.meta_json["fitted"] = []
        if idx:
            panel.meta_json["tasks"][1].update(
                label_start=idx + 12, label_end=idx + 12, available_at=idx + 12
            )
        src = tmp_path / f"full{idx}"
        dest = tmp_path / f"train{idx}"
        panel.write(src)
        export_view(src, dest, training=True)
        args.panel.append(dest)
    path = tmp_path / "joint.json"
    args.recipe = [f"J={path}"]
    recipe = {"model": {"tasks": ["churn", "aux"]}, "train": {"joint": True, "aux_weight": 0.5}}
    atomic(path, recipe)
    seen = parallel.plan_for(args)["recipes"]["J"]["usage"]
    assert [u["reads"] for u in seen] == [
        "labels:churn",
        "features",
        "labels:churn",
        "labels:aux",
        "features",
    ]
    recipe["model"]["tasks"][-1] = "missing"
    atomic(path, recipe)
    with pytest.raises(ValueError, match="辅助"):
        parallel.plan_for(args)
    args.panel.reverse()
    with pytest.raises(ValueError, match="锚点"):
        parallel.plan_for(args)


def test_source_manifest_without_panel(tmp_path, monkeypatch):
    # 这个检查本身不依赖面板存储或昇腾。
    source = parallel.source_manifest()
    assert {"train.py", "model/net.py", "adapters/vk.py", "panel_io/reader.py",
            "ledger/usage.py", "evaluator/metrics.py", "m8_replay/parallel.py"} <= source.keys()
    assert all(not Path(name).is_absolute() and name.endswith(".py") for name in source)
    monkeypatch.setattr(parallel, "SOURCE_ROOT", tmp_path)
    for rel in source:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("初版")
    plan = {"source": parallel.source_manifest()}
    path = tmp_path / "model/net.py"
    path.write_text("新版")
    with pytest.raises(ValueError, match="运行源码"):
        parallel._check_code(plan)
    path.write_text("初版")
    new = tmp_path / "model/extra.py"
    new.write_text("新增")
    with pytest.raises(ValueError, match="运行源码"):
        parallel._check_code(plan)
    new.unlink()
    path.unlink()
    with pytest.raises(ValueError, match="运行源码"):
        parallel._check_code(plan)
    path.symlink_to(tmp_path / "train.py")
    with pytest.raises(ValueError, match="符号链接"):
        parallel.source_manifest()


def test_source_drift_during_run(args, monkeypatch):
    args.slots = [0]
    plan = parallel.plan_for(args)

    def launch(_, folder, slot, seed):
        complete(folder, plan, seed)
        changed = {**plan["source"], "model/net.py": "0" * 64}
        monkeypatch.setattr(parallel, "source_manifest", lambda: changed)

    monkeypatch.setattr(parallel, "launch", launch)
    with pytest.raises(ValueError, match="运行源码"):
        parallel.run(args)
    (event,) = read(args.out / "trials.json")
    assert event["state"] == "failed"
    log = args.out / "A/seed_17/train.log"
    assert event["files"]["train.log"] == parallel.file_hash(log)
    with pytest.raises(ValueError, match="计划已冻结"):
        parallel.run(args)


def test_changed_log_or_source_on_resume(args, monkeypatch):
    plan = parallel.plan_for(args)
    args.max_new = 1
    monkeypatch.setattr(parallel, "launch", lambda _, folder, slot, seed: complete(folder, plan, seed))
    parallel.run(args)
    log = args.out / "A/seed_17/train.log"
    log.write_text("被改写")
    with pytest.raises(RuntimeError, match="产物变化"):
        parallel.run(args)
    log.write_text("训练结束")
    changed = {**plan["source"], "train.py": "f" * 64}
    monkeypatch.setattr(parallel, "source_manifest", lambda: changed)
    with pytest.raises(ValueError, match="计划已冻结"):
        parallel.run(args)
    with pytest.raises(ValueError, match="运行源码"):
        parallel.check_result(log.parent, plan, "A", 17)


def test_claim_record_failure_leaves_no_orphan(args, monkeypatch):
    def fail(path, data):
        if path.name == "trials.json":
            raise OSError("模拟无法写账本")
        atomic(path, data)

    monkeypatch.setattr(parallel, "atomic", fail)
    with pytest.raises(OSError, match="写账本"):
        parallel.run(args)
    assert not list(args.out.glob("*/seed_*"))
