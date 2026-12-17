"""独立目录下的失败、在途预留、并发和谱系成本不能被短名或重入抹去。"""

import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest
import test_parallel

from m8_replay import parallel
from m8_replay.budget import ancestry, summarize
from m8_replay.run import atomic, file_hash, read

parallel_args = test_parallel.args
complete = test_parallel.complete


def policy(hours=None):
    return {"round": "first", "max_card_hours": hours, "parents": {"A": None, "B": "A", "C": "A"}}


@pytest.fixture
def job(parallel_args, tmp_path):
    args = parallel_args
    args.budget_plan = tmp_path / "budget.json"
    atomic(args.budget_plan, policy())
    args.batch_id = "fit"
    args.slots = [4]
    args.host_slots = [6]
    args.seeds = [17]
    return args


def fake(job, monkeypatch):
    plan = parallel.plan_for(job)
    monkeypatch.setattr(parallel, "launch", lambda _, folder, slot, seed: complete(folder, plan, seed))


def report(job):
    return read(job.out / "round.json")["summary"]


@pytest.mark.parametrize("bad", [0, -1, False, "1", float("inf"), float("nan")])
def test_invalid_amount(bad):
    with pytest.raises(ValueError, match="03 §4.2"):
        ancestry(policy(bad))


@pytest.mark.parametrize(
    "parents",
    [
        None,
        {},
        {"A": "A"},
        {"A": "B"},
        {"A": 0},
        {"A": "B", "B": "A"},
        {"A": None, "a": None},
        {"../A": None},
        {"": None},
        {"A": []},
    ],
)
def test_invalid_parents(parents):
    with pytest.raises(ValueError, match="03 §4.2"):
        ancestry(dict(policy(), parents=parents))


def test_lineage_excludes_siblings():
    def trial(k, state="done"):
        return {"state": state, "launched": True, "seconds": 180, "card_hours": 0.05, "arm": k}

    chains = ancestry(policy())
    previous = [trial("A") for _ in range(49)]
    branches = [trial("B"), trial("B", "failed"), trial("C")]
    counts = summarize(chains, [(previous, 10), (branches, 20)])
    assert counts["total"] == {"trials": 52, "card_hours": 2.6, "reserved_hours": 0}
    c = counts["candidates"]
    assert c["B"]["parent"] == "A" and c["B"]["own"]["trials"] == 2
    assert c["B"]["lineage"]["trials"] == 51 and c["B"]["requires_locked_anchor"]
    assert c["C"]["lineage"]["trials"] == 50 and not c["C"]["requires_locked_anchor"]
    assert c["A"]["lineage"] == c["A"]["own"]


@pytest.mark.parametrize(
    "update",
    [
        {"launched": 0},
        {"state": "done"},
        {"state": "unknown"},
        {"arm": "Z"},
        {"launched": True, "seconds": -1},
        {"launched": True, "seconds": 1, "card_hours": 0.02},
        {"seconds": 1, "card_hours": 1 / 3600},
    ],
)
def test_corrupt_records(update):
    item = {"arm": "B", "launched": False, "state": "failed", "seconds": 0, "card_hours": 0}
    item.update(update)
    with pytest.raises(ValueError, match="03 §4.2"):
        summarize(ancestry(policy()), [([item], 200)])


@pytest.mark.parametrize(
    "attr,value",
    [
        ("host_slots", []),
        ("host_slots", [False]),
        ("host_slots", [-1]),
        ("host_slots", [3, 3]),
        ("batch_id", None),
        ("batch_id", "../spill"),
        ("budget_plan", None),
    ],
)
def test_invalid_cli(job, attr, value):
    setattr(job, attr, value)
    with pytest.raises(ValueError, match="03 §"):
        parallel.run(job)
    assert not job.out.exists()


def test_spend_both_batches_once(job, monkeypatch):
    fake(job, monkeypatch)
    first = parallel.run(job)
    before = report(job)
    assert before["total"]["trials"] == 2
    assert before["candidates"]["B"]["lineage"] == before["total"]
    assert before["candidates"]["C"]["lineage"]["trials"] == 1
    assert before["total"]["reserved_hours"] == 0
    a = job.out / "batches/fit/A/seed_17/assignment.json"
    assert read(a) == {"arm": "A", "seed": 17, "slot": 4, "host_slot": 6, "id": first[0]["id"]}
    assert file_hash(a) == first[0]["assignment_sha256"]
    # 新卡只分给新任务，重入不能改写此前分配的物理号。
    job.slots, job.host_slots = [1], [7]
    assert parallel.run(job) == first and report(job) == before
    job.batch_id, job.seeds = "more", [29]
    other = parallel.run(job)
    c = report(job)
    assert c["total"]["trials"] == 4 and other[0]["host_slot"] == 7
    assert c["total"]["card_hours"] == pytest.approx(sum(e["card_hours"] for e in first + other))
    assert c["candidates"]["A"]["lineage"]["trials"] == 2
    assert c["candidates"]["B"]["lineage"]["trials"] == 4
    assert c["candidates"]["C"]["own"]["trials"] == 0


def test_parallel_reservation_is_shared(job, monkeypatch):
    job.recipe = job.recipe[:1]
    job.timeout = 90
    atomic(job.budget_plan, policy(0.025))
    other = deepcopy(job)
    other.batch_id, other.seeds = "second", [29]
    other.host_slots = [2]
    first = parallel.plan_for(job)
    launched, release = threading.Event(), threading.Event()

    def pause(a, folder, slot, seed):
        if seed == 17:
            launched.set()
            assert release.wait(15)
        complete(folder, first, seed)

    monkeypatch.setattr(parallel, "launch", pause)
    with ThreadPoolExecutor(max_workers=2) as pool:
        started = pool.submit(parallel.run, job)
        try:
            assert launched.wait(10)
            assert report(job)["total"] == {"trials": 1, "reserved_hours": 0.025, "card_hours": 0}
            with pytest.raises(RuntimeError, match="剩余卡时"):
                pool.submit(parallel.run, other).result(8)
            assert not (job.out / "batches/second/A").exists()
        finally:
            release.set()
        assert started.result(10)[0]["state"] == "done"
    assert report(job)["total"]["reserved_hours"] == 0
    # 本轮已花少量卡时，不能再次整额预留。缩短新批次的时限，才可从同一轮领取。
    with pytest.raises(RuntimeError, match="剩余卡时"):
        parallel.run(other)
    other.batch_id, other.timeout = "short", 60
    assert parallel.run(other)[0]["state"] == "done"
    assert report(job)["total"]["trials"] == 2


def test_failure_does_not_refund_or_rerun(job, monkeypatch):
    job.seeds = [17, 29]

    def fail(_, folder, slot, seed):
        (folder / "train.log").write_text("已超时")
        (folder / "partial").write_bytes(b"1")
        raise subprocess.TimeoutExpired("train", 20)

    monkeypatch.setattr(parallel, "launch", fail)
    with pytest.raises(subprocess.TimeoutExpired):
        parallel.run(job)
    base = job.out / "batches/fit"
    (failed,) = read(base / "trials.json")
    assert failed["launched"] and failed["seconds"] > 0
    assert failed["files"]["train.log"] == file_hash(base / "A/seed_17/train.log")
    assert report(job)["candidates"]["A"]["own"]["trials"] == 1
    assert report(job)["total"]["card_hours"] == failed["card_hours"]
    with pytest.raises(RuntimeError, match="已有调用"):
        parallel.run(job)
    job.continue_pending = True
    fake(job, monkeypatch)
    events = parallel.run(job)
    assert [e["state"] for e in events] == ["failed", "done", "done", "done"]
    assert events[0] == failed and report(job)["total"]["trials"] == 4
    assert report(job)["total"]["card_hours"] == pytest.approx(sum(e["card_hours"] for e in events))
    assert (base / "A/seed_17/partial").read_bytes() == b"1"
    with pytest.raises(RuntimeError, match="已有调用"):
        parallel.pending_jobs(base, read(base / "plan.json"), events)
    (base / "A/seed_17/partial").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="失败证据"):
        parallel.run(job)


def test_disk_error_not_a_training(job, monkeypatch):
    def fail(path, data):
        if path.name == "recipe.json":
            raise OSError("模拟写入失败")
        atomic(path, data)

    monkeypatch.setattr(parallel, "atomic", fail)
    with pytest.raises(OSError, match="模拟"):
        parallel.run(job)
    assert report(job)["total"] == {"trials": 0, "card_hours": 0, "reserved_hours": 0}
    (event,) = read(job.out / "batches/fit/trials.json")
    assert not event["launched"] and event["state"] == "failed"
    job.continue_pending = True
    with pytest.raises(RuntimeError):
        parallel.run(job)


@pytest.mark.parametrize(
    "item", ["round", "old", "summary", "host", "plan", "recipe", "remove", "upper", "path"]
)
def test_history_integrity(job, item, monkeypatch):
    fake(job, monkeypatch)
    parallel.run(job)
    batch = job.out / "batches/fit"
    job.batch_id, job.seeds = "more", [29]
    index = job.out / "round.json"
    if item == "round":
        index.unlink()
    elif item == "old":
        atomic(batch / "trials.json", [])
    elif item == "remove":
        (batch / "trials.json").unlink()
    elif item == "summary":
        value = read(index)
        value["summary"]["total"]["trials"] = 0
        atomic(index, value)
    elif item == "host":
        atomic(batch / "A/seed_17/assignment.json", {})
        job.batch_id, job.seeds = "fit", [17]
    elif item == "plan":
        atomic(job.budget_plan, dict(policy(), parents={"B": None, "A": "B"}))
    elif item == "recipe":
        atomic(job.budget_plan.parent / "a file.json", {"train": {"epochs": 2}})
    elif item == "upper":
        atomic(job.budget_plan, policy(1000))
    elif item == "path":
        (job.out / "batches/more").symlink_to(job.budget_plan.parent)
    with pytest.raises((RuntimeError, ValueError), match="03 §|07§"):
        parallel.run(job)


def test_abort_during_round_write_stops_other_batches(job, monkeypatch):
    from m8_replay import budget

    def fail(path, data):
        if path.name == "round.json" and data["batches"]:
            raise OSError("模拟轮次记录中断")
        atomic(path, data)

    monkeypatch.setattr(budget, "atomic", fail)
    monkeypatch.setattr(parallel, "launch", lambda *a: pytest.fail("03 §4.2：轮次未落盘不得训练"))
    with pytest.raises(OSError, match="中断"):
        parallel.run(job)
    job.batch_id = "another"
    with pytest.raises(RuntimeError, match="未计入整轮"):
        parallel.run(job)


def test_reserved_claim_rollback_for_same_batch(job, monkeypatch):
    job.host_slots, job.slots = [2, 5], [0, 1]
    job.timeout = 3600
    atomic(job.budget_plan, policy(1))
    fake(job, monkeypatch)
    with pytest.raises(RuntimeError, match="剩余卡时"):
        parallel.run(job)
    data = report(job)
    assert data["total"]["trials"] == 1 and data["total"]["reserved_hours"] == 0
    (row,) = read(job.out / "batches/fit/trials.json")
    assert row["state"] == "done"
    assert not (job.out / "batches/fit/B").exists()


def test_impossible_mapping(job, monkeypatch):
    job.slots = [1, 2]
    job.host_slots = [5, 5]
    with pytest.raises(ValueError, match="一一对应"):
        parallel.run(job)
    job.host_slots = [5, 7]

    def overwrite(_, folder, slot, seed):
        atomic(folder / "assignment.json", {})

    monkeypatch.setattr(parallel, "launch", overwrite)
    with pytest.raises(ValueError, match="设备分配"):
        parallel.run(job)
    assert report(job)["total"]["trials"] >= 1


@pytest.mark.parametrize("name", ("round.json", "round.tmp", ".round.lock", "batches"))
def test_linked_root(job, name, tmp_path):
    job.out.mkdir()
    target = tmp_path / "external"
    (job.out / name).symlink_to(target)
    with pytest.raises(ValueError, match="符号链接"):
        parallel.run(job)
    assert not target.exists()


def test_unplanned_candidate(job):
    atomic(job.budget_plan, dict(policy(), parents={"A": None}))
    with pytest.raises(ValueError, match="未登记"):
        parallel.run(job)
    assert not (job.out / "batches/fit/trials.json").exists()


def test_budget_input_outside(job):
    job.out.mkdir()
    job.budget_plan = job.out / "own.json"
    atomic(job.budget_plan, policy())
    with pytest.raises(ValueError, match="输出目录外"):
        parallel.run(job)


def test_normal_batch_cannot_be_round(job, monkeypatch):
    plain = deepcopy(job)
    plain.batch_id = plain.budget_plan = None
    fake(plain, monkeypatch)
    parallel.run(plain)
    with pytest.raises(ValueError, match="独立批次"):
        parallel.run(job)


def test_round_cannot_be_normal(job, monkeypatch):
    fake(job, monkeypatch)
    parallel.run(job)
    job.batch_id = job.budget_plan = None
    with pytest.raises(ValueError, match="轮次目录"):
        parallel.run(job)
