"""03§4.2：复用独立服务的合成沙箱替身，实际登记、选树、逐期证据与联合记账。"""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
import os
from types import SimpleNamespace

import pytest

from launcher import campaign as c, core, round_jobs
from rsi import continuous, schema
from test_independent_service import case, prepared_service, set_control


@pytest.fixture
def worker(case, monkeypatch):
    # 首轮夹具已投递单轮请求。连续审批必须指向另一套空目录。
    for name in ("inbox", "work", "state"):
        case.paths[name] = case.paths[name].with_name("continuous-" + name)
        case.paths[name].mkdir()
    case.worker = dict(host="host", slot=0)
    case.budget = dict(budget_id="continuous-state", rounds=2, trials=36, cards=16, card_hours=160,
                       prior_trials=0, prior_card_hours=0, prior_queries=0)
    monkeypatch.setattr(c, "prepare", lambda *args: case)
    monkeypatch.setattr(c, "idle", lambda ctx: True)
    monkeypatch.setattr(c.time, "sleep", lambda seconds: None)
    return case


def test_two_rounds_and_replay(worker):
    args = SimpleNamespace(preflight=True)
    assert not c.run({}, args)["training_authorized"] and not worker.logs
    args.preflight = False
    result = c.run({}, args)
    assert result == dict(state="stopped", reason="round_limit", trials=36, rounds=2,
                          card_hours=pytest.approx(.36), pending=0, queries=12, promoted=False)
    assert c.run({}, args) == result
    assert len(worker.logs) == 66 and len(worker.queries) == 12
    with c.ledger(worker) as book:
        a, b = book["history"]
        assert b["lineage_trials"] == 12 and b["proposal"]["parent"] == a["graph"]
        assert b["proposal"]["feedback"] == a["feedback"]
        assert b["proposal"]["change"] == ["model", "d_model", 96]
        assert len(book["done"]) == 66
        assert {k for k, v in book["done"].items() if not v["cost"]} == {
            j["fingerprint"] for j in book["base"]["jobs"] if j["backend"] == "cpu"}


def test_atomic_capacity_and_missing_ledger(worker):
    def take(slot):
        ctx = copy(worker)
        ctx.worker = dict(worker.worker, slot=slot)
        with c.ledger(ctx) as book:
            return c.claim(ctx, book)
    with ThreadPoolExecutor(16) as pool:
        claims = list(pool.map(take, range(16)))
    assert len({r["job"]["fingerprint"] for r in claims}) == 16
    assert take(0) is None
    with c.ledger(worker) as book:
        assert len(book["pending"]) == book["trials"] == 16
    path = worker.paths["state"] / "campaign.json"
    obj = schema.read(path)
    obj["body"]["trials"] = 0
    schema.save(path, obj, replace=True)
    with pytest.raises(schema.Blocked):
        take(0)
    path.unlink()
    with pytest.raises(schema.Blocked):
        take(0)


@pytest.mark.parametrize("reason", ["trials", "hours", "expiry", "crash", "failed", "budget_change"])
def test_stop(worker, reason):
    if reason == "trials":
        worker.budget["prior_trials"] = 7
    if reason == "hours":
        worker.budget["prior_card_hours"] = 159.99999
    if reason == "expiry":
        worker.record["expires"] = 1
        with pytest.raises(schema.Blocked):
            with c.ledger(worker) as book:
                c.claim(worker, book)
        assert not worker.logs
        return
    if reason in ("trials", "hours"):
        assert c.run({}, SimpleNamespace(preflight=False))["reason"] == "budget"
        assert not worker.logs
        return
    with c.ledger(worker) as book:
        r = c.claim(worker, book)
        if reason == "crash":
            r["deadline"] = 1
        if reason == "failed":
            c.settle(worker, book, r, dict(exit_code=124, card_hours=0))
    if reason == "budget_change":
        worker.budget["trials"] += 1
        with pytest.raises(schema.Blocked), c.ledger(worker):
            pass
        return
    with c.ledger(worker) as book:
        assert c.claim(worker, book) is None and book["trials"] == 1
        assert book["stop"] == ("unsettled" if reason == "crash" else "failed")


def test_feedback_stop():
    rows = [dict(floor=.2)]
    assert not continuous.stop(rows, 20)
    assert continuous.stop(rows*6, 20) == "plateau"
    assert continuous.stop([dict(floor=.201)], 20) == "development_target"
    assert continuous.stop(rows, 1) == "round_limit"


def test_approval_and_busy_device(prepared_service, monkeypatch):
    raw, args, paths, graph = prepared_service
    args.slot = 0
    approval = {k: raw.pop(k) for k in ("signature", "key_sha256", "planner_sha256", "paths")}
    lease = args.key.with_name("lease")
    node = dict(host=os.uname().nodename, slot=raw["site"].pop("slot"), lease=str(lease),
                acceptance=approval["paths"].pop("acceptance"), acceptance_sha256=raw.pop("acceptance_sha256"))
    raw.pop("schema_version")
    budget = dict(budget_id="state", rounds=20, trials=144, cards=16, card_hours=160,
                  prior_trials=0, prior_card_hours=0, prior_queries=0)
    approval.update(schema_version="m9-campaign-v1", template=raw, budget=budget, workers=[node])
    # 授权状态绑定连续审批原件，单轮审批的状态文件不能借用（03§4.2@1.2）。
    with pytest.raises(core.LaunchError, match="不是本次审批"):
        c.prepare(approval, args)
    set_control(args.control, schema.digest(approval))
    ctx = c.prepare(approval, args)
    assert ctx.tune == graph
    for k, v in (("rounds", 21), ("cards", 17), ("trials", 0), ("card_hours", 161), ("budget_id", "other")):
        with pytest.raises(schema.Blocked):
            c.prepare(dict(approval, budget=dict(budget, **{k: v})), args)
    with pytest.raises(schema.Blocked):
        c.prepare(dict(approval, workers=[node, node]), args)
    args.slot = 7
    with pytest.raises(schema.Blocked):
        c.prepare(approval, args)
    schema.save(lease, dict(host=node["host"], slot=0, exclusive=True, expires=raw["expires"],
                            authorization_sha256=schema.digest(approval)))
    monkeypatch.setattr(c.os, "geteuid", lambda: lease.stat().st_uid+1)
    output = ["Process id: 1", "No process in device.", "Aicore Usage Rate(%) : 10",
              "No process in device.", "Aicore Usage Rate(%) : 0"]
    monkeypatch.setattr(c.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=output.pop(0)))
    assert not c.idle(ctx) and not c.idle(ctx) and c.idle(ctx)
    assert not any(paths["state"].iterdir())


def test_reservations_limit_and_failure(worker):
    book = c._new(worker)
    book["phase"] = "study"
    book["graph"]["jobs"] = [dict(job, backend="npu") for job in book["graph"]["jobs"]]
    book["hours"] = 160 - 122/3600
    first = c.claim(worker, book)
    other = copy(worker)
    other.worker = dict(worker.worker, slot=1)
    assert first["seconds"] == 120 and c.claim(other, book) is None
    c.settle(worker, book, first, dict(exit_code=1, card_hours=.01))
    assert book["stop"] == "failed" and book["hours"] == pytest.approx(160-122/3600+.01)
    assert c.claim(other, book) is None
    with pytest.raises(schema.Blocked):
        c.settle(worker, book, first, dict(exit_code=1, card_hours=.01))


def test_rollback_or_broken_chain(worker):
    path = worker.paths["state"] / "campaign.json"
    with c.ledger(worker):
        pass
    previous = path.read_bytes()
    with c.ledger(worker) as book:
        c.claim(worker, book)
    current = path.read_bytes()
    path.write_bytes(previous)
    with pytest.raises(schema.Blocked), c.ledger(worker):
        pass
    path.write_bytes(current)
    chain = path.with_name("campaign.lock")
    chain.write_bytes(chain.read_bytes().splitlines(keepends=True)[1])
    with pytest.raises(schema.Blocked), c.ledger(worker):
        pass


def test_twenty_unique_proposals(worker):
    history = []
    for i in range(20):
        proposal = continuous.propose(worker.paths["code"], history)
        pair = proposal["pair"]
        assert pair["joint_E"]["model"]["moe"] and not pair["joint_J"]["model"].get("moe")
        assert pair["joint_E"]["train"] == pair["joint_J"]["train"]
        assert schema.digest(pair) not in {schema.digest(row["proposal"]["pair"]) for row in history}
        if i:
            assert proposal["parent"] == str(i-1)
        history.append(dict(graph=str(i), proposal=proposal, floor=i/1000, feedback="f"*64))
    assert continuous.stop(history, 20) == "round_limit"
