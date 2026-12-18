"""03§4：两台合成主机共用一个预算，真实派发、撤销、结算和回放，不接触实际设备。"""

from copy import copy
from types import SimpleNamespace
import time

import pytest

from launcher import campaign as c, dispatch as d
from rsi import schema
from test_independent_service import case
from test_m9_campaign import worker


@pytest.fixture
def pool(worker, monkeypatch):
    from test_m9_mandate import register, example
    worker.pin = register(worker.key.with_name("control"), example())
    worker.permit["authorization_sha256"] = schema.digest(example())
    monkeypatch.setattr("launcher.intake._trusted", lambda p: p.read_bytes())
    worker.workers = [dict(host="a", slot="cpu"), dict(host="a", slot=0), dict(host="b", slot=0)]
    worker.budget.update(cards=1, rounds=1)
    nodes = []
    for w in worker.workers:
        node = copy(worker)
        node.worker = w
        node.backend = "cpu" if w["slot"] == "cpu" else "npu"
        node.lease_end = time.time()+600
        nodes.append(node)
    return nodes


def test_pool_and_dependencies(pool):
    cpu, a, b = pool
    with c.ledger(cpu, single=True) as (book, commit):
        commit()
        order = []
        for i in range(70):
            for node in pool:
                node.ticket = d._ready(node)
            d._tick(cpu, book, commit)
            if book["stop"]:
                break
            grants = [(n, d._message(n, "grant-"+n.ticket)) for n in pool]
            assert sum(bool(g) for n, g in grants if n.backend == "npu") <= 1
            for n, g in grants:
                if g:
                    job = g["reservation"]["job"]
                    assert n.backend == job["backend"]
                    if job["model"]:
                        assert job["model"] in book["done"]
                    d._execute(n, n.ticket, g)
                    order.append((job["backend"], job["role"]))
        assert order.index(("cpu", "predict")) < max(i for i, j in enumerate(order) if j == ("npu", "train"))
        assert len(order) == 48 and book["stop"] == "round_limit"
        assert book["queries"] == 6 and book["trials"] == 30
    with c.ledger(cpu) as recovered:
        assert recovered == book


def _grant(pool):
    cpu, a, b = pool
    with c.ledger(cpu, single=True) as (book, commit):
        book["graph"]["jobs"] = [dict(j, backend="npu") for j in book["graph"]["jobs"]]
        ticket = d._ready(a)
        d._tick(cpu, book, commit)
        return ticket, d._message(a, "grant-"+ticket)


@pytest.mark.parametrize("reason", ["busy", "lost", "started"])
def test_refuse_and_reassign(pool, monkeypatch, reason):
    cpu, a, b = pool
    ticket, grant = _grant(pool)
    with pytest.raises(schema.Blocked):
        d._execute(b, ticket, grant)
    if reason == "busy":
        monkeypatch.setattr(c, "idle", lambda node: node is not a)
        d._execute(a, ticket, grant)
    if reason == "started":
        assert d._decide(a, grant["reservation"], "start")
    now = time.time()
    monkeypatch.setattr(d.time, "time", lambda: now + (500 if reason == "started" else 61))
    with c.ledger(cpu, single=True) as (book, commit):
        other = d._ready(b)
        d._tick(cpu, book, commit)
        assert book["trials"] == 1 and len(book["pending"]) == 1
        if reason == "started":
            assert book["stop"] == "unsettled" and not d._message(b, "grant-"+other)
            return
        assert book["declined"] == [ticket] and not book["stop"]
        assert d._message(b, "grant-"+other)["reservation"]["job"] == grant["reservation"]["job"]
        d._execute(a, ticket, grant)
        assert not a.logs


def test_tampering_and_wrong_scheduler(pool):
    cpu, a, b = pool
    with pytest.raises(schema.Blocked):
        d.run(b, SimpleNamespace(schedule=True))
    with c.ledger(cpu, single=True) as (book, commit):
        commit()
        d._ready(cpu)
        path = cpu.paths["state"] / ("ready-"+schema.digest(cpu.worker)+".json")
        obj = schema.read(path)
        obj["body"]["until"] += 60
        schema.save(path, obj, replace=True)
        with pytest.raises(schema.Blocked):
            d._tick(cpu, book, commit)


@pytest.mark.parametrize("effect,first", [(-.01, "n_layers"), (.01, "residual")])
def test_feedback_uses_architecture_and_only_one_factor(worker, effect, first):
    from model.config import parse_recipe
    from rsi import continuous
    history = []
    seen = set()
    for index in range(20):
        proposal = continuous.propose(worker.paths["code"], history)
        pair = proposal["pair"]
        key = schema.digest(pair)
        assert key not in seen
        seen.add(key)
        if index == 1:
            assert proposal["change"][1] == first
        for arm, recipe in pair.items():
            parse_recipe(recipe, path=None)
            if history:
                before = history[-1]["proposal"]["pair"][arm]
                assert sum(before[s].get(k) != recipe[s].get(k)
                           for s in ("model", "train") for k in set(before[s]) | set(recipe[s])) == 1
        history.append(dict(graph=str(index), proposal=proposal, floor=index/1000,
                            feedback="a"*64, moe_floor=effect, own_hours=.1))


def test_service_loops_one_budget(pool, monkeypatch):
    """工作进程与调度进程并行模拟，检查卡忙时不阻塞 CPU 或另一台机器。"""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    cpu, a, b = pool
    stop = Event()
    monkeypatch.setattr(c, "idle", lambda node: node is b)
    monkeypatch.setattr(d.time, "sleep", lambda seconds: stop.wait(.005))
    original = c.service._alive

    def alive(ctx):
        assert not stop.is_set()
        return original(ctx)

    monkeypatch.setattr(c.service, "_alive", alive)

    def serve(ctx, schedule=False):
        return d.run(ctx, SimpleNamespace(schedule=schedule, preflight=False))

    with ThreadPoolExecutor(max_workers=4) as threads:
        actors = [threads.submit(serve, node) for node in pool]
        try:
            result = threads.submit(serve, cpu, True).result(timeout=45)
            assert result["reason"] == "round_limit" and result["trials"] == 30
            assert all(f.result(timeout=5) == result for f in actors)
        finally:
            stop.set()


def test_short_lease_and_cpu_independence(pool, monkeypatch):
    cpu, a, _ = pool

    def check(ctx):
        assert ctx is a
        return True

    monkeypatch.setattr(c, "idle", check)
    a.lease_end = time.time()+10
    assert d._available(cpu) and not d._available(a)


def test_replayed_start_and_duplicate_coordinator(pool):
    cpu, a, _ = pool
    ticket, grant = _grant(pool)
    r = grant["reservation"]
    assert d._decide(a, r, "start")
    assert not d._decide(a, r, "cancel")
    d._execute(a, ticket, grant)
    assert not a.logs
    with c.ledger(cpu, single=True):
        with pytest.raises(BlockingIOError), c.ledger(cpu, single=True):
            pass


def test_disable_after_grant(pool):
    from launcher.core import LaunchError
    cpu, a, _ = pool
    ticket, grant = _grant(pool)
    cpu.pin.with_name("2").touch()
    with pytest.raises(LaunchError):
        d._execute(a, ticket, grant)
    with c.ledger(cpu, single=True) as (book, commit):
        with pytest.raises(LaunchError):
            d._tick(cpu, book, commit)
    assert not a.logs


@pytest.mark.parametrize("body", ['{"order":"listed","backoff":0}', '{"order":"listed","backoff":true}',
                                  '{"order":"shell","backoff":2}', '{"order":"listed","backoff":3,"cards":8}'])
def test_queue_limit(tmp_path, monkeypatch, body):
    monkeypatch.setattr(d, "__file__", str(tmp_path/"dispatch.py"))
    path = tmp_path/"queue.json"
    path.write_text('{"order":"reverse","backoff":5}')
    assert d._queue()["order"] == "reverse"
    path.write_text(body)
    with pytest.raises(schema.Blocked):
        d._queue()
