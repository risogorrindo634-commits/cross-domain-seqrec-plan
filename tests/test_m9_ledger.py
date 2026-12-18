"""03§4.2、07§2.4：整卡预留、失败结算、跨轮谱系、拒绝重领及停机门禁。"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import pytest

from rsi import artifact_check, guard, plan, policy, runner, schema, views
from rsi.dag_ledger import Journal, ancestors, halt_reason, plan_hash, remaining, totals, validate


ROOT = Path(__file__).resolve().parents[1]
JOBS = [(a, seed) for a in ("reference", "candidate") for seed in policy.SEEDS]


def _journal(tmp_path, *, version="v1", name="demo", trials=12, npu=False, hours=1, standing=None, limit=None):
    settings = schema.read(ROOT / "rsi/policy.example.json")
    settings["round_id"] = name
    settings["budget"]["max_trials"] = trials
    if standing is not None:
        settings["budget"].update(standing)
    if limit is not None:
        settings["gates"]["no_progress_trials"] = limit
    if npu:
        settings.update(backend="npu", slots=[0, 1])
        settings["budget"]["max_card_hours"] = hours
        settings["limits"]["memory_bytes"] = 1 << 30
    policy.check(settings)
    report = {"status": "development", "protected": {"version": None}}
    runtime = guard.Runtime(ROOT, tmp_path / "work", tmp_path / "records", report, schema.digest(version), version, None)
    return Journal(runtime, settings)


def _plan(journal, card="C0", parents=(), fingerprint=None):
    q = {"question_id": "Q" + card, "judge_anchors": ["synth/A01", "synth/A02"]}
    data = {"card_id": card, "lineage_id": "synth", "question_id": q["question_id"], "question": q,
            "question_sha256": schema.digest(q), "card_sha256": schema.digest(card), "parents": list(parents),
            "train": [], "evaluation": [], "recipe_sha256": schema.digest({"trial": card}),
            "control_sha256": schema.digest({}), "fingerprint": fingerprint or schema.digest(["fingerprint", card]),
            "manifest": {"seeds": policy.SEEDS, "candidate": {"trial": card}, "reference": {},
                         "policy_sha256": schema.digest(journal.policy)}}
    data["plan_sha256"] = plan_hash(data)
    return journal.freeze(data)


def _green(journal):
    checks = {"case": "测试"}
    journal.log("canary", code="DONE", ok=True, checks=checks, checks_sha256=schema.digest(checks))


def _settle(journal, card, t, *, code="DONE", launched=True, cost=0.0, uncertain=False):
    identity = {k: t[k] for k in ("trial_id", "seed", "arm")}
    identity["card_id"] = card
    if launched:
        journal.log("started", **identity, slot=None)
    if launched and t["max_hours"] > 0 and not uncertain:
        run = "run-" + t["trial_id"]
        identity.update(run_id=run, charges=[dict(stage="train", run_id=run, card_hours=cost,
                                                 record_sha256=schema.digest(run), exit_code=2)])
    return journal.log("settled", **identity, code=code, launched=launched, card_hours=cost, uncertain=uncertain)


def _complete(journal, frozen):
    jobs = journal.reserve(frozen, JOBS)["trials"]
    for t in jobs:
        _settle(journal, frozen["card_id"], t)
    for panel in frozen["question"]["judge_anchors"]:
        data = {"card_id": frozen["card_id"], "question_sha256": frozen["question_sha256"], "panel": panel}
        journal.log("query", **data)
        journal.log("comparison", **data)
    journal.log("receipt", card_id=frozen["card_id"], run_id=frozen["run_id"], code="DONE")


def test_canary_and_exact_reservation_required(tmp_path):
    j = _journal(tmp_path.resolve())
    f = _plan(j)
    with pytest.raises(schema.Blocked):
        j.reserve(f, JOBS)
    _green(j)
    for jobs in ([], JOBS[1:], JOBS + JOBS[:1], JOBS[::-1]):
        with pytest.raises(schema.Blocked):
            j.reserve(f, jobs)
    assert not totals(j.snapshot())["reserved_trials"]


@pytest.mark.parametrize("kwargs", [{"trials": 5}, {"npu": True, "hours": 0.49}, {"npu": True, "hours": 1.49}])
def test_entire_card_must_fit_before_any_launch(tmp_path, kwargs):
    j = _journal(tmp_path.resolve(), **kwargs)
    _green(j)
    with pytest.raises(schema.Blocked) as caught:
        j.reserve(_plan(j), JOBS)
    assert caught.value.code == "BUDGET_EXCEEDED"
    assert not any(r["event"] == "reserved" for r in j.snapshot())


def test_concurrent_claim_is_once_only_and_idempotent_before_reserve(tmp_path):
    base = tmp_path.resolve()
    j = _journal(base)
    _green(j)
    frozen = _plan(j)
    assert _plan(j) == frozen

    def claim(_):
        try:
            return _journal(base).reserve(frozen, JOBS)["event"]
        except schema.Blocked as exc:
            assert exc.run_id == frozen["run_id"]
            return exc.code

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(claim, range(4)))
    assert sorted(results) == ["DUPLICATE"] * 3 + ["reserved"]
    assert views.summary(j.snapshot(), j.policy)["state"] == "reconcile"
    assert totals(_journal(base).snapshot())["reserved_trials"] == 6
    for card in ("C0", "C1"):
        with pytest.raises(schema.Blocked) as caught:
            _plan(j, card, fingerprint=frozen["fingerprint"])
        assert caught.value.code == "DUPLICATE" and caught.value.run_id == frozen["run_id"]


@pytest.mark.parametrize("damage", ["truncated", "replaced", "missing_head", "missing_ledger", "wrong_tail"])
def test_truncation_or_rewrite_is_not_a_new_round(tmp_path, damage):
    j = _journal(tmp_path.resolve())
    _green(j)
    _plan(j)
    original = j.events.read_bytes()
    if damage == "truncated":
        j.events.write_bytes(original[:-2])
    elif damage == "replaced":
        j.events.write_bytes(original.replace(b'"C0"', b'"C1"'))
    elif damage == "missing_head":
        j.head.unlink()
    elif damage == "missing_ledger":
        j.events.unlink()
    else:
        j.events.write_bytes(original.splitlines()[0] + b"\n")
    with pytest.raises(schema.Blocked) as caught:
        j.snapshot()
    assert caught.value.code == "PREMISE_FAILED"


def test_code_may_change_across_rounds_policy_may_not_change_within_round(tmp_path):
    base = tmp_path.resolve()
    j = _journal(base)
    _green(j)
    _complete(j, _plan(j, "a"))
    with pytest.raises(schema.Blocked):
        _journal(base, trials=18).snapshot()
    k = _journal(base, version="v2", name="followup")
    child = _plan(k, "b", ["a"])
    with pytest.raises(schema.Blocked):
        k.reserve(child, JOBS)
    _green(k)
    _complete(k, child)
    rows = k.snapshot()
    assert ancestors(rows, "b") == {"a", "b"}
    assert totals(rows, cards=ancestors(rows, "b"))["launched_trials"] == 12
    assert totals(rows, round_id="followup")["launched_trials"] == 6
    assert totals(rows)["queries"] == 4


def test_multi_parent_ancestor_only_counted_once():
    rows = [{"event": "plan", "card_id": c, "parents": parents} for c, parents in
            [("a", []), ("b", ["a"]), ("c", ["a"]), ("d", ["b", "c"]), ("unused", [])]]
    assert ancestors(rows, "d") == {"a", "b", "c", "d"}
    with pytest.raises(schema.Blocked):
        ancestors(rows, "missing")


def test_replay_checks_dag_even_if_entry_is_rehashed(tmp_path):
    j = _journal(tmp_path.resolve())
    _plan(j)
    with pytest.raises(schema.Blocked):
        _plan(j, "cycle", ["cycle"])
    with pytest.raises(schema.Blocked):
        _plan(j, "unknown", ["none"])
    rows = j.snapshot()
    rows[-1]["manifest"]["seeds"] = [17]
    rows[-1]["sha256"] = schema.digest({k: v for k, v in rows[-1].items() if k != "sha256"})
    with pytest.raises(schema.Blocked):
        validate(rows)


def test_failure_costs_credit_only_unused_reservations(tmp_path):
    j = _journal(tmp_path.resolve(), npu=True, hours=1.5)
    _green(j)
    frozen = _plan(j)
    jobs = j.reserve(frozen, JOBS)["trials"]
    assert totals(j.snapshot())["reserved_hours"] == pytest.approx(1.5)
    codes = ["OOM", "TIMEOUT", "DIVERGED", "INFRA_ERROR", "PREMISE_FAILED", "REPRO_DRIFT"]
    for job, code in zip(jobs, codes, strict=True):
        _settle(j, "C0", job, code=code, cost=0.01)
    assert totals(j.snapshot()) == {"launched_trials": 6, "reserved_trials": 0, "card_hours": 0.06,
                                    "queries": 0, "reserved_hours": 0}
    with pytest.raises(schema.Blocked):
        _settle(j, "C0", jobs[0], launched=False, code="INFRA_ERROR")
    with pytest.raises(schema.Blocked):
        j.ready(j.snapshot())


def test_unlaunched_failure_zero_cost_and_unknown_status_stops(tmp_path):
    j = _journal(tmp_path.resolve())
    _green(j)
    jobs = j.reserve(_plan(j), JOBS)["trials"]
    with pytest.raises(schema.Blocked):
        _settle(j, "C0", jobs[0], launched=False, cost=0.2, code="INFRA_ERROR")
    _settle(j, "C0", jobs[0], launched=False, code="INFRA_ERROR")
    assert totals(j.snapshot())["launched_trials"] == 0
    assert not halt_reason(j.snapshot(), j.policy)
    _settle(j, "C0", jobs[1], launched=False, code="INFRA_ERROR", uncertain=True)
    assert halt_reason(j.snapshot(), j.policy) == "INFRA_ERROR"


def test_seed_substitution_and_early_query_are_blocked(tmp_path):
    j = _journal(tmp_path.resolve())
    _green(j)
    f = _plan(j)
    jobs = j.reserve(f, JOBS)["trials"]
    with pytest.raises(schema.Blocked):
        _settle(j, "C0", dict(jobs[0], seed=123))
    with pytest.raises(schema.Blocked):
        j.log("query", card_id="C0", panel="synth/A01", question_sha256=f["question_sha256"])
    for job in jobs:
        _settle(j, "C0", job)
    assert views.summary(j.snapshot(), j.policy)["state"] == "reconcile"
    with pytest.raises(schema.Blocked):
        j.reserve(_plan(j, "C1"), JOBS)
    with pytest.raises(schema.Blocked):
        j.log("receipt", card_id="C0", run_id=f["run_id"], code="DONE")
    query = dict(card_id="C0", panel="synth/A01", question_sha256=f["question_sha256"])
    with pytest.raises(schema.Blocked):
        j.log("comparison", **query)
    j.log("query", **query)
    with pytest.raises(schema.Blocked):
        j.log("query", **query)


def test_failure_rates_and_divergence_streak(tmp_path):
    settings = _journal(tmp_path.resolve()).policy
    infra = {"event": "settled", "code": "INFRA_ERROR", "launched": True}
    oom = dict(infra, code="OOM")
    assert not halt_reason([oom] * 43 + [infra] * 7, settings)
    assert not halt_reason([oom] * 41 + [infra] * 8, settings)
    assert halt_reason([oom] * 42 + [infra] * 8, settings) == "INFRA_ERROR"
    row = {"event": "receipt", "divergence": True}
    assert not halt_reason([row] * 2 + [dict(row, divergence=False)] + [row] * 2, settings)
    assert halt_reason([row] * 3, settings)
    for code in ("PREMISE_FAILED", "REPRO_DRIFT"):
        assert halt_reason([dict(infra, code=code)], settings) == code


@pytest.mark.parametrize("message,timeout,expected", [
    ("NPU out of memory", False, "OOM"), ("loss=NaN", False, "DIVERGED"), ("", True, "TIMEOUT"),
    ("signature 03§1.1", False, "PREMISE_FAILED"), ("设备连接失败", False, "INFRA_ERROR"),
])
def test_failure_classes(message, timeout, expected):
    assert artifact_check.classify(message, timeout=timeout) == expected


def test_same_seed_must_check_order_and_each_epoch():
    baseline = {"order_fingerprint": "abc", "epochs": [{"val_auc": 0.7, "val_ap": 0.5, "val_loss": 0.6}]}
    runner._same_trial(deepcopy(baseline), baseline, 1e-4)
    for item in ("empty", "order", "metric"):
        other = deepcopy(baseline)
        if item == "empty":
            other["epochs"].clear()
        elif item == "order":
            other["order_fingerprint"] = "changed"
        else:
            other["epochs"][0]["val_auc"] += 0.001
        with pytest.raises(schema.Blocked) as caught:
            runner._same_trial(other, baseline, 1e-4)
        assert caught.value.code == "REPRO_DRIFT"


def test_fingerprint_binds_backend_panel_and_initial_weights(tmp_path):
    runtime = guard.Runtime(ROOT, tmp_path, tmp_path, {}, "abc", "v1", "env")
    settings = schema.read(ROOT / "rsi/policy.example.json")

    def key(backend="cpu", view="1234", init=None):
        return plan.fingerprint(runtime, dict(settings, backend=backend), [{"hash": view}], [], {}, {},
                                init_sha256=init)

    assert len({key(), key(backend="npu"), key(view="123"), key(init="sha")}) == 4


def test_cutoff_does_not_excuse_a_test_split_or_an_unsafe_path():
    allowed = {"panel": "synth/A00", "reads": "labels:churn", "split": "train", "use": "finetune", "cutoff": 15}
    valid = {"data_usage": [allowed], "ledger": {"unsafe_read": []}}
    artifact_check.check_usage(valid)
    for change in ({"unsafe_read": False}, {"ledger": {"unsafe_read": ["x"]}},
                   {"data_usage": [dict(allowed, split="test")]}, {"data_usage": [dict(allowed, reads="private")]},
                   {"data_usage": [{"use": "inherited", "data_usage": [dict(allowed, split="test")]}]}):
        with pytest.raises(schema.Blocked) as caught:
            artifact_check.check_usage({**valid, **change})
        assert caught.value.code == "PREMISE_FAILED"


# ---- 03§4.2@1.2：跨轮常设授权 ----

STANDING = {"budget_id": "B1", "expires_on": "2999-12-31"}


def test_standing_budget_is_shared_across_rounds(tmp_path):
    """按轮计数时第三轮还有额度；同一常设预算合并计数后第三轮被拦下。"""
    base = tmp_path.resolve()
    for name in ("r1", "r2"):
        j = _journal(base, name=name, standing=STANDING)
        _green(j)
        _complete(j, _plan(j, name))
    j = _journal(base, name="r3", standing=STANDING)
    _green(j)
    with pytest.raises(schema.Blocked) as caught:
        j.reserve(_plan(j, "r3"), JOBS)
    assert caught.value.code == "BUDGET_EXCEEDED"
    assert totals(j.snapshot(), budget_id="B1")["launched_trials"] == 12
    # 对照：不带常设预算的新一轮仍按本轮计数
    k = _journal(base, name="r4")
    _green(k)
    k.reserve(_plan(k, "r4"), JOBS)


def test_cli_limit_keeps_history_and_appends_only_a_rejection(tmp_path, monkeypatch, capsys):
    """03§4.2：额度用尽后只登记拒绝，不跑金丝雀、不提议、不另启账本。"""
    import json
    from rsi import cli

    base = tmp_path.resolve()
    for name in ("r1", "r2"):
        journal = _journal(base, name=name, standing=STANDING)
        _green(journal)
        _complete(journal, _plan(journal, name))
    path = base / "approved.json"
    schema.save(path, journal.policy)
    original = journal.events.read_bytes()
    runtime = guard.Runtime(ROOT, base / "work", base / "records",
                            {"status": "development", "protected": {"version": None}},
                            schema.digest("v1"), "v1", None)
    monkeypatch.setattr(guard, "start", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(cli.canary, "run", lambda *args: pytest.fail("额度用尽仍执行金丝雀"))
    args = ["round", "--policy", str(path), "--round-id", "r3"]
    assert cli.main(args) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "BUDGET_EXCEEDED"
    current = journal.events.read_bytes()
    assert current.startswith(original) and len(current[len(original):].splitlines()) == 1
    rows = journal.snapshot()
    last = rows[-1]
    assert last["event"] == "rejected" and not last["launched"] and last["round_id"] == "r3"
    assert totals(rows, budget_id="B1")["launched_trials"] == 12
    assert cli.main(args + ["--ledger-root", str(base / "reset")]) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "POLICY_BLOCKED"
    assert not (base / "reset").exists() and journal.events.read_bytes() == current


def test_standing_budget_cannot_be_raised_between_rounds(tmp_path):
    base = tmp_path.resolve()
    j = _journal(base, name="r1", standing=STANDING)
    _green(j)
    _complete(j, _plan(j, "r1"))
    k = _journal(base, name="r2", trials=18, standing=STANDING)
    original = j.events.read_bytes()
    with pytest.raises(schema.Blocked) as caught:
        _green(k)
    assert caught.value.code == "POLICY_BLOCKED"
    with pytest.raises(schema.Blocked):
        k.log("rejected", code="POLICY_BLOCKED", launched=False)
    assert j.events.read_bytes() == original
    valid = _journal(base, name="r2", standing=STANDING)
    _green(valid)
    assert len(valid.reserve(_plan(valid, "r2"), JOBS)["trials"]) == 6


def test_expired_standing_budget_stops(tmp_path):
    j = _journal(tmp_path.resolve(), standing={"budget_id": "B0", "expires_on": "2000-01-01"})
    _green(j)
    with pytest.raises(schema.Blocked) as caught:
        j.reserve(_plan(j), JOBS)
    assert caught.value.code == "BUDGET_EXCEEDED"


@pytest.mark.parametrize("extra", [{"expires_on": "2999-12-31"}, {"budget_id": "B1", "expires_on": "明年"},
                                   {"budget_id": "B1"}])
def test_standing_budget_needs_id_and_valid_expiry(tmp_path, extra):
    with pytest.raises(schema.Blocked):
        _journal(tmp_path.resolve(), standing=extra)


@pytest.mark.parametrize("date", ["29991231", "2999-W01-2", "2999-02-29", "2999-9-1"])
def test_standing_requires_a_calendar_day_in_canonical_form(tmp_path, date):
    with pytest.raises(schema.Blocked):
        _journal(tmp_path.resolve(), standing={**STANDING, "expires_on": date})


def test_balance_includes_prior_round_and_pending_reservations(tmp_path):
    base = tmp_path.resolve()
    j = _journal(base, name="r1", standing=STANDING)
    _green(j)
    _complete(j, _plan(j, "r1"))
    k = _journal(base, name="r2", standing=STANDING)
    _green(k)
    frozen = _plan(k, "r2")
    assert remaining(k.snapshot(), k.policy)["remaining_trials"] == 6
    jobs = k.reserve(frozen, JOBS)["trials"]
    _settle(k, "r2", jobs[0], code="INFRA_ERROR")
    bal = remaining(k.snapshot(), k.policy)
    assert bal["remaining_trials"] == 0 and bal["budget_id"] == "B1"
    assert bal["used"]["launched_trials"] == 7 and bal["used"]["reserved_trials"] == 5
    assert bal["used"]["queries"] == 2 and not bal["expired"]


def test_expired_budget_can_still_be_audited(tmp_path):
    j = _journal(tmp_path.resolve(), standing={**STANDING, "expires_on": "2000-12-31"})
    _green(j)
    result = views.summary(j.snapshot(), j.policy)
    assert result["budget"] == "expired" and result["allowance"]["expired"]


def test_transactions_cannot_be_assigned_to_another_budget(tmp_path):
    j = _journal(tmp_path.resolve(), standing=STANDING)
    _green(j)
    frozen = _plan(j)
    j.reserve(frozen, JOBS)
    rows = j.snapshot()
    rows[-1]["budget_id"] = "B2"
    rows[-1]["sha256"] = schema.digest({k: v for k, v in rows[-1].items() if k != "sha256"})
    with pytest.raises(schema.Blocked):
        validate(rows)


def test_expiry_between_reservation_and_dispatch_does_not_charge(tmp_path, monkeypatch):
    """跨过有效期后尚未启动的预留须释放，已启动的确认仍可被结算。"""
    from types import SimpleNamespace
    from datetime import datetime, timezone
    from rsi import dag_ledger

    j = _journal(tmp_path.resolve(), standing=STANDING)
    _green(j)
    frozen = _plan(j)
    trial, *pending = j.reserve(frozen, JOBS)["trials"]
    identity = {k: trial[k] for k in ("trial_id", "arm", "seed")}
    j.log("started", card_id=frozen["card_id"], **identity, slot=None)
    monkeypatch.setattr(dag_ledger, "datetime", SimpleNamespace(now=lambda tz: datetime(3000, 1, 1, tzinfo=timezone.utc)))
    with pytest.raises(schema.Blocked, match="到期"):
        j.check_expiry()
    j.log("settled", card_id=frozen["card_id"], **identity, code="DONE", launched=True, card_hours=0.)
    for t in pending:
        _settle(j, frozen["card_id"], t, launched=False, code="BUDGET_EXCEEDED")
    bal = remaining(j.snapshot(), j.policy)
    assert bal["expired"] and bal["used"]["launched_trials"] == 1 and bal["used"]["reserved_trials"] == 0


@pytest.mark.parametrize("bad", ["missing", "wrong_total", "duplicate", "role", "missing_prediction", "exit"])
def test_stage_replay_rejects_rehashed_charge(tmp_path, bad):
    j = _journal(tmp_path.resolve(), npu=True, hours=2)
    _green(j)
    f = _plan(j)
    jobs = j.reserve(f, JOBS)["trials"]
    for job in jobs[:2]:
        _settle(j, "C0", job, code="INFRA_ERROR", cost=0.01)
    rows = j.snapshot()
    latest = rows[-1]
    if bad == "missing":
        latest.pop("charges")
    elif bad == "wrong_total":
        latest["card_hours"] = 0
    elif bad == "duplicate":
        latest["charges"] = rows[-3]["charges"]
        latest["run_id"] = rows[-3]["run_id"]
    elif bad == "role":
        latest["charges"][0]["stage"] = "synth/A01"
    elif bad == "missing_prediction":
        latest["charges"][0]["exit_code"] = 0
        latest["code"] = "DONE"
    else:
        latest["charges"][0]["exit_code"] = False
    latest["sha256"] = schema.digest({k: v for k, v in latest.items() if k != "sha256"})
    with pytest.raises(schema.Blocked):
        validate(rows)


def test_must_reserve_declared_anchors(tmp_path):
    j = _journal(tmp_path.resolve(), npu=True, hours=2)
    _green(j)
    original = _plan(j)
    different = {k: deepcopy(original[k]) for k in (
        "question", "control_sha256", "recipe_sha256", "parents", "train", "evaluation", "lineage_id",
        "manifest", "card_sha256")}
    different.update(card_id="changed", question_id="other", fingerprint=schema.digest("alternate"))
    different["question"].update(question_id="other", judge_anchors=["synth/A01"])
    different["question_sha256"] = schema.digest(different["question"])
    different["plan_sha256"] = plan_hash(different)
    frozen = j.freeze(different)
    with pytest.raises(schema.Blocked, match="推理期"):
        j.reserve(frozen, JOBS)
