"""M9 §7.2：关闭无进展分支不能抹除费用，也不能连带阻断其他谱系。"""

import pytest

from rsi import dag_ledger as dag, policy, progress, propose, schema, views
from test_m9_ledger import JOBS, ROOT, _green, _journal, _plan, _settle


def _configured(root, limit, *, name="demo"):
    j = _journal(root.resolve(), trials=120, name=name, limit=limit)
    _green(j)
    return j


def _record(j, card, parents=(), *, verdicts=("未通过", "证据不足"), confirmed=True, launched=6):
    plan = _plan(j, card, parents)
    jobs = j.reserve(plan, JOBS)["trials"]
    failed = verdicts is None
    for i, t in enumerate(jobs):
        _settle(j, card, t, launched=i < launched, code="OOM" if failed else "DONE")
    if not failed:
        for anchor, verdict in zip(plan["question"]["judge_anchors"], verdicts, strict=True):
            item = dict(card_id=card, panel=anchor, question_sha256=plan["question_sha256"])
            j.log("query", **item)
            j.log("comparison", signed=confirmed, comparison_sha256=schema.digest([card, anchor]), **item,
                  judgement=dict(verdict=verdict, direction="证据不足", mean_d_auc=0, mean_d_ap=0))
    j.log("receipt", card_id=card, run_id=plan["run_id"], factor="n_bins",
          feedback=list(verdicts or ()), code="OOM" if failed else "DONE")
    return plan


@pytest.mark.parametrize("value", [True, 0, 1.0, -1, None, "45"])
def test_policy_limit_is_a_positive_integer(value):
    config = schema.read(ROOT / "rsi/policy.example.json")
    assert config["gates"]["no_progress_trials"] == 45
    config["gates"]["no_progress_trials"] = value
    with pytest.raises(schema.Blocked):
        policy.check(config)


def test_legacy_cpu_only():
    config = schema.read(ROOT / "rsi/policy.example.json")
    del config["gates"]["no_progress_trials"]
    policy.check(config)
    assert progress.summary([], config) == {}
    with pytest.raises(schema.Blocked):
        policy.check(dict(config, mode="autonomous"))


def test_no_early_stop_no_global_halt(tmp_path):
    j = _configured(tmp_path, 6)
    _record(j, "base")
    assert progress.summary(j.snapshot(), j.policy) == {"base": dict(closed=False, trials=6)}
    _record(j, "child", ["base"], verdicts=("通过", "证据不足"))
    before = j.snapshot()
    with pytest.raises(schema.Blocked) as exc:
        _plan(j, "again", ["child"])
    assert exc.value.code == "BUDGET_EXCEEDED" and before == j.snapshot()
    view = views.summary(before, j.policy)
    assert view["state"] == "idle" and view["halt_reason"] is None
    assert view["progress"]["child"] == dict(closed=True, trials=12)
    _record(j, "sibling", ["base"])
    assert dag.totals(j.snapshot())["launched_trials"] == 18
    assert dag.totals(j.snapshot())["queries"] == 6


def test_merge_counts_shared_ancestor_once_and_blocks_combined_cost(tmp_path):
    j = _configured(tmp_path, 18)
    _record(j, "A")
    _record(j, "B", ["A"])
    _record(j, "C", ["A"])
    _record(j, "D", ["B", "C"])
    _record(j, "E", ["B"])
    assert progress.summary(j.snapshot(), j.policy)["D"] == dict(closed=True, trials=24)
    # C 与 E 单独都未越线，合计的共同祖先 A 只算一次，四张卡共 24 次。
    with pytest.raises(schema.Blocked):
        _plan(j, "F", ["C", "E"])


@pytest.mark.parametrize("verdicts,confirmed,count", [
    (("通过", "通过"), True, 0), (("通过", "通过"), False, 12),
    (("通过", "未通过"), True, 12), (("证据不足", "通过"), True, 12)])
def test_only_complete_signed_result_resets_its_branch(tmp_path, verdicts, confirmed, count):
    j = _configured(tmp_path, 24)
    _record(j, "A")
    _record(j, "B", ["A"], verdicts=verdicts, confirmed=confirmed)
    _record(j, "C", ["A"])
    _record(j, "D", ["B", "C"])
    s = progress.summary(j.snapshot(), j.policy)
    assert s["B"]["trials"] == count and s["C"]["trials"] == 12
    assert s["D"]["trials"] == (18 if count == 0 else 24)
    assert dag.totals(j.snapshot(), cards=dag.ancestors(j.snapshot(), "D"))["launched_trials"] == 24


def test_across_rounds_failed_attempts_and_exact_boundary(tmp_path):
    j = _configured(tmp_path, 45)
    parents = []
    for i in range(7):
        name = f"P{i}"
        _record(j, name, parents)
        parents = [name]
    k = _configured(tmp_path, 45, name="other")
    _record(k, "failed", parents, verdicts=None, launched=3)
    _record(k, "blocked", parents, verdicts=None, launched=4)
    s = progress.summary(k.snapshot(), k.policy)
    assert s["failed"] == dict(trials=45, closed=False)
    assert s["blocked"] == dict(trials=46, closed=True)
    assert dag.spent(k.snapshot(), k.policy)["launched_trials"] == 7
    assert dag.totals(k.snapshot())["launched_trials"] == 49


def test_forged_success_does_not_reset_trials(tmp_path):
    j = _configured(tmp_path, 5)
    _record(j, "C0")
    rows = j.snapshot()
    row = rows[-1]
    row["feedback"] = ["通过", "通过"]
    row["sha256"] = schema.digest({k: v for k, v in row.items() if k != "sha256"})
    with pytest.raises(schema.Blocked):
        dag.validate(rows)
    assert progress.summary(rows, j.policy)["C0"]["closed"]


def test_automatic_proposal_skips_closed_branch_but_keeps_history(tmp_path):
    j = _configured(tmp_path, 6)
    assert progress.select_parent(j.snapshot(), j.policy) is None
    _record(j, "base")
    _record(j, "closed", ["base"])
    with pytest.raises(schema.Blocked) as exc:
        progress.select_parent(j.snapshot(), j.policy)
    assert exc.value.code == "BUDGET_EXCEEDED"
    _record(j, "open", verdicts=("通过", "通过"))
    _record(j, "other", ["base"])
    rows = j.snapshot()
    parent = progress.select_parent(rows, j.policy)
    assert parent["card_id"] == "open"
    history = [r for r in rows if r["event"] == "receipt"]
    control = propose.baseline(schema.read(ROOT / "recipes/smoke.json"))
    card, _ = propose.propose(j.policy, control, history, parent=parent)
    assert card["parent_card_ids"] == ["open"] and card["factor"] != "n_bins"
    with pytest.raises(schema.Blocked):
        propose.propose(j.policy, control, history, parent={"card_id": "absent"})


def test_recheck_under_reservation_lock(tmp_path, monkeypatch):
    j = _configured(tmp_path, 6)
    _record(j, "A")
    _record(j, "B", ["A"])
    # 隔离检查第二道防线。模拟旧策略留下的未领计划，不改历史事件的签名。
    with monkeypatch.context() as m:
        m.setattr(progress, "require_open", lambda *a: None)
        plan = _plan(j, "C", ["B"])
    with pytest.raises(schema.Blocked) as exc:
        j.reserve(plan, JOBS)
    assert exc.value.code == "BUDGET_EXCEEDED"
    assert not dag.outstanding(j.snapshot())
