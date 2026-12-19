"""00§4、§5.3、03§4.2：在合成设备上核对逐批签批、登记、派发、结算和拒绝。"""
from copy import deepcopy
from pathlib import Path
import time

import pytest

from launcher import campaign, core, device_pool, dispatch, intake, mandate, round_service
from rsi import pwm_pilot, schema
from test_independent_service import case
from test_m9_campaign import worker
from test_m9_pool_scheduler import pool
from test_m9_pwm_training import bridge_round, export, nodes, _wave
from tools.mandate import apply


def _record(closing=None, *, tag="v1", initial=False, bridge=False, grouping=False, windows=False):
    raw = [dict(host="a", slot="cpu")]
    raw.extend(dict(host=h, slot=i) for h in ("a", "b") for i in range(8))
    root = Path(__file__).resolve().parents[1]
    if initial:
        pair = pwm_pilot.recipes(root/"recipes", initial=True)
        plan = dict(pwm_pilot.outline(pair, initial=True), pair=pair)
    elif bridge:
        plan = pwm_pilot.bridge_proposal(root)
    elif windows:
        plan = pwm_pilot.window_proposal(root/"recipes")
    elif grouping:
        plan = pwm_pilot.grouping_proposal(root/"recipes")
    else:
        plan = pwm_pilot.proposal(root)
    b = device_pool.accounting("joint", closing, raw)
    b.update(commit="1"*40, spec_sha256="0"*64, goal_sha256=schema.digest(plan["goal"]), classes_sha256=schema.digest(plan["classes"]),
             family_sha256=device_pool.plan_family(plan), workload_sha256=device_pool.workload(plan))
    t = dict(expires=None, catalog_sha256="a"*64, training_only=pwm_pilot.ROUTE, truth_sha256={},
             env_id="b"*64, protected_sha256="c"*64, memory_bytes=2**36, site=dict(seconds=120),
             max_card_hours=device_pool.job_hours(plan, 120), version=tag)
    paths = dict(state=str(Path.cwd()/tag/"joint"))
    for w in raw:
        prefix = Path.cwd()/tag/w["host"]/str(w["slot"])
        w.update(acceptance=str(prefix/"qa"), lease=None if w["slot"] == "cpu" else str(prefix/"lease"),
                 acceptance_sha256=campaign.station_hash(t, w))
    return dict(schema_version="m9-campaign-v2", workers=raw, budget=b, template=t, paths=paths)


def _prior(record, event):
    return dict(authorization=schema.digest(record), generation=schema.digest(event), snapshot="d"*64,
                closed=True, pending=0, totals=dict(rounds=60, trials=1600, card_hours=413.5, queries=0))


def test_authorized_family_includes_new_candidate_but_not_training_change():
    plan = pwm_pilot.proposal(Path(__file__).resolve().parents[1])
    family = device_pool.plan_family(plan)
    updated = deepcopy(plan)
    updated["pair"][pwm_pilot.GRID_PARENT]["model"]["pwm"] = "block"
    updated["goal"]["primary"] = pwm_pilot.GRID_PARENT
    assert family == device_pool.plan_family(updated)
    assert schema.digest(plan) != schema.digest(updated)
    for key, value in (("seeds", [1, 2, 3]), ("task", "other"), ("labels", "test")):
        other = deepcopy(plan)
        other["goal"][key] = value
        assert family != device_pool.plan_family(other)
    other = deepcopy(plan)
    other["pair"]["joint_E"]["model"]["d_model"] = 42
    assert family != device_pool.plan_family(other)
    for key in ("pwm", "input_layer"):
        other = deepcopy(plan)
        other["pair"][pwm_pilot.GRID_PARENT]["model"][key] = "invalid"
        with pytest.raises(core.LaunchError):
            device_pool.plan_family(other)


@pytest.mark.parametrize("change", [
    lambda r: r["workers"][1].update(host="new"),
    lambda r: r["workers"][2].update(slot=15),
    lambda r: r["workers"][0].update(host="new"),
    lambda r: r["budget"].update(family_sha256="f"*64),
    lambda r: r["template"].update(env_id="different"),
    lambda r: r["template"].update(protected_sha256="1"*64),
    lambda r: r["template"].update(catalog_sha256="f"*64),
    lambda r: r["template"].update(memory_bytes=1),
    lambda r: r["template"]["site"].update(seconds=121),
    lambda r: r["budget"].update(prior_trials=10),
    lambda r: r["budget"].update(prior_card_hours=0),
    lambda r: r["budget"].update(closing_sha256="f"*64),
])
def test_advance_protects_roster_scope_and_history(tmp_path, change):
    directory = tmp_path.resolve()/"joint"
    directory.mkdir()
    record = _record(initial=True)
    old = apply(directory, record)
    closing = _prior(record, old)
    amended = _record(closing, tag="v2")
    change(amended)
    with pytest.raises(core.LaunchError):
        apply(directory, amended, closing=closing)
    assert schema.read(directory/"active") == old and not (directory/"2").exists()


@pytest.mark.parametrize("change", [
    lambda r: r["budget"].update(policy="unknown"),
    lambda r: r["budget"].pop("policy"),
    lambda r: r["budget"].update(cards=17),
    lambda r: r["budget"].update(prior_trials=False),
    lambda r: r["budget"].update(prior_card_hours=float("inf")),
    lambda r: r["budget"].update(prior_queries=-1),
    lambda r: r["budget"].update(trials=10000),
    lambda r: r["budget"].update(rounds=None),
    lambda r: r["budget"].update(workload_sha256="7"*64),
    lambda r: r["budget"].update(goal_sha256="4"*64),
    lambda r: r["budget"].update(classes_sha256="5"*64),
    lambda r: r["budget"].update(family_sha256="6"*64),
    lambda r: r["template"].update(expires=4102444800),
    lambda r: r["template"].update(max_card_hours=999),
    lambda r: r["template"].update(truth_sha256={"J1": "a"*64}),
    lambda r: r["template"].update(training_only="test"),
    lambda r: r["template"]["site"].update(seconds=7201),
    lambda r: r["workers"][2].update(slot=0),
    lambda r: r["workers"][2].update(slot=True),
    lambda r: r["workers"][3].update(slot="cpu", lease=None),
    lambda r: r["template"].pop("training_only"),
    lambda r: r["workers"][1].update(lease=r["workers"][2]["lease"]),
    lambda r: r.update(workers=r["workers"][:1]),
    lambda r: r.update(schema_version="m9-campaign-v1"),
])
def test_invalid_grant_fails_before_claim(change):
    record = _record()
    campaign.limits(record)
    change(record)
    with pytest.raises((core.LaunchError, schema.Blocked)):
        campaign.limits(record)


def test_unlimited_ledger_does_not_upgrade_old_grant_or_consume_old_proof(tmp_path, monkeypatch):
    from test_m9_mandate import example
    monkeypatch.setattr(intake, "_trusted", lambda p: p.read_bytes())
    path = tmp_path.resolve()/"joint"
    path.mkdir()
    record = _record(initial=True)
    event = apply(path, record)
    closing = _prior(record, event)
    new = _record(closing, tag="v2")
    # 部署端已核实的新批次可以绑定不同的具体配方摘要。工作端仍须复算该批完整清单。
    new["budget"]["classes_sha256"] = "e"*64
    assert mandate.binding(record) == mandate.binding(new)
    with pytest.raises(schema.Blocked):
        campaign.limits(new)
    with pytest.raises(core.LaunchError):
        apply(path, new, closing=dict(closing, pending=1))
    with pytest.raises(core.LaunchError):
        apply(path, new)
    new = _record(closing, tag="v2")
    campaign.limits(new)
    assert apply(path, new, closing=closing)["prior"] == closing["totals"]
    assert mandate.current(path/"active", schema.digest(new), new)
    with pytest.raises(core.LaunchError):
        mandate.current(path/"active", schema.digest(record), record)
    legacy = example()
    legacy["budget"]["budget_id"] = "joint"
    with pytest.raises(core.LaunchError):
        apply(path, legacy, closing=_prior(new, schema.read(path/"active")))
    legacy["template"]["expires"] = None
    assert not intake._valid_time(legacy)
    fresh = tmp_path.resolve()/"other"/"joint"
    fresh.mkdir(parents=True)
    with pytest.raises(core.LaunchError):
        apply(fresh, new)


def _bind_devices(nodes, record, root):
    for node in nodes:
        node.budget = record["budget"]
        node.pin = root/"active"
        node.permit["authorization_sha256"] = schema.digest(record)
        node.device_scope = True
        node.record = dict(node.record, expires=None)
        node.lease_end = time.time()+600


def test_previous_rounds_and_card_hours_do_not_block_new_graph(bridge_round, nodes, tmp_path):
    cpu = nodes[0]
    root = tmp_path.resolve()/"pool"/"joint"
    root.mkdir(parents=True)
    old = _record(initial=True)
    prior = _prior(old, apply(root, old))
    record = _record(prior, tag="v2")
    control = apply(root, record, closing=prior)
    _bind_devices(nodes, record, root)
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        assert len(_wave(nodes, book, commit)) == 16
        assert len(book["pending"]) == 16 and book["trials"] == 1616
        assert all(0 < r["reserve"] <= 121/3600 for r in book["pending"].values())
        with pytest.raises(schema.Blocked):
            dispatch._closing(cpu, book, control)
        assert len(_wave(nodes, book, commit)) == 11
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "space_exhausted" and len(book["done"]) == 27
        assert book["hours"] == pytest.approx(413.77) and book["trials"] == 1627
        assert book["queries"] == 0 and not book["pending"]
        assert campaign.claim(cpu, book) is None
        closing = dispatch._closing(cpu, book, control)
        assert closing["totals"]["rounds"] == 61
        for attempt in (dict(stop="failed"), dict(done={}), dict(evaluating=True), dict(queries=1),
                        dict(hours=0), dict(trials=27)):
            with pytest.raises(schema.Blocked):
                dispatch._closing(cpu, dict(book, **attempt), control)
    assert dispatch._close(cpu)["state"] == "closed"
    with campaign.ledger(cpu) as restored:
        assert restored == book
    packet = schema.read(cpu.paths["inbox"]/"round-1.json")["packet"]
    assert not packet["registrable"] and not packet["promoted"] and len(packet["rows"]) == 27
    assert packet["queries"] == packet["predictions"] == 0


@pytest.fixture
def grouping_round(monkeypatch):
    """04 §4：只在历史回归用例恢复上一版提案。"""
    monkeypatch.setattr(pwm_pilot, "proposal", lambda code: pwm_pilot.grouping_proposal(code/"recipes"))


@pytest.mark.parametrize("online", [12, 16])
def test_grouping_follows_bridge_with_its_own_evidence(grouping_round, nodes, tmp_path, online):
    """合成回执走真实派发、结算和回看。旧图只可结转，改名、夹入旧回执与重复登记都失败。"""
    from doc.pwm.bridge_review import review

    root = tmp_path.resolve()/"pool"/"joint"
    root.mkdir(parents=True)
    old = _record(bridge=True)
    event = apply(root, old)
    with pytest.raises(schema.Blocked):
        campaign.limits(old)
    prior = _prior(old, event)
    record = _record(prior, tag="grouping")
    assert old["budget"]["family_sha256"] == record["budget"]["family_sha256"]
    assert old["budget"]["workload_sha256"] != record["budget"]["workload_sha256"]
    campaign.limits(record)
    control = apply(root, record, closing=prior)
    cpu = nodes[0]
    _bind_devices(nodes, record, root)
    plan = pwm_pilot.proposal(cpu.paths["code"])
    assert plan == pwm_pilot.grouping_proposal(cpu.paths["code"]/"recipes")
    expected = [(name, s) for name in plan["classes"]["order"] for s in (17, 29, 43)]
    assert len(expected) == 15
    assert [(j["arm"], j["seed"]) for j in cpu.tune["jobs"]] == expected
    assert not cpu.tune["comparisons"]
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        live = nodes[:online+1]
        first = min(15, online)
        assert _wave(live, book, commit) == [k for k, _ in expected[:first]]
        assert len(book["pending"]) == first and book["trials"] == 1600 + first
        with pytest.raises(schema.Blocked):
            dispatch._closing(cpu, book, control)
        if first < len(expected):
            assert _wave(live, book, commit) == [k for k, _ in expected[first:]]
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "space_exhausted" and not book["pending"]
        assert len(book["done"]) == len(cpu.logs) == 15 and book["trials"] == 1615
        assert book["hours"] == pytest.approx(413.65) and not book["queries"]
        assert campaign.claim(cpu, book) is None
    receipt = dispatch._close(cpu)
    assert receipt["state"] == "closed" and not receipt["training_authorized"]
    closing = dispatch._message(cpu, receipt["receipt"])
    assert closing["totals"]["trials"] == 1615 and closing["totals"]["rounds"] == 61
    with pytest.raises(core.LaunchError, match="禁止换批"):
        apply(root, _record(closing, tag="alias"), closing=closing)
    feedback = schema.read(cpu.paths["inbox"]/"round-1.json")
    assert feedback == dispatch._message(cpu, "round-1")
    result = review(cpu.paths["code"], [feedback], grouping=True)
    assert not result["promoted"] and not result["registrable"] and not result["signature_verified_here"]
    assert result["card_hours"] == pytest.approx(.15) and result["trials"] == 15
    assert set(result["paired"]) == set(plan["classes"]["contrasts"])
    assert result["paired"]["balanced_semantic"]["val_auc"]["per_seed"] == [0, 0, 0]
    with pytest.raises(schema.Blocked, match="计划"):
        review(cpu.paths["code"], [feedback])
    for change in (dict(arm="pwm_base"), dict(parameters=201), dict(seed=43), dict(expected_steps=40)):
        bad = deepcopy(feedback)
        bad["packet"]["rows"][9].update(change)
        bad["summary"]["feedback"] = schema.digest(bad["packet"])
        with pytest.raises(schema.Blocked):
            review(cpu.paths["code"], [bad], grouping=True)


def test_training_remains_lease_bound(nodes, monkeypatch):
    node = nodes[1]
    node.device_scope = True
    node.record = dict(node.record, expires=None)
    assert round_service._alive(node) == 120
    node.lease_end = time.time()+1
    assert not dispatch._available(node)
    node.record["expires"] = time.time()-1
    with pytest.raises(schema.Blocked):
        round_service._alive(node)


def test_discovery_and_mixed_host_assignment(tmp_path, monkeypatch):
    """03§4.2：双机只需各自发现一次，不要求提交物理卡位表。"""
    import subprocess
    from types import SimpleNamespace

    probe = "Total Count : 8\n" + "".join(f" NPU ID : {i}\n Chip Count : 1\n" for i in reversed(range(8)))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=probe))
    node = device_pool.discover()
    assert node["slots"] == list(range(8))
    roster = device_pool.workers([dict(node, host="a"), dict(node, host="b")], tmp_path.resolve())
    assert [w["slot"] for w in roster] == ["cpu", *(i for i in range(8) for _ in range(2))]
    assert [w["host"] for w in roster[1:]] == ["a", "b"]*8
    assert len({w["acceptance"] for w in roster}) == len({w["lease"] for w in roster}) == 17
    for invalid in ("", probe+"NPU ID : 9\n", probe.replace("ID : 7", "ID : 6")):
        probe = invalid
        with pytest.raises(core.LaunchError):
            device_pool.discover()
    for nodes in ([], [node, node], [dict(node, slots=[0, 0])], [dict(node, host="../x")],
                  [dict(node, slots=[True])], [dict(node, slots=[])], [dict(node, owner_id=8)]):
        with pytest.raises(core.LaunchError):
            device_pool.workers(nodes, tmp_path.resolve())


def test_device_topology_can_follow_actual_healthy_nodes(tmp_path):
    """03§4.2：前批结清后，下一批可按实际设备数量启动，原账保留。"""
    directory = tmp_path.resolve()/"joint"
    directory.mkdir()
    first = _record(initial=True)
    prior = _prior(first, apply(directory, first))
    new = _record(prior, tag="v2")
    new["workers"] = new["workers"][:3]
    new["budget"]["cards"] = 2
    event = apply(directory, new, closing=prior)
    assert event["prior"] == prior["totals"]
    assert event["authorization"] == schema.digest(new)
    assert event["authorization"] != schema.digest(first)


def test_training_identity_ignores_names_and_text_but_keeps_network_changes(tmp_path, monkeypatch):
    from panel_io import integrity
    plan = pwm_pilot.proposal(Path(__file__).resolve().parents[1])
    monkeypatch.setattr(integrity, "repo_root", lambda: tmp_path)
    (tmp_path/"train.py").write_text("pass\n")
    (tmp_path/"model").mkdir()
    layer = tmp_path/"model"/"net.py"
    layer.write_text('"""模型"""\nx=1\n')
    original = device_pool.workload(plan)
    variant = deepcopy(plan)
    variant["pair"] = {name+"_new": dict(recipe, name=name+"_new")
                       for name, recipe in reversed(list(variant["pair"].items()))}
    variant["goal"]["seeds"].reverse()
    layer.write_text('# 重新排版\n"""新说明"""\n\nx = 1\n')
    assert device_pool.workload(variant) == original
    layer.write_text("x=2\n")
    assert device_pool.workload(variant) != original
    layer.write_text("x=1\n")
    variant["pair"]["alias"] = dict(next(iter(variant["pair"].values())), name="alias")
    with pytest.raises(core.LaunchError, match="重复配方"):
        device_pool.workload(variant)


def test_prior_workload_cannot_be_relabelled_or_revived(tmp_path):
    """03§4.2：跨机器或新增一次中间试验，都不能把同一批改成新任务。"""
    directory = tmp_path.resolve()/"joint"
    directory.mkdir()
    first = _record(initial=True)
    closing = _prior(first, apply(directory, first))
    again = _record(closing, tag="docs", initial=True)
    again["budget"].update(commit="2"*40, spec_sha256="3"*64)
    again["workers"] = again["workers"][:3]
    again["budget"]["cards"] = 2
    with pytest.raises(core.LaunchError, match="禁止换批"):
        apply(directory, again, closing=closing, stage=True)
    assert not (directory/"2").exists()
    second = _record(closing, tag="second")
    staged = apply(directory, second, closing=closing, stage=True)
    assert apply(directory, second, closing=closing) == staged
    prior = _prior(second, staged)
    repeated = _record(prior, tag="repeated", initial=True)
    with pytest.raises(core.LaunchError, match="禁止换批"):
        apply(directory, repeated, closing=prior)
    (directory/"1").unlink()
    with pytest.raises(core.LaunchError, match="历史登记缺失"):
        apply(directory, repeated, closing=prior)
    assert not (directory/"3").exists() and schema.read(directory/"active") == staged


@pytest.fixture(params=["windows", "grid"])
def followup_round(request, monkeypatch):
    """验收保留旧版计划。只有在复算旧版时才替换入口。"""
    if request.param == "windows":
        monkeypatch.setattr(pwm_pilot, "proposal", lambda code: pwm_pilot.window_proposal(code/"recipes"))
    return request.param


@pytest.mark.parametrize("online", [12, 16])
def test_followup_has_new_plan_and_inherits_costs(followup_round, nodes, tmp_path, online):
    """03 §4.2：合成回执走同一结转记录，整批配对，新批次不重开旧图。"""
    from doc.pwm.bridge_review import review

    root = tmp_path.resolve()/"pool"/"joint"
    root.mkdir(parents=True)
    window = followup_round == "windows"
    count, arm = (24, "pwm_level1") if window else (18, pwm_pilot.GRID_FIXED)
    old = _record(grouping=window, windows=not window)
    prior = _prior(old, apply(root, old))
    record = _record(prior, tag=followup_round)
    assert old["budget"]["family_sha256"] == record["budget"]["family_sha256"]
    assert old["budget"]["workload_sha256"] != record["budget"]["workload_sha256"]
    with pytest.raises(schema.Blocked):
        campaign.limits(old)
    campaign.limits(record)
    control = apply(root, record, closing=prior)
    cpu = nodes[0]
    _bind_devices(nodes, record, root)
    plan = pwm_pilot.proposal(cpu.paths["code"])
    expected = pwm_pilot.window_proposal if window else pwm_pilot.grid_proposal
    assert plan == expected(cpu.paths["code"]/"recipes")
    order = [(name, s) for name in plan["classes"]["order"] for s in (17, 29, 43)]
    assert len(order) == count and not cpu.tune["comparisons"]
    assert [(j["arm"], j["seed"]) for j in cpu.tune["jobs"]] == order
    live = nodes[:online+1]
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        assert _wave(live, book, commit) == [a for a, _ in order[:online]]
        with pytest.raises(schema.Blocked):
            dispatch._closing(cpu, book, control)
        assert _wave(live, book, commit) == [a for a, _ in order[online:]]
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "space_exhausted" and not book["pending"]
        assert len(book["done"]) == len(cpu.logs) == count and book["trials"] == 1600 + count
        assert book["hours"] == pytest.approx(413.5 + count*.01) and not book["queries"]
        assert campaign.claim(cpu, book) is None
    receipt = dispatch._close(cpu)
    assert receipt["state"] == "closed" and not receipt["training_authorized"]
    closing = dispatch._message(cpu, receipt["receipt"])
    assert closing["totals"]["trials"] == 1600 + count and closing["totals"]["rounds"] == 61
    feedback = schema.read(cpu.paths["inbox"]/"round-1.json")
    assert feedback == dispatch._message(cpu, "round-1")
    flag = {followup_round: True}
    result = review(cpu.paths["code"], [feedback], **flag)
    assert result["trials"] == count and result["card_hours"] == pytest.approx(count*.01)
    assert set(result["paired"]) == set(plan["classes"]["contrasts"]) | ({"span_interaction"} if window else set())
    assert not result["registrable"] and not result["promoted"]
    with pytest.raises(schema.Blocked):
        review(cpu.paths["code"], [feedback], grouping=window, windows=not window)
    bad = deepcopy(feedback)
    for row in bad["packet"]["rows"]:
        if row["arm"] == arm:
            row["parameters"] += 1
    bad["summary"]["feedback"] = schema.digest(bad["packet"])
    with pytest.raises(schema.Blocked, match="参数量"):
        review(cpu.paths["code"], [bad], **flag)
