"""00§5.2、03§4.2：独立开发区的训练投影、单机拒绝与双机派发反例，全部为合成数据。"""

from copy import copy, deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from doc.pwm.bridge_review import review
from launcher import campaign, core, dispatch, freeze, judge, pwm_training as pilot, round_jobs
from panel_io.views import manifest, view_digest
from rsi import pwm_pilot, schema
from test_independent_service import case
from test_m9_campaign import worker
from test_m9_development_views import make_views
from test_m9_pool_scheduler import pool


@pytest.fixture
def bridge_round(monkeypatch):
    """保留第二轮 27 项历史矩阵的多批重启反例。运行时入口不能选择旧计划。"""
    monkeypatch.setattr(pwm_pilot, "proposal", pwm_pilot.bridge_proposal)


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    base = tmp_path_factory.mktemp("pwm").resolve()
    root = base / "export"
    settings = make_views(root)
    catalog = settings["catalog"]
    # 按正式适配器的规范 JSON 格式构造样例，之后的回执与视图检查均走原实现。
    for row in catalog["views"][:5]:
        view = settings["views"] / row["anchor"]
        path = view / "meta.json"
        schema.save(path, schema.read(path), replace=True)
        proof = schema.read(view / "receipt.json")
        schema.save(view / "receipt.json", dict(proof, files=manifest(view)), replace=True)
        row["view_sha256"] = view_digest(view)
    schema.save(root / "catalog.json", catalog)
    schema.save(root / "coverage.json", settings["evidence"])
    options = dict(code=settings["code"], round_id="synthetic", max_card_hours=42)
    return SimpleNamespace(source={k: str(root if k == "export" else base / k) for k in ("export", "truth", "vault")},
                           options=options, names=[r["anchor"] for r in catalog["views"][:5]])


def snapshot(exp, root):
    fields = freeze.freeze(exp.source, root, exp.names, exp.options, training_only=True)
    settings = dict(**exp.options, views=root / "views", evidence=schema.read(root / "evidence.json"),
                    catalog=schema.read(root / "catalog.json"))
    graph = pilot.build(**settings)
    assert fields == dict(study_sha256=graph["study_sha256"], truth_sha256={})
    return settings, graph


def test_only_five_exports(bridge_round, export, tmp_path, monkeypatch):
    original = Path.open
    def strict(path, *a, **kw):
        if {"truth", "vault", "J1", "J2", "test_labels.parquet"}.intersection(path.parts):
            pytest.fail("01§8：训练内准备或执行打开了判定材料")
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, "open", strict)
    root = tmp_path.resolve() / "snapshot"
    settings, graph = snapshot(export, root)
    assert not graph["comparisons"] and len(graph["jobs"]) == 27
    assert [(j["arm"], j["seed"]) for j in graph["jobs"]] == [
        (arm, seed) for arm in pwm_pilot.ARMS for seed in (17, 29, 43)]
    assert all(j["backend"] == "npu" and j["role"] == "train" and len(j["view_sha256"]) == 5
               and j["task_order"] == ["drop_50"] and j["model"] is None for j in graph["jobs"])
    assert snapshot(export, root)[1] == graph
    assert {p.name for p in (root / "views").iterdir()} == set(export.names)
    assert not (root / "truth").exists() and not (root / "vault").exists()
    bad = deepcopy(settings)
    bad["catalog"]["views"][0]["role"] = "inference"
    with pytest.raises(schema.Blocked, match="训练窗"):
        pilot.build(**bad)


@pytest.mark.parametrize("issue", ["判定期", "锁定期", "重复", "多一窗", "少一窗", "原始目录"])
def test_no_wrong_input_opened(export, tmp_path, monkeypatch, issue):
    names = export.names.copy()
    source = export.source
    if issue == "原始目录":
        source = source["export"]
    elif issue == "多一窗":
        names.append("J1")
    elif issue == "少一窗":
        names.pop()
    else:
        names[1] = {"判定期": "J1", "锁定期": "W31", "重复": names[0]}[issue]
    monkeypatch.setattr(freeze, "_copy", lambda *a: pytest.fail("01§8：范围检查前复制数据"))
    root = tmp_path.resolve() / "bad"
    with pytest.raises(schema.Blocked):
        freeze.freeze(source, root, names, export.options, training_only=True)
    assert not root.exists()


def _report(job):
    """不计算评测指标。固定小数仅检验训练诊断的取值来源、配对与顺序。"""
    metrics = dict(val_auc=0.6, val_ap=0.4, n_train=3450, n_val=17)
    return dict(anchors=[dict(panel=str(i), n_train=690, cutoff=i+4, sha256="a"*64, auxiliary=[])
                         for i in (11, 13, 15, 17, 19)], training_population=dict(rows=3450),
                training_order=["shard"]*5, pretrain_panels=[], model=dict(n_params=200),
                val_split=dict(n_train=3450, n_val=17, fraction=0.25, sha256="d"*64),
                order_fingerprint=dict(train=schema.digest(job["seed"]), val="c"*64),
                metrics=metrics, epochs=[dict(metrics, epoch=i) for i in range(1, 11)],
                memory=dict(peak_bytes=1234567))


@pytest.fixture
def nodes(export, tmp_path, pool, monkeypatch):
    cpu = pool[0]
    settings, graph = snapshot(export, tmp_path.resolve() / "training")
    cpu.training_only, cpu.judge = True, None
    cpu.settings, cpu.tune = settings, graph
    cpu.paths["views"] = settings["views"]
    plan = pwm_pilot.proposal(cpu.paths["code"])
    cpu.budget.update(cards=16, prior_trials=5, prior_card_hours=2.5, prior_queries=9,
                      prior_rounds=1, rounds=2, trials=5 + len(graph["jobs"]), card_hours=56.5,
                      goal_sha256=schema.digest(plan["goal"]), classes_sha256=schema.digest(plan["classes"]))
    cpu.workers = [cpu.worker] + [dict(host=h, slot=i) for h in ("a", "b") for i in range(8)]
    cpu.permit["study_sha256"] = graph["study_sha256"]
    cards = []
    for worker_id in cpu.workers[1:]:
        dev = copy(cpu)
        dev.worker = worker_id
        dev.backend = "npu"
        cards.append(dev)
    def inspect(ctx, job):
        return ctx.logs[job["fingerprint"]], _report(job)
    monkeypatch.setattr(round_jobs, "inspect", inspect)
    monkeypatch.setattr(round_jobs, "evaluate", lambda *a: pytest.fail("01§8：不得发起评测"))
    return [cpu, *cards]


def _wave(nodes, book, commit):
    for node in nodes:
        node.ticket = dispatch._ready(node)
    dispatch._tick(nodes[0], book, commit)
    wave = []
    for node in nodes:
        grant = dispatch._message(node, "grant-" + node.ticket)
        if grant:
            assert node.backend == "npu"
            job = grant["reservation"]["job"]
            assert job["role"] == "train" and job["model"] is None
            node.pair = grant["pair"]
            req = round_jobs.request(node, job)
            assert req.recipe.stem == req.registry.name == job["fingerprint"] and req.formal and req.model is None
            assert req.extra_args == ["--quiet", "--require-npu"] and len(req.panels) == 5
            assert schema.digest(schema.read(req.recipe)) == job["recipe_sha256"]
            dispatch._execute(node, node.ticket, grant)
            wave.append(job["arm"])
    return wave


def test_two_hosts_sixteen_slots_and_feedback(bridge_round, nodes):
    cpu = nodes[0]
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        first = _wave(nodes, book, commit)
        assert len(first) == 16 and first[:9] == [name for name in pwm_pilot.MAIN for _ in range(3)]
        assert len(book["pending"]) == 16 and book["trials"] == 21
        assert len(_wave(nodes, book, commit)) == 11 and book["trials"] == 32
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "round_limit" and len(book["done"]) == 27 and not book["pending"]
        assert book["queries"] == 9 and book["hours"] == pytest.approx(2.77)
        assert not list(cpu.paths["state"].glob("query-*"))
    with campaign.ledger(cpu) as recovered:
        assert recovered == book
    result = schema.read(cpu.paths["inbox"] / "round-1.json")
    assert not result["promoted"] and not result["packet"]["registrable"]
    assert result["packet"]["predictions"] == result["packet"]["queries"] == 0
    assert len(result["packet"]["rows"]) == 27
    reviewed = review(cpu.paths["code"], [result])
    assert reviewed["trials"] == 27 and reviewed["card_hours"] == pytest.approx(0.27)
    assert not reviewed["registrable"] and not reviewed["signature_verified_here"]
    assert reviewed["paired"]["message"]["val_auc"]["per_seed"] == [0, 0, 0]
    # 即使回传摘要随手工改写一起重算，也不能拿缺项、混装或错序结果做成对比较。
    for patch in (dict(card_hours=0.42), dict(seed=29), dict(receipt=result["packet"]["rows"][0]["receipt"]),
                  dict(order=dict(train="1"*64, val="2"*64)), dict(arm="joint_E"), dict(recipe_sha256="a"*64),
                  dict(n_train=1), dict(expected_steps=2), dict(val_auc=2), dict(val_ap=-0.1)):
        altered = deepcopy(result)
        altered["packet"]["rows"][-1].update(patch)
        altered["summary"]["feedback"] = schema.digest(altered["packet"])
        with pytest.raises(schema.Blocked):
            review(cpu.paths["code"], [altered])
    altered = deepcopy(result)
    altered["packet"]["queries"] = 1
    with pytest.raises(schema.Blocked, match="零查询"):
        review(cpu.paths["code"], [altered])
    assert all(r["expected_steps"] == 100 for r in result["packet"]["rows"])
    for arm, line in result["summary"]["arms"].items():
        assert line["trials"] == 3 and line["hours"] == pytest.approx(0.03)
        assert line["lineage_trials"] == (6 if arm in pwm_pilot.CHANGES else 3)


@pytest.mark.parametrize("error", ["耗尽", "时限", "试验不足", "未绑定", "类别", "真值", "未知", "目标"])
def test_scope(error):
    t = dict(training_only=pwm_pilot.ROUTE, truth_sha256={}, site=dict(seconds=7200))
    plan = pwm_pilot.proposal(Path(__file__).resolve().parents[1])
    # 03 §4.2：从本轮完整的配对表扣掉一次，每次换计划都验证刚好不足的边界。
    needed = len(plan["pair"]) * len(pwm_pilot.SEEDS)
    b = dict(goal_sha256=schema.digest(plan["goal"]), classes_sha256=schema.digest(plan["classes"]),
             prior_trials=10, trials=10 + needed, prior_rounds=0, rounds=1)
    record = dict(template=t, budget=b, schema_version="m9-campaign-v2")
    pilot.check_scope(record)
    with pytest.raises(core.LaunchError):
        judge.handle(record, {}, [], None)
    if error == "耗尽":
        b["prior_rounds"] = 1
    elif error == "目标":
        b["goal_sha256"] = "a"*64
    elif error == "时限":
        t["site"]["seconds"] = 7201
    elif error == "试验不足":
        b["trials"] -= 1
    elif error == "未绑定":
        del t["training_only"]
    elif error == "类别":
        b["classes_sha256"] = "a"*64
    elif error == "真值":
        t["truth_sha256"] = {"J1": "a"*64}
    else:
        t["training_only"] = "unknown"
    with pytest.raises((core.LaunchError, schema.Blocked)):
        pilot.check_scope(record)


def test_duplicate_or_missing_registry(tmp_path):
    registry = tmp_path.resolve()
    row = dict(run_id="abc", question_id=registry.name, exit_code=0, card_hours=0.5, started_at=2, parent=None)
    log = dict(row, parents=[], inherited=[])
    core._record_trial(registry, row)
    pilot.check_trial(registry, log)
    with pytest.raises(schema.Blocked):
        pilot.check_trial(registry, dict(log, card_hours=0))
    core._record_trial(registry, row)
    with pytest.raises(schema.Blocked):
        pilot.check_trial(registry, log)


def test_no_runtime_substitution(nodes):
    cpu, dev = nodes[:2]
    book = campaign._new(cpu)
    dev.pair = book["proposal"]["pair"]
    approved = cpu.tune["jobs"][0]
    for patch in ({"model": "parent"}, {"role": "predict"}, {"seed": 23}, {"backend": "cpu"},
                  {"view_sha256": ["a"*64]*5}, {"arm": "pwm_balanced_mean"}, {"fingerprint": "b"*64}):
        with pytest.raises(schema.Blocked, match="训练范围"):
            round_jobs.request(dev, dict(approved, **patch))
    book["graph"]["jobs"][0]["role"] = "predict"
    with pytest.raises(schema.Blocked, match="训练图"):
        campaign.claim(dev, book)
    assert not book["pending"] and book["trials"] == dev.budget["prior_trials"]
    dev.pair[approved["arm"]]["train"]["epochs"] += 1
    with pytest.raises(schema.Blocked, match="训练范围"):
        round_jobs.request(dev, approved)


def test_no_partial_registration_when_short_of_trials(nodes):
    ctx = nodes[0]
    ctx.budget["trials"] -= 1
    book = campaign._new(ctx)
    assert not campaign.claim(ctx, book) and book["stop"] == "budget"
    assert not list(ctx.paths["state"].glob("register-*"))


def test_same_approval_restarts_at_next_paired_batch(bridge_round, nodes):
    """03§4.2：一次签批即可跨多轮，历史任务、计费与注册不能从头再来。"""
    cpu = nodes[0]
    cpu.budget["rounds"] = cpu.budget["prior_rounds"] + 6
    # 每次最多预留 121 秒，单轮 0.31 卡时正好容纳三组配对种子。
    settings = dict(cpu.settings, max_card_hours=0.31)
    graph = pilot.build(**settings)
    for node in nodes:
        node.settings, node.tune = settings, graph
        node.permit.update(study_sha256=graph["study_sha256"], max_card_hours=0.31)
    all_keys, hours = [], 0
    for index, count in enumerate((9, 9, 9), 1):
        with campaign.ledger(cpu, single=True) as (book, commit):
            commit()
            assert len(_wave(nodes, book, commit)) == count
            dispatch._tick(cpu, book, commit)
            assert not book["pending"] and len(book["history"]) == index
            assert book["stop"] == ("space_exhausted" if index == 3 else None)
            if index == 1:
                for field, bad in (("graph", "a"*64), ("own_trials", count-1)):
                    changed = deepcopy(book)
                    changed["history"][0][field] = bad
                    with pytest.raises(schema.Blocked, match="历史分轮"):
                        campaign.claim(cpu, changed)
            delivered = schema.read(cpu.paths["inbox"] / f"round-{index}.json")
            packet = delivered["packet"]
            assert packet["trials"] == len(packet["rows"]) == count and not packet["queries"]
            assert packet["study_sha256"] == graph["study_sha256"]
            hours += packet["card_hours"]
            all_keys.extend(r["fingerprint"] for r in packet["rows"])
            for arm in delivered["summary"]["arms"].values():
                if arm["parent"]:
                    assert arm["lineage_hours"] == pytest.approx(0.06)
                    assert arm["lineage_trials"] == 6
    assert all_keys == [j["fingerprint"] for j in graph["jobs"]]
    rounds = [schema.read(cpu.paths["inbox"] / f"round-{i}.json") for i in (1, 2, 3)]
    reviewed = review(cpu.paths["code"], rounds)
    assert reviewed["trials"] == 27 and reviewed["card_hours"] == pytest.approx(0.27)
    for wrong in (rounds[:2], rounds[::-1], [*rounds, rounds[-1]]):
        with pytest.raises(schema.Blocked):
            review(cpu.paths["code"], wrong)
    for key, value in (("budget_id", "other"), ("hours", 0), ("queries", 8)):
        changed = deepcopy(rounds)
        target = changed[1] if key == "budget_id" else changed[1]["summary"]
        target[key] = value
        with pytest.raises(schema.Blocked):
            review(cpu.paths["code"], changed)
    assert len(set(all_keys)) == len(cpu.logs) == 27 and hours == pytest.approx(0.27)
    assert book["hours"] == pytest.approx(2.77) and book["queries"] == 9 and book["trials"] == 32
    assert len(list(cpu.paths["state"].glob("register-*.json"))) == 3


def test_only_reviewed_plan_can_change_seeds(nodes, monkeypatch):
    """02§6、00§4：变更不能沿用旧预算摘要；重新核准的计划不需改执行器常量。"""
    cpu = nodes[0]
    monkeypatch.setattr(pwm_pilot, "SEEDS", [19, 31, 47, 53])
    with pytest.raises(schema.Blocked, match="授权"):
        campaign._new(cpu)
    plan = pwm_pilot.proposal(cpu.paths["code"])
    arms = set(plan["pair"])
    changed = dict(cpu.budget, goal_sha256=schema.digest(plan["goal"]),
                   trials=cpu.budget["prior_trials"] + len(arms) * 4)
    assert pilot.proposal(cpu.paths["code"], changed) == plan
    graph = pilot.build(**cpu.settings)
    assert len(graph["jobs"]) == len(arms) * 4 and graph["study_sha256"] != cpu.tune["study_sha256"]
    assert {(row["arm"], row["seed"]) for row in graph["jobs"]} == {
        (arm, seed) for arm in arms for seed in (19, 31, 47, 53)}
    monkeypatch.setattr(pwm_pilot, "SEEDS", [19, 19, 47])
    with pytest.raises(schema.Blocked, match="配对"):
        pilot.build(**cpu.settings)


def test_steps_and_epochs_are_bound_to_the_approved_recipe():
    job = dict(arm="pwm_base", seed=17, fingerprint="b"*64, recipe_sha256="c"*64)
    report = _report(job)
    report["epochs"] = report["epochs"][:4]
    with pytest.raises(schema.Blocked, match="配对步数"):
        pilot.diagnostic(report, job, dict(epochs=10, batch_size=512))
    result = pilot.diagnostic(report, job, dict(epochs=4, batch_size=256))
    assert result["expected_steps"] == 4 * 5 * 3


@pytest.mark.parametrize("field", ["val_auc", "val_ap", "末轮", "读序", "辅助", "人数", "轮数", "初始化"])
def test_no_unpaired_or_selected_metric(field):
    job = dict(arm="pwm_base", seed=17, fingerprint="b"*64, recipe_sha256="c"*64)
    report = _report(job)
    if field in ("val_auc", "val_ap"):
        report["metrics"][field] = 1.1
    elif field == "末轮":
        report["epochs"][-1]["val_auc"] = 0.7
    elif field == "读序":
        report["training_order"][-1] = "global"
    elif field == "辅助":
        report["anchors"][0]["auxiliary"] = ["drop_75"]
    elif field == "人数":
        report["anchors"][0]["n_train"] += 1
    elif field == "轮数":
        report["epochs"].pop()
    else:
        report["pretrain_panels"].append("other")
    with pytest.raises(schema.Blocked):
        pilot.diagnostic(report, job, pwm_pilot.recipes(Path(__file__).resolve().parents[1] / "recipes")["pwm_base"]["train"])


def test_no_unpaired_feedback_on_different_order(bridge_round, nodes, monkeypatch):
    cpu = nodes[0]
    original = round_jobs.inspect
    def changed(ctx, job):
        log, report = original(ctx, job)
        if job["arm"] == "pwm_mean" and job["seed"] == 29:
            report["order_fingerprint"]["train"] = "0"*64
        return log, report
    monkeypatch.setattr(round_jobs, "inspect", changed)
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        _wave(nodes, book, commit)
        _wave(nodes, book, commit)
        with pytest.raises(schema.Blocked, match="读序"):
            dispatch._tick(cpu, book, commit)
        assert book["trials"] == 32 and len(book["done"]) == 27
        assert book["evaluating"] and not book["history"]
    assert not (cpu.paths["inbox"] / "round-1.json").exists()
