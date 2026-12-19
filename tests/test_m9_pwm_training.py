"""00§5.2、03§4.2：独立开发区的训练投影、单机拒绝与双机派发反例，全部为合成数据。"""

from copy import copy, deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from launcher import campaign, core, dispatch, freeze, judge, pwm_training as pilot, round_jobs
from panel_io.views import manifest, view_digest
from rsi import pwm_pilot, schema
from test_independent_service import case
from test_m9_campaign import worker
from test_m9_development_views import make_views
from test_m9_pool_scheduler import pool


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


def test_only_five_exports(export, tmp_path, monkeypatch):
    original = Path.open
    def strict(path, *a, **kw):
        if {"truth", "vault", "J1", "J2", "test_labels.parquet"}.intersection(path.parts):
            pytest.fail("01§8：训练内准备或执行打开了判定材料")
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, "open", strict)
    root = tmp_path.resolve() / "snapshot"
    settings, graph = snapshot(export, root)
    assert not graph["comparisons"] and len(graph["jobs"]) == 21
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
    cpu.budget.update(cards=16, prior_trials=5, prior_card_hours=2.5, prior_queries=9,
                      prior_rounds=1, rounds=2, trials=26, card_hours=44.5,
                      goal_sha256=pilot.GOAL, classes_sha256=pilot.CLASSES)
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


def test_two_hosts_sixteen_slots_and_feedback(nodes):
    cpu = nodes[0]
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        first = _wave(nodes, book, commit)
        assert len(first) == 16 and first[:9] == [name for name in pwm_pilot.MAIN for _ in range(3)]
        assert len(book["pending"]) == 16 and book["trials"] == 21
        assert len(_wave(nodes, book, commit)) == 5 and book["trials"] == 26
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "round_limit" and len(book["done"]) == 21 and not book["pending"]
        assert book["queries"] == 9 and book["hours"] == pytest.approx(2.71)
        assert not list(cpu.paths["state"].glob("query-*"))
    with campaign.ledger(cpu) as recovered:
        assert recovered == book
    result = schema.read(cpu.paths["inbox"] / "round-1.json")
    assert not result["promoted"] and not result["packet"]["registrable"]
    assert result["packet"]["predictions"] == result["packet"]["queries"] == 0
    assert len(result["packet"]["rows"]) == 21
    assert all(r["expected_steps"] == 100 for r in result["packet"]["rows"])
    for arm, line in result["summary"]["arms"].items():
        assert line["trials"] == 3 and line["hours"] == pytest.approx(0.03)
        assert line["lineage_trials"] == (6 if arm in pwm_pilot.CHANGES else 3)


@pytest.mark.parametrize("error", ["多轮", "时限", "试验不足", "未绑定", "类别", "真值", "未知"])
def test_scope(error):
    t = dict(training_only=pwm_pilot.ROUTE, truth_sha256={}, site=dict(seconds=7200))
    b = dict(goal_sha256=pilot.GOAL, classes_sha256=pilot.CLASSES, prior_trials=10, trials=31,
             prior_rounds=0, rounds=1)
    record = dict(template=t, budget=b, schema_version="m9-campaign-v2")
    pilot.check_scope(record)
    with pytest.raises(core.LaunchError):
        judge.handle(record, {}, [], None)
    if error == "多轮":
        b["rounds"] = 2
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
                  {"view_sha256": ["a"*64]*5}, {"arm": "pwm_single"}, {"fingerprint": "b"*64}):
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
        pilot.diagnostic(report, job)


def test_no_unpaired_feedback_on_different_order(nodes, monkeypatch):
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
        assert book["trials"] == 26 and len(book["done"]) == 21
        assert book["evaluating"] and not book["history"]
    assert not (cpu.paths["inbox"] / "round-1.json").exists()
