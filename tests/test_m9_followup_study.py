"""M9 §10：两套输入分别选强树。两轮使用不同的授权、登记和训练凭证。"""

from copy import deepcopy

import pytest

from rsi import followup, followup_inputs, followup_study as fs, guard, handoff, notes, schema, space
from test_m9_feedback import _paths, packet
from test_m9_followup_inputs import fixture
from test_m9_handoff import DeliveryClock, deliver, snapshot, write
from test_m9_projections import _study_reports


@pytest.fixture(scope="module")
def run(fixture):
    args, options = fixture
    tune = followup_inputs.prepare(*args, **options, round_id="next", max_card_hours=3)
    reports = _study_reports(tune["proposal"])
    records = {(j["arm"], j["seed"]): schema.digest(["run", j["fingerprint"]]) for j in tune["jobs"]}
    for row in reports["trials"]:
        row["record_sha256"] = records[row["arm"], row["seed"]]
        if row["arm"] == "slim-qualified_63":
            row["val_auc"] = 0.6
    graph = fs.complete(tune, reports)
    return tune, reports, graph, dict(packet(graph), registration_sha256="7"*64)


def test_two_trees_same_seeds_different_inputs(run, fixture):
    tune, reports, graph, data = run
    args, options = fixture
    assert len(tune["jobs"]) == 48 and not tune["comparisons"] and tune["nomination"] is None
    assert all(j["backend"] == "cpu" and j["role"] == "train" for j in tune["jobs"])
    assert graph["jobs"][:48] == tune["jobs"] and len(graph["jobs"]) == 141
    assert graph["study_sha256"] == tune["study_sha256"]
    assert graph == followup_inputs.prepare(*args, **options, round_id="next", max_card_hours=3, reports=reports)
    assert graph == fs.complete(tune, dict(reports, trials=reports["trials"][::-1]))
    assert graph["nomination"]["selection"] == {"346": "history_31", "311": "slim-qualified_63"}
    for job in graph["jobs"]:
        width = "311" if job["arm"].startswith(("no-items", "slim-")) else "346"
        if job["role"] == "train":
            n = fs.TASKS.get(job["arm"], 1)
            assert job["task_order"] == list((space.TASKS + space.WEEK_TARGETS)[:n])
            assert job["view_sha256"] == graph["proposal"]["train"][width][str(n)]
        else:
            p = next(v for v in graph["proposal"]["periods"][width] if v["panel"] == job["panel"])
            assert p["view_sha256"] == job["view_sha256"]
    rows = notes.verify(graph, data)
    assert len(rows) == 30
    pairs = [r for r in rows if r["factor"] in ("frozen", "same_input")]
    assert len(pairs) == 8 and len({r["comparison_id"] for r in pairs}) == 4
    for row in pairs:
        slim = row["candidate"] == "no-items" and row["factor"] == "same_input"
        assert row["reference"] == ("slim-qualified_63" if slim else "history_31")


def test_followup_feedback_is_separate_and_idempotent(run, tmp_path):
    _, _, graph, data = run
    args = _paths(tmp_path, (graph, data))
    result = notes.stamp(*args)
    before = snapshot(tmp_path)
    assert result == notes.stamp(*args, check_only=True) == notes.stamp(*args)
    assert result["parent"]["prior_packet_sha256"] == graph["proposal"]["prior_packet_sha256"]
    assert result["observed_queries"] == 50 and result["history_check"] == "check_all_branches"
    assert result["comparisons"] == 30 and result["status"] == "draft" and not result["promoted"]
    text = next((args[-1] / "notes").glob("*.md")).read_text()
    assert text.count("\n## ") == 6 and text.count("](r:comparisons/") == 60 and "专家路由" not in text
    assert all(key in text for key in ("曲目与覆盖率", "参数平均", "首周分支", "同输入强树", "冻结强树"))
    with pytest.raises(schema.Blocked):
        followup.propose(guard.SOURCE, *args)
    assert before == snapshot(tmp_path)


def test_other_queries_do_not_disappear(run, tmp_path):
    _, _, graph, data = deepcopy(run)
    data["usage"].update(other_queries=1, queries=31)
    result = notes.stamp(*_paths(tmp_path, (graph, data)))
    assert result["observed_queries"] == 51 and result["history_check"] == "review_required"


@pytest.mark.parametrize("change", ["missing", "split", "seed", "run_id", "record_sha256", "population_sha256",
                                    "validation_sha256", "recipe_sha256", "val_auc", "proposal", "phase", "nan"])
def test_refuse_wrong_tuning(run, change):
    tune, reports, graph, _ = deepcopy(run)
    last = reports["trials"][-1]
    if change == "missing":
        reports["trials"].pop()
    elif change == "split":
        reports["split"] = "test"
    elif change == "proposal":
        reports["proposal_sha256"] = "a"*64
    elif change == "phase":
        tune = graph
    elif change in ("run_id", "record_sha256"):
        last[change] = reports["trials"][0][change]
    elif change == "nan":
        last["val_auc"] = float("nan")
    elif change in ("val_auc", "seed"):
        last[change] = True
    else:
        last[change] = "e"*64
    with pytest.raises(schema.Blocked):
        fs.complete(tune, reports)


@pytest.mark.parametrize("change", ["trial", "flip_trees", "flip_order", "omit", "width", "job", "factor",
                                    "scope", "reused_views", "protocol", "tie", "trees", "target", "extra",
                                    "reuse_round", "bad_seed", "prior", "panel", "role"])
def test_no_rewritten_plan_even_with_new_hash(run, change):
    _, _, graph, data = deepcopy(run)
    spec = graph["proposal"]
    if change == "trial":
        data["jobs"][0]["record_sha256"] = "a"*64
    elif change == "flip_trees":
        graph["nomination"]["selection"]["311"] = "history_31"
    elif change == "flip_order":
        spec["order"].reverse()
    elif change == "omit":
        spec["comparisons"].pop()
    elif change == "width":
        graph["jobs"][48]["view_sha256"] = spec["train"]["311"]["1"]
    elif change == "job":
        graph["jobs"][-1]["view_sha256"] = "d"*64
    elif change == "factor":
        spec["comparisons"][1]["factor"] = "moe"
    elif change == "scope":
        data["scope"] = "development"
    elif change == "reused_views":
        spec["train"]["311"]["1"] = spec["train"]["346"]["1"]
    elif change == "protocol":
        spec["protocol"]["bootstrap_seed"] = False
    elif change == "tie":
        spec["tree_search"]["tie"] = "last"
    elif change == "trees":
        for row in spec["tree_search"]["grid"]:
            row["recipe"]["rounds"] = 1
            row["recipe_sha256"] = schema.digest(row["recipe"])
    elif change == "target":
        spec["challenge"]["per_period"] = "mean_d_auc >= 0.200"
    elif change == "extra":
        spec["approved"] = True
    elif change == "reuse_round":
        spec["round_id"] = spec["prior_round"]
    elif change == "bad_seed":
        spec["seeds"] = [17]
    elif change == "prior":
        spec["prior_usage"]["queries"] = 2
    elif change == "panel":
        for entries in spec["periods"].values():
            entries[-1]["panel"] = "yambda_5b/A04"
    elif change == "role":
        graph["comparisons"][-1]["factor"] = "frozen"
    graph["graph_sha256"] = data["graph_sha256"] = schema.digest(
        {k: v for k, v in graph.items() if k != "graph_sha256"})
    with pytest.raises(schema.Blocked):
        notes.verify(graph, data)


@pytest.fixture
def service(tmp_path, monkeypatch, fixture, run):
    args, options = fixture
    _, _, graph, data = run
    base = tmp_path.resolve()
    prior = dict(graph=args[1], packet=args[2], packet_sha256=args[3], ledger=args[4],
                 catalog_sha256=options["catalog_sha256"])
    settings = dict(code=guard.SOURCE, trust=base / "trust", inbox=base / "owner" / "inbox",
                    work=base / "work", ledger=base / "ledger", prior=prior,
                    **{k: options[k] for k in ("catalog", "evidence", "views")})
    release = dict(version="0000000-1", env_id=data["env_id"], protected_version="acceptance-x",
                   protected_sha256=data["protected_sha256"])
    permit = dict(schema_version="m9-followup-allocation-v1", scope="synthetic", round_id="next", max_card_hours=3,
                  parent_packet_sha256=args[3], catalog_sha256=prior["catalog_sha256"], include_vq=True,
                  authorization_sha256="b"*64, study_sha256=graph["study_sha256"], **release)
    write(settings["inbox"] / "allocation.json", permit)
    monkeypatch.setattr(handoff, "_external", lambda *a: dict(release, test_only=True))
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    return settings


def test_handoff_restarts_at_each_step(run, service, tmp_path):
    tune, reports, graph, packet = run
    for stage, request, data in (("tune", tune, reports), ("study", graph, packet)):
        value = handoff.advance(**service)
        assert value["state"] == "awaiting_" + stage and not value["training_authorized"]
        assert schema.read(service["work"] / (stage + ".json"))["graph"] == request
        snap = snapshot(tmp_path)
        assert handoff.advance(**service) == value and snapshot(tmp_path) == snap
        deliver(service, stage, data)
    value = handoff.advance(**service)
    assert value["state"] == "draft_checked" and value["usage"] == packet["usage"]
    snap = snapshot(tmp_path)
    assert handoff.advance(**service) == value and snapshot(tmp_path) == snap


def test_wait_for_followup_with_separate_allocation(run, service, monkeypatch):
    _, reports, _, packet = run

    def submit(now):
        assert now in (2, 4)
        if now == 2:
            deliver(service, "tune", reports)
        else:
            deliver(service, "study", packet)

    DeliveryClock(monkeypatch, submit)
    outcome = handoff.follow_inbox(**service, wait_seconds=8)
    assert outcome["state"] == "draft_checked" and outcome["usage"] == packet["usage"]
    assert "followup" not in outcome and outcome["training_authorized"] is False


@pytest.mark.parametrize("change", ["allocation", "include_vq", "reused", "prior", "scope", "no_parent",
                                    "next", "ledger", "packet", "catalog", "study", "hours"])
def test_authority_cannot_be_inferred(service, change, monkeypatch):
    path = service["inbox"] / "allocation.json"
    permit = schema.read(path)
    if change == "allocation":
        permit["schema_version"] = "m9-allocation-v1"
    elif change == "include_vq":
        permit["include_vq"] = False
    elif change == "reused":
        permit["round_id"] = "synthetic"
    elif change == "prior":
        service["prior"]["packet"] = None
    elif change == "scope":
        permit["scope"] = "development"
        old = handoff._external
        monkeypatch.setattr(handoff, "_external", lambda *a: dict(old(*a), test_only=False))
    elif change == "no_parent":
        del service["prior"]
    elif change == "next":
        service["next_out"] = service["ledger"].parent / "new"
    elif change == "ledger":
        service["ledger"] = service["prior"]["ledger"]
    elif change == "hours":
        permit["max_card_hours"] = 3.1
    else:
        permit[("parent_packet" if change == "packet" else change) + "_sha256"] = "a"*64
    write(path, permit)
    with pytest.raises(schema.Blocked):
        handoff.advance(**service)
    assert not service["work"].exists()


def test_followup_cli(run, fixture, tmp_path):
    args, options = fixture
    tune, reports, graph, _ = run
    flags = ["--graph", args[1], "--packet", args[2], "--packet-sha256", args[3], "--ledger-root", args[4],
             "--round-id", "next", "--max-card-hours", 3]
    for k, v in options.items():
        flags.extend(["--" + k.replace("_", "-"), v])
    base = tmp_path.resolve()
    supplied = base / "trials.json"
    write(supplied, reports)
    trials = ["--trials", supplied, "--trials-sha256", schema.file_hash(supplied)]
    for more, result, name in (([], tune, "tune"), (trials, graph, "study")):
        path = base / name
        for flag in ("--out", "--verify"):
            assert followup_inputs.main(list(map(str, [*flags, *more, flag, path]))) == 0
            assert schema.read(path) == result
    for more in (trials[:2], trials[2:], trials[:3] + ["a"*64]):
        assert followup_inputs.main(list(map(str, [*flags, *more, "--out", base / "bad"]))) == 2
    assert not (base / "bad").exists()
