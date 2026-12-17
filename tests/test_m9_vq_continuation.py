"""M9 §10：由两臂到六臂再到九臂，始终沿用完整输入的冻结树，逐轮独立记账。"""

from copy import deepcopy
from pathlib import Path

import pytest

from rsi import followup, followup_inputs as inputs, followup_study as fs, frozen_control, guard
from rsi import handoff, notes, schema, space, study
from test_m9_feedback import _paths, packet
from test_m9_followup_inputs import _catalog
from test_m9_frozen_control import _proof
from test_m9_handoff import DeliveryClock, deliver, snapshot, write
from test_m9_projections import _study_params, _study_reports


def _save(base, graph, registration):
    data = dict(packet(graph), registration_sha256=registration*64)
    paths = _paths(base, (graph, data))
    result = notes.stamp(*paths)
    assert notes.stamp(*paths, check_only=True) == result
    proof = base / "proof.json"
    schema.save(proof, _proof(graph, data))
    return (guard.SOURCE, *paths), result, (*paths[:3], proof, schema.file_hash(proof))


def _finish(root, args, params, number):
    matrix = followup.propose(*args)
    base = root / str(number)
    if number == 2:
        catalog = dict(schema_version="m9-vq-continuation-catalog-v1", matrix_sha256=schema.digest(matrix),
                       rows_identical=True, same_primary=True, same_auxiliary=True, scope="synthetic",
                       projections=params["catalog"])
    else:
        catalog = _catalog(matrix, params)
    schema.save(base / "catalog.json", catalog)
    schema.save(base / "evidence.json", params["evidence"])
    opts = dict(evidence=base / "evidence.json", catalog=base / "catalog.json", views=params["views"],
                catalog_sha256=schema.file_hash(base / "catalog.json"))
    values = dict(opts, round_id="continuation-" + str(number), max_card_hours=3)
    tune = inputs.prepare(*args, **values)
    reports = _study_reports(tune["proposal"])
    records = {j["job_id"]: schema.digest(["run", j["fingerprint"]]) for j in tune["jobs"]}
    for row in reports["trials"]:
        row["record_sha256"] = records[row["run_id"]+"-fit"]
    complete = fs.complete(tune, reports)
    assert complete == inputs.prepare(*args, **values, reports=reports)
    return dict(args=args, options=opts, settings=values, tune=tune, reports=reports, graph=complete)


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    root = tmp_path_factory.mktemp("three-rounds").resolve()
    single, multi, reports = _study_params(root)
    first, _, proof1 = _save(root / "first", study.build(**single, reports=reports), "8")
    middle = _finish(root, first, multi, 2)
    second, view2, proof2 = _save(root / "second", middle["graph"], "7")
    last = _finish(root, second, multi, 3)
    _, view3, proof3 = _save(root / "third", last["graph"], "6")
    return middle, last, view2, view3, (proof1, proof2, proof3)


def test_only_six_new_networks_and_original_control(chain, monkeypatch):
    middle, last, view2, view3, proofs = chain
    original = Path.open

    def no_labels(self, *args, **kwargs):
        if self.name.endswith("labels.parquet"):
            raise AssertionError("01§8：编排器不得查看训练或测试监督")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_labels)
    for stage, count in ((middle, 6), (last, 9)):
        result = inputs.prepare(*stage["args"], **stage["options"])
        assert len(result["bindings"]) == count and not result["training_authorized"]
        assert result["inputs_sha256"] == stage["graph"]["projection_sha256"]
    g, tune = middle["graph"], middle["tune"]
    assert g["schema_version"] == fs.VQ_SCHEMA and g["study_sha256"] == tune["study_sha256"]
    assert len(tune["jobs"]) == 24 and g["jobs"][:24] == tune["jobs"]
    assert not tune["comparisons"] and not tune["nomination"]
    assert g["nomination"]["selection"] == {"346": "history_31"}
    assert g["counts"] == dict(cpu_train=24, cpu_predict=6, npu_train=18, npu_predict=36)
    nets = [j for j in g["jobs"] if j["backend"] == "npu" and j["role"] == "train"]
    assert {j["arm"] for j in nets} == set(space.matrix(space.vq_reference(), "five")["arms"])
    assert g["proposal"]["order"][:3] == ["tasks1-shared", "tasks4-shared", "tasks11-shared"]
    for j in nets:
        n = int(j["arm"].split("-")[0][5:])
        assert j["task_order"] == list(space.TASKS[:n])
        assert j["view_sha256"] == g["proposal"]["train"]["346"][str(n)]
    assert len(g["jobs"]) == 84 and len(g["comparisons"]) == 18
    compare = [q for q in g["comparisons"] if q["factor"] in {"frozen", "same_input"}]
    assert len(compare) == 4 and {q["candidate"] for q in compare} == {"tasks11-experts"}
    assert {q["reference"] for q in compare} == {"history_31"}
    assert view2["observed_queries"] == 24 and view2["history_check"] == "check_all_branches"
    assert view3["earlier"] == view2["parent"] and view3["observed_queries"] == 54
    assert view3["history_check"] == "review_required"
    for view in (view2, view3):
        assert not any(view[k] for k in ("registrable", "training_authorized", "promoted"))
    for prev, current in zip(proofs, proofs[1:]):
        check = frozen_control.verify(prev, current)
        assert check["trains"] == 3 and check["predictions"] == 6 and not check["registrable"]
    assert len(last["graph"]["comparisons"]) == 30
    text = next((last["args"][-1] / "notes").glob("*.md")).read_text()
    assert text.count("\n## ") == 6 and "十一任务专家" in text and "首周分支" not in text

@pytest.mark.parametrize("change", ["template", "scope", "source", "anchor", "rows_identical", "same_primary",
                                    "same_auxiliary", "reordered", "missing", "task", "roster", "other_width"])
def test_catalog_rejects_reuse_or_drift(chain, tmp_path, change):
    middle = chain[0]
    options = dict(middle["options"])
    catalog = schema.read(options["catalog"])
    rows = catalog["projections"]["views"]
    if change == "template":
        catalog["matrix_sha256"] = "a"*64
    elif change == "scope":
        catalog["scope"] = "development"
    elif change == "source":
        catalog["projections"]["evidence_sha256"] = "b"*64
    elif change == "anchor":
        rows[-1]["anchor"] = "A04"
    elif change == "reordered":
        rows.reverse()
    elif change == "missing":
        rows.pop(1)
    elif change == "task":
        rows[2]["tasks"].reverse()
    elif change == "roster":
        # 新文件、准备端清单和摘要都自洽，但与原始判定期的名单不同。
        rows[-1]["eval_users_sha256"] = "2"*64
        assert rows[-1]["eval_users_sha256"] != middle["graph"]["proposal"]["periods"]["346"][-1]["eval_users"]
    elif change == "other_width":
        catalog = schema.read(chain[1]["options"]["catalog"])
    else:
        catalog[change] = 1
    path = tmp_path.resolve() / "review.json"
    schema.save(path, catalog)
    options.update(catalog=path, catalog_sha256=schema.file_hash(path))
    with pytest.raises(schema.Blocked):
        inputs.prepare(*middle["args"], **options)


@pytest.mark.parametrize("change", ["ablation", "recipe", "order", "training", "primary", "control", "template",
                                    "prior_trials", "prior_queries", "same_round", "period", "incomplete", "usage"])
def test_design_even_with_new_hash(chain, change):
    proposal = deepcopy(chain[0]["tune"]["proposal"])
    if change == "ablation":
        proposal["comparisons"][1]["reference"] = "tasks1-experts"
    elif change == "recipe":
        proposal["recipes"]["tasks11-shared"] = "c"*64
    elif change == "order":
        proposal["order"].reverse()
    elif change == "training":
        proposal["train"]["346"]["4"] = proposal["train"]["346"]["11"]
    elif change == "primary":
        proposal["challenge"]["candidates"] = ["tasks11-shared"]
    elif change == "control":
        proposal["tree_search"]["grid"][0]["recipe"]["threads"] += 1
    elif change == "template":
        proposal["vq_matrix_sha256"] = "1"*64
    elif change == "prior_trials":
        proposal["prior_usage"]["trials"] -= 1
    elif change == "prior_queries":
        proposal["prior_usage"]["queries"] -= 1
    elif change == "same_round":
        proposal["round_id"] = proposal["prior_round"]
    elif change == "period":
        proposal["periods"]["346"][1]["panel"] = "yambda_5b/A04"
    elif change == "incomplete":
        proposal["train"]["346"]["1"].pop()
    else:
        proposal["prior_usage"]["train_card_hours"] = 0
    with pytest.raises(schema.Blocked):
        fs._assemble(proposal, None)


@pytest.mark.parametrize("change", ["omitted", "packet", "reused", "query", "round", "extra", "invented"])
def test_third_round_cannot_reset_parent_history(chain, change):
    middle, last = chain[:2]
    graph = deepcopy(last["graph"])
    proposal = graph["proposal"]
    earlier = proposal["earlier"]
    if change == "omitted":
        proposal.pop("earlier")
    elif change == "packet":
        earlier["prior_packet_sha256"] = "4"*64
    elif change == "reused":
        earlier["prior_packet_sha256"] = proposal["prior_packet_sha256"]
    elif change == "query":
        earlier["prior_usage"]["queries"] -= 1
    elif change == "round":
        proposal["round_id"] = earlier["prior_round"]
    elif change == "extra":
        earlier["prior_usage"]["other_trials"] -= 1
    else:
        earlier["prior_usage"]["queries"] += 1
        earlier["prior_usage"]["other_queries"] += 1
    with pytest.raises(schema.Blocked):
        rebuilt = fs._assemble(proposal, graph["nomination"])
        frozen_control.same_reference(middle["graph"], rebuilt)


def _delivery(middle, base, monkeypatch):
    opts = middle["options"]
    _, graph, packet_path, sha, ledger = middle["args"]
    prior = dict(graph=graph, packet=packet_path, packet_sha256=sha, ledger=ledger,
                 catalog_sha256=opts["catalog_sha256"])
    settings = dict(code=guard.SOURCE, trust=base / "trust", inbox=base / "owner/inbox",
                    work=base / "work", ledger=base / "ledger", next_out=base / "next", prior=prior,
                    **{k: opts[k] for k in ("catalog", "evidence", "views")})
    release = dict(version="0000000-1", env_id="c"*64, protected_version="acceptance-x", protected_sha256="f"*64)
    permit = dict(schema_version="m9-followup-allocation-v1", scope="synthetic", round_id="continuation-2",
                  max_card_hours=3, parent_packet_sha256=sha, catalog_sha256=opts["catalog_sha256"],
                  include_vq=True, authorization_sha256="b"*64, study_sha256=middle["graph"]["study_sha256"], **release)
    write(settings["inbox"] / "allocation.json", permit)
    monkeypatch.setattr(handoff, "_external", lambda *a: dict(release, test_only=True))
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    return settings


def test_six_to_nine_with_delayed_delivery(chain, tmp_path, monkeypatch):
    middle, last = chain[:2]
    cfg = _delivery(middle, tmp_path.resolve(), monkeypatch)

    def submit(now):
        if now == 2:
            deliver(cfg, "tune", middle["reports"])
        else:
            assert now == 4
            deliver(cfg, "study", schema.read(last["args"][2]))

    DeliveryClock(monkeypatch, submit)
    state = handoff.follow_inbox(**cfg, wait_seconds=9)
    assert state["state"] == "draft_checked" and state["training_authorized"] is False
    assert "followup" in state and schema.read(cfg["next_out"]/"matrix.json") == followup.propose(*last["args"])
    snap = snapshot(tmp_path)
    assert state == handoff.advance(**cfg) and snap == snapshot(tmp_path)


@pytest.mark.parametrize("change", ["prior_ledger", "prior_graph", "no_permit", "extra_hours", "registration", "run"])
def test_neither_round_can_be_repurposed(chain, tmp_path, monkeypatch, change):
    middle, last = chain[:2]
    cfg = _delivery(middle, tmp_path.resolve(), monkeypatch)
    permit = cfg["inbox"] / "allocation.json"
    if change.startswith("prior_"):
        cfg["next_out"] = cfg["prior"][change[6:]]
    elif change == "no_permit":
        permit.unlink()
    elif change == "extra_hours":
        write(permit, dict(schema.read(permit), max_card_hours=6))
    else:
        assert handoff.advance(**cfg)["state"] == "awaiting_tune"
        deliver(cfg, "tune", middle["reports"])
        assert handoff.advance(**cfg)["state"] == "awaiting_study"
        old, now = schema.read(middle["args"][2]), schema.read(last["args"][2])
        if change == "registration":
            now["registration_sha256"] = old["registration_sha256"]
        else:
            # 落选树也占一次训练。即便不进入判定期，也不允许重报其已结算启动。
            target = next(j for j in middle["graph"]["jobs"] if j["arm"] == "history_63")
            item = next(j for j in now["jobs"] if j["fingerprint"] == target["fingerprint"])
            item["record_sha256"] = old["jobs"][0]["record_sha256"]
            with pytest.raises(schema.Blocked):
                frozen_control.check_retraining(old, now)
        deliver(cfg, "study", now)
    with pytest.raises((schema.Blocked, OSError)):
        handoff.advance(**cfg)
    assert not cfg["ledger"].exists() and not (cfg["work"] / "packet.json").exists()
