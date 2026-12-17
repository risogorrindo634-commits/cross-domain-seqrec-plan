"""M9 §10、04 §4：后续假设只能引用已复核的双期反馈，不能继承预算或晋级。"""

from copy import deepcopy

import pytest

from rsi import followup, guard, handoff, notes, schema, study
from test_m9_feedback import _paths, packet
from test_m9_handoff import deliver, prepare, snapshot
from test_m9_projections import _study_params


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    single, multi, reports = _study_params(tmp_path_factory.mktemp("next"))
    result = []
    for params in (single, multi):
        graph = study.build(**params, reports=reports)
        result.append((graph, packet(graph)))
    return result


def record(tmp_path, pair):
    original = _paths(tmp_path, pair)
    notes.stamp(*original)
    return (guard.SOURCE, *original, tmp_path.resolve() / "proposed")


def set_feedback(pair, candidate, factor, verdicts):
    graph, receipt = pair
    found = [q for q in graph["comparisons"] if q["candidate"] == candidate and q["factor"] == factor]
    assert len(found) == len(verdicts) == 2
    by_key = {row["request_sha256"]: row["judgement"] for row in receipt["comparisons"]}
    for row, verdict in zip(found, verdicts, strict=True):
        if verdict == "通过":
            by_key[row["request_sha256"]].update(verdict=verdict, direction="更高",
                                               mean_d_auc=0.007, mean_d_ap=0.002)


YES = ["通过", "通过"]
ONE = ["通过", "证据不足"]


@pytest.mark.parametrize("expanded,expert,supervision,route,topic", [
    (False, YES, None, "experts", "vq"), (False, ONE, None, "shared", "vq"),
    (True, YES, YES, "experts", "seven_day"), (True, YES, ONE, "experts", "item_ema"),
    (True, ONE, YES, "shared", "seven_day"), (True, ONE, ONE, "shared", "item_ema"),
    (True, ONE[::-1], ONE[::-1], "shared", "item_ema"),
])
def test_prioritization_and_audit_trail(source, tmp_path, expanded, expert, supervision, route, topic):
    pair = deepcopy(source[int(expanded)])
    set_feedback(pair, "tasks11-experts" if expanded else "joint_E", "moe", expert)
    if expanded:
        # 故意让另一种路由展示更好的证据，不能拿来替换本路由的同任务配对。
        set_feedback(pair, "joint_E", "moe", YES)
        set_feedback(pair, "tasks11-" + ("shared" if route == "experts" else "experts"), "supervision", YES)
        set_feedback(pair, "tasks11-" + route, "supervision", supervision)
    pair[1]["comparisons"].reverse()
    args = record(tmp_path, pair)
    result = followup.prepare(*args)
    matrix = schema.read(args[-1] / "matrix.json")
    decision = matrix["decision"]
    assert result["matrix_sha256"] == schema.digest(matrix)
    assert decision["order"][0] == topic and decision["routing"] == route
    assert not decision["changed_baseline"] and not decision["promoted"]
    assert len(decision["used"]) == (4 if expanded else 2)
    for row in decision["used"]:
        request = next(q for q in pair[0]["comparisons"] if q["request_sha256"] == row["request_sha256"])
        assert row["eval_users_sha256"] == request["eval_users_sha256"] and row["panel"] == request["panel"]
    assert set(matrix["order"]) == set(matrix["arms"]) == set(decision["affected_candidates"])
    assert len(matrix["order"]) == result["arms"] == (9 if expanded else 6)
    assert result["comparisons"] == (11 if expanded else 7)
    assert matrix["allocation"] is None and matrix["training_authorized"] is matrix["promoted"] is False
    assert not matrix["registrable"] and matrix["scope"] == "synthetic"
    assert matrix["source"]["usage"] == pair[1]["usage"] and matrix["source"]["packet_sha256"] == args[3]
    assert matrix["source"]["registration_sha256"] == pair[1]["registration_sha256"]
    assert matrix["source"]["graph_sha256"] == pair[0]["graph_sha256"]
    assert matrix["trials"] == result["arms"] * 3 and matrix["predictions"] == matrix["trials"] * 2
    if expanded:
        assert matrix["order"][2].startswith("week-") == (topic == "seven_day")
        assert all(arm["moe"] == (route == "experts") for arm in matrix["arms"].values())
    else:
        assert all(name.endswith(route) for name in matrix["order"][:3])
    before = snapshot(tmp_path)
    assert followup.prepare(*args, check_only=True) == result == followup.prepare(*args)
    assert snapshot(tmp_path) == before


def test_real_recipes_and_factor_pairs(source, tmp_path):
    from model.config import parse_recipe
    from model.repertoire_layout import WEEK_TASKS

    graph, payload = deepcopy(source[1])
    payload["scope"] = "development"
    args = record(tmp_path, (graph, payload))
    followup.prepare(*args)
    plan = schema.read(args[-1] / "matrix.json")
    arms = plan["arms"]
    assert plan["scope"] == "development" and plan["required_tree_widths"] == [311, 346]
    assert set(plan["priors"]) == {"supervision", "seven_day", "ema", "item_quality"}
    assert plan["priors"]["seven_day"]["priors_check"]["conflicts_with"]
    assert len({p["comparison_id"] for p in plan["comparisons"]}) == 11
    for name, arm in arms.items():
        raw = schema.read(args[-1] / "recipes/auto" / (arm["recipe_sha256"] + ".json"))
        assert raw == arm["recipe"] and schema.digest(raw) == arm["recipe_sha256"]
        cfg = parse_recipe(raw, path=None, tasks=("drop_50",))
        assert cfg.model.repertoire_train_ends == (11, 13, 15, 17, 19)
        assert len(cfg.model.tasks) == arm["n_tasks"]
        assert (cfg.model.taste == "off") == ("no-items" in name) == (arm["columns"] == 311)
        assert (cfg.train.ema_samples == 0) == ("no-ema" in name)
        if name.startswith("week-"):
            assert cfg.model.tasks == WEEK_TASKS and cfg.model.first_week == name[5:]
        assert not set(raw) - {"name", "train", "model"}
    for edge in plan["comparisons"]:
        a, b = [arms[edge[side]]["recipe"] for side in ("candidate", "reference")]
        changed = {key for part in ("train", "model") for key in a[part].keys() | b[part].keys()
                   if a[part].get(key) != b[part].get(key)}
        if edge["factor"] == "seven_day":
            assert changed in ({"first_week", "tasks"}, {"first_week"})
        else:
            assert changed == {"supervision": {"tasks", "ordinal", "aux_weight"}, "ema": {"ema_samples"},
                               "item_quality": {"taste"}}[edge["factor"]]


@pytest.mark.parametrize("change", ["receipt", "proposal", "note", "ledger", "digest", "future", "reference",
                                    "scope", "missing", "alias", "relink", "unexpected", "empty", "conflict"])
def test_reject_stale_or_untrusted_artifacts(source, tmp_path, change):
    args = list(record(tmp_path, deepcopy(source[1])))
    code, graph, packet_path, key, ledger, out = args
    if change in ("missing", "alias", "relink", "unexpected", "empty", "conflict"):
        followup.prepare(*args)
        path = next((out / "recipes/auto").glob("*.json"))
        if change == "missing":
            path.unlink()
        elif change == "alias":
            (tmp_path / "another").hardlink_to(path)
        elif change == "relink":
            path.unlink()
            path.symlink_to(graph)
        elif change == "unexpected":
            (out / "unexpected").mkdir()
        elif change == "empty":
            (out / "matrix.json").write_text("{}")
        else:
            (out / "matrix.json").unlink()
            path.write_text("{}")
    elif change == "ledger":
        args[-1] = ledger / "new"
    elif change == "note":
        next((ledger / "notes").glob("*.md")).write_text("删掉反例")
    elif change == "proposal":
        graph.write_text("{}")
    elif change == "receipt":
        packet_path.write_text("{}")
    elif change == "digest":
        args[3] = "0" * 64
    elif change == "future":
        next((ledger / "comparisons").rglob("*.json")).write_text("{}")
    elif change == "reference":
        args[0] = tmp_path.resolve() / "wrong-code"
    elif change == "scope":
        args[-1] = packet_path
    with pytest.raises((schema.Blocked, OSError)):
        followup.prepare(*args)


@pytest.mark.parametrize("change", ["roster", "matrix", "question", "recipe"])
def test_same_name_different_provenance(source, tmp_path, change):
    graph, reply = deepcopy(source[1])
    if change == "matrix":
        graph["matrix_sha256"] = "0" * 64
        graph["study_sha256"] = reply["study_sha256"] = schema.digest([
            graph["proposal_sha256"], graph["matrix_sha256"], graph["projection_sha256"]])
    elif change == "recipe":
        next(j for j in graph["jobs"] if j["arm"] == "tasks11-experts")["recipe_sha256"] = "a" * 64
    else:
        q = next(q for q in graph["comparisons"] if q["candidate"] == "tasks11-experts" and q["factor"] == "moe")
        if change == "roster":
            # 包含形状正确但不是摘要的值。不得将其写进反馈使用轨迹。
            for row in graph["comparisons"] + graph["jobs"]:
                if row.get("panel") == q["panel"]:
                    row["eval_users_sha256"] = "x" * 64
        else:
            q["comparison_id"] = "wrong"
    graph["graph_sha256"] = reply["graph_sha256"] = schema.digest({
        k: v for k, v in graph.items() if k != "graph_sha256"})
    with pytest.raises(schema.Blocked):
        followup.prepare(*record(tmp_path, (graph, reply)))


def test_unfinished_recipe_generation_and_cli(source, tmp_path):
    args = record(tmp_path, source[1])
    code, graph, receipt, key, ledger, out = args
    followup.prepare(*args)
    before = snapshot(out)
    (out / "matrix.json").unlink()
    next((out / "recipes/auto").glob("*.json")).unlink()
    base = ["--code-root", str(code), "--graph", str(graph), "--packet", str(receipt),
            "--packet-sha256", key, "--ledger-root", str(ledger)]
    assert followup.main([*base, "--verify", str(out)]) == 2
    assert followup.main([*base, "--out", str(out)]) == 0
    assert followup.main([*base, "--verify", str(out)]) == 0
    assert {k: v[0] for k, v in snapshot(out).items()} == {k: v[0] for k, v in before.items()}


@pytest.mark.parametrize("expanded", [True, False])
def test_only_after_confirmed_response(tmp_path, monkeypatch, expanded):
    paths, reports, feedback = prepare(tmp_path, monkeypatch, expanded)
    out = tmp_path.resolve() / "next"
    assert handoff.advance(**paths, next_out=out)["state"] == "awaiting_tune" and not out.exists()
    deliver(paths, "tune", reports)
    assert handoff.advance(**paths, next_out=out)["state"] == "awaiting_study" and not out.exists()
    deliver(paths, "study", feedback)
    result = handoff.advance(**paths, next_out=out)
    assert result["state"] == "draft_checked" and result["followup"]["arms"] == (9 if expanded else 6)
    snap = snapshot(tmp_path)
    assert result == handoff.advance(**paths, next_out=out)
    assert snapshot(tmp_path) == snap
    for invalid in ("work", "inbox", "ledger", "views"):
        with pytest.raises(schema.Blocked):
            handoff.advance(**paths, next_out=paths[invalid] / "further")
