"""首轮草案只用开发回执和训练留出汇总，故意违规时不能产生调度授权。"""

import os
from pathlib import Path
import shutil

import pytest

from rsi import first_round as first, guard, schema, windows


def evidence():
    return dict(dataset="yambda_5b", task="drop_50", complete_weeks=list(range(32)), data_version="example",
                negatives_observable=True, available_at={str(i): i + 4 for i in (11, 13, 15, 17, 19)})


def catalog(root):
    value = windows.verify(evidence())
    items = []
    for week in value["windows"]:
        end = week["feature_end"]
        anchor = first.DEVELOPMENT[end][0]
        folder = root / anchor
        training = week["use"] == "training"
        name = "yambda_5b/" + anchor
        task = dict(name="drop_50", available_at=end+4, label_start=end+1, label_end=end+4)
        schema.save(folder / "meta.json", dict(contract_version="1.1", schema_version="panel-2",
                    dataset="yambda_5b", anchor=anchor, n_periods=12, feature_start=end-11, feature_end=end,
                    period_unit="week", tasks=[task], static=[],
                    columns=[dict(name=f"c_{i:03}", kind="numeric", transform="log1p") for i in range(3)]))
        schema.save(folder / "features/part.parquet", b"synthetic-feature")
        schema.save(folder / ("labels.parquet" if training else "eval_users/drop_50.parquet"), b"synthetic-data")
        role = "train" if training else "inference"
        files = {p.relative_to(folder).as_posix(): schema.file_hash(p) for p in folder.rglob("*") if p.is_file()}
        receipt = dict(validated=name, files=files, role=role)
        schema.save(folder / "receipt.json", receipt)
        items.append(dict(anchor=anchor, feature_end=end, role=role, view_sha256=schema.digest(receipt),
                          eval_users_sha256=None if training else schema.digest([name])))
    return dict(evidence_sha256=value["evidence_sha256"], views=items)


@pytest.fixture
def setup(tmp_path):
    root = tmp_path.resolve() / "inputs"
    return dict(code=guard.SOURCE, round_id="round-one", max_card_hours=3, views=root,
                evidence=evidence(), catalog=catalog(root))


def test_never_read_labels_or_raw(tmp_path, setup, monkeypatch):
    original = Path.open

    def no_label(self, *args, **kwargs):
        assert "labels" not in self.name and self.name != "test.parquet"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_label)
    plan = first.propose(**setup)
    assert plan["state"] == "draft" and not plan["training_authorized"] and not plan["registrable"]
    assert plan["primary"] == "joint_E" and plan["ablation"] == "joint_J"
    assert [p["feature_end"] for p in plan["inputs"]] == [11, 13, 15, 17, 19, 23, 27]
    assert all(p["eval_users"] is None for p in plan["inputs"][:5])
    assert [p["eval_users"] for p in plan["inputs"][5:]] == [schema.digest(["yambda_5b/J1"]),
                                                           schema.digest(["yambda_5b/J2"])]
    assert plan["objective"]["check_fusion"] is False
    assert plan["tree_search"]["trials"] == 24 and len(plan["tree_search"]["grid"]) == 8
    assert plan["objective"]["required_references"] == ["frozen", "same_input"]
    assert all(v["recipe_sha256"] == schema.digest(v["recipe"]) for v in plan["tree_search"]["grid"])


@pytest.mark.parametrize("bad", ["alias", "undisclosed", "roster", "time", "version", "early", "missing",
                                  "role", "swap", "lock", "scope", "view_hash", "duplicate"])
def test_unapproved_before_any_open(bad, setup, monkeypatch):
    info = setup["catalog"]
    inputs = info["views"]
    if bad == "alias":
        inputs[-1]["anchor"] = "../J2"
    elif bad == "undisclosed":
        inputs[0]["eval_users_sha256"] = "c"*64
    elif bad == "roster":
        inputs[-1]["eval_users_sha256"] = None
    elif bad == "time":
        inputs[3]["feature_end"] = 23
    elif bad == "version":
        setup["evidence"]["data_version"] = "two"
    elif bad == "early":
        setup["evidence"]["available_at"]["19"] = 24
    elif bad == "missing":
        inputs.pop()
    elif bad == "role":
        inputs[-2]["role"] = "train"
    elif bad == "swap":
        inputs[-1], inputs[-2] = inputs[-2], inputs[-1]
    elif bad == "lock":
        inputs[-1]["anchor"] = "A04"
    elif bad == "scope":
        info["locked"] = "omitted"
    elif bad == "view_hash":
        inputs[-1]["view_sha256"] = ""
    else:
        inputs[-2] = inputs[-1]
    monkeypatch.setattr(guard, "panel_spec", lambda *a, **k: pytest.fail("访问了未授权目录"))
    with pytest.raises(schema.Blocked):
        first.propose(**setup)


@pytest.mark.parametrize("attack", ["unknown", "rate", "digest", "roster", "late", "label", "layout", "version",
                                     "fit", "change_files", "receipt_link", "unlisted_directory", "hidden", "duration"])
def test_projection_rejected_even_if_owner_updated_digest(setup, attack):
    item = setup["catalog"]["views"][-1]
    folder = setup["views"] / item["anchor"]
    meta = schema.read(folder / "meta.json")
    if attack == "label":
        schema.save(folder / "labels.parquet", b"forbidden")
    elif attack == "unknown":
        meta["unexpected"] = 12
    elif attack == "rate":
        meta["tasks"][0]["positive_rate"] = 0.5
    elif attack == "digest":
        meta["columns"][0]["test_labels"] = {"n": 2}
    elif attack == "roster":
        meta["tasks"][0]["eval_users"] = {"sha256": "7"*64}
    elif attack == "late":
        meta["tasks"][0]["label_start"] += 1
    elif attack == "layout":
        meta["columns"][2]["name"] = "c_009"
    elif attack == "version":
        meta["schema_version"] = "panel-1"
    elif attack == "fit":
        meta["fitted"] = [dict(name="later", max_period=28)]
    elif attack == "duration":
        meta["n_periods"] = 12.0
    elif attack == "hidden":
        meta["tasks"][0]["excluded_positives"] = 1
    elif attack == "change_files":
        (folder / "features/part.parquet").write_bytes(b"changed")
    elif attack == "unlisted_directory":
        (folder / "leak").mkdir()
    schema.save(folder / "meta.json", meta, replace=True)
    receipt = schema.read(folder / "receipt.json")
    receipt["files"]["meta.json"] = schema.file_hash(folder / "meta.json")
    schema.save(folder / "receipt.json", receipt, replace=True)
    item["view_sha256"] = schema.digest(receipt)
    if attack == "receipt_link":
        os.link(folder / "receipt.json", setup["views"] / "outside")
    with pytest.raises(schema.Blocked):
        first.propose(**setup)


def reports(plan):
    rows = []
    for row in plan["tree_search"]["grid"]:
        for seed in plan["seeds"]:
            name = row["arm"] + "_" + str(seed)
            rows.append(dict(run_id=name, arm=row["arm"], seed=seed, recipe_sha256=row["recipe_sha256"],
                             val_auc=0.65, record_sha256=schema.digest(name), population_sha256="b"*64,
                             validation_sha256="a"*64))
    return dict(proposal_sha256=schema.digest(plan), split="train_holdout", anchor_end=19,
                validation_sha256="a"*64, trials=rows)


@pytest.mark.parametrize("field,value", [
    ("conflicts_with", []), ("justification", None), ("cited_analyses", ["不存在的复核"]),
])
def test_prior_must_match_even_if_proposal_digest_rebuilt(setup, field, value):
    proposal = first.propose(**setup)
    proposal["prior"]["priors_check"][field] = value
    with pytest.raises(schema.Blocked, match="06§0"):
        first.nominate(proposal, reports(proposal))


def test_independent_requests_and_stable_ties(setup):
    proposal = first.propose(**setup)
    rows = reports(proposal)
    original = first.nominate(proposal, rows)
    rows["trials"].reverse()
    result = first.nominate(proposal, rows)
    assert result == original
    assert result["selection"] == "history_31"
    rows["trials"][0]["val_auc"] = 0.8
    changed = first.nominate(proposal, rows)
    assert changed["selection"] == "qualified_statistics_63"
    assert len({q["question_id"] for q in changed["requests"]}) == 2
    assert [q["reference"] for q in changed["requests"]] == ["frozen", "same_input"]
    assert not changed["registrable"] and not changed["training_authorized"]


@pytest.mark.parametrize("bad", ["time", "test", "extra", "partial", "same_run", "fake_seed", "duplicate_seed",
                                  "bad_hash", "other_plan", "users", "holdout", "nan", "huge", "reuse", "plan_only"])
def test_training_only_selection(setup, bad):
    proposal = first.propose(**setup)
    rows = reports(proposal)
    first_row, last = rows["trials"][0], rows["trials"][-1]
    if bad == "time":
        rows["anchor_end"] = 23
    elif bad == "test":
        rows["split"] = "test"
    elif bad == "extra":
        first_row["test_auc"] = 1
    elif bad == "partial":
        rows["trials"].pop()
    elif bad == "same_run":
        first_row["run_id"] = last["run_id"]
    elif bad == "fake_seed":
        first_row["seed"] = True
    elif bad == "duplicate_seed":
        first_row["seed"] = 29
    elif bad == "bad_hash":
        last["recipe_sha256"] = "1"*64
    elif bad == "other_plan":
        proposal["max_card_hours"] += 1
    elif bad == "users":
        last["population_sha256"] = "2"*64
    elif bad == "holdout":
        last["validation_sha256"] = "0"*64
    elif bad == "nan":
        last["val_auc"] = float("nan")
    elif bad == "huge":
        last["val_auc"] = 10**350
    elif bad == "reuse":
        last["record_sha256"] = first_row["record_sha256"]
    else:
        proposal["inputs"] = None
    with pytest.raises(schema.Blocked):
        first.nominate(proposal, rows)


def test_cli_draft_cannot_become_permission(tmp_path, capsys):
    root = tmp_path.resolve()
    path = root / "one.json"
    cmd = ["--round-id", "first", "--max-card-hours", "3", "--out", str(path)]
    assert first.main(cmd) == first.main(cmd) == 0
    plan = schema.read(path)["proposal"]
    assert not plan["inputs"] and plan["coverage_sha256"] is None and not plan["training_authorized"]
    old = path.read_bytes()
    assert first.main([*cmd, "--max-card-hours", "4"]) == 2
    assert first.main([*cmd, "--max-card-hours", "0"]) == 2
    assert first.main([*cmd, "--max-card-hours", "nan"]) == 2
    assert first.main([*cmd, "--out", str(guard.SOURCE / "bad.json")]) == 2
    assert path.read_bytes() == old and "拒绝" in capsys.readouterr().err


def test_changed_ablation_or_tree_requires_another_plan(tmp_path):
    recipes = tmp_path / "recipes"
    shutil.copytree(guard.SOURCE / "recipes", recipes)
    source = recipes / "joint_J.json"
    value = schema.read(source)
    value["model"]["dropout"] = 0.15
    schema.save(source, value, replace=True)
    with pytest.raises(schema.Blocked):
        first._network_pair(recipes)
    tree = recipes / "tree_history.json"
    value = schema.read(tree)
    value.update(early_stopping=True)
    schema.save(tree, value, replace=True)
    with pytest.raises(schema.Blocked):
        first._grid(recipes)
