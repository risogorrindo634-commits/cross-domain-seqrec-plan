"""01§5、§8、§9：VQ 的监督可以变，输入、坐标和主任务不能跟着变。"""

from copy import deepcopy
import os
from pathlib import Path

import pytest

from rsi import artifact_check as audit, first_round, guard, projections, schema, space, windows


def _fixture(base, profile="five"):
    plan = windows.schedule(profile)
    evidence = dict(dataset=plan["dataset"], task=plan["task"], data_version="synthetic",
                    negatives_observable=True, complete_weeks=list(range(plan["required_weeks"])),
                    available_at={str(e): e+4 for e in plan["training_ends"]})
    rows = []
    root = base.resolve() / "visible"
    for period in windows.verify(evidence, profile=profile)["windows"]:
        end = period["feature_end"]
        train = period["use"] == "training"
        role = "train" if train else "inference"
        anchor = first_round.DEVELOPMENT[end][-1]
        for count in ((1, 4, 11) if train else (1,)):
            path = root / (anchor if count == 1 else f"tasks{count}-{anchor}")
            names = list(space.TASKS[:count])
            tasks = []
            for name in names:
                last = end + (1 if name == "silent_1w" else 4)
                tasks.append(dict(name=name, label_start=end+1, label_end=last, available_at=last))
            cols = [dict(name=f"c_{i:03}", kind="numeric",
                         transform="none" if 14 <= i < 56 or i >= 311 else "log1p") for i in range(346)]
            meta = dict(contract_version="1.1", schema_version="panel-2", dataset=plan["dataset"], anchor=anchor,
                        period_unit="week", n_periods=12, feature_start=end-11, feature_end=end,
                        columns=cols, static=[], tasks=tasks,
                        fitted=[dict(name="item_context", max_period=11, sha256="d"*64)])
            schema.save(path / "meta.json", meta)
            schema.save(path / "features/part.parquet", str(end).encode())
            schema.save(path / ("labels.parquet" if train else "eval_users/drop_50.parquet"), bytes(count))
            files = {p.relative_to(path).as_posix(): schema.file_hash(p) for p in path.rglob("*") if p.is_file()}
            receipt = dict(role=role, validated=f"yambda_5b/{anchor}", files=files)
            schema.save(path / "receipt.json", receipt)
            rows.append(dict(anchor=anchor, role=role, feature_end=end, view_sha256=schema.digest(receipt),
                             tasks=names, eval_users_sha256=None if train else schema.digest(anchor)))
    catalog = dict(evidence_sha256=schema.digest(evidence), views=rows)
    return dict(reference=schema.read(guard.SOURCE / "recipes/joint_VQ.json"), catalog=catalog, profile=profile,
                views=root, evidence=evidence)


@pytest.mark.parametrize("profile", ["three", "historical", "five"])
def test_projected_inputs_only(tmp_path, monkeypatch, profile):
    params = _fixture(tmp_path, profile)
    original = Path.open

    def limited(self, *a, **kw):
        assert self.name != "labels.parquet"
        return original(self, *a, **kw)

    monkeypatch.setattr(Path, "open", limited)
    value = projections.bind(**params)
    assert not value["training_authorized"] and not value["registrable"] and value["state"] == "draft"
    assert value["item_sha256"] == "d"*64
    assert [v["feature_end"] for v in value["evaluation"]] == windows.schedule(profile)["judgement_ends"]
    assert value["matrix_sha256"] == schema.digest(space.matrix(params["reference"], profile))
    assert len(value["train"]["1"]) == (5 if profile == "five" else 3)
    for items in zip(*value["train"].values(), strict=True):
        assert len({row["input_sha256"] for row in items}) == 1
        assert len({row["view_sha256"] for row in items}) == 3
        assert [len(row["task_order"]) for row in items] == [1, 4, 11]
        assert items[-1]["auxiliary"]["silent_1w"] == items[0]["feature_end"] + 1


@pytest.mark.parametrize("issue", ["extra", "unknown", "locked", "anchor", "order", "role", "cross",
                                   "time", "count", "hash", "roster", "future", "path", "prediction"])
def test_reject_unapproved_before_any_input(tmp_path, monkeypatch, issue):
    params = _fixture(tmp_path)
    catalog = params["catalog"]
    rows = catalog["views"]
    if issue == "extra":
        catalog["extra"] = []
    elif issue == "unknown":
        rows[-1]["unregistered"] = 1
    elif issue == "locked":
        rows[-1]["anchor"] = "A04"
    elif issue == "anchor":
        rows[-2]["anchor"] = "R17"
    elif issue == "order":
        rows[1]["tasks"][1:] = reversed(rows[1]["tasks"][1:])
    elif issue == "role":
        rows[-2]["role"] = "train"
    elif issue == "cross":
        rows[2], rows[3] = rows[3], rows[2]
    elif issue == "time":
        rows[-2]["feature_end"] = 23.0
    elif issue == "count":
        rows.pop()
    elif issue == "hash":
        rows[1]["view_sha256"] = "x"
    elif issue == "roster":
        rows[1]["eval_users_sha256"] = "d"*64
    elif issue == "future":
        params["evidence"]["available_at"]["19"] = 24
    elif issue == "path":
        rows[1]["anchor"] = "../A01"
    else:
        rows[-1]["tasks"] = list(space.TASKS)
    monkeypatch.setattr(guard, "panel_spec", lambda *a, **kw: pytest.fail("01§5：不得访问越界输入"))
    with pytest.raises(schema.Blocked):
        projections.bind(**params)


@pytest.mark.parametrize("issue", ["alias", "feature", "coord", "coord_time", "task", "week", "column",
                                   "period", "rate", "static", "earlier", "cutoff", "delay", "legacy", "label",
                                   "receipt", "hidden", "labels_alias", "changed"])
def test_reject_altered_projection(tmp_path, issue, monkeypatch):
    params = _fixture(tmp_path)
    row = params["catalog"]["views"][2]
    folder = params["views"] / "tasks11-A01"
    meta = schema.read(folder / "meta.json")
    feat = folder / "features/part.parquet"
    if issue == "alias":
        os.link(feat, tmp_path / "alias")
    elif issue == "labels_alias":
        os.link(folder / "labels.parquet", tmp_path / "alias")
    elif issue == "feature":
        feat.write_bytes(b"something different")
    elif issue == "coord":
        meta["fitted"][0]["sha256"] = "3"*64
    elif issue == "coord_time":
        meta["fitted"][0]["max_period"] = 10
    elif issue == "task":
        meta["tasks"][4:6] = reversed(meta["tasks"][4:6])
    elif issue == "week":
        meta["tasks"][1]["available_at"] += 1
    elif issue == "column":
        meta["columns"][311]["transform"] = "log1p"
    elif issue == "period":
        meta["period_unit"] = "day"
    elif issue == "rate":
        meta["tasks"][4]["positive_rate"] = 0.5
    elif issue == "static":
        meta["static"] = [dict(name="sid", available_at=10)]
        schema.save(folder / "static.parquet", b"static")
    elif issue == "earlier":
        meta["feature_start"] -= 1
        meta["feature_end"] -= 1
    elif issue == "cutoff":
        meta["tasks"][-1]["available_at"] += 1
    elif issue == "delay":
        params["evidence"]["available_at"]["11"] = 16
        params["catalog"]["evidence_sha256"] = schema.digest(params["evidence"])
    elif issue == "legacy":
        meta["contract_version"] = "0.4"
    elif issue == "label":
        schema.save(params["views"] / "A03/labels.parquet", b"bad")
    elif issue == "hidden":
        meta["columns"][0]["group"] = "another"
    elif issue == "changed":
        original = projections.read

        def altered(path):
            return dict(original(path), anchor="A04")

        monkeypatch.setattr(projections, "read", altered)
    schema.save(folder / "meta.json", meta, replace=True)
    receipt = schema.read(folder / "receipt.json")
    receipt["files"] = {p.relative_to(folder).as_posix(): schema.file_hash(p) for p in folder.rglob("*")
                        if p.is_file() and p.name != "receipt.json"}
    schema.save(folder / "receipt.json", receipt, replace=True)
    row["view_sha256"] = "0"*64 if issue == "receipt" else schema.digest(receipt)
    with pytest.raises(schema.Blocked):
        projections.bind(**params)


def test_anchor_consistency_across_all_projections(tmp_path):
    params = _fixture(tmp_path)
    root = params["views"]
    with pytest.raises(schema.Blocked):
        guard.panel_spec(root, "yambda_5b/A01", "train", "drop_50", projected_tasks=[])
    for order in (["drop_50", "drop_50"], ["silent_1w"], list(space.TASKS)):
        with pytest.raises(schema.Blocked):
            guard.panel_spec(root, "yambda_5b/A03", "inference", "drop_50", projected_tasks=order)
    data = projections.bind(**params)
    views = schema.decode(schema.canonical(data["train"]["11"]))
    mounts = audit._mounts(views, "drop_50", "train")
    assert [m["reads"] for m in mounts[:12]] == ["features", *("labels:"+s for s in space.TASKS)]
    assert mounts[2]["cutoff"] == 12
    with pytest.raises(schema.Blocked):
        audit._mounts(views, "drop_50", "inference")
    recipe = dict(model=dict(tasks=list(space.TASKS)))
    report = dict(task="drop_50", anchors=[dict(cutoff=x["available_at"], auxiliary=list(space.TASKS[1:]))
                                         for x in views])
    audit._projected_heads(views, report, recipe)
    for field in ("task_order", "auxiliary", "available_at"):
        bad = deepcopy(views)
        if field == "task_order":
            bad[0][field] = list(space.TASKS[:4])
        elif field == "auxiliary":
            bad[0][field]["silent_1w"] = 16
        else:
            bad[0][field] = 13
        with pytest.raises(schema.Blocked):
            audit._mounts(bad, "drop_50", "train")
    report["anchors"][0]["auxiliary"].reverse()
    with pytest.raises(schema.Blocked):
        audit._projected_heads(views, report, recipe)


def test_cli_never_authorizes_or_overwrites_inputs(tmp_path):
    params = _fixture(tmp_path)
    base = tmp_path.resolve()
    argv = ["--profile", "five", "--reference", str(guard.SOURCE / "recipes/joint_VQ.json"),
            "--views", str(params["views"])]
    for k in ("catalog", "evidence"):
        schema.save(base / k, params[k])
        argv.extend(("--"+k, str(base / k)))
    cli = argv + ["--out", str(base / "output")]
    assert projections.main(cli) == projections.main(cli) == 0
    assert schema.read(base / "output") == projections.bind(**params)
    for bad in (params["views"] / "extra", base / "catalog", base / "evidence", base):
        assert projections.main(argv + ["--out", str(bad)]) == 2
