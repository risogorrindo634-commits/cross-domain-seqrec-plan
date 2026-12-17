"""M9 §10、04 §3：准备端范围、原有输入、共同列和首周标签日期均须复核。"""

from pathlib import Path
import shutil

import pytest

from rsi import followup, followup_inputs as binding, guard, notes, schema, space, study
from test_m9_feedback import _paths, packet
from test_m9_projections import _study_params


def _receipt(path):
    files = {p.relative_to(path).as_posix(): schema.file_hash(p) for p in path.rglob("*")
             if p.is_file() and p.name != "receipt.json"}
    updated = dict(schema.read(path / "receipt.json"), files=files)
    schema.save(path / "receipt.json", updated, replace=True)
    return schema.digest(updated)


def _catalog(matrix, params):
    root, windows = params["views"], []
    for row in params["catalog"]["views"]:
        if len(row["tasks"]) > 1:
            continue
        anchor, train = row["anchor"], row["role"] == "train"
        entries = {}
        for name in ([anchor, "tasks11-" + anchor] if train else [anchor]):
            src = root / name
            entries[name] = schema.digest(schema.read(src / "receipt.json"))
            slim = root / ("slim-" + name)
            shutil.copytree(src, slim)
            meta = schema.read(slim / "meta.json")
            meta.update(columns=meta["columns"][:311], fitted=[])
            schema.save(slim / "meta.json", meta, replace=True)
            schema.save(slim / "features/part.parquet", b"slim" + anchor.encode(), replace=True)
            entries[slim.name] = _receipt(slim)
        if train:
            dest = root / ("tasks19-" + anchor)
            shutil.copytree(root / ("tasks11-" + anchor), dest)
            meta = schema.read(dest / "meta.json")
            end = meta["feature_end"] + 1
            meta["tasks"].extend(dict(name=t, label_start=end, label_end=end, available_at=end)
                                 for t in space.WEEK_TARGETS)
            schema.save(dest / "meta.json", meta, replace=True)
            schema.save(dest / "labels.parquet", b"projected", replace=True)
            entries[dest.name] = _receipt(dest)
        windows.append(dict(anchor=anchor, views=entries, rows_identical=True, common_columns=311,
                            same_primary=True, same_auxiliary=True if train else None,
                            eval_users_sha256=row["eval_users_sha256"]))
    return dict(schema_version="m9-followup-catalog-v1", scope=matrix["scope"], matrix_sha256=schema.digest(matrix),
                evidence_sha256=schema.digest(params["evidence"]), item_sha256="d"*64, windows=windows)


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    base = tmp_path_factory.mktemp("feedback-projections").resolve()
    _, params, reports = _study_params(base)
    g = study.build(**params, reports=reports)
    original = _paths(base, (g, packet(g)))
    notes.stamp(*original)
    args = (guard.SOURCE, *original)
    m = followup.propose(*args)
    schema.save(base / "catalog.json", _catalog(m, params))
    schema.save(base / "evidence.json", params["evidence"])
    return args, dict(evidence=base / "evidence.json", catalog=base / "catalog.json",
                      catalog_sha256=schema.file_hash(base / "catalog.json"), views=params["views"])


def test_bind_without_opening_any_labels(fixture, monkeypatch):
    args, options = fixture
    original = Path.open

    def restricted(self, *a, **kw):
        if self.name == "labels.parquet":
            raise AssertionError("01§8：编排器不能读取监督文件")
        return original(self, *a, **kw)
    monkeypatch.setattr(Path, "open", restricted)
    value = binding.prepare(*args, **options)
    matrix = followup.propose(*args)
    assert value["matrix_sha256"] == schema.digest(matrix)
    assert not value["training_authorized"] and not value["promoted"] and not value["registrable"]
    assert len(value["bindings"]) == 9 and value["item_sha256"] == "d"*64
    assert value["inputs_sha256"] == schema.digest({k: v for k, v in value.items() if k != "inputs_sha256"})
    for name, spec in matrix["arms"].items():
        width, n = str(spec["columns"]), str(spec["n_tasks"])
        result = value["bindings"][name]
        assert result["recipe_sha256"] == spec["recipe_sha256"]
        assert result["train"] == [r["view_sha256"] for r in value["train"][width][n]]
        assert result["inference"] == [r["view_sha256"] for r in value["evaluation"][width]]
        assert (len(result["train"]), len(result["inference"])) == (5, 2)
    assert value["bindings"]["full"]["inference"] != value["bindings"]["no-items"]["inference"]
    assert value["bindings"]["full"]["inference"] == value["bindings"]["week-auxiliary"]["inference"]
    assert all(x["auxiliary"][space.WEEK_TARGETS[-1]] == x["feature_end"] + 1
               for x in value["train"]["346"]["19"])


@pytest.mark.parametrize("field,value", [
    ("scope", "development"), ("matrix_sha256", "a"*64), ("evidence_sha256", "b"*64), ("item_sha256", "c"*64),
    ("0.eval_users_sha256", "f"*64), ("0.rows_identical", False), ("0.same_primary", False), ("0.same_auxiliary", 1),
    ("0.anchor", "A04"), ("0.common_columns", 346), ("0.common_columns", 311.0), ("0.positives", 1),
    ("6.eval_users_sha256", "c"*64), ("6.eval_users_sha256", None), ("6.same_auxiliary", True),
    ("0.views.tasks4-A01", "e"*64), ("6.views.tasks19-A03", "d"*64), ("0.views.A01", "0"*64),
    ("missing", None), ("order", None), ("period", None), ("unsigned", None),
])
def test_untrusted_catalog(fixture, tmp_path, field, value):
    args, options = fixture
    c = schema.read(options["catalog"])
    if field == "missing":
        del c["windows"][0]["views"]["slim-A01"]
    elif field == "order":
        c["windows"].reverse()
    elif field == "period":
        c["windows"].pop()
    elif field != "unsigned":
        target, keys = c, field.split(".")
        for key in keys[:-1]:
            target = target["windows"][int(key)] if key.isdigit() else target[key]
        target[keys[-1]] = value
    path = tmp_path.resolve() / "modified.json"
    schema.save(path, c)
    checksum = schema.file_hash(path) if field != "unsigned" else "0"*64
    with pytest.raises(schema.Blocked):
        binding.prepare(*args, **dict(options, catalog=path, catalog_sha256=checksum))


@pytest.mark.parametrize("change", ["week", "order", "metadata", "columns", "fitted", "slim", "feature", "time",
                                    "extra", "physical", "split", "parent", "output", "link", "hardlink"])
def test_remanifested_projection(fixture, tmp_path, change):
    args, options = fixture
    c = schema.read(options["catalog"])
    root = tmp_path.resolve() / "visible"
    shutil.copytree(options["views"], root)
    row = c["windows"][0]
    name = "tasks19-A01"
    if change in ("columns", "slim", "fitted", "metadata", "physical"):
        name = "slim-A01"
    if change == "split":
        name = "slim-tasks11-A01"
    if change == "parent":
        name = "tasks11-A01"
    if change == "output":
        row = c["windows"][-1]
        name = row["anchor"]
    view = root / name
    meta = schema.read(view / "meta.json")
    if change == "week":
        meta["tasks"][-1]["available_at"] += 3
    elif change == "order":
        meta["tasks"][-2:] = reversed(meta["tasks"][-2:])
    elif change == "metadata":
        meta["columns"][0]["group"] = "不一致"
    elif change == "columns":
        meta["columns"].pop()
    elif change == "fitted":
        meta["fitted"] = schema.read(root / "A01/meta.json")["fitted"]
    elif change == "slim":
        meta["columns"] = schema.read(root / "A01/meta.json")["columns"]
    elif change in ("feature", "physical", "output"):
        (view / "features/part.parquet").write_bytes(b"change")
    elif change == "time":
        meta["feature_end"] += 1
    elif change == "extra":
        meta["tasks"][-1]["positive_rate"] = 0.9
    elif change == "split":
        (view / "test_labels.parquet").write_bytes(b"bad")
    elif change == "parent":
        (view / "labels.parquet").write_bytes(b"updated")
    elif change in ("link", "hardlink"):
        f = view / "features/part.parquet"
        f.unlink()
        if change == "link":
            f.symlink_to(root / "A01/features/part.parquet")
            with pytest.raises(schema.Blocked):
                binding.prepare(*args, **dict(options, views=root))
            return
        f.hardlink_to(root / "A01/features/part.parquet")
    schema.save(view / "meta.json", meta, replace=True)
    row["views"][name] = _receipt(view)
    p = tmp_path.resolve() / "catalog.json"
    schema.save(p, c)
    with pytest.raises(schema.Blocked):
        binding.prepare(*args, **dict(options, catalog=p, catalog_sha256=schema.file_hash(p), views=root))


def test_cli_replay_and_isolation(fixture, tmp_path):
    args, opts = fixture
    cli = ["--code-root", args[0], "--graph", args[1], "--packet", args[2], "--packet-sha256", args[3],
           "--ledger-root", args[4], "--views", opts["views"], "--catalog", opts["catalog"],
           "--catalog-sha256", opts["catalog_sha256"], "--evidence", opts["evidence"]]
    cli = list(map(str, cli))
    out = tmp_path.resolve() / "inputs.json"
    assert binding.main([*cli, "--out", str(out)]) == 0
    before = out.stat().st_mtime_ns
    assert binding.main([*cli, "--verify", str(out)]) == binding.main([*cli, "--out", str(out)]) == 0
    assert out.stat().st_mtime_ns == before
    assert binding.main([*cli, "--out", str(opts["views"] / "new.json")]) == 2
    out.write_bytes(b"{}")
    assert binding.main([*cli, "--verify", str(out)]) == binding.main([*cli, "--out", str(out)]) == 2
    assert out.read_bytes() == b"{}"
