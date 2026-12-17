"""03 §5：VQ 消融只导出固定对照，不允许注入其他超参、手改配方或移动比较窗。"""

from copy import deepcopy
import json
import os

import pytest

from model.config import parse_recipe
from panel_io.repertoire import TASKS
from rsi import guard, schema, space, windows

REFERENCE = guard.SOURCE / "recipes/joint_VQ.json"


def _vq():
    return schema.read(REFERENCE)


@pytest.mark.parametrize("profile,ends,evals", [
    ("historical", [11, 13, 15], [19, 27]),
    ("three", [11, 13, 15], [19, 23]),
    ("five", [11, 13, 15, 17, 19], [23, 27]),
])
def test_matrix(tmp_path, capsys, profile, ends, evals):
    output = tmp_path.resolve() / "matrix"
    argv = ["--reference", str(REFERENCE), "--profile", profile]
    assert space.main([*argv, "--out", str(output)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert space.main([*argv, "--verify", str(output)]) == 0
    assert result == json.loads(capsys.readouterr().out)
    data = schema.read(output / "matrix.json")
    assert result["matrix_sha256"] == schema.digest(data)
    assert data == space.matrix(_vq(), profile)
    assert data["source_recipe_sha256"] == schema.digest(_vq())
    assert data["state"] == "draft" and not data["training_authorized"] and not data["registrable"]
    assert data["protocol"]["seeds"] == [17, 29, 43] and not data["protocol"]["check_fusion"]
    assert data["trials"] == 18 and data["predictions"] == 36
    assert data["schedule"]["training_ends"] == ends and data["schedule"]["judgement_ends"] == evals
    assert {a["recipe_sha256"] for a in data["arms"].values()} == {
        p.stem for p in (output / "recipes/auto").glob("*.json")}
    assert len({a["recipe_sha256"] for a in data["arms"].values()}) == len(data["arms"]) == 6
    assert data["disclosures"] and len(data["comparisons"]) == 7
    arms = data["arms"]
    for a in arms.values():
        obj = schema.read(output / f"recipes/auto/{a['recipe_sha256']}.json")
        cfg = parse_recipe(obj, path=None, tasks=("drop_50",))
        assert cfg.sha256 == a["recipe_sha256"] and obj == a["recipe"]
        assert cfg.model.tasks == TASKS[:a["n_tasks"]] and cfg.model.moe is a["moe"]
        assert cfg.model.repertoire_train_ends == tuple(ends)
        assert cfg.train.ema_samples == 466000 and cfg.train.epochs == 10
    seen = set()
    for edge in data["comparisons"]:
        a, b = [arms[edge[k]] for k in ("reference", "candidate")]
        assert edge["comparison_id"] not in seen
        seen.add(edge["comparison_id"])
        left, right = deepcopy(a["recipe"]), deepcopy(b["recipe"])
        if edge["factor"] == "moe":
            assert not a["moe"] and b["moe"]
            left["model"]["moe"] = True
        else:
            assert edge["factor"] == "supervision" and a["n_tasks"] == 1 and b["n_tasks"] in (4, 11)
            for k in ("tasks", "ordinal"):
                left["model"][k] = right["model"][k]
            left["train"]["aux_weight"] = right["train"]["aux_weight"]
        assert left == right


def test_three_anchors_cannot_move():
    brief = dict(dataset="yambda_5b", task="drop_50", data_version="synthetic", negatives_observable=True,
                 complete_weeks=list(range(28)), available_at={"11": 15, "13": 17, "15": 19})
    with pytest.raises(schema.Blocked):
        windows.verify(brief, profile="historical")
    short = windows.verify(brief, profile="three")
    long = windows.verify(dict(brief, complete_weeks=list(range(32))), profile="historical")
    assert short["plan_sha256"] != long["plan_sha256"]
    assert long["windows"][-1]["label_end"] == 31
    old, new = (space.matrix(_vq(), profile) for profile in ("historical", "three"))
    assert old["arms"] == new["arms"]
    assert not {e["comparison_id"] for e in old["comparisons"]} & {e["comparison_id"] for e in new["comparisons"]}


@pytest.mark.parametrize("section,key,val", [
    (None, "note", "另一配置"), (None, "name", "alias"), (None, "fusion", True),
    ("model", "n_layers", 2), ("model", "tasks", list(TASKS[::-1])), ("model", "moe", 1),
    ("model", "taste", "masked"), ("model", "readout", "new"),
    ("train", "teacher", "tree"), ("train", "early_stop", False), ("train", "ema_samples", 0),
    ("train", "init_groups", ["norm"]), ("train", "lr", 0.01),
])
def test_cannot_edit_base(section, key, val):
    obj = _vq()
    (obj if section is None else obj[section])[key] = val
    with pytest.raises(schema.Blocked):
        space.matrix(obj, "five")


@pytest.mark.parametrize("tasks,moe,ends", [
    (True, True, [11, 13, 15]), (3, True, [11, 13, 15]), (4, 1, [11, 13, 15]),
    (1, False, [11, 13, 15.0]), (11, False, [11, 13, 15, 17]), (11, True, [11, 13, 16]),
])
def test_knobs(tasks, moe, ends):
    with pytest.raises(schema.Blocked):
        space.variant(_vq(), ends, tasks, moe)


@pytest.mark.parametrize("bad", ["recipe", "relink", "symlink", "matrix", "append", "remove", "empty", "other"])
def test_no_repair(tmp_path, bad):
    base = tmp_path.resolve() / "draft"
    space.export(base, REFERENCE, "five")
    f = next((base / "recipes/auto").glob("*.json"))
    if bad == "recipe":
        f.write_bytes(f.read_bytes() + b" ")
    elif bad == "relink":
        os.link(f, tmp_path / "copy")
    elif bad == "symlink":
        f.unlink()
        f.symlink_to(REFERENCE)
    elif bad == "matrix":
        p = base / "matrix.json"
        row = schema.read(p)
        row["protocol"]["check_fusion"] = True
        p.write_bytes(schema.canonical(row) + b"\n")
    elif bad == "append":
        (base / "extras.txt").touch()
    elif bad == "remove":
        f.unlink()
    elif bad == "empty":
        (base / "other").mkdir()
    profile = "three" if bad == "other" else "five"
    assert space.main(["--verify", str(base), "--reference", str(REFERENCE), "--profile", profile]) == 2
    with pytest.raises(schema.Blocked):
        space.export(base, REFERENCE, profile)


def test_writes_separate(tmp_path):
    with pytest.raises(schema.Blocked):
        space.export(guard.SOURCE / "temp-never-written", REFERENCE, "five")
    linked = tmp_path.resolve() / "recipe.json"
    linked.symlink_to(REFERENCE)
    with pytest.raises(schema.Blocked):
        space.export(tmp_path.resolve() / "other", linked, "historical")
    with pytest.raises(schema.Blocked):
        space.matrix(_vq(), "unregistered")
