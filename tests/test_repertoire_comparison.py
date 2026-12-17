"""用真实的合成面板验证三窗树、批次补位、冻结产物和训练侧成对评估。"""

from copy import deepcopy
from dataclasses import replace
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("torch")
pytest.importorskip("safetensors")
if importlib.util.find_spec("lightgbm") is None:
    pytest.skip("03 §2：缺少树基线依赖", allow_module_level=True)

import train
from adapters.panels import build
from adapters.yambda import aggregate, WEEK
from gbdt import repertoire as trees
from ledger.usage import UsageLedger
from panel_io.meta import PanelMeta
from panel_io.repertoire import INTERVAL_FIELDS, INTERVAL_WIDTH, TRAIN_ENDS, WIDTH
from panel_io.views import verify_view
from m8_replay import parallel, repertoire as audit
from m8_replay.run import atomic, read


@pytest.fixture(scope="module")
def panels(tmp_path_factory):
    return build_panels(tmp_path_factory.mktemp("development"))


def build_panels(home, *, interval=False):
    uid, week, event = (x.ravel() for x in np.indices((480, 24, 7)))
    ends = np.array([11, 13, 15, 19, 24])[uid % 5]
    data = pd.DataFrame(dict(
        uid=uid, timestamp=week * WEEK + event * 86400, item_id=event % 3, event_type="listen",
        played_ratio_pct=60 + uid % 42, track_length_seconds=80 + uid % 190, is_organic=uid % 2,
    ))
    raw, weekly = home / "events.parquet", home / "weekly.parquet"
    data.loc[week <= ends].to_parquet(raw, index=False)
    aggregate(raw, weekly, batch_size=1301, repertoire=True, interval=interval)
    for scale in ("500m", "5b"):
        build(weekly, home / scale, scale, detail="interval" if interval else "repertoire",
              joint=True, development=True)
    return home


@pytest.mark.parametrize("scale", ["500m", "5b"])
def test_isolated(panels, scale):
    root = panels / scale
    assert {p.name for p in (root / "train").iterdir()} == set(TRAIN_ENDS)
    assert verify_view(root / "inference/A02", f"yambda_{scale}/A02", "inference")
    path = root / "development/A02"
    assert verify_view(path, f"yambda_{scale}/A02", "train")
    assert not (path / "eval_users").exists()
    ledger = UsageLedger()
    metas, _ = trees.training_views(root / "train", ledger)
    train_ids = set()
    for meta in metas:
        reader = trees.open_split(ledger, meta, 17, development=False)
        train_ids.update(reader.selected_users)
        b = next(iter(reader))
        with pytest.raises(ValueError, match="01 §3"):
            trees.flatten(b)
        batch = b._replace(label=None)
        with pytest.raises(ValueError, match="01 §3"):
            trees.flatten(batch._replace(pad_mask=batch.pad_mask[::-1]))
        rows = trees.flatten(batch)
        assert rows.shape == (b.n_real, 12 * (WIDTH + 1) + 4)
        block = rows[:, :-4].reshape(b.n_real, 12, WIDTH + 1)
        assert np.array_equal(block[:, :, 0:1], b.present[:b.n_real])
        assert np.array_equal(block[:, :, 1:], b.numeric[:b.n_real])
        with pytest.raises(ValueError, match="01 §3"):
            trees.flatten(batch._replace(numeric=b.numeric[:, :, :85]))
    dev = trees.open_split(ledger, ledger.register(path), 17, development=True)
    assert dev.n_users and not train_ids.intersection(dev.selected_users)
    assert [v["cutoff"] for v in ledger.to_json()] == [15, 17, 19, 23]


@pytest.fixture(scope="module")
def fitted(panels, tmp_path_factory):
    return fit_pair(panels / "500m", tmp_path_factory.mktemp("pair"), "TH")


def fit_pair(root, tmp_path, arm, *, augmented=False):
    path = root / "train"
    tree = tmp_path / "baseline"
    subprocess.run([sys.executable, "-m", "m8_replay.repertoire", "fit", "--train", str(path),
                    "--out", str(tree), "--seed", "17", *(["--augmented"] if augmented else [])], check=True)
    assert {p.name for p in tree.iterdir()} == {trees.TREE_FILE, "train_report.json"}
    args = [tok for a in TRAIN_ENDS for tok in ("--panel", str(path / a))]
    batch = tmp_path / "batch"
    net = batch / arm / "seed_17"
    recipe = tmp_path / "recipe.json"
    cfg = read(Path(__file__).parents[1] / "recipes" / f"joint_{arm}.json")
    cfg["train"].update(epochs=1, batch_size=64)
    atomic(recipe, cfg)
    plan = parallel.plan_for(parallel.parser().parse_args([
        *args, "--task", "drop_50", "--seeds", "17", "--slots", "0", "--out", str(batch),
        "--recipe", f"{arm}={recipe}", "--version", "三窗核对",
    ]))
    train.main([*args, "--seed", "17", "--task", "drop_50", "--recipe", str(recipe), "--out", str(net), "--quiet"])
    atomic(batch / "plan.json", plan)
    atomic(batch / "trials.json", [])
    return root, tree, batch, net


def test_paired(fitted, monkeypatch, tmp_path):
    root, tree, batch, net = fitted
    args = (root / "development/A02", tree, batch, "TH")
    out = tmp_path / "result"
    with pytest.raises(RuntimeError, match="07§3"):
        audit.compare(*args, out)
    assert not out.exists()
    # CPU 没有昇腾调度记录。独立隔离已在 test_parallel 覆盖的队列校验，仍跑真实网络、树和评估器。
    monkeypatch.setattr(audit, "pending_jobs", lambda *args: [])
    audit.compare(*args, out, n_boot=10)
    data = read(out / "development.json")
    assert set(data["metrics"]) == {"network", "150", "300", "900"}
    assert all(row["n"] == data["n"] and row["seed_a"] == row["seed_b"] == 17 for row in data["pairs"].values())
    assert [u["cutoff"] for u in data["evaluation_usage"]] == [23]
    assert max(r["cutoff"] for r in data["network_usage"]) == 19
    assert all(r["split"] == "train" for r in read(tree / "train_report.json")["data_usage"])
    assert {p.name for p in out.iterdir()} == {"development.json"}
    with pytest.raises(FileExistsError):
        audit.compare(*args, out, n_boot=10)
    with pytest.raises(ValueError, match="03 §1"):
        audit.compare(*args, tree / "bad")
    with pytest.raises(ValueError, match="01 §8|01 §10"):
        audit.compare(root / "inference/A02", tree, batch, "TH", tmp_path / "bad")
    with pytest.raises(ValueError, match="01 §8"):
        audit.compare(root / "train/R15", tree, batch, "TH", tmp_path / "bad")
    changed = tmp_path / "changed"
    shutil.copytree(tree, changed)
    with pytest.raises(ValueError, match="07§3"):
        audit.compare(args[0], changed, batch, "../TH", tmp_path / "invalid")
    with (changed / trees.TREE_FILE).open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="07§3"):
        audit.compare(args[0], changed, batch, "TH", tmp_path / "bad")


def test_mismatches(fitted):
    root, tree, batch, net = fitted
    base = read(tree / "train_report.json")
    report = read(net / "train_report.json")
    plan = read(batch / "plan.json")
    meta = PanelMeta.load(root / "development/A02")
    audit.validate_pair(report, base, meta, plan)
    for field in ("seed", "data_usage", "features", "val_split", "source", "views", "rounds", "train_rows"):
        with pytest.raises(ValueError, match="01 §"):
            audit.validate_pair(report, dict(base, **{field: None}), meta, plan)
    for key in ("n_train", "cutoff", "sha256"):
        other = deepcopy(base)
        other["anchors"][1][key] = None
        with pytest.raises(ValueError, match="01 §8"):
            audit.validate_pair(report, other, meta, plan)
    report["data_usage"][-1]["cutoff"] = 20
    with pytest.raises(ValueError, match="§9"):
        audit.validate_pair(report, base, meta, plan)


def test_reject_overreach(panels, tmp_path):
    train = panels / "500m/train"
    with pytest.raises(ValueError, match="01 §9"):
        trees.training_views(panels / "500m", UsageLedger())
    with pytest.raises(ValueError, match="03 §1"):
        trees.run(train, train / "overlap", 17)
    with pytest.raises(ValueError, match="03 §1"):
        trees.run(train, tmp_path / "bad", 0)
    with pytest.raises(ValueError, match="01 §8"):
        build(panels / "weekly.parquet", tmp_path / "other", "500m", detail="session", joint=True, development=True)



def test_runtime_isolation():
    # 即使完整套件已导入 torch，树进程也不能连带载入另一个运行时。
    script = "import sys, m8_replay.repertoire, gbdt.repertoire; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.fixture(scope="module")
def interval_panels(tmp_path_factory):
    return build_panels(tmp_path_factory.mktemp("interval"), interval=True)


@pytest.mark.parametrize("scale", ["500m", "5b"])
def test_interval_boundaries(interval_panels, panels, scale):
    from model.errors import ModelError
    from model.repertoire_layout import check_repertoire

    old, new = panels / scale, interval_panels / scale
    ledger = UsageLedger()
    metas, _ = trees.training_views(new / "train", ledger)
    for meta in metas:
        before = ledger.open_features(meta, use="inference")
        current = next(iter(before))
        original = UsageLedger()
        other = original.register(old / "train" / meta.anchor)
        prior = next(iter(original.open_features(other, use="inference")))
        assert np.array_equal(current.user_id, prior.user_id)
        assert np.array_equal(current.numeric[:, :, :WIDTH], prior.numeric)
        assert not current.numeric[:, :4, 85:WIDTH].any()
        # 每个合成用户每天听一次。每周首条单独起段，首四周也有定义。
        assert np.allclose(current.numeric[:, :, WIDTH], current.present[:, :, 0] * np.log1p(7))
        assert current.numeric[:, :4, WIDTH].any()
        expected = trees.feature_width(INTERVAL_WIDTH)
        basic = trees.flatten(current)
        augmented = trees.flatten(current, augmented=True)
        assert basic.shape == (current.n_real, expected)
        assert np.array_equal(augmented[:, :expected], basic)
        assert augmented.shape[1] == expected + 272
        assert np.array_equal(basic[:, :-4].reshape(current.n_real, 12, -1)[:, :, 1:],
                              current.numeric[:current.n_real])
        with pytest.raises(ModelError, match="01 §3"):
            check_repertoire(meta, "observed")
        bad = replace(meta.columns[-1], group=meta.columns[-31].group)
        with pytest.raises(ModelError, match="01 §3"):
            trees.check_layout(replace(meta, columns=(*meta.columns[:-1], bad)))
        with pytest.raises(ValueError, match="01 §3"):
            trees.feature_width(WIDTH, 1)
        a = new / "train" / meta.anchor / "labels.parquet"
        b = old / "train" / meta.anchor / "labels.parquet"
        assert a.read_bytes() == b.read_bytes()


def test_interval_late(interval_panels, tmp_path):
    weekly = pd.read_parquet(interval_panels / "weekly.parquet")
    path = tmp_path / "weekly.parquet"
    weekly.loc[weekly.week == 20, INTERVAL_FIELDS[0]] = 1
    weekly.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="标签期"):
        build(path, tmp_path / "late", "500m", detail="interval", joint=True)
    weekly.loc[weekly.week == 20, INTERVAL_FIELDS[0]] = 0
    weekly.loc[weekly.week == 5, INTERVAL_FIELDS[0]] = 0
    weekly.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="01 §6"):
        build(path, tmp_path / "mismatch", "5b", detail="interval", joint=True)


def test_interval_pair(interval_panels, tmp_path, monkeypatch):
    root, tree, batch, net = fit_pair(interval_panels / "5b", tmp_path, "DF", augmented=True)
    record = read(tree / "train_report.json")
    report = read(net / "train_report.json")
    meta = PanelMeta.load(root / "development/A02")
    for wrong in (dict(augmented=False), dict(augmented=1), dict(features=trees.FEATURES)):
        with pytest.raises(ValueError, match="01 §"):
            audit.validate_pair(report, record | wrong, meta, read(batch / "plan.json"))
    # 与上面的 CPU 用例同样隔离调度器。两端均经过真实训练、落盘、重载和用户核对。
    monkeypatch.setattr(audit, "pending_jobs", lambda *args: [])
    out = tmp_path / "scored"
    audit.compare(root / "development/A02", tree, batch, "DF", out, n_boot=10)
    data = read(out / "development.json")
    assert data["augmented"] and data["direct"] == "fine"
    assert data["tree_features"] == trees.feature_width(INTERVAL_WIDTH, True)
    assert data["evaluation_usage"][0]["cutoff"] == 23
    assert max(r["cutoff"] for r in data["network_usage"]) == 19
    assert set(data["metrics"]) == {"network", "150", "300", "900"}
