"""用真实的合成面板验证三窗树、输入隔离、冻结产物和训练侧成对评估。"""

from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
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
from rsi.schema import read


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
    """直接测试两个业务入口。树在单独进程拟合，只交回训练报告和文本权重。"""
    tree, net = tmp_path / "tree", tmp_path / "net"
    script = """
import json, sys
from pathlib import Path
from gbdt.repertoire import run
train, out = map(Path, sys.argv[1:3])
result = run(train, out, 17, augmented=sys.argv[3] == "True")
assert "torch" not in sys.modules
(out/"train_report.json").write_text(json.dumps(result, allow_nan=False))
"""
    subprocess.run([sys.executable, "-c", script, str(root / "train"), str(tree), str(augmented)], check=True)
    assert {p.name for p in tree.iterdir()} == {trees.TREE_FILE, "train_report.json"}
    recipe = tmp_path / "recipe.json"
    cfg = read(Path(__file__).parents[1] / "recipes" / f"joint_{arm}.json")
    cfg["train"].update(epochs=1, batch_size=64)
    recipe.write_text(json.dumps(cfg))
    args = [tok for a in TRAIN_ENDS for tok in ("--panel", str(root / "train" / a))]
    train.main([*args, "--seed", "17", "--task", "drop_50", "--recipe", str(recipe), "--out", str(net), "--quiet"])
    return root, tree, net


def assert_inputs(root, tree, report, *, augmented):
    # 01§8、§9：从各自的训练视图重取摘要，防止两份报告一同写错。
    from panel_io.meta import meta_fingerprint
    from panel_io.views import view_digest
    from rsi.artifact_check import check_schedule
    from rsi.schema import file_hash

    metas = [PanelMeta.load(root / "train" / a) for a in TRAIN_ENDS]
    meta = PanelMeta.load(root / "development/A02")
    panels = [m.panel_id for m in metas]
    assert tree["augmented"] is augmented
    assert tree["features"] == trees.feature_width(len(meta.columns), augmented)
    assert tree["rounds"] == list(trees.ROUNDS)
    assert tree["views"] == {m.panel_id: file_hash(root / "train" / m.anchor / "receipt.json") for m in metas}
    assert tree["val_split"] == trees.SPLIT
    assert all(report["val_split"][k] == v for k, v in trees.SPLIT.items())
    assert tree["train_users"] == report["train_users"]
    assert tree["train_rows"] == report["metrics"]["n_train"]
    assert tree["meta_fingerprint"] == report["model"]["meta_fingerprint"] == meta_fingerprint(meta)
    assert tree["adapter_fitted"] == report.get("adapter_fitted", []) == [
        dict(name=f.name, max_period=f.max_period, sha256=f.sha256) for f in meta.fitted
    ]
    windows = []
    for m, a, b in zip(metas, tree["anchors"], report["anchors"], strict=True):
        assert all(a[k] == b[k] for k in ("panel", "cutoff", "n_train", "sha256"))
        assert a["panel"] == m.panel_id and a["cutoff"] == m.tasks["drop_50"].available_at
        assert b["view_sha256"] == view_digest(root / "train" / m.anchor)
        windows.append(dict(panel=m.panel_id, feature_end=m.feature_end, available_at=a["cutoff"]))
    check_schedule(dict(tree, panels=panels), windows, "drop_50", 17, normalization=False)
    assert report["seed"] == tree["seed"] and report["panels"] == panels
    assert [u for u in report["data_usage"] if u["reads"] == "labels:drop_50"] == tree["data_usage"]
    assert max(r["cutoff"] for r in report["data_usage"]) == 19
    assert all(r.get("split") != "test" for r in report["data_usage"])


def assert_paired(root, tree, net, tmp_path, *, augmented=False):
    """只在合成开发面板的 train 人群上调用已有评测器，不向模型暴露标签。"""
    from evaluator.paired import paired_bootstrap
    from model.batch import to_tensors
    from model.columns import ColumnPlan
    from model.config import load_model_config
    from model.net import PanelNet, load_weights
    from panel_io.meta import meta_fingerprint
    import torch

    data, report = (read(p / "train_report.json") for p in (tree, net))
    assert_inputs(root, data, report, augmented=augmented)
    ledger = UsageLedger()
    meta = ledger.register(root / "development/A02")
    reader = trees.open_split(ledger, meta, 17, development=True)
    cfg = load_model_config(net)
    model = PanelNet(cfg, meta_fingerprint(meta), plan=ColumnPlan.from_meta(meta))
    load_weights(model, net)
    model.eval()
    # 这是小面板，同批次的输入分别给两个独立模型，标签单独传给评测器。
    batch, = list(reader)
    x = batch._replace(label=None)
    n = batch.n_real
    assert n == len(reader.selected_users) and set(batch.user_id[:n]) == reader.selected_users
    with torch.no_grad():
        score = model(to_tensors(x)).sigmoid()[:n].numpy()
    features = trees.flatten(x, augmented=augmented)
    assert features.shape == (n, data["features"])
    features.tofile(tmp_path / "features")
    output = tmp_path / "scores.npy"
    subprocess.run([sys.executable, "-m", "gbdt.repertoire", "--features", str(tmp_path / "features"),
                    "--model", str(tree / trees.TREE_FILE), "--out", str(output),
                    "--width", str(data["features"])], check=True)
    values = np.load(output, allow_pickle=False)
    assert values.shape == (len(trees.ROUNDS), n) and np.isfinite(values).all()
    for row in values:
        result = paired_bootstrap(batch.label[:n], score, row, user_id=batch.user_id[:n], n_boot=10,
                                  seed_a=report["seed"], seed_b=data["seed"])
        assert result.n == n and result.seed_a == result.seed_b == 17
    assert [u["cutoff"] for u in ledger.to_json()] == [23]
    return cfg


def test_paired(fitted, tmp_path):
    assert_paired(*fitted, tmp_path)


def test_mismatches(fitted):
    root, tree, net = fitted
    base = read(tree / "train_report.json")
    report = read(net / "train_report.json")
    assert_inputs(root, base, report, augmented=False)
    for field in ("seed", "data_usage", "features", "val_split", "views", "rounds", "train_rows"):
        with pytest.raises((AssertionError, ValueError)):
            assert_inputs(root, dict(base, **{field: None}), report, augmented=False)
    for key in ("n_train", "cutoff", "sha256"):
        other = deepcopy(base)
        other["anchors"][1][key] = None
        with pytest.raises(AssertionError):
            assert_inputs(root, other, report, augmented=False)
    report["data_usage"][-1]["cutoff"] = 20
    with pytest.raises(AssertionError):
        assert_inputs(root, base, report, augmented=False)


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
    script = "import sys, gbdt.repertoire; assert 'torch' not in sys.modules"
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


def test_interval_pair(interval_panels, tmp_path):
    root, tree, net = fit_pair(interval_panels / "5b", tmp_path, "DF", augmented=True)
    record, report = (read(p / "train_report.json") for p in (tree, net))
    for wrong in (dict(augmented=False), dict(augmented=1), dict(features=trees.FEATURES)):
        with pytest.raises(AssertionError):
            assert_inputs(root, record | wrong, report, augmented=True)
    cfg = assert_paired(root, tree, net, tmp_path, augmented=True)
    assert cfg.direct == "fine"
    assert record["features"] == trees.feature_width(INTERVAL_WIDTH, True)
