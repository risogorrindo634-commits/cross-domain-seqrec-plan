"""核对首窗坐标、全部与有效收听的分母、残差消融和跨窗继承。"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pq = pytest.importorskip("pyarrow.parquet")
torch = pytest.importorskip("torch")
tensors = pytest.importorskip("safetensors.numpy")

import predict
import train
from adapters.item_ssl import fit
from adapters.panels import build
from adapters.taste import FrozenItems, METADATA, check, read_record
from adapters.yambda import aggregate, WEEK
from gbdt import repertoire as trees
from ledger.usage import UsageLedger
from model.columns import ColumnPlan
from model.config import ConfigError, load_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from model.repertoire_layout import check_repertoire
from panel_io.meta import PanelMeta, meta_fingerprint
from panel_io.repertoire import INTERVAL_WIDTH, TRAIN_ENDS
from panel_io.taste import DIM, FIELDS, WIDTH
from panel_io.views import verify_view

RECIPES = Path(__file__).parents[1] / "recipes"


def read(path):
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    root = tmp_path_factory.mktemp("directions")
    uid, week, event = (x.ravel() for x in np.indices((480, 25, 8)))
    ends = np.array([11, 13, 15, 19, 24])[uid % 5]
    # 首窗后出现一首新曲。既有短听也有恰好过线的收听，末条为非收听事件。
    raw = pd.DataFrame(dict(
        uid=uid, timestamp=week * WEEK + event * 3600,
        item_id=np.where((week > 11) & (event == 2), 91, event % 3),
        event_type=np.where(event == 7, "like", "listen"),
        played_ratio_pct=np.where(event == 0, 49, 50 + uid % 51),
        track_length_seconds=80 + uid % 190, is_organic=uid % 2,
    ))
    events, table = root / "events.parquet", root / "weekly.parquet"
    raw.loc[week <= ends].to_parquet(events, index=False)
    fit(events, root / "frozen", 11, scale="5b")
    aggregate(events, table, batch_size=1001, repertoire=True, interval=True, early_items=root / "frozen")
    build(table, root / "views", "5b", detail="taste", joint=True, development=True)
    return root


def test_weekly_means(example):
    f = FrozenItems.load(example / "frozen")
    v = f.vectors
    assert 91 not in f.keys and not v[-1].any()
    np.testing.assert_allclose(np.linalg.norm(v[:-1], axis=1), 1, atol=1e-6)
    frame = pd.read_parquet(example / "weekly.parquet")
    assert not frame.loc[frame.week >= 20, list(FIELDS)].to_numpy().any()
    row = frame[(frame.uid == 4) & (frame.week == 12)][list(FIELDS)].to_numpy()[0]
    np.testing.assert_allclose(row[:DIM], v[[0, 1, 0, 1, 2, 0]].mean(0), atol=1e-6)
    np.testing.assert_allclose(row[DIM:2 * DIM], v[[1, 0, 1, 2, 0]].mean(0), atol=1e-6)
    np.testing.assert_allclose(row[-3:], [6 / 7, 5 / 6, 5 / 6])
    assert row.min() < 0
    path = example / "views/inference/A02"
    assert verify_view(path, "yambda_5b/A02", "inference")
    ledger = UsageLedger()
    m = ledger.register(path)
    reader = ledger.open_features(m, "inference", batch_size=512)
    b = next(iter(reader))
    ix = list(b.user_id).index("u0000000004")
    np.testing.assert_array_equal(b.numeric[ix, 4, INTERVAL_WIDTH:], row)
    assert b.label is None and not b.numeric[:, :4, 85:281].any()
    assert b.numeric[ix, 0, INTERVAL_WIDTH:].any()
    assert trees.flatten(b).shape[1] == 12 * (WIDTH + 1) + 4


def test_missing_and_late(example, tmp_path):
    f = FrozenItems.load(example / "frozen")
    ix = np.array([0, 0, 2])
    out = f.pool(ix, np.array([12, 12, 13]), np.array([92, 91, 1]), np.array([60, 18, 0]), 3)
    assert not out[:2].any() and not out[2, DIM:2 * DIM].any()
    np.testing.assert_equal(out[2, -3:], [1, 0, 0])
    with pytest.raises(ValueError, match="01 §9"):
        f.pool(ix, np.array([11, 12, 13]), np.array([92, 91, 1]), np.array([60, 18, 0]), 3)
    with pytest.raises(ValueError, match="01 §3"):
        aggregate(example / "events.parquet", tmp_path / "x", early_items=example / "frozen")
    with pytest.raises(ValueError, match="01 §3"):
        build(example / "weekly.parquet", tmp_path / "bad", "500m", detail="taste", joint=True)


@pytest.mark.parametrize("field,value", [
    ("max_period", 19), ("dataset", "yambda_500m"), ("seed", 29),
    ("items", 0), ("weeks", [1] * 12), ("sha256", "x" * 64),
])
def test_wrong_report(example, tmp_path, field, value):
    root = example / "frozen"
    report = read(root / "fit.json")
    (tmp_path / "fit.json").write_text(json.dumps(report | {field: value}))
    (tmp_path / "items.safetensors").write_bytes((root / "items.safetensors").read_bytes())
    with pytest.raises(ValueError, match="01 §9"):
        FrozenItems.load(tmp_path)


def test_wrong_artifact(example, tmp_path):
    root = example / "frozen"
    data = tensors.load_file(str(root / "items.safetensors"))
    # 即便重算报告摘要，文件内部仍须是同一档事件和同一截止期。
    data["end"][0] = 19
    path = tmp_path / "items.safetensors"
    tensors.save_file(data, str(path))
    report = read(root / "fit.json") | {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (tmp_path / "fit.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="01 §9"):
        FrozenItems.load(tmp_path)


def test_unbound_or_future(example, tmp_path):
    table = pq.read_table(example / "weekly.parquet")
    path = tmp_path / "changed.parquet"
    pq.write_table(table.replace_schema_metadata(None), path)
    with pytest.raises(ValueError, match="01 §3"):
        read_record(path)
    frame = table.to_pandas()
    frame.loc[frame.week == 20, FIELDS[0]] = 0.5
    metadata = {METADATA: table.schema.metadata[METADATA]}
    pq.write_table(type(table).from_pandas(frame, preserve_index=False).replace_schema_metadata(metadata), path)
    with pytest.raises(ValueError, match="标签期"):
        build(path, tmp_path / "late", "5b", detail="taste", joint=True)


@pytest.mark.parametrize("j,value", [(-3, .5), (-2, .5), (-1, 0), (0, -2), (1, np.nan)])
def test_invalid_coverage(j, value):
    x = np.zeros((1, len(FIELDS)), np.float32)
    x[:, -3:] = [1, 1, .5]
    args = (np.array([11]), np.array([2]), np.array([1]))
    check(x, *args)
    x[0, j] = value
    with pytest.raises(ValueError, match="01 §3"):
        check(x, *args)


def test_coordinates(example):
    metas = [PanelMeta.load(example / "views/train" / a) for a in TRAIN_ENDS]
    m = PanelMeta.load(example / "views/development/A02")
    assert len({meta_fingerprint(v) for v in [*metas, m]}) == 1
    for x in (replace(m, fitted=()), replace(m, fitted=(replace(m.fitted[0], max_period=19),)),
              replace(m, dataset="yambda_500m"), replace(m, fitted=(replace(m.fitted[0], sha256="?" * 64),)),
              replace(m, columns=(*m.columns[:-1], replace(m.columns[-1], transform="log1p")))):
        with pytest.raises(ModelError, match="01 §"):
            trees.check_layout(x)
    with pytest.raises(ModelError, match="01 §"):
        check_repertoire(m, "observed", "fine")
    with pytest.raises(ModelError, match="01 §"):
        check_repertoire(m, "observed", "masked", "quality")
    bad = replace(metas[1], fitted=(replace(m.fitted[0], sha256="b" * 64),))
    assert meta_fingerprint(bad) != meta_fingerprint(m)
    with pytest.raises(train.TrainError, match="01 §"):
        train._check_anchors([metas[0], bad, metas[2]], "drop_50", True)


def test_recipe_boundary(tmp_path):
    for change in (dict(taste="unknown"), dict(direct="masked"), dict(ordinal="control"), dict(input_layer="columns")):
        cfg = read(RECIPES / "joint_BQ.json")
        cfg["model"].update(change)
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(cfg))
        with pytest.raises(ConfigError, match="01 §"):
            load_recipe(path, tasks=("drop_50",))


@pytest.mark.parametrize("arm", ["BM", "BK", "BA", "BQ"])
def test_ablation_and_save(arm, tmp_path):
    from test_interval import make
    from test_repertoire_net import sample

    cfg = load_recipe(RECIPES / f"joint_{arm}.json", tasks=("drop_50",)).model
    plan = ColumnPlan(numeric=tuple(f"c_{i:03}" for i in range(WIDTH)),
                      numeric_group_ids=(0,) * WIDTH, n_periods=12)
    torch.manual_seed(17)
    m = PanelNet(cfg, "方向", plan=plan).eval()
    b = sample()
    x = b._replace(numeric=torch.cat([b.numeric, torch.rand(7, 12, WIDTH - b.numeric.shape[-1])], dim=-1))
    plain = x._replace(numeric=x.numeric[:, :, :INTERVAL_WIDTH])
    assert torch.equal(m(x), make("DF")(plain))
    assert not m.param_counts().get("(未分组)", 0)
    if m.taste is not None:
        torch.nn.init.normal_(m.taste.merge[-1].weight)
        m(x).sum().backward()
        assert m.taste.local[0].weight.grad.abs().sum() > 0
    for sl, unchanged in ((slice(-3, None), ("BM",)), (slice(-19, -3), ("BM", "BK", "BA")),
                          (slice(-35, -19), ("BM", "BK"))):
        numeric = x.numeric.clone()
        numeric[:, :, sl] = 0
        assert torch.equal(m(x), m(x._replace(numeric=numeric))) == (arm in unchanged)
    save_model(m, tmp_path)
    other = PanelNet(cfg, "方向", plan=plan).eval()
    load_weights(other, tmp_path)
    assert torch.equal(m(x), other(x))


def test_comparison(example, tmp_path, monkeypatch):
    import importlib.util
    if importlib.util.find_spec("lightgbm") is None:
        pytest.skip("03 §2：缺少独立树依赖")
    from m8_replay import repertoire as audit
    from test_repertoire_comparison import fit_pair

    root, tree, batch, net = fit_pair(example / "views", tmp_path, "BQ", augmented=True)
    record, report = [read(p / "train_report.json") for p in (tree, net)]
    meta = PanelMeta.load(root / "development/A02")
    assert record["adapter_fitted"] == report["adapter_fitted"] == [read_record(example / "weekly.parquet")[0]]
    with pytest.raises(ValueError, match="01 §"):
        audit.validate_pair(report, record | {"adapter_fitted": []}, meta, read(batch / "plan.json"))
    monkeypatch.setattr(audit, "pending_jobs", lambda *args: [])
    audit.compare(root / "development/A02", tree, batch, "BQ", tmp_path / "scored", n_boot=10)
    result = read(tmp_path / "scored/development.json")
    assert result["taste"] == "quality" and result["tree_features"] == trees.feature_width(WIDTH, True)
    assert all(u["cutoff"] <= 19 and u.get("split") != "test" for u in report["data_usage"])
    assert result["evaluation_usage"][0]["cutoff"] == 23
    predict.main(["--model", str(net), "--panel", str(root / "inference/A02"), "--task", "drop_50",
                  "--out", str(tmp_path / "scores"), "--quiet"])
