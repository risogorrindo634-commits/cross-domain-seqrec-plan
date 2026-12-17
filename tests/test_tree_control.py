"""独立对照必须经同一启动器可追溯，越权输入、标签或状态变化一定被拒绝（04 §2–3）。"""

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("lightgbm")

import predict
import train
from gbdt.control import Control, _matrix
from launcher.core import LaunchRequest, launch, read_key, verify_access_log
from model.config import ConfigError
from panel_io.reader import PanelBatch
from panel_io.synth import SynthConfig, make_panel
from panel_io.views import export_view


BASE = dict(estimator="lightgbm", features="statistics", joint=False, leaves=7,
            rounds=8, min_data_in_leaf=8, threads=1, batch_size=47, val_fraction=0.25)


def _recipe(path, **values):
    path.write_text(json.dumps({**BASE, **values}))
    return path


@pytest.fixture(scope="module")
def views(tmp_path_factory):
    root = tmp_path_factory.mktemp("tree_views")
    for i in range(4):
        panel = make_panel(SynthConfig(n_users=480, anchor=f"A0{i}", feature_start=4*i, seed=120+i))
        # 只合成原生数值、枚举及历史列，没有跨窗重新拟合的外部状态。另留一次改变登记的反例。
        if i != 3:
            panel.meta_json["fitted"] = []
        full = root / f"full{i}"
        panel.write(full)
        export_view(full, root / f"view{i}", training=i < 2)
    key = root / "key"
    key.write_bytes(bytes(range(32)))
    key.chmod(0o600)
    return root


def _command(root, recipe, out):
    return ["--panel", str(root / "view0"), "--task", "churn", "--recipe", str(recipe),
            "--out", str(out), "--seed", "17", "--quiet"]


@pytest.fixture(scope="module")
def signed(views):
    recipe = _recipe(views / "tree.json", joint=True)
    kw = dict(key=views / "key", registry=views / "reg", task="churn", extra_args=["--quiet"])
    fit = launch(LaunchRequest(role="train", out=views / "tree", panels=[views / "view0", views / "view1"],
                               recipe=recipe, seed=17, **kw))
    assert fit["exit_code"] == 0
    pred = launch(LaunchRequest(role="predict", out=views / "scores", panels=[views / "view2"],
                                model=views / "tree", **kw))
    assert pred["exit_code"] == 0
    return views, fit, pred


def test_signed_two_step_control(signed):
    root, fit, pred = signed
    for result, log in (("tree", fit), ("scores", pred)):
        assert verify_access_log(root / result, read_key(root / "key"), root / "reg") == log
    assert fit["self_report"] == {"checked": True, "undeclared": [], "not_mounted": []}
    assert {m["reads"] for m in pred["mounts"]} == {"features", "eval_users:churn"}
    assert pred["inherited"][0]["run_id"] == fit["run_id"]
    assert not (root / "view2/labels.parquet").exists()
    assert {p.name for p in (root / "tree").iterdir()} == {
        "access_log.json", "model.safetensors", "train_report.json", "config.json"}
    report = json.loads((root / "tree/train_report.json").read_text())
    assert report["devices"] == 0 and report["device"] == "cpu"
    assert len(report["epochs"]) == BASE["rounds"]
    assert report["model"]["n_params"] > 0
    assert report["training_population"]["rows"] == report["metrics"]["n_train"]
    assert all(u.get("split", "train") == "train" for u in report["data_usage"])
    result = pd.read_csv(root / "scores/result_0.csv", dtype={"USER_ID": str})
    users = pd.read_parquet(root / "view2/eval_users/churn.parquet")
    assert set(result.USER_ID) == set(users.user_id) and len(result) == len(users)
    assert result.churn.between(0, 1).all()
    assert json.loads((root / "scores/predict_report.json").read_text())["model_latest_cutoff"] == 19


@pytest.mark.parametrize("family", ["history", "statistics"])
def test_repeated_tree_matches_network_population(views, tmp_path, family):
    tree = _recipe(tmp_path / "tree.json", features=family)
    nn = tmp_path / "net.json"
    nn.write_text(json.dumps({"train": {"epochs": 1, "batch_size": 47, "val_fraction": 0.25}}))
    reports = []
    for name, recipe in (("t1", tree), ("t2", tree), ("single", nn)):
        target = tmp_path / name
        assert train.main(_command(views, recipe, target)) == 0
        reports.append(json.loads((target / "train_report.json").read_text()))
    a, b, c = reports
    assert a["metrics"] == b["metrics"] and a["order_fingerprint"] == b["order_fingerprint"]
    assert a["weight_sha256"] == b["weight_sha256"]
    for key in ("anchors", "val_split", "training_population", "data_usage"):
        assert a[key] == c[key]
    assert "estimator" not in c and "lightgbm" not in c["environment"]


@pytest.mark.parametrize("kwargs", [
    {"patience": 2}, {"features": "future"}, {"estimator": "fusion"}, {"val_fraction": 1.0},
    {"val_fraction": float("nan")}, {"joint": 1}, {"threads": 0}, {"leaves": True},
    {"rounds": -1}, {"min_data_in_leaf": 0}, {"batch_size": 0}, {"model": {}},
])
def test_recipe_closed(kwargs):
    with pytest.raises(ConfigError):
        Control.parse({**BASE, **kwargs})


@pytest.mark.parametrize("bad", [["--require-npu"], ["--devices", "2"], ["--device-cache-mib", "1"],
                                 ["--unsafe-read"], ["--init", "unused"]])
def test_tree_has_no_fallback_or_inheritance(views, tmp_path, bad):
    with pytest.raises(ConfigError, match="CPU"):
        train.main(_command(views, _recipe(tmp_path / "t.json"), tmp_path / "bad") + bad)


def test_no_tree_to_network(signed, tmp_path):
    root, _, _ = signed
    recipe = tmp_path / "single.json"
    recipe.write_text("{}")
    with pytest.raises(train.TrainError, match="04 §2"):
        train.main(_command(root, recipe, tmp_path / "bad") + ["--init", str(root / "tree")])


def test_no_unprojected_training(views, tmp_path):
    args = _command(views, _recipe(tmp_path / "t.json"), tmp_path / "bad")
    args[1] = str(views / "full0")
    with pytest.raises(ConfigError, match="独立训练视图"):
        train.main(args)


@pytest.mark.parametrize("case", ["layout", "cutoff", "weight", "recipe", "npu"])
def test_incompatible_or_changed_parent_refused(signed, tmp_path, case):
    root, _, _ = signed
    model = tmp_path / "tree"
    shutil.copytree(root / "tree", model, copy_function=shutil.copyfile)
    panel = root / ("view3" if case == "layout" else "view2")
    if case in ("cutoff", "weight", "recipe"):
        path = model / ("train_report.json" if case == "cutoff" else "config.json")
        obj = json.loads(path.read_text())
        if case == "cutoff":
            obj["data_usage"][0]["cutoff"] = 100
        if case == "weight":
            obj["weight_sha256"] = "0"*64
        if case == "recipe":
            obj["recipe"]["features"] = "history"
        path.write_text(json.dumps(obj))
    out = tmp_path / "scores"
    with pytest.raises(ConfigError, match="§"):
        predict.main(["--model", str(model), "--panel", str(panel), "--task", "churn", "--out", str(out)]
                     + (["--require-npu"] if case == "npu" else []))
    assert not out.exists()


def test_all_histories_categories_and_padding():
    a = np.arange(12, dtype=np.float32).reshape(2, 6, 1)
    categorical = np.ones_like(a, dtype=np.int64)
    batch = PanelBatch(np.array(["kept", ""]), a, categorical, a+1, a*0, a*0+1, a[:, 0],
                       categorical[:, 0], None, np.array([1., 0.]))
    raw, indices = _matrix(batch, "history")
    stats, same = _matrix(batch, "statistics")
    assert raw.shape == (1, 32) and indices == same == list(range(25, 32))
    np.testing.assert_array_equal(stats[:, :32], raw)
    np.testing.assert_allclose(stats[0, 32:37], [6, 4, 2.5, 3.5, 1])
    with pytest.raises(ConfigError, match="枚举"):
        _matrix(batch._replace(enum=categorical*(2**24+1)), "history")
    with pytest.raises(ConfigError, match="非有限"):
        _matrix(batch._replace(numeric=a*np.nan), "statistics")


@pytest.mark.parametrize("family,base", [("qualified", "history"), ("qualified_statistics", "statistics")])
def test_qualified_bridge_history(family, base):
    a = np.zeros((2, 12, 1), dtype=np.float32)
    present = a + 1
    present[0, 0] = 0
    counts = np.arange(1, 13, dtype=np.float32)
    numeric = np.concatenate([a, a, a + np.log1p(counts)[None, :, None]], axis=2)
    category = a.astype(np.int64)
    batch = PanelBatch(np.array(["u", ""]), numeric, category, a, a, present, a[:, 0],
                       category[:, 0], None, np.array([1., 0.]))
    original, indices = _matrix(batch, base)
    expanded, actual = _matrix(batch, family)
    assert actual == indices and expanded.dtype == np.float32
    np.testing.assert_array_equal(expanded[:, :-4], original)
    np.testing.assert_allclose(expanded[0, -4:], [42., 12., 43./27., 1.], rtol=1e-6)
    with pytest.raises(ConfigError, match="十二周"):
        _matrix(batch._replace(numeric=a), family)
    with pytest.raises(ConfigError, match="为负"):
        _matrix(batch._replace(numeric=-numeric), family)


@pytest.mark.parametrize("family", ["qualified", "qualified_statistics"])
def test_qualified_requires_known_task_and_layout(views, tmp_path, family):
    recipe = _recipe(tmp_path / "bad.json", features=family)
    with pytest.raises(ConfigError, match="drop_50"):
        train.main(_command(views, recipe, tmp_path / "fit"))


def test_loading_tree_entry_does_not_initialize_torch():
    import subprocess
    import sys
    subprocess.run([sys.executable, "-EsB", "-c",
                    "import sys, train, predict, gbdt.control; assert 'torch' not in sys.modules"],
                   cwd=Path(__file__).resolve().parents[1], check=True)
