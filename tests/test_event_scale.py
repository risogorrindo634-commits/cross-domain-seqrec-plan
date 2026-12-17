"""从混合收听事件到冻结网络、类别树与同人群对照。所有输入均为合成数据。"""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
from adapters.layout import JOINT_ANCHORS
from adapters.panels import build
from adapters.yambda import WEEK, aggregate
from gbdt import joint
from gbdt.yambda import categorical_indices, read_matrix
from panel_io.listens import BASE, CARDINALITIES, NUMERIC
from panel_io.meta import PanelMeta
from panel_io.session import WIDTH
from panel_io.views import manifest, view_digest


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    home = tmp_path_factory.mktemp("事件")
    # 六次播放分开三日。各批次停止周不同，保证每一窗主任务都有两类用户。
    u, w, j = (x.ravel() for x in np.indices((240, 32, 6)))
    # 停止周不能由曲目编号的余数直接算出，否则会触发饱和暂停线。
    split = np.random.default_rng(123).permutation(240) % 7
    stop = np.array([12, 14, 16, 18, 20, 28, 32])[split[u]]
    frame = pd.DataFrame(dict(
        uid=u, timestamp=w * WEEK + (j // 2) * 86400 + j, item_id=(u % 21) * 10000 + j,
        event_type="listen", played_ratio_pct=50 + u % 51, track_length_seconds=170 + j,
        is_organic=(u + j) % 2,
    ))
    raw = home / "events.parquet"
    frame.loc[w < stop].to_parquet(raw, index=False)
    for mode in ("listens", "behavior"):
        table = home / (mode + ".parquet")
        aggregate(raw, table, batch_size=209, listens=mode == "listens", sessions=mode == "behavior")
        for scale in ("5b", "500m"):
            build(table, home / mode / scale, scale, detail=mode, joint=True)
    return home


@pytest.mark.parametrize("mode", ["listens", "behavior"])
def test_scale_and_matrix(example, mode, tmp_path):
    big, small = (example / mode / s for s in ("5b", "500m"))
    ref = PanelMeta.load(big / "inference/A03")
    assert joint.check_layout(ref, True) == mode
    assert len(ref.columns) == (NUMERIC + len(CARDINALITIES) if mode == "listens" else WIDTH)
    a = joint.matrices(big / "train", big / "inference/A03", True, scratch=tmp_path)
    b = joint.matrices(small / "train", small / "inference/A03", True)
    assert isinstance(a[0], np.memmap)
    for left, right in zip(a[:6], b[:6], strict=True):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
    assert len(a[6]) == len(JOINT_ANCHORS) - 1
    for p, q in zip(a[6], b[6], strict=True):
        assert all(p[k] == q[k] for k in ("sha256", "n_train", "cutoff"))
    categories = categorical_indices(ref)
    if mode == "listens":
        assert len(categories) == 12 * len(CARDINALITIES)
        assert np.array_equal(a[0][:, categories[:6]], np.full((len(a[0]), 6), CARDINALITIES[0]))
        assert a[0][:, categories[6]].max() < CARDINALITIES[0]
        assert categories[0] == NUMERIC + 1 and categories[-1] == a[0].shape[1] - 5
    else:
        assert not categories
    for i in (0, 56, BASE, len(ref.columns) - 1):
        cols = list(ref.columns)
        cols[i] = replace(cols[i], group="冒用组")
        with pytest.raises(ValueError, match="01 §3"):
            joint.check_layout(replace(ref, columns=tuple(cols)), True)
    with pytest.raises(ValueError, match="01 §3"):
        joint.check_layout(replace(ref, dataset="unknown"), True)


@pytest.fixture(scope="module")
def fitted_tree(example, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("基线")
    if importlib.util.find_spec("lightgbm") is None:
        pytest.skip("03 §2：缺少树基线依赖")
    root = example / "listens/5b"
    # 和训练端一样隔离两套运行时。跟踪传到调参、三次拟合的实际类别位置。
    code = """
from pathlib import Path
import sys
from gbdt import joint
from gbdt.yambda import fit, categorical_indices
from panel_io.meta import PanelMeta
root, dest = map(Path, sys.argv[1:])
cats = categorical_indices(PanelMeta.load(root / "inference/A03"))
calls = []
def trace(x, y, seed, leaves, rounds, categories, *, threads):
    assert list(categories) == cats
    calls.append((seed, leaves, rounds))
    return fit(x, y, seed, leaves, rounds, categories, threads=2)
joint.fit = trace
joint.run(root / "train", root / "inference/A03", dest, joint=True)
assert [x[0] for x in calls] == [17, 17, 17, 29, 43]
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, str(root), str(tmp_path / "trees")], check=True)
    return tmp_path / "trees/gbdt"


def test_fit_categories(example, fitted_tree):
    root = example / "listens/5b"
    cats = categorical_indices(PanelMeta.load(root / "inference/A03"))
    for seed in (17, 29, 43):
        info = json.loads((fitted_tree / f"seed_{seed}/train_report.json").read_text())
        assert info["view_sha256"] == view_digest(root / "inference/A03")
        assert [a["view_sha256"] for a in info["anchors"]] == [
            view_digest(root / "train" / a) for a in list(JOINT_ANCHORS)[:-1]
        ]
        assert info["categorical_count"] == len(cats) and info["detail"] == "listens"
        assert info["features"] == (NUMERIC + len(CARDINALITIES) + 1) * 12 + 4
        assert all(r["split"] == "train" for r in info["data_usage"])


def run_network(example, mode, recipe, tmp_path, seed):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import train
    import predict

    root = example / mode / "5b"
    source = Path(__file__).parents[1] / "recipes" / f"{recipe}.json"
    raw = json.loads(source.read_text())
    raw["train"].update(epochs=1, joint=True, stream_order="global", batch_size=64)
    path, out = tmp_path / "joint.json", tmp_path / "net"
    path.write_text(json.dumps(raw))
    args = [w for a in tuple(JOINT_ANCHORS)[:-1] for w in ("--panel", str(root / "train" / a))]
    assert train.main([*args, "--task", "drop_50", "--recipe", str(path), "--quiet",
                       "--out", str(out), "--seed", str(seed)]) == 0
    report = json.loads((out / "train_report.json").read_text())
    assert [a["view_sha256"] for a in report["anchors"]] == [
        view_digest(root / "train" / a) for a in list(JOINT_ANCHORS)[:-1]
    ]
    assert report["training_order"] == ["global"] * 5
    assert all(u.get("split") != "test" and u["cutoff"] <= 23 for u in report["data_usage"])
    assert predict.main(["--panel", str(root / "inference/A03"), "--task", "drop_50",
                         "--model", str(out), "--out", str(tmp_path / "pred")]) == 0
    pred = json.loads((tmp_path / "pred/predict_report.json").read_text())
    assert pred["view_sha256"] == view_digest(root / "inference/A03")
    return path


@pytest.mark.parametrize("mode,recipe", [("listens", "listen_I"), ("behavior", "session_T")])
def test_train_and_predict(example, mode, recipe, tmp_path):
    run_network(example, mode, recipe, tmp_path, 17)


def test_verify_shared_inputs(example, tmp_path, fitted_tree):
    from panel_io.meta import meta_fingerprint
    from rsi.artifact_check import same_training_population, check_schedule, check_forecast

    root = example / "listens/5b"
    panel = root / "inference/A03"
    meta = PanelMeta.load(panel)
    spec = meta.tasks["drop_50"].eval_users
    view = dict(panel=meta.panel_id, feature_end=meta.feature_end, view_sha256=view_digest(panel),
                eval_users=spec.sha256)
    windows = [dict(panel=f"{meta.dataset}/{anchor}", feature_end=end, available_at=end + 4,
                    view_sha256=view_digest(root / "train" / anchor))
               for anchor, end in list(JOINT_ANCHORS.items())[:-1]]
    wrong = PanelMeta.load(example / "behavior/5b/inference/A03")
    for seed in (17, 29, 43):
        case = tmp_path / f"seed_{seed}"
        case.mkdir()
        run_network(example, "listens", "listen_I", case, seed)
        net = json.loads((case / "net/train_report.json").read_text())
        pred = json.loads((case / "pred/predict_report.json").read_text())
        tree = json.loads((fitted_tree / case.name / "train_report.json").read_text())
        tree.update(model=dict(meta_fingerprint=tree["meta_fingerprint"]),
                    panels=[a["panel"] for a in tree["anchors"]],
                    metrics=dict(n_train=tree["train_rows"], n_val=tree["n_val"]))
        check_schedule(tree, windows, "drop_50", seed, normalization=False)
        check_forecast(pred, windows, "drop_50", view)
        assert tree["view_sha256"] == view["view_sha256"] and tree["pred_users"] == pred["n_users"] == spec.n
        same_training_population(net, tree, fingerprint=meta_fingerprint(meta), views=windows)
        with pytest.raises(ValueError, match="特征定义"):
            same_training_population(net, tree, fingerprint=meta_fingerprint(wrong), views=windows)


@pytest.mark.parametrize("fault", ["duplicate", "negative", "oversize", "fraction"])
def test_bad_category_or_duplicate(example, tmp_path, fault):
    import shutil

    panel = tmp_path / "A02"
    shutil.copytree(example / "listens/5b/train/A02", panel)
    file, = (panel / "features").glob("*.parquet")
    x = pd.read_parquet(file)
    if fault == "duplicate":
        x = pd.concat((x, x), ignore_index=True)
    else:
        col = f"c_{NUMERIC:03}"
        x[col] = dict(negative=-1, oversize=CARDINALITIES[0] + 1, fraction=2.1)[fault]
    x.to_parquet(file, index=False)
    receipt = panel / "receipt.json"
    receipt.write_text(json.dumps(dict(json.loads(receipt.read_text()), files=manifest(panel))))
    with pytest.raises(ValueError, match="01 §6"):
        read_matrix(panel, "A02", scale="5b")


def test_reject_labels_before_hashing(monkeypatch, tmp_path):
    from panel_io import views

    def unexpected(*args):
        pytest.fail("01 §8：含有标签的推理视图不得进入摘要计算")

    (tmp_path / "receipt.json").write_text("{}")
    (tmp_path / "labels.parquet").touch()
    monkeypatch.setattr(views, "manifest", unexpected)
    with pytest.raises(ValueError, match="预测视图不得带标签"):
        views.verify_view(tmp_path, "yambda_5b/A03", "inference")


def test_backend_imports():
    subprocess.run([sys.executable, "-c", "import sys, gbdt.joint; assert 'torch' not in sys.modules"], check=True)


def test_context_scope_and_cutoff(example, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from adapters.context_panel import build as extend, load_context
    from adapters.item_ssl import fit as fit_items
    from panel_io.bridge import YAMBDA_LARGE, YAMBDA_MEDIUM
    from panel_io.meta import meta_fingerprint

    source, dest = tmp_path / "base", tmp_path / "context"
    raw = example / "events.parquet"
    build(example / "listens.parquet", source, "5b", detail="session", joint=True)
    early, frozen = tmp_path / "early", tmp_path / "fit"
    fit_items(raw, early, 11, scale="5b")
    fit_items(raw, frozen, 19, scale="5b")
    with pytest.raises(ValueError, match="01 §3"):
        fit_items(raw, tmp_path / "bad", 11, scale="50m")
    with pytest.raises(ValueError, match="01 §9"):
        load_context(frozen, 19)
    extend(raw, source, early, frozen, dest)
    first, second = (PanelMeta.load(dest / "train" / a) for a in ("A01", "A02"))
    current = PanelMeta.load(dest / "inference/A03")
    assert first.dataset == second.dataset == current.dataset == YAMBDA_LARGE
    assert first.fitted != second.fitted and second.fitted == current.fitted
    assert meta_fingerprint(second) == meta_fingerprint(current)
    assert joint.check_layout(current, False) == "context"
    result = joint.matrices(dest / "train", dest / "inference/A03", False)
    assert len(result[6]) == 1 and result[6][0]["panel"] == second.panel_id
    with pytest.raises(ValueError, match="01 §9"):
        joint.matrices(dest / "train", dest / "inference/A03", True)
    with pytest.raises(ValueError, match="01 §9"):
        joint.check_layout(replace(current, fitted=first.fitted), False)
    # 单独篡改报告的档位，摘要覆盖的向量文件仍标明实际拟合时的档位。
    info = frozen / "fit.json"
    info.write_text(json.dumps(dict(json.loads(info.read_text()), dataset=YAMBDA_MEDIUM)))
    with pytest.raises(ValueError, match="档位"):
        load_context(frozen, 19)


def test_changed_vocabulary(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from adapters import item_ssl

    scans = iter((1, 2))

    def histories(*_):
        key = next(scans)
        yield np.array([[0, k * WEEK, key] for k in range(12)])

    monkeypatch.setattr(item_ssl, "histories", histories)
    with pytest.raises(ValueError, match="词表外"):
        item_ssl.fit(tmp_path / "events", tmp_path / "fit", 11, scale="5b")


def test_pre_scale_artifact_is_medium_only(tmp_path):
    pytest.importorskip("torch")
    save = pytest.importorskip("safetensors.numpy").save_file
    import hashlib
    from adapters.context_panel import load_context
    from panel_io.bridge import YAMBDA_LARGE
    from panel_io.item_context import DIM

    file = tmp_path / "items.safetensors"
    save(dict(keys=np.array([1]), vectors=np.ones((1, DIM), dtype=np.float32),
              end=np.array([19])), str(file))
    (tmp_path / "fit.json").write_text(json.dumps(
        dict(name="item_context", max_period=19, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    ))
    assert load_context(tmp_path, 19)[0].tolist() == [1]
    with pytest.raises(ValueError, match="01 §9"):
        load_context(tmp_path, 19, dataset=YAMBDA_LARGE)
