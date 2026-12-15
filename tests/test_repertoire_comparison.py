"""用真实的合成面板验证三窗树、批次补位、冻结产物和训练侧成对评估。"""

from copy import deepcopy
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
from panel_io.repertoire import TRAIN_ENDS, WIDTH
from panel_io.views import verify_view
from rsi import parallel, repertoire as audit
from rsi.run import atomic, read


@pytest.fixture(scope="module")
def panels(tmp_path_factory):
    home = tmp_path_factory.mktemp("development")
    uid, week, event = (x.ravel() for x in np.indices((480, 24, 7)))
    ends = np.array([11, 13, 15, 19, 24])[uid % 5]
    data = pd.DataFrame(dict(
        uid=uid, timestamp=week * WEEK + event * 86400, item_id=event % 3, event_type="listen",
        played_ratio_pct=60 + uid % 42, track_length_seconds=80 + uid % 190, is_organic=uid % 2,
    ))
    raw, weekly = home / "events.parquet", home / "weekly.parquet"
    data.loc[week <= ends].to_parquet(raw, index=False)
    aggregate(raw, weekly, batch_size=1301, repertoire=True)
    for scale in ("500m", "5b"):
        build(weekly, home / scale, scale, detail="repertoire", joint=True, development=True)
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
    tmp_path = tmp_path_factory.mktemp("pair")
    root = panels / "500m"
    path = root / "train"
    tree = tmp_path / "baseline"
    subprocess.run([sys.executable, "-m", "rsi.repertoire", "fit", "--train", str(path),
                    "--out", str(tree), "--seed", "17"], check=True)
    assert {p.name for p in tree.iterdir()} == {trees.TREE_FILE, "train_report.json"}
    args = [tok for a in TRAIN_ENDS for tok in ("--panel", str(path / a))]
    batch = tmp_path / "batch"
    net = batch / "TH/seed_17"
    recipe = tmp_path / "recipe.json"
    cfg = read(Path(__file__).parents[1] / "recipes/joint_TH.json")
    cfg["train"].update(epochs=1, batch_size=64)
    atomic(recipe, cfg)
    plan = parallel.plan_for(parallel.parser().parse_args([
        *args, "--task", "drop_50", "--seeds", "17", "--slots", "0", "--out", str(batch),
        "--recipe", f"TH={recipe}", "--version", "三窗核对",
    ]))
    train.main([*args, "--seed", "17", "--task", "drop_50", "--recipe", str(recipe), "--out", str(net), "--quiet"])
    atomic(batch / "plan.json", plan)
    atomic(batch / "trials.json", [])
    return root, tree, batch, net


def test_paired(fitted, monkeypatch, tmp_path):
    root, tree, batch, net = fitted
    args = (root / "development/A02", tree, batch, "TH")
    out = tmp_path / "result"
    with pytest.raises(RuntimeError, match="06 §3"):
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
    with pytest.raises(ValueError, match="06 §3"):
        audit.compare(args[0], changed, batch, "../TH", tmp_path / "invalid")
    with (changed / trees.TREE_FILE).open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="06 §3"):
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
    script = "import sys, rsi.repertoire, gbdt.repertoire; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", script], check=True)
