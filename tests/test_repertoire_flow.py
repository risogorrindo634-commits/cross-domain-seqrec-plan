"""01 §3、§8、§9：从合成事件到冻结推理，覆盖真实的切分、遮蔽、访问和日期检查。"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("torch")
pytest.importorskip("safetensors")

import predict
import train
from adapters.panels import build
from adapters.yambda import WEEK, aggregate
from ledger.usage import UsageLedger
from model.errors import ModelError
from model.ordinal import POSITIONS, check_windows
from model.repertoire import check_repertoire
from panel_io.meta import PanelMeta
from panel_io.repertoire import FIELDS, TASKS, TRAIN_ENDS, WINDOWS
from panel_io.views import verify_view


def weekly(tmp_path):
    # 每个锚点均有当周之后不再收听和继续收听的人。故意跨批切开用户，并在第 24 周留哨兵。
    uid, week, event = (x.ravel() for x in np.indices((180, 25, 6)))
    ends = np.array([11, 13, 15, 19, 24])[uid % 5]
    data = pd.DataFrame(
        {
            "uid": uid,
            "timestamp": week * WEEK + event * 86400,
            "item_id": event % 2,
            "event_type": "listen",
            "played_ratio_pct": 90,
            "track_length_seconds": 120,
            "is_organic": uid % 2,
        }
    )
    raw = tmp_path / "events.parquet"
    data.loc[week <= ends].to_parquet(raw, index=False)
    dest = tmp_path / "weekly.parquet"
    aggregate(raw, dest, batch_size=1087, repertoire=True)
    return dest


@pytest.fixture(scope="module")
def views(tmp_path_factory):
    root = tmp_path_factory.mktemp("panels")
    path = weekly(root)
    frame = pd.read_parquet(path)
    assert set(frame.week) == set(range(24))
    assert not frame.loc[frame.week >= 20, list(FIELDS)].to_numpy().any()
    for scale in ("500m", "5b"):
        build(path, root / scale, scale, joint=True, detail="repertoire")
    return root


@pytest.mark.parametrize("scale", ["500m", "5b"])
@pytest.mark.parametrize("arm", ["TH", "CK"])
def test_end_to_end(views, scale, tmp_path, arm):
    root = views / scale
    assert {p.name for p in (root / "train").iterdir()} == set(TRAIN_ENDS)
    assert {p.name for p in (root / "inference").iterdir()} == {"A02"}
    args = []
    for anchor, end in WINDOWS.items():
        role = "train" if anchor in TRAIN_ENDS else "inference"
        path = root / role / anchor
        assert verify_view(path, f"yambda_{scale}/{anchor}", role)
        meta = PanelMeta.load(path)
        assert len(meta.columns) == 281 and meta.feature_end == end
        data = pd.read_parquet(path / "features")
        profile = data[[c.name for c in meta.columns[85:]]]
        assert not profile.loc[data.period < 4].to_numpy().any()
        assert profile.loc[data.period >= 4].to_numpy().any()
        if role == "train":
            assert tuple(meta.tasks) == TASKS
            args.extend(["--panel", str(path)])
        else:
            assert not (path / "labels.parquet").exists()
    config = json.loads(
        (Path(__file__).parents[1] / f"recipes/joint_{arm}.json").read_text()
    )
    config["train"].update(epochs=1, batch_size=32)
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(config))
    model = tmp_path / "model"
    train.main(
        [
            *args,
            "--seed",
            "17",
            "--task",
            "drop_50",
            "--recipe",
            str(recipe),
            "--out",
            str(model),
            "--quiet",
        ]
    )
    report = json.loads((model / "train_report.json").read_text())
    if arm == "CK":
        shape = report["memory"]["column_tokens"]
        assert shape["n_tokens"] == 281 and shape["encoded_tokens"] == 85
    assert len(report["data_usage"]) == 3 * (len(TASKS) + 1)
    assert max(r["cutoff"] for r in report["data_usage"]) == 19
    assert all(r.get("split") != "test" for r in report["data_usage"])
    assert not any(r["panel"].endswith("/A02") for r in report["ledger"]["reads"])
    assert report["pretrain_panels"] == [] and not report["ledger"]["unsafe_read"]
    out = tmp_path / "infer"
    predict.main(
        [
            "--model",
            str(model),
            "--panel",
            str(root / "inference/A02"),
            "--task",
            "drop_50",
            "--out",
            str(out),
            "--quiet",
        ]
    )
    result = json.loads((out / "predict_report.json").read_text())
    with pytest.raises(train.TrainError, match="01 §9"):
        train.main(
            [
                *args,
                "--seed",
                "17",
                "--task",
                "drop_50",
                "--recipe",
                str(recipe),
                "--init",
                str(model),
                "--out",
                str(tmp_path / "inherited"),
            ]
        )
    report["data_usage"][-1]["cutoff"] = 20
    (model / "train_report.json").write_text(json.dumps(report))
    with pytest.raises(predict.PredictError, match="01 §9"):
        predict.main(
            [
                "--model",
                str(model),
                "--panel",
                str(root / "inference/A02"),
                "--task",
                "drop_50",
                "--out",
                str(tmp_path / "late"),
            ]
        )
    assert result["model_latest_cutoff"] == 19 and result["n_users"] > 0
    assert pd.read_csv(out / result["result_file"]).columns.tolist() == [
        "USER_ID",
        "drop_50",
    ]
    with pytest.raises(ValueError, match="01 §8|01 §10"):
        train.main(
            [
                *args,
                "--panel",
                str(root / "inference/A02"),
                "--task",
                "drop_50",
                "--recipe",
                str(recipe),
                "--seed",
                "17",
                "--out",
                str(tmp_path / "bad"),
            ]
        )


def test_guard_views(views):
    metas = [PanelMeta.load(views / "5b/train" / k) for k in TRAIN_ENDS]
    check_windows(metas)
    m = metas[-1]
    for changed in (
        replace(m, dataset="other"),
        replace(m, anchor="R17"),
        replace(m, feature_start=m.feature_start + 1),
        replace(m, columns=m.columns[:-1]),
    ):
        with pytest.raises(ModelError, match="01 §3"):
            check_repertoire(changed, "observed")
    for i in (0, 55, 56, 84, 85, 280):
        cols = list(m.columns)
        cols[i] = replace(cols[i], group="坏分组")
        with pytest.raises(ModelError, match="01 §3"):
            check_repertoire(replace(m, columns=tuple(cols)), "baseline")
    for key in ("available_at", "label_start", "label_end"):
        table = dict(m.tasks)
        spec = table["ratio_07"]
        table["ratio_07"] = replace(spec, **{key: getattr(spec, key) + 1})
        with pytest.raises(ModelError, match="01 §8"):
            check_windows([*metas[:2], replace(m, tasks=table)])
    with pytest.raises(ModelError, match="01 §8"):
        check_windows(metas[:2])


@pytest.mark.parametrize("scale", ["500m", "5b"])
def test_bad_labels(views, scale):
    ledger = UsageLedger()
    meta = ledger.register(views / scale / "train/A01")
    r = ledger.open_labels(meta, TASKS[0], "finetune", "train", auxiliary=TASKS[1:])
    r.check_label_order(POSITIONS)
    for bad in ((), (-1,), (len(TASKS),)):
        with pytest.raises(ValueError, match="01 §8"):
            r.check_label_order(bad)
    # 只篡改已过账本的人群的内存副本，不触碰原视图。
    y = r._ordered_labels
    for a, b in ((1, 0), (np.nan, 1), (-1, 1)):
        y[0, POSITIONS[:2]] = [a, b]
        with pytest.raises(ValueError, match="01 §8"):
            r.check_label_order(POSITIONS)


def test_late_columns_and_week_rejected(views, tmp_path):
    frame = pd.read_parquet(views / "weekly.parquet")
    path = tmp_path / "bad.parquet"
    frame.loc[frame.week == 20, FIELDS[0]] = 1
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="标签期"):
        build(path, tmp_path / "late", "500m", detail="repertoire", joint=True)
    with pytest.raises(ValueError, match="01 §3"):
        build(path, tmp_path / "wrong", "500m", detail="repertoire")
    frame.loc[frame.week < 20].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="周表不完整"):
        build(path, tmp_path / "missing", "500m", detail="repertoire", joint=True)
