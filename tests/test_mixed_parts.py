"""01 §6、§7：混合分片与同一面板的内存读取必须逐人、逐列一致。"""

from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

from ledger.usage import UsageLedger
from panel_io.bridge import training_order, uses_feature_parts
from panel_io.reader import UserFilter
from panel_io.synth import SynthConfig, make_panel
from panel_io.tables import PanelIOError, ParquetSource
from panel_io.validate import validate_panel


@pytest.fixture(autouse=True)
def _parquet():
    pytest.importorskip("pyarrow")


def _parts(
    tmp_path, dataset="yambda_500m", *, numeric=3, enum=2, hist=1, static=1, periods=9
):
    panel = make_panel(
        SynthConfig(
            dataset=dataset,
            n_users=47,
            n_numeric=numeric,
            n_enum=enum,
            n_hist=hist,
            n_periods=periods,
            n_static_numeric=static,
            n_static_enum=static,
            tasks=("a", "b"),
            seed=71,
            test_share=0.25,
        )
    )
    panel.meta_json["tasks"][1].update(
        label_start=periods, label_end=periods + 3, available_at=periods + 3
    )
    if enum:
        # 用确实可由 int64 表达的值，专门抓整个分片先转 float32 的实现。
        col = panel.meta_json["columns"][numeric]
        col["n_values"] = 2**24 + 3
        panel.features[col["name"]] = np.where(
            panel.features.present == 1, 2**24 + 1, col["n_values"]
        ).astype(np.int64)
    if panel.static is not None:
        panel.static = panel.static.sample(frac=1, random_state=19).reset_index(
            drop=True
        )
    path = tmp_path / "panel"
    panel.write(path)
    (old,) = (path / "features").glob("*.parquet")
    old.unlink()
    # 各分片大小不等，批次跨越多片。
    for i, (a, b) in enumerate(((0, 1), (1, 5), (5, 22), (22, 44), (44, 47))):
        panel.features.iloc[a * periods : b * periods].to_parquet(
            path / "features" / f"{i}.parquet", index=False
        )
    return panel, path


def _whole(*args):
    pytest.fail("03 §4.1：混合分片不能把周期特征整表读入")


def _same(a, b):
    assert a.n_real == b.n_real
    np.testing.assert_array_equal(a.pad_mask, b.pad_mask)
    for x, y in zip(a, b, strict=True):
        if y is None:
            assert x is None
            continue
        assert x.dtype == y.dtype and x.shape == y.shape
        np.testing.assert_array_equal(x[: a.n_real], y[: b.n_real])
    assert not a.hist_known[a.n_real :].any()
    assert not a.static_num[a.n_real :].any()
    assert not a.static_enum[a.n_real :].any()


@pytest.mark.parametrize("dataset", ["yambda_5b", "yambda_500m", "vk_ur01_eighth"])
@pytest.mark.parametrize("mode", ["default", "global", "shard"])
@pytest.mark.parametrize("pad", [True, False])
def test_train_matches_by_user(dataset, mode, pad, tmp_path, monkeypatch):
    panel, path = _parts(tmp_path, dataset)
    monkeypatch.setattr(ParquetSource, "features", _whole)
    monkeypatch.setattr(ParquetSource, "labels", _whole)
    book, ref = UsageLedger(), UsageLedger()
    meta = book.register(path)
    reference = ref.register(meta=panel.meta(), source=panel.source())
    assert uses_feature_parts(meta)
    options = {
        "auxiliary": ("b",),
        "batch_size": 7,
        "pad_last": pad,
        "seed": 19,
        "user_filter": UserFilter(0.25, purpose="val_split", complement=True),
    }
    actual = training_order(meta, mode)
    assert actual == (
        "global" if mode == "default" and dataset != "yambda_5b" else mode
    )
    streamed = book.open_labels(
        meta, "a", "finetune", "train", shuffle=True, stream_order=actual, **options
    )
    dense = ref.open_labels(
        reference, "a", "finetune", "train", shuffle=True, **options
    )
    expected = {}
    for b in dense:
        for i, uid in enumerate(b.user_id[: b.n_real]):
            expected[uid] = tuple(c[i] for c in b)
    assert streamed.selected_users == set(expected)
    if actual == "global":
        assert streamed.order_fingerprint() == dense.order_fingerprint()
    else:
        same = book.open_labels(meta, "a", "finetune", "train", shuffle=True, **options)
        assert streamed.order_fingerprint() == same.order_fingerprint()
    with streamed.stage_features(tmp_path) if actual != "default" else nullcontext():
        for _ in range(2):
            seen = []
            for b in streamed:
                assert b.enum.dtype == b.static_enum.dtype == np.int64
                assert b.enum.strides[0] % 8 == 0
                assert not b.hist_known[b.n_real :].any()
                for i, uid in enumerate(b.user_id[: b.n_real]):
                    seen.append(uid)
                    for x, y in zip(b, expected[uid], strict=True):
                        np.testing.assert_array_equal(x[i], y)
            assert len(seen) == len(expected) and set(seen) == set(expected)
    assert list(tmp_path.iterdir()) == [path]
    if actual != "default":
        with pytest.raises(ValueError, match="03 §1"):
            next(iter(streamed))


@pytest.mark.parametrize(
    "widths", [(0, 2, 1, 1), (4, 0, 1, 0), (3, 1, 0, 0), (2, 0, 0, 1)]
)
def test_feature_batches_and_empty_axes(widths, tmp_path, monkeypatch):
    numeric, enum, hist, static = widths
    panel, path = _parts(tmp_path, numeric=numeric, enum=enum, hist=hist, static=static)
    monkeypatch.setattr(ParquetSource, "features", _whole)
    assert not validate_panel(path)
    monkeypatch.setattr(ParquetSource, "labels", _whole)
    read_labels = ParquetSource.training_labels
    monkeypatch.setattr(ParquetSource, "training_labels", _whole)
    a, b = UsageLedger(), UsageLedger()
    stream = a.open_features(a.register(path), "norm_stats", batch_size=13)
    dense = b.open_features(
        b.register(meta=panel.meta(), source=panel.source()),
        "norm_stats",
        batch_size=13,
    )
    for left, right in zip(stream, dense, strict=True):
        _same(left, right)
    assert stream.n_users == dense.n_users == 47
    # 再经显式的全局暂存检查零长度字段与整人步幅。
    monkeypatch.setattr(ParquetSource, "training_labels", read_labels)
    opts = {"batch_size": 11, "seed": 29, "shuffle": True}
    ledger, reference = UsageLedger(), UsageLedger()
    new = ledger.open_labels(
        ledger.register(path), "a", "finetune", "train", stream_order="global", **opts
    )
    old = reference.open_labels(
        reference.register(meta=panel.meta(), source=panel.source()),
        "a",
        "finetune",
        "train",
        **opts,
    )
    with new.stage_features(tmp_path):
        for left, right in zip(new, old, strict=True):
            _same(left, right)


def test_absent_and_label_availability(tmp_path, monkeypatch):
    _panel, path = _parts(tmp_path)
    monkeypatch.setattr(ParquetSource, "features", _whole)
    ledger = UsageLedger()
    b = next(
        iter(ledger.open_features(ledger.register(path), "norm_stats", batch_size=47))
    )
    assert (b.enum[:, :, 0][b.present[:, :, 0] == 0] == 2**24 + 3).all()
    assert (b.enum[:, :, 0][b.present[:, :, 0] == 1] == 2**24 + 1).all()
    assert ((b.present == 0) & (b.hist_known == 1) & (b.hist_value == 0)).any()
    assert ((b.present == 1) & (b.hist_known == 0)).any()
    assert not b.hist_known[:, -4:, :].any()
    path0 = path / "features" / "4.parquet"
    f = pd.read_parquet(path0)
    f.loc[f.period == 8, "h_000"] = 1.0
    f.to_parquet(path0, index=False)
    assert any(v.rule_id == "hist_label" for v in validate_panel(path))


@pytest.mark.parametrize("damage", ["missing", "duplicate", "null", "no_id", "no_file"])
def test_invalid_static_stops_before_iteration(tmp_path, damage):
    _, path = _parts(tmp_path)
    file = path / "static.parquet"
    frame = pd.read_parquet(file)
    if damage == "missing":
        frame = frame.iloc[1:]
    if damage == "duplicate":
        frame = pd.concat((frame, frame.iloc[:1]))
    if damage == "null":
        frame.loc[0, "user_id"] = None
    if damage == "no_id":
        frame = frame.drop(columns="user_id")
    if damage == "no_file":
        file.unlink()
    else:
        frame.to_parquet(file, index=False)
    assert any(v.rule_id == "static_available" for v in validate_panel(path))
    ledger = UsageLedger()
    with pytest.raises(ValueError, match="01 §7"):
        ledger.open_features(ledger.register(path), "norm_stats")


def test_split_user_and_other_datasets(tmp_path):
    panel, path = _parts(tmp_path)
    panel.meta_json["dataset"] = "unregistered"
    assert not uses_feature_parts(panel.meta())
    assert training_order(panel.meta(), "default") == "default"
    for i, part in enumerate((panel.features.iloc[:8], panel.features.iloc[8:45])):
        part.to_parquet(path / "features" / f"{i}.parquet", index=False)
    assert any(v.rule_id == "periods" for v in validate_panel(path))
    ledger = UsageLedger()
    with pytest.raises(PanelIOError, match="01 §6"):
        ledger.open_features(ledger.register(path), "norm_stats")


@pytest.mark.parametrize("dataset", ["yambda_500m", "yambda_5b"])
def test_train_and_predict_from_isolated_mixed_parts(tmp_path, monkeypatch, dataset):
    """真实的模型入口不能越过隔离视图，也不能把空值与整数编码混在一起。"""
    import json
    from pathlib import Path

    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import predict
    import train
    from panel_io.views import export_view

    panel = make_panel(SynthConfig(n_users=127, n_periods=9, dataset=dataset, seed=31))
    original = tmp_path / "original"
    panel.write(original)
    (part,) = (original / "features").glob("*.parquet")
    part.unlink()
    for j, rows in enumerate((panel.features.iloc[:288], panel.features.iloc[288:])):
        rows.to_parquet(original / "features" / f"{j}.parquet", index=False)
    monkeypatch.setattr(ParquetSource, "features", _whole)
    fitting, scoring = tmp_path / "fitting", tmp_path / "scoring"
    export_view(original, fitting, training=True)
    export_view(original, scoring, training=False)
    monkeypatch.setattr(ParquetSource, "labels", _whole)
    recipe = tmp_path / "recipe.json"
    options = json.loads(
        (Path(__file__).resolve().parents[1] / "recipes" / "smoke.json").read_text()
    )
    options["train"].update(epochs=1, batch_size=17)
    recipe.write_text(json.dumps(options))
    model = tmp_path / "model"
    out = tmp_path / "scores"
    assert (
        train.main(
            [
                "--panel",
                str(fitting),
                "--task",
                "churn",
                "--recipe",
                str(recipe),
                "--seed",
                "17",
                "--out",
                str(model),
                "--quiet",
            ]
        )
        == 0
    )
    report = json.loads((model / "train_report.json").read_text())
    assert report["training_order"] == [
        "global" if dataset == "yambda_500m" else "default"
    ]
    assert all(item.get("split", "train") == "train" for item in report["data_usage"])
    monkeypatch.setattr(ParquetSource, "training_labels", _whole)
    assert (
        predict.main(
            [
                "--panel",
                str(scoring),
                "--task",
                "churn",
                "--model",
                str(model),
                "--out",
                str(out),
                "--quiet",
            ]
        )
        == 0
    )
    users = pd.read_csv(out / "result_0.csv", dtype={"USER_ID": str})["USER_ID"]
    assert users.is_unique and set(users) == set(panel.eval_users["churn"].user_id)


@pytest.mark.parametrize("pad", [False, True])
def test_validation_replay_only_decodes_once(tmp_path, monkeypatch, pad):
    """03 §4.1：临时文件只含特征，含跨片尾部、缺失、超出单精度整数精度的枚举。"""
    _, path = _parts(tmp_path)
    book = UsageLedger()
    meta = book.register(path)
    reader = book.open_labels(
        meta, "a", "finetune", "train", batch_size=5, pad_last=pad,
        user_filter=UserFilter(fraction=0.6, purpose="val_split"),
    )
    before = reader.order_fingerprint(), book.to_json(), tuple(dict(row) for row in book.reads)
    reference = list(reader)
    out = tmp_path / "out"
    out.mkdir()
    original = reader._read_part
    visited = []

    def count(path):
        visited.append(path)
        return original(path)

    monkeypatch.setattr(reader, "_read_part", count)
    with reader.stage_validation(out):
        handle = reader._staged
        row_bytes = np.empty(reader._row_shape, dtype=reader._row_dtype).nbytes
        assert handle.seek(0, 2) == reader.n_users * row_bytes
        assert set(reader._row_dtype.names) == {"numeric", "present", "enum", "hist"}
        assert visited and len(visited) == len(set(visited))
        calls = len(visited)
        for _ in range(3):
            for new, old in zip(reader, reference, strict=True):
                for x, y in zip(new, old, strict=True):
                    np.testing.assert_equal(x, y)
        assert len(visited) == calls
        with pytest.raises(ValueError, match="03 §1"), reader.stage_validation(out):
            pass
    assert handle.closed and reader._staged is None and not list(out.iterdir())
    assert (reader.order_fingerprint(), book.to_json(), book.reads) == before
    assert sum(b.n_real for b in reader) == reader.n_users
    assert len(visited) == 2 * calls
