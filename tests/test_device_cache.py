"""01 §8、03 §3、§4.1。设备批次只复用本次训练的已登记读序和监督。"""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("safetensors")

import train  # noqa: E402
from ledger.usage import UsageLedger  # noqa: E402
from model.joint import AnchorBatches  # noqa: E402
from model.loop import CachedBatches, TrainError, iter_tensor_batches  # noqa: E402
from panel_io.reader import UserFilter  # noqa: E402
from panel_io.synth import SynthConfig, make_panel  # noqa: E402
from panel_io.views import export_view  # noqa: E402
from test_joint import _panel  # noqa: E402
from test_shuffle import _split  # noqa: E402

CPU = torch.device("cpu")


def _reader(*, val=False, shuffle=False, auxiliary=(), fraction=0.25, batch_size=13):
    panel = make_panel(SynthConfig(n_users=109, tasks=("main", "other"), seed=43))
    ledger = UsageLedger()
    meta = ledger.register(meta=panel.meta(), source=panel.source())
    return ledger.open_labels(
        meta, task="main", split="train", use="finetune", seed=17, batch_size=batch_size,
        auxiliary=auxiliary, shuffle=shuffle,
        user_filter=UserFilter(fraction=fraction, purpose="val_split", complement=not val),
    )


def _same(left, right):
    for a, b in zip(left, right, strict=True):
        if torch.is_tensor(a):
            torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=True)
        else:
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("val", [False, True])
def test_replay_order_budget_and_device(val):
    reader = _reader(val=val, shuffle=not val, auxiliary=() if val else ("other",))
    expected = list(iter_tensor_batches(reader, CPU))
    size = sum(t.numel() * t.element_size() for b in expected for t in b if torch.is_tensor(t))
    assert 0 < expected[-1].pad_mask.sum() < reader.batch_size
    cached = CachedBatches(reader, CPU, available_bytes=size, validation=val)
    assert cached.summary() == {"batches": len(expected), "tensor_bytes": size}
    for _ in range(2):
        for actual, ref in zip(iter_tensor_batches(cached, CPU), expected, strict=True):
            _same(actual, ref)
    with pytest.raises(TrainError, match="03 §4.1"):
        CachedBatches(reader, CPU, available_bytes=size - 1, validation=val)
    with pytest.raises(TrainError, match="03 §4.1"):
        next(iter_tensor_batches(cached, torch.device("meta")))


@pytest.mark.parametrize("args,validation", [
    (dict(), True), (dict(val=True), False),
    (dict(val=True, shuffle=True), True), (dict(val=True, auxiliary=("other",)), True),
])
def test_forbid_validation_leak(args, validation):
    with pytest.raises(TrainError, match="01 §8"):
        CachedBatches(_reader(**args), CPU, available_bytes=2**24, validation=validation)


def test_reject_unfiltered_features_and_mixed_anchors():
    book = UsageLedger()
    panel = _panel()
    meta = book.register(meta=panel.meta(), source=panel.source())
    features = book.open_features(meta, use="norm_stats")
    unlabeled_split = book.open_labels(meta, "drop_50", "finetune", "train")
    for part in (features, unlabeled_split, AnchorBatches([_reader(), _reader(val=True)], 3)):
        with pytest.raises(TrainError, match="01 §8"):
            CachedBatches(part, CPU, available_bytes=2**22, validation=False)
    with pytest.raises(TrainError, match="01 §8"):
        CachedBatches(AnchorBatches([_reader(val=True)], 3), CPU, available_bytes=2**22, validation=True)


def _compare(tmp_path: Path, args, cfg):
    filename = tmp_path / "recipe.json"
    filename.write_text(json.dumps(cfg))
    common = [*args, "--seed", "17", "--recipe", str(filename), "--quiet"]
    reports = []
    for name, extra in (("default", []), ("cache", ["--device-cache-mib", "8"])):
        out = tmp_path / name
        assert train.main([*common, "--out", str(out), *extra]) == 0
        assert {p.name for p in out.iterdir()} == {"model.safetensors", "config.json", "train_report.json"}
        reports.append(json.loads((out / "train_report.json").read_text()))
    a, b = reports
    for key in ("metrics", "order_fingerprint", "data_usage", "ledger", "val_split",
                "training_order", "training_population", "recipe_sha256"):
        assert a[key] == b[key]
    for x, y in zip(a["epochs"], b["epochs"], strict=True):
        assert all(val == y[k] for k, val in x.items() if k != "seconds")
    for key in ("config.json", "model.safetensors"):
        assert (tmp_path / "default" / key).read_bytes() == (tmp_path / "cache" / key).read_bytes()
    assert "device_cache" not in a["memory"]
    info = b["memory"]["device_cache"]
    assert info["limit_bytes"] == 8 * 1024**2
    assert info["train"]["tensor_bytes"] > 0 and info["train"]["batches"] > 0
    assert (info["validation"] is None) == (b["val_split"]["n_val"] == 0)
    assert sum((info[k] or {}).get("tensor_bytes", 0) for k in ("train", "validation")) <= info["limit_bytes"]


def test_joint_training_with_unavailable_auxiliary(tmp_path):
    args = ["--task", "drop_50"]
    for panel in (_panel(late=True), _panel(4)):
        path = tmp_path / panel.meta().anchor
        panel.write(path)
        args.extend(["--panel", str(path)])
    cfg = dict(
        model=dict(input_layer="projection", n_layers=0, tasks=["drop_50", "aux"]),
        train=dict(joint=True, aux_weight=0.5, epochs=2, batch_size=32),
    )
    _compare(tmp_path, args, cfg)


@pytest.mark.parametrize("mode,fraction", [("global", 0.25), ("shard", 0.25), ("default", 1.e-8)])
def test_sharded_training_with_padding(tmp_path, mode, fraction):
    path = tmp_path / "panel"
    _split(tmp_path / "source")
    export_view(tmp_path / "source", path, training=True)
    cfg = dict(
        model=dict(input_layer="projection", n_layers=0),
        train=dict(epochs=2, batch_size=11, stream_order=mode, val_fraction=fraction),
    )
    _compare(tmp_path, ["--panel", str(path), "--task", "primary"], cfg)


def test_negative_budget_stops_before_reading(tmp_path):
    args = ["--task", "primary", "--panel", str(tmp_path / "missing"), "--seed", "17",
            "--out", str(tmp_path / "out"), "--device-cache-mib", "-1"]
    with pytest.raises(TrainError, match="03 §4.1"):
        train.main(args)
    assert not (tmp_path / "out").exists()


def test_budget_is_shared_and_temporary_files_close(tmp_path, monkeypatch):
    source, panel, out = (tmp_path / k for k in ("source", "panel", "out"))
    _split(source)
    export_view(source, panel, training=True)
    # 单个补齐批小于 1 MiB，训练和验证各一批时合计超过 1 MiB。
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(dict(
        model=dict(input_layer="projection", n_layers=0),
        train=dict(epochs=2, batch_size=2048, stream_order="global"),
    )))
    monkeypatch.setattr(train, "train_epochs", lambda *a, **kw: pytest.fail("03 §4.1：超预算仍进入训练"))
    with pytest.raises(TrainError, match="03 §4.1"):
        train.main([
            "--panel", str(panel), "--task", "primary", "--out", str(out), "--recipe", str(recipe),
            "--device-cache-mib", "1", "--seed", "17", "--quiet",
        ])
    assert not list(out.iterdir())


@pytest.mark.parametrize("fault", ["missing", "short", "mask"])
def test_reject_incomplete_replay(monkeypatch, fault):
    reader = _reader()
    original = type(reader).__iter__

    def incomplete(source):
        for i, batch in enumerate(original(source)):
            if i == 0:
                if fault == "short":
                    continue
                if fault == "missing":
                    batch = batch._replace(label=None)
                if fault == "mask":
                    batch = batch._replace(pad_mask=np.zeros_like(batch.pad_mask))
            yield batch

    monkeypatch.setattr(type(reader), "__iter__", incomplete)
    with pytest.raises(TrainError, match="01 §8" if fault == "missing" else "03 §3"):
        CachedBatches(reader, CPU, available_bytes=2**24, validation=False)
