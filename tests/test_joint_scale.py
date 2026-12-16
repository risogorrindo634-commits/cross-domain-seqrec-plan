"""桥面板视图的流式读取与逐片校验，不需要真实数据或昇腾卡。"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
from adapters.panels import build  # noqa: E402
from ledger.usage import UsageLedger  # noqa: E402
from panel_io.synth import SynthConfig, make_panel  # noqa: E402
from panel_io.tables import PanelIOError, ParquetSource  # noqa: E402
from panel_io.validate import validate_panel  # noqa: E402


def _split(path: Path):
    panel = make_panel(SynthConfig(
        n_users=107, n_numeric=7, n_enum=0, n_hist=0, n_static_numeric=0, n_static_enum=0,
        dataset="yambda_5b", tasks=("primary", "aux"), seed=13, test_share=0.25,
    ))
    panel.meta_json["tasks"][1].update(label_start=12, label_end=15, available_at=15)
    panel.write(path)
    original, = (path / "features").glob("*.parquet")
    contents = pd.read_parquet(original)
    original.unlink()
    for i, (lo, hi) in enumerate([(0, 1), (1, 11), (11, 40), (40, 106), (106, 107)]):
        contents.iloc[lo * 12:hi * 12].to_parquet(path / "features" / f"{i}.parquet", index=False)
    return panel


def _read(path, **kwargs):
    ledger = UsageLedger()
    meta = ledger.register(path)
    return ledger.open_labels(meta, "primary", "finetune", "train", auxiliary=("aux",), **kwargs)


def _prohibit_whole_panel(source):
    pytest.fail("03 §4.1：流式视图不能读取整表")


@pytest.mark.parametrize("pad", [False, True])
def test_same_examples_across_shards(tmp_path, pad, monkeypatch):
    panel = _split(tmp_path / "p")
    monkeypatch.setattr(ParquetSource, "features", _prohibit_whole_panel)
    assert not validate_panel(tmp_path / "p")
    stream = _read(tmp_path / "p", batch_size=13, pad_last=pad)
    ledger = UsageLedger()
    meta = ledger.register(meta=panel.meta(), source=panel.source())
    dense = ledger.open_labels(meta, "primary", "finetune", "train", auxiliary=("aux",),
                               batch_size=13, pad_last=pad)
    assert stream.order_fingerprint() == dense.order_fingerprint()
    assert stream.n_users == dense.n_users
    for a, b in zip(stream, dense, strict=True):
        assert np.array_equal(a.pad_mask, b.pad_mask)
        assert a.n_real == b.n_real and a.batch_size == b.batch_size
        for left, right in zip(a, b):
            np.testing.assert_equal(left[:a.n_real], right[:b.n_real])
    assert len(list(stream)) == len(stream)
    assert sum(b.n_real for b in stream) == stream.n_users


def test_shuffle_preserves_alignment_and_split(tmp_path):
    panel = _split(tmp_path / "p")
    reader = _read(tmp_path / "p", batch_size=17, shuffle=True, seed=17)
    again = _read(tmp_path / "p", batch_size=17, shuffle=True, seed=17)
    other = _read(tmp_path / "p", batch_size=17, shuffle=True, seed=29)
    assert reader.order_fingerprint() == again.order_fingerprint() != other.order_fingerprint()
    table = panel.labels.set_index("user_id")
    seen = []
    for batch, repeated in zip(reader, again, strict=True):
        assert batch.user_id.tolist() == repeated.user_id.tolist()
        ids = batch.user_id[:batch.n_real]
        assert table.loc[ids, "split"].eq("train").all()
        np.testing.assert_equal(batch.label[:len(ids)], table.loc[ids, ["primary", "aux"]].to_numpy(
            dtype=np.float32, na_value=np.nan))
        seen.extend(ids)
    assert len(seen) == len(set(seen)) == reader.n_users
    ledger = UsageLedger()
    meta = ledger.register(tmp_path / "p")
    for batch in ledger.open_features(meta, "inference", batch_size=9):
        assert batch.label is None


def test_stream_rejects_duplicate_user_at_boundary(tmp_path):
    path = tmp_path / "p"
    _split(path)
    part = path / "features" / "2.parquet"
    frame = pd.read_parquet(part)
    frame.iloc[:12, frame.columns.get_loc("user_id")] = pd.read_parquet(
        path / "features" / "1.parquet"
    ).user_id.iloc[-1]
    frame.to_parquet(part, index=False)
    assert any(v.rule_id == "periods" for v in validate_panel(path))
    with pytest.raises(PanelIOError, match="完整用户"):
        _read(path)


def test_validation_sees_corrupted_last_part_and_missing_label_user(tmp_path):
    path = tmp_path / "p"
    _split(path)
    part = path / "features" / "4.parquet"
    frame = pd.read_parquet(part)
    frame.loc[0, "c_000"] = np.inf
    frame.to_parquet(part, index=False)
    assert any(v.rule_id == "numeric_finite" for v in validate_panel(path))
    part.unlink()
    assert any("features" in v.detail for v in validate_panel(path))


def test_scale_and_device_guards(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import predict
    import train

    with pytest.raises(ValueError, match="5b"):
        build(tmp_path, tmp_path / "bad", "5b")
    # 设备约束必须在写分数前生效。用小面板走完整入口，不依赖机器上是否真的有卡。
    path = tmp_path / "p"
    make_panel(SynthConfig(n_users=80, seed=47)).write(path)
    out = tmp_path / "model"
    monkeypatch.setattr(train, "resolve_device", lambda n: torch.device("cpu"))
    train.main(["--panel", str(path), "--task", "churn", "--seed", "17", "--out", str(out)])
    monkeypatch.setattr(predict, "resolve_device", lambda n: torch.device("cpu"))
    dest = tmp_path / "pred"
    with pytest.raises(predict.PredictError, match="昇腾"):
        predict.main(["--panel", str(path), "--task", "churn", "--model", str(out),
                      "--out", str(dest), "--require-npu"])
    assert not dest.exists()


@pytest.mark.parametrize("leaves", [7, 31])
def test_fixed_boosting_prefixes_match_separate_fits(leaves):
    if importlib.util.find_spec("lightgbm") is None:
        pytest.skip("03 §2：当前环境没有安装可选树基线依赖")
    # 与正式运行一样在独立进程载入树库，避免和 torch 的 OpenMP 运行时相互干扰。
    script = "import runpy, sys\nrunpy.run_path(sys.argv[1])['_check_prefixes'](int(sys.argv[2]))"
    subprocess.run([sys.executable, "-c", script, str(Path(__file__).resolve()), str(leaves)],
                   check=True)


def _check_prefixes(leaves):
    from gbdt.yambda import fit

    rng = np.random.default_rng(13)
    x = rng.normal(size=(2300, 13)).astype(np.float32)
    y = (x[:, 3] + rng.normal(size=len(x)) > 0.7).astype(np.int32)
    full = fit(x[:2000], y[:2000], 17, leaves, 300, threads=2)
    for rounds in (50, 150):
        small = fit(x[:2000], y[:2000], 17, leaves, rounds, threads=2)
        expected = small.predict(x[2000:], num_threads=2)
        np.testing.assert_array_equal(full.predict(x[2000:], num_threads=2, num_iteration=rounds), expected)


def test_primary_counts_match_without_rereading_shards(tmp_path, monkeypatch):
    from panel_io.reader import UserFilter, training_population

    panel = _split(tmp_path / "p")
    filt = UserFilter(0.25, purpose="val_split", complement=True)
    ledger = UsageLedger()
    meta = ledger.register(meta=panel.meta(), source=panel.source())
    dense = ledger.open_labels(meta, "primary", "finetune", "train", user_filter=filt)
    expected = training_population([dense])
    assert expected["rows"] == dense.n_users == expected["users"]
    monkeypatch.setattr(ParquetSource, "features", _prohibit_whole_panel)
    for mode in ("default", "shard", "global"):
        r = _read(tmp_path / "p", user_filter=filt, seed=19, shuffle=True, stream_order=mode)
        assert training_population([r]) == expected


@pytest.mark.parametrize("dataset", ["yambda_500m", "vk_ur01_eighth"])
def test_numeric_bridge_preserves_old_training_order(tmp_path, monkeypatch, dataset):
    from panel_io.bridge import training_order, uses_feature_parts
    from panel_io.reader import UserFilter

    path = tmp_path / "p"
    panel = _split(path)
    panel.meta_json["dataset"] = dataset
    meta = panel.meta()
    assert uses_feature_parts(meta) and training_order(meta, "default") == "global"
    assert training_order(meta, "shard") == "shard"
    filt = UserFilter(0.25, purpose="val_split", complement=True)
    options = dict(auxiliary=("aux",), user_filter=filt, seed=71, batch_size=13, shuffle=True)
    ledger = UsageLedger()
    ref = ledger.register(meta=meta, source=panel.source())
    dense = ledger.open_labels(ref, "primary", "finetune", "train", **options)
    other = UsageLedger()
    registered = other.register(meta=meta, source=ParquetSource(path))
    monkeypatch.setattr(ParquetSource, "features", _prohibit_whole_panel)
    reader = other.open_labels(
        registered, "primary", "finetune", "train",
        stream_order=training_order(meta, "default"), **options,
    )
    assert reader.order_fingerprint() == dense.order_fingerprint()
    before = set(tmp_path.iterdir())
    with reader.stage_features(tmp_path):
        for a, b in zip(reader, dense, strict=True):
            # 03 §3：补位行只要求掩码相同，旧实现复用首条特征，流式实现补零。
            np.testing.assert_array_equal(a.pad_mask, b.pad_mask)
            for left, right in zip(a, b, strict=True):
                np.testing.assert_array_equal(left[:a.n_real], right[:b.n_real])
    assert set(tmp_path.iterdir()) == before
    norm = other.open_features(registered, "norm_stats", user_filter=UserFilter(eligible=reader.selected_users))
    assert sum(b.n_real for b in norm) == reader.n_users


def test_mixed_and_large_bridge_policy(tmp_path):
    from panel_io.bridge import training_order, uses_feature_parts

    mixed = make_panel(SynthConfig(dataset="yambda_500m", n_enum=1)).meta()
    assert uses_feature_parts(mixed)
    assert training_order(mixed, "default") == "global"
    large = _split(tmp_path / "p").meta()
    assert uses_feature_parts(large) and training_order(large, "default") == "default"
