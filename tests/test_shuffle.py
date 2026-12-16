"""5B 视图的流式读取与逐片校验，不需要真实数据或昇腾卡。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
from ledger.usage import UsageLedger
from model.config import ConfigError, load_recipe
from panel_io.reader import UserFilter
from panel_io.synth import SynthConfig, make_panel
from panel_io.tables import ParquetSource


def _split(path: Path):
    panel = make_panel(
        SynthConfig(
            n_users=107,
            n_numeric=7,
            n_enum=0,
            n_hist=0,
            n_static_numeric=0,
            n_static_enum=0,
            dataset="yambda_5b",
            tasks=("primary", "aux"),
            seed=13,
            test_share=0.25,
        )
    )
    panel.meta_json["tasks"][1].update(label_start=12, label_end=15, available_at=15)
    panel.write(path)
    (original,) = (path / "features").glob("*.parquet")
    contents = pd.read_parquet(original)
    original.unlink()
    for i, (lo, hi) in enumerate([(0, 1), (1, 11), (11, 40), (40, 106), (106, 107)]):
        contents.iloc[lo * 12 : hi * 12].to_parquet(
            path / "features" / f"{i}.parquet", index=False
        )
    return panel


def _read(path, **kwargs):
    ledger = UsageLedger()
    meta = ledger.register(path)
    return ledger.open_labels(
        meta, "primary", "finetune", "train", auxiliary=("aux",), **kwargs
    )


def _prohibit_whole_panel(source):
    pytest.fail("03 §4.1：流式视图不能读取整表")


@pytest.mark.parametrize("mode", ["global", "shard"])
@pytest.mark.parametrize("pad", [False, True])
def test_staged_matches_actual_order(tmp_path, monkeypatch, mode, pad):
    path = tmp_path / "p"
    panel = _split(path)
    monkeypatch.setattr(ParquetSource, "features", _prohibit_whole_panel)
    opts = {
        "batch_size": 11,
        "pad_last": pad,
        "seed": 17,
        "shuffle": True,
        "user_filter": UserFilter(fraction=0.25, purpose="val_split", complement=True),
    }
    new = _read(path, stream_order=mode, **opts)
    baseline = _read(path, **opts)
    book = UsageLedger()
    meta = book.register(meta=panel.meta(), source=panel.source())
    dense = book.open_labels(
        meta, "primary", "finetune", "train", auxiliary=("aux",), **opts
    )
    base = dense if mode == "global" else baseline
    assert new.selected_users == baseline.selected_users == dense.selected_users
    assert new.order_fingerprint() == base.order_fingerprint()
    assert dense.order_fingerprint() != baseline.order_fingerprint()
    with pytest.raises(ValueError, match="03 §1"):
        list(new)
    out = tmp_path / "out"
    out.mkdir()
    with new.stage_features(out):
        with pytest.raises(ValueError, match="03 §1"), new.stage_features(out):
            pass
        handle = new._staged
        for _ in range(2):
            for left, right in zip(new, base, strict=True):
                assert left.n_real == right.n_real
                assert np.array_equal(left.pad_mask, right.pad_mask)
                for a, b in zip(left, right):
                    np.testing.assert_equal(a[: left.n_real], b[: right.n_real])
        pairs = list(zip(new, new, strict=True))
        assert len(pairs) == len(new)
        for first, second in pairs:
            np.testing.assert_equal(first.user_id, second.user_id)
            np.testing.assert_equal(first.numeric, second.numeric)
    assert handle.closed and new._staged is None and not list(out.iterdir())
    with pytest.raises(ValueError, match="03 §1"):
        next(iter(new))


def test_abandon_and_truncate(tmp_path):
    path = tmp_path / "p"
    _split(path)
    reader = _read(path, stream_order="global", shuffle=True, seed=43)
    with pytest.raises(OSError, match="03 §4.1"), reader.stage_features(tmp_path):
        handle = reader._staged
        handle.truncate(0)
        list(reader)
    assert handle.closed and reader._staged is None
    with reader.stage_features(tmp_path):
        assert sum(b.n_real for b in reader) == reader.n_users


def test_disallows_wrong_stage(tmp_path):
    path = tmp_path / "p"
    _split(path)
    with pytest.raises(ValueError, match="03 §3"):
        _read(path, stream_order="global", shuffle=False)
    with pytest.raises(ValueError, match="03 §3"):
        _read(path, stream_order="random", shuffle=True)
    reader = _read(path)
    with pytest.raises(ValueError, match="03 §1"), reader.stage_features(tmp_path):
        pass
    ledger = UsageLedger()
    m = ledger.register(path)
    from ledger.usage import LedgerError

    with pytest.raises(LedgerError, match="01 §8"):
        ledger.open_labels(
            m, "primary", "finetune", "test", stream_order="global", shuffle=True
        )
    with pytest.raises(TypeError):
        ledger.open_features(m, "inference", stream_order="global")


def test_invalid_order_recipe(tmp_path):
    path = tmp_path / "trial.json"
    path.write_text('{"model":{"tasks":["primary"]},"train":{"stream_order":true}}')
    with pytest.raises(ConfigError, match="03 §3"):
        load_recipe(path, tasks=("primary",))


@pytest.mark.parametrize("mode", ["features", "ladder", "train", "aux", "shuffle", "dense", "default"])
def test_reject_invalid_validation_stage(tmp_path, mode):
    """只有账本中的单任务分片验证读取器能暂存其特征。"""
    path = tmp_path / "p"
    panel = _split(path)
    book = UsageLedger()
    if mode == "dense":
        meta = book.register(meta=panel.meta(), source=panel.source())
    else:
        meta = book.register(path)
    select = UserFilter(
        fraction=0.25, purpose="ladder" if mode == "ladder" else "val_split",
        complement=mode == "train",
    )
    if mode == "features":
        reader = book.open_features(meta, "inference", user_filter=select)
    else:
        reader = book.open_labels(
            meta, "primary", "finetune", "train", shuffle=mode == "shuffle",
            auxiliary=("aux",) if mode == "aux" else (),
            user_filter=None if mode == "default" else select,
        )
    with pytest.raises(ValueError, match="03 §1"), reader.stage_validation(tmp_path):
        pass


def test_truncated_validation_and_retry(tmp_path):
    path = tmp_path / "p"
    _split(path)
    book = UsageLedger()
    reader = book.open_labels(
        book.register(path), "primary", "finetune", "train",
        user_filter=UserFilter(fraction=0.25, purpose="val_split"),
    )
    with pytest.raises(OSError, match="03 §4.1"), reader.stage_validation(tmp_path):
        handle = reader._staged
        handle.truncate(0)
        list(reader)
    assert handle.closed and reader._staged is None
    with reader.stage_validation(tmp_path):
        assert sum(b.n_real for b in reader) == reader.n_users > 0


@pytest.mark.parametrize("one_class", [False, True])
def test_validation_one_forward_per_batch(tmp_path, one_class):
    """02 §8、03 §3：同一批只前向一次。拿不到标签、无补位，且与逐项调用评测器一致。"""
    torch = pytest.importorskip("torch")
    from evaluator.metrics import weighted_ap, weighted_auc
    from model.loop import evaluate, score_reader

    path = tmp_path / "p"
    _split(path)
    ledger = UsageLedger()
    reader = ledger.open_labels(
        ledger.register(path), "primary", "finetune", "train", batch_size=7,
        user_filter=UserFilter(fraction=0.65, purpose="val_split"),
    )

    class Model(torch.nn.Module):
        calls = 0

        def forward(self, batch):
            assert batch.label is None
            assert not self.training
            self.calls += 1
            return batch.numeric[:, 0, 0] * batch.present[:, 0, 0]

    class Once:
        used = False

        def __iter__(self):
            assert not self.used
            self.used = True
            for batch in reader:
                yield batch._replace(label=np.zeros_like(batch.label)) if one_class else batch

    model = Model()
    device = torch.device("cpu")
    with reader.stage_validation(tmp_path):
        loss, auc, ap, n = evaluate(model, Once(), device)
        assert np.isfinite(loss) and n == reader.n_users and model.calls == len(reader)
        ref = score_reader(model, Once(), device)
        assert len(ref.label) == len(ref.user_id) == len(ref.score) == n
        assert "" not in ref.user_id
        if one_class:
            assert auc is ap is None
        else:
            labels, scores = np.asarray(ref.label), np.asarray(ref.score)
            assert auc == weighted_auc(labels, scores)
            assert ap == weighted_ap(labels, scores)
