"""01 §8、§9、03 §3、§4.1。多条已登记读序共用分片解码时仍逐批对账。"""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pyarrow")
from ledger.usage import UsageLedger  # noqa: E402
from panel_io.reader import UserFilter  # noqa: E402
from panel_io.tables import ParquetSource  # noqa: E402
from test_mixed_parts import _parts  # noqa: E402
from test_shuffle import _split  # noqa: E402


def _readers(path, *, mode="global", numeric=False):
    ledger = UsageLedger()
    meta = ledger.register(path)
    task, aux = ("primary", "aux") if numeric else ("a", "b")
    group = UserFilter(fraction=0.25, purpose="val_split")
    train = ledger.open_labels(
        meta, task, "finetune", "train", user_filter=replace(group, complement=True),
        stream_order=mode, shuffle=True, seed=29, batch_size=9, auxiliary=(aux,),
    )
    stats = ledger.open_features(
        meta, "norm_stats", user_filter=UserFilter(eligible=train.selected_users),
        shuffle=False, batch_size=7,
    )
    validation = ledger.open_labels(
        meta, task, "finetune", "train", user_filter=group, batch_size=5, pad_last=False,
    )
    return ledger, train, stats, validation


def _identical(before, after):
    for a, b in zip(before, after, strict=True):
        for x, y in zip(a, b, strict=True):
            if x is None:
                assert y is None
            else:
                assert x.dtype == y.dtype and x.shape == y.shape
                np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("mode", ["global", "shard"])
@pytest.mark.parametrize("numeric", [True, False])
@pytest.mark.parametrize("held", [True, False])
def test_single_decode(tmp_path, monkeypatch, mode, numeric, held):
    if numeric:
        path = tmp_path / "numeric"
        _split(path)
    else:
        _, path = _parts(tmp_path)
    ledger, train, stats, val = _readers(path, mode=mode, numeric=numeric)
    order = [r.order_fingerprint() for r in (train, stats, val)]
    assert train.selected_users.isdisjoint(val.selected_users) and val.n_users > 0
    stamp = ledger.stamp()
    with train.stage_features(tmp_path):
        expected_train = list(train)
    expected_stats, expected_val = list(stats), list(val)
    assert all(b.label is None for b in expected_stats)
    assert not np.array_equal(expected_stats[0].user_id[:5], expected_train[0].user_id[:5])
    decoded = []
    read_part = train._read_part

    def once(part):
        assert part not in decoded
        decoded.append(part)
        return read_part(part)

    def forbidden(*args, **kwargs):
        pytest.fail("01 §8：复用时不应重新打开标签或重复解码")

    monkeypatch.setattr(train, "_read_part", once)
    for reader in (stats, val):
        monkeypatch.setattr(reader, "_read_part", forbidden)
    for method in ("training_labels", "labels"):
        monkeypatch.setattr(ParquetSource, method, forbidden)
    with train.stage_training(tmp_path, stats=stats, validation=val if held else None):
        primary = train._staged
        assert primary is stats._staged and val._staged is not primary
        validation = val._staged
        if held:
            _identical(expected_val, val)
        else:
            assert validation is None
        # 两条读序可交错访问。统计量的第二遍直方图也要与第一遍逐值一致。
        next(iter(stats))
        _identical(expected_train, train)
        _identical(expected_stats, stats)
        _identical(expected_train, train)
        _identical(expected_stats, stats)
        chosen = train.selected_users | (val.selected_users if held else frozenset())
        assert decoded == [p for p, users in train._index if chosen.intersection(users)]
    assert primary.closed and (validation is None or validation.closed)
    assert all(r._staged is None and r._staged_order is None for r in (train, stats, val))
    assert order == [r.order_fingerprint() for r in (train, stats, val)]
    assert stamp == ledger.stamp()


@pytest.mark.parametrize("fault", [
    "other_stats", "labels", "subset", "shuffle", "other_validation", "fraction",
    "train_as_validation", "auxiliary", "no_filter", "wrong_task", "overlap",
])
def test_separation(tmp_path, fault):
    _, path = _parts(tmp_path)
    ledger, train, stats, val = _readers(path)
    if fault == "other_stats":
        stats = _readers(path)[2]
    elif fault == "labels":
        stats = val
    elif fault in ("subset", "shuffle"):
        users = train.selected_users if fault == "shuffle" else frozenset(list(train.selected_users)[:3])
        stats = ledger.open_features(
            train.meta, "norm_stats", user_filter=UserFilter(eligible=users), shuffle=fault == "shuffle",
        )
    elif fault == "other_validation":
        val = _readers(path)[3]
    elif fault == "fraction":
        val = ledger.open_labels(
            train.meta, "a", "finetune", "train", user_filter=replace(val.user_filter, fraction=.1),
        )
    elif fault == "train_as_validation":
        val = train
    elif fault == "auxiliary":
        val = ledger.open_labels(
            train.meta, "a", "finetune", "train", user_filter=val.user_filter, auxiliary=("b",),
        )
    elif fault == "wrong_task":
        val = ledger.open_labels(train.meta, "b", "finetune", "train", user_filter=val.user_filter)
    elif fault == "overlap":
        val._order[0] = train._order[0]
    else:
        train.user_filter = None
    with pytest.raises(ValueError, match="01 §"), train.stage_training(tmp_path, stats=stats, validation=val):
        pass
    assert all(r._staged is None for r in (train, stats, val))


def test_cleanup_and_recovery(tmp_path):
    _, path = _parts(tmp_path)
    _, train, stats, val = _readers(path)
    with pytest.raises(OSError, match="03 §4.1"), train.stage_training(tmp_path, stats=stats, validation=val):
        primary = train._staged
        external = val._staged
        with pytest.raises(ValueError, match="01 §8"), train.stage_training(tmp_path, stats=stats):
            pass
        primary.truncate(0)
        list(stats)
    assert primary.closed and external.closed
    assert all(r._staged is None and r._staged_order is None for r in (train, stats, val))
    with train.stage_training(tmp_path, stats=stats, validation=val):
        assert sum(b.n_real for b in stats) == train.n_users
