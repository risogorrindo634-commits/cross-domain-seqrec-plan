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


@pytest.mark.parametrize("mode", ["global", "shard"])
@pytest.mark.parametrize("numeric", [True, False])
def test_parallel_staging_matches_all_registered_batches(tmp_path, monkeypatch, mode, numeric):
    """03 §3：用同一批已登记读者先串行后并行，比较每窗标签、统计、验证与重复读序。"""
    from contextlib import ExitStack
    from threading import Barrier
    from train import _stage_training

    paths = [tmp_path / str(i) for i in range(5)]
    windows = []
    for p in paths:
        p.mkdir()
        if numeric:
            base = p / "numeric"
            _split(base)
        else:
            _, base = _parts(p)
        windows.append(_readers(base, mode=mode, numeric=numeric))
    ledgers, readers, stats, held = zip(*windows, strict=True)
    stamps = [v.stamp() for v in ledgers]
    ordered = [*readers, *stats, held[-1]]
    before = [r.order_fingerprint() for r in ordered]
    with ExitStack() as stack:
        _stage_training(stack, tmp_path, readers, stats, held[-1], npu=False)
        expect = [list(reader) for reader in ordered]
    gate = Barrier(len(windows), timeout=20)

    def overlap(delegate):
        first = True

        def read(part):
            nonlocal first
            if first:
                first = False
                gate.wait()
            return delegate(part)
        return read

    def forbidden(*args, **kwargs):
        pytest.fail("01 §8、§9：暂存过程重新访问了标签")

    for method in ("training_labels", "labels"):
        monkeypatch.setattr(ParquetSource, method, forbidden)
    for reader in readers:
        monkeypatch.setattr(reader, "_read_part", overlap(reader._read_part))
    with ExitStack() as stack:
        _stage_training(stack, tmp_path, readers, stats, held[-1], npu=True)
        assert len({r._staged for r in readers}) == 5
        assert all(r._staged is None for r in held[:-1])
        assert all(r._staged is f._staged for r, f in zip(readers, stats, strict=True))
        assert held[-1]._staged and held[-1]._staged not in {r._staged for r in readers}
        for _ in range(2):
            for reader, expected in zip(ordered, expect, strict=True):
                _identical(expected, reader)
    assert [r.order_fingerprint() for r in ordered] == before
    assert [v.stamp() for v in ledgers] == stamps
    assert all(r._staged is None and r._staged_order is None for r in ordered)


def test_failed_window_waits_for_others_before_cleanup(tmp_path, monkeypatch):
    """03 §1：第一窗失败，较慢的后续窗也要关闭，不能遗留一份暂存或进入训练。"""
    from contextlib import ExitStack, contextmanager
    from threading import Barrier, Event
    from train import _stage_training

    base = tmp_path / "numeric"
    _split(base)
    windows = [_readers(base, numeric=True) for _ in range(3)]
    _, readers, stats, held = zip(*windows, strict=True)
    gate, failure = Barrier(3, timeout=20), Event()
    files = []

    def watch(reader, fail):
        start = reader.stage_training

        @contextmanager
        def observe(*args, **kwargs):
            gate.wait()
            if fail:
                failure.set()
                raise OSError("03 §1：模拟暂存失败")
            assert failure.wait(10)
            with start(*args, **kwargs):
                files.append(reader._staged)
                yield
        return observe

    for i, reader in enumerate(readers):
        monkeypatch.setattr(reader, "stage_training", watch(reader, i == 0))
    with pytest.raises(OSError, match="模拟暂存失败"), ExitStack() as stack:
        _stage_training(stack, tmp_path, readers, stats, held[-1], npu=True)
        pytest.fail("03 §3：失败后不应进入训练")
    assert len(files) == 2 and all(f.closed for f in files)
    assert all(r._staged is None and r._staged_order is None for r in (*readers, *stats, *held))


@pytest.mark.parametrize("npu, count", [(True, 1), (False, 3)])
def test_single_or_cpu_staging_uses_original_thread(tmp_path, npu, count, monkeypatch):
    """03 §3：单窗或处理器路径保留原串行行为。"""
    from contextlib import ExitStack
    from train import _stage_training
    import concurrent.futures

    def unexpected(*args, **kwargs):
        pytest.fail("03 §3：此处应串行准备")

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", unexpected)
    base = tmp_path / "numeric"
    _split(base)
    _, readers, stats, held = zip(*[_readers(base, numeric=True) for _ in range(count)], strict=True)
    with ExitStack() as stack:
        _stage_training(stack, tmp_path, readers, stats, held[-1], npu=npu)
        assert all(reader._staged is not None for reader in (*readers, *stats, held[-1]))


def test_five_window_staging_does_not_change_training(tmp_path, monkeypatch):
    """03 §3：同种子跑两次人工五窗。只改变文件暂存的调度，模型与训练保持相同。"""
    import json

    torch = pytest.importorskip("torch")
    weights = pytest.importorskip("safetensors.torch")
    import train
    from panel_io.synth import SynthConfig, make_panel
    from panel_io.views import export_view

    args = []
    for start in range(0, 10, 2):
        anchor = f"T{start}"
        panel = make_panel(SynthConfig(
            dataset="yambda_5b", n_users=112, n_numeric=7, n_enum=0, n_static_numeric=0,
            n_static_enum=0, n_hist=0, tasks=("drop_50",), feature_start=start, anchor=anchor,
            seed=73 + start))
        panel.meta_json["fitted"] = []
        raw = tmp_path / ("source-" + anchor)
        panel.write(raw)
        export_view(raw, tmp_path/anchor, training=True)
        args.extend(["--panel", str(tmp_path/anchor)])
    path = tmp_path/"matched.json"
    path.write_text(json.dumps(dict(
        model=dict(input_layer="columns", tasks=["drop_50"], pwm="factored", pwm_state=False,
                   d_model=16, d_col=4, n_heads=2, n_layers=1, n_bins=8, use_shortcut=False),
        train=dict(joint=True, epochs=2, batch_size=32, stream_order="global"),
    )))
    args.extend(["--recipe", str(path), "--task", "drop_50", "--seed", "29", "--quiet"])
    # 这里只比较暂存调度。合成训练一律在处理器执行，不代替现场单卡验收。
    monkeypatch.setattr(train, 'resolve_device', lambda devices: torch.device('cpu'))
    original = train._stage_training
    results = []
    for parallel in (False, True):
        dest = tmp_path / ("parallel" if parallel else "serial")

        def staging(*inputs, npu):
            assert all(r.stream_order == "global" for r in inputs[2])
            original(*inputs, npu=parallel)

        monkeypatch.setattr(train, "_stage_training", staging)
        train.main([*args, "--out", str(dest)])
        results.append((json.loads((dest/"train_report.json").read_text()),
                        weights.load_file(dest/"model.safetensors")))
    (a, w), (b, v) = results
    assert all(d.get("split") != "test" for d in a["data_usage"])
    for key in ("order_fingerprint", "data_usage", "training_population", "anchors", "metrics"):
        assert a[key] == b[key]
    assert w.keys() == v.keys() and all(torch.equal(w[name], v[name]) for name in w)
