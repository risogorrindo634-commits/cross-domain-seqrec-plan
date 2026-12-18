"""00§5、01§2.1、§9。仅使用虚构事件验证保管端，不打开任何真实数据或标签。"""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adapters import first_round as first, yambda, yambda_cut as cut
from panel_io import integrity
from panel_io.meta import MetaError


def raw_table():
    ticks = list(range(0, cut._BOUND, yambda.WEEK)) + [cut._BOUND - 1] * 2 + [cut._BOUND, cut._BOUND + 4]
    n = len(ticks)
    # 把同秒记录放在跨行组位置，故意使用与数值排序相反的曲目顺序。
    return pa.table(dict(
        uid=np.array([1] * n, np.uint32),
        item_id=np.arange(n, 0, -1, dtype=np.uint32),
        timestamp=np.array(ticks, dtype=np.uint32),
        event_type=pa.array(["listen"] * (n - 2) + ["unknown", "late"]).dictionary_encode(),
        played_ratio_pct=pa.array([123] * n, type=pa.uint16()),
        track_length_seconds=np.ones(n, np.uint32),
        is_organic=np.zeros(n, np.uint8),
    )).replace_schema_metadata({"extra": "discard"})


def change(table, name, value):
    k = table.column_names.index(name)
    rows = table.column(name).to_pylist()
    rows[4] = value
    return table.set_column(k, name, pa.array(rows))


@pytest.mark.parametrize("size", [1, 3, 33, 1000])
def test_cut_boundary_preserves_order_and_strips_metadata(tmp_path, size):
    src = tmp_path / "source.parquet"
    dst = tmp_path / "events.parquet"
    pq.write_table(raw_table(), src, row_group_size=size)
    report = cut._write(src, dst)
    got = pq.read_table(dst)
    assert got.schema.metadata is None
    assert got.to_pydict() == raw_table().slice(0, 34).to_pydict()
    assert report == dict(events_per_week=[1] * 31 + [3], listens_per_week=[1] * 31 + [3])
    with pytest.raises(MetaError, match="覆盖"):
        cut._write(src, dst)


@pytest.mark.parametrize(("name", "value"), [
    ("timestamp", None), ("timestamp", -1), ("timestamp", 2), ("timestamp", 3.5),
    ("event_type", None), ("event_type", "other"), ("uid", -2), ("uid", 2),
    ("item_id", None), ("is_organic", 2), ("track_length_seconds", None),
    ("played_ratio_pct", None),
])
def test_cut_rejects_bad_source_across_row_groups(tmp_path, name, value):
    src = tmp_path / "source.parquet"
    pq.write_table(change(raw_table(), name, value), src, row_group_size=1)
    with pytest.raises((MetaError, ValueError), match="01"):
        cut._write(src, tmp_path / "events.parquet")


@pytest.mark.parametrize("case", ["absent", "empty", "extra", "missing", "late"])
def test_cut_incomplete_inputs(tmp_path, case):
    table = raw_table()
    if case == "absent":
        table = table.slice(1)
    if case == "empty":
        table = table.slice(0, 0)
    if case == "extra":
        table = table.append_column("private", table["uid"])
    if case == "missing":
        table = table.drop(["played_ratio_pct"])
    if case == "late":
        table = table.slice(34)
    src = tmp_path / "source.parquet"
    pq.write_table(table, src)
    with pytest.raises(MetaError):
        cut._write(src, tmp_path / "events.parquet")


@pytest.mark.parametrize("issue", ["relative", "alias", "hardlink", "inside", "writable"])
def test_cut_paths_fail_closed(tmp_path, issue):
    root = tmp_path.resolve()
    trust = root / "trust"
    trust.mkdir()
    path = root / "events.parquet"
    path.touch()
    output = root / "out"
    if issue == "relative":
        path = Path("not-absolute")
    if issue == "alias":
        alias = root / "alias"
        alias.symlink_to(path)
        path = alias
    if issue == "hardlink":
        (root / "alias").hardlink_to(path)
    if issue == "inside":
        output = trust / "nested"
    with pytest.raises(MetaError):
        cut._location(trust, path, output)


def test_cut_uses_installed_release_before_reading_input(tmp_path):
    root = tmp_path.resolve()
    with pytest.raises(MetaError):
        cut.extract(trust=root / "absent", source=root / "unopened",
                    source_sha256="0" * 64, output=root / "out")
    assert not (root / "out").exists()


@pytest.mark.parametrize("case", ["ok", "wrong", "changed", "different_version"])
def test_cut_validates_digest_and_rechecks(tmp_path, monkeypatch, case):
    root = tmp_path.resolve()
    src = root / "all.parquet"
    pq.write_table(raw_table(), src)
    out = root / "out"
    source_hash = integrity.sha256_file(src)
    versions = iter(["test-1", "test-2" if case == "different_version" else "test-1"])
    # 仅替换合成测试的身份和只读挂载，保留真实读写、摘要及冻结逻辑。
    monkeypatch.setattr(first, "_authority", lambda trust: dict(version=next(versions)))
    monkeypatch.setattr(cut, "_location", lambda *args: None)
    if case == "changed":
        original = cut._write

        def change_source(source, target):
            report = original(source, target)
            source.write_bytes(b"changed")
            return report

        monkeypatch.setattr(cut, "_write", change_source)
    params = dict(trust=root / "trust", source=src, output=out,
                  source_sha256="1" * 64 if case == "wrong" else source_hash)
    if case != "ok":
        with pytest.raises(MetaError):
            cut.extract(**params)
        assert not (out / "events.parquet").exists()
        assert not (out / "origin.json").exists()
        assert out.exists() == (case != "wrong")
        return
    digest = cut.extract(**params)
    try:
        private = json.loads((out / "origin.json").read_text())
        assert private["source_sha256"] == source_hash
        assert private["events_sha256"] == digest == integrity.sha256_file(out / "events.parquet")
        assert private["first_week"] == 0 and private["last_week"] == 31
        assert "negatives_observable" not in private
        assert all(not (p.stat().st_mode & 0o222) for p in [out, *out.iterdir()])
    finally:
        out.chmod(0o700)
