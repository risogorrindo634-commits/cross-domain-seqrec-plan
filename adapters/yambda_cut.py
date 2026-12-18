"""00§5.1、01§2.1、§9。仅原始数据保管端可从 Yambda 平表截取首轮开发事件。

独立于七窗准备端。原始源不挂给准备端，两个进程均不向研究侧交付事件。
这里的覆盖计数仅作来源核查，不能代替负例可观测性声明。
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from adapters import first_round as first, yambda
from panel_io import integrity

_FIELDS = {"uid", "timestamp", "item_id", "event_type", "is_organic", "played_ratio_pct", "track_length_seconds"}
_BOUND = first.WEEKS * yambda.WEEK


def _batches(source, size=524288):
    schema = pq.ParquetFile(source).schema_arrow.remove_metadata()
    first.require(len(schema) == len(_FIELDS) and set(schema.names) == _FIELDS, "原始平表缺列或混入额外列")
    first.require(pa.types.is_integer(schema.field("timestamp").type), "原始时间须为整数相对秒")
    # 公开表的事件字典为无符号索引。按字符串读取，避免跨行组的字典内容或顺序影响截断。
    schema = schema.set(schema.get_field_index("event_type"), pa.field("event_type", pa.string()))
    data = ds.dataset(source, format="parquet", schema=schema)
    t = ds.field("timestamp")
    # 仅把开发区间交给后续计算。空值和负数必须进入校验并拒绝，不能被范围过滤悄悄吃掉。
    scanner = data.scanner(
        columns=schema.names, filter=t.is_null() | (t < _BOUND), batch_size=size,
        batch_readahead=3, fragment_readahead=1, use_threads=True,
    )
    for batch in scanner.to_batches():
        if batch.num_rows:
            yield batch.replace_schema_metadata(None)


def _write(source, destination):
    """同秒事件保留原序，跨批也核对时间。分区边界固定，输出不带上游文件元数据。"""
    allowed = pa.array(["listen", "like", "dislike", "unlike", "undislike"])
    first.require(not destination.exists() and not destination.is_symlink(), "事件输出不得覆盖")
    previous = (-1, -1)
    events = np.zeros(first.WEEKS, dtype=np.int64)
    plays = np.zeros(first.WEEKS, dtype=np.int64)
    writer = None
    try:
        for batch in _batches(source):
            yambda._check_development_events(batch)
            u, t = (batch.column(k).to_numpy() for k in ("uid", "timestamp"))
            first.require(
                t.max() < _BOUND and (int(u[0]), int(t[0])) >= previous
                and not ((u[1:] < u[:-1]) | ((u[1:] == u[:-1]) & (t[1:] < t[:-1]))).any(),
                "开发授权范围或原始事件顺序错误",
            )
            previous = int(u[-1]), int(t[-1])
            event = batch.column("event_type")
            first.require(pc.all(pc.is_in(event, value_set=allowed)).as_py(), "未登记的事件类型")
            listening = pc.equal(event, "listen")
            for name in ("played_ratio_pct", "track_length_seconds"):
                first.require(
                    not pc.any(pc.and_(listening, pc.is_null(batch.column(name)))).as_py(),
                    "原始播放记录缺失比例或时长",
                )
            week = (t // yambda.WEEK).astype(np.int64)
            events += np.bincount(week, minlength=first.WEEKS)
            plays += np.bincount(week[listening.to_numpy(zero_copy_only=False)], minlength=first.WEEKS)
            if writer is None:
                writer = pq.ParquetWriter(
                    destination, batch.schema, compression="snappy",
                    use_dictionary=["uid", "item_id", "event_type", "played_ratio_pct",
                                    "track_length_seconds", "is_organic"],
                )
            writer.write_batch(batch)
    finally:
        if writer is not None:
            writer.close()
    first.require((events > 0).all(), "开发区间缺少整周事件")
    first.require(pq.ParquetFile(destination).metadata.num_rows == int(events.sum()), "截断行数不符")
    return dict(events_per_week=events.tolist(), listens_per_week=plays.tolist())


def _location(trust, source, output):
    for i, path in enumerate((trust, source, output)):
        first.require(path.is_absolute() and path.resolve() == path and not path.is_symlink(), "路径含别名")
        for other in (trust, source)[:i]:
            first.require(not path.is_relative_to(other) and not other.is_relative_to(path), "输入与输出须隔离")
    first.checked_file(source)
    first.require(
        source.stat().st_uid != os.geteuid() and not os.access(source, os.W_OK)
        and not os.access(source.parent, os.W_OK), "原始事件须由其他账号只读交付",
    )
    first.require(output.parent.is_dir() and not output.exists(), "截断须使用独立的新目录")


def extract(*, trust, source, source_sha256, output):
    """只写受控交付目录。失败时保留未完成文件，接收方不接受没有来源登记的结果。"""
    release = first._authority(trust)
    _location(trust, source, output)
    first.require(
        first.checked_hash(source_sha256) and integrity.sha256_file(source) == source_sha256,
        "原始文件与独立来源摘要不符",
    )
    output.mkdir(mode=0o700)
    pending = output / "events.partial"
    report = _write(source, pending)
    digest = integrity.sha256_file(pending)
    first.require(
        integrity.sha256_file(source) == source_sha256 and first._authority(trust) == release,
        "截断期间版本或来源变化",
    )
    pending.rename(output / "events.parquet")
    first.save(output / "origin.json", dict(
        release=release, source_sha256=source_sha256, events_sha256=digest,
        first_week=0, last_week=first.WEEKS - 1, **report,
    ))
    first._freeze(output)
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trust", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    previous = os.umask(0o077)
    try:
        digest = extract(**vars(parser.parse_args(argv)))
    finally:
        os.umask(previous)
    print(json.dumps(dict(events_sha256=digest, registrable=False, training_authorized=False), sort_keys=True))


if __name__ == "__main__":
    main()
