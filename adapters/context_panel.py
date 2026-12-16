"""准备端把每个观察日的全部收听映射到冻结的曲目向量。"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

from adapters.item_ssl import histories
from panel_io.bridge import YAMBDA_EVENTS, YAMBDA_MEDIUM
from panel_io.item_context import BASE, DIM, WIDTH
from panel_io.views import export_view, manifest


def load_context(root, cutoff, *, dataset=YAMBDA_MEDIUM):
    report = json.loads((root / "fit.json").read_text())
    path = root / "items.safetensors"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        dataset not in YAMBDA_EVENTS
        or report.get("dataset", YAMBDA_MEDIUM) != dataset
        or report["name"] != "item_context"
        or report["max_period"] != cutoff
        or report["sha256"] != digest
    ):
        raise ValueError("01 §9：预训练截止期或向量文件摘要不符")
    data = load_file(str(path))
    # 旧文件只支持 500m，且当时报告和向量文件均没有档位字段。
    if "dataset" in data or "dataset" in report:
        if ("dataset" not in data or "dataset" not in report
                or data["dataset"].dtype != np.uint8 or data["dataset"].ndim != 1
                or data["dataset"].tobytes() != dataset.encode("ascii")):
            raise ValueError("01 §9：冻结向量与报告或目标面板的事件档位不符")
    keys, vectors = pd.Index(data["keys"]), data["vectors"]
    if (
        data["end"].tolist() != [cutoff]
        or not keys.is_unique
        or vectors.shape != (len(keys), DIM)
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("01 §9：冻结向量维度、编号或截止期异常")
    # 新曲目用零向量，仍在均值分母里，不按未来频次补值。
    return (
        keys,
        np.vstack([vectors, np.zeros((1, DIM), np.float32)]),
        dict(name="item_context", max_period=cutoff, sha256=digest),
    )


def pool(events, end, users, keys, vectors):
    """按用户和相对日聚合。跨批不拆用户，显式检查事件数与周表的日计数。"""
    result = np.zeros((len(users), 84, DIM), dtype=np.float32)
    count = np.zeros((len(users), 84), dtype=np.int32)
    unseen = 0
    for x in histories(events, end):
        day = x[:, 1] // 86400 - 7 * (end - 11)
        valid = day >= 0
        if not valid.any():
            continue
        x, day = x[valid], day[valid]
        starts = np.r_[
            0, 1 + np.flatnonzero((np.diff(x[:, 0]) != 0) | (np.diff(day) != 0))
        ]
        rows = users.get_indexer(x[starts, 0])
        if (rows < 0).any():
            raise ValueError("01 §6：收听用户不在原周表中")
        ids = keys.get_indexer(x[:, 2])
        unseen += int((ids < 0).sum())
        size = np.diff(np.r_[starts, len(x)])
        result[rows, day[starts]] = (
            np.add.reduceat(vectors[ids], starts, axis=0) / size[:, None]
        )
        count[rows, day[starts]] = size
    return result, count, unseen


def build(events, source, early, frozen, out):
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    dataset = None
    for anchor, end in (("A01", 11), ("A02", 19), ("A03", 27)):
        src, dest = source / "full" / anchor, out / "full" / anchor
        meta = json.loads((src / "meta.json").read_text())
        if (
            meta["dataset"] not in YAMBDA_EVENTS
            or (dataset is not None and meta["dataset"] != dataset)
            or meta["anchor"] != anchor
            or meta["feature_end"] != end
            or meta["feature_start"] != end - 11
            or len(meta["columns"]) != BASE
            or meta["fitted"]
        ):
            raise ValueError("01 §9：需要原始十二周会话面板")
        dataset = meta["dataset"]
        keys, vectors, artifact = load_context(
            early if end == 11 else frozen, min(end, 19), dataset=dataset
        )
        parts = sorted((src / "features").glob("*.parquet"))
        uids = pd.concat(
            [pd.read_parquet(p, columns=["user_id"]).iloc[::12] for p in parts]
        )
        users = pd.Index(uids.user_id.str.slice(1).astype(np.int64))
        values, counts, unseen = pool(events, end, users, keys, vectors)
        (dest / "features").mkdir(parents=True)
        columns = [f"c_{i:03}" for i in range(BASE, WIDTH)]
        offset = 0
        for p in parts:
            frame = pd.read_parquet(p)
            stop = offset + len(frame) // 12
            daily = frame[[f"c_{i:03}" for i in range(56, 63)]].to_numpy()
            if not np.array_equal(
                np.rint(np.expm1(daily)), counts[offset:stop].reshape(-1, 7)
            ):
                raise ValueError("01 §6：逐日收听计数与会话面板不符")
            extra = pd.DataFrame(
                values[offset:stop].reshape(-1, len(columns)), columns=columns
            )
            pd.concat([frame.reset_index(drop=True), extra], axis=1).to_parquet(
                dest / "features" / p.name, index=False, compression="zstd"
            )
            offset = stop
        summary[anchor] = dict(events=int(counts.sum()), unseen=unseen, fitted=artifact)
        print(anchor, summary[anchor], flush=True)
        del values, counts, keys, vectors
        meta["columns"].extend(
            dict(name=c, kind="numeric", transform="none", group="日曲目")
            for c in columns
        )
        meta["fitted"] = [artifact]
        (dest / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        shutil.copyfile(src / "labels.parquet", dest / "labels.parquet")
        shutil.copytree(src / "eval_users", dest / "eval_users")
        export_view(
            dest,
            out / ("inference" if end == 27 else "train") / anchor,
            training=end != 27,
        )
    (out / "build.json").write_text(
        json.dumps(dict(context=summary, files=manifest(out / "full")), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("events", "source", "early", "frozen", "out"):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
