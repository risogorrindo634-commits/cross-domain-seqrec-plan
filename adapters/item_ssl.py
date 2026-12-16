"""Yambda 全历史曲目自监督。准备端只看收听事件，不接触任务标签。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import nn
from safetensors.numpy import save_file

from adapters.layout import LAYOUTS
from adapters.yambda import WEEK
from panel_io.item_context import DIM

BINS = 128
SEED = 17


def histories(path, end, batch_size=524288):
    """先按观察截止期及类型过滤，保留批尾用户以免漏掉跨批相邻曲目。"""
    if end not in (11, 19, 27):
        raise ValueError("01 §9：未登记的历史窗口")
    tail = np.empty((0, 3), dtype=np.int64)
    columns = ["uid", "timestamp", "item_id", "event_type"]
    for b in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=batch_size):
        b = b.filter(
            pc.and_(
                pc.equal(b["event_type"], "listen"),
                pc.less(b["timestamp"], (end + 1) * WEEK),
            )
        )
        if not b.num_rows:
            continue
        x = np.column_stack([b[k].to_numpy(zero_copy_only=False) for k in columns[:3]])
        if x.dtype.kind not in "iu" or (x < 0).any():
            raise ValueError("01 §3：非法收听时间或编号")
        x = np.concatenate([tail, x.astype(np.int64)])
        if (np.diff(x[:, 0]) < 0).any() or (
            (np.diff(x[:, 0]) == 0) & (np.diff(x[:, 1]) < 0)
        ).any():
            raise ValueError("01 §3：用户或收听顺序异常")
        cut = np.searchsorted(x[:, 0], x[-1, 0])
        if cut:
            yield x[:cut]
        tail = x[cut:].copy()
    if len(tail):
        yield tail


def contexts(x):
    """预测同一用户前后曲目，首尾使用专门的边界类，单次收听也参与。"""
    key = ((x[:, 2] * 2654435761) & 0xFFFFFFFF) >> 25
    same = x[1:, 0] == x[:-1, 0]
    return np.r_[BINS, np.where(same, key[:-1], BINS)], np.r_[
        np.where(same, key[1:], BINS), BINS
    ]


def encode(counts):
    """按曲目汇总交叉熵的充分统计量，双向预测另一侧的邻曲分布。"""
    torch.manual_seed(SEED)
    net = nn.Sequential(
        nn.Linear(BINS + 1, 64), nn.GELU(), nn.Linear(64, DIM), nn.LayerNorm(DIM)
    )
    head = nn.Linear(DIM, BINS + 1)
    optimizer = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=0.003)
    rng = np.random.default_rng(SEED)
    losses = []
    for _ in range(6):
        order = rng.permutation(len(counts))
        total = 0.0
        for start in range(0, len(order), 4096):
            batch = torch.from_numpy(counts[order[start : start + 4096]]).float()
            n = batch[:, 0].sum(1)
            freq = batch / n[:, None, None]
            logits = head(net(freq.sqrt()))
            # 高频曲目权重取平方根，降低头部流量对共享编码器的支配。
            per = -(logits.log_softmax(-1) * freq.flip(1)).sum(-1).mean(1)
            w = n.sqrt()
            loss = (per * w).sum() / w.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(n)
        losses.append(total / len(counts))
    vectors = []
    with torch.no_grad():
        for start in range(0, len(counts), 4096):
            stats = torch.from_numpy(counts[start : start + 4096]).float()
            freq = stats / stats.sum(-1, keepdim=True)
            vectors.append(net(freq.sqrt()).mean(1).numpy())
    return np.concatenate(vectors), losses


def fit(path, out, end, *, scale="500m"):
    if scale not in ("500m", "5b"):
        raise ValueError("01 §3：曲目自监督仅登记 500m 和 5b 两档事件")
    dataset = LAYOUTS[scale].dataset
    if end not in (11, 19):
        raise ValueError("01 §9：曲目自监督只允许 A01 或 A02 特征截止期")
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    for x in histories(path, end):
        seen.update(pd.unique(x[:, 2]).tolist())
    if not seen:
        raise ValueError("01 §9：自监督历史为空")
    vocab = pd.Index(sorted(seen), dtype="int64")
    del seen
    print("曲目数", len(vocab), flush=True)
    # 5B 的事件总数超过有符号 32 位范围，不依赖单个邻曲桶一定足够稀疏。
    counts = np.zeros((len(vocab), 2, BINS + 1), dtype=np.int64 if scale == "5b" else np.int32)
    weeks = np.zeros(end + 1, dtype=np.int64)
    for x in histories(path, end):
        ids = vocab.get_indexer(x[:, 2])
        if (ids < 0).any():
            raise ValueError("01 §9：自监督二次扫描发现词表外曲目")
        weeks += np.bincount(x[:, 1] // WEEK, minlength=end + 1)
        for side, targets in enumerate(contexts(x)):
            np.add.at(counts[:, side], (ids, targets), 1)
    if (weeks == 0).any() or not (counts.sum(axis=(0, 2)) == weeks.sum()).all():
        raise ValueError("01 §9：历史周不完整或相邻记录计数异常")
    vectors, loss = encode(counts)
    file = out / "items.safetensors"
    save_file(
        # 将数据档位放进摘要覆盖的文件。仅修改报告不能跨档复用词表。
        {"keys": vocab.to_numpy(), "vectors": vectors, "end": np.array([end]),
         "dataset": np.frombuffer(dataset.encode("ascii"), dtype=np.uint8).copy()},
        str(file),
    )
    with file.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        name="item_context", dataset=dataset,
        max_period=end,
        sha256=checksum,
        events=int(weeks.sum()),
        weeks=weeks.tolist(),
        items=len(vocab),
        loss=loss,
        seed=SEED,
    )
    (out / "fit.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("events", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--end", type=int, choices=(11, 19), required=True)
    p.add_argument("--scale", choices=("500m", "5b"), default="500m")
    args = p.parse_args()
    fit(args.events, args.out, args.end, scale=args.scale)
