"""从稀疏周表构建 12 周面板，完整校验后导出相互隔离的视图。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from adapters.yambda import FIELDS, WEEKS
from panel_io.tables import canonical_user_digest
from panel_io.views import export_view, manifest

TASK = "drop_50"
ANCHORS = {"A01": 11, "A02": 19, "A03": 27}
WIDTH = len(FIELDS)
GROUPS = ["活跃"] * 5 + ["反馈"] * 4 + ["比例", "比例", "时长", "间隔", "比例"]


def split_of(uid):
    digest = hashlib.blake2b(("yambda/split/v1|" + uid).encode(), digest_size=8).digest()
    return "test" if int.from_bytes(digest, "big") % 5 == 0 else "train"


def target(q, e):
    """最近四周包含锚点。必须下降超过一半，未来四周不完整时不能判为流失。"""
    if q.shape[1] < e + 5:
        raise ValueError("01 §8：标签观察期未结束")
    h, f = q[:, e - 3 : e + 1].sum(1), q[:, e + 1 : e + 5].sum(1)
    return pd.array(np.where(h < 20, np.nan, 2 * f < h), dtype="Int8")


def features(data):
    """14 列原值和仅在窗口内回看的四周均值、标准差、最大值。缺席期输出零。"""
    present = data[:, :, 0] > 0
    x = np.log1p(data)
    parts = [x]
    for fn in (np.mean, np.std, np.max):
        parts.append(
            np.stack([fn(x[:, max(0, i - 3) : i + 1], axis=1) for i in range(x.shape[1])], axis=1)
        )
    return np.concatenate(parts, axis=2) * present[:, :, None], present


def users_per_part(path, limit=4096):
    """不拆开用户。周表保留原始顺序，写出的不透明编号定长以维持字典序。"""
    pending = pd.DataFrame()
    last = -1
    for record in pq.ParquetFile(path).iter_batches(batch_size=65536):
        frame = pd.concat([pending, record.to_pandas()], ignore_index=True)
        if not frame.uid.is_monotonic_increasing or not frame.week.between(0, WEEKS - 1).all():
            raise ValueError("01 §6：用户顺序或周号错误")
        keys = frame.uid.unique()
        cut = ((len(keys) - 1) // limit) * limit
        for i in range(0, cut, limit):
            lo, hi = frame.uid.searchsorted([keys[i], keys[i + limit]])
            if keys[i] <= last:
                raise ValueError("01 §6：分片用户乱序")
            last = keys[i + limit - 1]
            yield frame.iloc[lo:hi]
        pending = frame.iloc[frame.uid.searchsorted(keys[cut]) :].copy()
    if not pending.empty:
        yield pending


def build(path, root, scale):
    root.mkdir(parents=True, exist_ok=False)
    columns = [f"c_{i:03}" for i in range(4 * WIDTH)]
    labels = {a: [] for a in ANCHORS}
    for a in ANCHORS:
        (root / "full" / a / "features").mkdir(parents=True)
    for part, frame in enumerate(users_per_part(path)):
        if frame.duplicated(["uid", "week"]).any():
            raise ValueError("01 §6：同一用户同一周重现")
        idx, ids = pd.factorize(frame.uid, sort=True)
        users = [f"u{int(i):010}" for i in ids]
        raw = np.zeros((len(ids), WEEKS, WIDTH), dtype=np.float32)
        raw[idx, frame.week.to_numpy()] = frame[list(FIELDS)].to_numpy()
        for a, e in ANCHORS.items():
            # 锚点之前从未出现的用户不能靠未来事件进入特征表。
            keep = raw[:, : e + 1, 0].sum(1) > 0
            u = np.asarray(users)[keep]
            y = target(raw[keep, :, 2], e)
            labels[a].append(pd.DataFrame(dict(user_id=u, split=[split_of(i) for i in u], drop_50=y)))
            f, present = features(raw[keep, e - 11 : e + 1])
            x = pd.DataFrame(f.reshape(-1, len(columns)), columns=columns)
            x.insert(0, "present", present.ravel().astype("int8"))
            x.insert(0, "period", np.tile(np.arange(12, dtype="int16"), len(u)))
            x.insert(0, "user_id", np.repeat(u, 12))
            x.to_parquet(root / "full" / a / "features" / f"part-{part:05}.parquet", index=False)
    summary = {}
    for a, e in ANCHORS.items():
        d = root / "full" / a
        lab = pd.concat(labels[a], ignore_index=True)
        lab.to_parquet(d / "labels.parquet", index=False)
        listed = lab.loc[(lab.split == "test") & lab[TASK].notna(), ["user_id"]]
        (d / "eval_users").mkdir()
        listed.to_parquet(d / "eval_users" / f"{TASK}.parquet", index=False)
        spec = dict(
            file=f"eval_users/{TASK}.parquet",
            source="all_test_labeled",
            n=len(listed),
            excluded=0,
            excluded_positives=0,
            sha256=canonical_user_digest(listed.user_id),
        )
        task = dict(
            name=TASK,
            label_start=e + 1,
            label_end=e + 4,
            available_at=e + 4,
            n_population=int(lab[TASK].count()),
            positive_rate=float(lab[TASK].mean()),
            eval_users=spec,
        )
        meta = dict(
            contract_version="0.4",
            dataset="yambda_" + scale,
            anchor=a,
            period_unit="week",
            n_periods=12,
            feature_start=e - 11,
            feature_end=e,
            columns=[
                dict(
                    name=k,
                    kind="numeric",
                    group=GROUPS[i % WIDTH],
                    transform="log1p" if i < WIDTH else "none",
                )
                for i, k in enumerate(columns)
            ],
            static=[],
            tasks=[task],
            split_source="adapter",
            backfilled=[],
        )
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        training = a != "A03"
        dest = root / ("train" if training else "inference") / a
        export_view(d, dest, training=training)
        summary[a] = dict(
            users=len(lab),
            eligible_train=int(lab.loc[lab.split == "train", TASK].count()),
            eval_users=len(listed),
            digest=spec["sha256"],
        )
        if a == "A01":
            summary[a]["train_positive_rate"] = float(lab.loc[lab.split == "train", TASK].mean())
        print(a, summary[a], flush=True)
    (root / "build.json").write_text(
        json.dumps(dict(anchors=summary, files=manifest(root / "full")), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weekly", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("scale", choices=("50m", "500m"))
    args = p.parse_args()
    build(args.weekly, args.out, args.scale)
