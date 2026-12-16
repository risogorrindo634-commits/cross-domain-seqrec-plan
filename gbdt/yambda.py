"""首锚点训练侧定标、第二锚点拟合、第三锚点清单预测。"""

import argparse
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from adapters.layout import JOINT_ANCHORS, LAYOUTS, VK, check_clusters
from evaluator.metrics import weighted_auc
from panel_io.hashing import keep_fraction
from panel_io.tables import open_panel
from panel_io.views import verify_view

TASK = "drop_50"
# 固定单次拟合的线程资源，复现时与联合基线的普通规模一致。
DEFAULT_THREADS = 8
# 04 §1.3 提醒检查饱和度。0.92 沿用桥数据实验的暂停线，契约没有指定这个数值。
SATURATION_AUC = 0.92


def read_matrix(path, anchor, *, scale=None, scratch=None):
    """固定本轮的锚点与截止期。大面板允许传入输出目录内的临时映射文件。"""
    if scale is None:
        scale = "vk" if anchor.startswith("B") else "500m"
    if scale not in ("vk", "500m", "5b") or anchor.startswith("B") != (scale == "vk"):
        raise ValueError("01 §3：基线未登记这个数据规模与锚点组合")
    layout = LAYOUTS[scale]
    training = anchor != layout.prefix + "03"
    meta, src = open_panel(path)
    end = (layout.anchors if layout == VK else JOINT_ANCHORS)[anchor]
    if (
        meta.dataset != layout.dataset
        or meta.anchor != anchor
        or meta.n_periods != 12
        or meta.feature_end != end
        or meta.tasks[TASK].label_start != end + 1
        or meta.tasks[TASK].label_end != end + 4
        or meta.tasks[TASK].available_at != end + 4
    ):
        raise ValueError("01 §9：基线锚点或截止期与登记条件不符")
    role = "train" if training else "inference"
    if not verify_view(path, meta.panel_id, role):
        raise ValueError("01 §8：基线要求隔离视图")
    if training:
        frame = src.training_labels((TASK,)).dropna(subset=[TASK])
    else:
        frame = src.eval_users(TASK)
    users = pd.Index(frame.user_id)
    width = len(meta.columns) + 1
    enums = [c for c in meta.columns if c.kind == "enum"]
    if scratch is None:
        x = np.empty((len(users), 12, width), np.float32)
    else:
        # 03 §4.1：分片解码后直接填入外存矩阵，不在内存复制整张宽表。
        all_x = np.memmap(scratch, mode="w+", dtype=np.float32, shape=(len(users), 12 * width + 4))
        x = all_x[:, :-4].reshape(len(users), 12, width)
    found = np.zeros(len(users), bool)
    for part in sorted((path / "features").glob("*.parquet")):
        data = pd.read_parquet(part)
        block_users = data.user_id.iloc[::12].to_numpy()
        if not np.array_equal(data.user_id.to_numpy(), np.repeat(block_users, 12)) or not np.array_equal(
            data.period.to_numpy(), np.tile(np.arange(12), len(block_users))
        ):
            raise ValueError("01 §6：基线需要每名用户按时间连续排列的 12 期特征")
        # 枚举按类别进入树。先校验原值，避免非整数在浮点转换后恰好变为合法编号。
        if enums:
            items = data[[c.name for c in enums]].to_numpy()
            if (items.dtype.kind not in "iu" or (items < 0).any()
                    or (items > [c.n_values for c in enums]).any()
                    or (items > 2**24).any()):
                raise ValueError("01 §6：树基线枚举列不是合法可精确表示的编号")
        rows = users.get_indexer(block_users)
        take = rows >= 0
        if len(np.unique(rows[take])) != int(take.sum()) or found[rows[take]].any():
            raise ValueError("01 §6：树基线用户重复，不能覆盖较早的特征")
        x[rows[take]] = (
            data[["present"] + [col.name for col in meta.columns]]
            .to_numpy(np.float32)
            .reshape(-1, 12, width)[take]
        )
        found[rows[take]] = True
    if not found.all():
        raise ValueError("01 §10：清单有缺人")
    # 简单对照只看有效次数。第三列是按周有效次数，第一通道是 present。
    q = np.expm1(x[:, :, 3])
    h = q[:, -4:].sum(1)
    simple = np.column_stack([h, q[:, -1], (h + 1) / (q[:, -8:-4].sum(1) + 1), (q == 0).sum(1)])
    if scratch is None:
        all_x = np.column_stack([x.reshape(len(users), -1), simple])
    else:
        all_x[:, -4:] = simple
    y = frame[TASK].to_numpy(dtype=int) if training else None
    return users, simple, all_x, y


def val_mask(users):
    return np.array([keep_fraction(u, 0.25, "val_split") for u in users])


def categorical_indices(meta):
    """展平后每周首位是出席标记，末尾的四个汇总量不属于枚举。"""
    return [t * (1 + len(meta.columns)) + j
            for t in range(meta.n_periods)
            for j, col in enumerate(meta.columns, 1) if col.kind == "enum"]


def fit(x, y, seed, leaves, rounds, categories=(), *, threads=DEFAULT_THREADS):
    import lightgbm as lgb

    params = dict(
        objective="binary",
        learning_rate=0.05,
        num_leaves=leaves,
        num_threads=threads,
        feature_fraction=0.8,
        bagging_fraction=0.9,
        bagging_freq=1,
        min_data_in_leaf=100,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        seed=seed,
    )
    return lgb.train(params, lgb.Dataset(x, label=y, categorical_feature=list(categories)), num_boost_round=rounds)


def run(train, inference, out, scale="500m"):
    import lightgbm as lgb

    layout = LAYOUTS[scale]
    first, second, third = layout.anchors
    if layout == VK:
        check_clusters([train / first, train / second, inference])
    metas = [open_panel(p)[0] for p in (train / first, train / second, inference)]
    if any(m.columns != metas[0].columns for m in metas[1:]):
        raise ValueError("01 §3：基线跨锚点特征定义不同")
    if any(c.group == "日曲目" for c in metas[0].columns):
        from panel_io.item_context import check_context
        _, fit_id, eval_id = [check_context(meta) for meta in metas]
        if fit_id != eval_id:
            raise ValueError("01 §9：推理端冻结曲目向量与训练端不同")
    categories = categorical_indices(metas[0])
    out.mkdir(parents=True, exist_ok=False)
    u, simple, x, y = read_matrix(train / first, first)
    val = val_mask(u)
    trials = []
    for leaves in (7, 31):
        for rounds in (50, 150):
            start = time.monotonic()
            model = fit(x[~val], y[~val], 17, leaves, rounds, categories)
            scores = model.predict(x[val], num_threads=DEFAULT_THREADS)
            trials.append(
                dict(
                    leaves=leaves,
                    rounds=rounds,
                    auc=float(weighted_auc(y[val], scores)),
                    seconds=time.monotonic() - start,
                )
            )
            print(trials[-1], flush=True)
    best = max(trials, key=lambda t: t["auc"])
    (out / "tuning.json").write_text(json.dumps(trials, indent=2))
    if best["auc"] >= SATURATION_AUC:
        raise RuntimeError("04 §1.3：任务可能饱和，暂停比较")
    u, simple, x, y = read_matrix(train / second, second)
    fit_mask = ~val_mask(u)
    ids, zsimple, z, _ = read_matrix(inference, third)
    for name, features, target, leaves, rounds in [
        ("activity", simple, zsimple, 4, 40),
        ("gbdt", x, z, best["leaves"], best["rounds"]),
    ]:
        for seed in (17, 29, 43):
            dest = out / name / f"seed_{seed}"
            dest.mkdir(parents=True)
            start = time.monotonic()
            model = fit(features[fit_mask], y[fit_mask], seed, leaves, rounds,
                        categories if name == "gbdt" else ())
            pred = model.predict(target, num_threads=DEFAULT_THREADS)
            model.save_model(str(dest / "trees.txt"))
            pd.DataFrame({"USER_ID": ids, TASK: pred}).to_csv(
                dest / "result_0.csv", index=False, float_format="%.6f"
            )
            uses = [
                dict(
                    panel=layout.dataset + "/" + a,
                    use="finetune",
                    reads="labels:" + TASK,
                    split="train",
                    cutoff=layout.anchors[a] + 4,
                )
                for a in [second] + ([first] if name == "gbdt" else [])
            ]
            report = dict(
                task=TASK,
                seed=seed,
                device="cpu",
                seconds=time.monotonic() - start,
                train_users=int(fit_mask.sum()),
                pred_users=len(ids),
                data_usage=uses,
                leaves=leaves,
                rounds=rounds,
                categorical_count=len(categories) if name == "gbdt" else 0,
                params=model.params,
                version=lgb.__version__,
            )
            (dest / "train_report.json").write_text(json.dumps(report, indent=2))
            print(name, seed, report["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("train", "inference", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--scale", choices=["500m", "vk"], default="500m")
    run(**vars(p.parse_args()))
