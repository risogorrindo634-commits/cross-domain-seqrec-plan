"""同一主任务、同一用户哈希与训练锚点的树基线。调参只用 A02 的训练侧留出用户。"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from adapters.layout import JOINT_ANCHORS
from evaluator.metrics import weighted_auc
from gbdt.yambda import DEFAULT_THREADS, SATURATION_AUC, TASK, categorical_indices, fit, read_matrix, val_mask
from panel_io import item_context, session
from panel_io.bridge import YAMBDA_EVENTS, YAMBDA_LARGE
from panel_io.listens import BASE, CARDINALITIES, NUMERIC, check_base_layout, check_event_layout
from panel_io.meta import PanelMeta, meta_fingerprint
from panel_io.views import view_digest
from panel_io.tables import canonical_user_digest

# 大规模分片展开沿用原线程配置，不作为选型超参数。
LARGE_THREADS = 24


def check_layout(meta, joint):
    """同输入只接受准备端登记的四种布局，不以任意同宽数值表代替事件面板。"""
    if (meta.dataset not in YAMBDA_EVENTS or meta.period_unit != "week" or meta.n_periods != 12
            or meta.feature_start != meta.feature_end - 11 or meta.static or meta.backfilled
            or meta.split_source != "adapter"):
        raise ValueError("01 §3、§9：联合树需要十二周的 Yambda 事件面板")
    n = len(meta.columns)
    if n == item_context.WIDTH:
        # 现有 A01 和 A02 分开拟合，向量坐标系不同，不能当成五窗同列。
        if joint:
            raise ValueError("01 §9：冻结曲目向量只允许 A02 拟合和 A03 复用")
        item_context.check_context(meta)
        return "context"
    if meta.fitted:
        raise ValueError("01 §9：事件面板出现未登记的拟合产物")
    if n == BASE:
        check_base_layout(meta)
        return "session"
    if n == NUMERIC + len(CARDINALITIES):
        check_event_layout(meta, TASK)
        return "listens"
    if n == session.WIDTH:
        session.check_session(meta, TASK, "ordered")
        return "behavior"
    raise ValueError("01 §3：联合基线没有登记这种事件面板")


def matrices(train, inference, joint, *, scratch=None):
    """同一用户跨窗重复出现，必须在每个锚点都排除验证用户。"""
    anchors = list(JOINT_ANCHORS)[:-1] if joint else ["A02"]
    ref = PanelMeta.load(inference)
    scale = ref.dataset.removeprefix("yambda_")
    check_layout(ref, joint)
    rows, labels, summaries, seen = [], [], [], set()

    def storage(name):
        return scratch / name if scratch is not None else None

    for a in anchors:
        path = train / a
        meta = PanelMeta.load(path)
        check_layout(meta, joint)
        if meta.fitted != ref.fitted:
            raise ValueError("01 §9：训练和推理的冻结曲目坐标系不同")
        if meta.columns != ref.columns or meta.period_unit != ref.period_unit or meta.static != ref.static:
            raise ValueError("01 §3：跨锚点特征定义不一致")
        users, _, x, y = read_matrix(path, a, scale=scale, scratch=storage(a))
        val = val_mask(users)
        kept = users[~val]
        seen.update(kept)
        rows.append((x, ~val))
        labels.append(y[~val])
        summaries.append(dict(panel=meta.panel_id, n_train=len(kept), view_sha256=view_digest(path),
                              sha256=canonical_user_digest(kept), cutoff=meta.tasks[TASK].available_at))
    if seen.intersection(users[val]):
        raise ValueError("01 §8：验证用户跨锚点进入了训练")
    ids, _, z, _ = read_matrix(inference, "A03", scale=scale, scratch=storage("A03"))
    truth = np.concatenate(labels)
    if scratch is None:
        inputs = np.concatenate([matrix[keep] for matrix, keep in rows])
    else:
        inputs = np.memmap(storage("fit"), mode="w+", dtype=np.float32, shape=(len(truth), x.shape[1]))
        start = 0
        for matrix, keep in rows:
            for lo in range(0, len(keep), 4096):
                part = matrix[lo:lo + 4096][keep[lo:lo + 4096]]
                inputs[start:start + len(part)] = part
                start += len(part)
        if start != len(truth):
            raise ValueError("01 §8：树基线特征与主任务标签行数不符")
    return inputs, truth, x[val], y[val], ids, z, summaries, len(seen)


def run(train, inference, out, joint=False):
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        meta = PanelMeta.load(inference)
        layout = check_layout(meta, joint)
        large = meta.dataset == YAMBDA_LARGE
        data = matrices(train, inference, joint, scratch=Path(scratch) if large else None)
        _fit(out, *data, threads=LARGE_THREADS if large else DEFAULT_THREADS,
             categories=categorical_indices(meta), layout=layout,
             fingerprint=meta_fingerprint(meta), inference_view=view_digest(inference))


def _fit(out, x, y, valid, truth, ids, z, panels, unique, *, threads, categories, layout, fingerprint, inference_view):
    import lightgbm as lgb

    trials = []
    for leaves in (7, 31):
        # 学习率与采样种子固定，较短配置就是同一条提升序列的前缀。
        # 六项参数都在训练侧比较，不因验证表现提前终止；最终三个种子仍独立重训。
        start = time.monotonic()
        model = fit(x, y, 17, leaves, 300, categories, threads=threads)
        shared_seconds = time.monotonic() - start
        for rounds in (50, 150, 300):
            start = time.monotonic()
            scores = model.predict(valid, num_threads=threads, num_iteration=rounds)
            trials.append(dict(leaves=leaves, rounds=rounds, auc=float(weighted_auc(truth, scores)),
                               shared_fit_seconds=shared_seconds, score_seconds=time.monotonic() - start))
            print(trials[-1], flush=True)
    best = max(trials, key=lambda t: t["auc"])
    (out / "tuning.json").write_text(json.dumps(trials, indent=2))
    if best["auc"] >= SATURATION_AUC:
        raise RuntimeError("04 §1.3：任务可能饱和，暂停比较")
    for seed in (17, 29, 43):
        dest = out / "gbdt" / f"seed_{seed}"
        dest.mkdir(parents=True)
        start = time.monotonic()
        model = fit(x, y, seed, best["leaves"], best["rounds"], categories, threads=threads)
        pred = model.predict(z, num_threads=threads)
        scores = model.predict(valid, num_threads=threads)
        model.save_model(str(dest / "trees.txt"))
        pd.DataFrame({"USER_ID": ids, TASK: pred}).to_csv(
            dest / "result_0.csv", index=False, float_format="%.6f"
        )
        uses = [dict(panel=p["panel"], use="finetune", reads="labels:" + TASK,
                     split="train", cutoff=p["cutoff"]) for p in panels]
        report = dict(
            task=TASK, seed=seed, device="cpu", seconds=time.monotonic() - start,
            train_rows=len(y), train_users=unique, anchors=panels, n_val=len(truth),
            detail=layout, features=x.shape[1], categorical_count=len(categories),
            meta_fingerprint=fingerprint, view_sha256=inference_view,
            val_auc=float(weighted_auc(truth, scores)), pred_users=len(ids), data_usage=uses,
            leaves=best["leaves"], rounds=best["rounds"], params=model.params, version=lgb.__version__,
        )
        (dest / "train_report.json").write_text(json.dumps(report, indent=2))
        print(seed, report["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("train", "inference", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--joint", action="store_true", help="五个训练锚点合并拟合")
    run(**vars(parser.parse_args()))
