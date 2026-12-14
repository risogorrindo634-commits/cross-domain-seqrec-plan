"""同一主任务、同一用户哈希与训练锚点的树基线。调参只用 A02 的训练侧留出用户。"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from adapters.layout import JOINT_ANCHORS
from evaluator.metrics import weighted_auc
from gbdt.yambda import TASK, fit, read_matrix, val_mask
from panel_io.meta import PanelMeta
from panel_io.tables import canonical_user_digest


def matrices(train, inference, joint):
    """同一用户跨窗重复出现，必须在每个锚点都排除验证用户。"""
    anchors = list(JOINT_ANCHORS)[:-1] if joint else ["A02"]
    ref = PanelMeta.load(inference)
    if len(ref.columns) != 85 or any(c.kind != "numeric" for c in ref.columns):
        raise ValueError("01 §3：联合基线需要 85 列会话面板")
    rows, labels, summaries, seen = [], [], [], set()
    for a in anchors:
        path = train / a
        meta = PanelMeta.load(path)
        if meta.columns != ref.columns or meta.period_unit != ref.period_unit or meta.static != ref.static:
            raise ValueError("01 §3：跨锚点特征定义不一致")
        users, _, x, y = read_matrix(path, a)
        val = val_mask(users)
        kept = users[~val]
        seen.update(kept)
        rows.append(x[~val])
        labels.append(y[~val])
        summaries.append(dict(panel=meta.panel_id, n_train=len(kept),
                              sha256=canonical_user_digest(kept), cutoff=meta.tasks[TASK].available_at))
    if seen.intersection(users[val]):
        raise ValueError("01 §8：验证用户跨锚点进入了训练")
    ids, _, z, _ = read_matrix(inference, "A03")
    return (np.concatenate(rows), np.concatenate(labels), x[val], y[val], ids, z,
            summaries, len(seen))


def run(train, inference, out, joint=False):
    import lightgbm as lgb

    x, y, valid, truth, ids, z, panels, unique = matrices(train, inference, joint)
    out.mkdir(parents=True, exist_ok=False)
    trials = []
    for leaves in (7, 31):
        for rounds in (50, 150, 300):
            start = time.monotonic()
            model = fit(x, y, 17, leaves, rounds)
            scores = model.predict(valid, num_threads=8)
            trials.append(dict(leaves=leaves, rounds=rounds, auc=float(weighted_auc(truth, scores)),
                               seconds=time.monotonic() - start))
            print(trials[-1], flush=True)
    best = max(trials, key=lambda t: t["auc"])
    (out / "tuning.json").write_text(json.dumps(trials, indent=2))
    if best["auc"] >= 0.92:
        raise RuntimeError("04 §1.3：任务可能饱和，暂停比较")
    for seed in (17, 29, 43):
        dest = out / "gbdt" / f"seed_{seed}"
        dest.mkdir(parents=True)
        start = time.monotonic()
        model = fit(x, y, seed, best["leaves"], best["rounds"])
        pred = model.predict(z, num_threads=8)
        scores = model.predict(valid, num_threads=8)
        model.save_model(str(dest / "trees.txt"))
        pd.DataFrame({"USER_ID": ids, TASK: pred}).to_csv(
            dest / "result_0.csv", index=False, float_format="%.6f"
        )
        uses = [dict(panel=p["panel"], use="finetune", reads="labels:" + TASK,
                     split="train", cutoff=p["cutoff"]) for p in panels]
        report = dict(
            task=TASK, seed=seed, device="cpu", seconds=time.monotonic() - start,
            train_rows=len(y), train_users=unique, anchors=panels, n_val=len(truth),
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
