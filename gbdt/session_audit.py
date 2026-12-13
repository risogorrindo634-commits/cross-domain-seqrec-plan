"""训练侧任务审计。两个拟合窗口共用 A02 验证人群，不估计理论上限。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluator.metrics import weighted_ap, weighted_auc
from gbdt.yambda import TASK, fit, val_mask
from ledger.usage import UsageLedger
from panel_io.reader import UserFilter
from panel_io.session import BASELINE, INTEREST, SUMMARY, WIDTH, check_session
from panel_io.views import verify_view


def read(ledger, path, anchor, end):
    meta = ledger.register(path, role="--panel")
    if (
        meta.anchor != anchor
        or meta.feature_end != end
        or meta.tasks[TASK].available_at != end + 4
        or not verify_view(path, meta.panel_id, "train")
    ):
        raise ValueError("01 §8、§9：任务审计只接受指定的训练视图和截止期")
    check_session(meta, TASK, "ordered")
    reader = ledger.open_labels(meta, TASK, "finetune", "train", pad_last=False)
    parts = list(reader)
    users = pd.Index(np.concatenate([b.user_id for b in parts]))
    x = np.concatenate([np.concatenate((b.present, b.numeric), axis=-1) for b in parts])
    y = np.concatenate([b.label for b in parts]).reshape(-1).astype(int)
    return meta, users, x, y


def history(x):
    return np.rint(np.expm1(x[:, :, 3])).astype(np.int64)


def matrix(x, width):
    counts = history(x)
    h = counts[:, -4:].sum(1)
    activity = np.column_stack(
        [
            h,
            counts[:, -1],
            (h + 1) / (counts[:, -8:-4].sum(1) + 1),
            (counts == 0).sum(1),
        ]
    ).astype(np.float32)
    if not width:
        return activity
    return np.column_stack((x[:, :, : 1 + width].reshape(len(x), -1), activity))


def sensitivity(h, future, y):
    """在固定的 A01 训练人群内复算阈值，未来量仅作描述，不进入模型。"""
    if not np.array_equal(2 * future < h, y):
        raise ValueError("01 §9：原始标签与相邻窗口中的有效次数不一致")
    return {str(p): float((100 * future < p * h).mean()) for p in (45, 50, 55)}


def stats(y, scores):
    result = dict(n=len(y), rate=float(y.mean()) if len(y) else None)
    if np.unique(y).size == 2:
        result.update(auc=weighted_auc(y, scores), ap=weighted_ap(y, scores))
    return result


def run(train, out):
    ledger = UsageLedger()
    first = read(ledger, train / "A01", "A01", 11)
    second = read(ledger, train / "A02", "A02", 19)
    meta, ids, x, y = second
    val = val_mask(ids)
    evaluation, truth = x[val], y[val]
    evidence = {}
    for label, (_, users, data, target) in zip(("earlier", "same"), (first, second)):
        keep = ~val_mask(users)
        if users[keep].intersection(ids[val]).size:
            raise ValueError("01 §8：审计验证用户进入了拟合人群")
        scores = {}
        for name, width in (
            ("activity", 0),
            ("base", BASELINE),
            ("interest", BASELINE + INTEREST),
            ("quality", SUMMARY),
            ("full", WIDTH),
            ("shuffled", WIDTH),
        ):
            labels = target[keep]
            if name == "shuffled":
                labels = np.random.default_rng(17).permutation(labels)
            model = fit(matrix(data[keep], width), labels, 17, 7, 150)
            pred = model.predict(matrix(evaluation, width), num_threads=8)
            scores[name] = stats(truth, pred)
            if name == "full":
                h = history(evaluation)[:, -4:].sum(1)
                scores["strata"] = {
                    str(lo): stats(truth[m], pred[m])
                    for lo, m in (
                        (20, (h >= 20) & (h < 50)),
                        (50, (h >= 50) & (h < 200)),
                        (200, h >= 200),
                    )
                }
            print(label, name, scores[name], flush=True)
        evidence[label] = dict(fit_users=int(keep.sum()), scores=scores)

    # A02 的第 4 至 7 号位置恰好覆盖 A01 标签窗，只做事后定义核对。
    _, u, a, b = first
    batches = ledger.open_features(
        meta, "inference", user_filter=UserFilter(eligible=frozenset(u)), pad_last=False
    )
    totals = {}
    for batch in batches:
        future = np.rint(np.expm1(batch.numeric[:, 4:8, 2])).astype(np.int64).sum(1)
        totals.update(zip(batch.user_id, future, strict=True))
    evidence["sensitivity"] = sensitivity(
        history(a)[:, -4:].sum(1), np.array([totals[k] for k in u]), b
    )
    common = pd.concat(
        (pd.Series(b, index=u), pd.Series(y, index=ids)), axis=1, join="inner"
    )
    evidence["overlap"] = dict(
        n=len(common),
        changed=float((common[0] != common[1]).mean()),
        positive_again=float(common.loc[common[0] == 1, 1].mean()),
    )
    evidence["data_usage"] = ledger.to_json()
    out.mkdir(parents=True, exist_ok=False)
    (out / "audit.json").write_text(json.dumps(evidence, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))
