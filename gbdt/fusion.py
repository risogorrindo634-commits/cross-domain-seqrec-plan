"""按 02 §7 在同一批用户上对两个模型的预测做等权平均秩融合。"""

import argparse
import json
from pathlib import Path

import pandas as pd


def fuse(left, right):
    if (
        not left.index.is_unique
        or not right.index.is_unique
        or left.empty
        or set(left.index) != set(right.index)
    ):
        raise ValueError("02 §2：融合的用户清单不一致、为空或有重复")
    both = pd.concat([left, right.reindex(left.index)], axis=1)
    if both.index.hasnans or not ((both >= 0) & (both <= 1)).all().all():
        raise ValueError("02 §2：用户或分数无效")
    return both.rank(method="average", pct=True).mean(axis=1)


def load(path, seed, task):
    report = json.loads((path / "train_report.json").read_text())
    usage = report.get("data_usage")
    if report["task"] != task or report["seed"] != seed or not usage or report.get("unsafe_read"):
        raise ValueError("02 §6：融合来源的种子、任务、用途或权限异常")
    frame = pd.read_csv(path / "result_0.csv", dtype={"USER_ID": str}, index_col="USER_ID")
    return frame[task], usage


def run(model, gbdt, task, out):
    seeds = [17, 29, 43]
    for root in (model, gbdt):
        if {p.name for p in root.glob("seed_*")} != {f"seed_{s}" for s in seeds}:
            raise ValueError("02 §6：缺少预先登记的匹配种子")
    for seed in seeds:
        folder = f"seed_{seed}"
        a, ua = load(model / folder, seed, task)
        b, ub = load(gbdt / folder, seed, task)
        score = fuse(a, b)
        dest = out / folder
        dest.mkdir(parents=True, exist_ok=False)
        score.rename(task).to_csv(dest / "result_0.csv", float_format="%.10f")
        report = dict(
            task=task,
            seed=seed,
            data_usage=ua + ub,
            method="mean_rank",
            sources=[str(model / folder), str(gbdt / folder)],
        )
        (dest / "train_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "gbdt", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--task", required=True)
    run(**vars(p.parse_args()))
