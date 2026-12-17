"""VK 纯网络消融只看训练报告末轮的验证指标。封存选择后才可预测独立用户。"""

import argparse
import math
from pathlib import Path
from statistics import mean

from model.config import load_recipe
from m8_replay.check import guard
from m8_replay.run import atomic, exclusive, file_hash, read
from panel_io import integrity

SEEDS = (17, 29, 43)


def choose(rows):
    """按预登记的平均验证 AUC 选一个结构，同分时按字母顺序。"""
    if set(rows) != set("ABCD") or any(
        set(row) != set(SEEDS) or any(not 0 <= v <= 1 or not math.isfinite(v) for v in row.values())
        for row in rows.values()
    ):
        raise ValueError("07§3.2：消融组、种子或验证指标不完整")
    return max(sorted(rows), key=lambda k: mean(rows[k].values()))


def select(models, recipes, out):
    rows = {}
    files = {}
    counts = set()
    for arm in "ABCD":
        recipe = load_recipe(recipes / f"activity_{arm}.json")
        rows[arm] = {}
        for seed in SEEDS:
            folder = models / arm / f"seed_{seed}"
            report = read(folder / "train_report.json")
            guard(report, seed, "vk")
            metrics = report["metrics"]
            counts.add((metrics["n_train"], metrics["n_val"]))
            if (
                report["recipe_sha256"] != recipe.sha256
                or len(report["epochs"]) != recipe.train.epochs
                or report["epochs"][-1]["val_auc"] != round(metrics["val_auc"], 6)
                or read(folder / "config.json")["model"] != report["recipe"]["model"]
            ):
                raise ValueError("07§3.2：配方、末轮或权重配置不符")
            rows[arm][seed] = metrics["val_auc"]
            for name in ("config.json", "model.safetensors", "train_report.json"):
                path = folder / name
                files[str(path.relative_to(models))] = file_hash(path)
    if len(counts) != 1:
        raise ValueError("01 §8：各组训练与验证人数不一致")
    result = {"selected": choose(rows), "val_auc": rows, "files": files}
    with exclusive(out):
        path = out / "selection.json"
        if path.exists():
            raise ValueError("07§3.2：禁止覆盖已封存的选择")
        atomic(path, result)
    print(result["selected"])


if __name__ == "__main__":
    integrity.require("m8_replay.activity")  # 00§5.1：RSI 驱动每次启动核对两份哈希清单
    parser = argparse.ArgumentParser()
    for key in ("models", "recipes", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    select(**vars(parser.parse_args()))
