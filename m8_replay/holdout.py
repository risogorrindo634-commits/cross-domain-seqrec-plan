"""M8 的 VK 独立用户复核。先登记冻结权重，推理只见无标签视图，判定仅调用 evaluator。"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from adapters.layout import VK
from adapters.vk import cohort
from gbdt.fusion import run as fuse
from gbdt.yambda import read_matrix
from panel_io.meta import PanelMeta
from panel_io.views import verify_view
from m8_replay.check import guard
from m8_replay.run import TASK, atomic, digest, exclusive, file_hash, read
from panel_io import integrity

SEEDS = (17, 29, 43)
ARMS = ("linear", "ple", "gbdt")
PAIRS = (
    ("fused_ple", "gbdt", "更高"),
    ("fused_ple", "ple", "更高"),
    ("fused_ple", "fused_linear", "更高"),
    ("ple", "gbdt", "不低于"),
)


def validate_question(question):
    # 07§3.2：绑定整份预登记，包括基线选择、样本和停止条件。允许 JSON 排版不同。
    if (
        digest(question)
        != "848a4d6fbb432028775c0c241abd2374804361148edd6174fe19f893a4fba304"
    ):
        raise ValueError("07§3.2：问题、种子或判定口径不符")


def sources(neural, trees):
    """只核对发布权重、训练报告和配置。旧预测不作为复核输入。"""
    records = {}
    for arm in ARMS:
        root = trees if arm == "gbdt" else neural / arm
        if {p.name for p in root.glob("seed_*")} != {f"seed_{s}" for s in SEEDS}:
            raise ValueError("02 §6.1：来源种子不齐")
        for seed in SEEDS:
            d = root / f"seed_{seed}"
            report = read(d / "train_report.json")
            if arm == "gbdt":
                uses = report.get("data_usage", [])
                expected = {(VK.panel(1), 15), (VK.panel(2), 20)}
                if (
                    report.get("task") != TASK
                    or report.get("seed") != seed
                    or report.get("unsafe_read")
                    or len(uses) != 2
                    or {(u["panel"], u["cutoff"]) for u in uses} != expected
                    or any(
                        u.get("split") != "train"
                        or u["reads"] != "labels:" + TASK
                        or u["use"] != "finetune"
                        for u in uses
                    )
                ):
                    raise ValueError("01 §9：树模型任务、用途或种子不符")
                files = ["trees.txt"]
            else:
                guard(report, seed, "vk")
                if report["model"]["n_bins"] != (8 if arm == "ple" else 0):
                    raise ValueError("07§3：来源配方与实验臂不符")
                files = ["config.json", "model.safetensors"]
            records[f"{arm}/{d.name}"] = {
                name: file_hash(d / name) for name in files + ["train_report.json"]
            }
    return records


def register(question, neural, trees, clusters, out):
    validate_question(read(question))
    plan = {
        "question": file_hash(question),
        "clusters": file_hash(clusters),
        "models": sources(neural, trees),
        "pairs": [list(pair) for pair in PAIRS],
        "bucket": 1,
        "delta": 0.002,
    }
    with exclusive(out):
        path = out / "frozen.json"
        if path.exists():
            if read(path) != plan:
                raise ValueError("07§3.4：已有登记与输入不一致")
        else:
            atomic(path, plan)
    print(digest(plan))


def check_panel(panel, plan):
    meta = PanelMeta.load(panel)
    if (
        meta.panel_id != VK.panel(3)
        or meta.feature_end != 21
        or meta.tasks[TASK].available_at != 25
        or len(meta.fitted) != 1
        or meta.fitted[0].max_period != 11
        or meta.fitted[0].sha256 != plan["clusters"]
    ):
        raise ValueError("01 §9：复核锚点或冻结簇不匹配")
    for part in sorted((panel / "features").glob("*.parquet")):
        ids = pd.read_parquet(part, columns=["user_id"]).user_id.unique()
        if any(
            not i.startswith("u") or not i[1:].isdigit() or i != f"u{int(i[1:]):010}"
            for i in ids
        ):
            raise ValueError("01 §3：复核用户编号格式异常")
        if not cohort(np.array([int(i[1:]) for i in ids]), 1).all():
            raise ValueError("07§3：复核视图含有首轮或其他未登记用户")
    return meta.tasks[TASK].eval_users


def score(frozen, neural, trees, panel, out, slots):
    import lightgbm as lgb

    plan = read(frozen)
    if slots not in range(1, 5) or sources(neural, trees) != plan["models"]:
        raise ValueError("07§3：并发数错误或冻结权重已变动")
    if not verify_view(panel, VK.panel(3), "inference"):
        raise ValueError("01 §8：只接受无标签视图")
    spec = check_panel(panel, plan)
    out.mkdir(parents=True, exist_ok=False)
    ids, _, x, _ = read_matrix(panel, "B03")
    for seed in SEEDS:
        src = trees / f"seed_{seed}"
        dest = out / "gbdt" / src.name
        dest.mkdir(parents=True)
        model = lgb.Booster(model_file=str(src / "trees.txt"))
        pred = model.predict(x, num_threads=4)
        pd.DataFrame({"USER_ID": ids, "drop_50": pred}).to_csv(
            dest / "result_0.csv", index=False, float_format="%.6f"
        )
        atomic(dest / "train_report.json", read(src / "train_report.json"))
    del x

    def worker(slot):
        jobs = [(arm, seed) for seed in SEEDS for arm in ("linear", "ple")]
        for arm, seed in jobs[slot::slots]:
            src = neural / arm / f"seed_{seed}"
            dest = out / arm / src.name
            prefix = ["env", f"ASCEND_RT_VISIBLE_DEVICES={slot}"] if slots > 1 else []
            subprocess.run(
                [
                    *prefix,
                    sys.executable,
                    "-m",
                    "predict",
                    "--model",
                    str(src),
                    "--task",
                    TASK,
                    "--panel",
                    str(panel),
                    "--out",
                    str(dest),
                ],
                check=True,
            )
            report = read(dest / "predict_report.json")
            if (
                report["n_users"] != spec.n
                or report["eval_users"]["sha256"] != spec.sha256
                or report["model_latest_cutoff"] != 20
                or (slots > 1 and report["device"] != "npu:0")
            ):
                raise ValueError("02 §6：清单、设备或用途异常")
            atomic(dest / "train_report.json", read(src / "train_report.json"))

    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(worker, range(slots)))
    for arm in ("linear", "ple"):
        fuse(out / arm, out / "gbdt", TASK, out / ("fused_" + arm))
    atomic(
        out / "receipt.json",
        {"frozen": file_hash(frozen), "users": spec.sha256, "files": outputs(out)},
    )


def outputs(root):
    return {
        str(p.relative_to(root)): file_hash(p)
        for p in root.glob("*/seed_*/*")
        if p.is_file()
    }


def evaluate(question, frozen, panel, predictions, out):
    q = read(question)
    validate_question(q)
    plan = read(frozen)
    spec = check_panel(panel, plan)
    if (
        file_hash(question) != plan["question"]
        or plan["pairs"] != [list(p) for p in PAIRS]
        or read(predictions / "receipt.json")
        != {
            "frozen": file_hash(frozen),
            "users": spec.sha256,
            "files": outputs(predictions),
        }
    ):
        raise ValueError("07§3：问题、用户清单或复核产物已变动")
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for cand, ref, expect in PAIRS:
        dest = out / f"{cand}_vs_{ref}"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "evaluator.cli",
                "compare",
                "--panel",
                str(panel),
                "--task",
                TASK,
                "--candidate",
                str(predictions / cand),
                "--reference",
                str(predictions / ref),
                "--expect",
                expect,
                "--view",
                "oot",
                "--seed",
                "0",
                "--n-boot",
                "1000",
                "--delta",
                "0.002",
                "--out",
                str(dest),
            ],
            check=True,
        )
        comp = read(dest / "comparison.json")
        if (
            comp["mode"] != "judged"
            or not comp["coverage"]["ok"]
            or [(x["seed_a"], x["seed_b"]) for x in comp["pairs"]]
            != [(s, s) for s in SEEDS]
        ):
            raise ValueError("02 §6：拒判或配对异常")
        records.append(
            {
                "pair": dest.name,
                "evidence": file_hash(dest / "comparison.json"),
                "judgement": comp["judgement"],
            }
        )
    atomic(
        out / "decision.json",
        {
            "question": q["id"],
            "frozen": file_hash(frozen),
            "primary": records[0],
            "secondary": records[1:],
            "auto_start": False,
            "source": "冻结权重推理",
            "population": "VK B03 独立用户桶 1",
        },
    )


if __name__ == "__main__":
    integrity.require("m8_replay.holdout")  # 00§5.1：RSI 驱动每次启动核对两份哈希清单
    parser = argparse.ArgumentParser()
    stages = parser.add_subparsers(required=True)
    for fn, keys in [
        (register, "question neural trees clusters"),
        (score, "frozen neural trees panel"),
        (evaluate, "question frozen panel predictions"),
    ]:
        sub = stages.add_parser(fn.__name__)
        sub.set_defaults(fn=fn)
        for key in keys.split() + ["out"]:
            sub.add_argument("--" + key, type=Path, required=True)
        if fn == score:
            sub.add_argument("--slots", type=int, default=1)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
