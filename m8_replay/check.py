"""评测启动前逐种子检查。判定仅来自 evaluator 的比较文件。"""

from pathlib import Path
import argparse
import subprocess
import sys
from adapters.layout import LAYOUTS
from model.config import load_recipe
from panel_io.meta import PanelMeta
from m8_replay.run import TASK, SEEDS, read, atomic, digest, file_hash, recipes, verify_trial, exclusive
from panel_io import integrity


def guard(report, seed, scale, task=TASK):
    if (
        report.get("seed") != seed
        or report.get("task") != task
        or report.get("panels") != [LAYOUTS[scale].panel(2)]
        or report.get("unsafe_read")
    ):
        raise ValueError("03 §1：种子、任务、面板或权限异常")
    uses = report.get("data_usage", [])
    end = LAYOUTS[scale].ends[1]
    expected = {("norm_stats", "features", end, None), ("finetune", "labels:" + task, end + 4, "train")}
    if (
        len(uses) != 2
        or any(u["panel"] != report["panels"][0] for u in uses)
        or {(u["use"], u["reads"], u["cutoff"], u.get("split")) for u in uses} != expected
    ):
        raise ValueError("01 §8、§9：本轮用途不完整或出现未知、越界用途")


def decide(comp, exhausted=False):
    if comp.get("mode") != "judged" or comp.get("view") != "oot" or not comp.get("judgement"):
        return "拒判并检查数据"
    j = comp["judgement"]
    if exhausted:
        return "预算耗尽，停止调度"
    if j["direction"] == "更高" and j["verdict"] == "通过":
        return "保留候选，提议关闭线性捷径做对照"
    if j["direction"] == "更低":
        return "回退对照"
    if j["direction"] == "持平":
        return "保留成本较低的一方"
    return "证据不足，停止当前问题"


def preflight(root, panel):
    plan = read(root / "plan.json")
    trials = read(root / "trials.json")
    scale = plan["scale"]
    if (
        scale not in SEEDS
        or plan["question"] != LAYOUTS[scale].question
        or plan["seeds"] != SEEDS[scale]
        or plan["task"] != TASK
        or plan["max_runs"] != 2 * len(plan["seeds"])
        or plan["view"] != "oot"
        or plan["n_boot"] != 1000
        or plan["expect"] != "更高"
        or plan["recipes"] != recipes(scale)
    ):
        raise ValueError("07§3：登记的种子、任务、配方或判定口径已变动")
    if (
        len(trials) != plan["max_runs"]
        or any(not 0 < t["seconds"] <= plan["budget_seconds"] for t in trials)
        or sum(t["seconds"] for t in trials) > plan["budget_seconds"]
    ):
        raise ValueError("03 §4.2：试验不完整或超出预算")
    meta = PanelMeta.load(panel)
    if meta.panel_id != LAYOUTS[scale].panel(3) or meta.feature_end != LAYOUTS[scale].ends[2]:
        raise ValueError("02 §6：评测锚点错误")
    listed = meta.tasks[TASK].eval_users
    for arm in plan["recipes"]:
        dirs = {p.name for p in (root / arm).glob("seed_*")}
        if dirs != {f"seed_{s}" for s in plan["seeds"]}:
            raise ValueError("02 §6.1：两方必须使用预先登记的相同种子")
        for seed in plan["seeds"]:
            path = root / arm / f"seed_{seed}"
            matches = [t for t in trials if t["id"] == digest([plan, arm, seed])]
            if len(matches) != 1:
                raise ValueError("07§3：执行回执缺失或重复")
            verify_trial(matches[0], plan, arm, seed, path)
            report = read(path / "train_report.json")
            guard(report, seed, scale)
            recipe = load_recipe(path / "recipe.json", tasks=(TASK,))
            if (
                report["recipe"] != recipe.to_json()
                or report["recipe_sha256"] != recipe.sha256
                or report["device"] != "npu:0"
                or report["devices"] != 1
            ):
                raise ValueError("03 §1：实际运行的配方或设备偏离计划")
            pred = read(path / "predict_report.json")
            if (
                pred["panel"] != meta.panel_id
                or pred["task"] != TASK
                or pred["model_latest_cutoff"] != LAYOUTS[scale].ends[1] + 4
                or pred["model_dataset"] != LAYOUTS[scale].panel(2)
                or pred["n_users"] != listed.n
                or pred["eval_users"]["sha256"] != listed.sha256
            ):
                raise ValueError("02 §6：推理任务、清单或锚点不一致")
    return plan, trials


def feedback(comp, plan, trials, evidence):
    """只读聚合回执，不取逐用户标签或分数。L0 始终只写草稿。"""
    cost = {arm: sum(t["seconds"] for t in trials if t["arm"] == arm) for arm in plan["recipes"]}
    seconds = sum(cost.values())
    decision = decide(comp, seconds >= plan["budget_seconds"])
    better = decision.startswith("保留候选")
    keep = "ple" if better else "linear"
    if decision.startswith("保留成本"):
        keep = min(sorted(cost), key=cost.get)
    return dict(
        status="draft",
        evidence=evidence,
        action=decision,
        trial_count=len(trials),
        card_hours=seconds / 3600,
        seconds_by_arm=cost,
        baseline=keep,
        question=plan["question"],
        plan_hash=digest(plan),
        autonomy="L0",
        auto_start=False,
        judgement=comp.get("judgement"),
        next_change={"use_shortcut": False} if better else None,
    )


def check(root, panel, out):
    plan, trials = preflight(root, panel)
    with exclusive(out):
        result_path = out / "decision.json"
        comp_path = out / "comparison.json"
        if result_path.exists():
            prior = read(result_path)
            if prior != feedback(read(comp_path), plan, trials, file_hash(comp_path)):
                raise ValueError("07§3：回执或评测结果已变动")
            return prior
        if comp_path.exists():
            raise ValueError("07§3：评测已运行但缺回执，先人工检查")
        proc = subprocess.run(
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
                str(root / "ple"),
                "--reference",
                str(root / "linear"),
                "--out",
                str(out),
                "--view",
                "oot",
                "--n-boot",
                "1000",
                "--seed",
                "0",
            ]
        )
        if not comp_path.is_file():
            raise RuntimeError("02 §6：评测未生成结果")
        comp = read(comp_path)
        if proc.returncode and comp.get("mode") not in {"refused", "coverage_failed"}:
            proc.check_returncode()
        result = feedback(comp, plan, trials, file_hash(comp_path))
        atomic(result_path, result)
        return result


if __name__ == "__main__":
    integrity.require("m8_replay.check")  # 00§5.1：RSI 驱动每次启动核对两份哈希清单
    p = argparse.ArgumentParser()
    for key in ("root", "panel", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    print(check(**vars(p.parse_args())))
