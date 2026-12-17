"""M9 §8.1、§10：把 VQ 的监督和分群开关拆开，输出预登记用的单因素对照关系。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

from rsi import guard, priors, windows
from rsi.policy import SEEDS
from rsi.schema import Blocked, canonical, digest, plain, read, recipe, require, save


# 不能在同一个问题里同时换路由、换标签和换输入。每条边仅改变其中一个因素。
SEARCH_SPACE = {"moe": (False, True), "n_tasks": (1, 4, 11)}
TASKS = ("drop_50", "silent_1w", "drop_days_50", "drop_75",
         "ratio_02", "ratio_06", "ratio_07", "ratio_09", "ratio_10", "ratio_12", "ratio_14")
WEEK_TARGETS = tuple(f"partial_07_{k:02}" for k in range(1, 9))


def vq_reference():
    """03§5.1：复验单独发起的六臂请求时也必须能从登记定义重建完整配方。"""
    # 配方名不足以标识实验。任务位置决定区间概率的含义，EMA 与读序也须固定。
    expected = dict(activity="qualified", input_layer="projection", n_bins=0, d_model=64, n_heads=4,
                    n_layers=1, dropout=0.3, use_shortcut=False, hinge=True, moe=True, tasks=list(TASKS),
                    repertoire="observed", ordinal="mass", direct="fine", taste="quality")
    settings = dict(batch_size=2048, epochs=10, lr=0.002, val_fraction=0.25, weight_decay=0.0001,
                    cosine_decay=True, joint=True, aux_weight=0.5, stream_order="global", ema_samples=466000)
    return dict(name="joint_VQ", model=expected, train=settings)


def _base(reference):
    recipe(reference)
    require(digest(reference) == digest(vq_reference()), "03§5.1：VQ 对照、监督顺序、初始化或训练设置发生改变")


def variant(reference, train_ends, tasks, moe):
    """一项主任务直接用二元监督，四项用联合损失，十一项同时学习阈值区间。"""
    _base(reference)
    require(type(moe) is bool and type(tasks) is int and tasks in SEARCH_SPACE["n_tasks"]
            and digest(train_ends) in {digest(windows.schedule(k)["training_ends"]) for k in ("three", "five")},
            "01§8、§9：复听消融任务数、路由或时间窗不在声明范围")
    output = deepcopy(reference)
    output["model"].update(repertoire_train_ends=list(train_ends), tasks=list(TASKS[:tasks]),
                           ordinal="mass" if tasks == 11 else "off", moe=moe)
    output["train"]["aux_weight"] = 0.0 if tasks == 1 else reference["train"]["aux_weight"]
    return output


def matrix(reference: dict, profile: str):
    _base(reference)
    schedule = windows.schedule(profile)
    arms, edges = {}, []
    for tasks in SEARCH_SPACE["n_tasks"]:
        for moe in SEARCH_SPACE["moe"]:
            name = f"tasks{tasks}-" + ("experts" if moe else "shared")
            config = variant(reference, schedule["training_ends"], tasks, moe)
            arms[name] = dict(n_tasks=tasks, moe=moe, recipe=config, recipe_sha256=digest(config))
            if moe:
                edges.append(dict(reference=f"tasks{tasks}-shared", candidate=name, factor="moe"))
            if tasks != 1:
                baseline = "tasks1-" + ("experts" if moe else "shared")
                edges.append(dict(reference=baseline, candidate=name, factor="supervision"))
    # 三窗和历史三窗复用同一训练定义，但不能按配方名或权重摘要把两个问题合并。
    protocol = comparison_protocol()
    for edge in edges:
        pair = [arms[edge[key]]["recipe_sha256"] for key in ("candidate", "reference")]
        edge["comparison_id"] = digest([schedule, pair, protocol, edge["factor"]])
    return dict(schema_version="vq-ablations-v1", state="draft", training_authorized=False, registrable=False,
                schedule=schedule, source_recipe_sha256=digest(reference), arms=arms, comparisons=edges,
                protocol=protocol, trials=len(arms) * len(SEEDS),
                priors={key: priors.profile(key) for key in ("moe", "supervision")},
                predictions=len(arms) * len(SEEDS) * len(schedule["judgement_ends"]),
                disclosures=["三种监督分别使用准备端投影的相同特征、相同主任务人群与不同标签列。",
                             "十一项监督包含区间损失。对单头的差异不能全部归因于模型结构。",
                             "消融仅比较单网，不能代替两项强树挑战和独立确认。"])


def comparison_protocol():
    return dict(seeds=list(SEEDS), n_boot=1000, bootstrap_seed=0, expect="更高", delta=0.002,
                mode="strict", view="oot", check_fusion=False, frozen_weights=True)


def vq_order(arms, route):
    """04§4：反馈只影响先运行哪一路，不能更换待研究的主候选。"""
    return sorted(arms, key=lambda name: (not name.endswith("-" + route), arms[name]["n_tasks"]))


def vq_questions(base):
    """04§3：先前任务与新问题使用不同的登记标识，共用同一组单因素比较。"""
    return [dict(candidate=x["candidate"], reference=x["reference"], factor=x["factor"],
                 hypothesis=("保持任务不变，专家路由是否有益？" if x["factor"] == "moe"
                             else "保持路由不变，增加任务监督是否有益？"))
            for x in base["comparisons"]]


def followup_questions():
    """04§3：同一份问题用于提案和两期反馈复核。"""
    edges = []

    def edge(candidate, reference, factor, question):
        edges.append(dict(candidate=candidate, reference=reference, factor=factor, hypothesis=question))

    for rich, simple in (("full", "main"), ("no-items", "no-items-main")):
        edge(rich, simple, "supervision", "固定可见历史，增加辅助监督与区间损失能否改善四周减半预测？")
    for rich, simple in (("full", "no-items"), ("main", "no-items-main"), ("no-ema", "no-items-no-ema")):
        edge(rich, simple, "item_quality", "保持权重平均和监督不变，加入曲目方向及覆盖率是否有益？")
    for ema, base in (("full", "no-ema"), ("no-items", "no-items-no-ema")):
        edge(ema, base, "ema", "固定输入和训练步数，参数平均能否带来稳定增益？")
    edge("week-auxiliary", "full", "seven_day", "原有主头加首周十档监督是否有益？")
    edge("week-marginal", "week-auxiliary", "seven_day", "对预测档位边际化能否改善主分数？")
    edge("week-conditional", "week-marginal", "seven_day", "显式训练各档内的条件风险是否有额外收益？")
    # 实验目标也是检查整个分支。多个组成项共同改变，不能用这一对解释单项机制。
    edge("week-conditional", "full", "seven_day", "完整首周分支作为一组改动，相对原版是否改善？")
    return edges


def _input(base, path, profile):
    base, path = plain(base), plain(path)
    guard.disjoint(guard.SOURCE, base)
    guard.disjoint(path, base)
    require(path.is_file() and path.stat().st_nlink == 1, "03§5.1：需要独立的基线配方")
    return base, matrix(read(path), profile)


def _files(data):
    return {"matrix.json": data, **{f"recipes/auto/{a['recipe_sha256']}.json": a["recipe"]
                                     for a in data["arms"].values()}}


def verify(base, path, profile):
    """从基线独立重建。核对全部文件和字节，不相信目录内自报的摘要。"""
    base, data = _input(base, path, profile)
    return verify_matrix(base, data)


def verify_matrix(base, data, *, incomplete=False):
    """03§5.1：后续假设与首轮消融共用同一文件白名单。data 由调用者从原始证据重建。"""
    base = plain(base)
    expected = _files(data)
    require(base.is_dir(), "03§1：消融工作区不存在")
    seen = set()
    for p in base.rglob("*"):
        rel = p.relative_to(base).as_posix()
        require(not p.is_symlink(), "03§1：消融矩阵中不能有链接")
        if p.is_dir():
            require(rel in ("recipes", "recipes/auto"), "03§1：消融矩阵中有多余目录")
            continue
        require(rel in expected and p.is_file() and p.stat().st_nlink == 1
                and p.read_bytes() == canonical(expected[rel]) + b"\n",
                "03§5.1：消融矩阵或配方已改变")
        seen.add(rel)
    if incomplete:
        require("matrix.json" not in seen, "03§5.1：已经提交的矩阵不允许修复")
        return None
    require(seen == set(expected), "03§5.1：消融矩阵或配方缺失")
    return dict(arms=len(data["arms"]), comparisons=len(data["comparisons"]),
                matrix_sha256=digest(data), training_authorized=False, registrable=False)


def export(base, path, profile):
    base, data = _input(base, path, profile)
    require(not base.exists() or (base.is_dir() and not any(base.iterdir())),
            "03§1：导出只接受新目录或空目录")
    files = _files(data)
    for name, value in files.items():
        if name != "matrix.json":
            save(base / name, value)
    save(base / "matrix.json", data)
    return verify(base, path, profile)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--profile", choices=("three", "five", "historical"), required=True)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--out", type=Path)
    op.add_argument("--verify", type=Path)
    args = p.parse_args(argv)
    try:
        action = verify if args.verify is not None else export
        print(canonical(action(args.verify or args.out, args.reference, args.profile)).decode())
        return 0
    except (Blocked, OSError, ValueError, TypeError, RuntimeError, KeyError):
        print("03§5.1：VQ 基线或导出位置不符，未完成消融矩阵", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
