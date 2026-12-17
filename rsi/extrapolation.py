"""M9§6：历史跨规模排序诊断。只比较评测器早已输出的标量，不读预测或用户标签。

每个规模内部先核对人群。两规模可有重叠用户，结果不能用于独立确认或自动启用快筛。
"""

from __future__ import annotations

from itertools import combinations
from math import sqrt

from rsi import schema
from rsi.artifact_check import check_usage, premise
from rsi.policy import SEEDS
from rsi.recorded import bounded, check_evaluation, valid_hash


def _sign(x, y):
    return int(x > y) - int(x < y)


def _top(values, k):
    order = sorted(values, key=values.get, reverse=True)
    if len(order) < k or (len(order) > k and values[order[k - 1]] == values[order[k]]):
        return None  # 临界名次并列时不靠名字打破平局。
    return set(order[:k])


def rank_diagnostics(low: dict, high: dict, reference: str) -> dict:
    """同一组候选的前 k 名重合比例、Kendall τ-b 和相对同一对照的排序一致率。"""
    premise(low.keys() == high.keys() and reference in low and len(low) >= 2, "外推两侧候选集合或对照不一致")
    numerator = pairs_low = pairs_high = 0
    for left, right in combinations(low, 2):
        a = _sign(low[left], low[right])
        b = _sign(high[left], high[right])
        numerator += a * b
        pairs_low += int(a != 0)
        pairs_high += int(b != 0)
    tau = numerator / sqrt(pairs_low * pairs_high) if pairs_low and pairs_high else None
    direction = [_sign(low[k], low[reference]) * _sign(high[k], high[reference])
                 for k in low if k != reference]
    comparable = sum(item != 0 for item in direction)
    table = {"common": len(low), "kendall_tau_b": tau, "relative_order_pairs": comparable,
             "relative_order_agreement": direction.count(1) / comparable if comparable else None}
    for k in (1, 3):
        a, b = _top(low, k), _top(high, k)
        table[f"top{k}_hit"] = None if a is None or b is None else len(a & b) / k
        if a is not None and b is not None:
            table[f"top{k}_low"] = sorted(a)
            table[f"top{k}_high"] = sorted(b)
    return table


def _training(report, spec, tier, seed):
    check_usage(report)
    premise(report["task"] == spec["task"] and report["seed"] == seed and type(report["seed"]) is int
            and not report["pretrain_panels"] and "init" not in report and not report.get("inherited")
            and report["early_stopping"]["enabled"] is False, "外推配对的历史训练阶段、任务或种子不符")
    recipe = report["recipe"]
    premise(valid_hash(report["recipe_sha256"]) == recipe["sha256"]
            and len(report["epochs"]) == schema.number(recipe["train"]["epochs"], integer=True, minimum=1),
            "历史配方摘要缺失或训练轮数不同")
    panels = report["panels"]
    prefix = tier["dataset"] + "/"
    premise(panels and len(set(panels)) == len(panels) and all(p.startswith(prefix) for p in panels)
            and all(u["use"] in ("norm_stats", "finetune") and u["panel"] in panels
                    and u["cutoff"] <= spec["feature_end"] for u in report["data_usage"]),
            "训练面板越界或使用未来监督")
    premise({u["panel"] for u in report["data_usage"] if u["reads"] == "labels:" + spec["task"]} == set(panels),
            "训练面板缺主任务登记")
    # 只比最大截止期会漏掉更早窗口上的辅助监督差异。去掉数据集前缀后逐项核对读取记录。
    supervised = sorted((u["panel"].removeprefix(prefix), u["use"], u["reads"], u["cutoff"])
                        for u in report["data_usage"])
    return {"recipe_sha256": recipe["sha256"], "config": schema.digest(recipe),
            "features": valid_hash(report["model"]["meta_fingerprint"]),
            "usage_sha256": schema.digest(supervised),
            "windows": [p.removeprefix(prefix) for p in panels], "epochs": len(report["epochs"])}


def _tier(sources, spec, tier):
    schema.fields(tier, "dataset evaluation models")
    dataset = schema.identifier(tier["dataset"])
    panel = dataset + "/" + spec["anchor"]
    keys = {str(s) for s in SEEDS}
    premise(set(tier["evaluation"]) == keys and tier["models"], "历史评测缺种子或候选")
    identities, seen, cohorts = {}, set(), set()
    scores = {str(s): {} for s in SEEDS}
    for seed in SEEDS:
        label = str(seed)
        report = sources.get(tier["evaluation"][label])
        cohorts.add(check_evaluation(report, seed, panel, spec["task"]))
        for arm, paths in tier["models"].items():
            schema.identifier(arm)
            premise(set(paths) == keys, "候选未完成相同三种子")
            data = sources.get(paths[label])
            signature = _training(data, spec, tier, seed)
            premise(identities.setdefault(arm, signature) == signature, "同一候选在不同种子下配置不一致")
            file_id = sources.files[paths[label]]
            premise(file_id not in seen, "多次使用同一训练报告")
            seen.add(file_id)
            scores[label][arm] = bounded(report["metrics"][arm]["auc"])
    premise(len(cohorts) == 1 and len({v["recipe_sha256"] for v in identities.values()}) == len(identities),
            "规模内更换应评人群或给同一配方重复编号")
    return scores, identities, cohorts.pop()


def paired_ranks(sources, spec: dict) -> dict:
    schema.fields(spec, "task anchor feature_end reference low high")
    for field in ("task", "anchor", "reference"):
        schema.identifier(spec[field])
    schema.number(spec["feature_end"], integer=True)
    premise(spec["low"]["dataset"] != spec["high"]["dataset"], "规模外推要求两个不同的输入规模")
    low, ids, a = _tier(sources, spec, spec["low"])
    high, peers, b = _tier(sources, spec, spec["high"])
    premise(ids == peers and a[0] != b[0] and a[1] < b[1], "两侧配方、特征、窗口或实际人群不匹配")

    def ordered(scores):
        # 相同数量、同号种子在两侧完整配对。只用既有标量的和取序，不合并三个模型的预测。
        return {arm: sum(s[arm] for s in scores.values()) for arm in ids}

    ref = spec["reference"]
    overall = rank_diagnostics(ordered(low), ordered(high), ref)
    matched = {seed: rank_diagnostics(low[seed], high[seed], ref) for seed in low}
    return {"task": spec["task"], "anchor": spec["anchor"], "reference": ref,
            "low": spec["low"]["dataset"], "high": spec["high"]["dataset"],
            "population_sizes": [a[1], b[1]], "recipes": {k: v["recipe_sha256"] for k, v in ids.items()},
            "common_configs": len(ids), "same_seed": matched, "paired_three_seed": overall,
            "sufficient_count": len(ids) >= 8, "time_transfer_verified": False,
            "fast_screen_verified": False, "screening_enabled": False}
