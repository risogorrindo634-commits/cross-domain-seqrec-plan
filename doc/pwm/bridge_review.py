"""04 §4：按预登记方向整理训练侧回传。只读汇总，不能代替服务验签或唯一评测器。"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import fmean

from rsi import pwm_pilot
from rsi.recorded import bounded, valid_hash
from rsi.schema import canonical, digest, fields, number, read, require


def _paired(rows, contrasts, seeds):
    """只对已回传的末轮指标做配对减法。不给训练内信号附加跨期判定。"""
    def diff(left, right, key):
        return [rows[left, s][key] - rows[right, s][key] for s in seeds]

    pairs = {name: {k: diff(*arms, k) for k in ("val_auc", "val_ap")}
             for name, arms in contrasts.items()}
    # 两个差值必须逐种子相减。同周期注意力对照仍保留因果卷积。
    if "message" in contrasts:
        pairs["history_interaction"] = {
            k: [a - b for a, b in zip(pairs["message"][k], pairs["local_message"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "change_four" in contrasts:
        # 04 §4：先在同一用户窗口、同一个种子内扣除一期变化，不能分别挑最优种子。
        pairs["span_interaction"] = {
            k: [a - b for a, b in zip(pairs["change_four"][k], pairs["change_one"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    return {name: {k: dict(per_seed=v, mean=fmean(v)) for k, v in measures.items()}
            for name, measures in pairs.items()}


def review(code, deliveries, *, grouping=False, windows=False, grid=False):
    """接收同一计划的一轮或多轮已核验回传。只输出汇总、来源摘要和费用，不回显原始记录。"""
    require(sum((windows, grouping, grid)) <= 1, "04 §4：一次只能回看一份计划")
    if grid:
        plan = pwm_pilot.grid_proposal(code / "recipes")
    elif windows:
        plan = pwm_pilot.window_proposal(code / "recipes")
    elif grouping:
        plan = pwm_pilot.grouping_proposal(code / "recipes")
    else:
        plan = pwm_pilot.bridge_proposal(code)
    classes, seeds = plan["classes"], plan["goal"]["seeds"]
    expected = [(name, seed) for name in classes["order"] for seed in seeds]
    rows, orders, sizes = {}, {}, {}
    feedback, costs, references = [], [], set()
    scope, cohort, counters = set(), set(), set()
    prior_hours = None
    identifiers = {"fingerprint": set(), "receipt": set()}
    for delivery in deliveries:
        fields(delivery, "packet summary budget_id promoted")
        packet, item = delivery["packet"], delivery["summary"]
        fields(packet, "schema_version split rows graph_sha256 study_sha256 registration_sha256 env_id "
                       "protected_sha256 trials card_hours predictions queries registrable promoted")
        require(delivery["promoted"] is False and packet["promoted"] is False
                and packet["registrable"] is False and packet["split"] == "train_holdout"
                and packet["schema_version"] == "m9-pwm-pilot-feedback-v1"
                and number(packet["queries"], integer=True) == number(packet["predictions"], integer=True) == 0,
                "01 §8：只接受未晋级、零查询的训练内回传")
        require(digest(item["proposal"]) == digest(plan) and digest(packet) == item["feedback"]
                and item["graph"] == packet["graph_sha256"], "04 §4：计划、任务图或回传摘要不符")
        feedback.append(item["feedback"])
        scope.add(digest([delivery["budget_id"], valid_hash(packet["study_sha256"]),
                          packet["env_id"], valid_hash(packet["protected_sha256"])]))
        references.add(valid_hash(packet["graph_sha256"]))
        valid_hash(packet["registration_sha256"])
        part = packet["rows"]
        count = number(packet["trials"], integer=True, minimum=1)
        require(count == len(part) == item["own_trials"] and count % len(seeds) == 0,
                "03 §4.2：须按完整的配对种子组结算")
        for row in part:
            fields(row, "arm seed fingerprint recipe_sha256 population order n_train n_val expected_steps "
                        "parameters peak_bytes val_auc val_ap receipt card_hours")
            key = row["arm"], number(row["seed"], integer=True)
            require(len(rows) < len(expected) and key == expected[len(rows)]
                    and row["recipe_sha256"] == classes["recipes"][key[0]],
                    "04 §4：顺序、种子或配方不符")
            rows[key] = row
            for name, values in identifiers.items():
                values.add(valid_hash(row[name]))
            for name in ("n_train", "n_val", "expected_steps", "parameters", "peak_bytes"):
                number(row[name], integer=True, minimum=1)
            for name in ("val_auc", "val_ap"):
                bounded(row[name])
            require(0 < number(row["card_hours"]) <= 2, "03 §4：单次训练计费不符")
            fields(row["order"], "train val")
            for value in row["order"].values():
                valid_hash(value)
            require(orders.setdefault(key[1], row["order"]) == row["order"]
                    and sizes.setdefault(key[0], row["parameters"]) == row["parameters"],
                    "03 §3：相同种子读序或同组参数量变化")
            cohort.add((valid_hash(row["population"]), row["n_train"], row["n_val"], row["expected_steps"]))
        cost = math.fsum(row["card_hours"] for row in part)
        require(math.isclose(cost, number(packet["card_hours"]), rel_tol=1e-12)
                and math.isclose(cost, number(item["own_hours"]), rel_tol=1e-12),
                "03 §4.2：分轮计费不符")
        costs.append(cost)
        counters.add((number(item["trials"], integer=True) - len(rows), number(item["queries"], integer=True)))
        prior = number(item["hours"]) - math.fsum(costs)
        if prior_hours is None:
            prior_hours = prior
        require(item["trials"] >= len(rows) and prior >= -1e-10
                and math.isclose(prior, prior_hours, abs_tol=1e-10, rel_tol=1e-12),
                "03 §4.2：累计消耗不一致")
    require(len(rows) == len(expected) and len(scope) == len(cohort) == len(counters) == 1
            and len(references) == len(feedback) and all(len(v) == len(rows) for v in identifiers.values()),
            "03 §4.2、04 §4：未完成、重复结算或跨计划、人群、步数发生变化")
    # 第二轮 N 减少了 64 个参数。分组对照全部沿用 N，单组也须匹配。
    excluded = set(pwm_pilot.BASELINES)
    if grid:
        excluded.add(pwm_pilot.GRID_LINEAR)
    elif windows:
        excluded.add(pwm_pilot.WINDOW_PARENT)
    elif not grouping:
        excluded.add("pwm_mean")
    require(len({sizes[arm] for arm in classes["order"] if arm not in excluded}) == 1,
            "04 §4：匹配组的参数量不同，停止单因素归因")
    return dict(scope="train_holdout", signature_verified_here=False, registrable=False, promoted=False,
                seeds=seeds, feedback=feedback, trials=len(rows), card_hours=math.fsum(costs),
                contrasts=classes["contrasts"], paired=_paired(rows, classes["contrasts"], seeds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True, help="对应计划的只读代码目录")
    parser.add_argument("--feedback", type=Path, nargs="+", required=True, help="按轮次排序的服务回传")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--grid", action="store_true", help="核对分段刻度对照")
    version.add_argument("--windows", action="store_true", help="核对相邻分窗的对照")
    version.add_argument("--grouping", action="store_true", help="仅核对字段分组对照的回传")
    args = parser.parse_args()
    print(canonical(review(args.code, [read(p) for p in args.feedback], grouping=args.grouping,
                    windows=args.windows, grid=args.grid)).decode())
