"""PWM 开发回传的聚合摘录（02 §6、07 §3.5、§5.4）。

只读复核已完结的双卡演练。逐种子指标、差值、区间、头部提升及结论照录唯一评测器。
只对既有标量报告跨种子算术均值和样本标准差。禁止读取标签、预测明细或导出原始日志。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean, stdev

from rsi import guard, policy, pwm, runner, seal, views
from rsi.dag_ledger import Journal, totals
from rsi.schema import TARGET_CONTRACT_SET, canonical, file_hash, number, plain, read, require


def _side(x):
    return {"auc": x["auc"], "ap": x["ap"], "lift5": x["topk"]["5%"]["lift"]}


def _metrics(payload, seeds):
    require([p["seed_a"] for p in payload["pairs"]] == [p["seed_b"] for p in payload["pairs"]] == seeds,
            "02 §6：双臂的评测器配对次序必须与冻结种子完全一致", "PREMISE_FAILED")
    result = {}
    population = None
    for side in ("candidate", "reference"):
        runs = payload["metrics"][side]
        # 评测器的单臂列表按输入排列，不另带种子。seal 已按两侧启动器回执逐项核对输入次序。
        require(len(runs) == len(seeds), "02 §6：单臂缺少种子", "PREMISE_FAILED")
        raw = [_side(x) for x in runs]
        for source, x in zip(runs, raw, strict=True):
            cohort = {k: source[k] for k in ("n", "n_positive", "positive_rate")}
            require(number(cohort["n"], integer=True) > number(cohort["n_positive"], integer=True) > 0
                    and 0 < number(cohort["positive_rate"]) < 1
                    and (population is None or cohort == population),
                    "02 §2：两臂及各个种子的人群摘要必须一致", "PREMISE_FAILED")
            population = cohort
            require(number(x["auc"]) <= 1 and number(x["ap"]) <= 1,
                    "02 §4：点指标越界", "PREMISE_FAILED")
            number(x["lift5"])
        result[side] = dict(seeds=raw, mean={k: fmean(x[k] for x in raw) for k in raw[0]},
                            auc_sd=stdev(x["auc"] for x in raw))
    pairs = payload["pairs"]
    for pair in pairs:
        for key in ("d_auc", "d_ap", "d_lift5"):
            number(pair[key], minimum=-100 if key == "d_lift5" else -1)
        for key in ("ci_auc", "ci_ap"):
            require(isinstance(pair[key], list) and len(pair[key]) == 2 and
                    -1 <= number(pair[key][0], minimum=-1) <= number(pair[key][1], minimum=-1) <= 1,
                    "02 §4：区间端点不符", "PREMISE_FAILED")
    result["pairs"] = [{k: p[k] for k in ("d_auc", "d_ap", "ci_auc", "ci_ap", "d_lift5")} for p in pairs]
    result["delta_auc_sd"] = stdev(p["d_auc"] for p in pairs)
    result["population"] = population
    return result


def _cost(runtime, frozen, arm, seed):
    folder = runner.location(runtime, frozen, arm, seed)
    train = read(folder / "train_report.json")
    require(train["contract_target"] == TARGET_CONTRACT_SET and train["memory"]["peak_bytes"] is None,
            "03 §4：这里只接受 CPU 合成开发记录", "PREMISE_FAILED")
    times = []
    for view in frozen["evaluation"]:
        anchor = view["panel"].split("/")[1]
        root = runner.location(runtime, frozen, arm, seed, anchor)
        forecast = read(root / "predict_report.json")
        times.append(dict(throughput=forecast["users_per_second"],
                          wall=read(root / "access_log.json")["wall_seconds"]))
    return dict(seed=seed, parameters=train["model"]["n_params"],
                wall=read(folder / "access_log.json")["wall_seconds"], inference=times,
                validation=train["metrics"]["val_auc"], users=train["train_users"],
                weights_sha256=file_hash(folder / "model.safetensors"))


def extract(runtime, journal):
    guard.development(runtime, journal.policy)
    rows = journal.snapshot()
    plans = [e for e in rows if e["event"] == "plan"]
    require(len(plans) == 2 and all(p["lineage_id"] == pwm.LINEAGE for p in plans)
            and plans[1]["parents"] == [plans[0]["card_id"]]
            and totals(rows) == dict(launched_trials=12, card_hours=0, queries=4, reserved_trials=0, reserved_hours=0),
            "03 §4.2：只能摘录完成且结清的 PWM 双卡演练", "PREMISE_FAILED")
    # seal 逐项复核双份记录、输入、配方、签名引用、判定和结算。禁止从网页反推证据。
    verified = seal.seal(runtime, journal)
    require(len(verified) == views.stamp(runtime.ledger, rows) == 2,
            "07 §4：PWM 回传或草稿复核不完整", "PREMISE_FAILED")
    cards = []
    seeds = journal.policy["seeds"]
    for plan in plans:
        key = plan["card_id"]
        require(plan["manifest"]["source"] == runtime.identity(), "03 §1：执行身份不符", "PREMISE_FAILED")
        receipt, = [r for r in rows if r["event"] == "receipt" and r["card_id"] == key]
        evidence = []
        for row in rows:
            if row["event"] != "comparison" or row["card_id"] != key:
                continue
            period = row["panel"].split("/")[1]
            file = plain(runtime.ledger / "comparisons" / key / period / "comparison.json")
            require(file_hash(file) == row["comparison_sha256"], "02 §6：评测器产物变化", "PREMISE_FAILED")
            evidence.append(dict(period=period, judgement=row["judgement"], sha256=row["comparison_sha256"],
                                 **_metrics(read(file), seeds)))
        costs = {arm: [_cost(runtime, plan, arm, seed) for seed in seeds] for arm in ("candidate", "reference")}
        cards.append(dict(card=key, factor=receipt["factor"], plan=plan["plan_sha256"], receipt=receipt["sha256"],
                          reference=plan["control_sha256"], candidate=plan["recipe_sha256"],
                          parent=plan["parents"], periods=evidence, costs=costs))
    require(journal.snapshot() == rows, "07 §5：摘录期间账本发生变化", "PREMISE_FAILED")
    return dict(schema="pwm-synthetic-v1", commit=runtime.version, contract_target=TARGET_CONTRACT_SET,
                panel_versions=[p["contract_version"] for p in plans[0]["train"] + plans[0]["evaluation"]],
                seeds=seeds, n_boot=journal.policy["n_boot"], cards=cards, counts=totals(rows),
                registrable=False, promoted=False, training_authorized=False)


def load_verified(description=__doc__):
    """只接受已经结束且回执完整的演练，供报告和独立的合成研究附录复核。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, default=guard.SOURCE)
    parser.add_argument("--policy", type=Path, default=guard.SOURCE / "rsi/policy.example.json")
    args = parser.parse_args()
    settings = read(plain(args.policy))
    policy.check(settings)
    base = plain(args.base)
    require(plain(base / "records/events.jsonl").is_file(), "07 §2.4：不能为摘录创建空轮次")
    runtime = guard.start(args.code_root, base / "work", base / "records")
    return runtime, extract(runtime, Journal(runtime, settings))


def main():
    _, report = load_verified()
    print(canonical(report).decode())


if __name__ == "__main__":
    main()
