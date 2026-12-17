"""汇总本问题所有显式传入的训练目录。只读计划、次数与成本，不接触预测和标签。"""

import argparse
from pathlib import Path
import math

from adapters.layout import LAYOUTS
from m8_replay.run import ARMS, atomic, digest, read
from panel_io import integrity


def summarize(roots):
    events = []
    sources = {}
    questions = set()
    for root in roots:
        plan = read(root / "plan.json")
        trials = read(root / "trials.json")
        key = digest(plan)
        questions.add(plan["question"])
        if (
            len(questions) != 1
            or plan["question"] != LAYOUTS[plan["scale"]].question
            or plan["lineage"] != {"linear": None, "ple": "linear"}
        ):
            raise ValueError("03 §4.2：问题或谱系不一致")
        if root.resolve() in sources:
            raise ValueError("03 §4.2：不能重复传入同一账本")
        sources[root.resolve()] = dict(
            name=root.name,
            plan_sha=key,
            ledger_sha=digest(trials),
            scale=plan["scale"],
            starts=len(trials),
        )
        for event in trials:
            if (
                event.get("state") not in ("done", "failed")
                or event.get("arm") not in ARMS
                or event.get("plan_sha") != key
                or event["id"] != digest([plan, event["arm"], event["seed"]])
                or not math.isfinite(event["seconds"])
                or event["seconds"] < 0
            ):
                raise ValueError("03 §4.2：有未结算或无法追踪的执行，先人工对账")
        events.extend(trials)

    def cost(arms):
        chosen = [e for e in events if e["arm"] in arms]
        seconds = sum(e["seconds"] for e in chosen)
        return dict(
            starts=len(chosen),
            failed=sum(e["state"] == "failed" for e in chosen),
            seconds=seconds,
            card_hours=seconds / 3600,
        )

    arms = {}
    for name in ARMS:
        lineage = cost(ARMS if name == "ple" else [name])
        arms[name] = dict(
            parent="linear" if name == "ple" else None,
            own=cost([name]),
            lineage=lineage,
            needs_locked_review=lineage["starts"] > 50,
        )
    return dict(
        question=questions.pop(),
        sources=list(sources.values()),
        arms=arms,
        total=cost(ARMS),
        auto_start=False,
    )


if __name__ == "__main__":
    integrity.require("m8_replay.audit")  # 00§5.1：RSI 驱动每次启动核对两份哈希清单
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    atomic(args.out / "costs.json", summarize(args.runs))
