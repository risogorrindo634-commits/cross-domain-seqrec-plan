"""M9 空跑。固定算例与候选计划分开保存，不训练、不签名、不产生可领取的卡。"""

from pathlib import Path
import tempfile

from rsi import canary, guard, plan, propose, seal
from rsi.artifact_check import premise
from rsi.dag_ledger import totals
from rsi.schema import digest, file_hash, identifier, plain, read, save


def _judge(code: Path, data: Path, policy: dict, question: dict, panel: str):
    """只检查评测器给定的方向和前提，不把算例分数写给候选。"""
    base = data / identifier(panel.split("/")[1])
    canary._call(code, "evaluator.cli", "compare", "--panel", base / "panel",
                 "--candidate", base / question["candidate"], "--reference", base / question["reference"],
                 "--task", question["task"], "--view", "oot", "--expect", question["expect"],
                 "--delta", policy["delta"], "--seed", policy["bootstrap_seed"], "--n-boot", policy["n_boot"],
                 "--out", base / "verdict")
    path = plain(base / "verdict" / "comparison.json")
    result = read(path)
    premise(result["integrity"]["status"] == "development" and result["registrable"] is False
            and result["mode"] == "judged" and result["coverage"]["ok"] and not result["premise_failures"]
            and result["panel"] == panel and result["view"] == "oot" and result["task"] == question["task"],
            "空跑算例的档位、锚点、配对或判定前提不符")
    j = result["judgement"]
    premise(j["n_pairs"] == len(policy["seeds"]) and j["expect"] == question["expect"]
            and j["delta"] == policy["delta"] and j["direction"] == "更高" and j["verdict"] == "通过",
            "预定算例未得到预期的评测器结论")
    return {"panel": panel, "question_sha256": digest(question), "comparison_sha256": file_hash(path),
            "fixture_verdict": j["verdict"], "candidate_evaluated": False}


def run(runtime, policy, base):
    guard.development(runtime, policy)
    runtime.work.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=runtime.work) as scratch:
        tmp = Path(scratch)
        checks = canary.examples(runtime.code, tmp)
        control = propose.baseline(read(runtime.code / "recipes/smoke.json"))
        card, chosen = propose.propose(policy, control, [])
        plan.validate(card, chosen, control, policy)
        # 计划只做格式核对。评测对象另设独立的问题和名称，不借候选名义报告算例收益。
        question = {"question_id": "fixture-strong-flat", "candidate": "strong", "reference": "flat",
                    "expect": "更高", "task": policy["task"], "panels": policy["judge_anchors"]}
        frozen = {"schema_version": "rsi-rehearsal-v1", "scope": "synthetic", "executable": False,
                  "policy_sha256": digest(policy), "source": runtime.identity(), "checks": checks,
                  "proposal_sha256": digest(card), "recipe_sha256": digest(chosen), "control_sha256": digest(control),
                  "proposal_evaluated": False, "fixture_question": question}
        preview = plain(base / "preview.json")
        save(preview, frozen)
        fixtures = tmp / "examples"
        canary._call(guard.SOURCE, "tools.m9_fixture", "--out", fixtures, "--examples")
        evidence = [_judge(runtime.code, fixtures, policy, question, panel) for panel in question["panels"]]
        premise(read(preview) == frozen and guard.code_digest(runtime.code) == runtime.source_sha256,
                "空跑期间计划或交付代码发生变更")
        result = seal.publish_fixture(base / "returns" / "fixture", digest(frozen), question, evidence, totals([]))
    return {**result, "checks": checks, "status": "rehearsed", "launched_trials": 0,
            "proposal_evaluated": False, "training_authorized": False, "reproducibility": "not_run",
            "fixture_comparisons": len(evidence), "plan_sha256": digest(frozen),
            "return_dir": str(base / "returns" / "fixture")}
