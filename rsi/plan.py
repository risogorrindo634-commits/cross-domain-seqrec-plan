"""02§6、03§5.1：训练之前冻结问题、配对人群、输入、种子和唯一允许的变更。"""

from __future__ import annotations

import hashlib
import subprocess

from rsi.dag_ledger import plan_hash
from rsi.guard import SOURCE, argv, code_digest, panel_spec
from rsi.policy import SEEDS
from rsi.propose import baseline, candidate, propose
from rsi.schema import canonical, digest, fields, file_hash, identifier, number, plain, read, recipe, require, save, words


def validate(card: dict, chosen: dict, control: dict, policy: dict) -> None:
    fields(card, "schema_version card_id lineage_id parent_card_ids tier hypothesis recipe controls question "
                 "execution priors_check disclosures factor stop_condition")
    require(card["schema_version"] == "rsi-card-v1" and card["tier"] in ("M", "L"), "04§4：快筛默认关闭")
    identifier(card["card_id"])
    identifier(card["lineage_id"])
    parents = words(card["parent_card_ids"])
    require(len(set(parents)) == len(parents) and card["card_id"] not in parents, "03§4.2：重复或循环父卡")
    require(policy["mode"] != "autonomous" or parents, "00§4：自治不能新开根谱系", "POLICY_BLOCKED")
    for parent in parents:
        identifier(parent)
    words([card["hypothesis"], card["stop_condition"]])
    words(card["disclosures"])
    fields(card["priors_check"], "conflicts_with justification cited_analyses")
    priors = card["priors_check"]
    citations = words(priors["cited_analyses"])
    if priors["justification"] is not None:
        words([priors["justification"]])
    if words(priors["conflicts_with"]):
        require(priors["justification"] and citations,
                "06§0：反向提案须有依据", "POLICY_BLOCKED")
    require(card["controls"] == dict(baseline_arm="smoke", without_change_arm="smoke", reuse_best_arm="smoke"),
            "03§5.1：开发演练的固定对照不符", "POLICY_BLOCKED")
    question = card["question"]
    fields(question, "question_id model reference noise_from expect delta objective mode judge_on task dataset_form "
                     "train_panels pretrain_panels init_from judge_anchors gbdt_reference check_fusion")
    for key in ("question_id", "model", "reference"):
        identifier(question[key])
    number(question["delta"])
    require(question["model"] != question["reference"] == question["noise_from"] == "smoke"
            and question["expect"] == "更高" and question["mode"] == "strict" and question["judge_on"] == ["oot"],
            "02§6：对照、口径或期望不符", "POLICY_BLOCKED")
    require(all(question[k] == policy[k] for k in ("train_panels", "judge_anchors", "task", "dataset_form", "delta"))
            and question["pretrain_panels"] == [] and question["init_from"] is None,
            "01§9、02§5.2：面板、来源或锚点未获授权", "POLICY_BLOCKED")
    require(policy["scope"] == "synthetic" and question["objective"] == "engineering"
            and question["gbdt_reference"] is None and question["check_fusion"] is False,
            "04§1：演练不得冒充正式挑战或改用融合", "POLICY_BLOCKED")
    expected = dict(seeds=SEEDS, devices=1, backend=policy["backend"],
                    timeout_seconds=policy["limits"]["timeout_seconds"], device_cache_mib=0)
    require(digest(card["execution"]) == digest(expected), "02§6.1、03§4.2：设备、种子或资源与计划不一致")
    identifier(card["factor"])
    recipe(control)
    recipe(chosen)
    require(digest(candidate(control, card["factor"])) == digest(chosen)
            and card["recipe"] == {"sha256": digest(chosen), "path": f"{digest(chosen)}.json"},
            "03§5.1：只允许登记的一项变化，配方或摘要不符", "POLICY_BLOCKED")


def panels(runtime, policy) -> tuple[list[dict], list[dict]]:
    root = plain(runtime.work / "inputs" / "views")
    train = [panel_spec(root, n, "train", policy["task"]) for n in policy["train_panels"]]
    evaluation = [panel_spec(root, n, "inference", policy["task"]) for n in policy["judge_anchors"]]
    ends = [p["feature_end"] for p in evaluation]
    require(ends == sorted(set(ends)) and max(p["available_at"] for p in train) <= min(ends),
            "01§9、02§5：判定期重复、倒序或早于训练标签可用期", "PREMISE_FAILED")
    require(len({p["columns_sha256"] for p in train + evaluation}) == 1,
            "03§5.1：输入列不一致", "PREMISE_FAILED")
    return train, evaluation


def fingerprint(runtime, policy, train, evaluation, chosen, control, *, init_sha256=None) -> str:
    return digest({"dataset_form": policy["dataset_form"], "task": policy["task"], "train": train,
                   "eval": evaluation, "init_sha256": init_sha256, "recipe_sha256": digest(chosen),
                   "control_sha256": digest(control), "seeds": policy["seeds"], "backend": policy["backend"],
                   "devices": 1, "delivered_source_sha256": runtime.source_sha256, "env_id": runtime.environment})


def prepare(runtime, policy, journal, *, card=None, chosen=None) -> dict:
    rows = journal.snapshot()
    journal.ready(rows)
    journal.capacity(rows)
    control = baseline(read(runtime.code / "recipes/smoke.json"))
    previous = [r for r in rows if r["event"] == "receipt" and r["code"] == "DONE"]
    if card is None:
        card, chosen = propose(policy, control, previous)
    validate(card, chosen, control, policy)
    require(set(card["parent_card_ids"]) <= {r["card_id"] for r in previous},
            "03§4.2：父卡未成功或不存在", "POLICY_BLOCKED")
    root = plain(runtime.work / "inputs")
    if not root.exists():
        subprocess.run(argv("tools.m9_fixture", "--out", root), cwd=SOURCE, check=True, timeout=120,
                       capture_output=True)
    train, evaluation = panels(runtime, policy)
    q = card["question"]
    data = {"card_id": card["card_id"], "question_id": q["question_id"], "lineage_id": card["lineage_id"],
            "parents": card["parent_card_ids"], "question": q, "question_sha256": digest(q),
            "card_sha256": digest(card), "train": train, "evaluation": evaluation,
            "recipe_sha256": digest(chosen), "control_sha256": digest(control),
            "fingerprint": fingerprint(runtime, policy, train, evaluation, chosen, control),
            "manifest": {"reference": control, "candidate": chosen, "factor": card["factor"],
                         "seeds": policy["seeds"], "budget": policy["budget"], "protocol": "02§6@1.0",
                         "capability": "synthetic", "source": runtime.identity(),
                         "policy_sha256": digest(policy), "feedback_sha256": [r["sha256"] for r in previous]}}
    data["plan_sha256"] = plan_hash(data)
    for obj in (chosen, control):
        save(runtime.work / "recipes/auto" / f"{digest(obj)}.json", obj)
    save(runtime.work / "cards" / (card["card_id"] + ".json"), card)
    save(runtime.ledger / "policies" / (policy["round_id"] + ".json"), policy)
    return journal.freeze(data)


def verify(runtime, policy, plan) -> dict:
    require(plan["plan_sha256"] == plan_hash(plan), "02§6：计划摘要不一致", "PREMISE_FAILED")
    card = read(plain(runtime.work / "cards" / (plan["card_id"] + ".json")))
    require(plan["manifest"]["source"] == runtime.identity() and digest(policy) == plan["manifest"]["policy_sha256"]
            and digest(card) == plan["card_sha256"] and digest(card["question"]) == plan["question_sha256"]
            and plan["question"] == card["question"] and code_digest(runtime.code) == runtime.source_sha256
            and digest(read(runtime.ledger / "policies" / (policy["round_id"] + ".json"))) == digest(policy),
            "00§5.1、02§6：代码、策略、问题或卡片发生变化", "PREMISE_FAILED")
    validate(card, plan["manifest"]["candidate"], plan["manifest"]["reference"], policy)
    require(panels(runtime, policy) == (plan["train"], plan["evaluation"]), "01§9：输入视图变更", "PREMISE_FAILED")
    for obj in (plan["manifest"]["candidate"], plan["manifest"]["reference"]):
        path = plain(runtime.work / "recipes/auto" / f"{digest(obj)}.json")
        require(digest(read(path)) == digest(obj) and file_hash(path) == _recipe_file_hash(obj),
                "03§5.1：已冻结的配方发生变化", "PREMISE_FAILED")
    return card


def _recipe_file_hash(recipe_dict):
    return hashlib.sha256(canonical(recipe_dict) + b"\n").hexdigest()
