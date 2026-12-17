"""04§4：将评测器结果写入开发回执，不合并判定、不自行晋级或请求锁定数据。"""

from rsi.dag_ledger import ancestors, totals
from rsi.schema import digest, require


def finish(journal, plan, card, *, failure=None):
    card_id = plan["card_id"]
    with journal.locked() as rows:
        existing = [r for r in rows if r["event"] == "receipt" and r["card_id"] == card_id]
        if existing:
            return existing[0]
        local = [r for r in rows if r.get("card_id") == card_id]
        costs = totals(local)
        require(costs["reserved_trials"] == 0, "07§2.4：仍有待核对尝试，不得结案", "PREMISE_FAILED")
        evidence = [r for r in local if r["event"] == "comparison"]
        if not failure:
            require([r["panel"] for r in evidence] == plan["question"]["judge_anchors"]
                    and all(r["question_sha256"] == plan["question_sha256"] for r in evidence),
                    "02§6：问题不符或少判定期", "PREMISE_FAILED")
        feedback = [r["judgement"]["verdict"] for r in evidence]
        divergence = bool(not failure and feedback and feedback[0] == "通过" and any(
            r["judgement"]["verdict"] != "通过" and (r["judgement"]["direction"] in ("更低", "持平")
            or r["judgement"]["mean_d_auc"] <= 0) for r in evidence[1:]))
        claims = [{"panel": r["panel"], "comparison_sha256": r["comparison_sha256"], "field": "judgement." + k}
                  for r in evidence for k in r["judgement"]]
        lineage = totals(rows, cards=ancestors(rows, card_id))
        # 03§4.2 超过阈值只提出复核意向，保管人仍独立控制每个锁定批次。
        intents = []
        if lineage["launched_trials"] > 50 or totals(rows)["queries"] > 50:
            intents.append({"intent": "review_search_history", "intent_id": digest([card_id, "review"])})
        return journal._append(
            rows, "receipt", card_id=card_id, lineage_id=plan["lineage_id"], question_id=plan["question_id"],
            run_id=plan["run_id"], fingerprint=plan["fingerprint"], status="failed" if failure else "done",
            code=failure or "DONE", factor=card["factor"], feedback=feedback, claims=claims,
            divergence=divergence, disclosures=card["disclosures"], intents=intents,
            memory="只报数、不判定" if journal.policy["backend"] == "cpu" else "工程验收",
            return_format=None if failure else "rsi-return-v1",
            registrable=False, promoted=False, lineage=lineage, **costs)
