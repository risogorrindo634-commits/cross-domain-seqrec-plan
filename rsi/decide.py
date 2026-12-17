"""04§4：将评测器结果写入开发回执，不合并判定、不自行晋级或请求锁定数据。"""

from rsi.dag_ledger import ancestors, totals
from rsi.recorded import valid_hash
from rsi.schema import digest, require


def research_order(rows, comparisons, expanded):
    """04§4：用已核对的逐期反馈安排下一项假设。只选择消融顺序，不合并期别或替换基线。"""
    index = {r["request_sha256"]: r for r in comparisons}
    seen = {}
    for row in comparisons:
        roster = valid_hash(row["eval_users_sha256"])
        require(seen.setdefault(row["panel"], roster) == roster, "02§6：同期开出的应评人群不一致")
    uses = []

    def supported(candidate, reference, factor):
        selected = [r for r in rows if (r["candidate"], r["reference"], r["factor"]) ==
                    (candidate, reference, factor)]
        require(len(selected) == len(seen) == 2 and {r["panel"] for r in selected} == set(seen)
                and len({r["comparison_id"] for r in selected}) == 1,
                "02§6：改变后续方向需要同一问题的两个开发期回执")
        for row in sorted(selected, key=lambda r: r["panel"]):
            record = index[row["request_sha256"]]
            uses.append(dict(panel=row["panel"], eval_users_sha256=record["eval_users_sha256"],
                             comparison_id=row["comparison_id"], request_sha256=row["request_sha256"],
                             result_sha256=row["result_sha256"], candidate=candidate, reference=reference,
                             factor=factor, verdict=row["judgement"]["verdict"]))
        return all(r["judgement"]["verdict"] == "通过" for r in selected)

    # 不能用主标签上的路由结果替代十一任务的直接对照。没有双期支持时先检验较简单的方案，
    # 这不构成其优于或不低于另一方案的结论，也不按最大增益挑某个时期。
    experts = (supported("tasks11-experts", "tasks11-shared", "moe") if expanded
               else supported("joint_E", "joint_J", "moe"))
    route = "experts" if experts else "shared"
    order = ["vq"]
    if expanded:
        supervision = supported("tasks11-" + route, "tasks1-" + route, "supervision")
        order = ["seven_day", "item_ema"] if supervision else ["item_ema", "seven_day"]
    return dict(rule="m9-feedback-order-v1", recipient="rsi.followup", routing=route, order=order, used=uses,
                promoted=False, changed_baseline=False)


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
