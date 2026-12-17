"""M9 §5、§7.2：无跨期进展时只停相应分支，完整账目跨轮保留。

03 §4.2 的复核、计费和终身累计均不清零。这里的计数只决定是否继续提出后代。
一次整卡先按原计划结算，等两期回执齐备后再看进展，不截断种子或按训练轮数早停。
"""

from collections import defaultdict

from rsi.schema import require


def _history(rows):
    # 执行账本自身先验证事件顺序、结算唯一性和问题摘要。这里不用候选名或可变谱系名分组。
    plans, receipts, comparisons = {}, {}, defaultdict(list)
    launched = defaultdict(set)
    for row in rows:
        name = row["event"]
        if name == "plan":
            plans[row["card_id"]] = row
        elif name == "settled" and row["launched"]:
            launched[row["card_id"]].add(row["trial_id"])
        elif name == "comparison":
            comparisons[row["card_id"]].append(row)
        elif name == "receipt":
            receipts[row["card_id"]] = row

    # plan 的父节点一定在前。一个共同祖先在多父合流处只算一次，某个兄弟的通过不能清空另一支。
    pending = {}
    for card, plan in plans.items():
        rows_for_card = comparisons[card]
        receipt = receipts.get(card)
        periods = plan["question"]["judge_anchors"]
        supported = (receipt and receipt["code"] == "DONE" and len(periods) >= 2
                     and receipt.get("feedback") == ["通过"] * len(periods)
                     and [r["panel"] for r in rows_for_card] == periods
                     and all(r.get("signed") is True and r["question_sha256"] == plan["question_sha256"]
                             and r.get("judgement", {}).get("verdict") == "通过" for r in rows_for_card))
        if supported:
            pending[card] = set()
        else:
            pending[card] = launched[card].union(*(pending[parent] for parent in plan["parents"]))
    return pending, receipts


def summary(rows, policy):
    """开发摘要只提供可核查的计数和是否关闭，不投影人群、路径或单条记录。"""
    limit = policy["gates"].get("no_progress_trials")
    if limit is None:
        return {}
    pending, receipts = _history(rows)
    return {card: dict(trials=len(pending[card]), closed=len(pending[card]) > limit) for card in receipts}


def select_parent(rows, policy):
    """只从完结的开放末端取父候选。不能跳回祖先重开已关闭的分支。"""
    completed = [r for r in rows if r["event"] == "receipt" and r["code"] == "DONE"]
    if not completed:
        return None
    state = summary(rows, policy)
    if not state:
        return completed[-1]
    used = {p for r in rows if r["event"] == "plan" and r["card_id"] in state for p in r["parents"]}
    for receipt in reversed(completed):
        card = receipt["card_id"]
        if card not in used and not state[card]["closed"]:
            return receipt
    require(False, "M9§7.2：没有可继续的已结算分支", "BUDGET_EXCEEDED")


def require_open(rows, policy, parents):
    """提议、冻结和领取时都按父链复算。合并几个单独未越线的分支也可能越线。"""
    limit = policy["gates"].get("no_progress_trials")
    if limit is None or not parents:
        return
    pending, receipts = _history(rows)
    require(all(parent in receipts for parent in parents), "03§4.2：父候选尚未结算", "POLICY_BLOCKED")
    seen = set().union(*(pending[parent] for parent in parents))
    require(len(seen) <= limit, "M9§7.2：该分支连续未获跨期通过的试验已超过上限", "BUDGET_EXCEEDED")
