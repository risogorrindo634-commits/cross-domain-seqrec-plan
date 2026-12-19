"""M9 · PWM 的最小合成谱系（04 §4、03 §4.2）。

先做一次整体替换，再根据首卡两期签名反馈改变一个开关。两张卡都使用固定的
主标签监督、种子、步数和任务头。关闭 STATE 会同时改变多条路径。此模块不改真实空间、预算、候选晋级或评测规则。
"""
from __future__ import annotations

from copy import deepcopy

from rsi import priors
from rsi.propose import make_card
from rsi.schema import canonical, digest, require


LINEAGE = "synth-panel-pwm"
# 03 §5.1：包括显式开启的原有捷径。对照改变时须先重审匹配关系，不能悄悄沿用旧问题。
REFERENCE_HASH = "62ec97dcc1c986b7d2af69d295723dbe6115fd096b2290144b46d12ddf98b09b"
QUESTIONS = {
    "pwm_bundle": ("smoke", "换为因果逐列编码、同期组交互和状态传递的整体方案，能否在两个合成期都通过？"),
    "pwm_groups": ("pwm-single", "整体方案尚无双期支持。固定参数量，多组与单组相比能否在两期都通过？"),
    "pwm_state": ("pwm-mean", "整体方案有双期支持。可学习 STATE 与同宽组均值相比能否在两期都通过？"),
}
RULE = "首卡两期均通过才拆 STATE，否则先查组压缩。第二卡后停止，不追加训练。"


def matrix():
    """只列出两步以内的候选和未授权的后续方向，不据此发起任何执行。"""
    return dict(lineage=LINEAGE, route="pwm", rule=RULE, training_authorized=False, registrable=False,
                nodes=[dict(factor=k, reference=ref, hypothesis=h, prior=priors.profile(k),
                            parent=None if k == "pwm_bundle" else "pwm_bundle")
                       for k, (ref, h) in QUESTIONS.items()],
                deferred=["balanced", "block", "local", "bidirectional", "no_temporal_conv",
                          "no_shortcut", "capacity_match", "correlation", "pretraining"])


def followup(verdicts):
    """04 §4：只看完整的两期反馈，失败和证据不足都不能当成通过。"""
    require(len(verdicts) == 2 and all(v in ("通过", "未通过", "证据不足") for v in verdicts),
            "02 §6：PWM 需要两个有效判定", "PREMISE_FAILED")
    return "pwm_state" if all(v == "通过" for v in verdicts) else "pwm_groups"


def select(rows, policy):
    """只消费同一轮合成计划的完整签名回传。不能把另一条谱系的反馈当成父卡。"""
    require((policy["scope"], policy["mode"], policy["backend"]) == ("synthetic", "supervised", "cpu")
            and "budget_id" not in policy["budget"],
            "00 §4、03 §4.2：PWM 路线只接受独立的受监督 CPU 合成演练", "POLICY_BLOCKED")
    plans = [r for r in rows if r["event"] == "plan"]
    returns = [r for r in rows if r["event"] == "receipt"]
    if not plans and not returns:
        return "pwm_bundle", None
    require(len(plans) <= 1, "04 §4：PWM 两步谱系已用完", "BUDGET_EXCEEDED")
    require(len(plans) == len(returns) == 1, "07 §2.4：PWM 父卡尚未完成", "POLICY_BLOCKED")
    plan, parent = plans[0], returns[0]
    require(plan["round_id"] == parent["round_id"] == policy["round_id"]
            and plan["lineage_id"] == parent["lineage_id"] == LINEAGE
            and plan["manifest"]["factor"] == parent["factor"] == "pwm_bundle"
            and plan["card_id"] == parent["card_id"] and parent["code"] == "DONE"
            and parent["registrable"] is False and parent["promoted"] is False,
            "03 §4.2：PWM 父卡须是本轮已完结合成根卡", "POLICY_BLOCKED")
    comparisons = [r for r in rows if r["event"] == "comparison" and r["card_id"] == plan["card_id"]]
    require([r["panel"] for r in comparisons] == policy["judge_anchors"]
            and all(r["signed"] is True and r["question_sha256"] == plan["question_sha256"]
                    for r in comparisons)
            and [r["judgement"]["verdict"] for r in comparisons] == parent["feedback"],
            "02 §6：PWM 需要同一问题的完整双期签名反馈", "PREMISE_FAILED")
    return followup(parent["feedback"]), parent


def propose(policy, smoke, rows):
    """固定同一个 PWM 候选。第二卡重训该候选并复核复现性，只改变反事实对照。"""
    require(digest(smoke) == REFERENCE_HASH, "03 §5.1：PWM 监督基准与登记配方不符", "POLICY_BLOCKED")
    factor, parent = select(rows, policy)
    reference, hypothesis = QUESTIONS[factor]
    chosen = deepcopy(smoke)
    chosen["model"].update(pwm="factored", pwm_grouping="semantic", pwm_state=True, pwm_causal=True)
    control = deepcopy(smoke if factor == "pwm_bundle" else chosen)
    if factor == "pwm_groups":
        control["model"]["pwm_grouping"] = "single"
    elif factor == "pwm_state":
        control["model"]["pwm_state"] = False
    card = make_card(policy, chosen, factor, hypothesis, parent, reference=reference, lineage=LINEAGE)
    card["stop_condition"] = RULE + " 硬门禁失败立即停止，缺期不继续。"
    card["disclosures"].append("两期不同时通过就不支持本卡假设。合成反馈只检查机制，不代表真实收益。")
    # 04 §4：把对照的完整摘要写进披露，便于从卡片回溯匹配条件。
    card["disclosures"].append("对照配方 SHA-256 " + digest(control))
    return card, chosen, control


if __name__ == "__main__":
    print(canonical(matrix()).decode())
