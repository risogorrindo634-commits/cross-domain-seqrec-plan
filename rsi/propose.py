"""04§4：受监督的单因素提议。只消费已授权的聚合反馈，开发样例不改自主级别。"""

from copy import deepcopy

from rsi import priors
from rsi.schema import digest, require


# 06§1#2、§3#4、§7：保留第二个时期，不优先重试池化变体或只拉长训练。
# 06§2#3 所述量级不能作为新输入的硬上限。这里仅用合成面板检查编排机制。
SPACE = {
    "use_shortcut": (False, "关闭线性捷径后，逐列编码能否独立保留合成面板的可预测信号？"),
    "n_bins": (4, "减少数值分段能否在两期保留信号并降低方差？"),
    "norm_shrink": (0.0, "关闭归一化收缩是否有利于保留周期间差异？"),
}


def baseline(recipe: dict) -> dict:
    result = deepcopy(recipe)
    # 将默认值显式写进两臂，避免依赖未记录的默认选择。
    result["model"].setdefault("use_shortcut", True)
    return result


def candidate(reference: dict, factor: str) -> dict:
    require(factor in SPACE, "04§4：因子超出已声明的搜索空间", "POLICY_BLOCKED")
    result = deepcopy(reference)
    result["model"][factor] = SPACE[factor][0]
    require(digest(result) != digest(reference), "03§5.1：改动未生效")
    return result


def propose(policy: dict, reference: dict, history: list[dict], *, parent=None) -> tuple[dict, dict]:
    """当对照在任一期失效时先试归一化。两期都有支持时再试降低模型复杂度。"""
    used = {r["factor"] for r in history}
    # 04§4：选父可以跳过关闭分支，但已试过的方向仍按完整历史去重。
    require(parent is None or parent in history, "03§4.2：提议引用了未知的父候选", "POLICY_BLOCKED")
    previous = parent if parent is not None else (history[-1] if history else None)
    directions = ["use_shortcut", "n_bins", "norm_shrink"]
    if previous and not all(v == "通过" for v in previous["feedback"]):
        directions[1:] = reversed(directions[1:])
    remaining = [f for f in directions if f not in used]
    require(remaining, "04§4：预登记搜索空间已用完，停止提议", "BUDGET_EXCEEDED")
    factor = remaining[0]
    recipe = candidate(reference, factor)
    return make_card(policy, recipe, factor, SPACE[factor][1], previous), recipe


def make_card(policy, recipe, factor, hypothesis, previous, *, reference="smoke", lineage="synth-panel"):
    """04§4：共用问题和执行字段。可选对照由计划层从对应路线重新构造并核验。"""
    review = priors.profile(factor)
    token = digest([policy["round_id"], factor, digest(recipe)])[:16]
    model = "candidate-" + token
    card = {
        "schema_version": "rsi-card-v1", "card_id": "card-" + token,
        "lineage_id": lineage, "parent_card_ids": [previous["card_id"]] if previous else [],
        "tier": "M", "factor": factor, "hypothesis": hypothesis,
        "stop_condition": "按计划完成双期后停止，任一硬门禁失败立即停止，不追加种子。",
        "recipe": {"sha256": digest(recipe), "path": f"{digest(recipe)}.json"},
        "controls": {"baseline_arm": reference, "without_change_arm": reference, "reuse_best_arm": reference},
        "question": {
            "question_id": "question-" + token, "model": model, "reference": reference, "noise_from": reference,
            "expect": "更高", "delta": policy["delta"], "objective": "engineering", "mode": "strict",
            "judge_on": ["oot"], "task": policy["task"], "dataset_form": policy["dataset_form"],
            "train_panels": policy["train_panels"], "pretrain_panels": [], "init_from": None,
            "judge_anchors": policy["judge_anchors"], "gbdt_reference": None, "check_fusion": False,
        },
        "execution": {"seeds": policy["seeds"], "devices": 1, "backend": policy["backend"],
                      "timeout_seconds": policy["limits"]["timeout_seconds"], "device_cache_mib": 0},
        "priors_check": review["priors_check"],
        "disclosures": ["纯合成工程验证，两臂都重训，按实际启动次数计费。", review["information"]],
    }
    return card
