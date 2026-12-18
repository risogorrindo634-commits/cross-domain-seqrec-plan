"""03§4.2、04§4：先冻结策略。CPU 演练的试验次数上限不产生 NPU 授权。"""

from datetime import date

from rsi.schema import fields, identifier, number, require, words


SEEDS = [17, 29, 43]


def check(policy: dict) -> None:
    fields(policy, "schema_version round_id mode scope backend slots task dataset_form train_panels "
                   "judge_anchors seeds budget limits gates n_boot bootstrap_seed delta")
    require(policy["schema_version"] == "rsi-policy-v1", "03§5：未知策略版本")
    for key in ("task", "dataset_form", "round_id"):
        identifier(policy[key])
    require(policy["mode"] in ("supervised", "autonomous"), "00§4：运行模式未登记")
    require(policy["scope"] in ("synthetic", "development"), "00§5.1：未知数据范围")
    for key in ("train_panels", "judge_anchors"):
        names = words(policy[key])
        require(len(names) >= (2 if key == "judge_anchors" else 1) and len(set(names)) == len(names),
                "02§5.1：训练或判定锚点缺失或重复")
        for name in names:
            parts = name.split("/")
            require(len(parts) == 2, "01§4：面板标识须为数据集和锚点")
            for part in parts:
                identifier(part)
    require(set(policy["train_panels"]).isdisjoint(policy["judge_anchors"]), "02§5：训练锚点不得用作判定期")
    require(policy["seeds"] == SEEDS and all(type(s) is int for s in policy["seeds"]),
            "02§6.1：必须使用预登记的同号三种子")
    number(policy["n_boot"], integer=True, minimum=1000)
    number(policy["bootstrap_seed"], integer=True)
    require(number(policy["delta"]) < 1, "02§6.3：退化幅度无效")
    budget, limits, gates = policy["budget"], policy["limits"], policy["gates"]
    # 03§4.2@1.2：研究负责人可批准单轮授权或跨轮常设授权。常设授权带编号和到期日；不带就是只管本轮的预算。
    standing = "budget_id" in budget
    fields(budget, "max_card_hours max_trials soft_fraction" + (" budget_id expires_on" if standing else ""))
    if standing:
        identifier(budget["budget_id"])
        try:
            expiry = date.fromisoformat(budget["expires_on"])
            require(expiry.isoformat() == budget["expires_on"], "03§4.2@1.2：到期日须写成 YYYY-MM-DD")
        except (TypeError, ValueError):
            require(False, "03§4.2@1.2：常设授权的到期日须写成 YYYY-MM-DD")
    fields(limits, "memory_bytes timeout_seconds max_parallel")
    # 旧合成演练的策略和摘要原样复验。新自治计划必须在只读策略中明确无进展上限。
    progress = "no_progress_trials" in gates
    fields(gates, "infra_window infra_fraction divergence_streak repro_tolerance" +
           (" no_progress_trials" if progress else ""))
    if progress:
        number(gates["no_progress_trials"], integer=True, minimum=1)
    else:
        require(policy["mode"] == "supervised" and policy["scope"] == "synthetic" and policy["backend"] == "cpu",
                "M9§7.2：缺少无跨期进展的谱系试验上限", "POLICY_BLOCKED")
    number(budget["max_trials"], integer=True, minimum=1)
    hours = number(budget["max_card_hours"])
    require(0 < number(budget["soft_fraction"]) <= 1, "03§4.2：预算预警线越界")
    require(number(limits["timeout_seconds"], integer=True, minimum=1) <= 7200, "03§4.1：周训练超时上界无效")
    parallel = number(limits["max_parallel"], integer=True, minimum=1)
    number(gates["infra_window"], integer=True, minimum=1)
    number(gates["divergence_streak"], integer=True, minimum=1)
    require(number(gates["infra_fraction"]) <= 1 and number(gates["repro_tolerance"]) <= 1e-4,
            "03§3：复现容差或故障率越界")
    slots = policy["slots"]
    if policy["backend"] == "cpu":
        require(hours == 0 and slots == [] and limits["memory_bytes"] is None,
                "03§4：CPU 演练不得登记 NPU 额度或显存")
    else:
        require(policy["backend"] == "npu" and hours > 0 and isinstance(slots, list)
                and all(type(slot) is int and slot >= 0 for slot in slots)
                and len(set(slots)) == len(slots) >= parallel, "03§4.2：缺评审预算或设备槽位不合法")
        number(limits["memory_bytes"], integer=True, minimum=1)
    if policy["scope"] == "synthetic":
        require(policy["train_panels"] == ["synth/A00"] and policy["judge_anchors"] == ["synth/A01", "synth/A02"]
                and policy["task"] == "churn" and policy["dataset_form"] == "synth-weekly-v1",
                "00§5：合成演练不得引用业务面板或锁定期", "POLICY_BLOCKED")
