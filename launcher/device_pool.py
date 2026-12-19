"""00§4、§5.3、03§4.2：指定设备内累计不限，逐批绑定实际工作，逐次核销。

由负责人指派的开发会话在独立分支起草。只识别独立服务投递的设备清单和前批清账。
旧版缺字段、空值或超大数字都不是设备授权。签发前的检查不能导入宿主计划。
"""

import math
import re

from launcher import core


INTAKE = "m9-intake-devices-v1"
POLICY = "devices-v1"
COUNTERS = ("rounds", "trials", "card_hours", "queries")


def active(budget):
    return isinstance(budget, dict) and budget.get("policy") == POLICY


def _check(ok, message):
    if not ok:
        raise core.LaunchError("03§4.2：" + message)


def _counter(key, value):
    return (type(value) in ((int, float) if key == "card_hours" else (int,))
            and 0 <= value <= 2**53 and math.isfinite(value))


def _hash(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value)


def devices(workers):
    """按物理机和本地卡号确定范围。调度 CPU 不占一个卡位，不允许候选指定额外主机。"""
    _check(type(workers) is list and len(workers) >= 2 and workers[0]["slot"] == "cpu",
           "需要调度身份和明确的设备清单")
    ids = []
    for i, worker in enumerate(workers):
        host, slot = worker["host"], worker["slot"]
        _check(type(host) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", host), "主机名不合法")
        if slot == "cpu":
            _check(i == 0, "训练清单仅首项为调度端")
            continue
        _check(type(slot) is int and slot >= 0, "卡号不合法")
        ids.append([host, slot])
    _check(ids and len(ids) == len({tuple(i) for i in ids}), "卡位重复或为空")
    return sorted(ids)


def accounting(series_id, closing, workers):
    """由准备端从受信投递的清账原件取数。跨批登记还须与上一代 active 逐项核对。"""
    totals = dict.fromkeys(COUNTERS, 0)
    if closing is not None:
        _check(type(closing) is dict and set(closing) == {
            "authorization", "generation", "snapshot", "pending", "closed", "totals"}
            and all(_hash(closing[k]) for k in ("authorization", "generation", "snapshot"))
            and closing["closed"] is True and type(closing["pending"]) is int and closing["pending"] == 0,
            "缺少完整的前批清账材料")
        totals = closing["totals"]
        _check(type(totals) is dict and set(totals) == set(COUNTERS)
               and all(_counter(k, v) for k, v in totals.items()), "清账累计项不完整")
    return dict(policy=POLICY, budget_id=series_id, cards=len(devices(workers)),
                closing_sha256=core.record_digest(closing),
                **{"prior_" + k: totals[k] for k in COUNTERS})


def binding(record):
    """跨批固定设备、变更类别和隔离边界。具体配方、安装和任务图另由当批完整审批约束。"""
    b, t, workers = record["budget"], record["template"], record["workers"]
    _check(set(b) == {"policy", "budget_id", "cards", "family_sha256", "goal_sha256",
                      "classes_sha256", "closing_sha256", *("prior_"+k for k in COUNTERS)}
           and active(b) and record["schema_version"] == "m9-campaign-v2"
           and t.get("training_only") == "pwm-yambda-v1" and t.get("truth_sha256") == {}
           and t["expires"] is None, "仅允许已登记的五窗训练设备范围，不得混用限额或真值")
    roster = devices(workers)
    _check(type(b["cards"]) is int and b["cards"] == len(roster)
           and type(b["budget_id"]) is str and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,79}", b["budget_id"])
           and all(_counter(k, b["prior_"+k]) for k in COUNTERS)
           and all(_hash(b[k + "_sha256"]) for k in ("family", "goal", "classes", "closing"))
           and _hash(t["catalog_sha256"]) and _hash(t["protected_sha256"])
           and type(t["env_id"]) is str and t["env_id"]
           and type(t["memory_bytes"]) is int and t["memory_bytes"] > 0
           and type(t["site"]["seconds"]) is int and 0 < t["site"]["seconds"] <= 7200,
           "设备清单、历史用量、批次摘要或单次时限不符")
    return dict(policy=POLICY, budget_id=b["budget_id"], devices=roster, scheduler=workers[0]["host"],
                family=b["family_sha256"], data=t["catalog_sha256"], env=t["env_id"],
                protected=t["protected_sha256"], site=core.record_digest(t["site"]), memory=t["memory_bytes"])


def plan_family(plan):
    """仅在监督方案内变动状态模型结构。主对照、训练配方、输入和时间边界不可跨批偷换。"""
    goal, pair = plan["goal"], plan["pair"]
    fixed = {k: v for k, v in goal.items() if k != "primary"}
    _check(goal["reference"] == "joint_J" and goal["primary"] not in ("joint_E", "joint_J")
           and {"joint_E", "joint_J", goal["primary"]} <= set(pair), "须保留主网、容量对照和状态候选")
    controls = {name: pair[name] for name in ("joint_E", "joint_J")}
    for name, recipe in pair.items():
        if name in controls:
            continue
        model = recipe["model"]
        _check(model.get("input_layer") == "columns" and model.get("pwm") in ("factored", "block", "local")
               and recipe["train"] == controls["joint_J"]["train"],
               "指定设备只接受已登记输入与训练方法的状态模型")
    return core.record_digest(dict(task=fixed, controls=controls, category="supervised-pwm"))


def job_hours(plan, seconds):
    """既有任务图格式保留本批最坏预留值，只用于核验计划，不是累计上限。"""
    _check(type(seconds) is int and 0 < seconds <= 7200, "周模型单次用时越界")
    return len(plan["pair"]) * len(plan["goal"]["seeds"]) * (seconds+1) / 3600
