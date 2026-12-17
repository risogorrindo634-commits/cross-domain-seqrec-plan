"""M9§5.3：旧开发回执的共用字段核对，历史记录不参与正式判定。"""

import re
from statistics import fmean

from rsi import schema
from rsi.artifact_check import premise


def valid_hash(value: str) -> str:
    premise(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "摘要格式错误")
    return value


def bounded(value, *, signed=False):
    schema.number(value, minimum=-1 if signed else 0)
    premise(value <= 1, "历史数值不在有效范围")
    return value


def training_choice(rows, *, candidates, seeds):
    """04§4：仅复核历史训练侧的已报标量，按登记顺序破同分，不接收预测或标签。"""
    premise(candidates and seeds and len(set(candidates)) == len(candidates) and len(set(seeds)) == len(seeds)
            and set(rows) == set(candidates), "历史训练候选缺失或登记重复")
    for row in rows.values():
        premise(set(row) == set(seeds), "历史训练种子不齐")
    return max(candidates, key=lambda name: fmean(bounded(rows[name][s]) for s in seeds))


def check_evaluation(payload, seed, panel, task):
    premise(isinstance(panel, str) and panel.count("/") == 1 and panel.split("/")[1] in ("A02", "A03"),
            "本入口仅复核已有开发锚点，不接收锁定期和备用期")
    schema.identifier(panel.split("/")[0])
    premise(payload["seed"] == seed and type(payload["seed"]) is int and "unsafe_read" not in payload,
            "历史评测种子或读取权限异常")
    schema.number(payload["n"], integer=True, minimum=1)
    premise(not payload.get("ledger", {}).get("unsafe_read"), "历史回执含越权读取")
    usage = payload["usage"]
    # 旧版评测会排除另一规模下的开发用户。过滤也只能依据同一期同任务的开发标签。
    for entry in payload.get("filter_usage", []):
        scope = entry["panel"].split("/")
        premise(len(scope) == 2 and scope[1] == panel.split("/")[1] and schema.identifier(scope[0])
                and entry["split"] == "train" and entry["use"] == "finetune"
                and entry["reads"] == "labels:" + task, "历史过滤人群的时间、任务或权限不同")
    premise(all(u["split"] == "train" and u["use"] == "finetune" and u["panel"] == panel
                and u["reads"].startswith("labels:") for u in usage)
            and any(u["reads"] == "labels:" + task for u in usage), "历史评测人群、锚点或任务不符")
    return valid_hash(payload["digest"]), payload["n"]
