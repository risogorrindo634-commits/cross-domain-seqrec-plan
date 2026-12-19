"""03§4.2：只读消费独立部署端的常设授权。不得从某个工作目录推断剩余额度。"""

import json
import os
import time

from launcher import core, device_pool
from launcher.core import record_digest as sha


def binding(record):
    """固定已核实的研究范围。限额原样保留，设备模式另行绑定身份与任务类别。"""
    b = record["budget"]
    if device_pool.active(b):
        return device_pool.binding(record)
    t = record["template"]
    return dict(budget_id=b["budget_id"], expires=t["expires"],
                limits={k: b[k] for k in ("cards", "trials", "card_hours", "rounds")},
                goal=b["goal_sha256"], classes=b["classes_sha256"],
                data=sha([t["truth_sha256"], t["catalog_sha256"]]),
                scheduler=record["workers"][0]["host"])


def initial(record):
    return {k: record["budget"]["prior_"+k] for k in ("rounds", "trials", "card_hours", "queries")}


def valid(ok, why):
    if not ok:
        raise core.LaunchError("03§4.2：" + why)


def current(path, expected, record=None):
    read_state(path, expected, record)
    return True


def read_state(path, expected, record=None):
    from launcher.intake import _trusted
    try:
        raw = _trusted(path)
        item = json.loads(raw)
        valid(raw == core.canonical(item)+b"\n" and item["authorization"] == expected
              and path.name == "active" and path.parent.name == item["scope"]["budget_id"]
              and (device_pool.active(item["scope"]) or item["scope"]["expires"] > time.time()),
              "授权范围、编号或有效期不符")
        if record is not None:
            valid(item["scope"] == binding(record) and item["prior"] == initial(record), "审批与结转不符")
            if device_pool.active(item["scope"]):
                valid(item.get("workload_sha256") == record["budget"]["workload_sha256"], "实际训练与登记不符")
        # 下一条事件先落盘，再原子切换快照。中断或回退时不能依据旧的 active 启动。
        n = item["seq"]
        valid(type(n) is int and n > 0 and _trusted(path.with_name(str(n))) == raw
              and not os.path.lexists(path.with_name(str(n+1))), "授权有更新或回退")
        valid(item["action"] in ("register", "advance"), "授权已关闭")
        return item
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise core.LaunchError("03§4.2：独立授权记录缺失或损坏") from exc
