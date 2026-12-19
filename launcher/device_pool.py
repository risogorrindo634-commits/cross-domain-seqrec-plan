"""00§4、§5.3、03§4.2：已接入设备自动发现，累计不限，逐批绑定实际工作，逐次核销。

由负责人指派的开发会话在独立分支起草。设备由已接入的主机自行发现，历史消耗由服务结转。
旧版缺字段、空值或超大数字都不是设备授权。签发前的检查不能导入宿主计划。
"""

import hashlib
import json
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
    """跨批固定研究和隔离边界。物理卡随本批部署发现结果变动，受本批完整签名约束。"""
    b, t, workers = record["budget"], record["template"], record["workers"]
    _check(set(b) == {"policy", "budget_id", "cards", "family_sha256", "goal_sha256",
                      "classes_sha256", "closing_sha256", "commit", "spec_sha256", "workload_sha256",
                      *("prior_"+k for k in COUNTERS)}
           and active(b) and record["schema_version"] == "m9-campaign-v2"
           and t.get("training_only") == "pwm-yambda-v1" and t.get("truth_sha256") == {}
           and t["expires"] is None, "仅允许已登记的五窗训练设备范围，不得混用限额或真值")
    roster = devices(workers)
    _check(type(b["cards"]) is int and b["cards"] == len(roster)
           and type(b["budget_id"]) is str and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,79}", b["budget_id"])
           and all(_counter(k, b["prior_"+k]) for k in COUNTERS)
           and all(_hash(b[k + "_sha256"]) for k in ("family", "goal", "classes", "closing", "workload"))
           and _hash(b["spec_sha256"]) and type(b["commit"]) is str and re.fullmatch("[0-9a-f]{40}", b["commit"])
           and _hash(t["catalog_sha256"]) and _hash(t["protected_sha256"])
           and type(t["env_id"]) is str and t["env_id"]
           and type(t["memory_bytes"]) is int and t["memory_bytes"] > 0
           and type(t["site"]["seconds"]) is int and 0 < t["site"]["seconds"] <= 7200,
           "设备清单、历史用量、批次摘要或单次时限不符")
    _check(all(w["acceptance_sha256"] == station_hash(t, w) for w in workers), "设备和验收身份不符")
    return dict(policy=POLICY, budget_id=b["budget_id"], scheduler=workers[0]["host"],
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
               "自动调度只接受已登记输入与训练方法的状态模型")
    return core.record_digest(dict(task=fixed, controls=controls, category="supervised-pwm"))


def workload(plan):
    """03§4.2：同样的训练不会因提交、卡位、次序、名称、解读或版本号改变而获得新身份。"""
    import ast
    from panel_io import integrity

    # 只比较可执行的模型和训练入口。忽略注释、文档与排版，保留同配方下真正的模型实现变化。
    root = integrity.repo_root()
    code = {}
    for path in [root/"train.py", *sorted((root/"model").rglob("*.py"))]:
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(node, clean=False) is not None:
                    node.body.pop(0)
        code[path.relative_to(root).as_posix()] = hashlib.sha256(ast.dump(tree).encode()).hexdigest()
    configs = [core.record_digest({k: v for k, v in r.items() if k != "name"}) for r in plan["pair"].values()]
    _check(len(set(configs)) == len(configs), "同批存在仅名称不同的重复配方")
    return core.record_digest([code, sorted(configs), sorted(plan["goal"]["seeds"])])


def job_hours(plan, seconds):
    """既有任务图格式保留本批最坏预留值，只用于核验计划，不是累计上限。"""
    _check(type(seconds) is int and 0 < seconds <= 7200, "周模型单次用时越界")
    return len(plan["pair"]) * len(plan["goal"]["seeds"]) * (seconds+1) / 3600


def discover():
    """03§4.2：只报告部署服务所在主机的实际卡号。空闲和独占在每次领单前复查。"""
    import os
    import subprocess

    result = subprocess.run(["npu-smi", "info", "-l"], check=True, capture_output=True,
                            timeout=10, text=True)
    total = re.findall(r"(?m)^\s*Total Count\s*:\s*(\d+)\s*$", result.stdout)
    slots = [int(s) for s in re.findall(r"(?m)^\s*NPU ID\s*:\s*(\d+)\s*$", result.stdout)]
    _check(len(total) == 1 and int(total[0]) == len(slots) == len(set(slots)) > 0,
           "未完整识别本机卡位")
    return dict(host=os.uname().nodename, slots=sorted(slots))


def workers(nodes, evidence):
    """调度主机排首位，其余节点按卡号交错。进程不探测网络，也不持有远程登录信息。"""
    _check(nodes and len({node["host"] for node in nodes}) == len(nodes)
           and all(set(node) == {"host", "slots"} and type(node["slots"]) is list and node["slots"]
                   and all(type(i) is int and i >= 0 for i in node["slots"]) for node in nodes)
           and evidence.is_absolute(), "主机发现结果或验收目录不符")
    pairs = [(nodes[0]["host"], "cpu")]
    pairs += [(host, i) for i, host in sorted((i, n["host"]) for n in nodes for i in n["slots"])]
    roster = [dict(host=h, slot=i, acceptance=str(evidence/f"{h}-{i}.station.json"),
                   lease=None if i == "cpu" else str(evidence/f"{h}-{i}.lease.json")) for h, i in pairs]
    devices(roster)
    return roster


def release_pin(commit, release, catalog, plan, seconds):
    """00§5.3：发布服务由合入提交、安装预检、固定窗口和已安装的计划自动计算，无人工确认字段。"""
    rows = catalog["views"]
    _check(len(rows) in (5, 7) and [r["feature_end"] for r in rows[:5]] == [11, 13, 15, 17, 19]
           and all(r["role"] == "train" and r["eval_users_sha256"] is None for r in rows[:5])
           and release["test_only"] is False, "需要正式安装与五个训练窗")
    installed(commit, release)
    selected = dict(catalog, views=rows[:5])
    return dict(commit=commit, env_id=release["env_id"], protected_sha256=release["protected_sha256"],
                catalog_sha256=hashlib.sha256(core.canonical(selected)+b"\n").hexdigest(),
                family_sha256=plan_family(plan), workload_sha256=workload(plan), goal_sha256=core.record_digest(plan["goal"]),
                classes_sha256=core.record_digest(plan["classes"]), max_card_hours=job_hours(plan, seconds))


def installed(commit, template):
    """00§5.3：提交来自部署端的主干交付。准备、签发及每个执行节点各自核对全长版本。"""
    from panel_io import integrity

    root = integrity.repo_root()
    marker = json.loads((root / ".installed.json").read_bytes())
    _check(type(commit) is str and re.fullmatch(r"[0-9a-f]{40}", commit)
           and marker["commit"] == commit and marker["kind"] == "code" and marker["profile"] == "release"
           and marker["release_profile"] == "external" and marker["version"] == template["version"]
           and marker["env_id"] == template["env_id"]
           and not template["protected_version"].startswith("acceptance-"),
           "需要与主干交付相同的正式外网安装")


def station(template, worker):
    """03§3：签发端也须能复算验收身份，不能为此加载计划模块。"""
    return dict(host=worker["host"], exclusive_slot=worker["slot"], env_id=template["env_id"],
                protected_sha256=template["protected_sha256"], isolation=True, canaries=True,
                reproducibility=True, site_sha256=core.record_digest(template["site"]),
                memory_bytes=template["memory_bytes"])


def station_hash(template, worker):
    return hashlib.sha256(core.canonical(station(template, worker)) + b"\n").hexdigest()


def verify_delivery(spec, draft, directory, frozen):
    """00§5.3：两端只认同一份系统配置。签发不加载计划、数据或准备端提供的路径。"""
    from panel_io import integrity

    _check(set(spec) == set("schema_version source anchors paths planner_sha256 key_sha256 workers "
                            "template series_id closing release".split()) and spec["schema_version"] == INTAKE,
           "设备训练需要部署端只读配置")
    binding(draft)
    pin, t = spec["release"], draft["template"]
    _check(set(pin) == {"commit", "catalog_sha256", "family_sha256", "env_id", "protected_sha256",
                        "goal_sha256", "classes_sha256", "workload_sha256", "max_card_hours"}
           and set(spec["template"]) == {"round_id", "site", "memory_bytes", "training_only"}
           and len(spec["anchors"]) == len(set(spec["anchors"])) == 5
           and spec["paths"]["code"] == str(integrity.repo_root()), "发布或五窗配置不完整")
    installed(pin["commit"], t)
    # 真实标签只作权限反例，签发端不打开任何一份业务文件。
    root = directory / "snapshot"
    paths = dict(spec["paths"], views=str(root/"views"), catalog=str(root/"catalog.json"),
                 evidence=str(root/"evidence.json"), **{k: spec["source"][k] for k in ("truth", "vault")})
    template = dict(spec["template"], expires=None, truth_sha256={}, study_sha256=frozen["study_sha256"],
                    protected_version=frozen["protected_version"], version=frozen["version"],
                    **{k: pin[k] for k in ("env_id", "protected_sha256", "catalog_sha256", "max_card_hours")})
    expected_freeze = dict(anchors=spec["anchors"], **{k: template[k] for k in (
        "env_id", "protected_sha256", "protected_version", "version", "truth_sha256", "study_sha256")})
    _check(_hash(template["study_sha256"]) and core.canonical(frozen) == core.canonical(expected_freeze),
           "冻结材料和指定的数据或安装不符")
    workers = [dict(w, acceptance_sha256=station_hash(template, w)) for w in spec["workers"]]
    budget = accounting(spec["series_id"], spec["closing"], spec["workers"])
    budget.update(spec_sha256=core.record_digest(spec), **{k: pin[k] for k in (
        "commit", "family_sha256", "goal_sha256", "classes_sha256", "workload_sha256")})
    expected = dict(schema_version="m9-campaign-v2", paths=paths, workers=workers, template=template,
                    key_sha256=spec["key_sha256"], planner_sha256=spec["planner_sha256"], budget=budget)
    _check(core.canonical(draft) == core.canonical(expected), "部署配置、清账或训练范围与冻结结果不符")


def assemble(site, nodes):
    """00§5.3：由无密钥的部署进程把现场事实整理为两端共用的只读配置。"""
    from pathlib import Path

    from launcher import service

    _check(set(site) == set("commit source paths planner_sha256 key_sha256 template series_id "
                            "closing evidence".split()) and not service.visible_truth(site["source"]),
           "服务配置不完整或可访问评测数据")
    roster = workers(nodes, Path(site["evidence"]))
    service.load_planner(site)
    from launcher import pwm_training
    from rsi import handoff
    from rsi.schema import read

    code = Path(site["paths"]["code"])
    release = handoff._external(code, Path(site["paths"]["trust"]))
    plan = pwm_training.proposal(code)
    catalog = read(Path(site["source"]["export"])/"catalog.json")
    pin = release_pin(site["commit"], release, catalog, plan, site["template"]["site"]["seconds"])
    return dict(schema_version=INTAKE, workers=roster, release=pin,
                anchors=[r["anchor"] for r in catalog["views"][:5]],
                **{k: v for k, v in site.items() if k not in ("commit", "evidence")})


def main():
    """服务内部调用。各机报告本机设备，部署端合入站点运行信息，均不读签名密钥。"""
    import argparse
    from pathlib import Path

    from launcher import intake, service

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--nodes", nargs="+", type=Path)
    args = parser.parse_args()
    if bool(args.site) != bool(args.nodes):
        parser.error("03§4.2：部署端需要站点和实际探测结果")
    service.start_isolated(0)
    if args.site:
        result = assemble(json.loads(intake._trusted(args.site)), [json.loads(intake._trusted(p)) for p in args.nodes])
    else:
        result = discover()
    print(core.canonical(result).decode())
    return 0
