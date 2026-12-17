"""07 §4：把受保护端导出的开发汇总与实验清单逐项核对，生成可重放的六节草稿。

只接收已核验的摘要视图和独立取得的文件指纹。不接收标签、预测文件、私钥或锁定反馈。
文件摘要核对不执行签名验证。签名和登记仍在受保护端完成，任何草稿都不授予晋级资格。
"""

import argparse
from datetime import date
import hashlib
import math
from pathlib import Path
import sys

from rsi import followup_study, guard
from rsi.artifact_check import premise
from rsi.first_round import DEVELOPMENT, FAMILIES, NETWORKS
from rsi.policy import SEEDS
from rsi.recorded import bounded, valid_hash
from rsi.schema import Blocked, canonical, decode, digest, fields, identifier, number, plain, save
from rsi.space import SEARCH_SPACE


def _compare(value, protocol):
    fields(value, "mean_d_auc mean_d_ap sigma0 threshold verdict direction n_pairs expect delta")
    for key in ("mean_d_auc", "mean_d_ap"):
        bounded(value[key], signed=True)
    for key in ("sigma0", "threshold"):
        number(value[key])
    premise(value["verdict"] in ("通过", "未通过", "证据不足")
            and value["direction"] in ("更高", "更低", "持平", "证据不足")
            and number(value["n_pairs"], integer=True) == len(SEEDS)
            and value["expect"] == protocol["expect"] and value["delta"] == protocol["delta"],
            "02§6：原始判定的配对数或问题不符")


def _jobs(graph, packet):
    """先检查一一对应及来源链，再转交逐期核对，只保留汇总成本和必要的引用。"""
    receipts = packet["jobs"]
    jobs = graph["jobs"]
    expanded = graph["matrix_sha256"] is not None
    expected = {"cpu_train": 24, "cpu_predict": 6, "npu_train": 24 if expanded else 6,
                "npu_predict": 48 if expanded else 12}
    if graph["schema_version"] == followup_study.SCHEMA:
        expected = followup_study.COUNTS
    if graph["schema_version"] == followup_study.VQ_SCHEMA:
        expected = followup_study.VQ_COUNTS
    premise(graph["counts"] == expected and isinstance(receipts, list)
            and len(receipts) == len(jobs) == sum(expected.values()), "训练或推理回执数不符")
    ids = {}
    for item in receipts:
        fields(item, "fingerprint record_sha256 parent_sha256 exit_code card_hours")
        key = valid_hash(item["fingerprint"])
        premise(key not in ids and number(item["exit_code"], integer=True) == 0, "任务重复或运行失败")
        ids[key] = valid_hash(item["record_sha256"])
    premise(len(set(ids.values())) == len(ids), "启动器回执重复使用")
    actual = dict.fromkeys(expected, 0)
    by_hash = {i["fingerprint"]: i for i in jobs}
    premise(len(by_hash) == len(jobs) and set(ids) == set(by_hash), "任务指纹缺失或重复")
    seen = set()
    hours = {"train": [], "predict": []}
    for item in receipts:
        job = by_hash[item["fingerprint"]]
        role, arm, seed = job["role"], identifier(job["arm"]), number(job["seed"], integer=True)
        premise(job["backend"] in ("npu", "cpu"), "未登记的运行设备")
        stage = job.get("panel") if role == "predict" else None
        key = (arm, seed, role, stage)
        premise(key not in seen and seed in SEEDS and role in hours, "未登记的种子、角色或重复阶段")
        seen.add(key)
        actual[job["backend"] + "_" + role] += 1
        cost = number(item["card_hours"])
        premise((job["backend"] == "cpu" and cost == 0) or (job["backend"] == "npu" and cost > 0),
                "03§4.2：设备与计费不符")
        hours[role].append(cost)
        if role == "train":
            premise(job["model"] is item["parent_sha256"] is None, "训练继承了额外权重")
        else:
            premise(job["model"] in by_hash, "训练父记录缺失")
            parent = by_hash[job["model"]]
            premise(parent["role"] == "train" and parent["seed"] == seed and parent["arm"] == arm
                    and parent["backend"] == job["backend"] and item["parent_sha256"] == ids[job["model"]],
                    "预测继承链、权重或种子不符")
    premise(actual == expected, "各类设备的训练或推理数量不符")
    usage = packet["usage"]
    fields(usage, "trials predictions queries pending train_card_hours predict_card_hours "
                  "other_trials other_predictions other_queries other_train_card_hours other_predict_card_hours")
    for k, n in (("trials", expected["cpu_train"] + expected["npu_train"]),
                 ("predictions", expected["cpu_predict"] + expected["npu_predict"]),
                 ("queries", len(graph["comparisons"]))):
        premise(number(usage[k], integer=True) == n + number(usage["other_" + k], integer=True),
                "03§4.2：对照、查询或附加任务计数不同")
    for role, values in hours.items():
        name = role + "_card_hours"
        total = math.fsum([*values, number(usage["other_" + name])])
        premise(abs(total - number(usage[name])) <= 1e-9, "03§4.2：计费总量与逐项回执不同")
    premise(number(usage["pending"], integer=True) == 0 and
            usage["train_card_hours"] + usage["predict_card_hours"] <= graph["max_card_hours"] + 1e-9,
            "03§4.2：未结算或超预算")
    return by_hash, ids


def _panels(graph):
    selected = graph["nomination"]["selection"]
    premise(selected in {f"{a}_{b}" for a in FAMILIES for b in (31, 63)}, "02§7：树不在调参范围内")
    expected = {(NETWORKS[0], selected, role) for role in ("same_input", "frozen")}
    expected.add((NETWORKS[0], NETWORKS[1], "moe"))
    if graph["matrix_sha256"] is not None:
        for n in SEARCH_SPACE["n_tasks"]:
            expected.add((f"tasks{n}-experts", f"tasks{n}-shared", "moe"))
            if n != 1:
                expected.update((f"tasks{n}-{k}", f"tasks1-{k}", "supervision") for k in ("shared", "experts"))
    panels = {row["panel"] for row in graph["comparisons"]}
    premise(len(panels) == 2 and all(
        len(panels.intersection(f"yambda_5b/{a}" for a in (*DEVELOPMENT[end], f"W{end}"))) == 1
        for end in (23, 27)), "01§5：只能核对首轮两期开发锚点")
    keys = [(r["candidate"], r["reference"], r["factor"], r["panel"]) for r in graph["comparisons"]]
    premise(len(keys) == len(expected)*2 and set(keys) == {(*pair, p) for pair in expected for p in panels},
            "比较问题重复、缺期或跨范围")


def verify(graph, packet):
    """只核对回传证据的形状和来源。不合并方向，不重新计算或自行判定指标。"""
    fields(packet, "schema_version scope profile env_id protected_sha256 graph_sha256 study_sha256 "
                   "registration_sha256 written jobs usage comparisons")
    date_text = date.fromisoformat(packet["written"]).isoformat()
    premise(date_text == packet["written"] and packet["profile"] == "external"
            and packet["scope"] in ("development", "synthetic") and packet["schema_version"] == "m9-feedback-v1",
            "仅接收外网开发汇总，禁止传入锁定、入网和未声明的资料")
    for key in ("env_id", "protected_sha256", "registration_sha256"):
        valid_hash(packet[key])
    follow = graph["schema_version"] in (followup_study.SCHEMA, followup_study.VQ_SCHEMA)
    premise((follow or graph["schema_version"] == "m9-study-v1") and graph["state"] == "draft"
            and number(graph["max_card_hours"]) > 0
            and graph["training_authorized"] is graph["registrable"] is graph["promoted"] is False
            and graph["graph_sha256"] == packet["graph_sha256"] == digest(
                {k: v for k, v in graph.items() if k != "graph_sha256"})
            and graph["study_sha256"] == valid_hash(packet["study_sha256"]) and graph["nomination"] is not None,
            "实验清单与范围摘要不一致或尚未完成选参")
    premise(graph["study_sha256"] == digest([valid_hash(graph["proposal_sha256"]), graph["matrix_sha256"],
                                            graph["projection_sha256"]]), "研究范围摘要不符")
    jobs, ids = _jobs(graph, packet)
    if follow:
        followup_study.verify(graph, packet)
    else:
        _panels(graph)
    received = packet["comparisons"]
    premise(isinstance(received, list) and len(received) == len(graph["comparisons"]),
            "逐期反馈不全")
    records = {}
    for row in received:
        fields(row, "request_sha256 result_sha256 predictions judgement")
        fields(row["predictions"], "candidate reference")
        key = valid_hash(row["request_sha256"])
        premise(key not in records, "重复判定请求")
        valid_hash(row["result_sha256"])
        records[key] = row
    premise(len({r["result_sha256"] for r in received}) == len(records), "判定回执重复")
    result = []
    for comparison in graph["comparisons"]:
        protocol = comparison["protocol"]
        premise(protocol["mode"] == "strict" and protocol["expect"] == "更高" and protocol["view"] == "oot"
                and protocol["seeds"] == SEEDS and protocol["frozen_weights"] is True and protocol["check_fusion"] is False
                and protocol["n_boot"] == 1000 and protocol["bootstrap_seed"] == 0 and protocol["delta"] == 0.002,
                "判定口径不同")
        key = comparison["request_sha256"]
        premise(key in records, "反馈没有引用原始请求")
        row = records.pop(key)
        for side in ("candidate", "reference"):
            refs = comparison["predictions"][side]
            premise(all(k in ids for k in refs) and [ids[k] for k in refs] == row["predictions"][side]
                    and len(refs) == len(SEEDS)
                    and all(jobs[k]["role"] == "predict" and jobs[k]["arm"] == comparison[side]
                            and jobs[k]["panel"] == comparison["panel"] and jobs[k]["seed"] == s
                            and jobs[k]["eval_users_sha256"] == comparison["eval_users_sha256"]
                            for k, s in zip(refs, SEEDS, strict=True)), "两侧的预测权重、时期、人群或种子不同")
        _compare(row["judgement"], protocol)
        item = {k: comparison[k] for k in ("candidate", "reference", "panel", "factor")}
        result.append(dict(item, request_sha256=key, result_sha256=row["result_sha256"],
                           comparison_id=identifier(comparison["comparison_id"]), judgement=row["judgement"]))
    return result


def _writeup(study, receipt, rows, evidence):
    name = "study-" + evidence[:24]
    synthetic = receipt["scope"] == "synthetic"
    vq = study["schema_version"] == followup_study.VQ_SCHEMA
    follow = study["schema_version"] == followup_study.SCHEMA
    topic = "vq-continuation" if vq else ("followup" if follow else "first-round")
    header = dict(id=name, lines=[topic], status="draft", written=receipt["written"], revised=None,
                  questions=sorted({topic + "/" + r["comparison_id"] for r in rows}),
                  records=[receipt["registration_sha256"], study["study_sha256"]],
                  checked=digest([study["graph_sha256"], evidence, rows]))
    lines = ["```json", canonical(header).decode(), "```", "", "## 问题", "",
             "六个单网中监督与路由分别带来什么变化，十一任务专家相对两项强树的逐期结果如何？" if vq else
             "增加首周监督、曲目特征和参数平均各有什么影响？两种宽度的单网各自跟两项树对照相比如何？" if follow else
             "同一批冻结权重在两个开发窗相对两项树对照分别表现如何，专家路由是否有跨期支持？",
             "", "## 结论", "",
             "合成案例的回执与预登记设计一致，只能用于工程核验。" if synthetic else
             "开发数据的逐期反馈已核对，保留两项强树问题和最小消融，独立确认仍需另行处理。",
             "", "## 现象", "", "| 时期 | 因子 | 单网 | 对照 | ΔAUC | ΔAP | 评测器结论 |",
             "| --- | --- | --- | --- | ---: | ---: | --- |"]
    factors = {"frozen": "冻结强树", "same_input": "同输入强树", "moe": "专家路由", "supervision": "监督组合",
               "item_quality": "曲目与覆盖率", "ema": "参数平均", "seven_day": "首周分支"}
    files = {}
    for row in rows:
        values = row["judgement"]
        path = "comparisons/" + name + "/" + row["request_sha256"] + ".json"
        files[path] = canonical(row) + b"\n"
        ref = "r:" + path + "#judgement."
        line = [row["panel"].split("/")[1], factors[row["factor"]], row["candidate"], row["reference"]]
        line.extend(f"[{values[k]:+.6f}]({ref}{k})" for k in ("mean_d_auc", "mean_d_ap"))
        line.append(values["verdict"])
        lines.append("| " + " | ".join(line) + " |")
    lines.extend(["", "## 假设与验证", "",
                  "两套输入各自按训练侧留出选树，冻结对照固定使用完整输入。首周条件风险与原版的比较同时改变多项机制。"
                  if follow else
                  "按相同的三个种子分别对照两项强树。专家路由的作用用同一监督下的共享网络验证。"
                  "逐期保留原判定，不挑单个种子。"])
    if any(r["factor"] == "supervision" for r in rows):
        lines.append("附加任务的对照固定路由并保留主任务。完整组合还使用区间损失，不能单独归因为网络结构。")
    lines.extend(["", "## 还不能说的", "",
                  "合成输入不提供任何真实模型增益的证据。" if synthetic else
                  "开发判定可能参与选优。缺少独立确认时不能声称达到挑战目标。",
                  "单项方向、均值或显示时的舍入都不能代替每个时期的完整挑战判定。", "",
                  "## 下一步", "",
                  "由独立运行端复核资源与数据边界。继续研究须先登记下一项假设、对照和停止条件，"
                  "不能追加种子或复用一次性确认。", ""])
    files["notes/" + name + ".md"] = "\n".join(lines).encode()
    view = dict(id=name, status="draft", scope=receipt["scope"], training_authorized=False,
                registrable=False, promoted=False, graph_sha256=study["graph_sha256"], evidence_sha256=evidence,
                comparisons=len(rows), usage=receipt["usage"], checked=header["checked"])
    if follow or vq:
        # 03§4.2：接续六臂时再向前核对首次查询。可见的两轮或三轮仍不能替代跨分支、人工查询或谱系总账。
        plan = study["proposal"]
        view["parent"] = {k: plan[k] for k in ("prior_packet_sha256", "prior_round", "prior_usage")}
        view["observed_queries"] = plan["prior_usage"]["queries"] + receipt["usage"]["queries"]
        if "earlier" in plan:
            view["earlier"] = plan["earlier"]
            view["observed_queries"] += plan["earlier"]["prior_usage"]["queries"]
        view["history_check"] = "review_required" if view["observed_queries"] > 50 else "check_all_branches"
    files["views/" + name + ".json"] = canonical(view) + b"\n"
    return files, view


def _document(path, expected=None):
    path = plain(path)
    premise(path.is_file() and path.stat().st_nlink == 1, "03§1：输入须为独立的回传文件")
    body = path.read_bytes()
    if expected is not None:
        premise(hashlib.sha256(body).hexdigest() == valid_hash(expected), "回传文件与独立摘要不同")
    value = decode(body)
    premise(isinstance(value, dict), "03§5：回传文件顶层须为对象")
    return value


def stamp(graph, packet, packet_sha256, ledger, *, check_only=False):
    ledger = plain(ledger)
    for path in (graph, packet, guard.SOURCE):
        guard.disjoint(plain(path), ledger)
    study, receipt = _document(graph), _document(packet, packet_sha256)
    rows = verify(study, receipt)
    files, summary = _writeup(study, receipt, rows, packet_sha256)
    # 07§4.4：先核对已有字节。恢复时只补同一快照缺失的投影，摘要最后发布。
    folder = plain(ledger / "comparisons" / summary["id"])
    if folder.exists():
        premise(folder.is_dir() and all(p.relative_to(ledger).as_posix() in files for p in folder.iterdir()),
                "比较目录混入未登记的文件")
    for rel, body in files.items():
        path = plain(ledger / rel)
        if check_only or path.exists():
            premise(path.is_file() and path.stat().st_nlink == 1 and path.read_bytes() == body,
                    "07§4.4：原始判定、引用或草稿发生改变")
    if not check_only:
        for rel, body in files.items():
            save(ledger / rel, body)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "packet", "ledger-root"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--packet-sha256", required=True, help="由保护端独立提供的已核验汇总文件摘要")
    p.add_argument("--verify", action="store_true", help="只核对已落盘的整份草稿及其证据")
    args = p.parse_args(argv)
    try:
        value = stamp(args.graph, args.packet, args.packet_sha256, args.ledger_root, check_only=args.verify)
        print(canonical(value).decode())
        return 0
    except (Blocked, OSError, RuntimeError, AttributeError, KeyError, IndexError, TypeError, ValueError):
        print("03§4.2、07§4.4：反馈缺失、来源或逐项账目不符，拒绝生成或核验草稿", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
