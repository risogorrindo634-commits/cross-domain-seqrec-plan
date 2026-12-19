"""M9 §3、03 §4.2：从独立服务投递的只读材料推进一轮，重放不发第二个请求。

这是编排端的文件接口。可单步调用或原地等待同一轮的两个响应。只有受保护服务能验签、登记和执行。
请求是可核对的草案，不能充当批准。服务须跨调用、目录及故障重启按原轮次与请求去重。
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from rsi import challenge, first_round, followup, followup_inputs, followup_study, frozen_control, guard, notes, study
from rsi.dag_ledger import CODES
from rsi.recorded import valid_hash
from rsi.schema import TARGET_CONTRACT_SET, Blocked, canonical, digest, fields, file_hash, identifier, number, plain, require, save


def _policy(ok, why):
    require(ok, "00§4–5、03§4.2：" + why, "POLICY_BLOCKED")


def _external(code, trust):
    """先由既有预检核验两包、可信副本、摘要、解释器和运行环境。"""
    report, version, env = guard.preflight(code, formal=True, trust=trust)
    _policy(report["status"] == "verified" and report["contract"]["version"] == TARGET_CONTRACT_SET
            and report["env"]["profile"] == "external" and report["env"]["env_id"] == env,
            f"仅接收 {TARGET_CONTRACT_SET} 外网版")
    _, lock, protected = guard._attachments()
    package = report["protected"]["version"]
    # 测试维护副本也可以通过完整性检查。测试代签永远不能被调用方用来申请真实研究。
    test = (package.startswith("acceptance-")
            or any(line.strip() == "# scope: acceptance-only" for line in (code / lock).read_text().splitlines()))
    return dict(version=version, env_id=valid_hash(env), protected_sha256=file_hash(code / protected),
                protected_version=package, test_only=test)


def _immutable(path: Path) -> None:
    """接收端不能靠自己写文件再 chmod 模拟独立投递。部署者还须保护挂载点和父目录。"""
    _policy(plain(path).stat().st_uid != os.geteuid() and not os.access(path, os.W_OK),
            "来件目录和凭据须由独立账号只读投递")


def _input(inbox: Path, name: str):
    path = plain(inbox / name)
    _immutable(path)
    return first_round._document(path)


def _check_allocation(permit, release, prior=None):
    extra = " parent_packet_sha256 catalog_sha256" if prior else ""
    fields(permit, "schema_version scope round_id authorization_sha256 study_sha256 version env_id "
                   "protected_version protected_sha256 max_card_hours include_vq" + extra)
    expected = "m9-followup-allocation-v1" if prior else "m9-allocation-v1"
    _policy(permit["schema_version"] == expected and permit["scope"] in ("synthetic", "development")
            and (not release["test_only"] or permit["scope"] == "synthetic"), "范围或测试档不符")
    if prior:
        _policy(permit["include_vq"] is True and permit["parent_packet_sha256"] == valid_hash(prior["packet_sha256"])
                and permit["catalog_sha256"] == valid_hash(prior["catalog_sha256"]), "原反馈或新准备清单不符")
    _policy(all(permit[k] == release[k] for k in ("version", "env_id", "protected_version", "protected_sha256")),
            "发布版本或环境与预算所指对象不一致")
    identifier(permit["round_id"])
    valid_hash(permit["authorization_sha256"])
    valid_hash(permit["study_sha256"])
    _policy(number(permit["max_card_hours"]) > 0 and type(permit["include_vq"]) is bool,
            "缺整轮预算或研究范围")


def _request(stage: str, permit: dict, graph: dict, parent: str | None):
    _policy(graph["round_id"] == permit["round_id"] and graph["study_sha256"] == permit["study_sha256"]
            and graph["max_card_hours"] == permit["max_card_hours"]
            and (graph["matrix_sha256"] is not None) == permit["include_vq"],
            "不得更换轮次、卡时、视图、模型或消融范围")
    body = dict(schema_version="m9-intent-v1", stage=stage, allocation_sha256=digest(permit),
                parent_response_sha256=parent, graph=graph, training_authorized=False, registrable=False)
    return dict(body, request_sha256=digest(body))


def _publish(path, value):
    if plain(path).exists():
        _policy(path.is_file() and path.stat().st_nlink == 1, "请求或已验材料含文件别名")
    save(path, value)


def _response(inbox, work, stage, request):
    """回执先核对请求再读取。失败保留原状，禁止借“恢复”另发一次。"""
    sent = plain(work / (stage + ".json"))
    received = plain(work / (stage + "-response.json"))
    answer = plain(inbox / (stage + "-response.json"))
    if not sent.exists():
        _policy(not answer.exists() and not received.exists(), "未提交请求却已出现响应")
    _publish(sent, request)
    if not answer.exists():
        _policy(not received.exists(), "已接收的响应从只读投递中消失")
        return None
    doc = _input(inbox, answer.name)
    # 04§1：挑战报告和逐期判定同次原子投递。调参阶段不得提前获取判定，失败也不能夹带反馈。
    extended = isinstance(doc, dict) and doc.get("schema_version") == "m9-response-v2"
    fields(doc, "schema_version request_sha256 code payload_sha256 payload"
                + (" challenge_sha256 challenge" if extended else ""))
    _policy(not extended or stage == "study" and doc["code"] == "DONE", "只有整轮成功响应可以附挑战报告")
    _policy((extended or doc["schema_version"] == "m9-response-v1") and doc["request_sha256"] == request["request_sha256"]
            and doc["code"] in CODES
            and doc["payload_sha256"] == hashlib.sha256(canonical(doc["payload"]) + b"\n").hexdigest(),
            "响应缺少对应请求或负载摘要错误")
    if doc["code"] != "DONE":
        _policy(doc["payload"] is None, "失败响应只能返回状态")
        _publish(received, doc)
        raise Blocked("03§4.2：独立服务未完成本阶段，禁止重发", doc["code"])
    _policy(isinstance(doc["payload"], dict), "缺少独立回传")
    # 已接收的文件必须保持一致。成功响应经下面的业务检查后才归档。
    if received.exists():
        _publish(received, doc)
    return doc


def _bind_records(tune, trials, packet):
    # 复用的是训练侧已经选定的具体运行，不能以同名配方新训练一份替换调参证据。
    hashes = {r["fingerprint"]: r["record_sha256"] for r in packet["jobs"]}
    inputs = {(j["arm"], j["seed"]): hashes[j["fingerprint"]] for j in tune["jobs"]}
    _policy(inputs == {(t["arm"], t["seed"]): t["record_sha256"] for t in trials["trials"]},
            "树调参与整轮回传的训练记录不相同")


def advance(*, code: Path, trust: Path, inbox: Path, work: Path, evidence: Path, catalog: Path,
            views: Path, ledger: Path, next_out: Path | None = None, prior: dict | None = None) -> dict:
    """检查服务给出的额度快照与范围。缺响应时返回在等的那一项，不阻塞、不自行执行。"""
    code, trust, inbox, work, evidence, catalog, views, ledger = map(
        plain, (code, trust, inbox, work, evidence, catalog, views, ledger))
    for path in (code, trust, inbox, guard.SOURCE, evidence, catalog, views):
        guard.disjoint(plain(path), work, ledger)
    guard.disjoint(code, trust, inbox, views)
    if prior is not None:
        fields(prior, "graph packet packet_sha256 ledger catalog_sha256")
        _policy(all(v is not None for v in prior.values()), "原凭据须齐全")
        for key in ("graph", "packet", "ledger"):
            guard.disjoint(plain(prior[key]), work, ledger)
            if next_out is not None:
                guard.disjoint(plain(prior[key]), plain(next_out))
    if next_out is not None:
        for path in (code, trust, inbox, work, ledger, guard.SOURCE, evidence, catalog, views):
            guard.disjoint(plain(path), plain(next_out))
    release = _external(code, trust)
    _policy(inbox.is_dir(), "独立投递位置必须为目录")
    _immutable(inbox)
    _immutable(inbox.parent)
    permit = _input(inbox, "allocation.json")
    _check_allocation(permit, release, prior)
    settings = dict(code=code, views=views, round_id=permit["round_id"], max_card_hours=permit["max_card_hours"])
    if prior is None:
        settings.update(evidence=first_round._document(evidence), catalog=first_round._document(catalog),
                        include_vq=permit["include_vq"])
        tune = study.build(**settings)
    else:
        tune = followup_inputs.prepare(**settings, **prior, evidence=evidence, catalog=catalog)
        _policy(tune["proposal"]["scope"] == permit["scope"], "新授权与原回传所处范围不一致")
        _policy(next_out is None or tune["schema_version"] == followup_study.VQ_SCHEMA,
                "仅六臂的完整回传可以接续到九臂草案")
    request = _request("tune", permit, tune, None)
    summary = dict(scope=permit["scope"], round_id=permit["round_id"], study_sha256=tune["study_sha256"],
                   registrable=False, promoted=False, training_authorized=False)
    _policy(not (plain(inbox / "study-response.json").exists() or plain(work / "study.json").exists())
            or plain(inbox / "tune-response.json").is_file(), "训练选参响应缺失或阶段顺序错误")
    _publish(work / "allocation.json", permit)
    trained = _response(inbox, work, "tune", request)
    if trained is None:
        return dict(summary, state="awaiting_tune", request_sha256=request["request_sha256"])
    graph = (study.build(**settings, reports=trained["payload"]) if prior is None
             else followup_study.complete(tune, trained["payload"]))
    _policy(graph["jobs"][:len(tune["jobs"])] == tune["jobs"] and graph["nomination"] is not None,
            "第二阶段没有原样引用训练侧选树清单")
    if prior is not None:
        # 04§3：原树为冻结角色。训练留出重跑若改选其他配置，不得沿用原挑战问题。
        parent = notes._document(prior["graph"])
        previous = notes._document(prior["packet"], prior["packet_sha256"])
        _policy(parent["graph_sha256"] == previous["graph_sha256"],
                "父轮清单在交接中变化")
        frozen_control.same_reference(parent, graph)
    _publish(work / "tune-response.json", trained)
    request = _request("study", permit, graph, digest(trained))
    reported = _response(inbox, work, "study", request)
    if reported is None:
        return dict(summary, state="awaiting_study", request_sha256=request["request_sha256"])
    packet = reported["payload"]
    _policy(all(packet[k] == permit[k] for k in ("scope", "env_id", "protected_sha256")),
            "反馈来自其他环境、版本或研究范围")
    rows = notes.verify(graph, packet)
    _bind_records(tune, trained["payload"], packet)
    if prior is not None:
        frozen_control.check_retraining(previous, packet)
    path = plain(work / "challenge.json")
    if "challenge" in reported:
        summary["challenge"] = challenge.check(reported["challenge"], reported["challenge_sha256"], packet, rows)
    else:
        _policy(not path.exists(), "旧版响应不得遗留其他版本的挑战报告")
        summary["challenge"] = dict(status="not_reported")
    _publish(work / "study-response.json", reported)
    if "challenge" in reported:
        _publish(path, reported["challenge"])
    _publish(work / "graph.json", graph)
    _publish(work / "packet.json", packet)
    # 只认独立核验端在响应中给出的文件摘要，包含落盘换行。
    key = reported["payload_sha256"]
    result = notes.stamp(work / "graph.json", work / "packet.json", key, ledger)
    check = notes.stamp(work / "graph.json", work / "packet.json", key, ledger, check_only=True)
    _policy(check == result and result["status"] == "draft", "证据复核失败")
    if next_out is not None:
        # 新计划仅为假设草案。工作目录和授权投递目录都不能充当下一轮输出。
        summary["followup"] = followup.prepare(code, work / "graph.json", work / "packet.json", key, ledger, next_out)
    return dict(summary, state="draft_checked", graph_sha256=graph["graph_sha256"],
                packet_sha256=key, draft_id=result["id"], usage=result["usage"])


def follow_inbox(*, wait_seconds=0, **paths):
    """03 §4.2：已有批准的两次接续共用一个期限，只等响应，不补发丢失的请求。"""
    deadline = time.monotonic() + number(wait_seconds, integer=True)
    value = advance(**paths)
    if not wait_seconds:
        return value
    inbox, work = paths["inbox"], paths["work"]
    for stage in ("tune", "study"):
        if value["state"] != "awaiting_" + stage:
            continue
        # 等待期间只看约定的文件是否已投递。避免每隔几秒再次核验整份安装包和面板。
        reply = inbox / (stage + "-response.json")
        while not plain(reply).exists():
            if stage == "tune":
                _policy(not plain(inbox / "study-response.json").exists(), "选树前收到了整轮结果")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return dict(value, timed_out=True)
            time.sleep(min(remaining, 2.0))
        # 不能把程序等待期间的目录丢失当成首次启动。阶段切换时重走全部预检和幂等校验。
        prior = ["allocation.json", "tune.json"]
        if stage == "study":
            prior.extend(["tune-response.json", "study.json"])
        _policy(all(plain(work / name).is_file() for name in prior), "本轮的请求或已接收材料丢失")
        value = advance(**paths)
        _policy(value["state"] == "draft_checked" or stage == "tune" and value["state"] == "awaiting_study",
                "已投递的响应在核验中消失或状态倒退")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("code-root", "trust-root", "inbox", "work-root", "evidence", "catalog", "views", "ledger-root"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--next-out", type=Path, help="整轮复核后自动输出后续假设，不执行或继承额度")
    p.add_argument("--wait-seconds", type=int, default=0, help="同一轮等待两次只读投递的总秒数，默认不等待")
    for name in ("parent-graph", "parent-packet", "parent-ledger"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--parent-packet-sha256")
    p.add_argument("--catalog-sha256")
    a = p.parse_args(argv)
    try:
        prior = dict(graph=a.parent_graph, packet=a.parent_packet, ledger=a.parent_ledger,
                     packet_sha256=a.parent_packet_sha256, catalog_sha256=a.catalog_sha256)
        if all(v is None for v in prior.values()):
            prior = None
        value = follow_inbox(code=a.code_root, trust=a.trust_root, inbox=a.inbox, work=a.work_root,
                             evidence=a.evidence, catalog=a.catalog, views=a.views, ledger=a.ledger_root,
                             next_out=a.next_out, prior=prior, wait_seconds=a.wait_seconds)
    except (KeyError, IndexError, TypeError, ValueError, OSError, AttributeError, RuntimeError,
            subprocess.SubprocessError) as exc:
        code = exc.code if isinstance(exc, Blocked) else "PREMISE_FAILED"
        print(canonical(dict(state="blocked", code=code, training_authorized=False, registrable=False)).decode())
        return 2
    print(canonical(value).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
