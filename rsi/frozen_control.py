"""04 §3：固定完整输入强树。复建的任务相同仍需独立核对原始产物，不能只看配方名。

本模块只读受保护服务核验后的聚合回执和文件摘要，绝不打开权重、预测或标签。
通过只表示所列文件的对应关系相同。独立验签、授权与判定由受保护服务负责。
"""

import argparse
from pathlib import Path
import sys

from rsi import followup_study, guard, notes
from rsi.policy import SEEDS
from rsi.recorded import valid_hash
from rsi.schema import Blocked, canonical, digest, fields, plain, require, save


def same_reference(parent, current):
    """核对完整的 24 次选参和入选树 6 次推理。新轮次的任务指纹和签名应单列。"""
    prior_vq = parent["schema_version"] == followup_study.VQ_SCHEMA
    minimal = parent["matrix_sha256"] is None
    target = followup_study.VQ_SCHEMA if minimal else followup_study.SCHEMA
    require((prior_vq or parent["schema_version"] == "m9-study-v1") and current["schema_version"] == target
            and parent["graph_sha256"] == digest({k: v for k, v in parent.items() if k != "graph_sha256"})
            and parent["round_id"] == current["proposal"]["prior_round"]
            and ("earlier" in current["proposal"]) == prior_vq,
            "03§5.1：冻结基准来源与后续计划不匹配")
    selected = parent["nomination"]["selection"]
    if prior_vq:
        # 04§3：不能在中间一轮悄悄换树，也不能丢弃原主问题的共享选优历史。
        ref = {k: parent["proposal"][k] for k in ("prior_packet_sha256", "prior_round", "prior_usage")}
        require(digest(current["proposal"]["earlier"]) == digest(ref), "03§4.2：最初一轮的证据或用量变化")
        selected = selected["346"]
    complete = current["nomination"] is not None
    if complete:
        require(current["nomination"]["selection"]["346"] == selected,
                "04§3：原冻结强树与本次入选配置不同，不能自动替换冻结对照")

    def controls(graph):
        items = {}
        for row in graph["jobs"]:
            if row["backend"] != "cpu" or row["arm"].startswith("slim-"):
                continue
            if row["role"] == "predict" and not complete:
                continue
            key = row["job_id"]
            require(key not in items and (row["role"] == "train" or row["arm"] == selected),
                    "04§3：冻结树的任务重复或推理来源改变")
            items[key] = {k: v for k, v in row.items() if k not in ("model", "phase", "fingerprint")}
        return items

    before, after = controls(parent), controls(current)
    require(len(before) == (30 if complete else 24) and digest(before) == digest(after),
            "04§3：原选树网格、训练投影、判定期或应评人群改变")
    return selected


def _identity(graph, packet, proof, arm):
    fields(proof, "schema_version synthetic registrable env_id registration_sha256 arm rows")
    require(proof["schema_version"] == "m9-frozen-replay-v1" and proof["registrable"] is False
            and proof["synthetic"] is (packet["scope"] == "synthetic") and proof["env_id"] == packet["env_id"]
            and proof["registration_sha256"] == packet["registration_sha256"] and proof["arm"] == arm,
            "03§1.1：产物摘要与原始运行的登记、范围或环境不同")
    jobs = {j["job_id"]: j for j in graph["jobs"] if j["arm"] == arm}
    receipts = {item["fingerprint"]: item["record_sha256"] for item in packet["jobs"]}
    require(isinstance(proof["rows"], list) and len(proof["rows"]) == len(jobs) == 3 * len(SEEDS),
            "04§3：缺少冻结树的训练或推理证明")
    actual = {}
    for row in proof["rows"]:
        key = row["job_id"]
        require(key in jobs and key not in actual, "03§1.1：证明重复或使用了非冻结树的回执")
        job = jobs[key]
        require(row["record_sha256"] == receipts[job["fingerprint"]], "03§1.1：产物与签名回执不匹配")
        extra = ""
        if job["role"] == "train":
            extra = " config_sha256 population_sha256 recipe_sha256 validation_sha256"
            require(row.get("recipe_sha256") == job["recipe_sha256"], "04§3：权重与训练配方不一致")
        fields(row, "job_id record_sha256 artifact_sha256" + extra)
        actual[key] = {k: valid_hash(v) for k, v in row.items() if k not in ("record_sha256", "job_id")}
    return actual


def check_retraining(old, now):
    """03§4.2：这里的两个清单都登记重训。复用原签名的计划须另列，不能重复报作新启动。"""
    require(old["scope"] == now["scope"] and old["registration_sha256"] != now["registration_sha256"]
            and {r["record_sha256"] for r in old["jobs"]}.isdisjoint(r["record_sha256"] for r in now["jobs"]),
            "03§4.2：后续重训的范围不同或重复引用了原登记或已计费的启动")


def verify(parent, current):
    """从两套独立回传核对冻结树。只输出摘要，不生成问题或计算判定指标。"""
    sources = []
    for files in (parent, current):
        graph, packet, packet_sha, proof, proof_sha = files
        graph = notes._document(graph)
        packet = notes._document(packet, packet_sha)
        notes.verify(graph, packet)
        sources.append((graph, packet, notes._document(proof, proof_sha)))
    (prev, old, original), (graph, now, rebuilt) = sources
    spec = graph["proposal"]
    require(parent[2] == spec["prior_packet_sha256"] and digest(old["usage"]) == digest(spec["prior_usage"]),
            "04§4：父反馈来源或计数有变")
    check_retraining(old, now)
    selected = same_reference(prev, graph)
    a, b = _identity(prev, old, original, selected), _identity(graph, now, rebuilt, selected)
    nom = graph["nomination"]
    for row in b.values():
        if "recipe_sha256" in row:
            require(all(row[k] == nom[k] for k in ("population_sha256", "validation_sha256")),
                    "04§3：原调参回传与训练人群或留出人群不符")
    require(digest(a) == digest(b), "04§3：冻结树权重、配置、训练人群或两期预测的实际摘要改变")
    return dict(schema_version="m9-frozen-audit-v1", scope=now["scope"], arm=selected,
                packet_sha256=[parent[2], current[2]], proof_sha256=[parent[4], current[4]],
                artifacts_sha256=digest(a), trains=len(SEEDS), predictions=2*len(SEEDS),
                registrable=False, promoted=False, training_authorized=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for prefix in ("parent-", ""):
        for key in ("graph", "packet", "proof"):
            parser.add_argument("--" + prefix + key, required=True, type=Path)
            if key != "graph":
                parser.add_argument("--" + prefix + key + "-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    try:
        paths = [(getattr(args, prefix + "graph"), getattr(args, prefix + "packet"),
                  getattr(args, prefix + "packet_sha256"), getattr(args, prefix + "proof"),
                  getattr(args, prefix + "proof_sha256")) for prefix in ("parent_", "")]
        dest = plain(args.verify or args.out)
        guard.disjoint(guard.SOURCE, dest)
        for group in paths:
            for src in (group[0], group[1], group[3]):
                guard.disjoint(plain(src), dest)
        result = verify(*paths)
        if args.out:
            save(dest, result)
        require(dest.is_file() and dest.stat().st_nlink == 1 and dest.read_bytes() == canonical(result) + b"\n",
                "03§5.1：冻结树的复核记录有别名或内容不一致")
        print(canonical(result).decode())
        return 0
    except (Blocked, OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        print("04§3：无法证明沿用相同的冻结树，拒绝出具一致性记录", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
