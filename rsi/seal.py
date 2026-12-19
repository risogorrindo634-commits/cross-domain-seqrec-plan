"""07§3.1、03§5.1：在开发账本之外不写登记记录。只封存可核对的合成汇总。

每个计划对应一个回传目录。重放同一目录只能对账，不能覆盖旧字节或再次评测。
原始签名、密钥、逐用户预测、评测标签、诊断路径和未复核的分析均不随目录流转。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

from rsi import artifact_check as audit, judge, plan
from rsi.dag_ledger import totals
from rsi.schema import canonical, file_hash, identifier, plain, read, require


def _bytes(obj):
    return canonical(obj) + b"\n"


def _hash(body):
    return hashlib.sha256(body).hexdigest()


def _check(root, expected):
    """文件名也属于证据。检查长度和链接后逐字节核对由宿主重新导出的内容。"""
    audit.premise(plain(root).is_dir() and {p.name for p in root.iterdir()} == expected.keys(),
                  "07§3.4：回传目录为空、有多余文件或证据缺失")
    for name, raw in expected.items():
        path = plain(root / name)
        audit.premise(path.is_file() and path.stat().st_nlink == 1 and path.stat().st_size == len(raw)
                      and path.read_bytes() == raw, "07§3.4：回传文件变化或含有链接")


def _publish(root, *, mode, plan_hash, question, run, evidence, signatures, costs, create):
    """由调用方在独占的空跑目录或账本写锁内调用，只有完整目录能出现在最终路径。"""
    root = plain(root)
    audit.premise(mode in ("development", "fixture") and len(evidence) == 2
                  and [item["panel"] for item in evidence] == ["synth/A01", "synth/A02"],
                  "合成回传只允许既定的两个开发窗")
    audit.premise((mode == "fixture" and not signatures and costs["launched_trials"] == costs["queries"] == 0)
                  or (mode == "development" and len(signatures) == len(evidence) * costs["launched_trials"]
                      and costs["launched_trials"] > 0),
                  "演练来源或计次与回传类型不符")
    files = {f"comparison-{i}.json": _bytes(row) for i, row in enumerate(evidence, 1)}
    manifest = {
        "schema_version": "rsi-return-v1", "mode": mode, "scope": "synthetic",
        "registrable": False, "promoted": False, "training_authorized": False,
        "plan_sha256": plan_hash, "question_id": identifier(question), "run_id": identifier(run),
        "signature_refs": signatures, "costs": costs,
        "missing": [{"field": "official_registration", "reason": "仅供合成验收"}],
        "files": {k: {"size": len(raw), "sha256": _hash(raw)} for k, raw in files.items()},
    }
    files["manifest.json"] = _bytes(manifest)
    if not root.exists():
        require(create, "07§3.4：指定的回传目录缺失", "PREMISE_FAILED")
        root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            staging = Path(tmp) / "staging"
            staging.mkdir(mode=0o700)
            for name, raw in files.items():
                path = staging / name
                with path.open("xb") as stream:
                    stream.write(raw)
                path.chmod(0o400)
            _check(staging, files)
            staging.rename(root)
    _check(root, files)
    return {"mode": mode, "manifest_sha256": _hash(files["manifest.json"]), "registrable": False}


def publish_fixture(root, plan_hash, question, evidence, costs):
    """空跑没有启动器签名或正式评测查询，不能走已训练候选的封存路径。"""
    audit.premise(all(e["candidate_evaluated"] is False for e in evidence), "空跑不能绑定候选成绩")
    return _publish(root, mode="fixture", plan_hash=plan_hash, question=question["question_id"],
                    run="fixture-" + plan_hash[:24], evidence=evidence, signatures=[], costs=costs, create=True)


def _packet(runtime, journal, rows, frozen, receipt, *, create):
    """只从冻结计划、签名引用和已核过的评测器输出中重建，不使用看板或草稿反推数字。"""
    policy = journal.policy
    plan.verify(runtime, policy, frozen, rows=rows)
    card = identifier(frozen["card_id"])
    local = [r for r in rows if r.get("card_id") == card]
    costs = totals(local)
    audit.premise(receipt["code"] == "DONE" and receipt["registrable"] is False and not receipt["promoted"]
                  and receipt["run_id"] == frozen["run_id"] and receipt["question_id"] == frozen["question_id"]
                  and all(receipt[k] == v for k, v in costs.items()) and costs["queries"] == 2
                  and not costs["reserved_trials"], "回传不能引用未完成或未核对的试验")
    settled = {(r["arm"], r["seed"]): r for r in local if r["event"] == "settled"}
    audit.premise(len(settled) == 2 * len(policy["seeds"]) and all(
        r["code"] == "DONE" and r["launched"] and not r["uncertain"] for r in settled.values()),
        "缺少训练记录或仍有不确定的扣费")
    refs, evidence = [], []
    for view in frozen["evaluation"]:
        panel = view["panel"]
        anchor = identifier(panel.split("/")[1])
        runs = judge.inputs(runtime, policy, frozen, view, settled)
        for side, group in runs.items():
            for seed, run in zip(policy["seeds"], group, strict=True):
                record = settled[side, seed]
                refs.append(dict(arm=side, seed=seed, panel=panel, training_run=identifier(record["run_id"]),
                                 training_log=record["access_sha256"], prediction_run=identifier(run),
                                 prediction_log=record["predictions"][anchor]["record_sha256"]))
        matches = [r for r in local if r["event"] == "comparison" and r["panel"] == panel]
        audit.premise(len(matches) == 1, "评测期缺失或重复")
        record = matches[0]
        path = plain(runtime.ledger / "comparisons" / card / anchor / "comparison.json")
        audit.premise(record["signed"] and not record["registrable"] and not record["formal"]
                      and record["question_sha256"] == frozen["question_sha256"]
                      and file_hash(path) == record["comparison_sha256"], "评测来源或判定文件发生变化")
        result = audit.comparison(read(path), policy, frozen, view, runs)
        audit.premise(result == record["judgement"], "评测汇总与原判定不符")
        evidence.append(dict(panel=panel, question_sha256=frozen["question_sha256"],
                             comparison_sha256=record["comparison_sha256"], judgement=result))
    audit.premise([e["judgement"]["verdict"] for e in evidence] == receipt["feedback"], "反馈与判定不符")
    return _publish(runtime.ledger / "returns" / card, mode="development", plan_hash=frozen["plan_sha256"],
                    question=frozen["question_id"], run=frozen["run_id"], evidence=evidence, signatures=refs,
                    costs=costs, create=create)


def seal(runtime, journal, *, create=False, card=None):
    """核对本轮已完成计划。失败或未启动的尝试只留在账本中，不签发成功目录。"""
    with journal.locked() as rows:
        current = [r for r in rows if r["round_id"] == journal.policy["round_id"]]
        plans = {r["card_id"]: r for r in current if r["event"] == "plan"}
        receipts = [r for r in current if r["event"] == "receipt" and r["code"] == "DONE"
                    and (card is None or r["card_id"] == card)]
        audit.premise(receipts, "没有本轮已完成的计划")
        return {r["card_id"]: _packet(runtime, journal, rows, plans[r["card_id"]], r, create=create)
                for r in receipts}
