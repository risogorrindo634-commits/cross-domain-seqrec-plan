"""04§1、03§5.1：核对独立评测器提供的双树挑战摘要，只展示已有开发证据。

常规“更高”和严格的挑战目标分开。宿主只查来源、字段与原回传的一致性。
不从均值、置信区间或舍入后的显示值推导判定，不接收锁定期结果。
"""

import hashlib

from rsi.artifact_check import premise
from rsi.policy import SEEDS
from rsi.recorded import bounded, valid_hash
from rsi.schema import canonical, fields, number

ROLES = ("frozen", "same_input")
VERDICTS = ("通过", "未通过", "证据不足")


def _pair(row):
    fields(row, "seed d_auc d_ap ci_auc")
    for name in ("d_auc", "d_ap"):
        bounded(row[name], signed=True)
    interval = row["ci_auc"]
    premise(isinstance(interval, list) and len(interval) == 2
            and bounded(interval[0], signed=True) <= bounded(interval[1], signed=True),
            "02§6：逐种子配对区间必须完整且有序")
    return number(row["seed"], integer=True)


def _period(row, expected):
    fields(row, "anchor request_sha256 result_sha256 judgement mean_reference_auc "
                "std_candidate_auc std_reference_auc std_d_auc pairs")
    premise(row["anchor"] == expected["panel"].split("/")[1]
            and all(row[k] == expected[k] for k in ("request_sha256", "result_sha256"))
            and canonical(row["judgement"]) == canonical(expected["judgement"]),
            "03§5.1：挑战报告与原始问题、判定期或逐期结果不符")
    for key in ("mean_reference_auc", "std_reference_auc", "std_candidate_auc"):
        bounded(row[key])
    # 有符号差值的样本标准差可能大于一。仅核验数值范围，不重算评测器的估计。
    premise(number(row["std_d_auc"]) <= 2 and row["std_reference_auc"] == row["judgement"]["sigma0"],
            "02§6：波动摘要与评测回传不一致")
    pairs = row["pairs"]
    premise(isinstance(pairs, list) and len(pairs) == len(SEEDS)
            and sorted(_pair(item) for item in pairs) == SEEDS,
            "02§6.1：配对区间缺少登记种子或种子重复")


def _keys(rows, allowed):
    premise(isinstance(rows, list) and len(rows) <= len(allowed), "04§1：问题与时期的引用越界")
    seen = set()
    for row in rows:
        fields(row, "reference anchor")
        key = row["reference"], row["anchor"]
        premise(all(type(k) is str for k in key) and key in allowed and key not in seen,
                "04§1：缺口记录重复或指向未登记的对照、时期")
        seen.add(key)
    return seen


def _candidate(summary, expected):
    fields(summary, "development conclusion missed mathematically_unreachable references "
                    "independent_confirmation registrable promoted")
    premise(summary["independent_confirmation"] is summary["registrable"] is summary["promoted"] is False,
            "00§4、04§1：开发回传不得携带独立确认、登记或晋级权限")
    refs = summary["references"]
    fields(refs, "frozen same_input")
    anchors = {a for _, a in expected}
    premise(len(anchors) == 2 and set(expected) == {(r, a) for r in ROLES for a in anchors},
            "04§1：每个开发期必须分别保留两项强树问题")
    missed = _keys(summary["missed"], expected)
    unreachable = _keys(summary["mathematically_unreachable"], expected)
    # 只核验同一评测回执内部的关系。没有独立确认时，开发通过不允许写成挑战达标。
    phase, overall = summary["development"], summary["conclusion"]
    premise(phase in ("通过", "未达标", "证据不足") and overall in ("未达标", "证据不足")
            and (phase == "未达标") == bool(missed) == (overall == "未达标") and unreachable <= missed,
            "04§1：开发结果、缺口清单和最终状态相互矛盾")
    for role in ROLES:
        ref = refs[role]
        fields(ref, "verdict periods")
        periods = ref["periods"]
        premise(ref["verdict"] in VERDICTS and isinstance(periods, list) and len(periods) == len(anchors),
                "02§6.4：合并结果或开发判定期缺失")
        remaining = anchors.copy()
        for row in periods:
            premise(isinstance(row, dict) and isinstance(row.get("anchor"), str) and row["anchor"] in remaining,
                    "02§5：判定期重复或不在登记范围")
            anchor = row["anchor"]
            remaining.remove(anchor)
            _period(row, expected[role, anchor])
            if ref["verdict"] == "通过":
                premise(row["judgement"]["verdict"] == "通过", "02§6.4：严格合并通过与逐期结果冲突")
        premise(phase != "通过" or ref["verdict"] == "通过", "04§1：开发通过与强树合并结果冲突")
    return dict(development=phase, conclusion=overall, missed=summary["missed"],
                mathematically_unreachable=summary["mathematically_unreachable"])


def check(value, checksum, packet, rows):
    """仅用于 handoff。rows 必须来自同一轮 notes.verify，原件的验签由独立服务完成。"""
    fields(value, "schema_version scope profile packet_sha256 registration_sha256 evaluation_sha256 candidates")
    premise(hashlib.sha256(canonical(value) + b"\n").hexdigest() == valid_hash(checksum)
            and value["schema_version"] == "m9-challenge-v1" and value["profile"] == packet["profile"] == "external"
            and value["scope"] == packet["scope"] and value["scope"] in ("synthetic", "development")
            and value["packet_sha256"] == hashlib.sha256(canonical(packet) + b"\n").hexdigest()
            and value["registration_sha256"] == packet["registration_sha256"],
            "03§5.1：挑战摘要、研究范围或登记来源与独立回传不符")
    evidence = valid_hash(value["evaluation_sha256"])
    expected = {}
    for row in rows:
        if row["factor"] in ROLES:
            items = expected.setdefault(row["candidate"], {})
            key = row["factor"], row["panel"].split("/")[1]
            premise(key not in items, "04§1：同一候选的树问题重复")
            items[key] = row
    entries = value["candidates"]
    premise(expected and isinstance(entries, dict) and set(entries) == set(expected),
            "04§1：主候选缺失、重复或混入未登记的消融")
    result = {arm: _candidate(entries[arm], spec) for arm, spec in expected.items()}
    return dict(status="reported", sha256=checksum, evaluation_sha256=evidence, candidates=result,
                independent_confirmation=False, registrable=False, promoted=False)
