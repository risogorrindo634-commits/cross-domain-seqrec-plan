"""01§2–3、02§5：只用数据方提供的开发覆盖摘要核对首轮窗口，不申请标签或锁定期。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from rsi.schema import Blocked, canonical, digest, read, require


# 以第 0 周为首个完整周。末窗监督可用期与首次预测时点相等是合法边界。
_PROFILES = {"five": ((11, 13, 15, 17, 19), (23, 27)),
             "three": ((11, 13, 15), (19, 23)),
             "historical": ((11, 13, 15), (19, 27))}


def schedule(profile: str) -> dict:
    """预先固定两个判定窗。M9 §10 沿用的 A02、A03 有间隔，与缩短的三窗问题分开。"""
    require(isinstance(profile, str) and profile in _PROFILES, "02§5：未登记的首轮排布")
    ends, judgements = _PROFILES[profile]
    return {"dataset": "yambda_5b", "task": "drop_50", "profile": profile,
            "training_ends": list(ends), "judgement_ends": list(judgements),
            "history_weeks": 12, "target_weeks": 4, "required_weeks": judgements[-1]+5}


def verify(evidence: dict, *, profile: str = "five") -> dict:
    """只核算固定窗口是否可排。保管人的授权、视图完整性和数据出处还须独立验证。"""
    plan = schedule(profile)
    fields = {"dataset", "task", "data_version", "complete_weeks", "available_at", "negatives_observable"}
    require(type(evidence) is dict and set(evidence) == fields,
            "01§2、02§5：开发覆盖摘要缺项或携带未约定的信息")
    require(all(evidence[k] == plan[k] for k in ("dataset", "task"))
            and isinstance(evidence["data_version"], str) and bool(evidence["data_version"].strip()),
            "01§2：数据、版本或任务不符")
    # 只要本次开发所需周的清单。后来还有多少周、是否存在锁定期都不应交给编排方。
    weeks = evidence["complete_weeks"]
    require(type(weeks) is list and all(type(w) is int for w in weeks)
            and weeks == list(range(plan["required_weeks"])),
            "01§2、02§5：需要从第 0 周开始按顺序列出本问题所有完整周，禁止缺周、重复或越界")
    require(evidence["negatives_observable"] is True, "01§8：未确认所有标签窗的负例可观测性")
    # 每窗取主任务、辅助任务等全部训练监督中最晚的可用期，不能用标签末周代填。
    reveal = evidence["available_at"]
    train = plan["training_ends"]
    dev = plan["judgement_ends"]
    require(type(reveal) is dict and set(reveal) == {str(e) for e in train},
            "01§2.1：需逐窗列出全部训练监督的最晚可用期")
    for e in train:
        value = reveal[str(e)]
        require(type(value) is int and e + plan["target_weeks"] <= value <= dev[0],
                f"01§2.1、§9：第 {e} 周训练窗的监督可用期过早或晚于首个判定时点")
    windows = [{"feature_start": e-11, "feature_end": e, "label_start": e+1, "label_end": e+4,
                "use": "training" if e in train else "development"} for e in train + dev]
    return {**plan, "windows": windows, "latest_supervision": max(reveal.values()),
            "evidence_sha256": digest(evidence), "plan_sha256": digest(plan),
            "training_authorized": False, "registrable": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path, help="数据方提供的开发窗口摘要 JSON")
    parser.add_argument("--profile", choices=tuple(_PROFILES), default="five", help="缩短到三窗须另立问题")
    args = parser.parse_args(argv)
    try:
        result = verify(read(args.evidence), profile=args.profile)
    except (Blocked, OSError) as exc:
        print(f"01§2、02§5：窗口核验失败，{exc}", file=sys.stderr)
        return 2
    print(canonical(result).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
