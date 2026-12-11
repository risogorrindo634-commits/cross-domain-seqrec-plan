"""02 §8 的固定验收样例。

`judgement.json` 是契约里那张表的机器可读版本。`load_judgement_samples()` 把每一行
变成一组 `PairedResult`，判定层直接吃。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluator.paired import PairedResult, from_interval

SAMPLES_DIR = Path(__file__).resolve().parent
JUDGEMENT_FILE = SAMPLES_DIR / "judgement.json"


@dataclass(frozen=True)
class JudgementSample:
    """02 §8 那张表的一行。"""

    id: str
    pairs: tuple[PairedResult, ...]
    n_seeds_candidate: int
    n_seeds_reference: int
    sigma0: float
    delta: float
    mean_d_auc: float
    mean_d_ap: float
    direction: str
    expect_higher: str
    expect_not_lower: str
    why: str = ""


def _load() -> dict[str, Any]:
    return json.loads(JUDGEMENT_FILE.read_text(encoding="utf-8"))


def load_judgement_samples() -> list[JudgementSample]:
    """A–G 七个判定样例。"""
    doc = _load()
    common = doc["common"]
    out: list[JudgementSample] = []
    for case in doc["cases"]:
        pairs = tuple(
            from_interval(
                d_auc=(lo + hi) / 2.0,  # 点估计按区间中点取，见 judgement.json 的说明
                ci_auc=(lo, hi),
                d_ap=case["mean_d_ap"],
                note=f"02 §8 样例 {case['id']}",
            )
            for lo, hi in case["intervals"]
        )
        out.append(
            JudgementSample(
                id=case["id"],
                pairs=pairs,
                n_seeds_candidate=case["n_seeds_candidate"],
                n_seeds_reference=common["n_seeds_reference"],
                sigma0=common["sigma0"],
                delta=common["delta"],
                mean_d_auc=case["mean_d_auc"],
                mean_d_ap=case["mean_d_ap"],
                direction=case["direction"],
                expect_higher=case["expect_higher"],
                expect_not_lower=case["expect_not_lower"],
                why=case.get("why", ""),
            )
        )
    return out


def load_premise_samples() -> list[dict[str, Any]]:
    """02 §8 末尾的三个前提检查样例。"""
    return list(_load()["premise_cases"])
