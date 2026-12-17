"""06§0、M9§5.3：方向有出处，不能冒充登记、改目标或自行删掉冲突。"""

from dataclasses import replace
import json
import re
import subprocess
import sys

import pytest

from rsi import first_round, guard, plan, priors, propose, schema, space
from tools.env_policy import READONLY_DIRS


def test_prior_sources_match_the_actual_lesson_version():
    text = (guard.SOURCE / READONLY_DIRS[0] / "06_lessons.md").read_text()
    assert f"版本 {priors.VERSION} " in text
    sources = []
    section = 0
    for line in text.splitlines():
        title = re.match(r"## (\d+)\.", line)
        if title:
            section = int(title[1])
        number = re.match(r"(\d+)\. ", line)
        if number and 1 <= section <= 6:
            sources.append(f"06§{section}#{number[1]}")
    assert len(sources) == 23 and sources == [p.source for p in priors.PRIORS if p.source != "06§7"]
    low = [p for p in priors.PRIORS if p.source == "06§7"]
    assert len(low) == 4 and all(p.discouraged for p in low)
    assert len(set(p.topic for p in priors.PRIORS)) == len(priors.PRIORS)
    path, target = priors.REVIEW.split("§")
    assert f"## {target}" in (guard.SOURCE / path).read_text()
    assert "moe" in priors.HISTORY["isolate"]
    assert "session_depth" in priors.HISTORY["defer"]


def test_catalog_is_separate_from_the_formal_question():
    cmd = [sys.executable, "-EsB", "-m", "rsi.priors"]
    doc = json.loads(subprocess.check_output(cmd, cwd=guard.SOURCE))
    assert doc == priors.catalog()
    assert not doc["training_authorized"] and not doc["registrable"]
    assert not (set(doc) & {"delta", "threshold", "objective"})
    assert first_round.CHALLENGE_DELTA_AUC == 0.200
    assert priors.NOISE_FLOOR == 0.004 and priors.CEILING_SAME_CLASS == 0.001
    proposal = first_round.propose(guard.SOURCE, "synthetic", 1)
    assert proposal["objective"]["per_period"] == "mean_d_auc > 0.200"
    assert proposal["prior"] == priors.profile("moe")
    assert proposal["prior"]["priority"] == "lower" and proposal["primary"] == "joint_E"
    assert proposal["prior"]["priors_check"]["conflicts_with"] == ["06§2#1@1.0"]
    assert priors.REVIEW in proposal["prior"]["priors_check"]["cited_analyses"]
    assert proposal["prior"]["priors_check"]["justification"]
    assert not proposal["training_authorized"] and not proposal["registrable"]


def test_change_of_representation_not_discounted_as_capacity():
    profile = priors.profile("n_bins")
    assert profile["priority"] == "normal" and profile["information"]
    assert "06§2#3@1.0" not in profile["priors_check"]["cited_analyses"]
    assert priors.profile("use_shortcut")["priority"] == "lower"
    reference = schema.read(guard.SOURCE / "recipes/joint_VQ.json")
    matrix = space.matrix(reference, "five")
    assert set(matrix["priors"]) == {e["factor"] for e in matrix["comparisons"]} == {"moe", "supervision"}
    assert matrix["priors"]["supervision"]["priority"] == "normal"
    assert "06§5#1@1.0" in matrix["priors"]["supervision"]["priors_check"]["cited_analyses"]
    assert len(matrix["arms"]) == 6 and not matrix["training_authorized"]


@pytest.mark.parametrize("factor", list(priors.FOCUS))
def test_factor_specific_references(factor):
    check = priors.review(factor)
    priors.validate(factor, check)
    check["cited_analyses"].reverse()
    priors.validate(factor, check)
    for bad in ([], ["06§0"], ["06§1#2@0.4"], check["cited_analyses"] * 2, ["自填的复核结论"]):
        with pytest.raises(schema.Blocked):
            priors.validate(factor, dict(check, cited_analyses=bad))


@pytest.mark.parametrize("edit", [dict(conflicts_with=[]), dict(justification=None), dict(justification=" "),
                                   dict(justification="同意"), dict(cited_analyses=["06§2#1@1.0"])])
def test_cannot_erase_or_invent_an_exception(edit):
    with pytest.raises(schema.Blocked):
        priors.validate("moe", {**priors.review("moe"), **edit})


@pytest.mark.parametrize("cause", ["source", "missing_reason", "history"])
def test_fails_closed_on_missing_or_reassigned_provenance(monkeypatch, cause):
    if cause == "source":
        monkeypatch.setattr(priors, "PRIORS", tuple(p for p in priors.PRIORS if p.topic != "capacity"))
    elif cause == "missing_reason":
        monkeypatch.setitem(priors.FOCUS, "moe", replace(priors.FOCUS["moe"], justification=None))
    else:
        monkeypatch.setitem(priors.HISTORY, "isolate", ("supervision",))
    with pytest.raises(schema.Blocked, match="06§0"):
        priors.profile("moe")


def test_new_entry_does_not_authorize_another_search_dimension():
    cfg = schema.read(guard.SOURCE / "rsi/policy.example.json")
    base = propose.baseline(schema.read(guard.SOURCE / "recipes/smoke.json"))
    card, chosen = propose.propose(cfg, base, [])
    assert card["priors_check"] == priors.review(card["factor"])
    for key in ("moe", "supervision", "readout_only", "schedule_only", "next_value", "internal_only"):
        with pytest.raises(schema.Blocked):
            propose.candidate(base, key)
    card["priors_check"] = priors.review("n_bins")
    with pytest.raises(schema.Blocked, match="06§0"):
        plan.validate(card, chosen, base, cfg)
