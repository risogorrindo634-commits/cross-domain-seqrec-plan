"""M9§5.3、§6：只导入可逐份核对的历史先验，缺失、错配和并列不能提高筛选权限。"""

from copy import deepcopy
import hashlib
import json

import pytest

from rsi import extrapolation, schema
from rsi.policy import SEEDS
from rsi.seed_history import Sources, history, main, replay


def _stage(base, values):
    root = base / "inputs"
    manifest = {}
    for name, data in values.items():
        path = root / name
        schema.save(path, data)
        manifest[name] = schema.file_hash(path)
    return Sources(root, manifest)


def _eval(seed, dataset, population, size):
    return {"seed": seed, "n": size, "digest": schema.digest(population),
            "usage": [{"panel": dataset + "/A02", "split": "train", "use": "finetune", "reads": "labels:churn"}]}


def _sample():
    data, summaries, tables = {}, {}, {}
    row = {"tag": "B", "base": "ref", "arm": "trial", "direction": False, "threshold": False}
    for group, n in (("all", 12), ("outside", 9)):
        receipts, intervals = [], []
        for seed in SEEDS:
            mapping = {}
            for draws in (1000, 10000):
                label = f"r-{seed}-{draws}-{group}.json"
                pair = {"n_boot": draws, "n": n, "seed_a": seed, "seed_b": seed, "d_auc": 0.02, "d_ap": 0.01,
                        "ci_auc": [-0.01, 0.04], "ci_ap": [-0.02, 0.03]}
                result = dict(_eval(seed, "synth", group, n), name=group, pairs={"ref_vs_trial": pair},
                              metrics={"trial": {"auc": 0.6, "ap": 0.4}, "ref": {"auc": 0.62, "ap": 0.41}})
                data["B/" + label] = result
                mapping[label] = hashlib.sha256(schema.canonical(result) + b"\n").hexdigest()
            receipts.append(mapping)
            intervals.append({"seed": seed, "auc": 0.02, "ap": 0.01,
                              "ci_auc": [-0.01, 0.04], "ci_ap": [-0.02, 0.03]})
        summaries[group] = {"receipts": receipts, "tree": "reference", "means": {"trial": {"auc": 0.6, "ap": 0.4}},
                            "pairs": {"ref_vs_trial": {"n_boot": 1000, "ap": 0.01, "auc": 0.02, "intervals": intervals}}}
        tables[group] = {"receipts": receipts, "tree": "reference",
                         "networks": {"ref": {}, "trial": {"auc": 0.6, "matched": -0.03, "fixed": -0.02}}}
        row[group] = {"auc": -0.02, "ap": -0.01, "bootstrap": 1000, "absolute": 0.6, "average_precision": 0.4,
                      "fixed": -0.02, "matched": -0.03, "rows": [
                          {"seed": s, "ap": -0.01, "auc": -0.02, "ci_ap": [-0.03, 0.02], "ci_auc": [-0.04, 0.01]}
                          for s in SEEDS]}
    data["B/summary.json"] = {"cohorts": summaries}
    row["source"] = hashlib.sha256(schema.canonical(data["B/summary.json"]) + b"\n").hexdigest()
    data["review.json"] = [row]
    data["trees.json"] = {"B": tables}
    spec = {"task": "churn", "panel": "synth/A02", "review": "review.json", "references": "trees.json",
            "batches": {"B": "B/summary.json"}, "expected_configs": 1}
    return data, spec


def test_priors_checked_in_both_directions_cannot_invent_new_trials(tmp_path):
    base = tmp_path.resolve()
    data, spec = _sample()
    source = _stage(base, data)
    manifest = base / "manifest.json"
    schema.save(manifest, {"schema_version": "rsi-history-v1", "snapshot_id": "S1", "history": spec, "ranks": None,
                           "sources": source.files})
    record = replay(source.root, manifest, schema.file_hash(manifest))
    assert record["historical_trial_count"] is None
    assert record["new_trials"] == record["new_queries"] == 0
    assert not any(record[k] for k in ("registrable", "promoted", "screening_enabled"))
    assert record["history"]["receipts"] == 12
    assert record["history"]["priors"][0]["scores"]["outside"]["mean_d_auc"] == -0.02
    assert not any(k in json.dumps(record) for k in ("inputs/", "user_id", "labels:", "usage", "trial_id"))
    with pytest.raises(schema.Blocked):
        replay(source.root, manifest, "f" * 64)
    (source.root / "B/summary.json").write_text("{}")
    with pytest.raises(schema.Blocked):
        replay(source.root, manifest, schema.file_hash(manifest))


@pytest.mark.parametrize("kind", ["candidate", "receipt", "population", "subset", "bootstrap", "tree", "bounds",
                                   "seed", "digest", "two_batches", "stage", "selection", "duplicate"])
def test_incomplete_or_unrelated_history_rejected(tmp_path, kind):
    data, spec = _sample()
    row = data["review.json"][0]
    if kind == "candidate":
        row["arm"] = "other"
    elif kind == "receipt":
        del data["B/r-17-10000-all.json"]
    elif kind == "population":
        data["B/r-29-1000-all.json"]["digest"] = schema.digest(["other"])
    elif kind == "subset":
        data["trees.json"]["B"]["all"]["networks"]["omitted"] = {}
    elif kind == "bootstrap":
        row["outside"]["bootstrap"] = 10000
    elif kind == "tree":
        data["trees.json"]["B"]["all"]["networks"]["trial"]["fixed"] = 0.02
    elif kind == "bounds":
        row["all"]["rows"][1]["ci_auc"][0] = -0.03
    elif kind == "seed":
        row["outside"]["rows"][0]["seed"] = 1
    elif kind == "digest":
        row["source"] = schema.digest("different")
    elif kind == "two_batches":
        spec["batches"]["missing"] = "missing.json"
    elif kind == "stage":
        spec["panel"] = "synth/A04"
    elif kind == "selection":
        spec["expected_configs"] = 2
    else:
        data["review.json"].append(row)
    with pytest.raises(schema.Blocked):
        history(_stage(tmp_path.resolve(), data), spec)


def test_historical_sources_cannot_alias_inputs(tmp_path):
    base = tmp_path.resolve()
    for name in ("../outside.json", "folder/./data.json", "special.csv", "a\\b.json", "/outside.json"):
        with pytest.raises(schema.Blocked):
            Sources(base, {name: "f" * 64})
    source = _stage(base, {"one.json": {}, "two.json": {}})
    source.get("one.json")
    with pytest.raises(schema.Blocked):
        source.get("one.json")
    with pytest.raises(schema.Blocked):
        source.complete()
    with pytest.raises(schema.Blocked):
        source.get("hidden.json")
    (base / "alias.json").hardlink_to(base / "inputs/one.json")
    aliases = Sources(base, {"inputs/one.json": source.files["one.json"], "alias.json": source.files["one.json"]})
    aliases.get("inputs/one.json")
    with pytest.raises(schema.Blocked):
        aliases.get("alias.json")


def test_replay_cli_rejects_unsafe_targets_before_reading_history(tmp_path):
    base = tmp_path.resolve()
    data, spec = _sample()
    source = _stage(base, data)
    manifest = base / "manifest.json"
    schema.save(manifest, {"schema_version": "rsi-history-v1", "snapshot_id": "S1", "history": spec, "ranks": None,
                           "sources": source.files})
    args = ["--source-root", str(source.root), "--manifest", str(manifest), "--out"]
    for out in (source.root / "bad.json", base / "comparison.json", base / "head.json", base / "events.jsonl"):
        assert main(args + [str(out), "--manifest-sha256", schema.file_hash(manifest)]) == 2
        assert not out.exists()


def _rank_sample(size=8):
    inputs = {}
    spec = {"task": "churn", "anchor": "A02", "feature_end": 11, "reference": "r0"}
    for tier, n in (("low", 12), ("high", 24)):
        part = spec[tier] = {"dataset": tier, "evaluation": {}, "models": {}}
        for seed in SEEDS:
            label = str(seed)
            ev = part["evaluation"][label] = f"{tier}/e-{label}.json"
            metrics = {}
            inputs[ev] = dict(_eval(seed, tier, tier, n), metrics=metrics)
            for i in range(size):
                arm = f"r{i}"
                metrics[arm] = {"auc": (i + 1 if tier == "low" else size - i) / 10}
                path = part["models"].setdefault(arm, {})[label] = f"{tier}/{arm}-{label}.json"
                receipt = {"panel": tier + "/A00", "use": "finetune", "reads": "labels:churn",
                           "split": "train", "cutoff": 11}
                inputs[path] = {"seed": seed, "task": "churn", "recipe_sha256": schema.digest(arm),
                                "panels": [receipt["panel"]], "pretrain_panels": [],
                                "early_stopping": {"enabled": False}, "ledger": {"unsafe_read": []},
                                "recipe": {"sha256": schema.digest(arm), "train": {"epochs": 1}},
                                "model": {"meta_fingerprint": schema.digest("columns")},
                                "epochs": [{"epoch": 1}], "data_usage": [receipt]}
    return inputs, spec


def test_opposite_order_and_small_history_never_enable_screening(tmp_path):
    for n in (7, 8):
        inputs, spec = _rank_sample(n)
        record = extrapolation.paired_ranks(_stage(tmp_path.resolve() / str(n), inputs), spec)
        assert record["sufficient_count"] == (n == 8)
        aggregate = record["paired_three_seed"]
        assert aggregate["kendall_tau_b"] == -1
        assert aggregate["top1_hit"] == aggregate["top3_hit"] == aggregate["relative_order_agreement"] == 0
        assert record["screening_enabled"] is False and record["time_transfer_verified"] is False


def test_perfect_order_and_ties():
    scores = {"A": 4, "B": 3, "C": 2, "D": 1}
    same = extrapolation.rank_diagnostics(scores, scores, "A")
    assert same["kendall_tau_b"] == same["top3_hit"] == same["top1_hit"] == 1
    different = extrapolation.rank_diagnostics(scores, {"A": 4, "B": 3, "C": 1, "D": 2}, "A")
    assert different["kendall_tau_b"] == pytest.approx(2 / 3)
    assert different["top3_hit"] == pytest.approx(2 / 3)
    tied = extrapolation.rank_diagnostics(scores, dict.fromkeys(scores, 1), "A")
    assert all(tied[k] is None for k in ("top1_hit", "top3_hit", "kendall_tau_b", "relative_order_agreement"))
    with pytest.raises(schema.Blocked):
        extrapolation.rank_diagnostics(scores, {"A": 1, "B": 2}, "A")


@pytest.mark.parametrize("change", ["config", "seed", "missing", "anchor", "future", "unsafe", "label", "user",
                                    "usage", "feature", "duplicate", "partial", "pretrain", "earlier", "filter"])
def test_cross_scale_assignment_requires_matching_evidence(tmp_path, change):
    values, spec = _rank_sample(3)
    sample = values["high/r0-17.json"]
    if change == "config":
        sample["recipe"]["train"]["epochs"] = 2
    elif change == "seed":
        sample["seed"] = 123
    elif change == "missing":
        del spec["high"]["models"]["r0"]["29"]
    elif change == "anchor":
        spec["anchor"] = "A04"
    elif change == "future":
        sample["data_usage"][0]["cutoff"] += 1
    elif change == "earlier":
        for seed in SEEDS:
            values[f"high/r0-{seed}.json"]["data_usage"][0]["cutoff"] -= 1
    elif change == "filter":
        values["high/e-17.json"]["filter_usage"] = _eval(17, "low", "low", 12)["usage"]
        values["high/e-17.json"]["filter_usage"][0]["panel"] = "low/A04"
    elif change == "unsafe":
        sample["unsafe_read"] = True
    elif change == "label":
        sample["data_usage"][0]["split"] = "test"
    elif change == "user":
        values["high/e-17.json"]["digest"] = schema.digest("different")
    elif change == "usage":
        values["low/e-29.json"]["usage"][0]["split"] = "test"
    elif change == "feature":
        sample["model"]["meta_fingerprint"] = schema.digest("changed")
    elif change == "duplicate":
        values["high/r0-17.json"] = deepcopy(values["high/r1-17.json"])
    elif change == "partial":
        del spec["high"]["models"]["r1"]
    else:
        sample["pretrain_panels"] = ["other/A01"]
    with pytest.raises(schema.Blocked):
        extrapolation.paired_ranks(_stage(tmp_path.resolve(), values), spec)
