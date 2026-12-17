"""04 §3：独立来源的冻结树产物、配置和原结果必须一一对应。"""

from copy import deepcopy

import pytest

from rsi import followup_inputs, frozen_control as frozen, handoff, schema
from test_m9_followup_inputs import fixture
from test_m9_followup_study import run, service
from test_m9_handoff import deliver


def _proof(g, p):
    receipts = {r["fingerprint"]: r["record_sha256"] for r in p["jobs"]}
    rows = []
    for j in g["jobs"]:
        if j["arm"] != "history_31":
            continue
        key = j["job_id"]
        row = dict(job_id=key, record_sha256=receipts[j["fingerprint"]], artifact_sha256=schema.digest(key))
        if j["role"] == "train":
            row.update(population_sha256="5"*64, validation_sha256="6"*64, recipe_sha256=j["recipe_sha256"],
                       config_sha256=schema.digest(["config", key]))
        rows.append(row)
    return dict(rows=rows, registration_sha256=p["registration_sha256"], arm="history_31", synthetic=True,
                registrable=False, env_id=p["env_id"], schema_version="m9-frozen-replay-v1")


@pytest.fixture
def saved(tmp_path, fixture, run):
    root = tmp_path.resolve()
    args, _ = fixture
    g, p = schema.read(args[1]), schema.read(args[2])
    old = root / "original.json"
    schema.save(old, _proof(g, p))
    a = args[1], args[2], args[3], old, schema.file_hash(old)
    _, _, graph, pkt = run
    now = dict(pkt, registration_sha256="7"*64)
    f, h, j = (root / (name + ".json") for name in ("graph", "packet", "tree"))
    for dest, data in ((f, graph), (h, now), (j, _proof(graph, now))):
        schema.save(dest, data)
    return a, (f, h, schema.file_hash(h), j, schema.file_hash(j))


def test_rebuilt_control_is_equal_but_independent(saved, tmp_path):
    parent, current = saved
    result = frozen.verify(parent, current)
    assert result["trains"] == 3 and result["predictions"] == 6
    assert result["arm"] == "history_31" and result["scope"] == "synthetic"
    assert result["registrable"] is result["training_authorized"] is result["promoted"] is False
    assert result["packet_sha256"] == [parent[2], current[2]]
    assert result["proof_sha256"] == [parent[4], current[4]]
    path = tmp_path.resolve() / "verified.json"
    argv = []
    for prefix, record in zip(("parent-", ""), saved, strict=True):
        for key, value in zip(("graph", "packet", "packet-sha256", "proof", "proof-sha256"), record, strict=True):
            argv.extend(["--" + prefix + key, str(value)])
    for option in ("--out", "--verify", "--out"):
        assert frozen.main([*argv, option, str(path)]) == 0
        assert schema.read(path) == result
    assert frozen.main([*argv, "--out", str(parent[3])]) == 2
    path.write_bytes(b"{}")
    assert frozen.main([*argv, "--verify", str(path)]) == 2
    assert frozen.main([*argv, "--out", str(path)]) == 2 and path.read_bytes() == b"{}"


@pytest.mark.parametrize("attack", ["missing", "repeat", "extra", "other_seed", "weight", "prediction",
                                    "config", "reference", "recipe", "population", "holdout", "trial",
                                    "scope", "registrable", "registration", "manifest", "env", "old", "resign"])
def test_new_proof_hash_cannot_excuse_changed_inputs(saved, attack):
    left, right = map(list, saved)
    side = left if attack == "old" else right
    proof = schema.read(side[3])
    rows = proof["rows"]
    if attack == "missing":
        rows.pop()
    elif attack == "repeat":
        rows[1] = rows[0]
    elif attack == "extra":
        rows[1]["unapproved"] = "1"
    elif attack == "other_seed":
        rows[0]["job_id"], rows[1]["job_id"] = rows[1]["job_id"], rows[0]["job_id"]
    elif attack in ("weight", "old"):
        rows[0]["artifact_sha256"] = "f"*64
    elif attack == "prediction":
        rows[-1]["artifact_sha256"] = "f"*64
    elif attack == "config":
        rows[1]["config_sha256"] = "1"*64
    elif attack == "reference":
        proof["arm"] = "slim-history_31"
    elif attack in ("recipe", "trial", "population", "holdout"):
        field = {"recipe": "recipe", "trial": "record", "population": "population", "holdout": "validation"}[attack]
        rows[2][field+"_sha256"] = "2"*64
    elif attack == "scope":
        proof["synthetic"] = False
    elif attack == "registrable":
        proof["registrable"] = True
    elif attack == "registration":
        proof["registration_sha256"] = "f"*64
    elif attack == "env":
        proof["env_id"] = "1"*64
    elif attack == "resign":
        x = schema.read(side[1])
        x["registration_sha256"] = proof["registration_sha256"] = schema.read(left[1])["registration_sha256"]
        schema.save(side[1], x, replace=True)
        side[2] = schema.file_hash(side[1])
    elif attack == "manifest":
        rows.reverse()
    schema.save(side[3], proof, replace=True)
    if attack != "manifest":
        side[4] = schema.file_hash(side[3])
    with pytest.raises(schema.Blocked):
        frozen.verify(left, right)


def test_foreign_parent_packet_and_reused_training_rejected(saved, tmp_path):
    old, new = saved
    path = tmp_path.resolve() / "old-copy.json"
    p = schema.read(old[1])
    # 内容虽与原件相同，后续反馈引用的是原文件的字节摘要。
    path.write_bytes(schema.canonical(p))
    with pytest.raises(schema.Blocked):
        frozen.verify([old[0], path, schema.file_hash(path), *old[3:]], new)
    data = schema.read(new[1])
    k = next(i for i, row in enumerate(schema.read(new[0])["jobs"]) if row["role"] == "predict")
    orig = data["jobs"][k]["record_sha256"]
    data["jobs"][k]["record_sha256"] = p["jobs"][0]["record_sha256"]
    for row in data["comparisons"]:
        for key in ("candidate", "reference"):
            refs = row["predictions"][key]
            row["predictions"][key] = [data["jobs"][k]["record_sha256"] if v == orig else v for v in refs]
    schema.save(new[1], data, replace=True)
    with pytest.raises(schema.Blocked, match="已计费"):
        frozen.verify(old, [new[0], new[1], schema.file_hash(new[1]), *new[3:]])


def test_changed_training_winner_cannot_replace_frozen_tree(fixture, run, service):
    args, options = fixture
    reports = deepcopy(run[1])
    for trial in reports["trials"]:
        if trial["arm"] == "statistics_63":
            trial["val_auc"] = 0.7
    with pytest.raises(schema.Blocked, match="自动替换"):
        followup_inputs.prepare(*args, **options, round_id="next", max_card_hours=3, reports=reports)
    handoff.advance(**service)
    deliver(service, "tune", reports)
    with pytest.raises(schema.Blocked, match="自动替换"):
        handoff.advance(**service)
    assert not (service["work"] / "study.json").exists()


@pytest.mark.parametrize("key", ["recipe_sha256", "view_sha256", "seed", "eval_users_sha256", "panel"])
def test_original_full_width_lineage_checked_even_if_rehashed(fixture, run, key):
    args, _ = fixture
    parent = schema.read(args[1])
    job = next(r for r in parent["jobs"] if r["arm"] == "history_31" and key in r)
    job[key] = 43 if key == "seed" else "d"*64
    parent["graph_sha256"] = schema.digest({k: v for k, v in parent.items() if k != "graph_sha256"})
    with pytest.raises(schema.Blocked):
        frozen.same_reference(parent, run[2])
