"""03§5.1、04§1：回传严格绑定同一轮。合成摘要既不授予权限也不改判。"""

from copy import deepcopy
import hashlib

import pytest

from rsi import challenge, handoff, notes, schema
from rsi.policy import SEEDS
from test_m9_feedback import original, packet, sample
from test_m9_handoff import deliver, prepare, snapshot, write
from test_m9_vq_continuation import chain


def digest(value):
    return hashlib.sha256(schema.canonical(value) + b"\n").hexdigest()


def fixture(rows, feedback):
    """构造独立投递的数据形状。数值均为测试常量，不在宿主模拟评测器。"""
    result = {}
    for row in rows:
        if row["factor"] not in challenge.ROLES:
            continue
        anchor = row["panel"].split("/")[1]
        entry = result.setdefault(row["candidate"], dict(
            references={}, development="未达标", conclusion="未达标", missed=[], mathematically_unreachable=[],
            independent_confirmation=False, registrable=False, promoted=False))
        entry["missed"].append(dict(reference=row["factor"], anchor=anchor))
        ref = entry["references"].setdefault(row["factor"], dict(verdict="证据不足", periods=[]))
        ref["periods"].append(dict(
            anchor=anchor, request_sha256=row["request_sha256"], result_sha256=row["result_sha256"],
            judgement=deepcopy(row["judgement"]), mean_reference_auc=0.65, std_candidate_auc=0.001,
            std_reference_auc=0.001, std_d_auc=0.0,
            pairs=[dict(seed=s, d_auc=0.00012345, d_ap=-0.0004, ci_auc=[-0.001, 0.003]) for s in SEEDS]))
    return dict(schema_version="m9-challenge-v1", profile="external", scope=feedback["scope"],
                packet_sha256=digest(feedback), registration_sha256=feedback["registration_sha256"],
                evaluation_sha256="9"*64, candidates=result)


def extension(report):
    return dict(schema_version="m9-response-v2", challenge_sha256=digest(report), challenge=report)


def ready(base, monkeypatch, vq=False):
    paths, reports, data = prepare(base, monkeypatch, vq=vq)
    handoff.advance(**paths)
    deliver(paths, "tune", reports)
    handoff.advance(**paths)
    graph = schema.read(paths["work"] / "study.json")["graph"]
    return paths, data, fixture(notes.verify(graph, data), data)


@pytest.mark.parametrize("vq", [False, True])
def test_success_is_atomic_and_cannot_be_downgraded(tmp_path, monkeypatch, vq):
    paths, data, report = ready(tmp_path, monkeypatch, vq)
    deliver(paths, "study", data, **extension(report))
    first = handoff.advance(**paths)
    view = first["challenge"]
    assert view["status"] == "reported" and first["state"] == "draft_checked"
    assert view["sha256"] == schema.file_hash(paths["work"] / "challenge.json") == digest(report)
    assert view["candidates"]["joint_E"]["conclusion"] == "未达标"
    assert view["independent_confirmation"] is view["promoted"] is view["registrable"] is False
    assert not first["training_authorized"] and first["usage"] == data["usage"]
    before = snapshot(tmp_path)
    assert handoff.advance(**paths) == first and snapshot(tmp_path) == before
    deliver(paths, "study", data)
    with pytest.raises(schema.Blocked):
        handoff.advance(**paths)


def test_old_response_has_no_goal_result(tmp_path, monkeypatch):
    paths, data, _ = ready(tmp_path, monkeypatch)
    deliver(paths, "study", data)
    assert handoff.advance(**paths)["challenge"] == dict(status="not_reported")
    write(paths["work"] / "challenge.json", {})
    with pytest.raises(schema.Blocked):
        handoff.advance(**paths)


def test_two_followup_graphs_have_their_own_candidates(chain):
    for args, names in zip(chain[:2], ({"tasks11-experts"}, {"full", "no-items"}), strict=True):
        graph = args["graph"]
        data = packet(graph)
        rows = notes.verify(graph, data)
        report = fixture(rows, data)
        assert set(challenge.check(report, digest(report), data, rows)["candidates"]) == names
        del report["candidates"][next(iter(report["candidates"]))]
        with pytest.raises(schema.Blocked):
            challenge.check(report, digest(report), data, rows)


@pytest.mark.parametrize("stage", ["tune", "failure", "checksum", "missing", "unbound", "modified", "legacy"])
def test_delivery_bound_to_successful_response(tmp_path, monkeypatch, stage):
    if stage == "tune":
        paths, reports, _ = prepare(tmp_path, monkeypatch)
        handoff.advance(**paths)
        deliver(paths, "tune", reports, **extension({}))
    else:
        paths, data, report = ready(tmp_path, monkeypatch)
        extra = extension(report)
        if stage == "failure":
            data = None
            extra["code"] = "OOM"
        elif stage == "checksum":
            extra["challenge_sha256"] = "1"*64
        elif stage == "missing":
            del extra["challenge"]
        elif stage == "unbound":
            extra["challenge"]["registration_sha256"] = "9"*64
            extra["challenge_sha256"] = digest(report)
        elif stage == "legacy":
            extra["schema_version"] = "m9-response-v1"
        deliver(paths, "study", data, **extra)
        if stage == "modified":
            handoff.advance(**paths)
            write(paths["work"] / "challenge.json", {})
    before = snapshot(tmp_path)
    with pytest.raises(schema.Blocked):
        handoff.advance(**paths)
    assert snapshot(tmp_path) == before
    if stage != "modified":
        assert not (paths["ledger"] / "notes").exists()


@pytest.mark.parametrize("attack", [
    "scope", "profile", "schema", "wrong_packet", "wrong_source", "wrong_registration",
    "permission", "confirmation", "promotion", "leak", "arm", "reference", "role", "repeated",
    "lost", "request", "result", "rounded", "missing_seed", "repeat_seed", "float_seed",
    "pair_scope", "unordered", "wide", "missing_interval", "invalid_std", "sigma", "tree",
    "verdict", "conclusion", "phase", "unreachable", "unknown_gap", "repeat_gap", "mismatched_pass",
])
def test_rehashed_inconsistent_results_are_blocked(sample, attack):
    graph, data = sample
    rows = notes.verify(graph, data)
    report = fixture(rows, data)
    entry = report["candidates"]["joint_E"]
    refs = entry["references"]
    ref = refs["frozen"]
    periods = ref["periods"]
    period = periods[0]
    pairs = period["pairs"]
    if attack == "scope":
        report["scope"] = "development"
    elif attack == "profile":
        report["profile"] = "intranet"
    elif attack == "schema":
        report["schema_version"] = "unknown"
    elif attack == "wrong_packet":
        report["packet_sha256"] = "2"*64
    elif attack == "wrong_source":
        report["evaluation_sha256"] = ""
    elif attack == "wrong_registration":
        report["registration_sha256"] = "b"*64
    elif attack == "permission":
        entry["registrable"] = True
    elif attack == "confirmation":
        entry["independent_confirmation"] = True
    elif attack == "promotion":
        entry["promoted"] = True
    elif attack == "leak":
        period["user_id"] = 1
    elif attack == "arm":
        report["candidates"]["joint_J"] = deepcopy(entry)
    elif attack == "reference":
        del refs["same_input"]
    elif attack == "role":
        refs["same_input"] = deepcopy(ref)
    elif attack == "repeated":
        periods[1] = deepcopy(period)
    elif attack == "lost":
        periods.pop()
    elif attack == "request":
        period["request_sha256"] = "2"*64
    elif attack == "result":
        period["result_sha256"] = periods[1]["result_sha256"]
    elif attack == "rounded":
        period["judgement"]["mean_d_auc"] = 0.000123
    elif attack == "missing_seed":
        pairs.pop()
    elif attack == "repeat_seed":
        pairs[-1]["seed"] = pairs[0]["seed"]
    elif attack == "float_seed":
        pairs[0]["seed"] = 17.0
    elif attack == "pair_scope":
        pairs[0]["prediction"] = [1]
    elif attack == "unordered":
        pairs[0]["ci_auc"].reverse()
    elif attack == "wide":
        pairs[0]["ci_auc"][1] = 1.1
    elif attack == "missing_interval":
        pairs[0]["ci_auc"].pop()
    elif attack == "invalid_std":
        period["std_d_auc"] = -0.2
    elif attack == "sigma":
        period["std_reference_auc"] = 0.23
    elif attack == "tree":
        period["mean_reference_auc"] = True
    elif attack == "verdict":
        ref["verdict"] = "达标"
    elif attack == "conclusion":
        entry["conclusion"] = "通过"
    elif attack == "phase":
        entry["development"] = "证据不足"
    elif attack == "unreachable":
        entry["mathematically_unreachable"] = [entry["missed"].pop()]
    elif attack == "unknown_gap":
        entry["missed"][0]["anchor"] = "A04"
    elif attack == "repeat_gap":
        entry["missed"][1] = entry["missed"][0]
    elif attack == "mismatched_pass":
        ref["verdict"] = "通过"
    with pytest.raises(schema.Blocked):
        challenge.check(report, digest(report), data, rows)


@pytest.mark.parametrize("phase,conclusion,delta", [
    ("未达标", "未达标", 0.200),
    ("通过", "证据不足", 0.2000000001),
])
def test_regular_higher_and_development_target_are_separate(sample, phase, conclusion, delta):
    graph, data = sample
    for item in data["comparisons"]:
        item["judgement"].update(verdict="通过", direction="更高", mean_d_auc=delta, mean_d_ap=0.01)
    rows = notes.verify(graph, data)
    report = fixture(rows, data)
    entry = report["candidates"]["joint_E"]
    entry.update(development=phase, conclusion=conclusion)
    if phase == "通过":
        entry["missed"] = []
    for ref in entry["references"].values():
        ref["verdict"] = "通过"
        for period in ref["periods"]:
            for pair in period["pairs"]:
                pair.update(d_auc=delta, d_ap=0.01, ci_auc=[0.17, 0.23])
    view = challenge.check(report, digest(report), data, rows)
    assert view["candidates"]["joint_E"]["development"] == phase
    assert view["candidates"]["joint_E"]["conclusion"] == conclusion
    assert not view["independent_confirmation"] and not view["promoted"]


def test_cannot_infer_from_missing_evidence(sample):
    graph, data = sample
    for item in data["comparisons"]:
        item["judgement"].update(mean_d_auc=0.21)
    rows = notes.verify(graph, data)
    report = fixture(rows, data)
    entry = report["candidates"]["joint_E"]
    entry.update(development="证据不足", conclusion="证据不足", missed=[])
    for ref in entry["references"].values():
        for period in ref["periods"]:
            for pair in period["pairs"]:
                pair.update(d_auc=0.21, ci_auc=[-0.03, 0.35])
    view = challenge.check(report, digest(report), data, rows)
    assert view["candidates"]["joint_E"]["development"] == "证据不足"
    entry["development"] = "通过"
    with pytest.raises(schema.Blocked):
        challenge.check(report, digest(report), data, rows)
