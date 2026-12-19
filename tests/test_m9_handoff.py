"""00§5、03§4.2：独立服务的一轮材料只消费一次，重复调用不能放大授权。"""

import hashlib
import json
import os

import pytest

from rsi import guard, handoff, schema, study
from test_m9_feedback import packet
from test_m9_projections import _study_params


def test_installed_contract_targets_match_source_headers():
    """00§7：部署时分别安装的编排器和代码包必须与六份契约头一致。"""
    from panel_io import integrity

    root = integrity.repo_root() / integrity.CONTRACTS_DIR
    versions = set()
    for file in integrity.CONTRACT_SET_FILES:
        heads = [line.split()[1] for line in (root / file).read_text(encoding="utf-8").splitlines()
                 if line.startswith("版本 ")]
        assert len(heads) == 1
        versions.update(heads)
    assert versions == {schema.TARGET_CONTRACT_SET} == {integrity.TARGET_CONTRACT_SET}


def write(path, value):
    schema.save(path, value, replace=True)


def response(request, payload):
    return dict(schema_version="m9-response-v1", request_sha256=request["request_sha256"],
                code="DONE", payload_sha256=hashlib.sha256(schema.canonical(payload) + b"\n").hexdigest(),
                payload=payload)


def snapshot(base):
    return {p.relative_to(base): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in base.rglob("*") if p.is_file()}


def prepare(tmp_path, monkeypatch, vq=True):
    base = tmp_path.resolve()
    single, multi, reports = _study_params(base)
    params = multi if vq else single
    graph = study.build(**params, reports=reports)
    got = packet(graph)
    receipts = {x["fingerprint"]: x["record_sha256"] for x in got["jobs"]}
    for row in reports["trials"]:
        job = next(j for j in graph["jobs"] if j["arm"] == row["arm"] and j["seed"] == row["seed"])
        row["record_sha256"] = receipts[job["fingerprint"]]
    # 改过训练侧记录，第二阶段必须重新绑定提名及其下游预测。第一次调参指纹不变。
    graph = study.build(**params, reports=reports)
    got = packet(graph)
    paths = dict(code=guard.SOURCE, trust=base / "trust", inbox=base / "owner" / "inbox",
                 work=base / "work", evidence=base / "evidence.json", catalog=base / "catalog.json",
                 views=params["views"], ledger=base / "ledger")
    for key in ("evidence", "catalog"):
        write(paths[key], params[key])
    installed = dict(version="0000000-1", env_id=got["env_id"], protected_version="acceptance-x",
                     protected_sha256=got["protected_sha256"])
    permit = dict(schema_version="m9-allocation-v1", scope="synthetic", round_id=params["round_id"],
                  max_card_hours=5, include_vq=vq, authorization_sha256="c"*64,
                  study_sha256=graph["study_sha256"], **installed)
    write(paths["inbox"] / "allocation.json", permit)
    # 本组仅模拟独立服务和只读挂载，计划、摘要、调参、回传、笔记及复核都使用真实代码。
    monkeypatch.setattr(handoff, "_external", lambda *args: dict(installed, test_only=True))
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    return paths, reports, got


def deliver(paths, stage, data, **kwargs):
    req = schema.read(paths["work"] / (stage + ".json"))
    result = response(req, data)
    result.update(kwargs)
    write(paths["inbox"] / (stage + "-response.json"), result)


@pytest.mark.parametrize("vq", [True, False])
def test_one_request_each_and_idempotent_recheck(tmp_path, monkeypatch, vq):
    paths, reports, data = prepare(tmp_path, monkeypatch, vq)
    base = tmp_path.resolve()
    work = paths["work"]
    tune = handoff.advance(**paths)
    assert tune["state"] == "awaiting_tune" and not tune["training_authorized"]
    before = snapshot(base)
    assert handoff.advance(**paths) == tune and before == snapshot(base)
    req = schema.read(work / "tune.json")
    assert len(req["graph"]["jobs"]) == 24 and not req["graph"]["comparisons"]
    assert req["parent_response_sha256"] is None and not (work / "study.json").exists()
    deliver(paths, "tune", reports)
    result = handoff.advance(**paths)
    assert result["state"] == "awaiting_study" and result["request_sha256"] != tune["request_sha256"]
    next_req = schema.read(work / "study.json")
    assert next_req["parent_response_sha256"] == schema.digest(schema.read(work / "tune-response.json"))
    assert next_req["graph"]["jobs"][:24] == req["graph"]["jobs"]
    assert len(next_req["graph"]["jobs"]) == (102 if vq else 48)
    assert len(next_req["graph"]["comparisons"]) == (20 if vq else 6)
    before = snapshot(base)
    assert handoff.advance(**paths) == result and before == snapshot(base)
    deliver(paths, "study", data)
    outcome = handoff.advance(**paths)
    assert outcome["state"] == "draft_checked" and outcome["usage"] == data["usage"]
    assert outcome["training_authorized"] is outcome["promoted"] is outcome["registrable"] is False
    before = snapshot(base)
    assert handoff.advance(**paths) == outcome and before == snapshot(base)
    note = paths["ledger"] / "notes" / (outcome["draft_id"] + ".md")
    assert note.read_text().count("\n## ") == 6
    note.write_text("修改了草稿")
    with pytest.raises(schema.Blocked):
        handoff.advance(**paths)


@pytest.mark.parametrize("key,value", [
    ("scope", "development"), ("scope", "locked"), ("scope", "intranet"), ("include_vq", False),
    ("max_card_hours", 6), ("max_card_hours", 0), ("max_card_hours", True), ("authorization_sha256", ""),
    ("protected_sha256", "d"*64), ("protected_version", "other"), ("env_id", "b"*64),
    ("version", "other"), ("round_id", "another"), ("study_sha256", "d"*64), ("approved", True),
])
def test_other_budget_or_changed_release_cannot_start(tmp_path, monkeypatch, key, value):
    paths, _, _ = prepare(tmp_path, monkeypatch)
    path = paths["inbox"] / "allocation.json"
    permit = schema.read(path)
    permit[key] = value
    write(path, permit)
    with pytest.raises(schema.Blocked):
        handoff.advance(**paths)
    assert not paths["work"].exists() and not paths["ledger"].exists()


@pytest.mark.parametrize("attack", ["unrequested", "wrong_request", "digest", "extra", "missing", "test",
                                    "linked", "alias", "wrong_phase", "premature_study", "command", "truncated"])
def test_order_and_links_checked_before_second_stage(tmp_path, monkeypatch, attack):
    p, rows, _ = prepare(tmp_path, monkeypatch)
    path = p["inbox"] / "tune-response.json"
    if attack == "unrequested":
        write(path, {})
    else:
        handoff.advance(**p)
        if attack == "missing":
            rows["trials"].pop()
        if attack == "test":
            rows["split"] = "test"
        deliver(p, "tune", rows)
        if attack == "wrong_request":
            deliver(p, "tune", rows, request_sha256="a"*64)
        elif attack == "digest":
            deliver(p, "tune", rows, payload_sha256="a"*64)
        elif attack == "extra":
            deliver(p, "tune", rows, approve=True)
        elif attack == "linked":
            os.link(path, p["work"] / "copy")
        elif attack == "alias":
            path.rename(path.with_suffix(".orig"))
            path.symlink_to(path.with_suffix(".orig"))
        elif attack == "wrong_phase":
            deliver(p, "tune", rows, code="OOM")
        elif attack == "premature_study":
            path.rename(p["inbox"] / "study-response.json")
        elif attack == "command":
            deliver(p, "tune", rows, code="launch")
        elif attack == "truncated":
            path.write_bytes(b"{")
    with pytest.raises((schema.Blocked, ValueError, OSError)):
        handoff.advance(**p)
    assert not (p["work"] / "study.json").exists()


@pytest.mark.parametrize("code", ["BUDGET_EXCEEDED", "OOM", "REPRO_DRIFT", "DUPLICATE", "PREMISE_FAILED"])
def test_failure_is_sticky_even_if_service_response_is_replaced(tmp_path, monkeypatch, code):
    paths, trials, _ = prepare(tmp_path, monkeypatch)
    handoff.advance(**paths)
    deliver(paths, "tune", None, code=code)
    for _ in range(2):
        with pytest.raises(schema.Blocked) as err:
            handoff.advance(**paths)
        assert err.value.code == code
    deliver(paths, "tune", trials)
    with pytest.raises(schema.Blocked):
        handoff.advance(**paths)
    assert not (paths["work"] / "study.json").exists()


@pytest.mark.parametrize("attack", ["scope", "env_id", "protected_sha256", "wrong_trial", "query",
                                    "charge", "changed_tune", "removed_tune", "receipt"])
def test_do_not_publish_a_draft_when_evidence_changed(tmp_path, monkeypatch, attack):
    p, rows, data = prepare(tmp_path, monkeypatch)
    handoff.advance(**p)
    deliver(p, "tune", rows)
    handoff.advance(**p)
    if attack in ("scope", "env_id", "protected_sha256"):
        data[attack] = "development" if attack == "scope" else "d"*64
    elif attack == "wrong_trial":
        # 未选中的强树也必须原样对账，不能替换未入围试验。
        data["jobs"][1]["record_sha256"] = "1"*64
    elif attack == "query":
        data["comparisons"].pop()
    elif attack == "charge":
        data["usage"]["predict_card_hours"] = 8.0
    elif attack == "changed_tune":
        rows["trials"][1]["val_auc"] = 0.55
        deliver(p, "tune", rows)
    elif attack == "removed_tune":
        (p["inbox"] / "tune-response.json").unlink()
    deliver(p, "study", data)
    if attack == "receipt":
        write(p["work"] / "study.json", {"training_authorized": True})
    with pytest.raises(schema.Blocked):
        handoff.advance(**p)
    assert not p["ledger"].exists()


def test_cannot_authorize_by_chmod_or_hardlink(tmp_path):
    path = tmp_path.resolve() / "self.json"
    write(path, dict(authorized=True))
    path.chmod(0o400)
    with pytest.raises(schema.Blocked, match="独立账号"):
        handoff._immutable(path)


@pytest.mark.parametrize("scope,version,test", [
    ("acceptance-only", "pkg", True), ("", "acceptance-7", True), ("", "v2", False),
])
def test_release_scope_cannot_be_laundered(tmp_path, monkeypatch, scope, version, test):
    code = tmp_path.resolve()
    _, lock, protected = guard._attachments()
    (code / lock.parent).mkdir()
    (code / lock).write_text("# scope: " + scope + "\n")
    (code / protected).write_text("reviewed")
    report = dict(status="verified", contract=dict(version="1.5"), env=dict(profile="external", env_id="a"*64),
                  protected=dict(version=version))
    monkeypatch.setattr(guard, "preflight", lambda *a, **kw: (report, "test", "a"*64))
    assert handoff._external(code, code)["test_only"] is test


@pytest.mark.parametrize("version", ["1.1", "1.2", "1.3", "1.4", "1.6", ""])
def test_release_must_match_current_contract_set(tmp_path, monkeypatch, version):
    """00§5.2#9@1.3：新版本只用于新登记的执行；旧版或未知契约集的外网包一律拒收，不改号追认。"""
    code = tmp_path.resolve()
    _, lock, protected = guard._attachments()
    (code / lock.parent).mkdir()
    (code / lock).write_text("# scope: \n")
    (code / protected).write_text("reviewed")
    report = dict(status="verified", contract=dict(version=version), env=dict(profile="external", env_id="a"*64),
                  protected=dict(version="v2"))
    monkeypatch.setattr(guard, "preflight", lambda *a, **kw: (report, "test", "a"*64))
    with pytest.raises(schema.Blocked, match=r"仅接收 1\.5 外网版"):
        handoff._external(code, code)


def test_cli_preflight_refuses_checkout_before_reading_untrusted_material(tmp_path, capsys, monkeypatch):
    args = ["--code-root", str(guard.SOURCE)]
    for name in ("trust-root", "inbox", "work-root", "evidence", "catalog", "views", "ledger-root"):
        args.extend(["--" + name, str(tmp_path.resolve() / name)])
    monkeypatch.setattr(handoff, "_input", lambda *a: pytest.fail("未验发布材料就读取了计划"))
    assert handoff.main(args) == 2
    assert json.loads(capsys.readouterr().out)["state"] == "blocked"


class DeliveryClock:
    """模拟受控服务的投递时刻，避免测试依赖设备、真实时间或线程调度。"""

    def __init__(self, monkeypatch, deliver_at):
        self.now = 0
        self.deliver_at = deliver_at
        monkeypatch.setattr(handoff, "time", self)

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        assert 0 < seconds <= 2
        self.now += seconds
        self.deliver_at(self.now)


@pytest.mark.parametrize("vq", [False, True])
def test_wait_once_rechecks_each_stage_without_reissuing(tmp_path, monkeypatch, vq):
    paths, trials, data = prepare(tmp_path, monkeypatch, vq)
    work = paths["work"]
    external = handoff._external
    checks = []

    def dispatch(now):
        if now == 4:
            assert not (work / "study.json").exists()
            deliver(paths, "tune", trials)
        if now == 6:
            assert (work / "tune-response.json").is_file()
            deliver(paths, "study", data)

    clock = DeliveryClock(monkeypatch, dispatch)
    monkeypatch.setattr(handoff, "_external", lambda *a: checks.append(clock.now) or external(*a))
    result = handoff.follow_inbox(**paths, wait_seconds=8)
    assert checks == [0, 4, 6]
    assert result["state"] == "draft_checked" and result["usage"] == data["usage"]
    before = snapshot(tmp_path)
    assert handoff.follow_inbox(**paths, wait_seconds=8) == result
    assert clock.now == 6 and before == snapshot(tmp_path)


def test_wait_limit_shared_across_stages_and_restart(tmp_path, monkeypatch):
    paths, trials, data = prepare(tmp_path, monkeypatch)
    clock = DeliveryClock(monkeypatch, lambda now: deliver(paths, "tune", trials) if now == 2 else None)
    state = handoff.follow_inbox(**paths, wait_seconds=3)
    assert clock.now == 3 and state.pop("timed_out") is True
    assert state["state"] == "awaiting_study" and not state["training_authorized"]
    before = snapshot(tmp_path)
    assert handoff.follow_inbox(**paths) == state and before == snapshot(tmp_path)
    assert not paths["ledger"].exists()
    clock.deliver_at = lambda now: deliver(paths, "study", data)
    final = handoff.follow_inbox(**paths, wait_seconds=2)
    assert final["state"] == "draft_checked" and clock.now == 5


@pytest.mark.parametrize("bad", [-1, False, 0.5, "9", 2**54])
def test_bad_wait_before_writing(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(handoff, "advance", lambda **kw: pytest.fail("参数错误时不能写请求"))
    with pytest.raises(schema.Blocked):
        handoff.follow_inbox(wait_seconds=bad)


@pytest.mark.parametrize("issue", ["failed", "missing", "early", "change", "link", "unverified"])
def test_wait_does_not_retry_failures_or_tampering(tmp_path, monkeypatch, issue):
    paths, trials, _ = prepare(tmp_path, monkeypatch)
    work, inbox = paths["work"], paths["inbox"]

    def dispatch(now):
        assert now == 2
        if issue == "failed":
            deliver(paths, "tune", None, code="BUDGET_EXCEEDED")
        elif issue == "early":
            write(inbox / "study-response.json", {})
        else:
            deliver(paths, "tune", trials)
            if issue == "missing":
                (work / "tune.json").unlink()
            elif issue == "change":
                path = inbox / "allocation.json"
                write(path, dict(schema.read(path), authorization_sha256="a"*64))
            elif issue == "link":
                path = inbox / "tune-response.json"
                path.rename(inbox / "alias")
                path.symlink_to(inbox / "alias")
            else:
                def refuse(*args):
                    raise schema.Blocked("00 §5.1：发布版本不再可信")
                monkeypatch.setattr(handoff, "_external", refuse)

    DeliveryClock(monkeypatch, dispatch)
    with pytest.raises(schema.Blocked) as err:
        handoff.follow_inbox(**paths, wait_seconds=20)
    assert not (work / "study.json").exists() and not paths["ledger"].exists()
    if issue == "failed":
        assert err.value.code == "BUDGET_EXCEEDED"
    if issue == "missing":
        assert not (work / "tune.json").exists()


def test_cli_wait_timeout(tmp_path, monkeypatch, capsys):
    paths, _, _ = prepare(tmp_path, monkeypatch)
    args = ["--wait-seconds", "5"]
    for key, path in paths.items():
        name = key + "-root" if key in ("code", "trust", "work", "ledger") else key
        args.extend(["--" + name, str(path)])
    clock = DeliveryClock(monkeypatch, lambda now: None)
    assert handoff.main(args) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["state"] == "awaiting_tune" and value["timed_out"] and clock.now == 5
    assert value["training_authorized"] is value["registrable"] is False
