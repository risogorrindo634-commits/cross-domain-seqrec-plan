"""03§4.2@1.2：研究负责人的暂停与撤销。暂停只停发、可自动恢复；撤销记进签名原件，不可恢复。"""

import pytest

from launcher import campaign as c, control, core, round_service
from rsi import schema
from test_independent_service import case, set_control
from test_m9_campaign import worker

AUTH = "c" * 64


# ---- 状态文件本身：任何不能确认的情形都停发 ----

def _raw(tmp_path, value):
    path = tmp_path / "control"
    path.write_bytes(value)
    return path


@pytest.mark.parametrize("state", control.STATES)
def test_valid_states(tmp_path, monkeypatch, state):
    monkeypatch.setattr(control, "_read", lambda p: p.read_bytes())
    path = tmp_path / "control"
    set_control(path, AUTH, state)
    assert control.state(path, AUTH) == state


@pytest.mark.parametrize("attack,match", [
    ("missing", "不存在"),
    ("none", "缺少授权状态文件"),
    ("not_json", "不是 JSON"),
    ("not_canonical", "规范 JSON"),
    ("extra_field", "字段或版本不符"),
    ("old_schema", "字段或版本不符"),
    ("other_approval", "不是本次审批"),
    ("unknown_state", "未知的授权状态"),
])
def test_unverifiable_control_stops(tmp_path, monkeypatch, attack, match):
    monkeypatch.setattr(control, "_read", lambda p: p.read_bytes())
    good = dict(schema_version=control.SCHEMA, authorization_sha256=AUTH, state="active")
    path = tmp_path / "control"
    if attack == "none":
        path = None
    elif attack == "not_json":
        _raw(tmp_path, b"active\n")
    elif attack == "not_canonical":
        _raw(tmp_path, b'{"state": "active", "schema_version": "m9-authority-control-v1", '
                       b'"authorization_sha256": "' + AUTH.encode() + b'"}\n')
    elif attack != "missing":
        bad = dict(good)
        if attack == "extra_field":
            bad["note"] = "x"
        if attack == "old_schema":
            bad["schema_version"] = "m9-authority-control-v0"
        if attack == "other_approval":
            bad["authorization_sha256"] = "d" * 64
        if attack == "unknown_state":
            bad["state"] = "resumed"
        schema.save(path, bad)
    with pytest.raises(core.LaunchError, match=match):
        control.state(path, AUTH)


def test_untrusted_delivery_is_refused(tmp_path):
    """不替换受信检查：执行账号自己能写的文件不算部署方投递（root 下同样可写，同样拒绝）。"""
    path = tmp_path / "control"
    set_control(path, AUTH)
    with pytest.raises(core.LaunchError, match="只读投递"):
        control.state(path, AUTH)


# ---- 单轮执行端 ----

def test_single_round_pause_resume_revoke(case):
    files = lambda: sorted(p.name for p in case.paths["state"].iterdir())
    before = files()
    set_control(case.control, AUTH, "paused")
    assert round_service._step(case) == dict(state="paused")
    assert files() == before
    set_control(case.control, AUTH, "active")
    assert round_service._step(case)["state"] != "paused"
    set_control(case.control, AUTH, "revoked")
    assert round_service._step(case) == dict(state="stopped", reason="revoked")
    assert "revoked.json" in files()
    # 撤销不可恢复：文件改回 active 也不再发起。
    set_control(case.control, AUTH, "active")
    assert round_service._step(case) == dict(state="stopped", reason="revoked")


# ---- 连续执行端 ----

def test_campaign_pause_issues_nothing_then_resumes(worker):
    set_control(worker.control, AUTH, "paused")
    with c.ledger(worker) as book:
        assert c.claim(worker, book) is None
        assert book["stop"] is None and not book["pending"] and "registration" not in book
    set_control(worker.control, AUTH, "active")
    with c.ledger(worker) as book:
        reservation = c.claim(worker, book)
    assert reservation and reservation["job"]["fingerprint"] in book["pending"]


def test_campaign_pause_keeps_in_flight_settlement(worker):
    with c.ledger(worker) as book:
        reservation = c.claim(worker, book)
    set_control(worker.control, AUTH, "paused")
    with c.ledger(worker) as book:
        c.settle(worker, book, reservation, dict(exit_code=0, card_hours=0))
        assert reservation["job"]["fingerprint"] in book["done"] and book["stop"] is None


@pytest.mark.parametrize("fault", ["missing", "torn", "other_approval"])
def test_campaign_bad_control_pauses_without_terminal_stop(worker, fault):
    """开跑后读坏状态文件只挡新任务，不在账本里写终态；文件恢复后自动继续，不需要人去重置。"""
    if fault == "missing":
        worker.control.unlink()
    if fault == "torn":
        worker.control.write_bytes(b'{"authorization_sha256":"' + AUTH.encode()[:10])
    if fault == "other_approval":
        set_control(worker.control, "d" * 64)
    with c.ledger(worker) as book:
        assert c.claim(worker, book) is None
        assert book["stop"] is None and not book["pending"] and "registration" not in book
    set_control(worker.control, AUTH, "active")
    with c.ledger(worker) as book:
        assert c.claim(worker, book) and book["stop"] is None


def test_campaign_revoke_is_final(worker):
    set_control(worker.control, AUTH, "revoked")
    with c.ledger(worker) as book:
        assert c.claim(worker, book) is None and book["stop"] == "revoked"
    set_control(worker.control, AUTH, "active")
    with c.ledger(worker) as book:
        assert c.claim(worker, book) is None and book["stop"] == "revoked"
    result = c.run({}, type("Args", (), dict(preflight=False))())
    assert result["state"] == "stopped" and result["reason"] == "revoked" and not worker.logs
