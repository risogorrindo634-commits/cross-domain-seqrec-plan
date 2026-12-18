"""03§4.2@1.2：研究负责人的暂停与撤销。

平时无文件即照常；`paused` 只停发、删掉即恢复；`revoked` 记进签名原件，不可恢复。
标记须与审批原件同等只读投递，执行账号自己写的标记不算数。
"""

import pytest

from launcher import campaign as c, control, core, round_service
from test_independent_service import case
from test_m9_campaign import worker


def mark(ctx, name, present=True):
    path = ctx.approval.parent / name
    if present:
        path.write_bytes(b"")
    else:
        path.unlink()


# ---- 标记本身 ----

def test_no_marker_means_active(tmp_path):
    assert control.state(tmp_path / "approval.json") == "active"


def test_revoked_wins_over_paused(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "_trusted", lambda p: True)
    for name in ("paused", "revoked"):
        (tmp_path / name).write_bytes(b"")
    assert control.state(tmp_path / "approval.json") == "revoked"


@pytest.mark.parametrize("name", ["paused", "revoked"])
def test_executor_written_marker_is_refused(tmp_path, name):
    """执行账号自己能写或自己拥有的标记不算部署方投递（root 下同样可写，同样拒绝）。"""
    (tmp_path / name).write_bytes(b"")
    with pytest.raises(core.LaunchError, match="同等只读投递"):
        control.state(tmp_path / "approval.json")


def test_symlink_marker_is_refused(tmp_path, monkeypatch):
    target = tmp_path / "elsewhere"
    target.write_bytes(b"")
    (tmp_path / "revoked").symlink_to(target)
    with pytest.raises(core.LaunchError):
        control.state(tmp_path / "approval.json")


# ---- 单轮执行端 ----

def test_single_round_pause_resume_revoke(case):
    files = lambda: sorted(p.name for p in case.paths["state"].iterdir())
    before = files()
    mark(case, "paused")
    assert round_service._step(case) == dict(state="paused")
    assert files() == before
    mark(case, "paused", present=False)
    assert round_service._step(case)["state"] != "paused"
    mark(case, "revoked")
    assert round_service._step(case) == dict(state="stopped", reason="revoked")
    assert "revoked.json" in files()
    # 撤销不可恢复：删掉标记也不再发起。
    mark(case, "revoked", present=False)
    assert round_service._step(case) == dict(state="stopped", reason="revoked")


def test_single_round_untrusted_marker_writes_nothing(case, monkeypatch):
    monkeypatch.setattr(control, "_trusted", lambda p: False)
    before = sorted(p.name for p in case.paths["state"].iterdir())
    mark(case, "revoked")
    with pytest.raises(core.LaunchError):
        round_service._step(case)
    assert sorted(p.name for p in case.paths["state"].iterdir()) == before


# ---- 连续执行端 ----

def test_campaign_pause_issues_nothing_then_resumes(worker):
    mark(worker, "paused")
    with c.ledger(worker) as book:
        assert c.claim(worker, book) is None
        assert book["stop"] is None and not book["pending"] and "registration" not in book
    mark(worker, "paused", present=False)
    with c.ledger(worker) as book:
        reservation = c.claim(worker, book)
    assert reservation and reservation["job"]["fingerprint"] in book["pending"]


def test_campaign_pause_keeps_in_flight_settlement(worker):
    with c.ledger(worker) as book:
        reservation = c.claim(worker, book)
    mark(worker, "paused")
    with c.ledger(worker) as book:
        c.settle(worker, book, reservation, dict(exit_code=0, card_hours=0))
        assert reservation["job"]["fingerprint"] in book["done"] and book["stop"] is None


def test_campaign_untrusted_marker_pauses_without_terminal_stop(worker, monkeypatch):
    """伪造的撤销标记只挡新任务，不在账本里写终态；移走后自动继续，不需要人去重置。"""
    monkeypatch.setattr(control, "_trusted", lambda p: False)
    mark(worker, "revoked")
    with c.ledger(worker) as book:
        assert c.claim(worker, book) is None
        assert book["stop"] is None and not book["pending"] and "registration" not in book
    mark(worker, "revoked", present=False)
    with c.ledger(worker) as book:
        assert c.claim(worker, book) and book["stop"] is None


def test_campaign_revoke_is_final(worker):
    mark(worker, "revoked")
    with c.ledger(worker) as book:
        assert c.claim(worker, book) is None and book["stop"] == "revoked"
    mark(worker, "revoked", present=False)
    with c.ledger(worker) as book:
        assert c.claim(worker, book) is None and book["stop"] == "revoked"
    result = c.run({}, type("Args", (), dict(preflight=False))())
    assert result["state"] == "stopped" and result["reason"] == "revoked" and not worker.logs
