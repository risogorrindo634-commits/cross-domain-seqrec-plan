"""03§4.2：在隔离进程中模拟非正常退出，以及双端切换时的拒绝路径。"""

import subprocess
import sys
from pathlib import Path

import pytest

from continuity_fixture import change, charge, example, setup, verify
from launcher import campaign, dispatch
from launcher.core import LaunchError
from launcher.mandate import current, sha
from rsi.schema import Blocked, digest, read


@pytest.mark.parametrize("point", ["intent", "chain", "snapshot", "torn", "conflict", "signature"])
def test_recover(tmp_path, point):
    stage = point if point in ("intent", "snapshot") else "chain"
    command = [sys.executable, "-c", "import sys;sys.path.insert(0,'tests');from continuity_fixture import main;main()",
               "--stage", stage, "--out", str(tmp_path)]
    assert subprocess.run(command, cwd=Path(__file__).resolve().parents[1]).returncode == 86
    chain = tmp_path/"A/state/campaign.lock"
    if point == "torn":
        chain.write_bytes(chain.read_bytes()[:-100])
    if point == "conflict":
        chain.write_bytes(chain.read_bytes()[:-10]+b"x")
    if point == "signature":
        path = chain.with_suffix(".next")
        path.write_bytes(path.read_bytes().replace(b'"offset":', b'"offset":1'))
    if point in ("conflict", "signature"):
        before = chain.read_bytes()
        with pytest.raises(Blocked):
            verify(tmp_path)
        assert chain.read_bytes() == before
    else:
        verify(tmp_path)


def test_rollover(tmp_path, monkeypatch):
    monkeypatch.setattr("launcher.intake._trusted", lambda p: p.read_bytes())
    root = tmp_path.resolve()
    control = root/"synthetic"
    a = example()
    change(control, a, "register")
    ctx = setup(root, a, True)
    ctx.pin = control/"active"
    with campaign.ledger(ctx, single=True) as (book, commit):
        commit()
        charge(ctx, book)
        commit()
        with pytest.raises(BlockingIOError):
            dispatch._close(ctx)
    # 直接停进程、原账重开，没有暂停、恢复审批。
    with campaign.ledger(ctx, single=True) as (book, commit):
        assert book["trials"] == 1
    name = dispatch._close(ctx)["receipt"]
    closing = dispatch._message(ctx, name)
    assert closing == read(ctx.paths["inbox"]/(name+".json"))
    assert closing["snapshot"] == digest(book)
    b = example("B", closing["totals"])
    assert closing["totals"] == dict(rounds=1, trials=1, card_hours=.01, queries=2)
    with pytest.raises(LaunchError):
        change(control, b, "advance", dict(closing, generation="0"*64))
    change(control, b, "advance", closing, stage=True)
    with pytest.raises(LaunchError):
        current(ctx.pin, sha(a))
    change(control, b, "advance", closing)
    assert current(ctx.pin, sha(b), b)
    with pytest.raises(LaunchError):
        current(ctx.pin, sha(a))
    nxt = setup(root, b, True)
    with campaign.ledger(nxt, single=True) as (book, commit):
        charge(nxt, book)
        commit()
        assert (book["trials"], book["hours"], book["queries"]) == (2, .02, 4)


def test_pending_on_restart(tmp_path, monkeypatch):
    monkeypatch.setattr("launcher.intake._trusted", lambda p: p.read_bytes())
    root = tmp_path.resolve()
    a = example()
    change(root/"synthetic", a, "register")
    ctx = setup(root, a, True)
    ctx.pin = root/"synthetic/active"
    with campaign.ledger(ctx, single=True) as (book, commit):
        reservation = campaign.claim(ctx, book)
        commit()
    with pytest.raises(Blocked, match="尚未完成核账"):
        dispatch._close(ctx)
    with campaign.ledger(ctx, single=True) as (book, commit):
        assert list(book["pending"].values()) == [reservation]
        assert book["trials"] == 1 and campaign.claim(ctx, book) is None
        campaign.settle(ctx, book, reservation, dict(card_hours=.01, exit_code=0))
        commit()
    assert dispatch._close(ctx)["state"] == "closed"
