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
        for _ in range(2):
            pause = change(control, a, "pause")
            dispatch._tick(ctx, book, commit)
            name = "closing-"+digest(pause)
            closing = dispatch._message(ctx, name)
            assert closing == read(ctx.paths["inbox"]/(name+".json"))
            assert closing["snapshot"] == digest(book)
            b = example("B", closing["totals"])
            if not _:
                stale = closing
                change(control, a, "resume")
    assert closing["totals"] == dict(rounds=1, trials=1, card_hours=.01, queries=2)
    with pytest.raises(LaunchError):
        change(control, b, "advance", stale)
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
    change(control, b, "revoke", stage=True)
    with pytest.raises(LaunchError):
        current(ctx.pin, sha(b))
    with pytest.raises(LaunchError):
        change(control, b, "pause")
    (control/"revoked").touch()
    change(control, b, "revoke")
    with pytest.raises(LaunchError):
        current(ctx.pin, sha(b))


def test_revoke_two_nodes(tmp_path, monkeypatch):
    """先让一个端点暂时落后，核对预写屏障与真实工作入口拒绝旧票。"""
    monkeypatch.setattr("launcher.intake._trusted", lambda p: p.read_bytes())
    record = example()
    roots = [tmp_path.resolve()/str(i) for i in range(2)]
    for root in roots:
        root.mkdir()
        control = root/"synthetic"
        change(control, record, "register")
    events = []
    for i, root in enumerate(roots):
        control = root/"synthetic"
        assert current(control/"active", sha(record))
        events.append(change(control, record, "revoke", stage=True))
        with pytest.raises(LaunchError):
            current(control/"active", sha(record))
        if i == 0:
            assert current(roots[1]/"synthetic/active", sha(record))
    assert events[0] == events[1]
    for root in roots:
        control = root/"synthetic"
        change(control, record, "revoke")
        ctx = setup(root, record, True)
        ctx.pin = control/"active"
        ctx.backend = "cpu"
        ctx.worker = dict(host="fixture", slot="cpu")
        ctx.tune["jobs"][0]["backend"] = "cpu"
        with campaign.ledger(ctx, single=True) as (book, commit):
            r = campaign.claim(ctx, book)
            commit()
            grant = dict(reservation=r, pair=book["proposal"]["pair"])
            dispatch.service._signed(ctx, "grant-"+r["ticket"], grant)
            with pytest.raises(LaunchError, match="授权"):
                dispatch._execute(ctx, r["ticket"], dispatch._message(ctx, "grant-"+r["ticket"]))
            assert dispatch._message(ctx, "decision-"+r["ticket"]) is None
