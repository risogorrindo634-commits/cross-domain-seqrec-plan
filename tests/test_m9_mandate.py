"""03§4.2：同一预算跨版本结转，撤销、回退和漏账反例。"""

from copy import deepcopy

import pytest

from launcher.core import LaunchError
from launcher.mandate import binding, current, initial, sha
from rsi.schema import read
from tools.mandate import apply


def example():
    return dict(schema_version="m9-campaign-v2",
                budget=dict(budget_id="research", prior_rounds=0, prior_trials=0, prior_card_hours=0,
                            prior_queries=0, goal_sha256="a"*64, classes_sha256="b"*64,
                            rounds=20, trials=144, card_hours=160, cards=16),
                template=dict(expires=4102444800, truth_sha256={}, catalog_sha256="c"*64),
                workers=[dict(host="alpha")])


def change(root, record, action, closing=None):
    path = root / "active"
    previous = read(path) if path.exists() else None
    instruction = dict(authorization=sha(record), action=action, scope=binding(record),
                       previous=sha(previous), receipt=sha(closing))
    return apply(root, record, instruction, closing)


def register(base, record):
    root = base / record["budget"]["budget_id"]
    root.mkdir(mode=0o755, parents=True)
    change(root, record, "register")
    return root / "active"


@pytest.mark.parametrize("attack", ["increase", "unsettled", "reset", "rollback", "reopen", "expired", "none"])
def test_mandate(tmp_path, monkeypatch, attack):
    monkeypatch.setattr("launcher.intake._trusted", lambda p: p.read_bytes())
    record = example()
    pin = register(tmp_path.resolve(), record)
    first = pin.read_bytes()
    assert current(pin, sha(record), record)
    with pytest.raises(LaunchError):
        change(pin.parent, record, "register")
    change(pin.parent, record, "pause")
    assert not current(pin, sha(record))
    change(pin.parent, record, "resume")
    change(pin.parent, record, "pause")
    nxt = deepcopy(record)
    nxt["budget"].update(prior_trials=30, prior_card_hours=1.5, prior_queries=6, prior_rounds=1)
    closing = dict(authorization=sha(record), closed=True, pending=0, totals=initial(nxt),
                   pause=sha(read(pin)), snapshot="f"*64)
    if attack == "increase":
        nxt["budget"]["cards"] += 1
    if attack == "unsettled":
        closing["pending"] = 1
    if attack == "reset":
        nxt["budget"]["prior_trials"] = 0
    if attack == "expired":
        nxt["template"]["expires"] = 10
    if attack in ("increase", "unsettled", "reset", "expired"):
        with pytest.raises(LaunchError):
            change(pin.parent, nxt, "advance", closing)
        return
    change(pin.parent, nxt, "advance", closing)
    assert current(pin, sha(nxt))
    with pytest.raises(LaunchError):
        current(pin, sha(record))
    if attack == "rollback":
        pin.chmod(0o600)
        pin.write_bytes(first)
        with pytest.raises(LaunchError):
            current(pin, sha(record))
        return
    change(pin.parent, nxt, "revoke")
    with pytest.raises(LaunchError):
        current(pin, sha(nxt))
    with pytest.raises(LaunchError):
        change(pin.parent, nxt, "resume")


def test_reserved_mapping_even_without_compute(tmp_path):
    from tools.slot_check import eligible
    root = tmp_path / "uda"
    root.mkdir()
    (root/"udevice").write_text("udevid 0 status 'ready, sia'\nudevid 1 status 'ready, sia'\n")
    (root/"namespace_node").write_text("ns_id 1 identify 0 root_tgid 1 dev_num 2\nlogic id\n0 0\n1 1\n"
                                      "ns_id 2 identify 0 root_tgid 99 dev_num 1\nlogic id\n0 1\n")
    assert eligible(tmp_path, 0)
    assert not eligible(tmp_path, 1) and not eligible(tmp_path, 2)
