"""纯网络候选的配对、平局与缺失值处理。"""

import pytest

from rsi.activity import SEEDS, choose


def test_choose_complete_and_paired():
    rows = {k: dict.fromkeys(SEEDS, 0.7) for k in "DCBA"}
    assert choose(rows) == "A"
    rows["C"][29] = 0.8
    assert choose(rows) == "C"
    rows["C"][17] = float("nan")
    with pytest.raises(ValueError):
        choose(rows)
    del rows["C"][17]
    with pytest.raises(ValueError):
        choose(rows)
    del rows["C"]
    with pytest.raises(ValueError):
        choose(rows)
