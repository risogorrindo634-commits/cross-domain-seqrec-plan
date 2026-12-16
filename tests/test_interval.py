"""时距边界、宽整数、跨周隔离、掩码与冻结权重的反例。"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from adapters.interval import check, counts
from panel_io.repertoire import INTERVAL_WIDTH, WIDTH


def example():
    # 首条、同秒、比当前曲短六秒、±5 秒边界、长六秒、新段、跨周和换用户。
    t = np.array([0, 0, 4, 9, 24, 40, 1840, 604801, 8])
    return [
        np.array([2] * 8 + [3]), np.array([0] * 7 + [1, 2]), t, np.full(9, 10),
        np.full(9, 100), np.ones(9),
    ]


def test_boundaries():
    result = counts(*example(), 4)
    check(result, np.array([7, 1, 1, 0]), np.array([7, 1, 1, 0]), np.array([2, 1, 1, 0]))
    with pytest.raises(ValueError, match="01 §6"):
        check(result, np.array([7, 1, 1, 0]), np.array([7, 1, 1, 0]),
              np.array([2, 1, 1, 0]), organic_qualified=np.zeros(4))
    values = result.reshape(4, 5, 6)
    assert values[0, :, 0].tolist() == [2, 1, 1, 2, 1]
    assert values[0, :, 5].tolist() == [0, 1, 1, 2, 1]
    assert np.array_equal(values[1, 0], [1, 1, 1, 1, 0, 0])
    assert np.array_equal(values[1], values[2]) and not values[3].any()
    assert not counts(*(v[:0] for v in example()), 3).any()
    # 原始窄整型相乘会回绕。第二次收听超过 100%，不能截断到曲长。
    a = example()
    a[3] = a[3].astype(np.uint16)
    a[4] = a[4].astype(np.uint16)
    a[3][2], a[4][2] = 512, 128
    a[3][3], a[4][3] = 10, 200
    a[4][1] = 0
    b = counts(*a, 4).reshape(4, 5, 6)
    assert b[0, 1].tolist() == [1, 0, 0, 0, 1, 1]
    assert b[0, 2].tolist() == [2, 2, 2, 2, 0, 1]


@pytest.mark.parametrize("i,j,v", [
    (0, 3, 1), (1, 1, 1), (1, 7, 0), (2, 4, 1), (2, 7, 20 * 604800),
    (2, 1, -1), (4, 0, -10), (3, 0, 0.5), (5, 0, 2), (4, 0, np.nan), (3, 0, 2**38),
])
def test_invalid(i, j, v):
    a = example()
    if i in (3, 4):
        a[i] = a[i].astype(float)
    a[i][j] = v
    with pytest.raises(ValueError, match="01 §"):
        counts(*a, 4)


@pytest.mark.parametrize("j,v", [(0, 3), (1, 1), (2, 4), (3, 3), (4, 1), (5, 1), (7, 0.5)])
def test_reject_tampering(j, v):
    x = counts(*example(), 4)
    x[0, j] = v
    with pytest.raises(ValueError, match="01 §6"):
        check(x, np.array([7, 1, 1, 0]), np.array([7, 1, 1, 0]), np.array([2, 1, 1, 0]))


def test_short_listens_and_actions():
    pa = pytest.importorskip("pyarrow")
    from adapters.yambda import summarize
    from panel_io.repertoire import INTERVAL_FIELDS

    batch = pa.table(dict(
        uid=[1] * 5, timestamp=[3, 7, 13, 13, 20 * 604800], item_id=[10] * 5,
        track_length_seconds=[10, None, 10, 10, 10], is_organic=[1, 0, 0, 1, 1],
        played_ratio_pct=[9, None, 100, 50, 70], event_type=["listen", "like", "listen", "listen", "listen"],
    ))
    x = summarize(batch, repertoire=True, interval=True)
    raw = x.select(INTERVAL_FIELDS).to_pandas().to_numpy().reshape(2, 5, 6)
    assert raw[0, 0].tolist() == [1, 0, 0, 0, 1, 0]
    assert raw[0, 3].tolist() == [1, 1, 0, 1, 0, 0]
    assert raw[0, 1].tolist() == [1, 1, 1, 0, 0, 1]
    assert not raw[1].any()
    with pytest.raises(ValueError, match="01 §3"):
        summarize(batch, interval=True)


def test_direct_recipes_without_torch():
    """03 §2：只读配置的检查不依赖训练后端。"""
    from model.config import load_recipe

    modes = {"DM": "masked", "DF": "fine", "DZ": "ties", "DB": "boundary",
             "DN": "count", "DQ": "qualified"}
    for arm, mode in modes.items():
        recipe = Path(__file__).parents[1] / "recipes" / f"joint_{arm}.json"
        assert load_recipe(recipe, tasks=("drop_50",)).model.direct == mode


def make(arm, *, column=False):
    import torch
    from model.columns import ColumnPlan
    from model.config import load_recipe
    from model.net import PanelNet

    torch.manual_seed(17)
    recipe = Path(__file__).parents[1] / "recipes" / f"joint_{arm}.json"
    cfg = load_recipe(recipe, tasks=("drop_50",)).model
    if column:
        cfg = replace(cfg, input_layer="columns", hinge=False, use_shortcut=True, n_bins=0)
    plan = ColumnPlan(numeric=tuple(f"c_{i:03}" for i in range(INTERVAL_WIDTH)),
                      numeric_group_ids=(0,) * INTERVAL_WIDTH, n_periods=12)
    return PanelNet(cfg, "时距", plan=plan).eval()


@pytest.mark.parametrize("arm", ["DF", "DM", "DZ", "DB", "DN", "DQ"])
def test_network(tmp_path, arm):
    torch = pytest.importorskip("torch")
    from model.net import load_weights, save_model
    from test_repertoire_net import make as parent, sample

    b = sample()
    net = make(arm)
    assert (net.direct is None) == (arm == "DM")
    raw = torch.randint(1, 40, (7, 12, 5, 6)).float()

    def full(z):
        return b._replace(numeric=torch.cat((b.numeric, z.flatten(2).log1p()), 2))

    x = full(raw)
    assert torch.equal(net(x), parent("TH")(b))
    assert not net.param_counts().get("(未分组)", 0)
    if net.direct is not None:
        torch.nn.init.normal_(net.direct.readout[-1].weight)
        net(x).sum().backward()
        assert net.direct.group[0].weight.grad.abs().sum() > 0
    for field, ignored in ((0, ()), (1, ("DN",)), (2, ("DN", "DQ"))):
        y = raw.clone()
        y[..., field] = 0
        assert torch.equal(net(x), net(full(y))) == (arm == "DM" or arm in ignored)
    for start, ignored in ((1, ("DB",)), (2, ("DB", "DZ"))):
        y = raw.clone()
        y[:, :, start:] = raw[:, :, start:].flip(2)
        assert torch.equal(net(x), net(full(y))) == (arm == "DM" or arm in ignored)
    save_model(net, tmp_path)
    other = make(arm)
    load_weights(other, tmp_path)
    assert torch.equal(net(x), other(x))


def test_column_mask_and_layout(tmp_path):
    torch = pytest.importorskip("torch")
    from model.config import ConfigError, load_recipe
    from model.errors import ModelError
    from test_repertoire_net import sample

    b = sample()
    x = b._replace(numeric=torch.cat((b.numeric, torch.rand(7, 12, INTERVAL_WIDTH - WIDTH)), 2))
    z = b._replace(numeric=torch.cat((b.numeric, torch.zeros(7, 12, INTERVAL_WIDTH - WIDTH)), 2))
    for arm in ("DF", "DM"):
        net = make(arm, column=True)
        if net.direct is not None:
            torch.nn.init.normal_(net.direct.readout[-1].weight)
        assert torch.equal(net.shortcut(x), net.shortcut(z))
        assert torch.equal(net(x), net(z)) == (arm == "DM")
    with pytest.raises(ModelError, match="01 §3"):
        make("DF").direct(b.numeric, b.present)
    data = json.loads((Path(__file__).parents[1] / "recipes/joint_DF.json").read_text())
    path = tmp_path / "invalid.json"
    for diff in (dict(ordinal="off"), dict(repertoire="baseline"), dict(direct="baseline")):
        path.write_text(json.dumps(dict(data, model=dict(data["model"], **diff))))
        with pytest.raises(ConfigError, match="01 §3"):
            load_recipe(path, tasks=("drop_50",))
