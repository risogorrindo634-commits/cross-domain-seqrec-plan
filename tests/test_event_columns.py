"""交叉评审第二项。基础列可以参与分箱、列混合和线性捷径，扩展列只走声明的分支。"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from test_model_m4 import make_batch, make_plan

from model.config import ConfigError, load_recipe
from model.encoder import peak_token_bytes
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from panel_io.item_context import WIDTH as CONTEXT
from panel_io.listens import BASE, CARDINALITIES, NUMERIC
from panel_io.repertoire import WIDTH as REPERTOIRE
from panel_io.session import INTEREST, SUMMARY
from panel_io.session import WIDTH as SESSION

ARMS = (
    "context_H",
    "context_T",
    "listen_F",
    "listen_E",
    "listen_I",
    "listen_R",
    "session_I",
    "session_Q",
    "session_B",
    "session_T",
    "joint_TA",
    "joint_TH",
)


def columns(tmp_path, arm, **changes):
    raw = json.loads(
        (Path(__file__).parents[1] / "recipes" / f"{arm}.json").read_text()
    )
    raw["model"].update(
        input_layer="columns",
        n_bins=8,
        use_shortcut=True,
        hinge=False,
        column_chunks=3,
        n_layers=2,
        recompute_chunks=True,
    )
    raw["model"].update(changes)
    recipe = tmp_path / "columns.json"
    recipe.write_text(json.dumps(raw))
    return load_recipe(recipe, tasks=("drop_50",)).model


def layout(arm):
    values = ()
    if arm.startswith("listen"):
        width = NUMERIC
        values = CARDINALITIES
    elif arm.startswith("context"):
        width = BASE if arm == "context_H" else CONTEXT
    elif arm.startswith("session"):
        width = SESSION
    else:
        width = REPERTOIRE
    plan = make_plan(n_numeric=width, n_enum=len(values), n_hist=0, n_periods=12)
    enums = tuple(f"c_{width + i:03}" for i in range(len(values)))
    return replace(plan, enum=enums, enum_n_values=values)


def network(cfg, plan, batch):
    torch.manual_seed(123)
    net = PanelNet(cfg, "基础列与事件", plan=plan)
    net.norm.fit_from_batches(iter([batch]))
    net.norm.fit_bins_from_batches(iter([batch]))
    return net.eval()


@pytest.mark.parametrize("arm", ARMS)
def test_branches(arm, tmp_path):
    cfg = columns(tmp_path, arm)
    plan = layout(arm)
    batch = make_batch(plan)
    net = network(cfg, plan, batch)
    assert net.plan == plan and net.enc.plan.n_tokens == BASE == net.base_width
    assert net.enc.plan.n_hist == net.enc.plan.n_enum == 0
    assert net.enc.plan.numeric == plan.numeric[:BASE]
    assert net.skip.in_features == BASE + 1
    assert not net.param_counts().get("(未分组)", 0)
    stamp = net.memory_estimate(5)
    assert stamp["n_tokens"] == plan.n_tokens and stamp["encoded_tokens"] == BASE
    assert stamp["max_columns_per_chunk"] == 29
    assert stamp["token_bytes_per_chunk"] == peak_token_bytes(5, 12, BASE, cfg.d_col, 3)

    # 复听分支末层初始为零。显式给它非零读出，避免所有正例都因零权重假通过。
    if net.repertoire is not None:
        torch.nn.init.normal_(net.repertoire.readout[-1].weight, std=0.05)
    expected = net(batch)
    expected.sum().backward()
    assert (
        net.skip.weight.grad.abs().sum() > 0
        and net.enc.col_embedding.grad.abs().sum() > 0
    )
    assert torch.equal(expected, net(batch))
    if arm.startswith("context"):
        assert net.hierarchy.behavior.weight.grad.abs().sum() > 0
        if arm == "context_T":
            assert net.hierarchy.context.weight.grad.abs().sum() > 0
    if arm.startswith("session"):
        assert net.behavior.trend[0].weight.grad.abs().sum() > 0
        if arm in ("session_B", "session_T"):
            assert net.behavior.kernel.weight.grad.abs().sum() > 0
    if arm.startswith("listen"):
        assert net.listen_values.weight.grad.abs().sum() > 0
        if net.listens is not None:
            assert net.listens.signal.weight.grad.abs().sum() > 0
        if arm in ("listen_I", "listen_R"):
            assert net.listens.items.table.grad.abs().sum() > 0
        changed = batch._replace(enum=torch.zeros_like(batch.enum))
        assert torch.equal(expected, net(changed)) == (arm in ("listen_F", "listen_E"))
    if net.repertoire is not None:
        assert net.repertoire.readout[0].weight.grad.abs().sum() > 0

    # 负例不能只看捷径，必须扰动数据后比较整个网络。逐段验证未启用的细节也不会进入列混合。
    numeric = batch.numeric.clone()
    numeric[:, :, BASE:] = 0
    changed = batch._replace(numeric=numeric, enum=torch.zeros_like(batch.enum))
    assert torch.equal(net.shortcut(batch), net.shortcut(changed))
    assert torch.equal(expected, net(changed)) == (arm in ("joint_TA", "context_H"))
    if arm.startswith("session"):
        for start, ignore in (
            (BASE + INTEREST, ("session_I",)),
            (SUMMARY, ("session_I", "session_Q")),
        ):
            numeric = batch.numeric.clone()
            numeric[:, :, start:] = 0
            assert torch.equal(expected, net(batch._replace(numeric=numeric))) == (
                arm in ignore
            )
    save_model(net, tmp_path)
    other = network(cfg, plan, batch)
    load_weights(other, tmp_path)
    assert torch.equal(expected, other(batch))


@pytest.mark.parametrize("arm", ARMS)
def test_layout_and_recompute(arm, tmp_path):
    cfg = columns(tmp_path, arm, use_shortcut=False)
    plan = layout(arm)
    wrong = replace(plan, numeric=(*plan.numeric[:-1], "c_998"))
    with pytest.raises(ModelError, match="01 §3"):
        PanelNet(cfg, "末列被替换", plan=wrong)
    batch = make_batch(plan)
    net = network(cfg, plan, batch)
    plain = network(replace(cfg, column_chunks=1, recompute_chunks=False), plan, batch)
    assert net.skip is None
    torch.testing.assert_close(net(batch), plain(batch), rtol=1e-4, atol=1e-6)
    for model in (net, plain):
        model(batch).sum().backward()
    torch.testing.assert_close(
        net.enc.col_embedding.grad, plain.enc.col_embedding.grad, rtol=1e-4, atol=1e-6
    )


def test_slot_order_and_wrong_layout(tmp_path):
    plan = layout("listen_I")
    cfg = columns(tmp_path, "listen_I")
    with pytest.raises(ModelError, match="01 §6"):
        PanelNet(cfg, "排列错误", plan=replace(plan, enum=plan.enum[::-1]))
    with pytest.raises(ModelError, match="01 §3"):
        PanelNet(replace(cfg, hierarchy="context"), "冲突", plan=plan)
    with pytest.raises(ModelError, match="01 §3"):
        PanelNet(
            cfg,
            "历史标签混入",
            plan=replace(plan, hist=("h_000",), hist_group_ids=(0,)),
        )


@pytest.mark.parametrize(
    ("arm", "change"),
    [
        ("context_T", {"daily_encoder": True}),
        ("context_T", {"listen_mode": "flat"}),
        ("session_T", {"window_encoder": True}),
        ("session_T", {"hierarchy": "behavior"}),
        ("joint_TH", {"behavior": "quality"}),
        ("joint_TH", {"hinge": True}),
        ("listen_E", {"use_shortcut": "false"}),
        ("listen_R", {"activity": "off"}),
        ("listen_I", {"daily_encoder": True}),
        ("joint_TH", {"input_layer": "projection"}),
    ],
)
def test_guards(tmp_path, arm, change):
    with pytest.raises(ConfigError, match="0[13] §"):
        columns(tmp_path, arm, **change)
