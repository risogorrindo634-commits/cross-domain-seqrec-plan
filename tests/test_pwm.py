"""PWM 的信息边界与可辨识对照（01 §6、§9、§10，03 §1、§3，04 §2）。"""
from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch", reason="03 §2：PWM 需要张量运算")

from model.columns import ColumnPlan
from model.config import ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_init, load_weights, save_model
from test_model_m4 import FINGERPRINT, make_batch, make_plan


def _plan(**kwargs):
    plan = make_plan(n_hist=2, **kwargs)
    return replace(plan, hist_reveal_lags=(1, 3))


def _net(plan=None, **changes):
    plan = _plan() if plan is None else plan
    cfg = replace(ModelConfig(d_model=16, d_col=4, n_heads=2, pwm="factored"), **changes)
    torch.manual_seed(17)
    model = PanelNet(cfg, FINGERPRINT, plan=plan)
    # 01 §9：冻结独立训练批的统计量。反例只能改传给前向的输入。
    train = make_batch(plan, seed=137, absent=False)
    train = train._replace(numeric=model.numeric_columns(train.numeric))
    model.norm.fit_from_batches([train])
    model.norm.fit_bins_from_batches([train])
    return model.eval()


def _states(net, batch):
    return net.body(net.input_stage(batch))


@pytest.mark.parametrize("bridge", ["block", "factored", "local"])
@pytest.mark.parametrize("enc_layers", [0, 2])
@pytest.mark.parametrize("state", [True, False])
def test_future_values_have_no_path_to_prefix(bridge, enc_layers, state):
    net = _net(pwm=bridge, enc_layers=enc_layers, pwm_state=state, column_chunks=4)
    batch = make_batch(net.plan, absent=False)
    x = batch.numeric.clone().requires_grad_()
    states = _states(net, batch._replace(numeric=x))
    changed = {}
    for key in ("numeric", "enum", "hist_value", "hist_known", "present"):
        z = getattr(batch, key).clone()
        z[:, 3:] = 0
        changed[key] = z
    other = _states(net, batch._replace(**changed))
    torch.testing.assert_close(states[:, :3], other[:, :3], atol=0, rtol=0)
    assert not torch.equal(states[:, 3:], other[:, 3:])
    states[:, 2, 0].sum().backward()
    assert x.grad[:, 3:].count_nonzero() == 0
    assert x.grad[:, 2].abs().sum() > 0
    if bridge == "local" and enc_layers == 0:
        assert x.grad[:, :2].count_nonzero() == 0
    else:
        assert x.grad[:, :2].abs().sum() > 0


@pytest.mark.parametrize("bridge", ["factored", "block"])
def test_symmetric_ablation_can_use_last_period(bridge):
    net = _net(pwm=bridge, pwm_causal=False)
    batch = make_batch(net.plan, absent=False)
    x = batch.numeric.clone()
    x[:, -1] += 10
    assert not torch.equal(_states(net, batch)[:, 0], _states(net, batch._replace(numeric=x))[:, 0])


def test_history_waits_for_revelation_even_on_silent_periods():
    net = _net()
    batch = make_batch(net.plan, absent=False)
    zero = torch.zeros_like(batch.hist_value)
    base = batch._replace(hist_value=zero, hist_known=zero, present=torch.zeros_like(batch.present),
                          numeric=torch.zeros_like(batch.numeric))
    original = _states(net, base)
    assert torch.isfinite(net(base)).all()
    hidden = zero.clone().fill_(float("nan"))
    torch.testing.assert_close(_states(net, base._replace(hist_value=hidden)), original)
    for j, lag in enumerate(net.plan.hist_reveal_lags):
        known = zero.clone()
        known[:, 1, j] = 1
        negative = _states(net, base._replace(hist_known=known))
        positive = _states(net, base._replace(hist_known=known, hist_value=known))
        t = 1 + lag
        for state in (negative, positive):
            torch.testing.assert_close(state[:, :t], original[:, :t], atol=0, rtol=0)
            assert not torch.equal(state[:, t], original[:, t])
        assert not torch.equal(negative[:, t], positive[:, t])
        # 超出锚点才揭晓的值，即使被错误标为已知，也不能改变预测。
        known = zero.clone()
        known[:, -1, j] = 1
        torch.testing.assert_close(net(base), net(base._replace(hist_known=known, hist_value=known)))


def test_silence_is_not_observed_zero_or_unknown_enum():
    net = _net()
    batch = make_batch(net.plan, absent=False)
    empty = batch._replace(numeric=torch.zeros_like(batch.numeric), enum=torch.zeros_like(batch.enum),
                           hist_known=torch.zeros_like(batch.hist_known))
    missing = empty._replace(enum=empty.enum + torch.tensor(net.plan.enum_n_values))
    silent = missing._replace(present=torch.zeros_like(batch.present))
    for x in (empty, missing, silent):
        assert torch.isfinite(_states(net, x)).all()
        assert torch.isfinite(net(x)).all()
    assert not torch.equal(net.input_stage(missing), net.input_stage(silent))
    assert not torch.equal(net.input_stage(missing), net.input_stage(empty))
    # 缺席位置的枚举和数值占位符没有信息。
    torch.testing.assert_close(net(silent), net(batch._replace(present=silent.present,
                                                               hist_known=silent.hist_known)))
    torch.testing.assert_close(net(batch), net(batch._replace(label=None)))


@pytest.mark.parametrize("grouping", ["single", "balanced", "semantic"])
def test_reordered_inputs_rebuild_map_and_reload(tmp_path, grouping):
    plan = _plan()
    batch = make_batch(plan)
    reordered = replace(plan, **{key: tuple(reversed(getattr(plan, key))) for key in (
        "numeric", "enum", "hist", "enum_n_values", "numeric_group_ids", "enum_group_ids",
        "hist_group_ids", "hist_reveal_lags")})
    other = batch._replace(**{k: getattr(batch, k).flip(2) for k in
                              ("numeric", "enum", "hist_known", "hist_value")})
    model = _net(plan, pwm_grouping=grouping)
    before = model(batch)
    save_model(model, tmp_path)
    assert ColumnPlan.from_json(plan.to_json()) == plan
    assert ModelConfig.from_json(model.cfg.to_json()) == model.cfg
    rebuilt = PanelNet(model.cfg, FINGERPRINT, plan=reordered).eval()
    assert rebuilt.mix.audit() == model.mix.audit()
    load_weights(rebuilt, tmp_path)
    torch.testing.assert_close(before, rebuilt(other), rtol=0, atol=0)
    # 如果张量并没有跟着列定义一起换位，这个反例确实能检出错接。
    assert not torch.equal(before, rebuilt(batch))
    assert not model.param_counts().get("(未分组)")
    assert model.mix.groups == (1 if grouping == "single" else 2)
    if grouping == "balanced":
        assert model.mix.counts.max() - model.mix.counts.min() <= 1


def test_same_shape_different_meaning_rejected(tmp_path):
    plan = _plan()
    model = _net()
    save_model(model, tmp_path)
    for new in (_net(replace(plan, hist_reveal_lags=(2, 3))), _net(pwm_grouping="balanced"),
                _net(pwm_causal=False), _net(pwm="block"), _net(replace(plan, hist=("a", "b")))):
        with pytest.raises(ModelError, match="结构"):
            load_weights(new, tmp_path)
    with pytest.raises(ModelError, match="继承"):
        load_init(model, tmp_path)
    with pytest.raises(ModelError, match="继承"):
        load_init(_net(pwm="off"), tmp_path)
    for lag in ((), (1,), (-1, 2), (True, 1), (None, 1)):
        with pytest.raises(ModelError, match="揭晓"):
            _net(replace(plan, hist_reveal_lags=lag))
    with pytest.raises(ModelError, match="标识"):
        _net(replace(plan, hist=("x", "x")))

@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("recompute", [False, True])
def test_chunk_gradients_and_device_arithmetic(monkeypatch, matrix, recompute):
    from model import column_ops

    plan = _plan(n_numeric=11)
    batch = make_batch(plan)
    full = _net(plan)
    chunked = _net(plan, column_chunks=7, recompute_chunks=recompute)
    ref = full(batch)
    ref.sum().backward()
    monkeypatch.setattr(column_ops, "_use_matrix", lambda value: matrix)
    actual = chunked(batch)
    actual.sum().backward()
    torch.testing.assert_close(ref, actual, atol=3e-6, rtol=1e-5)
    for (name, x), (other, y) in zip(full.named_parameters(), chunked.named_parameters(), strict=True):
        assert name == other
        torch.testing.assert_close(x.grad, y.grad, atol=1e-5, rtol=1e-4, msg=name)
    for p in (chunked.enc.ple, chunked.enc.temporal, chunked.body.blocks[0].field,
              chunked.body.blocks[0].bridge, chunked.head, chunked.skip):
        assert sum(float(v.grad.abs().sum()) for v in p.parameters() if v.grad is not None) > 0
    assert chunked.body.state.grad.abs().sum() > 0


def test_wide_panel_has_no_full_field_attention(monkeypatch):
    # 通用小样例枚举从 100 开始编号，放宽到 700 列时要避开数值列的标识。
    plan = replace(_plan(n_numeric=696, n_periods=12), enum=("c_696", "c_697"))
    model = _net(plan, column_chunks=11, recompute_chunks=True)
    batch = make_batch(plan)
    widths = []
    original = model.enc.tokens

    def seen(*args):
        result = original(*args)
        widths.append(result.shape[2])
        return result

    monkeypatch.setattr(model.enc, "tokens", seen)
    y = model(batch)
    y.sum().backward()
    assert torch.isfinite(y).all() and max(widths) <= 64 and len(widths) >= 11
    assert model.body.blocked.shape == (12, 12)
    assert model.input_stage(batch).shape == (5, 12, 2, 16)
    assert model.memory_estimate(5)["encoded_tokens"] == 700


def test_structure_switches_and_block_mask():
    block = _net(pwm="block")
    factored = _net()
    local = _net(pwm="local")
    single = _net(pwm_grouping="single")
    assert len({m.n_params for m in (block, factored, single, local)}) == 1
    index = torch.arange(block.n_periods * 3) // 3
    assert torch.equal(block.body.blocked, index[:, None] < index[None, :])
    assert block.body.cost(5)["score_bytes_per_layer"] > factored.body.cost(5)["score_bytes_per_layer"]
    assert block.body.cost(5)["body_macs_per_user"] > factored.body.cost(5)["body_macs_per_user"]
    states = [_states(m, make_batch(m.plan)) for m in (block, factored, single, local)]
    for a, x in enumerate(states):
        for y in states[:a]:
            assert not torch.equal(x, y)
    ablated = _net(pwm_state=False, use_shortcut=False, enc_layers=0, n_bins=0)
    assert ablated.skip is None and ablated.body.state is None and ablated.enc.temporal.n_layers == 0
    assert torch.isfinite(ablated(make_batch(ablated.plan))).all()
    assert not any(k.startswith("pwm") for k in ModelConfig().to_json())
    assert "hist_reveal_lags" not in make_plan().to_json()


@pytest.mark.parametrize("patch", [
    {"pwm": "other"}, {"pwm_causal": "false"}, {"pwm_state": 1}, {"pwm_grouping": "learned"},
    {"pwm": "off", "pwm_state": False}, {"pwm": "local", "pwm_causal": False, "enc_layers": 0},
    {"n_heads": 0}, {"n_layers": 0}, {"column_chunks": 0}, {"enc_layers": -1},
    {"input_layer": "projection"}, {"moe": True}, {"activity": "qualified"}, {"hinge": True},
    {"tasks": ["a", "b"]}, {"behavior": "interval"}, {"ordinal": "mass"}, {"residual": "gated"},
])
def test_unregistered_combinations(patch):
    with pytest.raises(ConfigError, match="§"):
        ModelConfig.from_json({"pwm": "factored", **patch})


@pytest.mark.parametrize("train", [{"forecast_weight": 0.1}, {"pretrain_epochs": 1},
                                   {"init_groups": ["body"]}, {"aux_weight": 1}])
def test_pretraining_and_extra_targets_are_not_available(train):
    with pytest.raises(ConfigError, match="PWM"):
        parse_recipe({"model": {"pwm": "factored"}, "train": train}, path=None)
