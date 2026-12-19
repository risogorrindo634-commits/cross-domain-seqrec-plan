"""01 §6、§9、§10、04 §4：分窗的值、覆盖率、因果性和旧模型兼容性。"""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch", reason="03 §2：分窗反例使用模型依赖")

from doc.pwm.bridge_probe import _check
from model.config import ConfigError, ModelConfig
from model.errors import ModelError
from model.net import load_weights, save_model
from test_pwm import _net, _plan, _states, make_batch


@pytest.mark.parametrize("window", ("level", "delta", "relative"))
@pytest.mark.parametrize("span", (1, 4))
def test_observed_windows_match_explicit_prefixes(window, span):
    net = _net(_plan(n_periods=12), pwm_window=window, pwm_span=span)
    layer = net.mix.window
    x = torch.tensor([[1., 2., 9., -1., 4., 0., -2., 3., 8., 4., -9., 1.]])
    visible = torch.tensor([[1., 1., 0., 1., 1., 1., 0., 1., 0., 0., 0., 0.]])
    actual = layer.features(x.unsqueeze(-1), visible.unsqueeze(-1))
    assert torch.isfinite(actual).all()
    for t in range(x.shape[1]):
        def observed(end):
            seq = [float(x[0, i].clamp(-8, 8)) for i in range(max(0, end-span), end) if visible[0, i]]
            return sum(seq)/max(1, len(seq)), len(seq)/span

        a, na = observed(t+1)
        b, nb = observed(t+1-span)
        v = b
        if na and nb and window != "level":
            v = a-b if window == "delta" else (a-b)/(1 + abs(a) + abs(b))
        assert actual[0, t, 0].tolist() == pytest.approx([a, v, na, nb], abs=1e-6)
    empty = torch.zeros_like(visible).unsqueeze(-1)
    zeros = layer.features(empty, torch.ones_like(empty))
    missing = layer.features(x.unsqueeze(-1), empty)
    assert not missing.count_nonzero() and not zeros[..., :2].count_nonzero()
    assert zeros[..., 2:].sum() > 0
    assert torch.equal(layer.features((x * visible).unsqueeze(-1), visible.unsqueeze(-1)), actual)


@pytest.mark.parametrize("window", ("level", "delta", "relative"))
def test_added_path_is_zero_initially_and_sees_no_future(window):
    plan = _plan(n_numeric=7, n_periods=12)
    parent = _net(plan, pwm_state=False)
    net = _net(plan, pwm_state=False, pwm_window=window, pwm_span=4)
    assert net.n_params == parent.n_params + 4 * plan.n_numeric * net.cfg.d_col
    batch = make_batch(plan)
    torch.testing.assert_close(net(batch), parent(batch), rtol=0, atol=0)
    net(batch).sum().backward()
    grad = net.mix.window.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    # 零初始化本身就不读输入。非平凡权重下扰动未来，才能检出反向回绕。
    with torch.no_grad():
        net.mix.window.weight.normal_(std=.2)
    x = batch.numeric.clone().requires_grad_()
    prefix = _states(net, batch._replace(numeric=x))
    other, mask = batch.numeric.clone(), batch.present.clone()
    other[:, 7:] = 7 - other[:, 7:]
    mask[:, 7:] = 1 - mask[:, 7:]
    changed = _states(net, batch._replace(numeric=other, present=mask))
    torch.testing.assert_close(prefix[:, :7], changed[:, :7], rtol=0, atol=0)
    assert not torch.equal(prefix[:, 7:], changed[:, 7:])
    prefix[:, 6, 0].sum().backward()
    assert x.grad[:, 7:].count_nonzero() == 0 and x.grad[:, :7].abs().sum() > 0
    assert torch.isfinite(net(batch._replace(present=torch.zeros_like(mask)))).all()


@pytest.mark.parametrize("window", ("level", "delta", "relative"))
def test_window_chunks_positions_and_load_require_identical_mapping(tmp_path, window):
    cfg = dict(pwm_window=window, pwm_span=4, pwm_state=False)
    plan = _plan(n_numeric=11, n_periods=12)
    net = _net(plan, **cfg)
    with torch.no_grad():
        net.mix.window.weight.normal_(std=.2)
    other = _net(plan, **cfg, column_chunks=4, recompute_chunks=True)
    other.load_state_dict(net.state_dict())
    batch = make_batch(plan, absent=False)
    assert _check(net, other, batch)["body_history_visible"]
    save_model(net, tmp_path)
    rev = replace(plan, numeric=plan.numeric[::-1], numeric_group_ids=plan.numeric_group_ids[::-1])
    moved = _net(rev, **cfg)
    load_weights(moved, tmp_path)
    torch.testing.assert_close(net(batch), moved(batch._replace(numeric=batch.numeric.flip(2))), atol=0, rtol=0)
    for diff in (dict(pwm_span=1), dict(pwm_window="delta" if window != "delta" else "level")):
        with pytest.raises(ModelError, match="结构"):
            load_weights(_net(plan, **{**cfg, **diff}), tmp_path)


@pytest.mark.parametrize("bad", [
    dict(pwm_span=-1), dict(pwm_span=True), dict(pwm_span=1.5), dict(pwm_window="off"),
    dict(pwm_window="unknown"), dict(pwm_span=0), dict(pwm_causal=False),
    dict(pwm="off"), dict(pwm="block"), dict(pwm="local"),
])
def test_invalid_window_is_rejected(bad):
    settings = dict(pwm="factored", pwm_span=4, pwm_window="level")
    with pytest.raises(ConfigError, match="相邻分窗"):
        ModelConfig(**{**settings, **bad})


def test_windows_require_prior_history_and_numeric_input():
    assert "pwm_window" not in ModelConfig().to_json()
    assert "pwm_span" not in ModelConfig(pwm="factored").to_json()
    for plan in (_plan(n_periods=4), _plan(n_numeric=0)):
        with pytest.raises(ModelError, match="分窗对照"):
            _net(plan, pwm_span=4, pwm_window="delta")
