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


def test_window_matrix_keeps_recipes_and_compares_one_change(monkeypatch):
    from pathlib import Path
    from doc.pwm import pilot
    from launcher import device_pool, pwm_training
    from rsi import pwm_pilot, schema

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(pwm_pilot, "proposal", lambda code: pwm_pilot.window_proposal(code/"recipes"))
    plan = pwm_training.proposal(root)
    note = pilot.proposal(root/"recipes", windows=True)
    old = pwm_pilot.grouping_proposal(root/"recipes")
    assert all(note["protocol"][k] == plan[k] for k in ("goal", "classes"))
    assert note["pilot"]["trials"] == 24 and not note["pilot"]["test_queries"]
    assert not note["training_authorized"] and not note["registrable"]
    assert device_pool.plan_family(plan) == device_pool.plan_family(old)
    assert device_pool.workload(plan) != device_pool.workload(old)
    assert device_pool.job_hours(plan, 7199) == 48
    pair = plan["pair"]
    assert list(pair) == plan["classes"]["order"] == [
        "joint_E", "joint_J", "pwm_delta4", pwm_pilot.WINDOW_PARENT,
        "pwm_level4", "pwm_relative4", "pwm_delta1", "pwm_level1"]
    for k in ("joint_E", "joint_J", pwm_pilot.WINDOW_PARENT):
        assert pair[k] == old["pair"][k]
    assert len({schema.digest({k: v[k] for k in ("train", "model")}) for v in pair.values()}) == 8
    assert all(raw["train"] == old["pair"]["joint_E"]["train"] for raw in pair.values())
    contrasts = plan["classes"]["contrasts"]
    for k, key in (("change_four", "pwm_window"), ("change_one", "pwm_window"),
                   ("span_delta", "pwm_span"), ("span_level", "pwm_span"), ("relative", "pwm_window")):
        a, b = contrasts[k]
        base, case = pair[a]["model"], pair[b]["model"]
        assert set(base) == set(case) and {n for n in base if base[n] != case[n]} == {key}
        assert note["shapes"][a]["parameters"] == note["shapes"][b]["parameters"] == 115769
        assert not base["use_shortcut"] and base["pwm_causal"]


def test_window_interaction_uses_the_same_seed():
    from pathlib import Path
    from doc.pwm.bridge_review import _paired, review
    from doc.pwm.bridge_probe import probe
    from rsi import pwm_pilot, schema

    root = Path(__file__).resolve().parents[1]
    plan = pwm_pilot.window_proposal(root/"recipes")
    values = {(a, s): dict(val_auc=.5, val_ap=.5) for a in plan["pair"] for s in (17, 29, 43)}
    values["pwm_delta4", 17]["val_auc"] = .6
    values["pwm_delta1", 29]["val_auc"] = .7
    values["pwm_level4", 43]["val_ap"] = .4
    values["pwm_level1", 17]["val_ap"] = .6
    pairs = _paired(values, plan["classes"]["contrasts"], (17, 29, 43))
    assert "history_interaction" not in pairs
    assert pairs["span_interaction"]["val_auc"]["per_seed"] == pytest.approx([.1, -.2, 0])
    assert pairs["span_interaction"]["val_ap"]["per_seed"] == pytest.approx([.1, 0, .1])
    with pytest.raises(schema.Blocked, match="一次"):
        review(root, [], grouping=True, windows=True)
    with pytest.raises(schema.Blocked, match="一次"):
        probe(root/"recipes", "pwm_level4", grouping=True, windows=True)
