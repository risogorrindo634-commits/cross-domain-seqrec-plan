"""04 §2、§4：分离组均值传递与读出，保留原有令牌的可辨识对照。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：状态模型使用张量运算")

from doc.pwm import bridge_probe, pilot
from launcher import pwm_training
from model.config import ConfigError, ModelConfig
from model.errors import ModelError
from model.net import load_weights, save_model
from model.pwm import _state
from rsi import pwm_pilot, schema
from test_pwm import _net, _plan, _states, make_batch


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = pwm_pilot.variants()


def test_mean_excludes_retained_state_and_no_state_retains_last_group():
    x = torch.tensor([[[[1.], [7.], [40.]]]], requires_grad=True)
    assert _state(x, True, True).item() == 4
    assert _state(x, True).item() == 40
    assert _state(x, False).item() == 16
    _state(x, True, True).sum().backward()
    assert x.grad.flatten().tolist() == [.5, .5, 0.]


@pytest.mark.parametrize("message,readout", [(False, False), (True, False), (False, True), (True, True)])
def test_actual_message_and_output_are_independent(message, readout, tmp_path):
    model = _net(n_layers=1, pwm_bridge_mean=message, pwm_readout_mean=readout)
    block = model.body.blocks[0]
    seen = {}

    def field(_, args, output):
        seen["after"] = args[0] + output

    def bridge(_, args):
        seen["message"] = args[0]

    def end(_, args, output):
        seen["end"] = output

    hooks = [block.field.register_forward_hook(field), block.bridge.register_forward_pre_hook(bridge),
             block.register_forward_hook(end)]
    batch = make_batch(model.plan)
    try:
        states = _states(model, batch)
    finally:
        for handle in hooks:
            handle.remove()
    x = seen["after"].reshape_as(seen["end"])
    mean = x[:, :, :-1].mean(2)
    assert not torch.equal(mean, x[:, :, -1])
    torch.testing.assert_close(seen["message"], mean if message else x[:, :, -1])
    y = seen["end"]
    expected = y[:, :, :-1].mean(2) if readout else y[:, :, -1]
    torch.testing.assert_close(states, model.body.final(expected))
    save_model(model, tmp_path)
    assert ModelConfig.from_json(model.cfg.to_json()) == model.cfg
    assert model.mix.audit()["version"] == (2 if message or readout else 1)
    rebuilt = _net(n_layers=1, pwm_bridge_mean=message, pwm_readout_mean=readout)
    load_weights(rebuilt, tmp_path)
    torch.testing.assert_close(model(batch), rebuilt(batch), atol=0, rtol=0)
    for different in ((not message, readout), (message, not readout)):
        wrong = _net(n_layers=1, pwm_bridge_mean=different[0], pwm_readout_mean=different[1])
        with pytest.raises(ModelError, match="结构"):
            load_weights(wrong, tmp_path)


@pytest.mark.parametrize("key", ["pwm_bridge_mean", "pwm_readout_mean"])
def test_reject_inactive_or_ambiguous_flags(key):
    assert key not in ModelConfig().to_json() and key not in ModelConfig(pwm="factored").to_json()
    for cfg in ({}, dict(pwm="block"), dict(pwm="factored", pwm_state=False)):
        with pytest.raises(ConfigError, match="04 §2"):
            ModelConfig(**cfg, **{key: True})
    for value in (0, 1, "false", None):
        with pytest.raises(ConfigError, match="03 §1"):
            ModelConfig(pwm="local", **{key: value})


@pytest.mark.parametrize("arm", CONFIGS)
def test_history_is_only_visible_through_expected_path(arm):
    # 保留整个模型，只在本反例中关闭逐列卷积，排除该路径对过去的访问。
    net = _net(**dict(CONFIGS[arm], enc_layers=0))
    batch = make_batch(net.plan, absent=False)
    x = batch.numeric.requires_grad_()
    states = _states(net, batch)
    states[:, 2, 0].sum().backward()
    assert not x.grad[:, 3:].count_nonzero() and x.grad[:, 2].abs().sum() > 0
    assert bool(x.grad[:, :2].abs().sum()) == (net.cfg.pwm != "local")
    changed = x.detach().clone()
    changed[:, 3:] += 8
    other = _states(net, batch._replace(numeric=changed))
    torch.testing.assert_close(states[:, :3], other[:, :3], rtol=0, atol=0)
    assert not torch.equal(states[:, 3:], other[:, 3:])
    zero = batch._replace(numeric=torch.zeros_like(x), hist_known=torch.zeros_like(batch.hist_known),
                          hist_value=torch.full_like(batch.hist_value, float("nan")))
    silent = zero._replace(present=torch.zeros_like(batch.present))
    assert torch.isfinite(net(silent)).all() and not torch.equal(net(zero), net(silent))


@pytest.mark.parametrize("arm", CONFIGS)
def test_chunk_recompute_and_reordered_columns(arm, tmp_path):
    plan = _plan(n_numeric=11)
    net = _net(plan, **CONFIGS[arm])
    batch = make_batch(plan)
    chunked = _net(plan, **dict(CONFIGS[arm], column_chunks=8, recompute_chunks=True))
    check = bridge_probe._check(net, chunked, batch)
    assert check["prefix_unchanged"] and check["future_gradient"] == 0
    assert check["body_history_visible"] == (net.cfg.pwm == "factored")
    save_model(net, tmp_path)
    rev = replace(plan, numeric=plan.numeric[::-1], numeric_group_ids=plan.numeric_group_ids[::-1])
    changed = _net(rev, **CONFIGS[arm])
    load_weights(changed, tmp_path)
    torch.testing.assert_close(net(batch), changed(batch._replace(numeric=batch.numeric.flip(2))),
                               rtol=0, atol=0)


def test_signed_matrix_and_previous_recipes(monkeypatch):
    old = pilot.proposal(ROOT / "recipes", initial=True)
    new = pilot.proposal(ROOT / "recipes", bridge=True)
    assert not new["training_authorized"] and not new["promoted"] and not new["registrable"]
    assert new["pilot"] == dict(arms=list(pwm_pilot.ARMS), trials=27, test_queries=0)
    assert new["protocol"]["goal_sha256"] == "2af54192e833397c5cbacb5c4184fc27233cd0bc9639b0e9a534babbba16d674"
    assert new["protocol"]["classes_sha256"] == "723ad1a9a6530020402cf6ce776a67e8616f7ec7d5507aca571a2e4a67fbb6a6"
    for arm in ("joint_E", "joint_J", "pwm_base", "pwm_mean"):
        assert new["shapes"][arm] == old["shapes"][arm]
    for arm in set(CONFIGS) - {"pwm_mean"}:
        assert new["shapes"][arm]["parameters"] == 104761
        assert new["shapes"][arm]["cost"] == new["shapes"]["pwm_base"]["cost"]
    keys = ("goal_sha256", "classes_sha256")
    approval = {k: new["protocol"][k] for k in keys}
    # 第二轮回执在当前版本下无效。旧版组合仅在测试内重放。
    with pytest.raises(schema.Blocked, match="授权"):
        pwm_training.proposal(ROOT, approval)
    monkeypatch.setattr(pwm_pilot, "proposal", pwm_pilot.bridge_proposal)
    plan = pwm_training.proposal(ROOT, approval)
    assert plan["goal"] == new["protocol"]["goal"]
    assert plan["classes"] == new["protocol"]["classes"]
    for key in keys:
        with pytest.raises(schema.Blocked, match="授权"):
            pwm_training.proposal(ROOT, {**approval, key: old["protocol"][key]})
    for arm, spec in plan["classes"]["controls"].items():
        primary = ModelConfig(**CONFIGS["pwm_bridge_mean"])
        assert replace(primary, **spec["changes"]) == ModelConfig(**CONFIGS[arm])


def test_cross_week_difference_uses_the_matching_seed_and_direction():
    from doc.pwm.bridge_review import _paired

    def scores(a, b):
        return dict(val_auc=a, val_ap=b)

    rows = {(arm, s): scores(.5, .5) for arm in pwm_pilot.ARMS for s in (17, 29, 43)}
    rows["pwm_bridge_mean", 17] = scores(.6, .45)
    rows["pwm_local_mean", 17] = scores(.65, .55)
    rows["pwm_local_state", 29] = scores(.72, .49)
    pairs = _paired(rows, pwm_pilot.CONTRASTS, (17, 29, 43))
    assert pairs["message"]["val_auc"]["per_seed"] == pytest.approx([.1, 0, 0])
    interaction = pairs["history_interaction"]
    assert interaction["val_auc"]["per_seed"] == pytest.approx([-.05, .22, 0])
    assert interaction["val_ap"]["per_seed"] == pytest.approx([-.1, -.01, 0])


def test_edges_are_single_factor():
    for a, b, key in [
        ("pwm_bridge_mean", "pwm_base", "pwm_bridge_mean"),
        ("pwm_both_mean", "pwm_readout_mean", "pwm_bridge_mean"),
        ("pwm_readout_mean", "pwm_base", "pwm_readout_mean"),
        ("pwm_both_mean", "pwm_bridge_mean", "pwm_readout_mean"),
        ("pwm_bridge_mean", "pwm_local_mean", "pwm"),
        ("pwm_base", "pwm_local_state", "pwm"),
        ("pwm_local_mean", "pwm_local_state", "pwm_bridge_mean"),
    ]:
        left, right = ModelConfig(**CONFIGS[a]), ModelConfig(**CONFIGS[b])
        assert left != right and replace(left, **{key: getattr(right, key)}) == right
