"""04 §2、§4：分组对照只改变分组方式，旧批次不得借新名字重复训练。"""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：构造分组对照需要模型依赖")

from doc.pwm import pilot
from launcher import device_pool
from model.net import load_weights, save_model
from model.errors import ModelError
from rsi import pwm_pilot, schema
from test_model_m4 import make_batch
from test_pwm import _net, _states


ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "recipes"


def test_grouping_shapes_and_fixed_comparisons():
    note = pilot.proposal(RECIPES, grouping=True)
    assert note["scope"] == "proposal_only" and note["allocation"] is None
    assert not any(note[key] for key in ("registrable", "training_authorized", "promoted"))
    assert note["pilot"] == dict(arms=["joint_E", "joint_J", "pwm_balanced_mean", "pwm_mean", "pwm_single_mean"],
                                 trials=15, test_queries=0)
    assert note["protocol"]["goal_sha256"] == "c757b4452b9bcb8ade339e2a61f2242fa4f194f4bedc6f4ca74fb3dd346957a9"
    assert note["protocol"]["classes_sha256"] == "8244588935e0355ccb123d14e799b12333fd913f79ecc8d2e4d677ec11f7ccab"
    current = pwm_pilot.grouping_proposal(RECIPES)
    for key in ("goal", "classes"):
        assert current[key] == note["protocol"][key]
    plan = current["classes"]
    assert plan["order"] == note["pilot"]["arms"] == list(current["pair"])
    assert plan["contrasts"]["balanced_semantic"] == ["pwm_balanced_mean", "pwm_mean"]
    assert plan["parent"] == current["goal"]["primary"] == "pwm_balanced_mean"
    shapes = note["shapes"]
    assert shapes["pwm_balanced_mean"]["group_sizes"] == [34]*4 + [35]*6
    assert shapes["pwm_mean"]["group_sizes"] == [4, 4, 8, 12, 16, 20, 21, 30, 35, 196]
    assert shapes["pwm_single_mean"]["group_sizes"] == [346]
    assert shapes["pwm_balanced_mean"]["cost"] == shapes["pwm_mean"]["cost"]
    assert shapes["pwm_single_mean"]["cost"]["body_macs_per_user"] < shapes["pwm_mean"]["cost"]["body_macs_per_user"]
    assert {shapes[k]["parameters"] for k in shapes if k.startswith("pwm_")} == {104697}
    assert len({id(config["train"]) for config in current["pair"].values()}) == 5
    main = current["pair"]["pwm_balanced_mean"]["model"]
    for name, spec in plan["controls"].items():
        assert set(spec["changes"]) == {"pwm_grouping"}
        assert dict(main, **spec["changes"]) == current["pair"][name]["model"]
    with pytest.raises(schema.Blocked, match="只能复算"):
        pilot.proposal(RECIPES, initial=True, bridge=True)


def test_same_family_new_work_and_same_anchor():
    pair = pwm_pilot.recipes(RECIPES)
    proposal = pwm_pilot.outline(pair)
    previous = dict(pair=pair, goal=proposal["goal"], classes=proposal["classes"])
    current = pwm_pilot.grouping_proposal(RECIPES)
    for k in ("joint_E", "joint_J", "pwm_mean"):
        assert current["pair"][k] == previous["pair"][k]
    assert device_pool.plan_family(previous) == device_pool.plan_family(current)
    assert device_pool.workload(previous) != device_pool.workload(current)
    assert all(config["train"] == pair["joint_J"]["train"] for config in current["pair"].values())


@pytest.mark.parametrize("section,field,replacement", [
    ("model", "pwm_state", True), ("model", "d_col", 16), ("train", "epochs", 11),
])
def test_drift_of_mean_recipe_is_rejected(monkeypatch, section, field, replacement):
    pair = pwm_pilot.recipes(RECIPES)
    pair["pwm_mean"][section][field] = replacement
    monkeypatch.setattr(pwm_pilot, "recipes", lambda directory: pair)
    with pytest.raises(schema.Blocked, match="父配方"):
        pwm_pilot.grouping_proposal(RECIPES)


def test_equal_shape_does_not_authorize_different_grouping(tmp_path):
    grouped = _net(pwm_state=False, pwm_grouping="balanced", column_chunks=3)
    other = _net(pwm_state=False, pwm_grouping="semantic", column_chunks=3)
    assert grouped.n_params == other.n_params
    assert grouped.mix.audit()["group_ids"] != other.mix.audit()["group_ids"]
    batch = make_batch(grouped.plan, absent=False)
    before = _states(grouped, batch)
    # 01 §9：只扰动未来的观测，验证三块编码和无显式 STATE 的前缀。
    x = batch.numeric.clone()
    x[:, 3:] += 9
    after = _states(grouped, batch._replace(numeric=x))
    torch.testing.assert_close(before[:, :3], after[:, :3], rtol=0, atol=0)
    assert not torch.equal(before[:, 3:], after[:, 3:])
    save_model(grouped, tmp_path)
    rebuilt = _net(pwm_state=False, pwm_grouping="balanced", column_chunks=1)
    load_weights(rebuilt, tmp_path)
    torch.testing.assert_close(before, _states(rebuilt, batch))
    with pytest.raises(ModelError, match="结构"):
        load_weights(other, tmp_path)


def test_grouping_deltas_follow_matched_seed_and_reject_cross_week_attribution():
    """04 §4：交叉的正负差不能排序后再配对，也不能把分组实验解读为历史访问。"""
    from doc.pwm.bridge_review import _paired

    plan = pwm_pilot.grouping_proposal(RECIPES)
    seeds = plan["goal"]["seeds"]
    rows = {(arm, s): dict(val_auc=.5, val_ap=.5) for arm in plan["pair"] for s in seeds}
    rows["pwm_single_mean", 17] = dict(val_auc=.41, val_ap=.55)
    rows["pwm_mean", 29] = dict(val_auc=.61, val_ap=.47)
    rows["pwm_balanced_mean", 43] = dict(val_auc=.54, val_ap=.44)
    pairs = _paired(rows, plan["classes"]["contrasts"], seeds)
    assert "history_interaction" not in pairs
    assert pairs["balanced_semantic"]["val_auc"]["per_seed"] == pytest.approx([0, -.11, .04])
    assert pairs["balanced_semantic"]["val_ap"]["per_seed"] == pytest.approx([0, .03, -.06])
    assert pairs["balanced_single"]["val_auc"]["per_seed"] == pytest.approx([.09, 0, .04])
    assert pairs["semantic_single"]["val_ap"]["per_seed"] == pytest.approx([-.05, -.03, 0])
    assert pairs["balanced_semantic"]["val_ap"]["mean"] == pytest.approx(-.01)


def test_probe_rejects_previous_arms_and_cpu_substitution(monkeypatch):
    from doc.pwm import bridge_probe

    monkeypatch.setattr(bridge_probe, "resolve_device", lambda n: torch.device("cpu"))
    for arm in ("pwm_bridge_mean", "joint_J", "other"):
        with pytest.raises(schema.Blocked, match="所选方案"):
            bridge_probe.probe(RECIPES, arm, grouping=True)
    with pytest.raises(schema.Blocked, match="所选方案"):
        bridge_probe.probe(RECIPES, "pwm_balanced_mean")
    for arm in ("pwm_balanced_mean", "pwm_mean", "pwm_single_mean"):
        with pytest.raises(schema.Blocked, match="独占单张"):
            bridge_probe.probe(RECIPES, arm, grouping=True)
