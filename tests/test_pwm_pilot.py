"""04 §4、03 §4.2：真实数据小试仍是公开几何与资源提案。"""
from copy import deepcopy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：离线形状检查使用模型的真实构造器")

from doc.pwm import pilot
from rsi import pwm_pilot, schema


RECIPES = Path(__file__).resolve().parents[1] / "recipes"


def test_shape_only_has_no_execution_or_queries(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("04 §4：核对提案时不能运行训练或推理")

    monkeypatch.setattr(pilot.PanelNet, "forward", forbidden)
    state = torch.get_rng_state()
    d = pilot.proposal(RECIPES, initial=True)
    assert torch.equal(state, torch.get_rng_state())
    assert d["scope"] == "proposal_only" and d["allocation"] is None
    assert all(d[k] is False for k in ("training_authorized", "registrable", "promoted"))
    assert not {"jobs", "budget", "signature", "results"}.intersection(d)
    assert d["train_ends"] == [11, 13, 15, 17, 19] and d["seeds"] == [17, 29, 43]
    assert d["pilot"] == dict(arms=list(pwm_pilot.INITIAL_ARMS), trials=21, test_queries=0)
    shapes = d["shapes"]
    assert d["training"]["stream_order"] == "shard"
    assert d["protocol"]["classes"]["recipes"] == {k: v["recipe_sha256"] for k, v in shapes.items()}
    assert d["protocol"]["goal"]["test_queries"] == 0
    assert shapes["joint_J"]["parameters"] == 104577
    assert shapes["pwm_base"]["group_sizes"] == [4, 4, 8, 12, 16, 20, 21, 30, 35, 196]
    assert shapes["pwm_single"]["group_sizes"] == [346]
    assert all(shapes[k]["parameters"] == 104761 for k in ("pwm_block", "pwm_single", "pwm_base"))
    assert shapes["pwm_base"]["cost"]["bridge_length"] == 12
    assert shapes["pwm_block"]["cost"]["bridge_length"] == 132
    assert shapes["pwm_mean"]["parameters"] == 104697
    assert shapes["pwm_no_conv"]["parameters"] == 104641
    assert schema.canonical(d) == schema.canonical(pilot.proposal(RECIPES, initial=True))


def test_one_factor_at_a_time():
    variants = pwm_pilot.variants(initial=True)
    base = variants.pop("pwm_base")
    assert base["pwm_causal"] and base["pwm_state"] and not base["use_shortcut"]
    assert base["column_chunks"] == 1 and base["recompute_chunks"] is False
    assert (base["pwm"], base["pwm_grouping"], base["enc_layers"]) == ("factored", "semantic", 1)
    assert variants.keys() == pwm_pilot.INITIAL_CHANGES.keys()
    for name, planned in pwm_pilot.INITIAL_CHANGES.items():
        actual = variants[name]
        assert actual.keys() == base.keys()
        assert [(k, v) for k, v in actual.items() if v != base[k]] == [planned]


def test_both_recipes_drift_together(tmp_path):
    for arm in pwm_pilot.BASELINES:
        data = schema.read(RECIPES / (arm + ".json"))
        data["train"]["epochs"] += 1
        schema.save(tmp_path / (arm + ".json"), data)
    with pytest.raises(schema.Blocked, match="对照配方"):
        pilot.proposal(tmp_path)


def test_label_revealed_late(monkeypatch):
    original = pilot.layout.metadata

    def late(anchor, marker):
        meta = deepcopy(original(anchor, marker))
        if meta["feature_end"] == 19:
            meta["tasks"][0]["available_at"] += 1
        return meta

    monkeypatch.setattr(pilot.layout, "metadata", late)
    with pytest.raises(schema.Blocked, match="揭晓时间"):
        pilot.proposal(RECIPES, initial=True)

def test_pair_preserves_original_except_for_training_cache():
    configs = pwm_pilot.recipes(RECIPES, initial=True)
    assert list(configs) == ["joint_E", "joint_J", "pwm_base", "pwm_single", "pwm_mean",
                             "pwm_block", "pwm_no_conv"]
    assert len({id(x["train"]) for x in configs.values()}) == len(configs)
    assert all(x["train"] == configs["joint_J"]["train"] for x in configs.values())
    for arm in pwm_pilot.BASELINES:
        source = deepcopy(configs[arm])
        assert source["train"].pop("stream_order") == "shard"
        assert schema.digest(source) == pwm_pilot.BASELINES[arm]
    proposed = pwm_pilot.outline(configs, initial=True)
    assert proposed["goal_sha256"] == "1f900dbee9c46afac031fb244c747fa2d90fee3d4a8d724881766003bd9e30af"
    assert proposed["classes_sha256"] == "23f228ca4ec4bb089cc065bb5e324fabaaf9cdfec1f4c86efa03bb298b08fe00"
    configs["pwm_mean"]["model"]["pwm_causal"] = False
    assert pwm_pilot.outline(configs, initial=True)["classes_sha256"] != proposed["classes_sha256"]
    with pytest.raises(schema.Blocked, match="顺序"):
        pwm_pilot.outline(dict(reversed(list(configs.items()))), initial=True)


def test_recipe_change_between_reads(monkeypatch):
    original = pwm_pilot.first_round._network_pair

    def changed(directory):
        result = original(directory)
        actual = pwm_pilot.first_round._document

        def altered(path):
            obj = actual(path)
            obj["train"]["epochs"] += 1
            return obj

        monkeypatch.setattr(pwm_pilot.first_round, "_document", altered)
        return result

    monkeypatch.setattr(pwm_pilot.first_round, "_network_pair", changed)
    with pytest.raises(schema.Blocked, match="前后不一致"):
        pwm_pilot.recipes(RECIPES, initial=True)
