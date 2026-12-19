"""04 §2、§4：可复算的 Yambda 用户状态演化监督对照。只提案，不发令或登记。"""

from rsi import first_round
from rsi.policy import SEEDS
from rsi.schema import digest, recipe, require


# 对照同时改变时不能继续声称参数匹配。按已有配方的规范 JSON 复核，版本变化另立提案。
BASELINES = {
    "joint_E": "8f48234a771e3960e7329feb855922207d4e481c8025832d6683a4df5bf2ccc4",
    "joint_J": "83b11a11227586bfb2b26d183f0544f34749bb62c95b0c724dfd125dfeb11a75",
}
CHANGES = {
    "pwm_single": ("pwm_grouping", "single"),
    "pwm_mean": ("pwm_state", False),
    "pwm_block": ("pwm", "block"),
    "pwm_no_conv": ("enc_layers", 0),
}


def variants():
    """将 P0 的组数、状态来源和跨期通路，以及 P1 的逐列卷积分开改动。"""
    # 03 §4.1：346 列、批量 512 的独立算子核对见 doc/pwm/ascend.md。宽表仍可显式分块。
    base = dict(d_model=64, n_heads=4, d_col=8, n_layers=1, enc_layers=1, n_bins=8,
                column_chunks=1, recompute_chunks=False, dropout=0.3, use_shortcut=False,
                input_layer="columns", pwm="factored", pwm_state=True,
                pwm_causal=True, pwm_grouping="semantic")
    return {"pwm_base": base, **{arm: {**base, key: value} for arm, (key, value) in CHANGES.items()}}


ROUTE = "pwm-yambda-v1"
TRAIN_ENDS = (11, 13, 15, 17, 19)
MAIN = (*BASELINES, "pwm_base")
ARMS = (*MAIN, *CHANGES)


def recipes(directory):
    """从已登记原版复核后统一切换分片暂存，保留种子和读取次序。七臂各自独立。"""
    require(first_round._network_pair(directory) == BASELINES,
            "03 §3、04 §4：对照配方变化，重新审查提案")
    models = {arm: first_round._document(directory / (arm + ".json")) for arm in BASELINES}
    require({arm: digest(value) for arm, value in models.items()} == BASELINES,
            "03 §5.1：对照读取前后不一致")
    train = dict(models["joint_J"]["train"], stream_order="shard")
    for arm, settings in variants().items():
        models[arm] = dict(name=arm, model=settings)
    for config in models.values():
        config["train"] = dict(train)
        recipe(config)
    return models


def outline(models):
    """提前固定目标、因素、谱系、顺序和费用计数。摘要只供审核，不能替代签发。"""
    require(tuple(models) == ARMS, "04 §4：小试候选顺序或数量变化")
    goal = dict(route=ROUTE, task="drop_50", train_ends=list(TRAIN_ENDS), seeds=list(SEEDS),
                labels="train", metric_source="last_epoch_train_holdout", test_queries=0,
                reference="joint_J", primary="pwm_base", promoted=False)
    classes = dict(main=list(MAIN), parent="pwm_base",
                   controls={arm: dict(field=k, value=v) for arm, (k, v) in CHANGES.items()},
                   recipes={arm: digest(models[arm]) for arm in ARMS})
    return dict(goal=goal, classes=classes, goal_sha256=digest(goal), classes_sha256=digest(classes),
                trials=len(ARMS) * len(SEEDS), queries=0)


def proposal(code):
    """04§4：假设、配方和配对安排只在已核验的计划副本声明，执行端另以签批范围核对。"""
    pair = recipes(code / "recipes")
    plan = outline(pair)
    return dict(pair=pair, goal=plan["goal"], classes=plan["classes"])
