"""04 §2、§4：可复算的 Yambda 用户状态演化监督对照。只提案，不发令或登记。"""

from rsi import first_round
from rsi.policy import SEEDS
from rsi.schema import digest, recipe, require


# 对照同时改变时不能继续声称参数匹配。按已有配方的规范 JSON 复核，版本变化另立提案。
BASELINES = {
    "joint_E": "8f48234a771e3960e7329feb855922207d4e481c8025832d6683a4df5bf2ccc4",
    "joint_J": "83b11a11227586bfb2b26d183f0544f34749bb62c95b0c724dfd125dfeb11a75",
}
INITIAL_CHANGES = {
    "pwm_single": ("pwm_grouping", "single"),
    "pwm_mean": ("pwm_state", False),
    "pwm_block": ("pwm", "block"),
    "pwm_no_conv": ("enc_layers", 0),
}


def variants(*, initial=False):
    """首轮拆分组数和编码路径，本轮拆分跨周传递与每周状态读出。"""
    # 03 §4.1：346 列、批量 512 的独立算子核对见 doc/pwm/ascend.md。宽表仍可显式分块。
    base = dict(d_model=64, n_heads=4, d_col=8, n_layers=1, enc_layers=1, n_bins=8,
                column_chunks=1, recompute_chunks=False, dropout=0.3, use_shortcut=False,
                input_layer="columns", pwm="factored", pwm_state=True,
                pwm_causal=True, pwm_grouping="semantic")
    if initial:
        return {"pwm_base": base, **{arm: {**base, k: v} for arm, (k, v) in INITIAL_CHANGES.items()}}
    # 04 §4：对照的原始模型摘要不变。只有启用的均值路径才写入配方。
    primary = dict(base, pwm_bridge_mean=True)
    models = {PRIMARY: primary}
    for arm, diff in CHANGES.items():
        model = dict(primary, **diff)
        for key in ("pwm_bridge_mean", "pwm_readout_mean"):
            if model.get(key) is False:
                del model[key]
        models[arm] = model
    return models


ROUTE = "pwm-yambda-v1"
TRAIN_ENDS = (11, 13, 15, 17, 19)
INITIAL_MAIN = (*BASELINES, "pwm_base")
INITIAL_ARMS = (*INITIAL_MAIN, *INITIAL_CHANGES)
PRIMARY = "pwm_bridge_mean"
MAIN = (*BASELINES, PRIMARY)
# 04 §4：以下差异均相对主候选。多开关的行须与其相邻对照配对，不能作单因素结论。
CHANGES = {
    "pwm_base": dict(pwm_bridge_mean=False),
    "pwm_both_mean": dict(pwm_readout_mean=True),
    "pwm_readout_mean": dict(pwm_bridge_mean=False, pwm_readout_mean=True),
    "pwm_local_mean": dict(pwm="local"),
    "pwm_local_state": dict(pwm="local", pwm_bridge_mean=False),
    "pwm_mean": dict(pwm_bridge_mean=False, pwm_state=False),
}
ARMS = (*MAIN, *CHANGES)
# 每行自左减右。同期注意力仍能利用逐列时间卷积。前两项之差才是跨周交互效应。
CONTRASTS = {
    "message": (PRIMARY, "pwm_base"),
    "local_message": ("pwm_local_mean", "pwm_local_state"),
    "mean_history": (PRIMARY, "pwm_local_mean"),
    "state_history": ("pwm_base", "pwm_local_state"),
    "readout": ("pwm_readout_mean", "pwm_base"),
    "readout_after_mean": ("pwm_both_mean", PRIMARY),
    "message_before_mean": ("pwm_both_mean", "pwm_readout_mean"),
    "remove_state": ("pwm_mean", "pwm_both_mean"),
    "capacity": (PRIMARY, "joint_J"),
    "incumbent": (PRIMARY, "joint_E"),
}


def recipes(directory, *, initial=False):
    """从已登记原版复核后统一切换分片暂存，保留种子和读取次序。各臂独立。"""
    require(first_round._network_pair(directory) == BASELINES,
            "03 §3、04 §4：对照配方变化，重新审查提案")
    models = {arm: first_round._document(directory / (arm + ".json")) for arm in BASELINES}
    require({arm: digest(value) for arm, value in models.items()} == BASELINES,
            "03 §5.1：对照读取前后不一致")
    train = dict(models["joint_J"]["train"], stream_order="shard")
    for arm, settings in variants(initial=initial).items():
        models[arm] = dict(name=arm, model=settings)
    for config in models.values():
        config["train"] = dict(train)
        recipe(config)
    return models


def outline(models, *, initial=False):
    """提前固定目标、因素、谱系、顺序和费用计数。摘要只供审核，不能替代签发。"""
    arms = INITIAL_ARMS if initial else ARMS
    main = INITIAL_MAIN if initial else MAIN
    controls = ({arm: dict(field=k, value=v) for arm, (k, v) in INITIAL_CHANGES.items()}
                if initial else {arm: dict(changes=dict(diff)) for arm, diff in CHANGES.items()})
    require(tuple(models) == arms, "04 §4：小试候选顺序或数量变化")
    goal = dict(route=ROUTE, task="drop_50", train_ends=list(TRAIN_ENDS), seeds=list(SEEDS),
                labels="train", metric_source="last_epoch_train_holdout", test_queries=0,
                reference="joint_J", primary=main[-1], promoted=False)
    classes = dict(main=list(main), parent=main[-1], controls=controls,
                   recipes={arm: digest(models[arm]) for arm in arms})
    if not initial:
        # JSON 规范化会重排对象键。显式保留排队次序和成对方向，防止重排、事后倒置仍沿用摘要。
        classes.update(order=list(arms), contrasts={k: list(v) for k, v in CONTRASTS.items()})
    return dict(goal=goal, classes=classes, goal_sha256=digest(goal), classes_sha256=digest(classes),
                trials=len(arms) * len(SEEDS), queries=0)


def bridge_proposal(code):
    """04 §4：保留第二轮原始配方和声明，供回看和跨批拒绝测试。"""
    pair = recipes(code / "recipes")
    plan = outline(pair)
    return dict(pair=pair, goal=plan["goal"], classes=plan["classes"])


GROUP_PRIMARY = "pwm_balanced_mean"
GROUP_PARENT = "pwm_mean"
GROUP_SINGLE = "pwm_single_mean"


def grouping_proposal(directory):
    """04 §4：固定组均值架构，比较均衡、语义与单组。所有对照在同一批内配对。"""
    previous = recipes(directory)
    original = previous[GROUP_PARENT]
    # 04 §4：选择已经在两批中出现过的 N，沿用同一数值编码与时间通路。
    # 任何旧配方的漂移都需要新假设，不能只保留一个相同的实验名字。
    require(digest(original) == "b039854f1296df44a87395872bf45ecd6165f29c1bb971af136243eac8a29d14",
            "04 §4：组均值父配方发生变化，停止使用原分组假设")
    pair = {k: previous[k] for k in BASELINES}
    for name, grouping in ((GROUP_PRIMARY, "balanced"), (GROUP_PARENT, "semantic"), (GROUP_SINGLE, "single")):
        config = dict(name=name, model=dict(original["model"], pwm_grouping=grouping),
                      train=dict(original["train"]))
        recipe(config)
        pair[name] = config
    # 04 §4：实验卡的两个对照相对本批主候选声明。科学起点 N 同时保留原配方复训。
    controls = {k: dict(changes=dict(pwm_grouping=pair[k]["model"]["pwm_grouping"]))
                for k in (GROUP_PARENT, GROUP_SINGLE)}
    contrasts = dict(balanced_semantic=[GROUP_PRIMARY, GROUP_PARENT],
                     balanced_single=[GROUP_PRIMARY, GROUP_SINGLE],
                     semantic_single=[GROUP_PARENT, GROUP_SINGLE],
                     capacity=[GROUP_PRIMARY, "joint_J"], incumbent=[GROUP_PRIMARY, "joint_E"])
    classes = dict(main=[*BASELINES, GROUP_PRIMARY], parent=GROUP_PRIMARY,
                   controls=controls, recipes={k: digest(v) for k, v in pair.items()},
                   order=list(pair), contrasts=contrasts)
    goal = dict(outline(previous)["goal"], primary=GROUP_PRIMARY)
    return dict(pair=pair, goal=goal, classes=classes)


# 04 §4：只由当前版本选定上批的一个聚合方案。载入、执行及回放不得再择优。
WINDOW_PARENT = GROUP_PARENT
WINDOW_MAIN = "pwm_delta4"
WINDOW_CONTROLS = {
    "pwm_level4": dict(pwm_window="level"),
    "pwm_relative4": dict(pwm_window="relative"),
    "pwm_delta1": dict(pwm_span=1),
    "pwm_level1": dict(pwm_window="level", pwm_span=1),
}


def window_proposal(directory):
    """04 §2、§4：在固定分组与训练人群上比较近期水平、相邻差和有界差。"""
    old = grouping_proposal(directory)
    original = old["pair"][WINDOW_PARENT]
    require(WINDOW_PARENT in (GROUP_PRIMARY, GROUP_PARENT, GROUP_SINGLE)
            and original["model"]["pwm"] == "factored" and not original["model"]["pwm_state"],
            "04 §4：分窗参照必须来自上批的组均值路径")
    pair = {k: old["pair"][k] for k in BASELINES}
    main = dict(original["model"], pwm_window="delta", pwm_span=4)
    for k in (WINDOW_MAIN, WINDOW_PARENT, *WINDOW_CONTROLS):
        if k == WINDOW_PARENT:
            pair[k] = original
        else:
            pair[k] = dict(name=k, model={**main, **WINDOW_CONTROLS.get(k, {})}, train=dict(original["train"]))
        recipe(pair[k])
    contrasts = dict(change_four=[WINDOW_MAIN, "pwm_level4"], change_one=["pwm_delta1", "pwm_level1"],
                     span_delta=[WINDOW_MAIN, "pwm_delta1"], span_level=["pwm_level4", "pwm_level1"],
                     relative=["pwm_relative4", WINDOW_MAIN], delta_base=[WINDOW_MAIN, WINDOW_PARENT],
                     level_base=["pwm_level4", WINDOW_PARENT], capacity=[WINDOW_MAIN, "joint_J"],
                     incumbent=[WINDOW_MAIN, "joint_E"])
    # 03 §4.2：原样复训的旧模型不带新增参数，单独记账，不纳入等容量结构中。
    classes = dict(main=[*BASELINES, WINDOW_MAIN, WINDOW_PARENT], parent=WINDOW_MAIN,
                   controls={k: dict(changes=dict(diff)) for k, diff in WINDOW_CONTROLS.items()},
                   recipes={k: digest(v) for k, v in pair.items()}, order=list(pair), contrasts=contrasts)
    return dict(pair=pair, goal=dict(old["goal"], primary=WINDOW_MAIN), classes=classes)


# 04 §4：上一轮选中的字段和时间路径在提交时固定。只比较数值刻度。
GRID_PARENT = WINDOW_PARENT
GRID_MAIN = "pwm_grid_sparse"
GRID_FIXED = "pwm_grid_fixed"
GRID_LINEAR = "pwm_grid_linear"


def grid_proposal(directory):
    """比较原八段、标准化固定八段、按列回退和不同容量的标量投影。"""
    old = window_proposal(directory)
    require(GRID_PARENT in (WINDOW_PARENT, WINDOW_MAIN, *WINDOW_CONTROLS), "04 §4：分段父项须来自分窗对照")
    base = old["pair"][GRID_PARENT]
    numeric = base["model"]
    require(numeric["n_bins"] == 8 and numeric.get("pwm_grid", "default") == "default"
            and numeric["pwm"] == "factored" and numeric["pwm_causal"],
            "04 §4：须从同一因果网络的八段分位数开始")
    pair = {k: old["pair"][k] for k in BASELINES}
    for name, change in ((GRID_MAIN, dict(pwm_grid="sparse")), (GRID_PARENT, None),
                         (GRID_LINEAR, dict(n_bins=0)), (GRID_FIXED, dict(pwm_grid="fixed"))):
        pair[name] = base if change is None else dict(
            name=name, model={**numeric, **change}, train=dict(base["train"]))
        recipe(pair[name])
    # 标量投影同时改变参数量与训练统计的读取次数，独立列为整体对照。
    contrasts = dict(sparse_quantile=[GRID_MAIN, GRID_PARENT], fixed_quantile=[GRID_FIXED, GRID_PARENT],
                     sparse_fixed=[GRID_MAIN, GRID_FIXED], linear_quantile=[GRID_LINEAR, GRID_PARENT],
                     sparse_linear=[GRID_MAIN, GRID_LINEAR], capacity=[GRID_MAIN, "joint_J"],
                     incumbent=[GRID_MAIN, "joint_E"])
    classes = dict(main=[*BASELINES, GRID_MAIN, GRID_PARENT, GRID_LINEAR], parent=GRID_MAIN,
                   controls={GRID_FIXED: dict(changes=dict(pwm_grid="fixed"))},
                   recipes={k: digest(v) for k, v in pair.items()}, order=list(pair), contrasts=contrasts)
    return dict(pair=pair, goal=dict(old["goal"], primary=GRID_MAIN), classes=classes)


def proposal(code):
    """04 §4：一版只激活一个研究计划。历史入口仅用于比较及复核。"""
    return grid_proposal(code / "recipes")
