"""04§3–4：固定树、输入和种子，按逐期开发反馈对单网做单因素搜索。"""

from copy import deepcopy

from rsi import first_round, study
from rsi.schema import digest, recipe, require


# 顺序也属于审批范围。每次只改一项，两臂同步改动，保留组内 MoE 消融。
GRID = (
    ("model", "d_model", (96, 128, 48, 80)),
    ("model", "dropout", (0.2, 0.1, 0.4, 0.15)),
    ("train", "lr", (0.001, 0.003, 0.0005, 0.0015)),
    ("model", "n_layers", (1, 2, 3)),
    ("train", "weight_decay", (0.001, 0.0005, 0.00001)),
    ("train", "epochs", (15, 20, 8)),
)


def _search(history, best):
    """04§3：先探索未试因素，再按相对父代的最弱期改善排序。相同时优先便宜的实验。"""
    axes = (("model", "residual", ("gated", "plain", "off")), GRID[3],
            ("model", "hinge", (False, True)), *GRID[:3], *GRID[4:])
    parents = {r["graph"]: r for r in history}
    observations = {}
    for row in history[1:]:
        section, field, _ = row["proposal"]["change"]
        parent = parents[row["proposal"]["parent"]]
        observations.setdefault((section, field), []).append(
            (row["floor"] - parent["floor"], -row["own_hours"]))

    def priority(axis):
        trials = observations.get(axis[:2], [])
        return (len(trials), *max(trials, default=(0, 0)))

    # 如果专家路由在某一期削弱了主臂，先检验时间层，保持两臂的路由差异不变。
    if best["moe_floor"] <= 0:
        axes = (axes[1], axes[0], *axes[2:])
    return sorted(axes, key=priority)


def propose(code, history):
    """只使用已核账的开发反馈。以双期、双树中最弱的一项作搜索排序，不作晋级判定。"""
    if not history:
        pair = {arm: first_round._document(code / "recipes" / (arm + ".json")) for arm in first_round.NETWORKS}
        return dict(pair=pair, parent=None, change="moe", feedback=None)
    best = max(history, key=lambda row: row["floor"])
    seen = {digest(row["proposal"]["pair"]) for row in history}
    start = (len(history)-1) % len(GRID)
    axes = _search(history, best) if "moe_floor" in best else GRID[start:] + GRID[:start]
    for section, field, values in axes:
        for value in values:
            original = best["proposal"]["pair"][first_round.NETWORKS[0]][section]
            if original.get(field, "off") == value:
                continue
            pair = deepcopy(best["proposal"]["pair"])
            for arm in pair.values():
                if field == "residual" and value == "off":
                    arm[section].pop(field, None)
                else:
                    arm[section][field] = value
                recipe(arm)
            if digest(pair) not in seen:
                return dict(pair=pair, parent=best["graph"], change=[section, field, value],
                            feedback=history[-1]["feedback"])
    return None


def rebuild(base, proposal, index, inputs):
    """原封保留首次调参、训练侧选树和树预测的标识。新候选的预测、问题均重新登记。"""
    if index == 1:
        return base
    name = base["round_id"] + "-" + str(index)
    context = digest([base["graph_sha256"], name, proposal])
    recipes = {arm: digest(proposal["pair"][arm]) for arm in first_round.NETWORKS}
    protocol = base["comparisons"][0]["protocol"]
    fits = study._training("first", context, protocol["seeds"], recipes, dict.fromkeys(recipes, inputs[:-2]))
    preds = study._forecast("first", context, fits, inputs[-2:])
    trees = [j for j in base["jobs"] if j["backend"] == "cpu"]
    edges = [dict(candidate=q["candidate"], reference=q["reference"], factor=q["factor"],
                  comparison_id=digest([context, q["comparison_id"]])) for q in base["comparisons"][:3]]
    checks = study._questions("first", context, edges, protocol,
                             preds + [j for j in trees if j["role"] == "predict"], inputs[-2:])
    result = dict(base, round_id=name, proposal_sha256=context, study_sha256=digest([context, None, None]),
                  jobs=trees + fits + preds, comparisons=checks)
    del result["graph_sha256"]
    return dict(result, graph_sha256=digest(result))


def summarize(rows):
    """消费 evaluator 已给出的逐期数字。达到开发停止线也不宣布挑战成功。"""
    tree = [r for r in rows if r["factor"] in ("same_input", "frozen")]
    require(len(tree) == 4 and len({(r["factor"], r["panel"]) for r in tree}) == 4,
            "04§3：双树或判定期缺失")
    return min(r["judgement"]["mean_d_auc"] for r in tree)


def stop(history, limit):
    if history and history[-1]["floor"] > first_round.CHALLENGE_DELTA_AUC:
        return "development_target"
    if len(history) >= 6 and max(r["floor"] for r in history[-5:]) <= max(r["floor"] for r in history[:-5]):
        return "plateau"
    return "round_limit" if len(history) >= limit else None
