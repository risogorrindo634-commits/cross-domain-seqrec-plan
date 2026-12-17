"""04 §3–4、M9 §10：对后续九臂单网消融逐项建图，两种强树都只能在训练侧选参。

训练视图和原反馈先由 followup_inputs 复核。先固定本轮范围，再接受两组各 24 个训练回执。
本模块不签发授权、不执行、不读标签、不计算指标。重新建图只用于复验原请求。
"""

from rsi import first_round, space, study, windows
from rsi.policy import SEEDS
from rsi.recorded import training_choice, valid_hash
from rsi.schema import digest, fields, identifier, number, require


SCHEMA = "m9-followup-study-v1"
WIDTHS = ("346", "311")
TASKS = {"main": 1, "full": 11, "no-items-main": 1, "no-items": 11, "no-ema": 11,
         "no-items-no-ema": 11, "week-auxiliary": 19, "week-marginal": 19, "week-conditional": 19}
COUNTS = dict(cpu_train=48, cpu_predict=12, npu_train=27, npu_predict=54)


def _width(name):
    return "311" if name.startswith(("no-items", "slim-")) else "346"


def _challenge():
    return dict(candidates=["full", "no-items"], frozen_columns=346,
                required_references=["frozen", "same_input"], independent_confirmation=True,
                per_period=f"mean_d_auc > {first_round.CHALLENGE_DELTA_AUC:.3f}")


def _proposal(code, round_id, hours, matrix, bound):
    source = matrix["source"]
    require(identifier(round_id) != source["round_id"] and number(hours) > 0,
            "03§4.2：后续试验须另列轮次及上限，上一轮余额不会自动沿用")
    require(digest(matrix) == bound["matrix_sha256"] and bound["scope"] == matrix["scope"]
            and bound["inputs_sha256"] == digest({k: v for k, v in bound.items() if k != "inputs_sha256"})
            and bound["source"] == source and matrix["schedule"] == windows.schedule("five")
            and bound["training_authorized"] is matrix["training_authorized"] is False,
            "04§4：原反馈、候选与投影不匹配")
    grid = first_round._grid(code / "recipes")
    grid += [dict(x, arm="slim-" + x["arm"]) for x in grid]
    search = first_round.tree_search(grid, matrix["schedule"]["training_ends"][-1])
    # 只投影发令所需的输入摘要。完整视图证明及逐项读取记录分别保留在原件中。
    fit = {w: {n: [v["view_sha256"] for v in views] for n, views in bound["train"][w].items()} for w in WIDTHS}
    periods = {w: [{k: v[k] for k in ("panel", "eval_users", "view_sha256")} for v in bound["evaluation"][w]]
               for w in WIDTHS}
    return dict(scope=matrix["scope"], round_id=round_id, max_card_hours=float(hours),
                matrix_sha256=bound["matrix_sha256"], projection_sha256=bound["inputs_sha256"],
                prior_packet_sha256=source["packet_sha256"], prior_usage=source["usage"],
                prior_round=source["round_id"], seeds=list(SEEDS), order=matrix["order"], protocol=matrix["protocol"],
                recipes={k: v["recipe_sha256"] for k, v in bound["bindings"].items()},
                comparisons=matrix["comparisons"], train=fit, periods=periods, tree_search=search,
                challenge=_challenge())


def _select(proposal, reports):
    search = proposal["tree_search"]
    grid, scores, evidence = first_round.tuning_scores(digest(proposal), search, reports)
    selected = {}
    for width in WIDTHS:
        arms = [k for k in grid if _width(k) == width]
        selected[width] = training_choice({k: scores[k] for k in arms}, candidates=arms, seeds=SEEDS)
    records = {f"{r['arm']}-{r['seed']}-fit": r["record_sha256"] for r in reports["trials"]}
    return dict(selection=selected, reports_sha256=evidence, records=records,
                validation_sha256=reports["validation_sha256"], population_sha256=reports["trials"][0]["population_sha256"])


def _check(proposal):
    """重新检查预登记的问题和输入，不允许把两组监督或宽度拼成同一比较。"""
    fields(proposal, "scope round_id max_card_hours matrix_sha256 projection_sha256 prior_packet_sha256 "
                     "prior_usage prior_round seeds order protocol recipes comparisons train periods tree_search challenge")
    usage = proposal["prior_usage"]
    fields(usage, "trials predictions queries pending train_card_hours predict_card_hours "
                  "other_trials other_predictions other_queries other_train_card_hours other_predict_card_hours")
    for key, value in usage.items():
        number(value, integer=not key.endswith("_hours"))
    start = ["main", "full"]
    item = ["no-items-main", "no-items", "no-ema", "no-items-no-ema"]
    week = ["week-auxiliary", "week-marginal", "week-conditional"]
    require(proposal["scope"] in ("synthetic", "development")
            and identifier(proposal["round_id"]) != identifier(proposal["prior_round"])
            and number(proposal["max_card_hours"]) > 0 and usage["pending"] == 0
            and all(usage[k] - usage["other_" + k] == n for k, n in
                    (("trials", 48), ("predictions", 54), ("queries", 20)))
            and digest(proposal["protocol"]) == digest(space.comparison_protocol())
            and digest(proposal["challenge"]) == digest(_challenge()) and digest(proposal["seeds"]) == digest(SEEDS)
            and proposal["order"] in (start + item + week, start + week + item)
            and sorted(TASKS) == sorted(proposal["recipes"]),
            "03§4.2、04§4：后续范围、种子、父轮或候选异常")
    for name in ("matrix_sha256", "projection_sha256", "prior_packet_sha256"):
        valid_hash(proposal[name])
    for value in proposal["recipes"].values():
        valid_hash(value)
    grid = []
    for prefix in ("", "slim-"):
        for family in first_round.FAMILIES:
            for size in (31, 63):
                recipe = first_round.tree_recipe(family, size)
                grid.append(dict(arm=prefix + f"{family}_{size}", recipe=recipe, recipe_sha256=digest(recipe)))
    require(digest(proposal["tree_search"]) == digest(first_round.tree_search(grid, 19)),
            "04§3：双宽度的预登记搜索网格不一致")
    pairs = proposal["comparisons"]
    require([{k: v for k, v in x.items() if k != "comparison_id"} for x in pairs] == space.followup_questions()
            and len({valid_hash(x["comparison_id"]) for x in pairs}) == len(pairs),
            "04§3：主标签匹配比较或单网消融问题有变化")
    periods = proposal["periods"]
    require(set(proposal["train"]) == set(periods) == set(WIDTHS), "01§5：缺少或增加了输入宽度")
    for i, end in enumerate((23, 27)):
        full, slim = (periods[w][i] for w in WIDTHS)
        for period in (full, slim):
            fields(period, "panel eval_users view_sha256")
        require(full["panel"] == slim["panel"] and full["panel"] in {
                    "yambda_5b/" + anchor for anchor in first_round.DEVELOPMENT[end]}
                and valid_hash(full["eval_users"]) == slim["eval_users"], "01§8：两类输入的开发期或用户不符")
    views = []
    for w in WIDTHS:
        groups = proposal["train"][w]
        require(set(groups) == ({"1", "11", "19"} if w == "346" else {"1", "11"})
                and all(len(paths) == 5 for paths in groups.values()) and len(periods[w]) == 2,
                "01§5：投影或窗口不全")
        views.extend(valid_hash(v) for paths in groups.values() for v in paths)
        views.extend(valid_hash(p["view_sha256"]) for p in periods[w])
    require(len(set(views)) == 29, "01§5：不同宽度、任务或时期复用了同一投影")


def _assemble(proposal, nomination):
    _check(proposal)
    key = digest(proposal)
    context = digest([key, proposal["matrix_sha256"], proposal["projection_sha256"]])
    trees = {x["arm"]: x["recipe_sha256"] for x in proposal["tree_search"]["grid"]}

    def panels(arm):
        n = TASKS.get(arm, 1)
        tasks = list((space.TASKS + space.WEEK_TARGETS)[:n])
        return [dict(view_sha256=v, task_order=tasks) for v in proposal["train"][_width(arm)][str(n)]]

    fits = study._training("tune", key, SEEDS, trees, {k: panels(k) for k in trees})
    jobs = list(fits)
    requests = []
    if nomination is not None:
        fields(nomination, "selection reports_sha256 validation_sha256 population_sha256 records")
        selected, records = nomination["selection"], nomination["records"]
        for k in ("reports_sha256", "validation_sha256", "population_sha256"):
            valid_hash(nomination[k])
        require(set(selected) == set(WIDTHS) and all(selected[w] in trees and _width(selected[w]) == w for w in WIDTHS)
                and set(records) == {j["job_id"] for j in fits}
                and len({valid_hash(v) for v in records.values()}) == len(fits),
                "04§3：缺选树凭证或对照宽度不符")
        active = digest([context, nomination])
        recipes = {k: proposal["recipes"][k] for k in proposal["order"]}
        models = study._training("followup", active, SEEDS, recipes, {k: panels(k) for k in recipes})
        chosen = [j for j in fits if j["arm"] in selected.values()]
        scores = [s for j in models + chosen
                  for s in study._forecast("followup", active, [j], proposal["periods"][_width(j["arm"])])]
        jobs.extend(models + scores)
        pairs = list(proposal["comparisons"])
        for candidate in ("full", "no-items"):
            for role in ("frozen", "same_input"):
                tree = selected["346" if role == "frozen" else _width(candidate)]
                pairs.append(dict(candidate=candidate, reference=tree, factor=role,
                                  comparison_id=digest([active, candidate, tree, role])))
        requests = study._questions("followup", active, pairs, proposal["protocol"], scores, proposal["periods"]["346"])
    require(len({j["fingerprint"] for j in jobs}) == len({j["job_id"] for j in jobs}) == len(jobs)
            and len({q["request_sha256"] for q in requests}) == len(requests),
            "03§4.2：重复训练、推理或选优查询")
    value = dict(schema_version=SCHEMA, state="draft", registrable=False, promoted=False, training_authorized=False,
                 **{k: proposal[k] for k in ("round_id", "max_card_hours", "matrix_sha256", "projection_sha256")},
                 proposal=proposal, proposal_sha256=key, study_sha256=context, nomination=nomination,
                 jobs=jobs, comparisons=requests, next="register_questions" if nomination else "register_training_search",
                 counts=dict(COUNTS) if nomination else dict.fromkeys(COUNTS, 0) | {"cpu_train": len(fits)})
    return dict(value, graph_sha256=digest(value))


def build(code, round_id, max_card_hours, matrix, bound, reports=None):
    proposal = _proposal(code, round_id, max_card_hours, matrix, bound)
    return _assemble(proposal, None if reports is None else _select(proposal, reports))


def complete(tune, reports):
    """03§5.1：一次调用只扫描一次特征。后半段使用本次刚复核过的全量只读摘要。"""
    proposal = tune["proposal"]
    require(digest(_assemble(proposal, None)) == digest(tune), "04§3：原训练范围有变化")
    return _assemble(proposal, _select(proposal, reports))


def verify(graph, packet):
    """核对完整问题，含所有落选树的启动凭证，不能用同配方的重跑替代已冻结的原树。"""
    expected = _assemble(graph["proposal"], graph["nomination"])
    require(digest(expected) == digest(graph) and expected["proposal"]["scope"] == packet["scope"],
            "04§3–4：全量请求、树基准或原始反馈范围漂移")
    records = {x["fingerprint"]: x["record_sha256"] for x in packet["jobs"]}
    require({j["job_id"]: records.get(j["fingerprint"]) for j in graph["jobs"] if j["phase"] == "tune"}
            == graph["nomination"]["records"], "04§3：调参回执与整轮启动记录不符")
