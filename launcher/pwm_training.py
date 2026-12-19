"""00§5.2、03§4.2：独立开发区起草，待全量复核。v2 仅训练的用户状态演化研究。"""

import math

from launcher import core, round_jobs, service
from rsi import first_round, pwm_pilot, study, windows
from rsi.recorded import valid_hash
from rsi.schema import canonical, digest, identifier, number, plain, read, require


# 00§4：即使宿主计划已获准加载，也不能从新计划自动推导新的目标或变更类别。
# 含 5 窗、7 臂、各 3 个固定种子和完整配方。更换其中任何一项须独立审核。
GOAL = "1f900dbee9c46afac031fb244c747fa2d90fee3d4a8d724881766003bd9e30af"
CLASSES = "23f228ca4ec4bb089cc065bb5e324fabaaf9cdfec1f4c86efa03bb298b08fe00"


def check_scope(record):
    b, t = record["budget"], record["template"]
    if not service.training_only(record):
        require(b["goal_sha256"] != GOAL and b["classes_sha256"] != CLASSES,
                "00§4：训练内范围不能用于普通跨期任务")
        return
    require((b["goal_sha256"], b["classes_sha256"]) == (GOAL, CLASSES)
            and t["truth_sha256"] == {} and b["rounds"] - b["prior_rounds"] == 1
            and b["trials"] - b["prior_trials"] >= 21
            and 0 < number(t["site"]["seconds"], integer=True) <= 7200,
            "00§4、03§4：训练内研究仅允许批准的单轮、七臂、三种子和周模型时限")


def proposal(code):
    pair = pwm_pilot.recipes(code / "recipes")
    plan = pwm_pilot.outline(pair)
    require(digest(plan["goal"]) == GOAL and digest(plan["classes"]) == CLASSES
            and plan["classes"]["recipes"] == {k: digest(v) for k, v in pair.items()},
            "00§4：训练内目标、对照或变更类别漂移")
    return dict(pair=pair, goal=plan["goal"], classes=plan["classes"])


def build(*, code, round_id, max_card_hours, evidence, views, catalog):
    """01§8：先核对五个名称、窗口与角色。只打开这五个投影，不构造预测或评测请求。"""
    coverage = windows.verify(evidence)
    train = [w for w in coverage["windows"] if w["use"] == "training"]
    require([w["feature_end"] for w in train] == [11, 13, 15, 17, 19]
            and all(row["role"] == "train" for row in catalog["views"]),
            "01§8：仅接受五个训练窗")
    inputs = first_round._views(plain(views), catalog, dict(coverage, windows=train), evidence)
    require({p.name for p in views.iterdir()} == {r["anchor"] for r in catalog["views"]},
            "01§8：冻结快照含额外视图")
    round_jobs._check_inputs(dict(views=views), catalog["views"], {})
    plan = proposal(code)
    require(number(max_card_hours) > 0, "03§4：单轮额度须为正数")
    context = digest([identifier(round_id), number(max_card_hours), catalog, inputs, plan])
    # 先分配完整对照与两个基线的九项，再分配消融。同一批准中途不因分数改变任务。
    jobs = []
    for arm in plan["classes"]["main"] + list(plan["classes"]["controls"]):
        recipes = {arm: plan["classes"]["recipes"][arm]}
        jobs.extend(study._training("pwm_train", context, plan["goal"]["seeds"], recipes, {arm: inputs}))
    require(len({(j["arm"], j["seed"]) for j in jobs}) == 21
            and len({j["fingerprint"] for j in jobs}) == len(jobs) == 21
            and {j["arm"] for j in jobs} == set(plan["pair"])
            and all(j["role"] == "train" and j["backend"] == "npu" and j["model"] is None
                    and j["task_order"] == ["drop_50"] and j["seed"] in (17, 29, 43)
                    and j["recipe_sha256"] == plan["classes"]["recipes"][j["arm"]]
                    and j["view_sha256"] == [v["view_sha256"] for v in catalog["views"]] for j in jobs),
            "04§2、03§4：只允许三种子纯单网独立训练")
    graph = dict(round_id=round_id, max_card_hours=max_card_hours, proposal_sha256=context,
                 study_sha256=digest([context, jobs]), matrix_sha256=None, jobs=jobs, comparisons=[])
    return dict(graph, graph_sha256=digest(graph))


def check_book(ctx, book):
    """授权、图、配方和已扣次数逐项一致。恢复时不能合入其他图的派发。"""
    keys = {j["fingerprint"] for j in ctx.tune["jobs"]}
    done, pending, b = set(book["done"]), set(book["pending"]), ctx.budget
    require(book["phase"] == "pwm_train" and ctx.judge is None and not book["history"]
            and ctx.tune["study_sha256"] == ctx.permit["study_sha256"]
            and digest(book["graph"]) == digest(ctx.tune)
            and digest(book["proposal"]) == digest(proposal(ctx.paths["code"]))
            and not done.intersection(pending) and done.union(pending) <= keys
            and book["queries"] == b["prior_queries"]
            and book["trials"] == b["prior_trials"] + len(done) + len(pending),
            "03§4.2：训练图、配方或结算与签发不一致")


def check_job(ctx, job):
    require(ctx.judge is None and job["role"] == "train" and job["backend"] == "npu"
            and ctx.tune["study_sha256"] == ctx.permit["study_sha256"]
            and any(canonical(job) == canonical(approved) for approved in ctx.tune["jobs"])
            and digest(ctx.pair[job["arm"]]) == job["recipe_sha256"]
            and [v["role"] for v in ctx.settings["catalog"]["views"]] == ["train"] * 5,
            "00§4、01§8：派发任务不在核准的训练范围内")


def check_trial(registry, log):
    """03§4.2：每项只能有一次启动。重复行、缺失或不同费用均拒绝。"""
    path = plain(registry / core.TRIALS_FILE)
    expected = {k: log[k] for k in ("run_id", "question_id", "exit_code", "card_hours", "started_at")}
    require(path.stat().st_nlink == 1 and len(path.read_bytes().splitlines()) == 1
            and canonical(read(path)) == canonical(dict(expected, parent=None))
            and not log["parents"] and not log["inherited"] and log["question_id"] == registry.name,
            "03§1.1、§4.2：登记行或权重来源不符")


def diagnostic(report, job):
    """03§3：只摘取末轮训练内诊断。保持原精度，不在启动器计算评测指标或选择轮次。"""
    epochs, metrics = report["epochs"], report["metrics"]
    counts = [number(a["n_train"], integer=True, minimum=1) for a in report["anchors"]]
    n_val = number(metrics["n_val"], integer=True, minimum=1)
    require(len(counts) == 5 and [e["epoch"] for e in epochs] == list(range(1, 11))
            and all(e["n_train"] == sum(counts) and e["n_val"] == n_val for e in epochs)
            and metrics["n_train"] == report["val_split"]["n_train"] == sum(counts)
            and report["val_split"]["n_val"] == n_val and report["val_split"]["fraction"] == 0.25
            and report["training_order"] == ["shard"] * 5 and not report["pretrain_panels"]
            and all(not a["auxiliary"] for a in report["anchors"]),
            "03§3、04§2：窗口、配对步数、留出或目标不符")
    values = {}
    for name in ("val_auc", "val_ap"):
        value = number(metrics[name])
        require(value <= 1 and round(value, 6) == epochs[-1][name], "04§3：验证指标不属于末轮")
        values[name] = value
    order = {k: valid_hash(report["order_fingerprint"][k]) for k in ("train", "val")}
    # 逐窗凑批，不能对五窗总人数只向上取整一次。该值是按输入复核的预期步数。
    return dict(arm=job["arm"], seed=job["seed"], fingerprint=job["fingerprint"],
                recipe_sha256=job["recipe_sha256"], population=round_jobs.population(report),
                order=order, n_train=sum(counts), n_val=n_val, expected_steps=10*sum((n+511)//512 for n in counts),
                parameters=number(report["model"]["n_params"], integer=True, minimum=1),
                peak_bytes=number(report["memory"]["peak_bytes"], integer=True, minimum=1), **values)


def publish(ctx, book):
    """03§4：逐项重读已签结算、启动器登记和封存产物。无评测查询、预测、后续轮或晋级。"""
    from launcher import dispatch, round_service

    check_book(ctx, book)
    graph, done = book["graph"], book["done"]
    registered = dict(graph=graph, proposal=book["proposal"], budget=ctx.budget)
    require(not book["pending"] and len(done) == 21 and not graph["comparisons"]
            and canonical(dispatch._message(ctx, "register-" + graph["graph_sha256"])) == canonical(registered)
            and digest(read(ctx.paths["state"] / ("register-" + graph["graph_sha256"] + ".json")))
            == book["registration"], "03§4.2：登记不符或训练未全部结算")
    rows, orders, sizes = [], {}, {}
    for job in graph["jobs"]:
        round_service._alive(ctx)
        key = job["fingerprint"]
        log, report = round_jobs.inspect(ctx, job)
        charge = number(log["card_hours"])
        receipt = core.record_digest(log)
        require(log["exit_code"] == 0 and 0 < charge <= 2
                and canonical(dispatch._message(ctx, "settled-" + key)) == canonical(log)
                and done[key] == dict(receipt=receipt, cost=charge, exit_code=0),
                "03§4.2：封存训练、签名结算和账本不一致")
        row = diagnostic(report, job)
        require(orders.setdefault(job["seed"], row["order"]) == row["order"]
                and sizes.setdefault(job["arm"], row["parameters"]) == row["parameters"],
                "03§3：同种子读序或同臂参数量不符")
        rows.append(dict(row, receipt=receipt, card_hours=charge))
    own = math.fsum(r["card_hours"] for r in rows)
    require(len({r["population"] for r in rows}) == 1 and len({r["receipt"] for r in rows}) == 21
            and math.isclose(own, book["round_hours"], rel_tol=1e-12)
            and math.isclose(own + ctx.budget["prior_card_hours"], book["hours"], rel_tol=1e-12),
            "03§4.2、04§3：训练人群、唯一回执或卡时不一致")
    arms = {}
    for arm in (*book["proposal"]["classes"]["main"], *pwm_pilot.CHANGES):
        parent = "pwm_base" if arm in pwm_pilot.CHANGES else None
        hours = math.fsum(r["card_hours"] for r in rows if r["arm"] == arm)
        arms[arm] = dict(parent=parent, trials=3, hours=hours, lineage_trials=6 if parent else 3,
                         lineage_hours=hours + (arms[parent]["hours"] if parent else 0))
    packet = dict(schema_version="m9-pwm-pilot-feedback-v1", split="train_holdout", rows=rows,
                  graph_sha256=graph["graph_sha256"], study_sha256=graph["study_sha256"],
                  registration_sha256=book["registration"], env_id=ctx.record["env_id"],
                  protected_sha256=ctx.record["protected_sha256"], trials=len(rows), card_hours=own,
                  predictions=0, queries=0, registrable=False, promoted=False)
    item = dict(arms=arms, graph=graph["graph_sha256"], proposal=book["proposal"], feedback=digest(packet),
                own_trials=len(rows), own_hours=own, trials=book["trials"], hours=book["hours"],
                queries=book["queries"])
    round_service._publish(ctx, "round-1", dict(packet=packet, summary=item,
                           budget_id=ctx.budget["budget_id"], promoted=False))
    book["history"].append(item)
    book["stop"] = "round_limit"
