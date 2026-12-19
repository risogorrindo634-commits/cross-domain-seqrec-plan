"""00§5.2、03§4.2：独立开发区起草，待全量复核。v2 仅训练的用户状态演化研究。"""

from copy import deepcopy
import math

from launcher import core, device_pool, round_jobs, service
from panel_io import integrity
from rsi import first_round, pwm_pilot, study, windows
from rsi.recorded import valid_hash
from rsi.schema import canonical, digest, identifier, number, plain, read, recipe, require


def proposal(code, budget=None):
    """00§4：启动器从实际配方复算两个摘要，须与独立服务绑定的本批内容一致。"""
    plan = pwm_pilot.proposal(code)
    goal, classes, pair = plan["goal"], plan["classes"], plan["pair"]
    if budget is not None:
        require(all(digest(plan[k]) == budget[k + "_sha256"] for k in ("goal", "classes")),
                "00§4：目标、允许变更或配方与授权不符")
    seeds = goal["seeds"]
    require(goal["route"] == "pwm-yambda-v1" and goal["task"] == round_jobs.TASK
            and goal["train_ends"] == [11, 13, 15, 17, 19] and goal["labels"] == "train"
            and goal["metric_source"] == "last_epoch_train_holdout" and not goal["test_queries"]
            and not goal["promoted"] and len(seeds) == len(set(seeds)) >= 3
            and all(type(s) is int for s in seeds), "01§8、02§6：仅允许训练窗配对监督")
    names = classes["main"] + list(classes["controls"])
    require(len(names) == len(set(names)) and set(names) == set(pair)
            and {goal["reference"], goal["primary"], classes["parent"]} <= set(classes["main"])
            and classes["recipes"] == {k: digest(v) for k, v in pair.items()},
            "04§4：缺少对照、父候选或配方不符")
    for name, config in pair.items():
        recipe(config)
        train = config["train"]
        require(identifier(name) == config["name"] and train == pair[goal["reference"]]["train"]
                and train["joint"] is True and not train.get("pretrain_epochs")
                and train["stream_order"] == "shard" and train["val_fraction"] == 0.25
                and not config["model"].get("tasks") and not config["model"].get("use_shortcut"),
                "04§2：仅允许配对的主任务纯单网训练")
    return plan


def check_scope(record):
    b, t = record["budget"], record["template"]
    if not service.training_only(record):
        plan = pwm_pilot.proposal(integrity.repo_root())
        require(all(digest(plan[k]) != b[k + "_sha256"] for k in ("goal", "classes")),
                "00§4：训练内范围不能用于普通跨期任务")
        return
    plan = proposal(integrity.repo_root(), b)
    if device_pool.active(b):
        require(b["family_sha256"] == device_pool.plan_family(plan)
                and b["workload_sha256"] == device_pool.workload(plan)
                and t["max_card_hours"] == device_pool.job_hours(plan, t["site"]["seconds"]),
                "03§4.2：设备范围与当前模型类别或预留不一致")
        return
    require(t["truth_sha256"] == {} and b["rounds"] > b["prior_rounds"]
            and b["trials"] - b["prior_trials"] >= len(plan["pair"]) * len(plan["goal"]["seeds"])
            and 0 < number(t["site"]["seconds"], integer=True) <= 7200,
            "00§4、03§4：禁止真值，须在授权余额和周模型时限内完成配对")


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
    # 主比较优先，随后分配消融。同一批准中途不因分数改变任务。
    jobs = []
    for arm in plan["classes"]["main"] + list(plan["classes"]["controls"]):
        recipes = {arm: plan["classes"]["recipes"][arm]}
        jobs.extend(study._training("pwm_train", context, plan["goal"]["seeds"], recipes, {arm: inputs}))
    expected = {(k, s) for k in plan["pair"] for s in plan["goal"]["seeds"]}
    require({(j["arm"], j["seed"]) for j in jobs} == expected
            and len({j["fingerprint"] for j in jobs}) == len(jobs) == len(expected)
            and all(j["role"] == "train" and j["backend"] == "npu" and j["model"] is None
                    and j["task_order"] == [round_jobs.TASK]
                    and j["recipe_sha256"] == plan["classes"]["recipes"][j["arm"]]
                    and j["view_sha256"] == [v["view_sha256"] for v in catalog["views"]] for j in jobs),
            "04§2、03§4：只允许已登记的配对纯单网独立训练")
    graph = dict(round_id=round_id, max_card_hours=max_card_hours, proposal_sha256=context,
                 study_sha256=digest([context, jobs]), matrix_sha256=None, jobs=jobs, comparisons=[])
    return dict(graph, graph_sha256=digest(graph))


def batch(ctx, index):
    """03§4.2：优先同轮派完，单轮上限较小时按整组种子分轮。不扩充已批任务。"""
    graph, b = ctx.tune, ctx.budget
    if device_pool.active(b):
        # 只派发已冻结的这一批。不从空闲时长构造新任务或重放历史任务。
        return deepcopy(graph) if index == 0 else None
    jobs = graph["jobs"]
    seeds = len({j["seed"] for j in jobs})
    count = len(jobs) // seeds
    capacity = int(graph["max_card_hours"] * 3600 // ((ctx.record["site"]["seconds"] + 1) * seeds))
    # 剩余轮次不足以按最坏时长拆分时，仍由 claim 依实际余额缩短本次预留。
    width = seeds * max(capacity, math.ceil(count / (b["rounds"] - b["prior_rounds"])))
    if index * width >= len(jobs):
        return None
    part = deepcopy(dict(graph, jobs=jobs[index*width:(index+1)*width]))
    del part["graph_sha256"]
    return dict(part, graph_sha256=digest(part))


def check_book(ctx, book):
    """授权、图、配方和已扣次数逐项一致。恢复时不能合入其他图的派发。"""
    prior = set()
    for index, item in enumerate(book["history"]):
        previous = batch(ctx, index)
        require(previous is not None and item["graph"] == previous["graph_sha256"]
                and item["own_trials"] == len(previous["jobs"]), "03§4.2：历史分轮与登记不一致")
        prior.update(j["fingerprint"] for j in previous["jobs"])
    current = batch(ctx, len(book["history"]))
    done, pending, b = set(book["done"]), set(book["pending"]), ctx.budget
    require(book["phase"] == "pwm_train" and ctx.judge is None and current is not None
            and ctx.tune["study_sha256"] == ctx.permit["study_sha256"]
            and digest(book["graph"]) == digest(current)
            and digest(book["proposal"]) == digest(proposal(ctx.paths["code"], b))
            and not done.intersection(pending) and prior <= done
            and (done - prior) | pending <= {j["fingerprint"] for j in current["jobs"]}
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


def diagnostic(report, job, train):
    """03§3：只摘取末轮训练内诊断。保持原精度，不在启动器计算评测指标或选择轮次。"""
    epochs, metrics = report["epochs"], report["metrics"]
    counts = [number(a["n_train"], integer=True, minimum=1) for a in report["anchors"]]
    n_val = number(metrics["n_val"], integer=True, minimum=1)
    steps = number(train["epochs"], integer=True, minimum=1)
    size = number(train["batch_size"], integer=True, minimum=1)
    require(len(counts) == 5 and [e["epoch"] for e in epochs] == list(range(1, steps + 1))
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
                order=order, n_train=sum(counts), n_val=n_val, expected_steps=steps*sum((n+size-1)//size for n in counts),
                parameters=number(report["model"]["n_params"], integer=True, minimum=1),
                peak_bytes=number(report["memory"]["peak_bytes"], integer=True, minimum=1), **values)


def _lineage(plan, rows):
    """03§4.2：父项可在之前的批次中。这里只归属成本，实际用量以启动器逐项结算为准。"""
    classes = plan["classes"]
    costs = {}
    for row in rows:
        costs.setdefault(row["arm"], []).append(row["card_hours"])
    arms = {}
    for name, own in costs.items():
        parent = classes["parent"] if name in classes["controls"] else None
        all_costs = own + (costs[parent] if parent else [])
        arms[name] = dict(parent=parent, trials=len(own), hours=math.fsum(own),
                          lineage_trials=len(all_costs), lineage_hours=math.fsum(all_costs))
    return arms


def publish(ctx, book):
    """03§4：按原计划接续。只回传已签训练诊断，不创建新候选、预测、评测查询或晋级。"""
    from launcher import dispatch, round_service

    check_book(ctx, book)
    graph, done = book["graph"], book["done"]
    registered = dict(graph=graph, proposal=book["proposal"], budget=ctx.budget)
    require(not book["pending"] and all(j["fingerprint"] in done for j in graph["jobs"])
            and not graph["comparisons"]
            and canonical(dispatch._message(ctx, "register-" + graph["graph_sha256"])) == canonical(registered)
            and digest(read(ctx.paths["state"] / ("register-" + graph["graph_sha256"] + ".json")))
            == book["registration"], "03§4.2：登记不符或训练未全部结算")
    rows, orders, sizes = [], {}, {}
    # 03§4.2：追加批次仍复核之前的同种子读序和共享人群，但不重复报账。
    for job in ctx.tune["jobs"][:len(done)]:
        round_service._alive(ctx)
        key = job["fingerprint"]
        log, report = round_jobs.inspect(ctx, job)
        charge = number(log["card_hours"])
        receipt = core.record_digest(log)
        require(log["exit_code"] == 0 and 0 < charge <= 2
                and canonical(dispatch._message(ctx, "settled-" + key)) == canonical(log)
                and done[key] == dict(receipt=receipt, cost=charge, exit_code=0),
                "03§4.2：封存训练、签名结算和账本不一致")
        row = diagnostic(report, job, ctx.pair[job["arm"]]["train"])
        require(orders.setdefault(job["seed"], row["order"]) == row["order"]
                and sizes.setdefault(job["arm"], row["parameters"]) == row["parameters"],
                "03§3：同种子读序或同臂参数量不符")
        rows.append(dict(row, receipt=receipt, card_hours=charge))
    current = rows[-len(graph["jobs"]):]
    own = math.fsum(r["card_hours"] for r in current)
    total = math.fsum(r["card_hours"] for r in rows)
    require(len({r["population"] for r in rows}) == 1 and len({r["receipt"] for r in rows}) == len(done)
            and math.isclose(own, book["round_hours"], rel_tol=1e-12)
            and math.isclose(total + ctx.budget["prior_card_hours"], book["hours"], rel_tol=1e-12),
            "03§4.2、04§3：训练人群、唯一回执或卡时不一致")
    costs = _lineage(book["proposal"], rows)
    arms = {r["arm"]: costs[r["arm"]] for r in current}
    packet = dict(schema_version="m9-pwm-pilot-feedback-v1", split="train_holdout", rows=current,
                  graph_sha256=graph["graph_sha256"], study_sha256=graph["study_sha256"],
                  registration_sha256=book["registration"], env_id=ctx.record["env_id"],
                  protected_sha256=ctx.record["protected_sha256"], trials=len(current), card_hours=own,
                  predictions=0, queries=0, registrable=False, promoted=False)
    item = dict(arms=arms, graph=graph["graph_sha256"], proposal=book["proposal"], feedback=digest(packet),
                own_trials=len(current), own_hours=own, trials=book["trials"], hours=book["hours"],
                queries=book["queries"])
    index = len(book["history"]) + 1
    round_service._publish(ctx, "round-" + str(index), dict(packet=packet, summary=item,
                           budget_id=ctx.budget["budget_id"], promoted=False))
    book["history"].append(item)
    following = batch(ctx, index)
    if following is None:
        limited = not device_pool.active(ctx.budget) and index + ctx.budget["prior_rounds"] == ctx.budget["rounds"]
        book["stop"] = "round_limit" if limited else "space_exhausted"
    else:
        book.update(graph=following, round_hours=0)
        del book["registration"]
