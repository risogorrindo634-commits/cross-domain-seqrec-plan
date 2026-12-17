"""02§6：逐期调用评测器，核对问题和种子绑定，只保存允许展示的聚合字段。"""

from rsi import artifact_check as audit
from rsi.guard import argv, plain
from rsi.plan import verify
from rsi.runner import invoke, location, signing
from rsi.schema import digest, file_hash, read, require


def inputs(runtime, policy, plan, view, settled) -> dict:
    task = policy["task"]
    anchor = view["panel"].split("/")[1]
    ids, features, by_seed = {}, set(), {}
    for arm in ("candidate", "reference"):
        ids[arm] = []
        recipe = plan["manifest"][arm]
        for seed in policy["seeds"]:
            stamp = settled[arm, seed]
            model = location(runtime, plan, arm, seed)
            forecast = location(runtime, plan, arm, seed, anchor)
            train, report = audit.training(model, policy, plan, recipe, seed)
            features.add(report["model"]["meta_fingerprint"])
            if seed in by_seed:
                audit.same_training_population(by_seed[seed], report, fingerprint=report["model"]["meta_fingerprint"],
                                               views=plan["train"])
            else:
                by_seed[seed] = report
            pred = audit.prediction(forecast, policy, plan, model, train, view)
            audit.premise(digest(train) == stamp["access_sha256"] and train["run_id"] == stamp["run_id"]
                          and stamp["predictions"][anchor] == {"run_id": pred["run_id"], "record_sha256": digest(pred)}
                          and pred["task"] == task, "运行记录与计划不一致")
            if "charges" in stamp:
                charges = [v for v in stamp["charges"] if v["stage"] == view["panel"]]
                audit.premise(stamp["charges"][0] == audit.charge(train, policy, "train")
                              and charges == [audit.charge(pred, policy, view["panel"])],
                              "03§4.2：训练或推理的实际计费与结算不一致")
            else:
                audit.premise(policy["backend"] == "cpu", "03§4.2：缺少逐期 NPU 计费记录")
            ids[arm].append(pred["run_id"])
        root = location(runtime, plan, arm, policy["seeds"][0], anchor).parent
        audit.premise({p.name for p in root.iterdir()} == {f"seed_{s}" for s in policy["seeds"]},
                      "缺种子或多出未登记目录")
    audit.premise(len(features) == 1, "推理特征定义不一致")
    return ids


def evaluate(runtime, journal, plan) -> list[dict]:
    policy = journal.policy
    verify(runtime, policy, plan)
    card = plan["card_id"]
    rows = journal.snapshot()
    journal.ready(rows)
    settled = {(r["arm"], r["seed"]): r for r in rows if r["event"] == "settled" and r["card_id"] == card}
    audit.premise(len(settled) == 2 * len(policy["seeds"]) and all(r["code"] == "DONE" for r in settled.values()),
                  "训练或预测未全部完成")
    # 先核对两期，再发出任何查询。故障重启时只可重收集已存的比较文件。
    prepared = [(v, inputs(runtime, policy, plan, v, settled)) for v in plan["evaluation"]]
    out = []
    for view, runs in prepared:
        anchor = view["panel"].split("/")[1]
        dest = plain(runtime.ledger / "comparisons" / card / anchor)
        with journal.locked() as rows:
            journal.ready(rows)
            require(not dest.exists() and not any(r["event"] == "query" and r["card_id"] == card
                    and r["panel"] == view["panel"] for r in rows),
                    "07§2.4：已查询或存在未对账结果，禁止重复查询", "DUPLICATE")
            journal._append(rows, "query", card_id=card, panel=view["panel"], population=view["eval_users"],
                            question_sha256=plan["question_sha256"], receiver="supervised", used_for_selection=True)
        roots = [location(runtime, plan, arm, policy["seeds"][0], anchor).parent
                 for arm in ("candidate", "reference")]
        cmd = argv("evaluator.cli", "compare", *signing(runtime.work), "--candidate", roots[0],
                   "--reference", roots[1], "--panel", runtime.work / "inputs/synthetic" / anchor,
                   "--task", policy["task"], "--view", "oot", "--expect", plan["question"]["expect"],
                   "--delta", policy["delta"], "--n-boot", policy["n_boot"], "--seed", policy["bootstrap_seed"],
                   "--out", dest)
        rc, timeout = invoke(cmd, runtime.code, runtime.ledger / "full_logs" / card / (anchor + ".log"),
                             policy["limits"]["timeout_seconds"])
        audit.premise(not timeout and rc == 0, "评测器拒绝或未完成")
        path = dest / "comparison.json"
        payload = read(path)
        summary = audit.comparison(payload, policy, plan, view, runs)
        out.append(journal.log("comparison", card_id=card, panel=view["panel"], question_id=plan["question_id"],
                               question_sha256=plan["question_sha256"], comparison_sha256=file_hash(path),
                               judgement=summary, signed=True, registrable=False, formal=False))
    return out
