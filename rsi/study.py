"""M9 §10、04§4：把首轮、训练侧选树及可选的 VQ 消融编成可复验的任务清单。

宿主只产生草案。授权、原子领取、复查剩余预算和签名都由受保护端完成。
"""

import argparse
from pathlib import Path
import sys

from rsi import first_round, guard, projections, space
from rsi.schema import Blocked, canonical, digest, plain, require, save


def _primary(value):
    """只提取单任务。完整清单由 projections.bind 先逐窗核对。"""
    rows = [{k: v for k, v in row.items() if k != "tasks"} for row in value["views"]
            if row["tasks"] == [space.TASKS[0]]]
    return dict(evidence_sha256=value["evidence_sha256"], views=rows)


def _bind(plan, projected):
    # 两次检查有各自的可见字段。重复项必须引用同一份回执、时点及应评清单。
    same = [*projected["train"]["1"], *projected["evaluation"]]
    require(plan["coverage_sha256"] == projected["evidence_sha256"]
            and len(same) == len(plan["inputs"]) and all(
                original == {k: view[k] for k in original}
                for original, view in zip(plan["inputs"], same, strict=True)),
            "01§9、04§3：首轮和消融用的主任务窗口或输入发生变化")


def _training(phase, context, seeds, recipes, panels):
    jobs = []
    for seed in seeds:
        for arm, recipe_sha256 in recipes.items():
            views = panels[arm]
            job = dict(phase=phase, role="train", arm=arm, seed=seed, job_id=f"{arm}-{seed}-fit",
                       backend="cpu" if phase == "tune" else "npu", recipe_sha256=recipe_sha256,
                       view_sha256=[v["view_sha256"] for v in views],
                       task_order=views[0].get("task_order", [space.TASKS[0]]), model=None)
            jobs.append(dict(job, fingerprint=digest([context, job])))
    return jobs


def _forecast(phase, context, training, periods):
    # 推理只继承同臂、同种子训练。第二期不能继承第一期的预测或额外训练。
    jobs = []
    for parent in training:
        for view in periods:
            arm, seed = parent["arm"], parent["seed"]
            anchor = view["panel"].split("/")[1]
            job = dict(phase=phase, role="predict", arm=arm, seed=seed, job_id=f"{arm}-{seed}-{anchor}",
                       backend=parent["backend"], model=parent["fingerprint"], panel=view["panel"],
                       view_sha256=view["view_sha256"], eval_users_sha256=view["eval_users"])
            jobs.append(dict(job, fingerprint=digest([context, job])))
    return jobs


def _questions(phase, context, comparisons, protocol, predictions, periods):
    by_key = {(job["arm"], job["seed"], job["panel"]): job["fingerprint"] for job in predictions}
    rows = []
    for view in periods:
        for edge in comparisons:
            pair = {side: [by_key[edge[side], s, view["panel"]] for s in protocol["seeds"]]
                    for side in ("candidate", "reference")}
            record = dict(phase=phase, panel=view["panel"], comparison_id=edge["comparison_id"],
                          factor=edge["factor"], candidate=edge["candidate"], reference=edge["reference"],
                          predictions=pair, protocol=protocol, eval_users_sha256=view["eval_users"])
            rows.append(dict(record, request_sha256=digest([context, record])))
    return rows


def _first(plan, choice):
    selected = choice["selection"]
    candidate, ablation = plan["primary"], plan["ablation"]
    # 02§7、04§3：对照相同才复用调参和预测。保留两个问题，不能把两条查询去重成一次。
    edges = [dict(candidate=candidate, reference=selected, factor=q["reference"],
                  comparison_id=q["question_id"]) for q in choice["requests"]]
    edges.append(dict(candidate=candidate, reference=ablation, factor=plan["changed_factor"],
                      comparison_id=digest([digest(plan), ablation, candidate])))
    objective = plan["objective"]
    protocol = {k: objective[k] for k in ("mode", "expect", "delta", "n_boot", "bootstrap_seed", "view",
                                          "check_fusion")}
    protocol.update(seeds=plan["seeds"], frozen_weights=True)
    return edges, protocol


def _graph(plan, matrix, projected, reports):
    proposal_key = digest(plan)
    selection = first_round.nominate(plan, reports) if reports is not None else None
    # 加入消融或收到训练侧回执都不改变已经发出的调参任务标识。
    train, periods = plan["inputs"][:-2], plan["inputs"][-2:]
    trees = {item["arm"]: item["recipe_sha256"] for item in plan["tree_search"]["grid"]}
    fits = _training("tune", proposal_key, plan["seeds"], trees, dict.fromkeys(trees, train))
    jobs = list(fits)
    checks = []
    if selection is not None:
        context = digest([proposal_key, selection])
        recipes = plan["network_recipes"]
        models = _training("first", context, plan["seeds"], recipes, dict.fromkeys(recipes, train))
        # 首轮只对选定的树做推理，不重训候选树，也不使用判定结果重新选择树。
        allowed = models + [j for j in fits if j["arm"] == selection["selection"]]
        predictions = _forecast("first", context, allowed, periods)
        jobs.extend(models + predictions)
        pairs, protocol = _first(plan, selection)
        checks.extend(_questions("first", context, pairs, protocol, predictions, periods))
        if matrix is not None:
            context = digest([context, projected["inputs_sha256"], digest(matrix)])
            views = {arm: projected["train"][str(data["n_tasks"])] for arm, data in matrix["arms"].items()}
            configs = {arm: data["recipe_sha256"] for arm, data in matrix["arms"].items()}
            variants = _training("vq", context, plan["seeds"], configs, views)
            scores = _forecast("vq", context, variants, periods)
            jobs.extend(variants + scores)
            checks.extend(_questions("vq", context, matrix["comparisons"], matrix["protocol"], scores, periods))
    require(len({job["job_id"] for job in jobs}) == len({job["fingerprint"] for job in jobs}) == len(jobs)
            and len({c["request_sha256"] for c in checks}) == len(checks),
            "03§4.2：出现重复训练、推理或判定请求")
    counts = {f"{d}_{r}": sum(j["role"] == r and j["backend"] == d for j in jobs)
              for d in ("cpu", "npu") for r in ("train", "predict")}
    # 在任何选参之前就能冻结范围。新增消融或更换任何投影都必须另行核对范围摘要。
    study_key = digest([proposal_key, digest(matrix) if matrix else None,
                        projected["inputs_sha256"] if projected else None])
    return dict(schema_version="m9-study-v1", round_id=plan["round_id"], state="draft", registrable=False,
                study_sha256=study_key,
                training_authorized=False, promoted=False, proposal_sha256=proposal_key,
                projection_sha256=projected["inputs_sha256"] if projected else None,
                matrix_sha256=digest(matrix) if matrix else None, nomination=selection,
                max_card_hours=plan["max_card_hours"], jobs=jobs, comparisons=checks, counts=counts,
                next="register_training_search" if not selection else "register_questions",
                disclosures=["任务标识仅用于对账，不能替代登记签名、实际回执或预算余额。",
                             "两项树对照仅在保护端证明基准与同输入对照一致时复用产物。",
                             "消融先后可按首轮反馈调整，不能扩大预登记范围或自动晋级。"])


def build(code, round_id, max_card_hours, *, evidence, catalog, views, include_vq=False, reports=None):
    """给定完整视图重建全部依赖。未收到训练侧选参回执时不列出推理和评测任务。"""
    code, views = plain(code), plain(views)
    matrix = projected = None
    if include_vq:
        reference = first_round._document(code / "recipes/joint_VQ.json")
        matrix = space.matrix(reference, "five")
        projected = projections.bind(reference, "five", evidence, catalog, views)
        catalog = _primary(catalog)
    plan = first_round.propose(code, round_id, max_card_hours, evidence=evidence, catalog=catalog, views=views)
    require(plan["inputs"] and plan["coverage_sha256"], "01§5：缺本轮开发视图")
    if projected:
        _bind(plan, projected)
    value = _graph(plan, matrix, projected, reports)
    return dict(value, graph_sha256=digest(value))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--code-root", type=Path, default=guard.SOURCE)
    p.add_argument("--round-id", required=True)
    p.add_argument("--max-card-hours", type=float, required=True)
    p.add_argument("--include-vq", action="store_true")
    for name in ("evidence", "catalog", "views", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--trials", type=Path)
    p.add_argument("--verify", action="store_true", help="逐字节复核已保存的任务清单，不覆盖")
    args = p.parse_args(argv)
    try:
        out = plain(args.out)
        for path in (guard.SOURCE, args.code_root, args.evidence, args.catalog, args.views, args.trials):
            if path is not None:
                guard.disjoint(plain(path), out)
        require(not out.exists() or (out.is_file() and out.stat().st_nlink == 1),
                "03§1：清单输出须为独立普通文件")
        document = first_round._document
        result = build(args.code_root, args.round_id, args.max_card_hours,
                       evidence=document(args.evidence), catalog=document(args.catalog), views=args.views,
                       reports=document(args.trials) if args.trials else None, include_vq=args.include_vq)
        if args.verify:
            require(out.is_file() and out.read_bytes() == canonical(result) + b"\n",
                    "03§5：清单和独立重建结果不同")
        else:
            save(out, result)
        print(canonical({k: result[k] for k in ("graph_sha256", "counts", "next", "training_authorized",
                                                "registrable")}).decode())
        return 0
    except (Blocked, OSError, RuntimeError, TypeError, ValueError, KeyError, IndexError, AttributeError):
        print("01§5、02§7、03§4.2：任务清单缺少有效的独立输入或已有内容发生变化", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
