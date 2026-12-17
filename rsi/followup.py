"""04 §4、M9 §10：从已复核的双期草稿提出下一组可证伪单网假设。

只处理开发回传。反馈影响的候选、时期、人群、接收者与来源逐条留痕。
旧轮的卡时和问题不会自动授给新假设。模型使用的配方里不放反馈或树的任何产物。
"""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

from rsi import decide, first_round, guard, notes, priors, space
from rsi.recorded import valid_hash
from rsi.schema import Blocked, canonical, digest, identifier, plain, recipe, require, save


WEEK_TARGETS = tuple(f"partial_07_{k:02}" for k in range(1, 9))


def _experiments(matrix, route):
    """保留单标签对照。每条边固定另一因素，不把多个单项差异相加。"""
    arms, edges = {}, []
    full = matrix["arms"]["tasks11-" + route]["recipe"]
    single = matrix["arms"]["tasks1-" + route]["recipe"]

    def arm(name, source, *, items=True, average=True, week=None):
        config = deepcopy(source)
        if not items:
            # 05§3：这里要求新的 311 列物理视图和匹配树。仅把方向置零仍依赖曲目拟合产物。
            config["model"]["taste"] = "off"
        if not average:
            config["train"]["ema_samples"] = 0
        if week:
            config["model"]["first_week"] = week
            config["model"]["tasks"].extend(WEEK_TARGETS)
        recipe(config)
        arms[name] = dict(recipe=config, recipe_sha256=digest(config), columns=346 if items else 311,
                          n_tasks=len(config["model"]["tasks"]), moe=config["model"]["moe"])

    def edge(candidate, reference, factor, question):
        edges.append(dict(candidate=candidate, reference=reference, factor=factor, hypothesis=question))

    arm("main", single)
    arm("full", full)
    arm("no-items-main", single, items=False)
    arm("no-items", full, items=False)
    arm("no-ema", full, average=False)
    arm("no-items-no-ema", full, items=False, average=False)
    for mode in ("auxiliary", "marginal", "conditional"):
        arm("week-" + mode, full, week=mode)

    for rich, simple in (("full", "main"), ("no-items", "no-items-main")):
        edge(rich, simple, "supervision", "固定可见历史，增加辅助监督与区间损失能否改善四周减半预测？")
    for rich, simple in (("full", "no-items"), ("main", "no-items-main"), ("no-ema", "no-items-no-ema")):
        edge(rich, simple, "item_quality", "保持权重平均和监督不变，加入曲目方向及覆盖率是否有益？")
    for ema, base in (("full", "no-ema"), ("no-items", "no-items-no-ema")):
        edge(ema, base, "ema", "固定输入和训练步数，参数平均能否带来稳定增益？")
    edge("week-auxiliary", "full", "seven_day", "原有主头加首周十档监督是否有益？")
    edge("week-marginal", "week-auxiliary", "seven_day", "对预测档位边际化能否改善主分数？")
    edge("week-conditional", "week-marginal", "seven_day", "显式训练各档内的条件风险是否有额外收益？")
    # 实验目标也是检查整个分支。多个组成项共同改变，不能用这一对解释单项机制。
    edge("week-conditional", "full", "seven_day", "完整首周分支作为一组改动，相对原版是否改善？")
    return arms, edges


def _parents(graph, matrix, expanded, code):
    """按原清单核对三个种子的配方，避免与同名但换过实现的历史臂拼接。"""
    if expanded:
        require(graph["matrix_sha256"] == digest(matrix), "03§5.1：原消融与当前计划的任务或配方不一致")
        expected = {name: item["recipe_sha256"] for name, item in matrix["arms"].items()}
    else:
        expected = first_round._network_pair(code / "recipes")
    parents = {}
    for name, recipe_sha in expected.items():
        jobs = [j for j in graph["jobs"] if j["arm"] == name and j["role"] == "train"]
        require(sorted(j["seed"] for j in jobs) == sorted(matrix["protocol"]["seeds"])
                and len({j["recipe_sha256"] for j in jobs}) == 1
                and jobs[0]["recipe_sha256"] == recipe_sha,
                "03§5.1：反馈引用的同名父候选任务或配方不符")
        parents[name] = valid_hash(jobs[0]["recipe_sha256"])
    return parents


def propose(code, graph, packet, packet_sha256, ledger):
    """只以核验过的草稿为输入。已落盘的原六节笔记和逐期比较必须仍然一致。"""
    code = plain(code)
    summary = notes.stamp(graph, packet, packet_sha256, ledger, check_only=True)
    study, receipt = notes._document(graph), notes._document(packet, packet_sha256)
    rows = notes.verify(study, receipt)
    require(summary["graph_sha256"] == study["graph_sha256"] and
            summary["checked"] == digest([study["graph_sha256"], packet_sha256, rows]),
            "07§4.4：原始清单或反馈在核对期间改变")
    reference = first_round._document(code / "recipes/joint_VQ.json")
    base = space.matrix(reference, "five")
    expanded = study["matrix_sha256"] is not None
    parents = _parents(study, base, expanded, code)
    decision = decide.research_order(rows, study["comparisons"], expanded)
    route = decision["routing"]
    if expanded:
        require(plain(code / "model/first_week.py").is_file(),
                "03§5：目标代码版本缺少首周分支，不能用旧版本解释新配方")
        arms, edges = _experiments(base, route)
        start = ["main", "full"]
        groups = {"seven_day": ["week-auxiliary", "week-marginal", "week-conditional"],
                  "item_ema": ["no-items-main", "no-items", "no-ema", "no-items-no-ema"]}
        order = start + [name for group in decision["order"] for name in groups[group]]
    else:
        arms, edges = base["arms"], base["comparisons"]
        for item in arms.values():
            item["columns"] = 346
        order = sorted(arms, key=lambda name: (not name.endswith("-" + route), arms[name]["n_tasks"]))
        for edge in edges:
            edge["hypothesis"] = ("保持任务不变，专家路由是否有益？" if edge["factor"] == "moe"
                                  else "保持路由不变，增加任务监督是否有益？")
    decision["affected_candidates"] = {name: arm["recipe_sha256"] for name, arm in arms.items()}
    protocol = base["protocol"]
    source = dict(round_id=identifier(study["round_id"]), graph_sha256=study["graph_sha256"],
                  study_sha256=study["study_sha256"], packet_sha256=packet_sha256,
                  registration_sha256=receipt["registration_sha256"], note=summary["id"],
                  checked=summary["checked"], usage=summary["usage"], parent_candidates=parents)
    revision = guard.code_digest(code)
    for edge in edges:
        pair = [arms[edge[k]]["recipe_sha256"] for k in ("candidate", "reference")]
        edge["comparison_id"] = digest([source, revision, base["schedule"], pair, protocol, edge["factor"]])
    factors = {k["factor"] for k in edges}
    trials = len(arms) * len(protocol["seeds"])
    return dict(schema_version="m9-followup-v1", state="draft", scope=receipt["scope"],
                training_authorized=False, registrable=False, promoted=False, allocation=None,
                source=source, code_sha256=revision, decision=decision, schedule=base["schedule"],
                priors={key: priors.profile(key) for key in sorted(factors)}, protocol=protocol,
                arms=arms, comparisons=edges, order=order, trials=trials,
                predictions=trials * len(base["schedule"]["judgement_ends"]),
                required_tree_widths=sorted({a["columns"] for a in arms.values()}),
                stop_condition="每个问题按原三个种子完成两期即止。任一硬门禁失败或额度耗尽停止派发。",
                disclosures=["开发反馈已用于选优。记录全部时期和历史消耗，不将上轮额度、权重或通过资格带入。",
                             "新范围需要独立核对预算、实际训练视图和逐项登记。次数只列单网全量重训，不含树和复现。",
                             "每种输入要重新核对同输入强树。两项挑战需另行登记，不能从单网消融推断达标。",
                             "移除曲目方向及覆盖率仍保留复听统计，不能据此声称具备跨域通用性。"])


def prepare(code, graph, packet, packet_sha256, ledger, out, *, check_only=False):
    out = plain(out)
    for path in (guard.SOURCE, code, graph, packet, ledger):
        guard.disjoint(plain(path), out)
    try:
        value = propose(code, graph, packet, packet_sha256, ledger)
    except (AttributeError, KeyError, IndexError, TypeError) as exc:
        raise Blocked("07§4.4：历史回传或提议依据不完整", "PREMISE_FAILED") from exc
    if not check_only:
        # 只补录同一提案中断时缺少的文件，已有异物或内容变化时不覆盖。
        files = space._files(value)
        if out.exists():
            if (out / "matrix.json").exists():
                return space.verify_matrix(out, value)
            space.verify_matrix(out, value, incomplete=True)
        for name, item in files.items():
            if name != "matrix.json":
                save(out / name, item)
        save(out / "matrix.json", value)
    return space.verify_matrix(out, value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=guard.SOURCE)
    for name in ("graph", "packet", "ledger-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--packet-sha256", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    try:
        result = prepare(args.code_root, args.graph, args.packet, args.packet_sha256, args.ledger_root,
                         args.verify or args.out, check_only=args.verify is not None)
        print(canonical(result).decode())
        return 0
    except (Blocked, OSError, ValueError, TypeError, RuntimeError, KeyError, IndexError, AttributeError):
        print("04§4、07§4.4：原草稿或后续假设核对失败，拒绝使用反馈", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
