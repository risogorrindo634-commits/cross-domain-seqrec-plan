"""04 §4、M9 §10：从已复核的双期草稿提出下一组可证伪单网假设。

只处理开发回传。反馈影响的候选、时期、人群、接收者与来源逐条留痕。
旧轮的卡时和问题不会自动授给新假设。模型使用的配方里不放反馈或树的任何产物。
"""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

from rsi import decide, first_round, followup_study, guard, notes, priors, space
from rsi.recorded import valid_hash
from rsi.space import WEEK_TARGETS
from rsi.schema import Blocked, canonical, digest, identifier, plain, recipe, require, save


def _experiments(matrix, route):
    """保留单标签对照。每条边固定另一因素，不把多个单项差异相加。"""
    arms = {}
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

    arm("main", single)
    arm("full", full)
    arm("no-items-main", single, items=False)
    arm("no-items", full, items=False)
    arm("no-ema", full, average=False)
    arm("no-items-no-ema", full, items=False, average=False)
    for mode in ("auxiliary", "marginal", "conditional"):
        arm("week-" + mode, full, week=mode)

    return arms, space.followup_questions()


def _parents(graph, matrix, expanded, code):
    """按原清单核对三个种子的配方，避免与同名但换过实现的历史臂拼接。"""
    if expanded:
        # 分两轮完成时，外层摘要还绑定首次回传与运行顺序。只用其内已核对的原六臂模板作配方比对。
        key = (graph["proposal"]["vq_matrix_sha256"] if graph["schema_version"] == followup_study.VQ_SCHEMA
               else graph["matrix_sha256"])
        require(key == digest(matrix), "03§5.1：原消融与当前计划的任务或配方不一致")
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
    continued = study["schema_version"] == followup_study.VQ_SCHEMA
    require(continued or study["schema_version"] == "m9-study-v1", "04§4：当前选择规则只接受首轮或六臂反馈")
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
        arms, edges = base["arms"], space.vq_questions(base)
        for item in arms.values():
            item["columns"] = 346
        order = space.vq_order(arms, route)
    decision["affected_candidates"] = {name: arm["recipe_sha256"] for name, arm in arms.items()}
    protocol = base["protocol"]
    source = dict(round_id=identifier(study["round_id"]), graph_sha256=study["graph_sha256"],
                  study_sha256=study["study_sha256"], packet_sha256=packet_sha256,
                  registration_sha256=receipt["registration_sha256"], note=summary["id"],
                  checked=summary["checked"], usage=summary["usage"], parent_candidates=parents)
    if continued:
        # 03§4.2：九臂使用中间六臂的反馈时，原先两个单网已经发生的查询也不能清零。
        source["earlier"] = summary["parent"]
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
