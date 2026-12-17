"""M9 §10、04 §3：把监督与路由、七天、曲目和权重平均的后续假设逐个绑定到获准开发视图。

独立准备端核验共同历史的逐行内容、划分和主辅标签，提供只读清单与另行取得的字节摘要。
编排器不打开标签，复验原始问题、训练侧视图指纹、时期、名单和全部可见输入。只生成草案。
"""

import argparse
from pathlib import Path
import sys

from rsi import first_round, followup, followup_study, frozen_control, guard, notes, projections, space, windows
from rsi.recorded import valid_hash
from rsi.schema import Blocked, canonical, digest, fields, identifier, number, plain, require, save


def _prior(graph, matrix, train, evaluation):
    """04 §4：同一批已见开发反馈只能作为原数据上的后续证据，换人群或换期须另立问题。"""
    body = {k: v for k, v in graph.items() if k != "graph_sha256"}
    require(digest(body) == graph["graph_sha256"] == matrix["source"]["graph_sha256"],
            "03§5.1：父任务清单变化")
    route = matrix["decision"]["routing"]
    parents = ([(name, 1) for name in first_round.NETWORKS] if graph["matrix_sha256"] is None
               else [(f"tasks{n}-{route}", n) for n in (1, 11)])
    for arm, n in parents:
        jobs = [j for j in graph["jobs"] if j["arm"] == arm]
        seeds = matrix["protocol"]["seeds"]
        inputs = [v["view_sha256"] for v in train["346"][str(n)]]
        periods = {v["panel"]: (v["view_sha256"], v["eval_users"]) for v in evaluation["346"]}
        require(len(jobs) == len(seeds) * 3, "04§3：父候选缺训练或推理记录")
        for seed in seeds:
            fits = [j for j in jobs if j["seed"] == seed and j["role"] == "train"]
            scores = [j for j in jobs if j["seed"] == seed and j["role"] == "predict"]
            require(len(fits) == 1 and fits[0]["view_sha256"] == inputs
                    and fits[0]["task_order"] == list(space.TASKS[:n]) and len(scores) == 2
                    and all(j["model"] == fits[0]["fingerprint"] for j in scores)
                    and {j["panel"]: (j["view_sha256"], j["eval_users_sha256"]) for j in scores} == periods,
                    "04§3：原主任务或多任务的输入、判定时期、人群发生变化")


def _request(row, window):
    fields(row, "anchor views rows_identical common_columns same_primary same_auxiliary eval_users_sha256")
    anchor = identifier(row["anchor"])
    training = window["use"] == "training"
    require(anchor in first_round.DEVELOPMENT[window["feature_end"]]
            and number(row["common_columns"], integer=True) == 311
            and row["same_primary"] is row["rows_identical"] is True
            and row["same_auxiliary"] is (True if training else None),
            "04§3：缺共同历史、主任务、用户划分或共有辅助标签的准备端核验")
    if training:
        require(row["eval_users_sha256"] is None, "01§8：训练锚点不接收应评清单")
    else:
        valid_hash(row["eval_users_sha256"])
    requests = {}
    for width, counts in ((346, (1, 11, 19)), (311, (1, 11))):
        for n in counts if training else (1,):
            name = guard.view_folder(anchor, n, stripped=width == 311)
            requests[name] = (width, list((space.TASKS + space.WEEK_TARGETS)[:n]))
    require(isinstance(row["views"], dict) and set(row["views"]) == set(requests),
            "01§5：七天或剥离实验的投影缺失或越界")
    return requests


def _vq(graph, matrix, evidence, catalog, views):
    """01§8、04§3：复用十七份投影的校验，不由宿主查看各监督版本的标签值。"""
    fields(catalog, "schema_version scope matrix_sha256 same_primary same_auxiliary rows_identical projections")
    require(catalog["schema_version"] == "m9-vq-continuation-catalog-v1"
            and catalog["scope"] == matrix["scope"] and catalog["matrix_sha256"] == digest(matrix)
            and matrix["required_tree_widths"] == [346] and matrix["schedule"] == windows.schedule("five")
            and catalog["rows_identical"] is catalog["same_primary"] is catalog["same_auxiliary"] is True,
            "01§5、04§3：缺原主任务、共同监督或五窗六臂的行级核验")
    validated = projections.bind(space.vq_reference(), "five", evidence, catalog["projections"], views)
    return _bindings(graph, matrix, {"346": validated["train"]}, {"346": validated["evaluation"]},
                     item_sha256=validated["item_sha256"], evidence_sha256=validated["evidence_sha256"],
                     vq_matrix_sha256=validated["matrix_sha256"])


def _bind(graph, matrix, evidence, catalog, views):
    if graph["matrix_sha256"] is None:
        return _vq(graph, matrix, evidence, catalog, views)
    coverage = windows.verify(evidence, profile="five")
    fields(catalog, "schema_version scope matrix_sha256 evidence_sha256 item_sha256 windows")
    require(catalog["schema_version"] == "m9-followup-catalog-v1"
            and catalog["scope"] == matrix["scope"] and catalog["matrix_sha256"] == digest(matrix)
            and matrix["required_tree_widths"] == [311, 346] and matrix["schedule"] == windows.schedule("five")
            and catalog["evidence_sha256"] == coverage["evidence_sha256"]
            and isinstance(catalog["windows"], list) and len(catalog["windows"]) == len(coverage["windows"]),
            "01§5、04§4：准备端清单与九臂假设或五窗覆盖不符")
    item_sha = valid_hash(catalog["item_sha256"])
    train = {"346": {"1": [], "11": [], "19": []}, "311": {"1": [], "11": []}}
    evaluation = {"346": [], "311": []}
    shared, columns = set(), {}
    for row, window in zip(catalog["windows"], coverage["windows"], strict=True):
        requested = _request(row, window)
        role = "train" if window["use"] == "training" else "inference"
        panel = coverage["dataset"] + "/" + row["anchor"]
        inputs = {}
        for name, (width, tasks) in requested.items():
            info = guard.panel_spec(views, panel, role, coverage["task"], projected_tasks=tasks,
                                    roster_sha256=row["eval_users_sha256"], stripped=width == 311)
            require(info["view_sha256"] == valid_hash(row["views"][name]), "01§10：视图与准备端回执不符")
            coordinate, prefix = projections._check_meta(views / name / "meta.json", window, tasks,
                                                         info["meta_sha256"], width=width)
            shared.add(prefix)
            require(coordinate == (item_sha if width == 346 else None)
                    and columns.setdefault(width, info["columns_sha256"]) == info["columns_sha256"],
                    "01§9：拟合记录或跨期输入不一致")
            if role == "train":
                require(inputs.setdefault(width, info["input_sha256"]) == info["input_sha256"]
                        and info["available_at"] == evidence["available_at"][str(window["feature_end"])],
                        "04§3：同一输入下的监督投影改变了共同特征或可用期")
                train[str(width)][str(len(tasks))].append(info)
            else:
                evaluation[str(width)].append(info)
    require(len(shared) == 1, "04§3：共同 311 列的元数据不一致")
    return _bindings(graph, matrix, train, evaluation, common_columns_sha256=shared.pop(),
                     item_sha256=item_sha, evidence_sha256=coverage["evidence_sha256"])


def _bindings(graph, matrix, train, evaluation, **details):
    _prior(graph, matrix, train, evaluation)
    bindings = {}
    for name in matrix["order"]:
        arm = matrix["arms"][name]
        width, count = str(arm["columns"]), str(arm["n_tasks"])
        sources = train[width][count]
        require(all(v["task_order"] == arm["recipe"]["model"]["tasks"] for v in sources),
                "01§8：可见监督与配方不匹配")
        bindings[name] = dict(recipe_sha256=arm["recipe_sha256"], columns=arm["columns"],
                              tasks=arm["n_tasks"], train=[v["view_sha256"] for v in sources],
                              inference=[v["view_sha256"] for v in evaluation[width]])
    return dict(train=train, evaluation=evaluation, bindings=bindings, **details)


def prepare(code, graph, packet, packet_sha256, ledger, *, evidence, catalog, catalog_sha256, views,
            round_id=None, max_card_hours=None, reports=None):
    """父回传和准备端清单各自绑定独立摘要，不能用草案目录中的自报摘要替代。"""
    matrix = followup.propose(code, graph, packet, packet_sha256, ledger)
    original = notes._document(graph)
    checked = _bind(original, matrix, notes._document(evidence), notes._document(catalog, catalog_sha256),
                    plain(views))
    body = dict(schema_version="m9-followup-inputs-v1", scope=matrix["scope"], state="draft",
                matrix_sha256=digest(matrix), catalog_sha256=catalog_sha256, source=matrix["source"], **checked,
                registrable=False, promoted=False, training_authorized=False)
    bound = dict(body, inputs_sha256=digest(body))
    if round_id is None:
        require(max_card_hours is reports is None, "03§4.2：缺后续轮次标识")
        return bound
    study = followup_study.build(plain(code), round_id, max_card_hours, matrix, bound, reports)
    frozen_control.same_reference(original, study)
    return study


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=guard.SOURCE)
    for key in ("graph", "packet", "ledger-root", "evidence", "catalog", "views"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--catalog-sha256", required=True)
    parser.add_argument("--round-id", help="另列轮次和预算时生成调参任务，收到回执后再生成完整清单")
    parser.add_argument("--max-card-hours", type=float)
    parser.add_argument("--trials", type=Path)
    parser.add_argument("--trials-sha256")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    try:
        dest = plain(args.verify or args.out)
        for src in (guard.SOURCE, args.code_root, args.graph, args.packet, args.ledger_root,
                    args.evidence, args.catalog, args.views):
            guard.disjoint(plain(src), dest)
        require(not dest.exists() or (dest.is_file() and dest.stat().st_nlink == 1),
                "03§1：输出必须为独立文件")
        require((args.trials is None) == (args.trials_sha256 is None), "03§5.1：调参回传需要独立摘要")
        if args.trials is not None:
            guard.disjoint(plain(args.trials), dest)
        reports = notes._document(args.trials, args.trials_sha256) if args.trials else None
        value = prepare(args.code_root, args.graph, args.packet, args.packet_sha256, args.ledger_root,
                        evidence=args.evidence, catalog=args.catalog, catalog_sha256=args.catalog_sha256,
                        views=args.views, round_id=args.round_id, max_card_hours=args.max_card_hours, reports=reports)
        if args.out:
            save(dest, value)
        require(dest.read_bytes() == canonical(value) + b"\n", "03§5.1：既有视图绑定与复核结果不同")
        keys = ("proposal_sha256", "study_sha256", "graph_sha256") if args.round_id else ("inputs_sha256",)
        print(canonical({k: value[k] for k in (*keys, "matrix_sha256", "training_authorized")}).decode())
        return 0
    except (Blocked, OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        print("01§5、04§3：上一批回传、后续投影或准备端清单不符，拒绝生成", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
