"""M9 首轮问题草案。只编排已有单网与树配方，不发令、不签字、不登记或计算指标。

生成时可用数据方的摘要和已授权开发视图补齐证据。树调参只消费训练侧留出集的聚合回执。
"""

import argparse
from pathlib import Path
import sys

from rsi import guard, priors, windows
from rsi.policy import SEEDS
from rsi.recorded import bounded, training_choice, valid_hash
from rsi.schema import TARGET_CONTRACT_SET, Blocked, canonical, digest, fields, identifier, number, plain, read, recipe, require, save


# 04§1：科研目标从问题登记进入比较，不能由 06 的经验值替换。
CHALLENGE_DELTA_AUC = 0.200
FAMILIES = ("history", "statistics", "qualified", "qualified_statistics")
NETWORKS = ("joint_E", "joint_J")
# 沿用面板格式实验方案给出的 A01、R13 … J1、J2。准备端也可以按截止周命名。
DEVELOPMENT = {11: ("A01",), 13: ("R13",), 15: ("R15",), 17: ("R17",), 19: ("A02",),
               23: ("J1",), 27: ("J2", "A03")}


def _document(path):
    path = plain(path)
    require(path.is_file() and path.stat().st_nlink == 1, "00§5、03§5.1：输入须为独立普通文件")
    return read(path)


def _network_pair(recipes):
    main, without = (_document(recipes / f"{arm}.json") for arm in NETWORKS)
    for arm, value in zip(NETWORKS, (main, without), strict=True):
        recipe(value)
        model, train = value["model"], value["train"]
        require(value["name"] == arm and model.get("activity") == "qualified" and "tasks" not in model
                and train["joint"] is True and train["val_fraction"] == 0.25
                and train.get("pretrain_epochs", 0) == 0, "04§2：首轮固定单网、主任务、从头联合训练")
    # joint_J 省略 moe，按模型缺省值 False 等价核对，原始文件及指纹保持不动。
    left, right = main["model"], without["model"]
    require(left.get("moe") is True and right.get("moe", False) is False
            and digest(dict(left, moe=False)) == digest(dict(right, moe=False))
            and digest(main["train"]) == digest(without["train"]), "03§5.1：最小消融只能切换专家路由")
    return {arm: digest(value) for arm, value in zip(NETWORKS, (main, without), strict=True)}


def tree_recipe(family, leaves):
    """04§3：登记时核对文件，离线回放时还须独立复核完整参数。"""
    return dict(estimator="lightgbm", features=family, joint=True, leaves=leaves, rounds=300,
                min_data_in_leaf=100, threads=8, batch_size=512, val_fraction=0.25)


def tree_search(grid, anchor):
    return dict(grid=grid, trials=len(grid)*len(SEEDS), backend="cpu", anchor_end=anchor,
                selection="last_train_holdout_mean_val_auc", tie="registration_order",
                fraction=0.25, early_stop=False)


def _grid(recipes):
    """04§3：四组特征相同调参范围，全部训练行，不在评测后追加配置。"""
    rows = []
    for family in FAMILIES:
        value = _document(recipes / f"tree_{family}.json")
        expected = tree_recipe(family, 31)
        require(digest(value) == digest(expected), "02§7：树起始配方有变化，须先另立搜索计划")
        for size in (31, 63):
            params = dict(value, leaves=size)
            rows.append(dict(arm=f"{family}_{size}", recipe_sha256=digest(params), recipe=params))
    return rows


def _views(base, catalog, coverage, evidence):
    """仅打开清单指定的开发视图。名单 ID 摘要和视图文件摘要必须独立核对。"""
    fields(catalog, "evidence_sha256 views")
    rows = catalog["views"]
    require(catalog["evidence_sha256"] == coverage["evidence_sha256"]
            and isinstance(rows, list) and len(rows) == len(coverage["windows"]),
            "01§5、§8：视图与数据版本不符或期数不齐")
    # 先把所有角色、锚点与摘要筛完，再访问任一目录。无枚举上级或发现下一期的操作。
    seen = set()
    for item, window in zip(rows, coverage["windows"], strict=True):
        fields(item, "anchor feature_end role view_sha256 eval_users_sha256")
        role = "train" if window["use"] == "training" else "inference"
        anchor = identifier(item["anchor"])
        end = window["feature_end"]
        require(anchor not in seen and anchor in (*DEVELOPMENT[end], f"W{end}")
                and number(item["feature_end"], integer=True) == end
                and item["role"] == role, "02§5：仅接受本轮七个开发窗，不读取锁定期或备用期")
        seen.add(anchor)
        valid_hash(item["view_sha256"])
        if role == "train":
            require(item["eval_users_sha256"] is None, "01§8：训练视图不得带应评清单")
        else:
            valid_hash(item["eval_users_sha256"])
    results, layouts = [], set()
    for item, window in zip(rows, coverage["windows"], strict=True):
        name = coverage["dataset"] + "/" + item["anchor"]
        info = guard.panel_spec(base, name, item["role"], coverage["task"], roster_sha256=item["eval_users_sha256"])
        require(info["view_sha256"] == item["view_sha256"] and info["contract_version"] == "1.1",
                "01§5：版本或视图摘要不符")
        meta = _document(base / item["anchor"] / "meta.json")
        task = meta["tasks"][0]
        require(meta["period_unit"] == "week" and meta["n_periods"] == 12
                and all(meta[k] == window[k] for k in ("feature_start", "feature_end"))
                and all(task[k] == window[k] for k in ("label_start", "label_end"))
                and [(col["name"], col["kind"], col.get("transform")) for col in meta["columns"][:3]]
                == [(f"c_{i:03}", "numeric", "log1p") for i in range(3)],
                "01§3、§5：活动列定义、历史或标签窗不符")
        if item["role"] == "train":
            require(info["available_at"] == evidence["available_at"][str(window["feature_end"])],
                    "01§9：训练监督实际可用期与声明不符")
        layouts.add(digest([info["columns_sha256"], meta.get("fitted", [])]))
        results.append(info)
    require(len(layouts) == 1, "03§5.1：候选与对照的输入列或拟合来源不同")
    return results


def propose(code, round_id, max_card_hours, *, evidence=None, catalog=None, views=None):
    """不接收判定结果，单独固定树搜索范围与预算上限。"""
    code = plain(code)
    require(number(max_card_hours) > 0, "03§4.2：缺整轮卡时上限")
    max_card_hours = float(max_card_hours)
    require((views is None) == (catalog is None) and (views is None or evidence is not None),
            "01§5：核对视图需要覆盖摘要和开发清单同时到位")
    layout = windows.schedule("five")
    inspected = None if evidence is None else windows.verify(evidence)
    inputs = None if views is None else _views(plain(views), catalog, inspected, evidence)
    recipes = code / "recipes"
    network = _network_pair(recipes)
    grid = _grid(recipes)
    target = dict(objective="challenge", mode="strict", expect="更高", delta=0.002, view="oot",
                  per_period=f"mean_d_auc > {CHALLENGE_DELTA_AUC:.3f}", required_references=["frozen", "same_input"],
                  bootstrap_seed=0, n_boot=1000, independent_confirmation=True, check_fusion=False)
    proposal = dict(schema_version="m9-first-round-v1", round_id=identifier(round_id), contract_set=TARGET_CONTRACT_SET,
                    source_sha256=guard.code_digest(code), max_card_hours=max_card_hours, seeds=SEEDS,
                    schedule=layout, coverage_sha256=inspected["evidence_sha256"] if inspected else None,
                    inputs=inputs, objective=target, primary=NETWORKS[0], ablation=NETWORKS[1],
                    hypothesis="相同历史、主标签和训练行下，用户分群专家能否改善跨期区分能力？",
                    changed_factor="moe", prior=priors.profile("moe"), parent_candidates=[], network_recipes=network,
                    tree_search=tree_search(grid, layout["training_ends"][-1]),
                    stop_condition="完成登记的同号三种子两期比较后停止，超预算或任一硬门禁失败即停止发新任务。",
                    disclosures=["两项树问题独立保留。仅当输入、训练和选参完全相同时可复用同一签名结果。"],
                    state="draft", training_authorized=False, registrable=False)
    return proposal


def tuning_scores(key, search, reports):
    """04§3：不同宽度也必须共用同一训练和留出人群。统一核对全部回执后再按宽度选树。"""
    fields(reports, "proposal_sha256 split anchor_end validation_sha256 trials")
    require(reports["proposal_sha256"] == key and reports["split"] == "train_holdout"
            and number(reports["anchor_end"], integer=True) == search["anchor_end"],
            "02§7：只接受本计划最后训练窗的留出汇总")
    valid_hash(reports["validation_sha256"])
    matrix = reports["trials"]
    require(isinstance(matrix, list) and len(matrix) == search["trials"], "02§7：调参回执不齐")
    grid = {row["arm"]: row["recipe_sha256"] for row in search["grid"]}
    scores = {name: {} for name in grid}
    seen, records, population = set(), set(), set()
    for row in matrix:
        fields(row, "arm seed run_id record_sha256 recipe_sha256 population_sha256 validation_sha256 val_auc")
        arm, seed = identifier(row["arm"]), number(row["seed"], integer=True)
        uid, record = identifier(row["run_id"]), valid_hash(row["record_sha256"])
        require(arm in scores and seed in SEEDS and seed not in scores[arm] and row["recipe_sha256"] == grid[arm]
                and uid not in seen and record not in records and row["validation_sha256"] == reports["validation_sha256"],
                "02§7、03§5.1：配置、种子、留出用户或签名回执重复或不符")
        seen.add(uid)
        records.add(record)
        population.add(valid_hash(row["population_sha256"]))
        # 先检查取值再生成证据摘要，非有限数要按契约拒绝，不能在 JSON 编码阶段报错。
        scores[arm][seed] = bounded(row["val_auc"])
    require(len(population) == 1, "04§3：调参臂的逐窗训练人群或监督不一致")
    require(all(set(values) == set(SEEDS) for values in scores.values()), "02§7：调参种子不齐")
    # 调度先后不应改变同一问题的幂等键，保留原始报告字节供登记端另行核验。
    evidence = digest(dict(reports, trials=sorted(matrix, key=lambda row: (row["arm"], row["seed"]))))
    return grid, scores, evidence


def nominate(proposal, reports):
    """02§7：对保护端已报告的训练侧标量取序。输出交登记端验签，本方法不签发资格。"""
    require(proposal.get("changed_factor") == "moe" and proposal.get("prior") == priors.profile("moe"),
            "06§0、07§4.5：提案的改动、先验或历史理由发生变化", "POLICY_BLOCKED")
    require(proposal["inputs"] is not None, "01§8：绑定视图后才能核对选参回执")
    key = digest(proposal)
    grid, scores, evidence = tuning_scores(key, proposal["tree_search"], reports)
    choice = training_choice(scores, candidates=list(grid), seeds=SEEDS)
    # 问题草案只绑定角色，签名权重的复用由登记端另核。缺少两者之一时不得减少对照。
    intents = [{"question_id": "challenge-" + digest([key, evidence, ref])[:24], "reference": ref,
                "recipe_sha256": grid[choice]} for ref in proposal["objective"]["required_references"]]
    return dict(state="draft", selection=choice, proposal_sha256=key, reports_sha256=evidence,
                requests=intents, training_authorized=False, registrable=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=guard.SOURCE)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--max-card-hours", type=float, required=True)
    for name in ("evidence", "catalog", "views", "trials"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        out = plain(args.out)
        for item in (guard.SOURCE, args.code_root, args.evidence, args.catalog, args.views, args.trials):
            if item is not None:
                guard.disjoint(plain(item), out)
        require(not out.exists() or (out.is_file() and out.stat().st_nlink == 1),
                "03§1：输出须为独立文件")
        plan = propose(args.code_root, args.round_id, args.max_card_hours,
                       evidence=_document(args.evidence) if args.evidence else None,
                       catalog=_document(args.catalog) if args.catalog else None, views=args.views)
        result = {"proposal": plan, "proposal_sha256": digest(plan), "nomination": None}
        if args.trials:
            result["nomination"] = nominate(plan, _document(args.trials))
        save(out, result)
        print(canonical(dict(proposal_sha256=digest(plan), coverage_checked=bool(plan["coverage_sha256"]),
                             views_checked=bool(plan["inputs"]), nominated=result["nomination"] is not None,
                             state="draft", training_authorized=False, registrable=False)).decode())
        return 0
    except (Blocked, OSError, KeyError, IndexError, TypeError, AttributeError, ValueError, RuntimeError):
        print("01§5、02§7、03§4.2：首轮草案缺少有效输入或已冻结的文件发生变化，拒绝生成", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
