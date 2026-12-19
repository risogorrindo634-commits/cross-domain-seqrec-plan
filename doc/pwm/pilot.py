"""04 §4、03 §4.2：用公开列定义复算用户状态演化研究提案，不训练、不登记、不读取业务数据。"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

from adapters import first_round as layout
from model.columns import ColumnPlan, check_activity
from model.config import parse_recipe
from model.net import PanelNet
from panel_io.meta import PanelMeta, meta_fingerprint
from rsi import pwm_pilot
from rsi.schema import canonical, digest, recipe, require


def _geometry():
    """只构造内存中的列布局。形状占位符不进入结果，不能用于证明七窗数据已冻结。"""
    tag = digest("仅供列布局检查，未加载物品权重")
    metas = [PanelMeta.from_json(layout.metadata(a, tag), projected=True)
             for a in (*layout.TRAIN_ENDS, *layout.INFERENCE_ENDS)]
    require([meta.feature_end for meta in metas] == [11, 13, 15, 17, 19, 23, 27]
            and all(meta.n_periods == 12 and meta.tasks[layout.TASK].label_start == meta.feature_end + 1
                    and meta.tasks[layout.TASK].label_end == meta.tasks[layout.TASK].available_at
                    == meta.feature_end + 4 for meta in metas),
            "01 §3、§9：预期七窗的可见信息、监督区间或揭晓时间变化")
    require(len({meta_fingerprint(meta) for meta in metas}) == 1,
            "01 §3、§9：各窗的公开列和类型指纹须一致")
    plan = ColumnPlan.from_meta(metas[0], with_lags=True)
    require((plan.n_numeric, plan.n_enum, plan.n_hist) == (346, 0, 0)
            and len(set(plan.numeric_group_ids)) == 10,
            "01 §5：公开列布局与提案不符")
    return metas, plan


def _shape(config, metas, plan):
    recipe(config)
    parsed = parse_recipe(config, path=None, tasks=(layout.TASK,))
    cfg = parsed.model
    for meta in metas:
        check_activity(meta, layout.TASK, cfg.activity, cfg.daily_encoder)
    require(parsed.train.joint and not cfg.use_shortcut and cfg.tasks == ("drop_50",),
            "04 §2：只接受无末期捷径的联合训练单网和主任务")
    # 只建 CPU 模型，保留调用者随机数状态。不执行前向，不生成任何样本或训练统计量。
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        net = PanelNet(cfg, meta_fingerprint(metas[0]), plan=plan)
    require(net.base_width == plan.n_numeric, "01 §6：对照的共享输入宽度不同")
    info = dict(recipe_sha256=digest(config), parameters=sum(p.numel() for p in net.parameters()))
    if cfg.pwm != "off":
        info["group_sizes"] = sorted(Counter(net.mix.audit()["group_ids"]).values())
        info["cost"] = net.body.cost(parsed.train.batch_size)
    return info


def proposal(directory: Path, *, initial=False, bridge=False, grouping=False, windows=False):
    """给出各阶段备选数量，不能用作可执行图或跨阶段额度。"""
    require(sum((bridge, initial, grouping, windows)) <= 1, "04 §4：只能复算一份已命名的提案")
    if not (bridge or initial):
        factory = (pwm_pilot.grouping_proposal if grouping else
                   pwm_pilot.window_proposal if windows else pwm_pilot.grid_proposal)
        item = factory(directory)
        models, goal, classes = item["pair"], item["goal"], item["classes"]
        plan_summary = dict(goal=goal, classes=classes, goal_sha256=digest(goal), classes_sha256=digest(classes),
                            trials=len(models) * len(goal["seeds"]), queries=goal["test_queries"])
    else:
        models = pwm_pilot.recipes(directory, initial=initial)
        plan_summary = pwm_pilot.outline(models, initial=initial)
    train = models["joint_J"]["train"]
    metas, plan = _geometry()
    shapes = {arm: _shape(config, metas, plan) for arm, config in models.items()}
    require([m.feature_end for m in metas[:5]] == list(pwm_pilot.TRAIN_ENDS),
            "01 §9：小试可见窗口和预期不一致")
    return dict(scope="proposal_only", training_authorized=False, registrable=False, promoted=False,
                allocation=None, seeds=list(plan_summary["goal"]["seeds"]), task=layout.TASK,
                train_ends=list(pwm_pilot.TRAIN_ENDS),
                training=training_summary(train), protocol=plan_summary,
                pilot=dict(arms=list(models), trials=plan_summary["trials"], test_queries=0),
                shapes=shapes)


def training_summary(train):
    """只展示配方和估算依据，不提供启动参数、授权路径或运行环境。"""
    return {key: train[key] for key in ("epochs", "batch_size", "lr", "val_fraction", "weight_decay",
                                        "cosine_decay", "joint", "stream_order")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes", type=Path, required=True, help="已检出的配方目录")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--windows", action="store_true", help="只复算第四轮分窗提案")
    which.add_argument("--grouping", action="store_true", help="只复算第三轮分组提案")
    which.add_argument("--bridge", action="store_true", help="只复算第二轮九组历史提案")
    which.add_argument("--initial", action="store_true", help="只复算首轮七组历史提案，不切换执行计划")
    args = parser.parse_args()
    print(canonical(proposal(args.recipes, initial=args.initial, bridge=args.bridge, grouping=args.grouping,
                             windows=args.windows)).decode())
