"""跨期开发验证。只读训练视图，在 B02 固定验证用户上报告指标，不作正式判定。"""

import argparse
from pathlib import Path

from adapters.layout import VK, check_clusters
from evaluator.metrics import weighted_ap, weighted_auc
from panel_io.tables import canonical_user_digest
from panel_io.views import verify_view
from m8_replay.activity import SEEDS
from m8_replay.run import TASK, atomic, read
from panel_io import integrity


def reference(train, panel):
    """单独进程拟合对照。沿用 B01 已定的树超参，不向网络提供分数。"""
    from gbdt.yambda import fit, read_matrix, val_mask

    check_clusters([train, panel])
    users, _, x, y = read_matrix(train, "B01")
    valid_users, _, z, target = read_matrix(panel, "B02")
    fitting = ~val_mask(users)
    validation = val_mask(valid_users)
    if set(users[fitting]).intersection(valid_users[validation]):
        raise ValueError("01 §8：训练和跨期验证用户重叠")
    scores = {}
    for seed in SEEDS:
        model = fit(x[fitting], y[fitting], seed, 31, 150)
        pred = model.predict(z[validation], num_threads=4)
        scores[seed] = [
            weighted_auc(target[validation], pred),
            weighted_ap(target[validation], pred),
        ]
    return {
        "users": canonical_user_digest(valid_users[validation]),
        "n": int(validation.sum()),
        "scores": scores,
        "fit_cutoff": 15,
        "validation_cutoff": 20,
    }


def check_source(report, seed, recipe):
    uses = report["data_usage"]
    if (
        report["task"] != TASK
        or report["seed"] != seed
        or report.get("unsafe_read")
        or report["panels"] != [VK.panel(1)]
        or report["recipe_sha256"] != recipe.sha256
        or len(report["epochs"]) != recipe.train.epochs
        or len(uses) != 2
        or any(u["panel"] != VK.panel(1) for u in uses)
        or {(u["use"], u["reads"], u["cutoff"], u.get("split")) for u in uses}
        != {
            ("norm_stats", "features", 11, None),
            ("finetune", "labels:" + TASK, 15, "train"),
        }
    ):
        raise ValueError("01 §9：要求 B01 固定配方、配对种子和训练侧用途")


def validate(models, panel, recipes, scale=False, residual=False):
    import torch

    from ledger.usage import UsageLedger
    from model.activity import check_activity
    from model.columns import ColumnPlan
    from model.config import load_model_config, load_recipe
    from model.loop import evaluate, meta_fingerprint
    from model.net import PanelNet, load_weights
    from panel_io.reader import UserFilter

    verify_view(panel, VK.panel(2), "train")
    ledger = UsageLedger()
    meta = ledger.register(panel)
    if (
        meta.panel_id != VK.panel(2)
        or meta.feature_end != 16
        or meta.tasks[TASK].available_at != 20
    ):
        raise ValueError("01 §9：跨期验证只接受 B02 训练视图")
    reader = ledger.open_labels(
        meta,
        task=TASK,
        split="train",
        use="finetune",
        user_filter=UserFilter(fraction=0.25, purpose="val_split"),
        batch_size=512,
        seed=17,
    )
    scores = {}
    fingerprint = meta_fingerprint(meta)
    prefix, arms = ("scale", "SLHJ") if scale else ("activity", "CEFG")
    if residual:
        prefix, arms = "residual", "KRXN"
    for arm in arms:
        recipe = load_recipe(recipes / f"{prefix}_{arm}.json", tasks=(TASK,))
        scores[arm] = {}
        for seed in SEEDS:
            folder = models / arm / f"seed_{seed}"
            report = read(folder / "train_report.json")
            check_source(report, seed, recipe)
            cfg = load_model_config(folder)
            check_activity(meta, TASK, cfg.activity)
            if (
                cfg != recipe.model
                or read(folder / "config.json")["meta_fingerprint"] != fingerprint
            ):
                raise ValueError("03 §1：网络配置或特征定义不一致")
            model = PanelNet(cfg, fingerprint, plan=ColumnPlan.from_meta(meta))
            load_weights(model, folder)
            _, auc, ap, n = evaluate(model, reader, torch.device("cpu"))
            if n != reader.n_users or auc is None or ap is None:
                raise ValueError("02 §2：验证用户缺失或标签只有一类")
            scores[arm][seed] = [auc, ap]
    return {
        "users": canonical_user_digest(reader.selected_users),
        "n": reader.n_users,
        "scores": scores,
        "validation_usage": ledger.to_json(),
    }


if __name__ == "__main__":
    integrity.require("m8_replay.temporal")  # 00§5.1：RSI 驱动每次启动核对两份哈希清单
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    subs = parser.add_subparsers(required=True)
    for fn, names in [(reference, ["train"]), (validate, ["models", "recipes"])]:
        sub = subs.add_parser(fn.__name__)
        if fn is validate:
            group = sub.add_mutually_exclusive_group()
            group.add_argument("--residual", action="store_true", help="验证残差实验的四个结构")
            group.add_argument("--scale", action="store_true", help="验证扩样实验的四个结构")
        sub.set_defaults(fn=fn)
        for name in names:
            sub.add_argument("--" + name, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    out.mkdir(parents=True, exist_ok=False)
    atomic(out / "development.json", args.pop("fn")(**args))
