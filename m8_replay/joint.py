"""多锚点同人群比较前的对账。只读报告、配方和隔离的推理视图，不读评测标签。"""

import argparse
import json
from pathlib import Path

from adapters.layout import JOINT_ANCHORS
from model.config import load_recipe
from panel_io.meta import PanelMeta, meta_fingerprint
from panel_io.views import verify_view, view_digest
from panel_io import integrity

TASK = "drop_50"
AUX_LAGS = {"silent_1w": 1, "drop_days_50": 4, "drop_75": 4}


def _uses(report, expected):
    uses = report["data_usage"]
    actual = {(d["panel"], d["use"], d["reads"], d["cutoff"], d.get("split")) for d in uses}
    if len(uses) != len(expected) or actual != expected:
        raise ValueError("01 §8、§9：实际用途、切分或截止期与逐窗计划不符")


def guard(net, tree, pred, meta, recipe, seed, *, inference_view):
    """同锚点逐一核对训练样本摘要，防止总行数相同却换了一批用户。"""
    if (meta.anchor != "A03" or meta.feature_end != JOINT_ANCHORS["A03"]
            or meta.dataset not in ("yambda_500m", "yambda_5b") or meta.n_periods != 12):
        raise ValueError("01 §3：推理视图与联合训练的 A03 不符")
    # 01 §3、§9：同日期和同用户名单可对应多套列定义。只按人群比对会漏掉跨表替换。
    fingerprint = meta_fingerprint(meta)
    if (net.get("model", {}).get("meta_fingerprint") != fingerprint
            or tree.get("meta_fingerprint") != fingerprint):
        raise ValueError("01 §3、§9：树、网络与推理面板的特征定义或拟合摘要不同")
    if (pred.get("view_sha256") != inference_view or tree.get("view_sha256") != inference_view):
        raise ValueError("01 §8、§10：树或网络推理视图回执不符")
    aux = recipe.model.tasks[1:]
    if aux and aux != tuple(AUX_LAGS):
        raise ValueError("01 §8：辅助任务与登记的联合配方不符")
    for report in (net, tree):
        if (report["seed"] != seed or report["task"] != TASK or report.get("unsafe_read")
                or report.get("init") or report.get("pretrain_panels")):
            raise ValueError("03 §1：种子、任务、权限或继承来源不符")
    if (net["recipe_sha256"] != recipe.sha256 or net["recipe"] != recipe.to_json()
            or net["early_stopping"]["enabled"] or len(net["epochs"]) != recipe.train.epochs
            or net["ledger"]["unsafe_read"]):
        raise ValueError("03 §1：配方、训练轮数或读取权限不符")
    schedule = list(JOINT_ANCHORS.items())[:-1] if recipe.train.joint else [("A02", 19)]
    panels = [f"{meta.dataset}/{a}" for a, _ in schedule]
    if (net["panels"] != panels or net["ledger"]["registered_panels"] != sorted(panels)
            or len(tree["anchors"]) != len(panels) or len(net["anchors"]) != len(panels)):
        raise ValueError("01 §9：登记锚点不完整")
    shared, extra = set(), set()
    for i, (panel, (_, end)) in enumerate(zip(panels, schedule)):
        a, b = net["anchors"][i], tree["anchors"][i]
        if (a["panel"] != panel or a["cutoff"] != end + 4 or a["n_train"] <= 0
                or a["auxiliary"] != list(aux) or len(a["sha256"]) != 64
                or any(a[k] != b[k] for k in ("panel", "n_train", "cutoff", "sha256"))):
            raise ValueError("01 §8、§9：同窗训练人群、标签或截止期不一致")
        digest = a.get("view_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or digest != b.get("view_sha256"):
            raise ValueError("01 §8、§10：同窗训练视图回执缺失或不一致")
        shared.add((panel, "finetune", "labels:" + TASK, end + 4, "train"))
        extra.add((panel, "norm_stats", "features", end, None))
        for name in aux:
            extra.add((panel, "finetune", "labels:" + name, end + AUX_LAGS[name], "train"))
    _uses(tree, shared)
    _uses(net, shared | extra)
    n = sum(a["n_train"] for a in net["anchors"])
    if (net["metrics"]["n_train"] != n or tree["train_rows"] != n
            or net["train_users"] != tree["train_users"] or net["metrics"]["n_val"] != tree["n_val"]):
        raise ValueError("01 §8：训练或验证人数不一致")
    users = meta.tasks[TASK].eval_users
    if (pred["task"] != TASK or pred["panel"] != meta.panel_id
            or pred.get("model_dataset") != panels[-1]
            or pred["model_latest_cutoff"] != schedule[-1][1] + 4
            or pred["n_users"] != users.n or tree["pred_users"] != users.n
            or pred["eval_users"]["sha256"] != users.sha256):
        raise ValueError("02 §2、§6：推理清单或截止期不符")


def check(candidate, reference, panel, recipe):
    """只负责核对，分数、置信区间及判定仍由 evaluator 给出。"""
    meta = PanelMeta.load(panel)
    if not verify_view(panel, meta.panel_id, "inference"):
        raise ValueError("01 §8：联合对照需要经过校验的推理视图")
    inference_view = view_digest(panel)
    config = load_recipe(recipe, tasks=(TASK,))
    for seed in (17, 29, 43):
        root = candidate / f"seed_{seed}"
        net = json.loads((root / "train_report.json").read_text())
        tree = json.loads((reference / f"seed_{seed}" / "train_report.json").read_text())
        pred = json.loads((root / "predict_report.json").read_text())
        guard(net, tree, pred, meta, config, seed, inference_view=inference_view)


if __name__ == "__main__":
    integrity.require("m8_replay.joint")  # 00§5.1：RSI 驱动每次启动核对两份哈希清单
    parser = argparse.ArgumentParser()
    for option in ("candidate", "reference", "panel", "recipe"):
        parser.add_argument("--" + option, type=Path, required=True)
    check(**vars(parser.parse_args()))
    print("联合训练三对种子核对通过")
