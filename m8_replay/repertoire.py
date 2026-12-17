"""早期三窗复听对照。两个独立入口分别拟合树和评估冻结产物。"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from evaluator.metrics import weighted_ap, weighted_auc
from evaluator.paired import paired_bootstrap
from gbdt import repertoire
from gbdt.repertoire import ROUNDS, SEEDS, SPLIT, TREE_FILE
from gbdt.yambda import TASK
from ledger.usage import UsageLedger
from model.config import TRAIN_REPORT_FILE, load_model_config
from model.repertoire_layout import check_repertoire
from panel_io.meta import meta_fingerprint
from panel_io.repertoire import LAST_FEATURE, TRAIN_ENDS
from panel_io.tables import canonical_user_digest
from panel_io.views import verify_view
from m8_replay.parallel import SOURCE_ROOT, pending_jobs, source_manifest
from m8_replay.run import atomic, file_hash, read
from panel_io import integrity


def fit_tree(train, out, seed, augmented=False):
    source = source_manifest()
    report = repertoire.run(train, out, seed, augmented=augmented)
    if source != source_manifest():
        raise ValueError("07§3：拟合期间业务源码已变化")
    report.update(source=source, tree_sha256=file_hash(out / TREE_FILE))
    atomic(out / TRAIN_REPORT_FILE, report)
    print(f"种子 {seed} 完成，共 {report['train_rows']} 行，{report['train_users']} 名训练用户")


def validate_pair(report, tree, meta, plan):
    """同输入还须同人群、同切分、同主任务截止日。网络的辅助标签另行列出。"""
    panels = [f"{meta.dataset}/{k}" for k in TRAIN_ENDS]
    expected = [
        dict(panel=p, dataset=meta.dataset, reads="labels:" + TASK, split="train", use="finetune", cutoff=e + 4)
        for p, e in zip(panels, TRAIN_ENDS.values(), strict=True)
    ]
    fitted = [dict(name=a.name, max_period=a.max_period, sha256=a.sha256) for a in meta.fitted]
    if (
        plan["task"] != tree["task"] or tree["task"] != TASK or plan["panels"] != panels
        or plan["views"] != tree["views"] or set(tree["views"]) != set(panels)
        or plan["source"] != tree["source"] or report["seed"] != tree["seed"]
        or type(tree.get("augmented")) is not bool
        or tree["features"] != repertoire.feature_width(len(meta.columns), tree["augmented"])
        or tree["rounds"] != list(ROUNDS)
        or tree["meta_fingerprint"] != meta_fingerprint(meta)
        or report["model"]["meta_fingerprint"] != tree["meta_fingerprint"]
        or tree.get("adapter_fitted", []) != fitted or report.get("adapter_fitted", []) != fitted
        or tree["data_usage"] != expected
        or [u for u in report["data_usage"] if u["reads"] == "labels:" + TASK] != expected
        or any(u["cutoff"] > LAST_FEATURE or u.get("split") == "test" for u in report["data_usage"])
    ):
        raise ValueError("01 §3、§8、§9：网络、树或 A02 的视图、任务、来源或训练截止期不同")
    if (
        tree["val_split"] != SPLIT or any(report["val_split"].get(k) != v for k, v in SPLIT.items())
        or report["train_users"] != tree["train_users"] or report["metrics"]["n_train"] != tree["train_rows"]
        or len(report["anchors"]) != len(TRAIN_ENDS) or len(tree["anchors"]) != len(TRAIN_ENDS)
    ):
        raise ValueError("01 §8：验证哈希或三窗样本数不符")
    for a, b, p in zip(report["anchors"], tree["anchors"], panels, strict=True):
        if b["panel"] != p or any(a[k] != b[k] for k in ("panel", "cutoff", "n_train", "sha256")):
            raise ValueError("01 §8：逐窗训练用户或截止期不符")


def frozen(batch, arm, tree, meta):
    from model.columns import ColumnPlan
    from model.net import PanelNet, load_weights

    plan = read(batch / "plan.json")
    record = read(tree / TRAIN_REPORT_FILE)
    seed = record["seed"]
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", arm)
        or seed not in SEEDS or [arm, seed] not in plan["jobs"]
        or file_hash(tree / TREE_FILE) != record["tree_sha256"]
    ):
        raise ValueError("03 §3、07§3：对照臂、种子或树文件摘要不符")
    # 与重入共用源码、计划、设备、逐文件摘要和实际读取的复核。只评估完整批次。
    if pending_jobs(batch, plan, read(batch / "trials.json")):
        raise ValueError("07§3：冻结批次尚未全部完成")
    folder = batch / arm / f"seed_{seed}"
    report = read(folder / TRAIN_REPORT_FILE)
    validate_pair(report, record, meta, plan)
    cfg = load_model_config(folder)
    check_repertoire(meta, cfg.repertoire, cfg.direct, cfg.taste)
    if cfg.repertoire != "observed":
        raise ValueError("01 §3：同输入比较要求网络启用复听分支")
    net = PanelNet(cfg, meta_fingerprint(meta), plan=ColumnPlan.from_meta(meta))
    load_weights(net, folder)
    return net.eval(), seed, report["data_usage"]


def tree_scores(tree, x, tmp):
    """独立解释器只接收已经去除标签的 A02 数值矩阵。两个计算后端不共享 OpenMP 运行时。"""
    matrix, output = tmp / "features", tmp / "scores.npy"
    x.flush()
    subprocess.run(
        [sys.executable, "-m", "gbdt.repertoire", "--features", str(matrix.resolve()),
         "--model", str((tree / TREE_FILE).resolve()), "--out", str(output.resolve()), "--width", str(x.shape[1])],
        cwd=SOURCE_ROOT, check=True,
    )
    v = np.load(output, allow_pickle=False)
    if v.shape != (len(ROUNDS), len(x)):
        raise ValueError("02 §2：树的前缀数量或预测人数不符")
    return {str(k): row for k, row in zip(ROUNDS, v, strict=True)}


def score(reader, net, tree, seed, n_boot, tmp, *, width, augmented):
    """同一批的网络与树共用行顺序。每个用户只取网络主任务头。"""
    import torch
    from model.batch import to_tensors

    if not reader.n_users:
        raise ValueError("01 §8：验证人群为空")
    users, labels, scores = [], [], []
    rows = np.memmap(tmp / "features", mode="w+", dtype=np.float32, shape=(reader.n_users, width))
    with torch.no_grad():
        for batch in reader:
            n = batch.n_real
            x = batch._replace(label=None)
            scores.append(net(to_tensors(x)).sigmoid()[:n].numpy())
            rows[len(users):len(users) + n] = repertoire.flatten(x, augmented=augmented)
            users.extend(batch.user_id[:n])
            labels.append(batch.label[:n])
    if len(users) != len(set(users)) or set(users) != reader.selected_users:
        raise ValueError("01 §8：验证人群重复或覆盖不全")
    truth = np.concatenate(labels)
    values = {"network": np.concatenate(scores), **tree_scores(tree, rows, tmp)}
    del rows
    if (
        set(np.unique(truth)) != {0, 1}
        or any(v.shape != (len(users),) or not np.isfinite(v).all() for v in values.values())
    ):
        raise ValueError("02 §3：验证标签缺少正负类或分数不合法")
    metrics = {k: dict(auc=float(weighted_auc(truth, v)), ap=float(weighted_ap(truth, v))) for k, v in values.items()}
    pairs = {
        str(n): paired_bootstrap(truth, values["network"], values[str(n)], user_id=users,
                                 seed_a=seed, seed_b=seed, seed=0, n_boot=n_boot).to_json()
        for n in ROUNDS
    }
    return dict(metrics=metrics, pairs=pairs, seed=seed, n=len(users), n_positive=int(truth.sum()),
                digest=canonical_user_digest(users), order_fingerprint=reader.order_fingerprint())


def compare(panel, tree, batch, arm, out, n_boot=1000):
    if any(out.resolve().is_relative_to(p.resolve()) for p in (panel, tree, batch)):
        raise ValueError("03 §1：评估目录不得写入输入目录")
    inputs = [panel / "receipt.json", batch / "plan.json", batch / "trials.json", tree / TRAIN_REPORT_FILE,
              tree / TREE_FILE]
    # 先检查面板角色，再核对冻结批次。评估完成时复查，避免读到一半源目录已被替换。
    ledger = UsageLedger()
    meta = ledger.register(panel)
    repertoire.check_layout(meta)
    task = meta.tasks.get(TASK)
    if (
        meta.anchor != "A02" or not verify_view(panel, meta.panel_id, "train") or task is None
        or (task.label_start, task.label_end, task.available_at) != (LAST_FEATURE + 1, LAST_FEATURE + 4, LAST_FEATURE + 4)
    ):
        raise ValueError("01 §8、§9：只读 A02 已隔离的训练侧留出，且标签须是随后四周")
    snapshot = [file_hash(p) for p in inputs]
    net, seed, supervision = frozen(batch, arm, tree, meta)
    out.mkdir(parents=True, exist_ok=False)
    reader = repertoire.open_split(ledger, meta, seed, development=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        record = read(tree / TRAIN_REPORT_FILE)
        result = score(reader, net, tree, seed, n_boot, Path(tmp),
                       width=record["features"], augmented=record["augmented"])
        result.update(tree_features=record["features"], augmented=record["augmented"],
                      direct=net.cfg.direct, taste=net.cfg.taste)
    if [file_hash(p) for p in inputs] != snapshot or source_manifest() != read(batch / "plan.json")["source"]:
        raise ValueError("07§3：评估期间输入摘要或源码发生变化")
    result.update(arm=arm, panel=meta.panel_id, task=TASK, evaluation_usage=ledger.to_json(),
                  network_usage=supervision, panel_sha256=snapshot[0],
                  plan_sha256=snapshot[1], trials_sha256=snapshot[2],
                  tree_report_sha256=snapshot[3], tree_sha256=snapshot[4])
    atomic(out / "development.json", result)
    print(f"种子 {seed} 完成 A02 训练侧评估，共 {result['n']} 名用户")


def main(argv=None):
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="action", required=True)
    fit = subs.add_parser("fit")
    fit.add_argument("--train", type=Path, required=True)
    fit.add_argument("--augmented", action="store_true", help="增加历史收听和分群的固定统计")
    fit.add_argument("--seed", type=int, choices=SEEDS, required=True)
    fit.add_argument("--out", type=Path, required=True)
    evaluate = subs.add_parser("compare")
    for key in ("panel", "batch", "tree", "out"):
        evaluate.add_argument("--" + key, type=Path, required=True)
    evaluate.add_argument("--arm", required=True)
    evaluate.add_argument("--n-boot", type=int, choices=(1000, 10000), default=1000)
    args = vars(parser.parse_args(argv))
    (fit_tree if args.pop("action") == "fit" else compare)(**args)


if __name__ == "__main__":
    integrity.require("m8_replay.repertoire")  # 00§5.1：RSI 驱动每次启动核对两份哈希清单
    main()
