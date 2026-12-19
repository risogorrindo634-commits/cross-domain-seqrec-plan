"""`predict` 入口（契约 03 §1、02 §1）。

    predict --model <dir> --panel <anchor_dir> --task <name> --out <dir>

03 §1 的两条硬要求：

- 必须给面板 `eval_users/<task>.parquet` 里的**每个**用户都输出分数，缺任何一个就报错
  退出，**不写出部分结果**。所以覆盖检查放在写文件之前：先核清单的 sha256，算完分数
  比对人数，缺一个就退出。写了半份比不写更害人——下一轮评测会在一份残缺的预测上跑出
  一个看起来正常的数。
- `predict_report.json` 记耗时、用户数、每秒处理用户数，以及模型 `data_usage` 中最晚的
  截止期。

这里读的是 test 用户的**特征**，不是标签。01 §8 规则 2 禁止的是训练代码读 test 标签；
`predict` 要在 test 用户上打分，所以它走 `UsageLedger.open_features`——那条路钉死了
`task = None`、`split = None`，碰不到 labels 表。

分数写成 `result_0.csv`：`USER_ID` 加一列以任务名命名的分数列，保留 6 位小数，取值在
[0, 1] 内（02 §1）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from evaluator.predictions import load_eval_users
from ledger.usage import UsageLedger, latest_cutoff_in
from panel_io.views import verify_view, view_digest
from model.config import (
    PREDICT_REPORT_FILE,
    RESULT_FILE,
    TRAIN_REPORT_FILE,
    ConfigError,
    ModelConfig,
    model_payload,
)
from model.backend import resolve_device
from model.errors import ModelError, TrainError
from panel_io.meta import meta_fingerprint

#: 02 §1：分数保留 6 位小数。
SCORE_DECIMALS = 6


class PredictError(RuntimeError):
    """推理跑不下去。"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="predict", description="在面板上打分（契约 03 §1）")
    p.add_argument("--model", type=Path, required=True, metavar="DIR", help="train 的产物目录")
    p.add_argument("--panel", type=Path, required=True, metavar="ANCHOR_DIR", help="要打分的面板")
    p.add_argument("--task", required=True, help="任务名")
    p.add_argument("--out", type=Path, required=True, help="产物目录，只写这里")
    p.add_argument("--batch-size", type=int, default=256, help="批大小；不影响结果")
    p.add_argument("--require-npu", action="store_true", help="未取得昇腾设备时立即停止")
    p.add_argument("--quiet", action="store_true", help="不打印进度")
    return p


def _model_data_usage(model_dir: Path) -> list[dict[str, Any]]:
    """从 `--model` 目录读那个模型登记的 `data_usage`（03 §1）。"""
    report = Path(model_dir) / TRAIN_REPORT_FILE
    if not report.is_file():
        raise PredictError(
            f"03 §1：{report} 不存在。predict_report.json 要记模型 data_usage 里最晚的"
            " 截止期，拿不到就记不了"
        )
    payload = json.loads(report.read_text(encoding="utf-8"))
    usage = payload.get("data_usage")
    if not isinstance(usage, list):
        raise PredictError(f"03 §1：{report} 里没有 data_usage 列表")
    return usage


def _score_neural(args, cfg, ledger, meta, data_usage, *, pwm_layout=None):
    """04 §2：只加载单网参数，树对照的状态不进入单网计算。"""
    from model.activity import check_activity
    from model.columns import ColumnPlan
    from model.listens import check_listens
    from model.loop import score_reader, seed_everything
    from model.net import PanelNet, load_weights
    from model.repertoire import check_repertoire
    from panel_io.session import check_session

    model_dir = Path(args.model)
    if cfg.hierarchy != "off":
        from panel_io.item_context import check_days, check_context
        check_days(meta)
        if cfg.hierarchy == "context":
            check_context(meta)
    check_session(meta, args.task, cfg.behavior)
    check_listens(meta, args.task, cfg.listen_mode)
    check_activity(meta, args.task, cfg.activity, cfg.daily_encoder)
    check_repertoire(meta, cfg.repertoire, cfg.direct, cfg.taste, role="inference")
    if cfg.repertoire_train_ends:
        from model.repertoire_layout import check_forecast

        if cfg.repertoire == "off":
            raise PredictError("01 §9：复听模型配置与训练末周不一致")
        try:
            check_forecast(meta, cfg.tasks, cfg.repertoire_train_ends, data_usage)
        except ModelError as exc:
            raise PredictError(str(exc)) from exc
    elif cfg.repertoire != "off":
        from panel_io.repertoire import LAST_FEATURE

        if meta.feature_end != LAST_FEATURE or latest_cutoff_in(data_usage) != LAST_FEATURE:
            raise PredictError("01 §9：早期三窗复听模型只能在训练截止期对应的下一窗推理")
    # 第二步只读取特征，碰不到标签表。
    device = resolve_device(1)
    if args.require_npu and device.type != "npu":
        raise PredictError("03 §3：本次要求昇腾推理，禁止自动回退到其他设备")
    seed_everything(0)
    plan = ColumnPlan.from_meta(meta, with_lags=cfg.pwm != "off")
    model = PanelNet(cfg, meta_fingerprint(meta), plan=plan).to(device)
    if cfg.pwm != "off" and pwm_layout != model.mix.audit():
        raise PredictError("03 §1、01 §10：PWM 分组或揭晓时延与模型登记不符")
    load_weights(model, model_dir)

    reader = ledger.open_features(
        meta,
        "inference",
        batch_size=args.batch_size,
        seed=0,
        column_chunks=cfg.column_chunks,
    )
    scores = score_reader(model, reader, device)
    return dict(zip(scores.user_id, scores.score)), str(device)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()

    model_dir = Path(args.model)
    config_payload = model_payload(model_dir)
    data_usage = _model_data_usage(model_dir)

    ledger = UsageLedger()
    meta = ledger.register(args.panel, role="--panel")
    prepared = verify_view(Path(args.panel), meta.panel_id, "inference")
    if args.task not in meta.tasks:
        raise PredictError(
            f"面板 {meta.panel_id} 没有任务 {args.task!r}；有的是 {sorted(meta.tasks)}"
        )

    if config_payload.get("task") != args.task:
        raise PredictError("03 §1：预测仅使用主任务单头，请求任务与训练主任务不一致")
    fingerprint = meta_fingerprint(meta)
    trained_on = config_payload.get("meta_fingerprint")
    if trained_on and trained_on != fingerprint:
        raise PredictError(
            f"面板 {meta.panel_id} 的列定义和这个模型训练时用的不一样"
            f"（模型 {str(trained_on)[:12]}…，面板 {fingerprint[:12]}…）。"
            " 形状对得上也不该用：列的含义变了"
        )

    # 1. 清单先读、先核 sha256（02 §2.2、01 §8）。它决定了要给谁打分。
    source = ledger.source_of(meta)
    spec = meta.tasks[args.task].eval_users
    if spec is None:
        # 01§5：投影不带总体统计。文件由视图回执绑定，ID 摘要由独立端与预登记值再核对。
        if not prepared:
            raise PredictError("01§8：缺少推理视图回执")
        frame = source.eval_users(args.task)
        if frame is None or list(frame) != ["user_id"] or frame.user_id.isna().any():
            raise PredictError("01§8：应评名单缺失或格式错误")
        eval_users = [str(u).strip() for u in frame.user_id]
        if not all(eval_users) or len(set(eval_users)) != len(eval_users):
            raise PredictError("01§8：清单用户为空或重复")
        roster = {"sha256": source.eval_users_sha256(args.task)}
    else:
        eval_users = load_eval_users(meta, source, args.task)
        roster = dict(file=spec.file, source=spec.source, sha256=spec.sha256)

    if "estimator" in config_payload:
        from gbdt.control import predict_control

        by_user = predict_control(args, config_payload, ledger, meta, prepared, latest_cutoff_in(data_usage))
        device = "cpu"
    else:
        cfg = ModelConfig.from_json(config_payload.get("model", config_payload))
        if cfg.tasks and cfg.tasks[0] != args.task:
            raise PredictError("03 §1：预测仅使用训练主任务")
        by_user, device = _score_neural(args, cfg, ledger, meta, data_usage,
                                        pwm_layout=config_payload.get("pwm_layout"))

    # 3. 覆盖检查，**在写任何文件之前**（03 §1）。
    missing = [u for u in eval_users if u not in by_user]
    if missing:
        raise PredictError(
            f"03 §1：应评用户清单上有 {len(missing)} 个用户没有分数，"
            f"第一个是 {missing[0]}。报错退出，不写出部分结果"
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "USER_ID": eval_users,
            args.task: [round(float(by_user[u]), SCORE_DECIMALS) for u in eval_users],
        }
    )
    frame.to_csv(
        out / RESULT_FILE,
        index=False,
        encoding="utf-8",
        float_format=f"%.{SCORE_DECIMALS}f",
    )

    elapsed = time.perf_counter() - started
    report = {
        "task": args.task,
        "panel": meta.panel_id,
        "panel_contract_version": meta.contract_version,
        **({"view_sha256": view_digest(Path(args.panel))} if prepared else {}),
        "model": str(model_dir),
        "n_users": len(eval_users),
        "n_scored": len(by_user),
        "n_outside_list": len(by_user) - len(eval_users),
        "seconds": round(elapsed, 3),
        "users_per_second": round(len(eval_users) / elapsed, 2) if elapsed > 0 else None,
        # 03 §1：模型 data_usage 中最晚的截止期。
        "model_latest_cutoff": latest_cutoff_in(data_usage),
        "model_dataset": config_payload.get("panel"),
        "eval_users": roster,
        "device": str(device),
        "result_file": RESULT_FILE,
    }
    (out / PREDICT_REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not args.quiet:
        print(f"predict: {len(eval_users)} 个应评用户都有分数，写到 {out / RESULT_FILE}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (PredictError, ConfigError, ModelError, TrainError) as exc:
        print(f"predict: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
