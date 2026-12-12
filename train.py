"""`train` 入口（契约 03 §1）。

    train --panel <anchor_dir> [--panel <anchor_dir> ...] --task <name> --out <dir>
          --seed <int> [--pretrain-panel <anchor_dir> ...] [--init <model_dir>]
          [--devices <n>] [--recipe <file>]

读写范围（03 §1）：业务文件只从 `--panel` / `--pretrain-panel` / `--init` / `--recipe`
读，产物只写 `--out`，输入路径一律只读，不读环境变量里的数据路径，不写死任何目录。

**这个文件里没有构造 `PanelReader` 的路径。** 所有读取都经过 `UsageLedger`，于是
`data_usage`（03 §1）不可能填错——拿不到账本就拿不到读取器。`tests/test_usage_ledger.py`
里有一条静态扫描在守这件事：它扫 `train.py`、`predict.py` 和 `model/`，一旦出现
`PanelReader(` 就报错。

M3 是骨架。`model/net.py` 的 `PanelNet` 刻意什么都不建模，M4 才实装。
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ledger.usage import UsageLedger
from model.config import (
    CONFIG_FILE,
    TRAIN_REPORT_FILE,
    ConfigError,
    load_recipe,
)
from model.loop import (
    TrainError,
    fit_normalizer,
    meta_fingerprint,
    peak_memory,
    resolve_device,
    seed_everything,
    train_epochs,
)
from model.columns import ColumnPlan
from model.net import PanelNet, load_init, save_model
from panel_io.hashing import SALTS
from panel_io.meta import PanelMeta
from panel_io.reader import UserFilter
from panel_io.validate import validate_source

#: 03 §1 登记的契约版本，进报告，方便日后对账。
CONTRACT_VERSIONS = {"01": "0.4", "02": "0.4", "03": "0.3"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="train", description="在面板上训练（契约 03 §1）")
    p.add_argument(
        "--panel",
        type=Path,
        action="append",
        required=True,
        metavar="ANCHOR_DIR",
        help="带该任务标签的面板，用于监督训练；可重复",
    )
    p.add_argument("--task", required=True, help="任务名")
    p.add_argument("--out", type=Path, required=True, help="产物目录，只写这里")
    p.add_argument("--seed", type=int, required=True, help="种子；读取顺序由它决定（03 §3）")
    p.add_argument(
        "--pretrain-panel",
        type=Path,
        action="append",
        default=None,
        metavar="ANCHOR_DIR",
        help="只读特征的面板，可以没有标签，用于预训练或拟合统计量；可重复",
    )
    p.add_argument("--init", type=Path, default=None, metavar="MODEL_DIR", help="从已有模型继续训练")
    p.add_argument("--devices", type=int, default=1, help="卡数；M3 只支持 1")
    p.add_argument("--recipe", type=Path, default=None, help="recipe 文件（JSON）")
    p.add_argument(
        "--unsafe-read",
        action="store_true",
        help="允许绕过账本读数据（方案 风险 1）。打开就在 train_report.json 里盖戳，"
        "这一次的结果不得用于晋级。M3 的 train 自己没有绕过账本的读取路径，"
        "它是留给适配器调试和临时看数据的（M5 起）",
    )
    p.add_argument("--quiet", action="store_true", help="不打印进度")
    return p


def _validate_panels(metas: Sequence[tuple[PanelMeta, Path]], ledger: UsageLedger) -> list[dict[str, Any]]:
    """每个面板先过一遍 01 §10 的校验。不符合 01 的输入直接报错（03 §5）。"""
    report: list[dict[str, Any]] = []
    for meta, path in metas:
        violations = validate_source(meta, ledger.source_of(meta))
        if violations:
            lines = "\n".join(f"  - {v.rule}：{v.detail}" for v in violations[:10])
            raise TrainError(
                f"面板 {meta.panel_id}（{path}）有 {len(violations)} 条违规，不训练：\n{lines}"
            )
        report.append({"panel": meta.panel_id, "path": str(path), "violations": 0})
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ledger = UsageLedger(allow_unsafe_read=args.unsafe_read)

    # 1. 登记面板。只有登记过的面板才读得到（03 §1：只从显式传入的参数读取）。
    panels: list[tuple[PanelMeta, Path]] = []
    for path in args.panel:
        panels.append((ledger.register(path, role="--panel"), Path(path)))
    pretrain: list[tuple[PanelMeta, Path]] = []
    for path in args.pretrain_panel or []:
        pretrain.append((ledger.register(path, role="--pretrain-panel"), Path(path)))

    for meta, path in panels:
        if args.task not in meta.tasks:
            raise TrainError(
                f"面板 {meta.panel_id}（{path}）没有任务 {args.task!r}；"
                f" 有的是 {sorted(meta.tasks)}"
            )
    validated = _validate_panels(panels + pretrain, ledger)

    recipe = load_recipe(args.recipe, tasks=(args.task,))
    device = resolve_device(args.devices)
    seed_everything(args.seed)

    primary, primary_path = panels[0]
    if len(panels) > 1:
        # 多面板联合训练要先对齐列定义，再按样本自己的锚点算 usable（方案 joint_loss）。
        # M3 不做：它会把 M4 的多任务头和锚点掩码提前写成猜测。
        raise TrainError(
            f"--panel 给了 {len(panels)} 个面板。多锚点联合训练要按每条样本自己的锚点算"
            " usable 掩码（方案 joint_loss），随 M4 的多任务头一起做；M3 先用一个面板"
        )

    # 2. 拟合归一化统计量：读特征，截止期 = feature_end（01 §9）。
    norm_readers = [
        ledger.open_features(
            meta,
            "norm_stats",
            batch_size=recipe.train.batch_size,
            seed=args.seed,
            column_chunks=recipe.model.column_chunks,
        )
        for meta, _ in [(primary, primary_path), *pretrain]
    ]

    plan = ColumnPlan.from_meta(primary)
    n_numeric = plan.n_numeric
    model = PanelNet(recipe.model, meta_fingerprint(primary), plan=plan).to(device)

    norm_batches = fit_normalizer(model, norm_readers, device)

    # 3. --init：按组继承权重，并把那个模型登记的 data_usage 原样挂进来（01 §9）。
    inherited_usage = None
    inherited_weights = None
    if args.init is not None:
        inherited_usage = ledger.inherit(args.init)
        inherited_weights = load_init(model, args.init, recipe.train.init_groups)

    # 4. 预训练：只读特征（03 §1：--pretrain-panel 只读特征，可以没有标签）。
    #    M3 的骨架没有自监督目标，所以这里只在 recipe 要求时读一遍并登记，不假装训了。
    pretrain_note = None
    if recipe.train.pretrain_epochs > 0:
        if not pretrain:
            raise TrainError("recipe 里 pretrain_epochs > 0，但没有给 --pretrain-panel")
        for meta, _ in pretrain:
            ledger.open_features(
                meta,
                "pretrain",
                batch_size=recipe.train.batch_size,
                seed=args.seed,
                shuffle=True,
                column_chunks=recipe.model.column_chunks,
            )
        pretrain_note = (
            "按 recipe 读了预训练面板的特征并登记，但 M3 的骨架没有自监督目标，"
            "权重没有被预训练改动；预训练目标在 M4 随模型实装一起做"
        )

    # 5. 监督训练：读标签，截止期 = 该任务的 available_at（01 §9）。
    #    split 只能是 'train'——账本对 'test' 直接抛错（01 §8 规则 2）。
    #    验证集按 user_id 的确定性哈希从 train 里切（01 §8 规则 2 允许），用 val_split
    #    这个盐，不与低资源阶梯共用（方案 审视（三））。
    val_filter = UserFilter(fraction=recipe.train.val_fraction, purpose="val_split")
    train_filter = UserFilter(
        fraction=recipe.train.val_fraction, purpose="val_split", complement=True
    )
    train_reader = ledger.open_labels(
        primary,
        task=args.task,
        use="finetune",
        split="train",
        user_filter=train_filter,
        batch_size=recipe.train.batch_size,
        seed=args.seed,
        shuffle=True,
        column_chunks=recipe.model.column_chunks,
    )
    val_reader = ledger.open_labels(
        primary,
        task=args.task,
        use="finetune",
        split="train",
        user_filter=val_filter,
        batch_size=recipe.train.batch_size,
        seed=args.seed,
        column_chunks=recipe.model.column_chunks,
    )
    if train_reader.n_users == 0:
        raise TrainError(
            f"面板 {primary.panel_id} 上任务 {args.task!r} 的 split = 'train' 人群切完验证集"
            " 之后是空的；调小 val_fraction 或者检查 labels 表"
        )
    if not args.quiet:
        print(
            f"train: {primary.panel_id} / {args.task}，"
            f"训练 {train_reader.n_users} 人、验证 {val_reader.n_users} 人，"
            f"设备 {device}，种子 {args.seed}"
        )

    history = train_epochs(
        model,
        train_reader=train_reader,
        val_reader=val_reader if val_reader.n_users else None,
        cfg=recipe.train,
        device=device,
    )

    # 6. 落产物：权重（safetensors，不用 pickle）、config.json、train_report.json。
    save_model(model, out)
    config_payload = {
        "contract": CONTRACT_VERSIONS,
        "task": args.task,
        "model": recipe.model.to_json(),
        "meta_fingerprint": model.meta_fingerprint,
        "n_numeric": n_numeric,
        "n_periods": primary.n_periods,
        "panel": primary.panel_id,
        # 03 §1：config.json 要能重建模型。M4 的输入层按列建参数，所以列清单也要在里面
        # （`predict` 仍然从面板的 meta 重算一份，再靠 meta_fingerprint 对账）。
        "columns": plan.to_json(),
    }
    (out / CONFIG_FILE).write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    last = history[-1]
    report: dict[str, Any] = {
        "contract": CONTRACT_VERSIONS,
        "task": args.task,
        "seed": args.seed,
        "devices": args.devices,
        "device": str(device),
        "panels": [m.panel_id for m, _ in panels],
        "pretrain_panels": [m.panel_id for m, _ in pretrain],
        "validated": validated,
        "recipe": recipe.to_json(),
        "recipe_sha256": recipe.sha256,
        "model": {
            "n_params": model.n_params,
            "params_by_group": model.param_counts(),
            "meta_fingerprint": model.meta_fingerprint,
            "config_file": CONFIG_FILE,
            "input_layer": recipe.model.input_layer,
            "use_shortcut": recipe.model.use_shortcut,
            "n_bins": recipe.model.n_bins,
            # 方案 要改的（二）：跨域对齐靠的是语义组，组表不一样就对不上。写进来让它看得见
            "column_groups": list(plan.groups),
            "n_tokens": plan.n_tokens,
        },
        "epochs": [row.to_json() for row in history],
        "metrics": {
            "val_loss": last.val_loss,
            "val_auc": last.val_auc,
            "val_ap": last.val_ap,
            "n_val": last.n_val,
            "n_train": last.n_train,
        },
        "timing": {
            "total_seconds": round(time.perf_counter() - started, 3),
            "epoch_seconds": [round(r.seconds, 3) for r in history],
            "norm_stats_batches": norm_batches["norm_stats"],
            "bin_edges_batches": norm_batches["bins"],
        },
        "memory": {
            **peak_memory(device),
            # M4 第三条验收（700 列下按列轴分块后显存在卡内）要的那个估算
            "column_tokens": model.memory_estimate(recipe.train.batch_size),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        # 03 §3：读取顺序由种子决定并写入报告。
        "order_fingerprint": {
            "train": train_reader.order_fingerprint(),
            "val": val_reader.order_fingerprint(),
        },
        "val_split": {
            "fraction": recipe.train.val_fraction,
            "purpose": "val_split",
            "salt": SALTS["val_split"],
            "n_train": train_reader.n_users,
            "n_val": val_reader.n_users,
        },
        "early_stopping": {
            "enabled": False,
            "note": "按技术实现方案 审视（二）去掉：固定训满 epochs 取最后权重，"
            "data_usage 里因此没有 early_stop 这一条",
        },
        # 03 §1：data_usage。由账本自己登记，不是人填的。
        "data_usage": ledger.to_json(),
        "ledger": ledger.stamp(),
    }
    if inherited_usage is not None:
        report["init"] = {
            "dir": inherited_usage.from_init,
            "weights": None if inherited_weights is None else inherited_weights.to_json(),
        }
    if pretrain_note is not None:
        report["pretrain_note"] = pretrain_note
    if args.unsafe_read or ledger.unsafe_reads:
        # 方案 风险 1 的戳。打开过开关就记，哪怕一次都没真的绕过——「这一轮允许绕过」
        # 本身就是读报告的人该看见的事。
        report["unsafe_read"] = {
            "allowed": bool(args.unsafe_read),
            "used": bool(ledger.unsafe_reads),
            "reads": [u.to_json() for u in ledger.unsafe_reads],
            "note": "开了 --unsafe-read，data_usage 不保证完整，这一次的结果不得用于晋级",
        }

    (out / TRAIN_REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not args.quiet:
        auc = "—" if last.val_auc is None else f"{last.val_auc:.4f}"
        print(f"train: 完成，{len(history)} 个 epoch，验证 AUC {auc}，产物在 {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (TrainError, ConfigError) as exc:
        print(f"train: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
