"""`train` 入口（契约 03 §1）。

    train --panel <anchor_dir> [--panel <anchor_dir> ...] --task <name> --out <dir>
          --seed <int> [--pretrain-panel <anchor_dir> ...] [--init <model_dir>]
          [--devices <n>] [--recipe <file>] [--device-cache-mib <MiB>]

读写范围（03 §1）：业务文件只从 `--panel` / `--pretrain-panel` / `--init` / `--recipe`
读，产物只写 `--out`，输入路径一律只读，不读环境变量里的数据路径，不写死任何目录。

**这个文件里没有构造 `PanelReader` 的路径。** 所有读取都经过 `UsageLedger`，于是
`data_usage`（03 §1）不可能填错——拿不到账本就拿不到读取器。`tests/test_usage_ledger.py`
里有一条静态扫描在守这件事：它扫 `train.py`、`predict.py` 和 `model/`，一旦出现
`PanelReader(` 就报错。

默认单锚点、单任务。联合配方按锚点对齐主辅任务，只验证最晚锚点的主任务。
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ledger.usage import UsageLedger
from model.config import (
    CONFIG_FILE,
    TRAIN_REPORT_FILE,
    ConfigError,
    model_payload,
    parse_recipe,
    recipe_payload,
)
from model.errors import TrainError
from model.backend import resolve_device, train_epochs
from panel_io.tables import canonical_user_digest
from panel_io.bridge import training_order
from panel_io.hashing import SALTS
from panel_io.integrity import TARGET_CONTRACT_SET
from panel_io.meta import PanelMeta, meta_fingerprint
from panel_io.reader import UserFilter, training_population
from panel_io.validate import validate_source
from panel_io.views import verify_view, view_digest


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
    p.add_argument("--require-npu", action="store_true", help="未取得昇腾设备时立即停止")
    p.add_argument(
        "--device-cache-mib", type=int, default=0, metavar="MiB",
        help="训练和验证张量合计缓存上限（MiB）。默认 0 关闭，不包括模型和计算工作区",
    )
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
        prepared = verify_view(path, meta.panel_id, "train")
        violations = [] if prepared else validate_source(meta, ledger.source_of(meta))
        if violations:
            lines = "\n".join(f"  - {v.rule}：{v.detail}" for v in violations[:10])
            raise TrainError(
                f"面板 {meta.panel_id}（{path}）有 {len(violations)} 条违规，不训练：\n{lines}"
            )
        report.append({"panel": meta.panel_id, "path": str(path), "violations": 0,
                       "panel_contract_version": meta.contract_version, "prepared_view": prepared})
    return report


def _check_anchors(metas, task, joint):
    """01 §3、§9：相同列名不足以证明统计量、标签窗口和拟合坐标系相同。"""
    if (len(metas) > 1) != joint or len(metas) > 6:
        raise TrainError("01 §2：单锚点配方只接受一个面板，多锚点配方要求 2 到 6 个面板")
    if not joint:
        return
    ends = [m.feature_end for m in metas]
    if ends != sorted(set(ends)):
        raise TrainError("01 §3：训练锚点必须按特征截止期严格递增")

    def signature(m):
        spec = m.tasks[task]
        return (m.dataset, meta_fingerprint(m), m.fitted, m.backfilled, m.split_source,
                spec.label_start - m.feature_end, spec.label_end - m.feature_end)

    last = metas[-1]
    if any(signature(m) != signature(last) for m in metas[:-1]):
        raise TrainError("01 §3、§9：联合锚点的数据域、特征或主任务口径不一致")
    if any(m.tasks[task].available_at > last.tasks[task].available_at for m in metas):
        raise TrainError("01 §9：历史面板的主任务晚于最末锚点的训练截止期")


def _routing(model, reader, device):
    """只汇总验证用户的专家权重，补位用户不参与统计。"""
    from model.loop import iter_tensor_batches

    model.eval()
    values = []
    for batch in iter_tensor_batches(reader, device):
        gates = model.moe.weights(batch.numeric, batch.present).cpu().numpy()
        values.append(gates[batch.pad_mask.cpu().numpy() > 0])
    scores = np.concatenate(values)
    return dict(n_users=len(scores), mean=scores.mean(0).tolist(), std=scores.std(0).tolist(),
                top_count=np.bincount(scores.argmax(1), minlength=scores.shape[1]).tolist())


def _supervised(args, panels, ledger, validated, settings, *, auxiliary=(), column_chunks=1,
                ordinal=False, first_week=False, shuffle=True):
    """04 §3：树和单网共用主标签、训练人群与留出规则。树按分片顺序构造外存矩阵。"""
    metas = [meta for meta, _ in panels]
    primary = metas[-1]
    # 2. 监督训练：读标签，截止期 = 该任务的 available_at（01 §9）。
    #    split 只能是 'train'——账本对 'test' 直接抛错（01 §8 规则 2）。
    #    验证集按 user_id 的确定性哈希从 train 里切（01 §8 规则 2 允许），用 val_split
    #    这个盐，不与低资源阶梯共用（方案 审视（三））。
    val_filter = UserFilter(fraction=settings.val_fraction, purpose="val_split")
    train_filter = UserFilter(
        fraction=settings.val_fraction, purpose="val_split", complement=True
    )
    readers, norm_readers, summaries = [], [], []
    common = dict(batch_size=settings.batch_size, column_chunks=column_chunks)
    for i, meta in enumerate(metas):
        reader = ledger.open_labels(
            meta, task=args.task, use="finetune", split="train", auxiliary=auxiliary,
            user_filter=train_filter, seed=args.seed + i, shuffle=shuffle,
            stream_order=training_order(meta, settings.stream_order) if shuffle else "default", **common,
        )
        if not reader.n_users:
            raise TrainError(f"01 §8：面板 {meta.panel_id} 的训练人群切完验证集之后是空的")
        if ordinal:
            from model.ordinal import POSITIONS
            reader.check_label_order(POSITIONS)
        if first_week:
            from model.repertoire_layout import check_week_order
            check_week_order(reader)
        readers.append(reader)
        # 只从本窗已过账本的主任务用户中拟合统计量，不能拿跨窗并集补进本窗。
        fitting = UserFilter(eligible=reader.selected_users)
        norm_readers.append(ledger.open_features(
            meta, "norm_stats", user_filter=fitting, seed=args.seed, **common,
        ))
        summaries.append(dict(panel=meta.panel_id, n_train=reader.n_users,
                              cutoff=meta.tasks[args.task].available_at,
                              sha256=canonical_user_digest(reader.selected_users),
                              auxiliary=list(reader.auxiliary)))
        if validated[i]["prepared_view"]:
            summaries[-1]["view_sha256"] = view_digest(panels[i][1])
    if any(not any(name in r.auxiliary for r in readers) for name in auxiliary):
        raise TrainError("01 §9：辅助任务在所有锚点均缺失或未到可用期")
    val_reader = ledger.open_labels(
        primary, task=args.task, use="finetune", split="train",
        user_filter=val_filter, seed=args.seed, **common,
    )
    unique_users = frozenset().union(*(r.selected_users for r in readers))
    if unique_users & val_reader.selected_users:
        raise TrainError("01 §8：锚点间出现训练与验证用户交叉")

    population = training_population(readers)
    return readers, norm_readers, summaries, val_reader, unique_users, population


def _stage_training(stack, out, readers, norm_readers, validation, *, npu):
    """03 §1、§3：只并行不同窗的特征解码与暂存，全部成功后按原序拟合和训练。"""
    stages = []
    for reader, stats in zip(readers, norm_readers, strict=True):
        if reader.stream_order == "default":
            continue
        # 01 §8：仅末窗附带独立的验证用户。打开标签与登记都已经在主线程完成。
        held = validation if reader is readers[-1] and validation.n_users else None
        stages.append(reader.stage_training(out, stats=stats, validation=held))
    if not npu or len(stages) < 2:
        for ctx in stages:
            stack.enter_context(ctx)
        return

    from concurrent.futures import ThreadPoolExecutor

    # 03 §4.1：每窗独立的临时文件仍只在 --out。并行暂存最多同时解码五个分片，
    # 不缓存整窗。每个线程独占一份退出栈，防止另一窗出错时提前关闭在途文件。
    holders = [stack.enter_context(ExitStack()) for _ in stages]
    with ThreadPoolExecutor(max_workers=min(5, len(stages))) as pool:
        futures = [pool.submit(holder.enter_context, ctx)
                   for holder, ctx in zip(holders, stages, strict=True)]
        for future in futures:
            future.result()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.device_cache_mib < 0:
        raise TrainError("03 §4.1：--device-cache-mib 必须为非负整数")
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
    payload = recipe_payload(args.recipe)
    if "estimator" in payload:
        from gbdt.control import Control, train_control

        control = Control.parse(payload)
        control.check_request(args, panels)
        _check_anchors([m for m, _ in panels], args.task, control.joint)
        validated = _validate_panels(panels, ledger)
        readers, features, anchors, val, _, population = _supervised(
            args, panels, ledger, validated, control, shuffle=False,
        )
        return train_control(
            args, control, readers, features, val, ledger, anchors, population, validated,
            contract=TARGET_CONTRACT_SET, started=started,
        )

    # 03 §2、04 §2：两个后端的线程运行库须在各自的子进程中加载。
    import torch
    from model.activity import check_activity
    from model.columns import ColumnPlan
    from model.joint import AnchorBatches
    from model.listens import check_listens
    from model.loop import CachedBatches, fit_normalizer, peak_memory, seed_everything
    from model.net import PanelNet, load_init, save_model
    from model.repertoire import check_repertoire
    from model.repertoire_layout import check_windows
    from panel_io.session import check_session

    if args.init is not None and (args.init / CONFIG_FILE).is_file() and "estimator" in model_payload(args.init):
        raise TrainError("04 §2：单网不得继承树对照，训练和推理须隔离树产物")
    validated = _validate_panels(panels + pretrain, ledger)
    recipe = parse_recipe(payload, path=args.recipe, tasks=(args.task,))
    device = resolve_device(args.devices)
    if args.require_npu and device.type != "npu":
        raise TrainError("03 §3：本次要求昇腾设备，禁止自动回退到其他设备")
    seed_everything(args.seed)

    metas = [meta for meta, _ in panels]
    _check_anchors(metas, args.task, recipe.train.joint)
    for meta in metas:
        check_repertoire(meta, recipe.model.repertoire, recipe.model.direct, recipe.model.taste, role="train")
    if recipe.model.repertoire != "off":
        check_windows(metas, tasks=recipe.model.tasks, train_ends=recipe.model.repertoire_train_ends)
        if args.init is not None:
            raise TrainError("01 §9：复听对照从头训练，不继承其他模型的截止期和留出用户")
    primary = metas[-1]
    auxiliary = recipe.model.tasks[1:]

    if pretrain or recipe.train.pretrain_epochs:
        raise TrainError("03 §1：尚未实现自监督目标，不接受预训练面板或预训练轮数")
    readers, norm_readers, summaries, val_reader, unique_users, population = _supervised(
        args, panels, ledger, validated, recipe.train, auxiliary=auxiliary,
        column_chunks=recipe.model.column_chunks, ordinal=recipe.model.ordinal != "off",
        first_week=recipe.model.first_week != "off",
    )
    train_reader = AnchorBatches(readers, args.seed) if recipe.train.joint else readers[0]

    if recipe.model.hierarchy != "off":
        from panel_io.item_context import check_days, check_context
        check_days(primary)
        if recipe.model.hierarchy == "context":
            check_context(primary)
    check_session(primary, args.task, recipe.model.behavior)
    check_listens(primary, args.task, recipe.model.listen_mode)
    check_activity(primary, args.task, recipe.model.activity, recipe.model.daily_encoder)
    plan = ColumnPlan.from_meta(primary, with_lags=recipe.model.pwm != "off")
    n_numeric = plan.n_numeric
    model = PanelNet(recipe.model, meta_fingerprint(primary), plan=plan)

    # 03 §1、§4.1：临时数据仅在本次训练期间、仅在 --out 所在文件系统内存在。
    cache_report = None
    with ExitStack() as stack:
        _stage_training(stack, out, readers, norm_readers, val_reader, npu=device.type == "npu")
        norm_batches = fit_normalizer(model, norm_readers, device)
        model.to(device)

        # 3. --init：按组继承权重，并把那个模型登记的 data_usage 原样挂进来（01 §9）。
        inherited_usage = None
        inherited_weights = None
        if args.init is not None:
            inherited_usage = ledger.inherit(args.init)
            inherited_weights = load_init(model, args.init, recipe.train.init_groups)

        if not args.quiet:
            print(
                f"train: {primary.panel_id} / {args.task}，"
                f"训练 {train_reader.n_users} 条（{len(unique_users)} 人）、验证 {val_reader.n_users} 人，"
                f"设备 {device}，种子 {args.seed}"
            )

        training = train_reader
        validation = val_reader if val_reader.n_users else None
        if args.device_cache_mib:
            # 03 §4.1：两个切分共用一份预算，分开保管。模型、优化器和工作区另计。
            budget = args.device_cache_mib * 1024**2
            training = CachedBatches(train_reader, device, available_bytes=budget, validation=False)
            if validation is not None:
                validation = CachedBatches(
                    val_reader, device, available_bytes=budget - training.tensor_bytes, validation=True,
                )
            cache_report = {
                "limit_bytes": budget, "train": training.summary(),
                "validation": None if validation is None else validation.summary(),
            }
        history = train_epochs(
            model, train_reader=training, val_reader=validation, cfg=recipe.train, device=device,
        )
        with torch.no_grad():
            routing = _routing(model, validation, device) if model.moe is not None and validation is not None else None
        del training, validation

    # 6. 落产物：权重（safetensors，不用 pickle）、config.json、train_report.json。
    save_model(model, out)
    provenance = {
        # 00§7：代码面向的契约集和面板生成版本分开记录。签发状态只认启动器。
        "contract_target": TARGET_CONTRACT_SET,
        "panel_contract_versions": {m.panel_id: m.contract_version for m, _ in panels + pretrain},
    }
    config_payload = {
        **provenance,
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
    if recipe.model.pwm != "off":
        config_payload["pwm_layout"] = model.mix.audit()
    (out / CONFIG_FILE).write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    last = history[-1]
    report: dict[str, Any] = {
        **provenance,
        "task": args.task,
        "seed": args.seed,
        "devices": args.devices,
        "device": str(device),
        "panels": [m.panel_id for m, _ in panels],
        # 准备端拟合记录与模型经账本实际读取的面板分开报告。
        "adapter_fitted": [dict(name=a.name, max_period=a.max_period, sha256=a.sha256)
                           for a in primary.fitted],
        "pretrain_panels": [m.panel_id for m, _ in pretrain],
        "validated": validated,
        "anchors": summaries,
        "train_users": len(unique_users),
        "training_population": population,
        "training_order": [r.stream_order for r in readers],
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
            **({"pwm": model.body.cost(recipe.train.batch_size)} if recipe.model.pwm != "off" else {}),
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
            "sha256": canonical_user_digest(val_reader.selected_users),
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
    if recipe.train.ema_samples:
        report["parameter_ema"] = {
            "decay_samples": recipe.train.ema_samples,
            "updates": sum(row.ema_updates for row in history),
            "valid_samples": sum(row.n_train for row in history),
            "applied_after_epoch": history[-1].epoch,
        }
        report["early_stopping"]["note"] = (
            "06§3#2：固定训满所有轮次，在最后一次验证前写回参数平均，不按指标选择权重"
        )
    if cache_report is not None:
        report["memory"]["device_cache"] = cache_report
    if routing is not None:
        report["validation_routing"] = routing
    if inherited_usage is not None:
        report["init"] = {
            "dir": inherited_usage.from_init,
            "weights": None if inherited_weights is None else inherited_weights.to_json(),
        }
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
