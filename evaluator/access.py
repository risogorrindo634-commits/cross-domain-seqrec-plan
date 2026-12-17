"""核对候选与对照产物里的读取记录 `access_log.json`（02§6 前提 2）。

**受保护组件**（00§5.1）。这一层回答一个问题：*这份产物是不是经受保护的启动器产生的，
产生它的那次运行到底看见了什么。* 训练代码自填的 `data_usage` 只用来和读取记录对照，
不作为依据（00§2#3：自证不算证据）。

做四件事，任一不过都拒绝判定（02§6 前提 2 的原文顺序）：

1. **签名与绑定**。调启动器的 `verify_access_log`：核对 HMAC 签名、登记目录里的副本、
   产物文件摘要（换权重、换预测会被发现）、以及递归验证整条继承链（03§1.1 第 5 条）。
2. **推理未挂载标签**。产生预测文件的那次 `predict`，读取记录里不许出现任何 `labels:`。
3. **截止期**。把读取记录里本次挂载和继承链上的全部挂载当作已读，按 01§9 逐条检查。
   这一步不看 `data_usage`：可见即已读（03§1.1 第 2 条）。
4. **与自报对照**。启动器在训练结束时已把挂载清单与 `data_usage` 逐项比过，结果记在读取
   记录的 `self_report` 里。这里只认那份结果：有未申报或申报了却没挂载的项，就拒绝判定
   （03§1 最后一句：读取记录有、自报没有，与越界同样处理）。

**密钥**：签名是 HMAC（启动器里写了为什么），所以核对方要持有同一把密钥。路径只从命令行
显式参数来（03§1），不设默认值、不读环境变量。

**拿不到记录或拿不到密钥时**（替方案拍的决定，契约没写这一档）：按 00§5.1 的开发/正式两档
处理。哈希清单齐全或 `--formal` 时，缺记录即按 02§6 前提 2 拒绝判定；清单缺失的开发阶段
只记 note，并把 `registrable` 压成 False——结论只作参考，不能用于晋级。主干上现有的产物
都还没走启动器，这一档是为了让它们仍能跑出参考数字，不是给正式判定留口子。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from evaluator.premise import DataUse, PremiseFailure, RunDir, View, check_cutoffs
from launcher.core import ACCESS_LOG, RUNS_DIR, LaunchError, read_key, verify_access_log
from panel_io.meta import PanelMeta

Side = Literal["candidate", "reference"]

#: 读取记录的核对结论。`absent` 只在开发档出现。
AccessStatus = Literal["verified", "absent", "failed"]


@dataclass
class AccessReport:
    """一个配置（候选或对照）所有种子的读取记录核对结果。"""

    side: Side
    status: AccessStatus
    failures: tuple[PremiseFailure, ...] = ()
    notes: list[str] = field(default_factory=list)
    #: 每个种子一条摘要，便于复核时按 run_id 去登记目录里翻原始记录。
    runs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.status == "verified"

    def to_json(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "status": self.status,
            "failures": [f.to_json() for f in self.failures],
            "notes": list(self.notes),
            "runs": list(self.runs),
        }


def _mount_uses(
    log: dict[str, Any],
    anchor: PanelMeta,
    declared: Sequence[DataUse],
) -> list[DataUse]:
    """把读取记录里的挂载摊平成 `DataUse`，交给 01§9 的截止期检查。

    读取记录只说「看见了什么」，不说「拿来做什么」（03§1.1 第 2 条），所以 `use` 填
    `finetune`（本次）或 `inherited`（继承链）——`use` 只影响报错文案，不影响上限的算法。
    跨数据集的挂载要 `source_dev_anchor_end` 才能比周期号（问题说明 1），记录里没有这一项，
    就按 (panel, reads) 从自报里取；自报也没有，`check_cutoffs` 会判成不可比。
    """
    hint = {
        (u.panel, u.reads): u.source_dev_anchor_end
        for u in declared
        if u.source_dev_anchor_end is not None
    }
    out: list[DataUse] = []
    groups: list[tuple[str | None, list[dict]]] = [(None, list(log.get("mounts") or []))]
    for entry in log.get("inherited") or []:
        groups.append((str(entry.get("run_id")), list(entry.get("mounts") or [])))
    for from_run, mounts in groups:
        for m in mounts:
            reads = str(m.get("reads", ""))
            if reads.startswith("eval_users:"):
                continue  # 应评清单不是标签也不是特征，截止期按特征记，不单独检查
            out.append(
                DataUse(
                    panel=str(m.get("panel")),
                    use="inherited" if from_run else "finetune",
                    reads=reads,
                    cutoff=int(m.get("cutoff")),
                    split=None if m.get("split") is None else str(m["split"]),
                    dataset=None if m.get("dataset") is None else str(m["dataset"]),
                    source_dev_anchor_end=hint.get((str(m.get("panel")), reads)),
                    inherited_from=from_run,
                )
            )
    return out


def _self_report_failures(log: dict[str, Any], registry: Path, side: Side) -> list[PremiseFailure]:
    """读取记录（含继承链上的训练记录）里启动器写下的自报对照结果。"""
    out: list[PremiseFailure] = []
    logs = [log]
    for entry in log.get("inherited") or []:
        copy = registry / RUNS_DIR / f"{entry.get('run_id')}.json"
        if copy.is_file():
            logs.append(json.loads(copy.read_text(encoding="utf-8")))
    for one in logs:
        if one.get("role") != "train":
            continue
        rep = one.get("self_report") or {}
        if not rep.get("checked"):
            out.append(
                PremiseFailure(
                    "missing_usage",
                    side,
                    f"03§1：运行 {one.get('run_id')} 的读取记录里没有与 data_usage 的对照结果"
                    "（train_report.json 缺失或训练未成功结束）；按 02§6，缺项与越界同样处理",
                )
            )
            continue
        for key, why in (
            ("undeclared", "读取记录里挂载了、`data_usage` 没申报"),
            ("not_mounted", "`data_usage` 申报了、读取记录里没挂载"),
        ):
            for item in rep.get(key) or []:
                out.append(
                    PremiseFailure(
                        "self_report_mismatch",
                        side,
                        f"03§1：运行 {one.get('run_id')} 的自报与读取记录不一致——{why}：{item}",
                    )
                )
    return out


def check_run(
    run_dir: Path,
    anchor: PanelMeta,
    *,
    side: Side,
    view: View,
    key: bytes,
    registry: Path,
    declared: Sequence[DataUse] = (),
) -> tuple[list[PremiseFailure], dict[str, Any]]:
    """核对一个种子目录的读取记录。返回（不满足的前提, 这次运行的摘要）。"""
    try:
        log = verify_access_log(run_dir, key, registry)
    except LaunchError as exc:
        return [PremiseFailure("bad_access_log", side, f"02§6 前提 2：{run_dir} 的读取记录不可信：{exc}")], {
            "dir": str(run_dir),
            "status": "failed",
            "detail": str(exc),
        }

    failures: list[PremiseFailure] = []
    if log.get("role") == "predict":
        labels = [m for m in log.get("mounts") or [] if str(m.get("reads", "")).startswith("labels:")]
        for m in labels:
            failures.append(
                PremiseFailure(
                    "label_in_inference",
                    side,
                    f"02§6 前提 2：产生预测的那次推理挂载了监督标签 {m.get('reads')}"
                    f"（面板 {m.get('panel')}，运行 {log.get('run_id')}）",
                )
            )
    failures += check_cutoffs(_mount_uses(log, anchor, declared), anchor, side=side, view=view)
    failures += _self_report_failures(log, registry, side)
    summary = {
        "dir": str(run_dir),
        "status": "failed" if failures else "verified",
        "run_id": log.get("run_id"),
        "role": log.get("role"),
        "task": log.get("task"),
        "seed": log.get("seed"),
        "question_id": log.get("question_id"),
        "integrity": log.get("integrity"),
        "parents": [p.get("run_id") for p in log.get("parents") or []],
    }
    return failures, summary


def check_access_logs(
    run: RunDir,
    anchor: PanelMeta,
    *,
    side: Side,
    view: View = "oot",
    key_path: Path | None,
    registry: Path | None,
    strict: bool,
) -> AccessReport:
    """核对一个配置全部种子的读取记录（02§6 前提 2）。

    `strict` 为真（`--formal`，或 00§5.1 的两份哈希清单已齐全）时，缺密钥、缺记录一律
    拒绝判定；为假时只记 note，结论降为参考。
    """
    report = AccessReport(side=side, status="verified")
    dirs = [Path(p) for p in run.prediction_paths]
    if not dirs:
        report.status = "absent"
        report.notes.append(f"02§6 前提 2：{side} 没有可核对的产物目录")
        return report
    if key_path is None or registry is None:
        detail = (
            "02§6 前提 2：没有给 --key / --registry，无法核对读取记录的签名"
            "（03§1.1 第 3 条：签名密钥只从显式参数来）"
        )
        if strict:
            report.status = "failed"
            report.failures = (PremiseFailure("no_access_log", side, detail),)
        else:
            report.status = "absent"
            report.notes.append(detail + "；开发阶段只记录，结论不可登记")
        return report
    try:
        key = read_key(key_path)
    except LaunchError as exc:
        report.status = "failed"
        report.failures = (PremiseFailure("bad_access_log", side, f"02§6 前提 2：{exc}"),)
        return report

    missing = [d for d in dirs if not (d / ACCESS_LOG).is_file()]
    if missing:
        detail = (
            f"02§6 前提 2：{side} 的 {len(missing)} 个种子目录里没有 {ACCESS_LOG}，"
            f"不是经启动器产生的产物（第一个是 {missing[0]}）"
        )
        if strict:
            report.status = "failed"
            report.failures = (PremiseFailure("no_access_log", side, detail),)
        else:
            report.status = "absent"
            report.notes.append(detail + "；开发阶段只记录，结论不可登记")
        return report

    failures: list[PremiseFailure] = []
    for d in dirs:
        f, summary = check_run(
            d, anchor, side=side, view=view, key=key, registry=registry, declared=run.usage
        )
        failures += f
        report.runs.append(summary)
    if failures:
        report.status = "failed"
        report.failures = tuple(failures)
    return report
