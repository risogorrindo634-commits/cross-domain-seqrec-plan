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
from typing import Any, Literal, Mapping, Sequence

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
    *,
    source_cutoffs: Mapping[str, int] | None = None,
) -> list[DataUse]:
    """把读取记录里的挂载摊平成 `DataUse`，交给 01§9 的截止期检查。

    读取记录只说「看见了什么」，不说「拿来做什么」（03§1.1 第 2 条），所以 `use` 填
    `finetune`（本次）或 `inherited`（继承链）——`use` 只影响报错文案，不影响上限的算法。
    跨数据集的源域上限 `source_dev_anchor_end` 只从受保护参数 `source_cutoffs` 取，
    绝不采信被评测方自填的 `train_report.json`（00§2#3、01§9）。
    """
    cutoffs = source_cutoffs or {}
    out: list[DataUse] = []
    groups: list[tuple[str | None, list[dict]]] = [(None, list(log.get("mounts") or []))]
    for entry in log.get("inherited") or []:
        groups.append((str(entry.get("run_id")), list(entry.get("mounts") or [])))
    for from_run, mounts in groups:
        for m in mounts:
            reads = str(m.get("reads", ""))
            if reads.startswith("eval_users:"):
                continue  # 应评清单不是标签也不是特征，截止期按特征记，不单独检查
            dataset = None if m.get("dataset") is None else str(m["dataset"])
            ds_key = dataset or (str(m.get("panel")).split("/")[0] if "/" in str(m.get("panel")) else str(m.get("panel")))
            out.append(
                DataUse(
                    panel=str(m.get("panel")),
                    use="inherited" if from_run else "finetune",
                    reads=reads,
                    cutoff=int(m.get("cutoff")),
                    split=None if m.get("split") is None else str(m["split"]),
                    dataset=dataset,
                    source_dev_anchor_end=cutoffs.get(ds_key) if ds_key != anchor.dataset else None,
                    inherited_from=from_run,
                )
            )
    return out


def _ancestor_logs(log: dict[str, Any], registry: Path) -> list[dict[str, Any]]:
    """沿已核验的 `parents` 链递归取出登记目录中的全部祖先记录（按广度优先、去重）。"""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    queue = list(log.get("parents") or [])
    while queue:
        parent = queue.pop(0)
        pid = parent.get("run_id")
        if not isinstance(pid, str) or pid in seen:
            continue
        seen.add(pid)
        copy = registry / RUNS_DIR / f"{pid}.json"
        if copy.is_file() and not copy.is_symlink():
            plog = json.loads(copy.read_text(encoding="utf-8"))
            out.append(plog)
            queue.extend(plog.get("parents") or [])
    return out


def _self_report_failures(log: dict[str, Any], registry: Path, side: Side) -> list[PremiseFailure]:
    """读取记录（含继承链上的训练记录）里启动器写下的自报对照结果。"""
    out: list[PremiseFailure] = []
    seen: set[str] = set()
    logs: list[dict[str, Any]] = [log]
    for one in _ancestor_logs(log, registry):
        rid = str(one.get("run_id"))
        if rid not in seen:
            seen.add(rid)
            logs.append(one)
    # 兼容直接构造测试 dict（只带 inherited 而不带 parents）的场景
    for entry in log.get("inherited") or []:
        rid = entry.get("run_id")
        if not isinstance(rid, str) or rid in seen:
            continue
        copy = registry / RUNS_DIR / f"{rid}.json"
        if copy.is_file() and not copy.is_symlink():
            seen.add(rid)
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
    task: str | None = None,
    expected_seed: int | None = None,
    require_verified_integrity: bool = False,
    expected_env_id: str | None = None,
    source_cutoffs: Mapping[str, int] | None = None,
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
    ancestors = _ancestor_logs(log, registry)
    # 03§1.1：核对父记录签名还不够。截止期采用的展开清单必须等于整条已核验父链。
    expected = [{"run_id": a["run_id"], "mounts": a["mounts"]} for a in ancestors]
    if log.get("inherited") != expected or any(a.get("role") != "train" for a in ancestors):
        failures.append(PremiseFailure("bad_access_log", side,
                                      "03§1.1：展开的继承挂载与登记目录中的父训练链不一致"))

    # 1. 02§1：判定和登记只认发布权重经启动器运行 `predict` 得到的推理结果。
    if log.get("role") != "predict":
        failures.append(
            PremiseFailure(
                "bad_access_log",
                side,
                f"02§1：判定和登记只认经启动器运行 predict 的产物，{run_dir} 的角色是 {log.get('role')!r}",
            )
        )

    # 2. 03§5.1#2：只允许复用经完整性校验的成功产物。
    if log.get("exit_code") != 0:
        failures.append(
            PremiseFailure(
                "bad_access_log",
                side,
                f"03§5.1：推理运行 {log.get('run_id')} 未成功结束（exit_code={log.get('exit_code')}）",
            )
        )
    for anc in ancestors:
        if anc.get("exit_code") != 0:
            failures.append(
                PremiseFailure(
                    "bad_access_log",
                    side,
                    f"03§5.1：继承链上的运行 {anc.get('run_id')} 未成功结束（exit_code={anc.get('exit_code')}）",
                )
            )

    # 3. 02§6 前提 2：产生预测的那次推理不许挂载任何监督标签。
    mounts = list(log.get("mounts") or [])
    if log.get("role") == "predict":
        for m in mounts:
            if str(m.get("reads", "")).startswith("labels:"):
                failures.append(
                    PremiseFailure(
                        "label_in_inference",
                        side,
                        f"02§6 前提 2：产生预测的那次推理挂载了监督标签 {m.get('reads')}"
                        f"（面板 {m.get('panel')}，运行 {log.get('run_id')}）",
                    )
                )

    # 4. 任务与评测锚点绑定（02§1、02§2.2、03§1.1）：防止拿更早锚点或其他任务的预测混充本次评测。
    log_task = log.get("task")
    if task is not None:
        if log_task != task:
            failures.append(
                PremiseFailure(
                    "bad_access_log",
                    side,
                    f"02§1：推理任务 {log_task!r} 与本次评测任务 {task!r} 不一致（运行 {log.get('run_id')}）",
                )
            )
    elif log_task not in anchor.tasks:
        failures.append(
            PremiseFailure(
                "bad_access_log",
                side,
                f"02§1：推理任务 {log_task!r} 不在评测锚点 {anchor.panel_id} 的任务列表内",
            )
        )

    if log.get("role") == "predict":
        feat_mounts = [m for m in mounts if m.get("reads") == "features"]
        if (len(feat_mounts) != 1 or feat_mounts[0].get("panel") != anchor.panel_id
                or feat_mounts[0].get("dataset") != anchor.dataset
                or feat_mounts[0].get("cutoff") != anchor.feature_end):
            failures.append(
                PremiseFailure(
                    "bad_access_log",
                    side,
                    f"02§1、03§1.1：推理挂载的特征面板与评测锚点 {anchor.panel_id} 不一致（实际 {[m.get('panel') for m in feat_mounts]}）",
                )
            )
        target_task = task if task is not None else log_task
        if isinstance(target_task, str):
            eval_mounts = [m for m in mounts if m.get("reads") == f"eval_users:{target_task}"]
            if (len(mounts) != 2 or len(eval_mounts) != 1 or len(feat_mounts) != 1
                    or eval_mounts[0].get("panel") != anchor.panel_id
                    or eval_mounts[0].get("dataset") != anchor.dataset
                    or eval_mounts[0].get("cutoff") != anchor.feature_end
                    or not feat_mounts[0].get("view_sha256")
                    or eval_mounts[0].get("view_sha256") != feat_mounts[0]["view_sha256"]):
                failures.append(
                    PremiseFailure(
                        "bad_access_log",
                        side,
                        f"02§2.2、03§1.1：推理须且仅须挂载 {anchor.panel_id} 同一视图的特征和 eval_users:{target_task}",
                    )
                )

    # 5. 父训练产物与种子绑定（02§1、02§6.1#1、07§2.2）
    parent_run_id: str | None = None
    parent_seed: int | None = None
    direct_parents = list(log.get("parents") or [])
    if log.get("role") == "predict":
        if len(direct_parents) != 1:
            failures.append(
                PremiseFailure(
                    "bad_access_log",
                    side,
                    f"02§1：推理记录必须绑定到唯一父训练产物，实际父记录数 {len(direct_parents)}",
                )
            )
        else:
            pid = direct_parents[0].get("run_id")
            pcopy = registry / RUNS_DIR / f"{pid}.json"
            plog = json.loads(pcopy.read_text(encoding="utf-8")) if pcopy.is_file() else None
            if not isinstance(plog, dict) or plog.get("role") != "train":
                failures.append(
                    PremiseFailure(
                        "bad_access_log",
                        side,
                        f"02§1：推理的父记录 {pid} 不是训练产物",
                    )
                )
            else:
                parent_run_id = str(plog.get("run_id"))
                if plog.get("task") != log_task:
                    failures.append(PremiseFailure("bad_access_log", side,
                                                   "02§1：推理任务与直属父训练记录不一致"))
                raw_seed = plog.get("seed")
                if isinstance(raw_seed, int) and not isinstance(raw_seed, bool):
                    parent_seed = raw_seed
                if parent_seed is None or (expected_seed is not None and parent_seed != expected_seed):
                    failures.append(
                        PremiseFailure(
                            "bad_access_log",
                            side,
                            f"02§6.1、07§2.2：目录标注的种子 {expected_seed} 与父训练记录种子 {parent_seed} 不符"
                            f"（运行 {log.get('run_id')}）",
                        )
                    )

    # 6. 正式模式核对完整性状态与环境锁一致（00§5.1、03§2、contracts/README.md 启用条件）
    if require_verified_integrity:
        for one in [log, *ancestors]:
            if one.get("integrity") != "verified":
                failures.append(
                    PremiseFailure(
                        "bad_access_log",
                        side,
                        f"00§5.1：正式判定拒绝开发态产物——运行 {one.get('run_id')} 的核对状态为 {one.get('integrity')!r}",
                    )
                )
            one_env = one.get("env_id")
            if not one_env or (expected_env_id is not None and one_env != expected_env_id):
                failures.append(
                    PremiseFailure(
                        "bad_access_log",
                        side,
                        f"03§2：运行 {one.get('run_id')} 的环境锁 env_id={one_env!r} 与当前环境 {expected_env_id!r} 不符",
                    )
                )

    # 7. 截止期与自报对照（01§9、03§1、02§6 前提 2）
    failures += check_cutoffs(_mount_uses(log, anchor, source_cutoffs=source_cutoffs), anchor, side=side, view=view)
    failures += _self_report_failures(log, registry, side)
    summary = {
        "dir": str(run_dir),
        "status": "failed" if failures else "verified",
        "run_id": log.get("run_id"),
        "role": log.get("role"),
        "task": log.get("task"),
        "seed": log.get("seed"),
        "parent_run_id": parent_run_id,
        "parent_seed": parent_seed,
        "question_id": log.get("question_id"),
        "integrity": log.get("integrity"),
        "parents": [p.get("run_id") for p in direct_parents],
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
    task: str | None = None,
    require_verified_integrity: bool = False,
    expected_env_id: str | None = None,
    source_cutoffs: Mapping[str, int] | None = None,
) -> AccessReport:
    """核对一个配置全部种子的读取记录（02§6 前提 2）。

    `strict` 为真（`--formal`，或 00§5.1 的两份哈希清单已齐全）时，缺密钥、缺记录一律
    拒绝判定；为假时只记 note，结论降为参考（但已存在的记录仍须核对，防止缺文件掩盖篡改）。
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

    present = [
        (i, d) for i, d in enumerate(dirs) if (d / ACCESS_LOG).is_file() and not (d / ACCESS_LOG).is_symlink()
    ]
    missing = [d for d in dirs if not ((d / ACCESS_LOG).is_file() and not (d / ACCESS_LOG).is_symlink())]

    failures: list[PremiseFailure] = []
    seen_pred_ids: set[str] = set()
    seen_parent_ids: set[str] = set()
    seen_parent_seeds: set[int] = set()
    has_seed_list = len(run.seeds) == len(dirs)
    if not has_seed_list or any(type(s) is not int for s in run.seeds):
        failures.append(PremiseFailure("bad_access_log", side, "02§6.1：每个产物目录都须绑定整数种子"))

    for i, d in present:
        f, summary = check_run(
            d,
            anchor,
            side=side,
            view=view,
            key=key,
            registry=registry,
            task=task,
            expected_seed=run.seeds[i] if has_seed_list else None,
            require_verified_integrity=require_verified_integrity,
            expected_env_id=expected_env_id,
            source_cutoffs=source_cutoffs,
        )
        failures += f
        report.runs.append(summary)
        pred_id = summary.get("run_id")
        if isinstance(pred_id, str):
            if pred_id in seen_pred_ids:
                failures.append(
                    PremiseFailure(
                        "bad_access_log",
                        side,
                        f"02§6.1：多个种子目录复用了同一份推理运行 {pred_id}",
                    )
                )
            seen_pred_ids.add(pred_id)
        pid = summary.get("parent_run_id")
        if isinstance(pid, str):
            if pid in seen_parent_ids:
                failures.append(
                    PremiseFailure(
                        "bad_access_log",
                        side,
                        f"02§6.1：多个种子目录复用了同一个父训练模型 {pid}，不得用单模型冒充多种子",
                    )
                )
            seen_parent_ids.add(pid)
        pseed = summary.get("parent_seed")
        if isinstance(pseed, int):
            if pseed in seen_parent_seeds:
                failures.append(
                    PremiseFailure(
                        "bad_access_log",
                        side,
                        f"02§6.1：多个种子目录对应了相同的父训练种子 {pseed}",
                    )
                )
            seen_parent_seeds.add(pseed)

    if missing:
        detail = (
            f"02§6 前提 2：{side} 的 {len(missing)} 个种子目录里没有 {ACCESS_LOG}，"
            f"不是经启动器产生的产物（第一个是 {missing[0]}）"
        )
        if strict:
            failures.append(PremiseFailure("no_access_log", side, detail))
        elif not failures:
            report.status = "absent"
            report.notes.append(detail + "；开发阶段只记录，结论不可登记")
            return report

    if failures:
        report.status = "failed"
        report.failures = tuple(failures)
    return report
