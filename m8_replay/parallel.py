"""M8 固定配方的独立昇腾训练。每个逻辑卡位串行取任务，调度端不读取预测或评测标签。

资源由调用方分配。只有配方与种子做笛卡尔积，多卡不会改变单次训练的批量或梯度。
冻结计划和每次调用分别落盘。重入时核对已完成的回执，只允许补发从未启动的任务。
"""

import argparse
import math
import re
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from model.config import CONFIG_FILE, TRAIN_REPORT_FILE, load_recipe
from panel_io.meta import PanelMeta
from panel_io.views import verify_view
from m8_replay.budget import Budget
from m8_replay.run import TRAIN_FILES, atomic, digest, exclusive, file_hash, freeze, read
from tools.env_policy import BUSINESS_PACKAGES, ENTRY_MODULES
from panel_io import integrity

FILES = (*TRAIN_FILES, "train.log")
SOURCE_ROOT = Path(__file__).resolve().parents[1]


def source_manifest():
    """07§3：仅记录入口及业务源码。路径相对安装根目录，换工作目录不影响计划。"""
    files = [SOURCE_ROOT / name for name in (*ENTRY_MODULES, "tools/env_policy.py")]
    for name in BUSINESS_PACKAGES:
        package = SOURCE_ROOT / name
        if package.is_symlink() or not (package / "__init__.py").is_file():
            raise ValueError(f"07§3：找不到可核对的业务代码包 {name}")
        for path in package.rglob("*"):
            if path.is_symlink() and (path.is_dir() or path.suffix == ".py"):
                raise ValueError("07§3：源码目录或 Python 文件不能使用符号链接")
            if path.suffix == ".py":
                files.append(path)
    if any(f.is_symlink() or not f.is_file() for f in files):
        raise ValueError("07§3：源码缺失或指向符号链接")
    return {f.relative_to(SOURCE_ROOT).as_posix(): file_hash(f) for f in sorted(files)}


def _check_code(plan):
    if plan.get("source") != source_manifest():
        raise ValueError("03 §3、07§3：运行源码与冻结计划不一致")


def _usage(metas, tasks):
    """独立核对每窗的任务可用期。迟到的辅助任务不能借用较晚锚点的权限。"""
    rows = []
    for meta in metas:
        end = meta.tasks[tasks[0]].available_at
        for name in tasks:
            if name in meta.tasks and meta.tasks[name].available_at <= end:
                rows.append(
                    {
                        "panel": meta.panel_id,
                        "dataset": meta.dataset,
                        "use": "finetune",
                        "reads": "labels:" + name,
                        "cutoff": meta.tasks[name].available_at,
                        "split": "train",
                    }
                )
        rows.append(
            {
                "panel": meta.panel_id,
                "dataset": meta.dataset,
                "use": "norm_stats",
                "reads": "features",
                "cutoff": meta.feature_end,
            }
        )
    return rows


def plan_for(args):
    """只允许显式的、隔离的周训练视图。卡位可换，冻结的训练内容不可换。"""
    for values in (args.seeds, args.slots):
        if not values or min(values) < 0 or len(values) != len(set(values)):
            raise ValueError("03 §3：种子与逻辑卡号须各自唯一、非负且非空")
    if args.host_slots is not None and (
        len(args.host_slots) != len(args.slots)
        or any(type(k) is not int or k < 0 for k in args.host_slots)
        or len(set(args.host_slots)) != len(args.host_slots)
    ):
        raise ValueError("03 §3：声明的宿主卡号必须与逻辑卡位一一对应")
    if (args.budget_plan is None) != (args.batch_id is None):
        raise ValueError("03 §4.2：轮次预算计划和批次名须一同指定")
    if max(args.seeds) >= 2**64:
        raise ValueError("03 §3：种子不能超出 64 位无符号整数范围")
    if not 0 < args.timeout <= 7200 or not args.version.strip():
        raise ValueError("03 §4.1：请登记代码版本和不超过两小时的单次训练时限")
    if args.max_new is not None and args.max_new < 1:
        raise ValueError("03 §4.2：本轮新增调用的上限必须为正数")
    inputs = [p.resolve() for p in args.panel]
    out = args.out.resolve()
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in inputs):
        raise ValueError("03 §1：输出目录与输入面板必须分开")
    if args.budget_plan is not None and args.budget_plan.resolve().is_relative_to(out):
        raise ValueError("03 §1：预算计划须在轮次输出目录外")
    metas = [PanelMeta.load(p) for p in inputs]
    ends = [m.feature_end for m in metas]
    if (
        not 1 <= len(metas) <= 6
        or ends != sorted(set(ends))
        or len({m.dataset for m in metas}) != 1
        or len({m.panel_id for m in metas}) != len(metas)
    ):
        raise ValueError("01 §2、§3：需要同域、按时间递增且不重复的训练锚点")
    views = {}
    for path, m in zip(inputs, metas, strict=True):
        if (
            m.period_unit != "week"
            or args.task not in m.tasks
            or not verify_view(path, m.panel_id, "train")
        ):
            raise ValueError("01 §8：需要含指定任务和有效回执的周训练视图")
        views[m.panel_id] = file_hash(path / "receipt.json")

    if len(metas) > 1:
        # 与单独启动 train 共用时间、列和拟合信息检查。此处不创建设备和读取器。
        from train import _check_anchors

        _check_anchors(metas, args.task, True)
    recipes = {}
    for spec in args.recipe:
        name, sep, filename = spec.partition("=")
        if (
            not sep
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name)
            or name.casefold() in {k.casefold() for k in recipes}
        ):
            raise ValueError("03 §1：配方须写成唯一的短名=文件路径")
        path = Path(filename)
        if path.resolve().is_relative_to(out):
            raise ValueError("03 §1：输入配方不能放在输出目录中")
        cfg = load_recipe(path, tasks=(args.task,))
        if cfg.train.joint != (len(metas) > 1) or cfg.train.pretrain_epochs:
            raise ValueError("03 §1：单窗或联合配方须匹配锚点数，且不能含预训练")
        usage = _usage(metas, cfg.model.tasks)
        if {"labels:" + t for t in cfg.model.tasks} - {row["reads"] for row in usage}:
            raise ValueError("01 §9：有辅助任务在所有锚点都缺失或未到可用期")
        if any(cfg.sha256 == other["config"]["sha256"] for other in recipes.values()):
            raise ValueError("07§3：同一配方内容不能重复登记为不同短名")
        config = cfg.to_json()
        # 没有显式名字时，load_recipe 按文件名命名。子进程读的是冻结副本，原 JSON 与摘要均保留。
        if "name" not in cfg.raw:
            config["name"] = Path(FILES[0]).stem
        recipes[name] = {"raw": cfg.raw, "config": config, "usage": usage}

    # 按种子交错不同配方。快任务结束后能马上领取下一项，无需等同批最慢的卡。
    jobs = [[arm, seed] for seed in args.seeds for arm in recipes]
    return {
        "version": args.version,
        "runner": file_hash(Path(__file__)),
        "source": source_manifest(),
        "task": args.task,
        "views": views,
        "panels": list(views),
        "recipes": recipes,
        "jobs": jobs,
        "timeout": args.timeout,
    }


def check_result(folder, plan, arm, seed):
    _check_code(plan)
    spec = plan["recipes"][arm]
    cfg = spec["config"]
    if any(
        (folder / name).is_symlink() or not (folder / name).is_file() or not (folder / name).stat().st_size
        for name in FILES
    ):
        raise ValueError("03 §1：训练产物缺失、为空或是符号链接")
    report = read(folder / TRAIN_REPORT_FILE)
    config = read(folder / CONFIG_FILE)
    ledger = report["ledger"]
    if (
        report["device"] != "npu:0"
        or report["devices"] != 1
        or report["task"] != plan["task"]
        or report["seed"] != seed
        or report["panels"] != plan["panels"]
        or config["panel"] != plan["panels"][-1]
        or config["model"] != cfg["model"]
        or config["task"] != plan["task"]
        or config["meta_fingerprint"] != report["model"]["meta_fingerprint"]
        or report["recipe"] != cfg
        or report["recipe_sha256"] != cfg["sha256"]
        or len(report["epochs"]) != cfg["train"]["epochs"]
        or report["early_stopping"]["enabled"]
        or "unsafe_read" in report
        or ledger["unsafe_read"]
        or "init" in report
        or report.get("pretrain_panels")
        or read(folder / "recipe.json") != spec["raw"]
    ):
        raise ValueError("03 §1、§3：训练设备、配方、种子、轮数或读取权限不符")
    expected = spec["usage"]
    # 最后一次读取是最晚锚点训练侧的留出用户。data_usage 去重，底层读账本保留它。
    last = next(
        row
        for row in expected
        if row["panel"] == plan["panels"][-1] and row["reads"] == "labels:" + plan["task"]
    )
    keys = ("panel", "use", "reads", "split")
    if (
        report["data_usage"] != expected
        or ledger["registered_panels"] != sorted(plan["panels"])
        or [[r.get(k) for k in keys] for r in ledger["reads"]]
        != [[r.get(k) for k in keys] for r in [*expected, last]]
    ):
        raise ValueError("01 §8、§9：训练标签、截止期或实际读取与计划不符")
    return {name: file_hash(folder / name) for name in FILES}


def assignment(event):
    """保留调度方声明的卡号。单卡子进程中的 npu:0 无法反推容器外卡号。"""
    return {k: event[k] for k in ("id", "arm", "seed", "slot", "host_slot")}


def _check_assignment(folder, event):
    file = folder / "assignment.json"
    if file.is_symlink():
        raise ValueError("03 §1：设备分配记录不能指向符号链接")
    if "host_slot" not in event:
        if file.exists() or "assignment_sha256" in event:
            raise ValueError("03 §3：设备分配记录与调用不一致")
        return
    if (
        type(event["host_slot"]) is not int or event["host_slot"] < 0
        or not file.is_file() or event.get("assignment_sha256") != file_hash(file)
        or read(file) != assignment(event)
    ):
        raise ValueError("03 §3：设备分配记录与调用不一致")


def _failure_files(folder):
    """只允许续发未启动的项。封存完整的失败现场，不删除或覆盖失败目录。"""
    files = {}
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("07§3：失败目录缺失或指向符号链接")
    for p in folder.rglob("*"):
        if p.is_symlink() or not (p.is_dir() or p.is_file()):
            raise ValueError("03 §1：失败目录中存在无法核对的文件")
        if p.is_file():
            files[p.relative_to(folder).as_posix()] = file_hash(p)
    return files


def _retained(folder, event, plan, arm):
    if (
        event.get("failure") != "process" or event.get("launched") is not True
        or not event.get("error") or event.get("evidence") != _failure_files(folder)
        or event.get("files") != {"train.log": event["evidence"].get("train.log")}
        or not event["files"]["train.log"]
        or read(folder / "recipe.json") != plan["recipes"][arm]["raw"]
    ):
        raise RuntimeError("07§3：失败证据不全或发生变化，不得继续发放")


def pending_jobs(out, plan, events, *, continue_pending=False):
    """先复核全部旧记录，再创建新任务。异常、残留目录或重复记录不会被覆盖。"""
    _check_code(plan)
    pending = deque()
    if not isinstance(events, list) or plan["jobs"][: len(events)] != [
        [event["arm"], event["seed"]] for event in events
    ]:
        raise ValueError("07§3：运行记录含未知、重复或乱序的作业")
    for i, (arm, seed) in enumerate(plan["jobs"]):
        folder = out / arm / f"seed_{seed}"
        if folder.parent.is_symlink() or folder.is_symlink():
            raise ValueError("03 §1：输出位置不能指向符号链接")
        if i < len(events):
            event = events[i]
            if (
                event["state"] not in (("done", "failed") if continue_pending else ("done",))
                or type(event["slot"]) is not int
                or event["slot"] < 0
                or not math.isfinite(event["started"])
                or event["started"] <= 0
                or event["id"] != digest([plan, arm, seed])
                or not math.isfinite(event["seconds"])
                or event["seconds"] <= 0
                or event["card_hours"] != event["seconds"] / 3600
                or (event["state"] == "done" and (
                    event.get("launched", True) is not True or event["files"] != check_result(folder, plan, arm, seed)
                ))
            ):
                raise RuntimeError("03 §4.2、07§3：已有调用未完成或产物变化，请核对原记录")
            _check_assignment(folder, event)
            if event["state"] == "failed":
                _retained(folder, event, plan, arm)
        elif folder.exists():
            raise RuntimeError("07§3：发现没有运行记录的作业目录")
        else:
            pending.append((arm, seed))
    return pending


def _check_inputs(args, plan):
    _check_code(plan)
    # 训练端会核对文件和回执。还要防止排队期间整份视图被另一份合法视图替换。
    for path, key in zip(args.panel, plan["panels"], strict=True):
        if file_hash(path / "receipt.json") != plan["views"][key]:
            raise ValueError("01 §8、07§3：排队期间训练视图的回执发生变化")


def launch(args, folder, slot, seed):
    # 在新解释器加载 torch 前限定可见卡，不修改父进程或其他训练的环境。
    cmd = [
        "env",
        f"ASCEND_RT_VISIBLE_DEVICES={slot}",
        sys.executable,
        "-u",
        "-m",
        "train",
        "--require-npu",
        "--task",
        args.task,
        "--seed",
        str(seed),
        "--recipe",
        str((folder / "recipe.json").resolve()),
        "--out",
        str(folder.resolve()),
    ]
    for panel in args.panel:
        cmd.extend(["--panel", str(panel.resolve())])
    with (folder / "train.log").open("x") as log:
        # 从核验过的安装根启动，避免调用目录中另一个同名 train.py 覆盖入口。
        subprocess.run(
            cmd, cwd=SOURCE_ROOT, stdout=log, stderr=subprocess.STDOUT,
            check=True, timeout=args.timeout,
        )


def run(args):
    plan = plan_for(args)
    budget = None
    if args.budget_plan is not None:
        budget = Budget(args.out, read(args.budget_plan), args.batch_id)
        budget.prepare(plan)
        # 轮次根是 --out。计划、训练产物和试验记录归属于根下面的单个批次。
        args = argparse.Namespace(**{**vars(args), "out": budget.folder})
    elif (args.out / "round.json").exists() or (args.out / ".round.lock").exists():
        raise ValueError("03 §4.2：轮次目录必须使用原预算计划和批次名")
    if (args.out / ".lock").is_symlink():
        raise ValueError("03 §1：锁不能是符号链接")
    with exclusive(args.out):
        if any(
            (args.out / name).is_symlink()
            for name in ("plan.json", "plan.tmp", "trials.json", "trials.tmp")
        ):
            raise ValueError("03 §1：计划与执行记录不能是符号链接")
        freeze(args.out, plan)
        log = args.out / "trials.json"
        events = read(log) if log.exists() else []
        pending = pending_jobs(args.out, plan, events, continue_pending=args.continue_pending)
        mapping = {} if args.host_slots is None else dict(zip(args.slots, args.host_slots, strict=True))

        def save(*, claim=False):
            if budget is None:
                atomic(log, events)
            else:
                budget.write(plan, events, claim=claim)

        if args.max_new is not None:
            pending = deque(list(pending)[: args.max_new])
        lock = threading.Lock()
        stop = threading.Event()

        @contextmanager
        def guarded():
            # 建目录和写回执也可能失败，需要在释放锁、允许其他卡领任务之前暂停发放。
            with lock:
                try:
                    yield
                except BaseException:
                    stop.set()
                    raise

        def worker(slot):
            while True:
                with guarded():
                    if stop.is_set() or not pending:
                        return
                    arm, seed = pending.popleft()
                    folder = args.out / arm / f"seed_{seed}"
                    event = {
                        "arm": arm,
                        "seed": seed,
                        "slot": slot,
                        "state": "running",
                        "launched": False,
                        "id": digest([plan, arm, seed]),
                        "started": time.time(),
                    }
                    # 先记账再动输出。即使建目录或写配方失败，也能按原任务追溯。
                    if mapping:
                        event["host_slot"] = mapping[slot]
                    events.append(event)
                    try:
                        save(claim=True)
                    except BaseException:
                        # 预留失败不能让仍在运行的线程把这条未获准的调用一同结算。
                        events.pop()
                        raise
                    try:
                        folder.mkdir(parents=True, exist_ok=False)
                        atomic(folder / "recipe.json", plan["recipes"][arm]["raw"])
                        if mapping:
                            path = folder / "assignment.json"
                            atomic(path, assignment(event))
                            event["assignment_sha256"] = file_hash(path)
                    except BaseException as exc:
                        event.update(state="failed", error=str(exc), seconds=0.0, card_hours=0.0)
                        save()
                        raise
                print("启动", arm, seed, "逻辑卡", slot, flush=True)
                start = None
                try:
                    _check_inputs(args, plan)
                    with guarded():
                        event["launched"] = True
                        try:
                            save()
                        except BaseException:
                            event["launched"] = False
                            raise
                    start = time.monotonic()
                    launch(args, folder, slot, seed)
                    _check_inputs(args, plan)
                    _check_assignment(folder, event)
                    result = {"state": "done", "files": check_result(folder, plan, arm, seed)}
                except BaseException as exc:
                    # 07§2：单个子进程异常只退出该卡。计划、输入或回执异常会阻止整个队列继续发放。
                    process = isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired))
                    if not process:
                        stop.set()
                    result = {"state": "failed", "error": str(exc), "failure": "process" if process else "audit"}
                    path = folder / "train.log"
                    if path.is_file() and not path.is_symlink():
                        result["files"] = {"train.log": file_hash(path)}
                    if process:
                        result["evidence"] = _failure_files(folder)
                    raise
                finally:
                    seconds = time.monotonic() - start if start is not None else 0.0
                    with guarded():
                        event.update(**result, seconds=seconds, card_hours=seconds / 3600)
                        save()
                    print(arm, seed, event["state"], round(seconds, 2), flush=True)

        if pending:
            slots = args.slots[: len(pending)]
            with ThreadPoolExecutor(max_workers=len(slots)) as pool:
                workers = [pool.submit(worker, slot) for slot in slots]
                for future in workers:
                    future.result()
        return events


def parser():
    p = argparse.ArgumentParser(description="运行明确指定的单卡训练配方和种子，不自动选模")
    p.add_argument("--panel", type=Path, action="append", required=True, help="按时间顺序重复指定训练视图")
    p.add_argument("--task", required=True)
    p.add_argument("--recipe", action="append", required=True, help="短名=配方文件，可重复")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--slots", nargs="+", type=int, required=True, help="已分配给本次训练的逻辑卡号")
    p.add_argument("--host-slots", nargs="+", type=int, help="调度方声明的宿主卡号，按 --slots 的顺序填写")
    p.add_argument("--budget-plan", type=Path, help="共用同一输出根的人工轮次与候选父链 JSON")
    p.add_argument("--batch-id", help="轮次内批次短名，同一批次续跑沿用原名")
    p.add_argument("--continue-pending", action="store_true", help="复核并保留失败项，仅领取从未发放的项")
    p.add_argument("--max-new", type=int, help="本次最多新启动几项，省略时运行所有待发项")
    p.add_argument("--version", required=True, help="代码和运行环境的固定版本标识")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=7200, help="单次周训练的秒数上限")
    return p


if __name__ == "__main__":
    integrity.require("m8_replay.parallel")  # 00§5.1：RSI 驱动每次启动核对两份哈希清单
    results = run(parser().parse_args())
    failures = sum(e["state"] == "failed" for e in results)
    print("已复核", len(results), "次训练，卡时", round(sum(e["card_hours"] for e in results), 5))
    if failures:
        raise SystemExit(f"07§3：保留 {failures} 项失败记录，批次不完整，不得用于完整评估")
