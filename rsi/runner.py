"""03§1.1、§4.2：宿主按卡槽执行，所有计入实验的训练和推理只走受保护启动器。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import signal
import subprocess
import time

from rsi import artifact_check as audit
from rsi.guard import argv, plain
from rsi.plan import verify
from rsi.schema import Blocked, digest, file_hash, read, require


def invoke(cmd, root, log_path, timeout):
    """只终止本次创建的进程组。超时后无签名回执的尝试要留给人工对账。"""
    log_path = plain(log_path)
    log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with log_path.open("xb") as log:
        proc = subprocess.Popen(cmd, cwd=root, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            return proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return proc.wait(), True


def signing(work: Path) -> list:
    # 此入口只在独立合成目录中工作。绝不接收实验卡提供的密钥、登记路径或任意命令参数。
    root = plain(work / "inputs")
    return ["--key", plain(root / "development.key"), "--registry", plain(root / "registry")]


def location(runtime, plan, arm, seed, anchor=None) -> Path:
    base = runtime.work / "runs" / plan["card_id"]
    kind = Path("train") if anchor is None else Path("eval") / anchor
    return plain(base / kind / arm / f"seed_{seed}")


def _launch(runtime, policy, plan, slot, role, folder, params, log_path):
    extra = ["--quiet"]
    if policy["backend"] == "npu":
        extra.append("--require-npu")
    cmd = argv("launcher", role, *signing(runtime.work), "--question-id", plan["question_id"],
               "--task", policy["task"], "--out", folder, *params, "--", *extra, slot=slot)
    code, timeout = invoke(cmd, runtime.code, log_path, policy["limits"]["timeout_seconds"])
    if code != 0:
        with log_path.open("rb") as fp:
            fp.seek(max(log_path.stat().st_size - 16384, 0))
            text = fp.read().decode(errors="replace")
        raise Blocked(f"03§1.1：启动器退出 {code}", audit.classify(text, timeout=timeout))


def _same_trial(report: dict, previous: dict, tolerance) -> None:
    require(report["order_fingerprint"] == previous["order_fingerprint"]
            and len(report["epochs"]) == len(previous["epochs"]), "03§3：读取顺序或轮数漂移", "REPRO_DRIFT")
    for a, b in zip(report["epochs"], previous["epochs"]):
        for key in ("val_auc", "val_ap", "val_loss"):
            x, y = a[key], b[key]
            require(x is not None and y is not None and abs(x - y) <= tolerance,
                    "03§3：同种子复跑超过容差或验证指标缺失", "REPRO_DRIFT")


def _check_repeat(runtime, policy, plan, seed, report, rows) -> None:
    # 复用上一问题作复现核对，不复用未经新问题签名的预测。
    for row in reversed(rows):
        if (row["event"] == "plan" and row["card_id"] in plan["parents"]
                and row["control_sha256"] == plan["control_sha256"]
                and row["train"] == plan["train"] and row["manifest"]["source"] == runtime.identity()):
            old = location(runtime, row, "reference", seed)
            _, previous = audit.training(old, policy, row, row["manifest"]["reference"], seed)
            _same_trial(report, previous, policy["gates"]["repro_tolerance"])
            return


def _trial(runtime, journal, plan, job, slot):
    policy = journal.policy
    seed, arm = job["seed"], job["arm"]
    identity = {"card_id": plan["card_id"], "trial_id": job["trial_id"], "arm": arm, "seed": seed}
    folder = location(runtime, plan, arm, seed)
    logs = runtime.ledger / "full_logs" / job["trial_id"]
    recipe = plan["manifest"][arm]
    path = runtime.work / "recipes/auto" / f"{digest(recipe)}.json"
    views = runtime.work / "inputs/views"
    attempted = False
    outcome = {"code": "INFRA_ERROR", "launched": False, "card_hours": 0.0, "uncertain": False}
    started = time.monotonic()
    try:
        verify(runtime, policy, plan)
        with journal.locked() as rows:
            journal.ready(rows)
            journal.check_expiry()
            journal._append(rows, "started", **identity, slot=slot)
        require(not folder.exists(), "03§5.1：运行目录已存在", "PREMISE_FAILED")
        args = ["--seed", seed, "--devices", 1, "--recipe", path]
        for view in plan["train"]:
            args.extend(["--panel", views / view["panel"].split("/")[1]])
        attempted = True
        _launch(runtime, policy, plan, slot, "train", folder, args, logs / "train.log")
        record, report = audit.training(folder, policy, plan, recipe, seed)
        audit.premise(record["recipe_sha256"] == file_hash(path)
                      and record["integrity"] == runtime.integrity["status"], "配方原字节或环境核对状态不同")
        if arm == "reference":
            _check_repeat(runtime, policy, plan, seed, report, journal.snapshot())
        predictions = {}
        for view in plan["evaluation"]:
            anchor = view["panel"].split("/")[1]
            pred = location(runtime, plan, arm, seed, anchor)
            _launch(runtime, policy, plan, slot, "predict", pred,
                    ["--model", folder, "--panel", views / anchor], logs / f"{anchor}.log")
            result = audit.prediction(pred, policy, plan, folder, record, view)
            predictions[anchor] = {"run_id": result["run_id"], "record_sha256": digest(result)}
        outcome.update(code="DONE", predictions=predictions, order_fingerprint=report["order_fingerprint"],
                       recipe_sha256=report["recipe_sha256"], peak_bytes=report["memory"]["peak_bytes"],
                       n_params=report["model"]["n_params"])
    except Blocked as exc:
        outcome["code"] = exc.code
    except (ValueError, KeyError, TypeError, IndexError):
        outcome["code"] = "PREMISE_FAILED"
    except (OSError, subprocess.SubprocessError):
        outcome["code"] = "INFRA_ERROR"
    finally:
        # 训练失败也要回收启动器记录。启动器未能落盘时保留不确定状态，不把未知成本记成零。
        try:
            if attempted and (folder / "access_log.json").exists():
                log = read(folder / "access_log.json")
                copy = read(plain(runtime.work / "inputs/registry/runs" / (log["run_id"] + ".json")))
                audit.premise(log == copy and log["role"] == "train" and log["question_id"] == plan["question_id"]
                              and log["seed"] == seed, "启动器副本与本次训练不符")
                outcome.update(launched=True, run_id=log["run_id"], exit_code=log["exit_code"],
                               access_sha256=digest(log), wall_seconds=log["wall_seconds"],
                               card_hours=log["card_hours"] if policy["backend"] == "npu" else 0.0)
            elif attempted:
                # 无回执就不能断言“根本没启动”。将疑似成本留作待核，阻止自动重试。
                outcome.update(uncertain=True, launched=folder.exists() or outcome["code"] == "TIMEOUT",
                               card_hours=job["max_hours"] if folder.exists() or outcome["code"] == "TIMEOUT" else 0)
        except (ValueError, OSError, KeyError, TypeError):
            outcome.update(code="PREMISE_FAILED", uncertain=True, launched=True, card_hours=job["max_hours"])
        if outcome["code"] == "DONE" and (outcome["uncertain"] or not outcome["launched"]):
            outcome["code"] = "PREMISE_FAILED"
        outcome["elapsed_seconds"] = round(time.monotonic() - started, 3)
        journal.log("settled", **identity, **outcome)
    return outcome["code"]


def execute(runtime, journal, plan, *, approval: str) -> list[str]:
    require(approval == plan["plan_sha256"], "00§4：监督模式需确认完整计划摘要", "POLICY_BLOCKED")
    verify(runtime, journal.policy, plan)
    jobs = [(a, s) for a in ("reference", "candidate") for s in journal.policy["seeds"]]
    reservation = journal.reserve(plan, jobs)
    limit = journal.policy["limits"]["max_parallel"]
    slots = journal.policy["slots"][:limit] or [None] * limit

    def worker(index):
        return [_trial(runtime, journal, plan, trial, slots[index])
                for trial in reservation["trials"][index::len(slots)]]

    # 每槽串行领取预先划分的工作，不按设备速度改变顺序、种子或训练参数。
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        return [code for block in pool.map(worker, range(len(slots))) for code in block]
