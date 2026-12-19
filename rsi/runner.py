"""03§1.1、§4.2：宿主按卡槽执行，所有计入实验的训练和推理只走受保护启动器。"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import math
from pathlib import Path
import os
import signal
import subprocess
import time

from rsi import artifact_check as audit
from rsi.guard import argv, plain
from rsi.plan import verify
from rsi.schema import Blocked, digest, file_hash, identifier, read, require


def invoke(cmd, root, log_path, timeout):
    """只终止本次创建的进程组。超时后无签名回执的尝试照计失败、保留原件，由独立执行与评测服务核账（00§4@1.3）。"""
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


def _check_repeat(runtime, policy, plan, seed, report, rows, *, arm="reference") -> None:
    # 复用上一问题作复现核对，不复用未经新问题签名的预测。
    key = "control_sha256" if arm == "reference" else "recipe_sha256"
    for row in reversed(rows):
        if (row["event"] == "plan" and row["card_id"] in plan["parents"]
                and row[key] == plan[key]
                and row["train"] == plan["train"] and row["manifest"]["source"] == runtime.identity()):
            old = location(runtime, row, arm, seed)
            _, previous = audit.training(old, policy, row, row["manifest"][arm], seed)
            _same_trial(report, previous, policy["gates"]["repro_tolerance"])
            return
    if arm == "candidate" and plan["parents"]:
        require(False, "03§3：PWM 配对复跑未能定位同一配置的父候选", "REPRO_DRIFT")


def _settle_usage(runtime, policy, plan, job, attempts, outcome):
    """只凭启动器双份回执结算。已启动后断联时保留整笔预留并阻断后续任务。"""
    if not attempts:
        return
    charges = []
    try:
        expected = ["train", *plan["question"]["judge_anchors"]]
        audit.premise([name for name, _ in attempts] == expected[:len(attempts)], "计费任务次序不同")
        for stage, folder in attempts:
            path = plain(folder / "access_log.json")
            if not path.exists():
                # 启动后拿不到回执不能推断免费，更不能覆盖原始故障类别。
                started = bool(charges) or folder.exists() or outcome["code"] == "TIMEOUT"
                outcome.update(uncertain=True, launched=started, card_hours=job["max_hours"] if started else 0.0)
                if outcome["code"] == "DONE":
                    outcome["code"] = "PREMISE_FAILED"
                return
            log = read(path)
            run = identifier(log["run_id"])
            copy = read(plain(runtime.work / "inputs/registry/runs" / (run + ".json")))
            audit.premise(digest(log) == digest(copy) and log["question_id"] == plan["question_id"]
                          and log["integrity"] == runtime.integrity["status"]
                          and all(run != c["run_id"] for c in charges), "计费回执与副本、问题或环境不符")
            if stage == "train":
                audit.premise(log["seed"] == job["seed"] and not log["parents"], "训练种子或继承链不符")
                outcome.update(launched=True, run_id=run, exit_code=log["exit_code"], access_sha256=digest(log),
                               wall_seconds=log["wall_seconds"])
            else:
                parents = log["parents"]
                audit.premise(len(parents) == 1 and parents[0]["run_id"] == outcome["run_id"]
                              and parents[0]["record_sha256"] == outcome["access_sha256"]
                              and {r["panel"] for r in log["mounts"]} == {stage},
                              "推理计费归属或模型父记录不符")
            charges.append(audit.charge(log, policy, stage))
        if outcome["code"] == "DONE":
            audit.premise(len(charges) == len(expected) and all(c["exit_code"] == 0 for c in charges)
                          and all(outcome["predictions"][c["stage"].split("/")[1]] ==
                                  dict(run_id=c["run_id"], record_sha256=c["record_sha256"])
                                  for c in charges[1:]), "成功回执与计费任务不一致")
        total = round(math.fsum(c["card_hours"] for c in charges), 9)
        outcome.update(charges=charges, card_hours=total)
        if total > job["max_hours"] + len(charges) * 6.4e-7:
            # 保留超支实数，拒绝下一次领取，不能截断到上限。
            outcome["code"] = "PREMISE_FAILED"
    except (ValueError, OSError, KeyError, TypeError, IndexError):
        outcome.update(code="PREMISE_FAILED", uncertain=True, launched=True, card_hours=job["max_hours"])


def _trial(runtime, journal, plan, job, slot):
    policy = journal.policy
    seed, arm = job["seed"], job["arm"]
    identity = {"card_id": plan["card_id"], "trial_id": job["trial_id"], "arm": arm, "seed": seed}
    folder = location(runtime, plan, arm, seed)
    logs = runtime.ledger / "full_logs" / job["trial_id"]
    recipe = plan["manifest"][arm]
    path = runtime.work / "recipes/auto" / f"{digest(recipe)}.json"
    views = runtime.work / "inputs/views"
    attempts = []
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
        attempts.append(("train", folder))
        _launch(runtime, policy, plan, slot, "train", folder, args, logs / "train.log")
        record, report = audit.training(folder, policy, plan, recipe, seed)
        audit.premise(record["recipe_sha256"] == file_hash(path)
                      and record["integrity"] == runtime.integrity["status"], "配方原字节或环境核对状态不同")
        if arm == "reference" or recipe["model"].get("pwm", "off") != "off":
            _check_repeat(runtime, policy, plan, seed, report, journal.snapshot(), arm=arm)
        predictions = {}
        for view in plan["evaluation"]:
            anchor = view["panel"].split("/")[1]
            pred = location(runtime, plan, arm, seed, anchor)
            journal.ready(journal.snapshot())
            journal.check_expiry()
            require(not pred.exists(), "03§5.1：预测目录已存在", "PREMISE_FAILED")
            attempts.append((view["panel"], pred))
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
        _settle_usage(runtime, policy, plan, job, attempts, outcome)
        outcome["elapsed_seconds"] = round(time.monotonic() - started, 3)
        journal.log("settled", **identity, **outcome)
    return outcome["code"]


def _parallel(jobs, slots, run):
    """回执驱动补位。每个槽同时至多一个任务，返回顺序固定为预登记顺序。"""
    require(slots and (all(s is None for s in slots) or
            (all(type(s) is int and s >= 0 for s in slots) and len(set(slots)) == len(slots))),
            "03§4.2：工作槽缺失、重复或混用", "POLICY_BLOCKED")
    results = [None] * len(jobs)
    waiting = iter(enumerate(jobs))
    running = {}
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        def fill(slot):
            item = next(waiting, None)
            if item is not None:
                i, job = item
                running[pool.submit(run, job, slot)] = (i, slot)

        for slot in slots:
            fill(slot)
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in sorted(finished, key=lambda f: running[f][0]):
                idx, slot = running.pop(future)
                results[idx] = future.result()
                fill(slot)
    return results


def execute(runtime, journal, plan, *, approval: str) -> list[str]:
    require(approval == plan["plan_sha256"], "00§4：监督模式需确认完整计划摘要", "POLICY_BLOCKED")
    verify(runtime, journal.policy, plan)
    jobs = [(a, s) for a in ("reference", "candidate") for s in journal.policy["seeds"]]
    reservation = journal.reserve(plan, jobs)
    limit = journal.policy["limits"]["max_parallel"]
    slots = journal.policy["slots"][:limit] or [None] * limit

    return _parallel(reservation["trials"], slots, lambda job, slot: _trial(runtime, journal, plan, job, slot))
