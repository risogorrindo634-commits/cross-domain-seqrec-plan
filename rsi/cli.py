"""M9 启动入口。合成演练、正式预检和开发回执复核分开，任何入口都先核对发布附件。"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from rsi import canary, decide, guard, judge, plan, policy, runner, views
from rsi.dag_ledger import Journal, outstanding, totals
from rsi.schema import Blocked, canonical, plain, read, require


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for key in ("preflight", "canary", "plan", "round", "run", "status", "views", "stamp"):
        cmd = commands.add_parser(key)
        cmd.add_argument("--code-root", type=Path, default=guard.SOURCE, help="干净检出或已安装的实际版本目录")
        cmd.add_argument("--formal", action="store_true", help="00§5.1：两份清单、实际环境和权限必须核验成功")
        cmd.add_argument("--trust-root", type=Path, help="发布账号挂载的独立只读副本，正式核验必填")
        if key == "preflight":
            continue
        cmd.add_argument("--policy", type=Path, required=True)
        cmd.add_argument("--work-root", type=Path, required=True)
        cmd.add_argument("--ledger-root", type=Path, required=True)
        if key == "round":
            cmd.add_argument("--steps", type=int, choices=(1, 2), default=1, help="受监督的合成演练步数")
            cmd.add_argument("--dry-run", action="store_true", help="只验证金丝雀和冻结计划，不训练实验臂")
        if key == "plan":
            cmd.add_argument("--card", type=Path, help="显式候选实验卡，与 --recipe 同时提供")
            cmd.add_argument("--recipe", type=Path)
        if key == "run":
            cmd.add_argument("--approve", required=True, help="监督模式下已确认的完整计划摘要")
    return root


def _frozen(item):
    return {k: item[k] for k in ("card_id", "plan_sha256", "question_sha256", "fingerprint", "run_id")}


def _step(runtime, journal, frozen, approval):
    card = plan.verify(runtime, journal.policy, frozen)
    codes = runner.execute(runtime, journal, frozen, approval=approval)
    failure = next((c for c in codes if c != "DONE"), None)
    if not failure:
        try:
            judge.evaluate(runtime, journal, frozen)
        except (ValueError, OSError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            failure = exc.code if isinstance(exc, Blocked) else "PREMISE_FAILED"
            journal.log("halt", code=failure, card_id=frozen["card_id"])
    receipt = decide.finish(journal, frozen, card, failure=failure)
    views.render(journal)
    require(not failure, "03§5.1：本次尝试失败，详见宿主记录", failure)
    return receipt


def _startup(args):
    code = plain(args.code_root)
    if args.command == "preflight":
        report = guard.integrity(code, formal=args.formal, trust=args.trust_root)
        version, env_id = guard.installed(code)
        require(report["status"] != "verified" or report["env"]["env_id"] == env_id,
                "03§2：实际环境锁与代码包不匹配", "POLICY_BLOCKED")
        return {"preflight": "passed", "integrity": report, "version": version, "env_id": env_id,
                "training_authorized": False}
    runtime = guard.start(code, args.work_root, args.ledger_root, formal=args.formal, trust=args.trust_root)
    policy_path = plain(args.policy)
    guard.disjoint(policy_path, runtime.work, runtime.ledger)
    settings = read(policy_path)
    policy.check(settings)
    guard.development(runtime, settings)
    if args.command in {"status", "views", "stamp", "run"}:
        require((runtime.ledger / "events.jsonl").is_file(), "07§2.4：未找到已有事件，拒绝创建空轮次")
    journal = Journal(runtime, settings)
    try:
        return _dispatch(args, runtime, journal)
    except Blocked as exc:
        if exc.code in {"SCHEMA_INVALID", "POLICY_BLOCKED", "DUPLICATE", "BUDGET_EXCEEDED"}:
            journal.log("rejected", code=exc.code, launched=False, operation=args.command)
        elif exc.code in {"PREMISE_FAILED", "REPRO_DRIFT"}:
            journal.log("halt", code=exc.code)
        raise


def _dispatch(args, runtime, journal):
    command = args.command
    settings = journal.policy
    rows = journal.snapshot()
    if command == "status":
        return views.summary(rows, settings)
    if command == "stamp":
        return {"checked": views.stamp(runtime.ledger, rows), "status": "draft"}
    if command == "views":
        return views.render(journal)
    journal.ready(rows)
    if command == "run":
        frozen = [r for r in rows if r["event"] == "plan" and r["plan_sha256"] == args.approve]
        require(len(frozen) == 1, "00§4：找不到已确认的计划", "POLICY_BLOCKED")
        if any(r["event"] == "reserved" and r["card_id"] == frozen[0]["card_id"] for r in rows):
            raise Blocked("07§2.4：该实验卡已领取", "DUPLICATE", run_id=frozen[0]["run_id"])
    require(not outstanding(rows), "07§2.4：存在在途尝试，须先核对，不能重启", "DUPLICATE")
    if command != "canary":
        journal.capacity(rows)
    checks = canary.run(runtime, journal)
    if command == "canary":
        return checks["checks"]
    if command == "plan":
        require(bool(args.card) == bool(args.recipe), "03§5.1：请同时提供卡片和配方")
        card = read(plain(args.card)) if args.card else None
        chosen = read(plain(args.recipe)) if args.recipe else None
        return _frozen(plan.prepare(runtime, settings, journal, card=card, chosen=chosen))
    if command == "round" and args.dry_run:
        frozen = plan.prepare(runtime, settings, journal)
        journal.log("dry_run", **_frozen(frozen), launched=False)
        return {**_frozen(frozen), "status": "planned", "launched_trials": 0}
    if command == "run":
        _step(runtime, journal, frozen[0], args.approve)
    else:
        # 仅限明确请求的内置合成样例。外部卡一律走 plan → run --approve。
        require(settings["backend"] == "cpu" and settings["scope"] == "synthetic",
                "03§4.2：合成自动演练不得申请 NPU", "POLICY_BLOCKED")
        for _ in range(args.steps):
            item = plan.prepare(runtime, settings, journal)
            _step(runtime, journal, item, item["plan_sha256"])
    rows = journal.snapshot()
    return {"identity": runtime.identity(), "status": "done", "registrable": False,
            "counts": totals(rows, round_id=settings["round_id"]), "drafts_checked": views.stamp(runtime.ledger, rows),
            "snapshot": rows[-1]["sha256"]}


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        result = _startup(args)
    except (OSError, KeyError, IndexError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        # 只返回类别与固定原因。命令的内部输出不能传给提议器。
        code = exc.code if isinstance(exc, Blocked) else "INFRA_ERROR"
        error = {"status": "blocked", "code": code, "registrable": False}
        if isinstance(exc, Blocked) and exc.code == "DUPLICATE" and exc.run_id:
            error["run_id"] = exc.run_id
        print(canonical(error).decode())
        if args.command == "preflight" and isinstance(exc, Blocked):
            print(str(exc), file=sys.stderr)
        return 2
    print(canonical(result).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
