"""M9 启动入口。合成演练、正式预检和开发回执复核分开，任何入口都先核对发布附件。"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from rsi import canary, decide, guard, judge, plan, policy, rehearse, runner, seal, views
from rsi.dag_ledger import Journal, outstanding, remaining, totals
from rsi.schema import Blocked, canonical, identifier, plain, read, require


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for key in ("preflight", "canary", "plan", "round", "run", "status", "views", "stamp", "seal"):
        cmd = commands.add_parser(key)
        cmd.add_argument("--code-root", type=Path, default=guard.SOURCE, help="干净检出或已安装的实际版本目录")
        cmd.add_argument("--formal", action="store_true", help="00§5.1：两份清单、实际环境和权限必须核验成功")
        cmd.add_argument("--trust-root", type=Path, help="发布账号挂载的独立只读副本，正式核验必填")
        if key == "preflight":
            continue
        cmd.add_argument("--policy", type=Path, required=True)
        cmd.add_argument("--round-id", help="仅常设预算可指定新轮次，沿用原策略及共享账本")
        cmd.add_argument("--work-root", type=Path, help="单轮必填，常设预算默认用策略目录下的 work")
        cmd.add_argument("--ledger-root", type=Path, help="单轮必填，常设预算固定用策略目录下的 records")
        if key == "round":
            cmd.add_argument("--steps", type=int, choices=(1, 2), default=1, help="受监督的合成演练步数")
            cmd.add_argument("--dry-run", action="store_true", help="只验证金丝雀和冻结计划，不训练实验臂")
        if key == "plan":
            cmd.add_argument("--card", type=Path, help="显式候选实验卡，与 --recipe 同时提供")
            cmd.add_argument("--recipe", type=Path)
        if key == "run":
            cmd.add_argument("--approve", required=True, help="监督模式下已确认的完整计划摘要")
    for name, help_text in (("drill", "一条命令跑完合成训练、判定、回传和草稿复核"),
                            ("rehearse", "用固定算例空跑至回传目录，不启动训练、不评价候选")):
        drill = commands.add_parser(name, help=help_text)
        drill.add_argument("--base", type=Path, required=True, help="代码目录之外的空目录或新目录")
        if name == "drill":
            drill.add_argument("--steps", type=int, choices=(1, 2), default=2)
            drill.add_argument("--route", choices=("default", "pwm"), default="default",
                               help="PWM 仅可选受监督的 CPU 合成演练，最多两张卡")
        drill.add_argument("--policy", type=Path, default=guard.SOURCE / "rsi" / "policy.example.json")
        drill.add_argument("--code-root", type=Path, default=guard.SOURCE)
    return root


def _drill(args):
    """M9-START 的首次演练原样串起来，路径由 --base 推出。只开放合成、受监督、CPU 的组合，
    与分步命令走同一套核对（guard.development），不另开口子。"""
    base = plain(args.base)
    policy_path = plain(args.policy)
    guard.disjoint(plain(args.code_root), base)
    guard.disjoint(guard.SOURCE, base)
    guard.disjoint(policy_path, base)
    require(not base.exists() or (base.is_dir() and not any(base.iterdir())),
            "03§1：演练目录须不存在或为空，不复用旧账本", "POLICY_BLOCKED")
    # 每次新建演练目录会使常设预算从零开始。跨轮必须使用同一个持久账本。
    settings = read(policy_path)
    policy.check(settings)
    require("budget_id" not in settings["budget"],
            "03§4.2：一次性演练不接收常设预算，请用 round 复用共享账本", "POLICY_BLOCKED")
    require(settings["backend"] == "cpu" and settings["scope"] == "synthetic" and settings["mode"] == "supervised",
            "00§4–5：演练只允许受监督的 CPU 合成任务", "POLICY_BLOCKED")
    common = dict(code_root=args.code_root, formal=False, trust_root=None, policy=args.policy,
                  work_root=base / "work", ledger_root=base / "records")
    if args.command == "rehearse":
        runtime = guard.start(args.code_root, common["work_root"], common["ledger_root"])
        return rehearse.run(runtime, settings, base)
    result = _startup(argparse.Namespace(command="round", steps=args.steps, dry_run=False,
                                         route=args.route, **common))
    status = _startup(argparse.Namespace(command="status", **common))
    return {"base": str(base), "round": result, "status": status,
            "dashboard": str(base / "records" / "views" / "human_dashboard.md")}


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
    seal.seal(runtime, journal, create=True, card=frozen["card_id"])
    return receipt


def _roots(args, policy_path, settings):
    """03§4.2：同一份常设策略只对应一个持久账本。更换轮次无需编辑或复制策略文件。"""
    number = getattr(args, "round_id", None)
    if "budget_id" not in settings["budget"]:
        require(number is None, "03§4.2：单轮授权不能覆盖轮次编号", "POLICY_BLOCKED")
        require(args.work_root is not None and args.ledger_root is not None,
                "03§1：单轮模式请提供 --work-root 和 --ledger-root", "POLICY_BLOCKED")
        return args.work_root, args.ledger_root
    if number is not None:
        settings["round_id"] = identifier(number)
    ledger = plain(policy_path.parent / "records")
    require(args.ledger_root is None or plain(args.ledger_root) == ledger,
            "03§4.2：不得替换获批常设策略的共享账本", "POLICY_BLOCKED")
    return args.work_root or policy_path.parent / "work", ledger


def _startup(args):
    code = plain(args.code_root)
    if args.command == "preflight":
        report, version, env_id = guard.preflight(code, formal=args.formal, trust=args.trust_root)
        return {"preflight": "passed", "integrity": report, "version": version, "env_id": env_id,
                "training_authorized": False}
    policy_path = plain(args.policy)
    settings = read(policy_path)
    policy.check(settings)
    work, ledger = _roots(args, policy_path, settings)
    runtime = guard.start(code, work, ledger, formal=args.formal, trust=args.trust_root)
    guard.disjoint(policy_path, runtime.work, runtime.ledger)
    guard.development(runtime, settings)
    if args.command in {"status", "views", "stamp", "run", "seal"}:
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
    if command == "seal":
        return {"registrable": False, "returns": seal.seal(runtime, journal, create=True)}
    if command == "stamp":
        if any(r["event"] == "receipt" and r["code"] == "DONE" and r["round_id"] == settings["round_id"]
               and r.get("return_format") == "rsi-return-v1" for r in rows):
            seal.seal(runtime, journal)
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
            item = plan.prepare(runtime, settings, journal, route=getattr(args, "route", "default"))
            _step(runtime, journal, item, item["plan_sha256"])
    rows = journal.snapshot()
    return {"identity": runtime.identity(), "status": "done", "registrable": False,
            "counts": totals(rows, round_id=settings["round_id"]), "allowance": remaining(rows, settings),
            "drafts_checked": views.stamp(runtime.ledger, rows),
            "snapshot": rows[-1]["sha256"]}


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        result = _drill(args) if args.command in {"drill", "rehearse"} else _startup(args)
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
