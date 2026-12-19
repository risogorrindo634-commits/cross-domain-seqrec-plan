"""00§5、03§1.1：独立账号的单步入口。由人发起的独立开发会话起草，待复核。

受保护安装包不含宿主 rsi。导入任何计划模块前，先核验审批与独立只读副本。
"""

import argparse
import hashlib
import stat
import json
import os
from pathlib import Path
import sys
import time

from launcher import core, device_pool


def start_isolated(seconds):
    """00§5：先确认独立进程，再允许加载计划或读取凭据。"""
    if not sys.flags.isolated or os.geteuid() == 0 or "rsi" in sys.modules or seconds < 0:
        raise core.LaunchError("00§5：需要独立非特权账号、隔离解释器和非负等待时间")
    return time.monotonic() + seconds


def training_only(record):
    """00§4：在加载宿主计划前仅按签名模板识别训练范围，未知用途不得回落到评测路径。"""
    template = record.get("template", {})
    if "training_only" not in template:
        return False
    if (record.get("schema_version") not in (device_pool.INTAKE, "m9-intake-v2", "m9-campaign-v2")
            or template["training_only"] != "pwm-yambda-v1"):
        raise core.LaunchError("00§4：未知训练范围或资源池版本")
    return True


def visible_truth(paths):
    return any(os.access(paths[k], bit) for k in ("truth", "vault") for bit in (os.R_OK, os.X_OK))


def private_key(path):
    if path != path.resolve() or path.stat().st_nlink != 1 or path.stat().st_uid != os.geteuid():
        raise core.LaunchError("00§4：密钥须由本账号独占且无别名")
    return core.read_key(path)


def approved(approval, proof, issuer_uid):
    """00§4：验签在签发账号完成，消费端核对该身份只读投递的完整签名原件摘要。"""
    if issuer_uid <= 0 or issuer_uid == os.geteuid():
        raise core.LaunchError("00§4：签发身份必须独立")

    def delivered(path):
        info = path.lstat()
        if (path != path.resolve() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != issuer_uid or info.st_mode & 0o222
                or os.access(path, os.W_OK) or os.access(path.parent, os.W_OK)):
            raise core.LaunchError("00§5：审批及验签回执须由指定签发账号只读投递")

    delivered(approval)
    raw = approval.read_bytes()
    record = json.loads(raw)
    if raw != core.canonical(record) + b"\n" or not record.get("signature"):
        raise core.LaunchError("00§5：审批格式不符")
    stamp = core.record_digest(record)
    if record.get("schema_version") == "m9-campaign-v2":
        # 资源池直接复用部署端已验签并登记的唯一授权，禁止旧回执替代。
        from launcher.mandate import current
        current(proof, stamp, record)
    else:
        delivered(proof)
        if proof.read_bytes() != core.canonical(stamp) + b"\n":
            raise core.LaunchError("00§5：审批与验签回执不一致")
    return record


def verify(approval, proof, key, issuer_uid):
    record = approved(approval, proof, issuer_uid)
    if visible_truth(record["paths"]):
        raise core.LaunchError("00§4：执行账号可访问评测材料，拒绝打开回执密钥")
    if record["key_sha256"] != hashlib.sha256(private_key(key)).hexdigest():
        raise core.LaunchError("00§4：回执密钥与签批范围不符")
    return record


def planner(path, expected):
    files = core.tree_digests(path)
    if (path != path.resolve() or "rsi/__init__.py" not in files or os.access(path, os.W_OK)
            or any(os.access(p, os.W_OK) for p in path.rglob("*"))
            or any(Path(p).parent != Path("rsi") or not p.endswith(".py") for p in files)
            or core.record_digest(files) != expected):
        raise core.LaunchError("00§5：计划模块不是获批的只读副本")


def load_planner(record):
    path = Path(record["paths"]["planner"])
    planner(path, record["planner_sha256"])
    sys.path.insert(1, str(path))


def wait_for(path, deadline, *, expires=None):
    """03§4.2：只等待未交付的材料。已到达的坏件交原校验拒绝，不重试任务。"""
    while not os.path.lexists(path):
        left = deadline - time.monotonic()
        if expires is not None:
            left = min(left, expires - time.time())
        if left <= 0:
            raise core.LaunchError("03§4.2：等待独立材料超时或批准过期")
        time.sleep(min(2, left))


def approval_parser(description):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--issuer-uid", type=int, required=True)
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--wait-seconds", type=int, default=0)
    return parser


def main():
    parser = approval_parser(__doc__)
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--eval-uid", type=int)
    parser.add_argument("--eval-socket", type=Path)
    parser.add_argument("--preflight", action="store_true",
                        help="00§5、03§1.1：只核验首轮材料与隔离设备，不投递、不登记、不训练")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu", dest="slot", action="store_const", const="cpu")
    mode.add_argument("--close", action="store_true", help="03§4.2：停机后核对既有账本，输出版本结转原件")
    mode.add_argument("--schedule", action="store_true")
    mode.add_argument("--slot", type=int, help="03§4：连续服务使用的本机获批物理卡号")
    args = parser.parse_args()
    if args.close:
        args.schedule = True
    if args.schedule:
        args.slot = "cpu"
    try:
        args.deadline = start_isolated(args.wait_seconds)
        if args.wait_seconds:
            if args.slot is None:
                raise core.LaunchError("03§4：自动等待仅供已配置卡位的连续服务")
            wait_for(args.approval, args.deadline)
            wait_for(args.authority, args.deadline)
        record = verify(args.approval, args.authority, args.key, args.issuer_uid)
        pool = record.get("schema_version") == "m9-campaign-v2"
        if training_only(record):
            if args.eval_socket is not None or args.eval_uid is not None:
                raise core.LaunchError("00§4、01§8：训练内研究禁止接入评测端")
        elif not pool or (args.schedule and not args.close):
            if (not args.eval_socket or not args.eval_uid or args.eval_uid <= 0
                    or args.eval_uid in (args.issuer_uid, os.geteuid())):
                raise core.LaunchError("00§4：评测、签发与执行身份须分离")
            if args.wait_seconds:
                wait_for(args.eval_socket, args.deadline)
        load_planner(record)
        if args.close and (not pool or args.preflight):
            raise core.LaunchError("03§4.2：结转仅限已停止的资源池")
        if pool or record.get("schema_version") == "m9-campaign-v1":
            if args.slot == "cpu" and not pool:
                raise core.LaunchError("03§4：旧授权不允许独立 CPU 调度")
            from launcher.campaign import run
            result = run(record, args)
        else:
            if args.slot is not None:
                raise core.LaunchError("03§4：单轮审批不能启用连续调度")
            from launcher.round_service import advance
            result = advance(record, args)
    except Exception as error:
        if args.preflight:
            # 00§5：验签前不能为取得错误码而导入计划副本。仅向调用方返回固定类别。
            code = getattr(error, "code", "POLICY_BLOCKED" if isinstance(error, core.LaunchError) else "INFRA_ERROR")
            if code not in ("PREMISE_FAILED", "DUPLICATE", "SCHEMA_INVALID", "POLICY_BLOCKED", "TIMEOUT",
                            "BUDGET_EXCEEDED", "RESOURCE_LIMIT_EXCEEDED"):
                code = "INFRA_ERROR"
            print(json.dumps(dict(state="blocked", code=code, training_authorized=False)))
        print(f"00§5、03§4.2：独立执行中止：{error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 2 if args.slot is not None and result.get("state") == "blocked" else 0
