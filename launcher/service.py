"""00§5、03§1.1：独立账号的单步入口。由人发起的独立开发会话起草，待复核。

受保护安装包不含宿主 rsi。导入任何计划模块前，先核验审批与独立只读副本。
"""

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import sys

from launcher import core


def verify(approval, authority, key):
    if (any(p != p.resolve() or p.stat().st_nlink != 1 for p in (approval, authority, key))
            or os.access(approval, os.W_OK) or approval.stat().st_uid == os.geteuid()):
        raise core.LaunchError("00§5：审批必须由独立账号只读投递")
    secret = core.read_key(authority)
    raw = approval.read_bytes()
    record = json.loads(raw)
    if (raw != core.canonical(record) + b"\n" or not hmac.compare_digest(record["signature"], core.sign(record, secret))
            or secret == core.read_key(key) or record["key_sha256"] != hashlib.sha256(core.read_key(key)).hexdigest()):
        raise core.LaunchError("00§5：审批签名或独立回执密钥不符")
    return record


def planner(path, expected):
    files = core.tree_digests(path)
    if (path != path.resolve() or "rsi/__init__.py" not in files or os.access(path, os.W_OK)
            or any(os.access(p, os.W_OK) for p in path.rglob("*"))
            or any(Path(p).parent != Path("rsi") or not p.endswith(".py") for p in files)
            or hashlib.sha256(core.canonical(files)).hexdigest() != expected):
        raise core.LaunchError("00§5：计划模块不是获批的只读副本")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("approval", "authority", "key"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--preflight", action="store_true",
                        help="00§5、03§1.1：只核验首轮材料与隔离设备，不投递、不登记、不训练")
    parser.add_argument("--slot", type=int, help="03§4：连续服务使用的本机获批物理卡号")
    args = parser.parse_args()
    try:
        if not sys.flags.isolated or os.geteuid() == 0 or "rsi" in sys.modules:
            raise core.LaunchError("00§5：需要独立非特权账号与隔离解释器")
        record = verify(args.approval, args.authority, args.key)
        path = Path(record["paths"]["planner"])
        planner(path, record["planner_sha256"])
        sys.path.insert(1, str(path))
        if record.get("schema_version") == "m9-campaign-v1":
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
