"""00§4–5：独立签发账号只处理已复核的规范 JSON。由独立开发会话起草。"""

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import stat
import sys
import time

from launcher import core, intake, service


def issue(args):
    """复核摘要来自独立系统目录，不能从起草者的输出推定批准。"""
    if not sys.flags.isolated or os.geteuid() == 0 or "rsi" in sys.modules:
        raise core.LaunchError("00§5：签发须使用隔离解释器及非特权身份")
    path, out = args.draft, args.out
    service.wait_for(path, time.monotonic() + args.wait_seconds)
    if (not stat.S_ISREG(path.lstat().st_mode) or path != path.resolve()
            or path.stat().st_nlink != 1 or path.stat().st_uid == os.geteuid()
            or os.access(path, os.W_OK) or out.resolve() != out or out.stat().st_uid != os.geteuid()
            or out.stat().st_mode & 0o027 or os.access(out.parent, os.W_OK)):
        raise core.LaunchError("00§5：须使用独立只读草案和专用签发目录")
    raw = path.read_bytes()
    draft = json.loads(raw)
    if (raw != core.canonical(draft) + b"\n" or "signature" in draft
            or intake._trusted(args.review) != (core.record_digest(draft) + "\n").encode()):
        raise core.LaunchError("00§5：草案与独立复核不符")
    template = draft.get("template", draft)
    if (draft["schema_version"] not in ("m9-campaign-v1", "m9-campaign-v2", "m9-independent-first-v1")
            or type(template["expires"]) is not int or template["expires"] <= time.time()
            or any(os.access(draft["paths"][k], bit) for k in ("truth", "vault") for bit in (os.R_OK, os.X_OK))):
        raise core.LaunchError("00§4、03§4：审批无效、过期或签发端可访问评测数据")
    key = args.authority
    secret = core.read_key(key)
    if (key != key.resolve() or key.stat().st_nlink != 1 or key.stat().st_uid != os.geteuid()
            or hashlib.sha256(secret).hexdigest() == draft["key_sha256"]):
        raise core.LaunchError("00§4：审批和回执密钥须独立")
    approval = out / "approval.json"
    signed = dict(draft, signature=core.sign(draft, secret))
    intake._publish(approval, signed)
    # 只为重新读取且已验签的原件投递摘要。消费端无需 HMAC 密钥，不能签发其他审批。
    record = json.loads(approval.read_bytes())
    if record != signed or not hmac.compare_digest(record["signature"], core.sign(record, secret)):
        raise core.LaunchError("00§5：审批原件或签名不符")
    stamp = core.record_digest(record)
    if draft["schema_version"] != "m9-campaign-v2":
        intake._publish(out / "verified.json", stamp)
    return dict(state="issued", authorization_sha256=stamp)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("draft", "review", "authority", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--wait-seconds", type=int, default=0)
    try:
        print(json.dumps(issue(parser.parse_args())))
        return 0
    except Exception as error:
        print(f"00§5：签发中止，{error}", file=sys.stderr)
        return 2
