"""00§4、§5.2。只核对独立审计服务已发表的结论，不替它审计或选择复核身份。"""

import json
import re
import sys


def verdict(author, auditor, context, pages):
    # GitHub 的提交状态 API 已限定头提交。上下文再绑定 PR 及基线。
    # 审计身份由仓库管理端配置。没有配置时普通改动不受影响，需全量复核的改动等待。
    if not auditor:
        return "pending"
    if not re.fullmatch("[1-9][0-9]*", auditor) or auditor == author:
        return "failure"
    rows = [r for page in pages for r in page if r["context"] == context
            and str((r.get("creator") or {}).get("id")) == auditor]
    if not rows:
        return "pending"
    # 旧拒绝和冲突不能被最后一次成功覆盖。完整报告在审计端保管，不把敏感材料写入 PR。
    final = [r for r in rows if r["state"] != "pending"]
    if any(r["state"] != "success" or not re.fullmatch(r"sha256:[a-f0-9]{64}", r["description"] or "")
           for r in final) or len({r["description"] for r in final}) > 1:
        return "failure"
    return rows[0]["state"]


if __name__ == "__main__":
    print(verdict(*sys.argv[1:], json.load(sys.stdin)))
