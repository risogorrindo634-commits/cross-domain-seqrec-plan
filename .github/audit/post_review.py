"""00§5.2#7@1.3：把审计结论作为绑定 PR 头提交的评审和 audit 状态提交，通过才批准。

    python3 post_review.py <verdict.json> <scope.json>

结论文件缺失、格式不对或不是 pass，一律不批准、状态记失败：证据不足等同于没有通过（00§2#5、00§4）。
结论如实提交后脚本正常退出；只有提交本身出错才非零退出，由工作流兜底记失败。
"""

import json
import os
import subprocess
import sys

VERDICTS = {"pass": "APPROVE", "reject": "REQUEST_CHANGES", "insufficient": "REQUEST_CHANGES"}
STATES = {"pass": ("success", "审计通过"), "reject": ("failure", "审计拒绝"),
          "insufficient": ("failure", "证据不足")}


def _tail():
    path = os.path.join(os.environ.get("RUNNER_TEMP", ""), "audit_tail.txt")
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()[:1500].strip()
    except OSError:
        return ""


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            verdict = json.load(f)
    except (OSError, ValueError) as exc:
        summary = f"审计未产出可读的结论文件：{exc}"
        tail = _tail()
        if tail:
            # 只作排查线索，结论仍是证据不足，不影响放行与否。
            summary += "\n\n审计进程最后的输出：\n\n" + "\n".join("    " + x for x in tail.splitlines())
        return dict(verdict="insufficient", summary=summary, findings=[])
    if (not isinstance(verdict, dict) or verdict.get("verdict") not in VERDICTS
            or not isinstance(verdict.get("summary"), str) or not isinstance(verdict.get("findings", []), list)):
        return dict(verdict="insufficient", summary="审计结论格式不符，按证据不足处理。", findings=[])
    return verdict


def body(verdict, level):
    lines = [f"**审计结论：{verdict['verdict']}**（合并级别 {level}，头提交 {os.environ['HEAD_SHA'][:12]}）", "",
             verdict["summary"]]
    for item in verdict.get("findings", []):
        lines.append(f"- {item}")
    lines += ["", "本评审由 audit 工作流按 .github/audit/prompt.md 生成，只对上述头提交有效；新提交须重新审计。"]
    return "\n".join(lines)


def _api(path, payload):
    subprocess.run(["gh", "api", "-X", "POST", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}", "--input", "-",
                    "--silent"], input=json.dumps(payload), text=True, check=True)


def main():
    verdict = load(sys.argv[1])
    with open(sys.argv[2], encoding="utf-8") as f:
        level = json.load(f)["level"]
    if level == "owner":
        verdict = dict(verdict="insufficient", summary="owner 级改动由研究负责人合入。", findings=[])
    head = os.environ["HEAD_SHA"]
    _api(f"pulls/{os.environ['PR']}/reviews",
         dict(commit_id=head, event=VERDICTS[verdict["verdict"]], body=body(verdict, level)))
    state, description = STATES[verdict["verdict"]]
    _api(f"statuses/{head}", dict(context="audit", state=state, description=description))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
