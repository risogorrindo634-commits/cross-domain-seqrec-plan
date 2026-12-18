"""00§4、§5.2：主干分配审计，只有独立回写任务能提交评审。"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def api(path, **fields):
    command = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    for name, value in fields.items():
        command.extend(["-f", f"{name}={value}"])
    return json.loads(subprocess.check_output(command))


def current(pr, base, head):
    return (pr["state"] == "open" and not pr["draft"] and pr["base"]["ref"] == "main"
            and pr["base"]["sha"] == base and pr["head"]["sha"] == head)


def prepare(number, base, head):
    if not current(api(f"pulls/{number}"), base, head):
        return
    scope = json.loads((Path(os.environ["RUNNER_TEMP"]) / "scope.json").read_text())
    level = "version" if scope["version_bump_missing"] else scope["level"]
    # 00§4：账号隔离相关的改动，模型结论不能代替目标机验收。
    if level == "protected" and any(name in scope["files"] for name in (
            "launcher/judge.py", "launcher/service.py", "launcher/sandbox.py",
            "launcher/intake.py", "launcher/round_service.py")):
        level = "site"
    # 同一提交不能靠反复重跑换取批准。
    reviews = json.loads(subprocess.check_output([
        "gh", "api", "--paginate", "--slurp",
        f"repos/{os.environ['GITHUB_REPOSITORY']}/pulls/{number}/reviews?per_page=100"]))
    if any(r["commit_id"] == head and r["state"] == "CHANGES_REQUESTED" for page in reviews for r in page):
        level = "rejected"
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        print(f"level={level}", file=stream)


def site_receipt(number, base, head):
    """只接受固定验收账号在本次提交上发布的最新结论。"""
    identity = os.getenv("SITE_AUDITOR_ID")
    if not identity or not identity.isdecimal() or identity == str(api(f"pulls/{number}")["user"]["id"]):
        return None
    for item in api(f"commits/{head}/statuses?per_page=100"):
        if item["context"] == f"site/{number}/{base}":
            if (item["state"] == "success" and str(item["creator"]["id"]) == identity
                    and re.fullmatch("[a-f0-9]{64}", item["description"] or "")
                    and (item["target_url"] or "").startswith("https://")):
                return f"现场环境 {item['description']}，证据 {item['target_url']}"
            break
    return None


def decision(level, report, number, base, head):
    if level == "ordinary":
        return True, "00§5.2：普通改动通过主干分级和完整验收。"
    if level not in ("protected", "site"):
        return False, {"owner": "由研究负责人处理治理或契约变更。", "version": "保护版本须恰好加一。",
                       "rejected": "本提交已有拒绝记录。"}.get(level, "未取得审计结论。")
    try:
        verdict = json.loads(report)
    except ValueError:
        return False, "审计结论缺失或格式错误。"
    if (not isinstance(verdict, dict) or set(verdict) != {"verdict", "summary"}
            or not isinstance(verdict["summary"], str) or not verdict["summary"].strip()):
        return False, "缺少审计依据。"
    summary = verdict["summary"]
    if verdict["verdict"] not in ("pass", "site"):
        return False, summary
    if level == "site" or verdict["verdict"] == "site":
        receipt = site_receipt(number, base, head)
        return (True if receipt else None), summary + "\n\n" + (receipt or "缺少本版本的独立现场验收记录。")
    return True, summary


def publish(number, base, head):
    level = os.environ["LEVEL"] if os.environ["INSPECT"] == "success" else "error"
    # 等待并行的现场验收，不重复调用审计模型。缺配置时直接报告。
    deadline = time.monotonic() + 1800
    while True:
        ok, detail = decision(level, os.getenv("REPORT", ""), number, base, head)
        if ok is not None or not os.getenv("SITE_AUDITOR_ID") or time.monotonic() >= deadline:
            break
        time.sleep(60)
    if not current(api(f"pulls/{number}"), base, head):
        raise SystemExit("00§5.2：审批对象变化，原结论失效")
    run = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    body = f"00§5.2 · {level} · {base} → {head}\n\n{detail}\n\n[审计记录]({run})"
    event = "APPROVE" if ok else ("REQUEST_CHANGES" if ok is False and level in ("protected", "site") else "COMMENT")
    api(f"pulls/{number}/reviews", commit_id=head, event=event, body=body)
    api(f"statuses/{head}", context="audit", state="success" if ok else "failure",
        target_url=run, description=level + (" 复核通过" if ok else " 未放行，见 PR 评审"))
    if not ok:
        raise SystemExit("00§5.2：未通过复核，不得合入")


if __name__ == "__main__":
    {"prepare": prepare, "publish": publish}[sys.argv[1]](
        os.environ["PR"], os.environ["BASE_SHA"], os.environ["HEAD_SHA"])
