"""00§4、§5.2：主干只批准普通改动。受保护改动的独立批准由分支保护核对。"""
import json
import os
import re
import subprocess
import sys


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
    scope = json.load(sys.stdin)
    level = "version" if scope["version_bump_missing"] else scope["level"]
    # 00§4：涉及执行身份隔离的改动须有目标机证明。
    if level == "protected" and any(name in scope["files"] for name in (
            "launcher/judge.py", "launcher/service.py", "launcher/sandbox.py",
            "launcher/intake.py", "launcher/round_service.py")):
        level = "site"
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        print(f"level={level}", file=stream)


def site_receipt(number, base, head):
    """00§4：只接受同一次工作流中独立验收任务对当前版本的证明。"""
    try:
        proof = json.loads(os.getenv("SITE_RECEIPT", ""))
        env_id, link = proof["env_id"], proof["evidence"]
        if (proof["success"] is True and proof["repo"] == os.environ["GITHUB_REPOSITORY"]
                and proof["pr"] == number and proof["base"] == base and proof["head"] == head
                and re.fullmatch("[a-f0-9]{64}", env_id) and re.fullmatch(r"https://[^/\s]+\S*", link)):
            return f"现场环境 {env_id}，证据 {link}"
    except (ValueError, KeyError, TypeError):
        return None


def publish(number, base, head):
    if not current(api(f"pulls/{number}"), base, head):
        raise SystemExit("00§5.2：审批对象变化，原结论失效")
    level = os.environ["LEVEL"]
    receipt = site_receipt(number, base, head) if level == "site" else None
    # 00§5.2：受保护改动只登记机器检查结果，不能替独立复核人批准。
    passed = level in ("ordinary", "protected") or bool(receipt)
    detail = {
        "ordinary": "普通改动通过自动检查。",
        "protected": "机器检查通过，仍须独立复核。",
        "site": receipt or "缺少本版本的独立现场验收记录。",
        "version": "保护版本须恰好加一。",
        "owner": "治理或契约变更由研究负责人处理。",
    }.get(level, "无法判定合并级别。")
    run = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    body = f"00§5.2 · {level} · {base} → {head}\n\n{detail}\n\n[检查记录]({run})"
    api(f"pulls/{number}/reviews", commit_id=head, event="APPROVE" if level == "ordinary" else "COMMENT", body=body)
    api(f"statuses/{head}", context="audit", state="success" if passed else "failure",
        target_url=run, description=level + (" 机器检查通过" if passed else " 未放行，见 PR 评审"))
    if not passed:
        raise SystemExit("00§5.2：未通过检查，不得自动合入")


if __name__ == "__main__":
    {"prepare": prepare, "publish": publish}[sys.argv[1]](
        os.environ["PR"], os.environ["BASE_SHA"], os.environ["HEAD_SHA"])
