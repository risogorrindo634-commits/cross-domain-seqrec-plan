"""00§4、§5.2：审计身份、回执和管理员一次性设置。只用内存与替身，不访问 GitHub。"""

import json
from pathlib import Path
import runpy
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
GITHUB = ROOT / ".github"
verdict = runpy.run_path(str(GITHUB / "audit_receipt.py"))["verdict"]
CONTEXT = "m9-full/7/" + "a"*40


def mark(state="success", *, actor=51, context=CONTEXT, fingerprint="b"*64):
    return dict(state=state, creator=dict(id=actor), context=context, description="sha256:"+fingerprint)


@pytest.mark.parametrize("identity, rows, expected", [
    ("", [mark()], "pending"),
    ("51", [], "pending"),
    ("51", [mark(actor=7)], "pending"),
    ("51", [mark(context="m9-full/8/"+"a"*40)], "pending"),
    ("51", [mark(context="m9-full/7/"+"c"*40)], "pending"),
    ("7", [mark(actor=7)], "failure"),
    ("51", [mark(fingerprint="")], "failure"),
    ("51", [mark(),mark("failure")], "failure"),
    ("51", [mark("error")], "failure"),
    ("51", [mark(),mark(fingerprint="d"*64)], "failure"),
    ("51", [mark("pending"),mark()], "pending"),
    ("51", [mark(),mark("pending")], "success"),
    ("51", [mark(actor=7),mark(),mark()], "success"),
])
def test_audit_result(identity, rows, expected):
    assert verdict("7",identity,CONTEXT,[rows[:1],rows[1:]]) == expected


def test_no_github_review_grant():
    flow = (GITHUB/"workflows/audit.yml").read_text()
    assert "pull-requests: write" not in flow and "APPROVE" not in flow
    assert "context=audit-v2" in flow and "m9-full/$PR/$BASE_SHA" in flow
    assert ".base.sha == env.BASE_SHA" in flow and ".head.sha == env.HEAD_SHA" in flow
    assert 'git merge-base --is-ancestor "$BASE_SHA" "$HEAD_SHA"' in flow


@pytest.mark.parametrize("outdated", [False, True])
def test_setup_no_review_keeps_status_checks(tmp_path, outdated):
    # 只模拟 REST 返回值。旧工作流还在线时必须在第一个写请求前退出。
    if not all(shutil.which(tool) for tool in ("bash", "jq", "git")):
        # 在纯 Python 环境仍验证设置文件，不请求额外依赖。
        script = (GITHUB/"setup-governance.sh").read_text()
        assert '"required_approving_review_count": 0' in script and '"require_last_push_approval": false' in script
        return
    import os
    gh = tmp_path / "gh"
    gh.write_text("""#!/bin/bash
set -eu
case "$2" in
  */git/ref/heads/main) echo abc ;;
  */contents/*)
    file=${2#*/contents/}
    if [[ "$OLD" = yes ]]; then echo old; else git hash-object "${file%%[?]*}"; fi ;;
  */check-runs*) echo 123 ;;
  -X) echo "$@" >> "$STUB/calls"; if [[ "$4" == */protection ]]; then cat > "$STUB/settings"; fi ;;
  */protection) cat "$STUB/settings" ;;
  *) exit 3 ;;
esac
""")
    gh.chmod(0o700)
    env = dict(os.environ, PATH=str(tmp_path)+os.pathsep+os.environ["PATH"], STUB=str(tmp_path),
               OLD="yes" if outdated else "no")
    run = subprocess.run(["bash",str(GITHUB/"setup-governance.sh"),"owner/repo"],cwd=ROOT,env=env,capture_output=True)
    if outdated:
        assert run.returncode and not (tmp_path/"calls").exists()
        return
    assert run.returncode == 0, run.stderr
    doc = json.loads((tmp_path/"settings").read_bytes())
    assert doc["required_pull_request_reviews"]["required_approving_review_count"] == 0
    assert doc["required_pull_request_reviews"]["require_last_push_approval"] is False
    assert doc["required_status_checks"] == dict(strict=True,checks=[
        dict(context="checks",app_id=123),dict(context="audit-v2",app_id=123)])
    assert doc["required_conversation_resolution"] and not doc["allow_force_pushes"] and not doc["allow_deletions"]
    assert "can_approve_pull_request_reviews=false" in (tmp_path/"calls").read_text()
