"""00§4、§5.2：审计身份、回执和管理员一次性设置。只用内存与替身，不访问 GitHub。"""

import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import textwrap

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


def _fake_cli(tmp_path, program, **overrides):
    gh = tmp_path / "gh"
    gh.write_text("#!/bin/bash\nset -eu\n" + program)
    gh.chmod(0o700)
    return dict(os.environ, PATH=str(tmp_path)+os.pathsep+os.environ["PATH"], STUB=str(tmp_path), **overrides)


@pytest.mark.parametrize("case", ["ok", "old", "wrong_app", "voting", "moved"])
def test_setup_no_review_keeps_status_checks(tmp_path, case):
    # 只模拟 REST 返回值。主干未安装或检查来源不符时，不能撤销旧审批票。
    if not all(shutil.which(tool) for tool in ("bash", "jq", "git")):
        script = (GITHUB/"setup-governance.sh").read_text()
        assert '"required_approving_review_count": 0' in script and '"require_last_push_approval": false' in script
        return
    env = _fake_cli(tmp_path, r"""
case "$2" in
  */git/ref/heads/main)
    if [[ "$CASE" == moved && -f "$STUB/settings" ]]; then echo def; else echo abc; fi ;;
  */contents/*)
    file=${2#*/contents/}
    if [[ "$CASE" == old ]]; then echo old; else git hash-object "${file%%[?]*}"; fi ;;
  */check-runs*) echo 123 ;;
  */protection)
    echo '{"required_pull_request_reviews":{"required_approving_review_count":1},
      "required_conversation_resolution":{"enabled":true},
      "required_status_checks":{"checks":[{"context":"audit","app_id":null},
        {"context":"checks","app_id":123},{"context":"extra","app_id":456}]}}' ;;
  -X)
    echo "$@" >> "$STUB/calls"
    case "$3:$4" in
      PATCH:*/required_status_checks) cat > "$STUB/settings" ;;
      PATCH:*/required_pull_request_reviews) cat > "$STUB/reviews" ;;
      PUT:*/actions/permissions/workflow) ;;
      *) exit 5 ;;
    esac ;;
  */required_status_checks)
    if [[ "$CASE" == wrong_app ]]; then sed 's/123/321/g' "$STUB/settings"; else cat "$STUB/settings"; fi ;;
  */required_pull_request_reviews) cat "$STUB/reviews" ;;
  */actions/permissions/workflow)
    if [[ "$CASE" == voting ]]; then echo '{}'
    else echo '{"default_workflow_permissions":"read","can_approve_pull_request_reviews":false}'; fi ;;
  *) exit 3 ;;
esac
""", CASE=case)
    run = subprocess.run(["bash",str(GITHUB/"setup-governance.sh"),"owner/repo"],cwd=ROOT,env=env,capture_output=True)
    if case != "ok":
        assert run.returncode and not (tmp_path/"reviews").exists()
        if case == "old":
            assert not (tmp_path/"calls").exists()
        return
    assert run.returncode == 0, run.stderr
    assert json.loads((tmp_path/"reviews").read_bytes()) == dict(
        required_approving_review_count=0, require_last_push_approval=False)
    assert json.loads((tmp_path/"settings").read_bytes()) == dict(strict=True,checks=[
        dict(context="extra",app_id=456),dict(context="audit-v2",app_id=123)])
    assert "can_approve_pull_request_reviews=false" in (tmp_path/"calls").read_text()


@pytest.mark.parametrize("level,case,expected", [
    ("ordinary","none","success"), ("equivalent","ok","success"), ("protected","none","pending"),
    ("equivalent","none","failure"), ("equivalent","cancelled","failure"), ("equivalent","failure","failure"),
    ("protected","ok","success"), ("protected","wrong","pending"), ("protected","refused","failure"),
    ("version","ok","failure"), ("owner","ok","failure"), ("ordinary","old",None),
    ("protected","draft",None), ("equivalent","moved",None),
])
def test_workflow_status(tmp_path, level, case, expected):
    # 从实际工作流取发布状态的步骤。服务的结果只对目标基线、PR 和当前头提交有效。
    flow = (GITHUB/"workflows/audit.yml").read_text()
    step = textwrap.dedent(flow.rsplit("        run: |\n", 1)[1])
    if not all(shutil.which(tool) for tool in ("bash", "jq", "python3")):
        assert "case" in step and "audit_receipt.py" in step and ".draft | not" in step
        return
    base, head = "a"*40, "b"*40
    pull = dict(state="open",draft=case=="draft",user=dict(id=7),
                base=dict(ref="main",sha="c"*40 if case=="moved" else base),
                head=dict(sha="d"*40 if case=="old" else head))
    (tmp_path/"pr").write_text(json.dumps(pull))
    receipt = mark("failure" if case=="refused" else "success",actor=8 if case=="wrong" else 51)
    (tmp_path/"pages").write_text(json.dumps([[], [receipt]] if case!="none" else [[]]))
    env = _fake_cli(tmp_path, r"""
case "$2" in
  repos/test/repo/pulls/7) cat "$STUB/pr" ;;
  --paginate)
    test "$3" = --slurp
    test "$4" = "repos/test/repo/commits/$HEAD_SHA/statuses?per_page=100"
    cat "$STUB/pages" ;;
  repos/test/repo/statuses/"$HEAD_SHA") echo "$@" > "$STUB/status" ;;
  *) exit 3 ;;
esac
""",GITHUB_REPOSITORY="test/repo",PR="7",BASE_SHA=base,HEAD_SHA=head,LEVEL=level,AUDITOR="51",
    EXAMPLES="success" if case=="ok" else case)
    run = subprocess.run(["bash", "-c", step], cwd=ROOT, env=env, capture_output=True)
    status = tmp_path / "status"
    if expected is None:
        assert run.returncode and not status.exists()
    else:
        assert run.returncode == 0, run.stderr
        assert "context=audit-v2 -f state=" + expected in status.read_text()

def test_daily_pr_does_not_require_full_checks():
    # 普通 PR 不触发全套验收，主干分级和回执不得等待已撤下的门禁。
    checks = (GITHUB/"workflows/checks.yml").read_text()
    assert "workflow_dispatch:" in checks and "  push:" not in checks
    assert "paths: ['.github/workflows/checks.yml']" in checks
    flow = (GITHUB/"workflows/audit.yml").read_text()
    assert "pull_request_target:" in flow and "workflows: [checks]" not in flow
    assert "workflows/checks.yml" not in flow and "tools.check --full" not in flow
    assert flow.count("ref: ${{ github.sha }}") == flow.count("actions/checkout@") == 2
    assert "github.event.pull_request.head.sha" in flow and "github.event.pull_request.number" in flow
    assert "workflows: [protected-examples]" in flow
    assert "(needs.scope.outputs.level == 'equivalent') == (github.event_name == 'workflow_run')" in flow
    assert "github.event.workflow_run.path == '.github/workflows/protected-examples.yml'" in flow
    script = (GITHUB/"setup-governance.sh").read_text()
    assert 'context:"checks"' not in script and 'context:"audit-v2"' in script
    assert 'check_name=checks' not in script


def test_equivalence_keeps_its_own_read_only_acceptance():
    # 不能把候选交给有权写状态的 pull_request_target 执行。
    samples = (GITHUB/"workflows/protected-examples.yml").read_text()
    assert "  pull_request:" in samples and "paths: [PROTECTED_VERSION]" in samples
    assert "pull_request_target:" not in samples and "write" not in samples
    assert "persist-credentials: false" in samples and "contents: read" in samples
    assert samples.index("if: steps.scope.outputs.compare == 'true'") < samples.index("pip install")
    assert 'cd "$RUNNER_TEMP/base"' in samples and samples.count("evaluator.cli samples") == 2
    assert 'diff -u "$RUNNER_TEMP/before" "$RUNNER_TEMP/after"' in samples
    assert "python3 -m tools.check --full" in samples
