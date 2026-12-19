#!/usr/bin/env bash
# GOVERNANCE.md。仅仓库管理员在治理版本独立复核并合入后运行。不会合 PR 或发布代码。
set -euo pipefail

repo="${1:?用法：bash .github/setup-governance.sh <owner/repo>}"
base_dir="$(cd "$(dirname "$0")" && pwd)"
api="repos/$repo"

# 旧 audit 对受保护改动只做分级。确认线上已换成新实现，禁止单独撤票后沿用旧绿灯。
main="$(gh api "$api/git/ref/heads/main" --jq '.object.sha')"
for path in .github/setup-governance.sh .github/workflows/{checks,audit,protected-examples}.yml .github/audit_receipt.py tools/merge_scope.py; do
  test "$(git hash-object "$base_dir/../$path")" = "$(gh api "$api/contents/$path?ref=$main" --jq .sha)" ||
    { echo "00§5.2　主干与受审实现不匹配，未修改设置" >&2; exit 1; }
done

# 必需检查限定为 GitHub Actions 签发，避免其他有写入权的账号提交同名状态。
app="$(gh api "$api/commits/$main/check-runs?per_page=100" \
  --jq '[.check_runs[] | select(.app.slug == "github-actions") | .app.id] | unique | if length==1 then .[0] else empty end')"
[[ "$app" =~ ^[1-9][0-9]*$ ]]
# 只更新两组规则，不覆盖仓库原有的限制或其他必需检查。旧审批票最后撤销。
rules="$api/branches/main/protection"
target="$(gh api "$rules" | jq -ce --argjson app "$app" '
  select(.required_pull_request_reviews and .required_conversation_resolution.enabled) |
  .required_status_checks.checks |
  map(select(.context != "checks" and .context != "audit" and .context != "audit-v2")
      | {context,app_id:(.app_id // -1)}) +
  [{context:"audit-v2",app_id:$app}] |
  {strict:true,checks:.}')"
verify_checks() {
  gh api "$rules/required_status_checks" | jq -e --argjson target "$target" '
    .strict and ((.checks | map({context,app_id:(.app_id // -1)}) | sort_by(.context)) ==
                 ($target.checks | sort_by(.context)))' >/dev/null
}
gh api -X PATCH "$rules/required_status_checks" --input - --silent <<< "$target"
verify_checks
gh api -X PUT "$api/actions/permissions/workflow" \
  -f default_workflow_permissions=read -F can_approve_pull_request_reviews=false --silent
gh api "$api/actions/permissions/workflow" | jq -e '
  .default_workflow_permissions == "read" and .can_approve_pull_request_reviews == false' >/dev/null
test "$main" = "$(gh api "$api/git/ref/heads/main" --jq '.object.sha')"
gh api -X PATCH "$rules/required_pull_request_reviews" --input - --silent <<'JSON'
{"required_approving_review_count": 0, "require_last_push_approval": false}
JSON
verify_checks
gh api "$rules/required_pull_request_reviews" | jq -e '
  .required_approving_review_count == 0 and .require_last_push_approval == false' >/dev/null
echo "已取消 checks 合并门禁和强制投票，保留 PR、audit-v2 及其他必需检查。"
