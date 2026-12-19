#!/usr/bin/env bash
# GOVERNANCE.md。仅仓库管理员在治理版本独立复核并合入后运行。不会合 PR 或发布代码。
set -euo pipefail

repo="${1:?用法：bash .github/setup-governance.sh <owner/repo>}"
base_dir="$(cd "$(dirname "$0")" && pwd)"
api="repos/$repo"

# 旧 audit 对受保护改动只做分级。确认线上已换成新实现，禁止单独撤票后沿用旧绿灯。
main="$(gh api "$api/git/ref/heads/main" --jq '.object.sha')"
for path in .github/workflows/audit.yml .github/audit_receipt.py tools/merge_scope.py; do
  test "$(git hash-object "$base_dir/../$path")" = "$(gh api "$api/contents/$path?ref=$main" --jq .sha)" ||
    { echo "00§5.2　主干与受审实现不匹配，未修改设置" >&2; exit 1; }
done

# 必需检查限定为 GitHub Actions 签发，避免其他有写入权的账号提交同名状态。
app="$(gh api "$api/commits/$main/check-runs?check_name=checks" \
  --jq '[.check_runs[] | select(.app.slug == "github-actions") | .app.id] | unique | if length==1 then .[0] else empty end')"
[[ "$app" =~ ^[1-9][0-9]*$ ]]
gh api -X PATCH "$api" -F allow_auto_merge=true -F delete_branch_on_merge=true --silent
gh api -X PUT "$api/branches/main/protection" --input - --silent <<JSON
{
  "required_status_checks": {
    "strict": true,
    "checks": [{"context":"checks","app_id":$app},{"context":"audit-v2","app_id":$app}]
  },
  "enforce_admins": false,
  "required_pull_request_reviews": {
    "required_approving_review_count": 0,
    "dismiss_stale_reviews": true,
    "require_last_push_approval": false
  },
  "restrictions": null,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "required_conversation_resolution": true
}
JSON
gh api -X PUT "$api/actions/permissions/workflow" \
  -f default_workflow_permissions=read -F can_approve_pull_request_reviews=false --silent

gh api "$api/branches/main/protection" | jq -e --argjson app "$app" '
  .required_pull_request_reviews.required_approving_review_count == 0 and
  .required_pull_request_reviews.require_last_push_approval == false and
  .required_status_checks.strict and
  ([.required_status_checks.checks[] | select(.app_id==$app) | .context] | sort) == ["audit-v2","checks"]'
echo "已保留 PR 和两项自动检查，取消强制投票。"
