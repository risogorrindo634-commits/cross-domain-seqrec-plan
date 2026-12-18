#!/usr/bin/env bash
# GOVERNANCE.md 的一次性设置，研究负责人在自己的电脑上跑一次。
#
#   bash .github/setup-governance.sh <owner/repo>
#
# 需要已登录、有仓库管理员权限的 gh。脚本只收紧设置，不删除任何东西；可重复运行。
set -euo pipefail

repo="${1:?用法：bash .github/setup-governance.sh <owner/repo>}"

echo "1/3 工作流默认只读，允许提交批准评审"
gh api -X PUT "repos/$repo/actions/permissions/workflow" \
  -f default_workflow_permissions=read -F can_approve_pull_request_reviews=true

echo "2/3 打开自动合并，合并后删除分支"
gh api -X PATCH "repos/$repo" -F allow_auto_merge=true -F delete_branch_on_merge=true --silent

echo "3/3 主干分支保护"
gh api -X PUT "repos/$repo/branches/main/protection" --input - --silent <<'JSON'
{
  "required_status_checks": {"strict": true, "contexts": ["checks", "audit"]},
  "enforce_admins": false,
  "required_pull_request_reviews": {
    "required_approving_review_count": 1,
    "dismiss_stale_reviews": true,
    "require_last_push_approval": true
  },
  "restrictions": null,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "required_conversation_resolution": true
}
JSON

echo "核对："
gh api "repos/$repo/branches/main/protection" \
  --jq '{checks: .required_status_checks.contexts, strict: .required_status_checks.strict,
         stale: .required_pull_request_reviews.dismiss_stale_reviews,
         last_push: .required_pull_request_reviews.require_last_push_approval}'
gh api "repos/$repo" --jq '{allow_auto_merge, delete_branch_on_merge}'
echo "完成。剩下一项要你确认：Agent 用的 GitHub 凭据不能有管理员权限（GOVERNANCE.md 第 5 步）。"
