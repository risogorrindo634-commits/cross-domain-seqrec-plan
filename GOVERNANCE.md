# 合并与发布的最小落地

契约 1.3 的角色大多不需要真人（00§4@1.3）。本仓用三个 GitHub 工作流和一次性设置落地，没有需要单独维护的常驻服务。

## 角色映射

| 契约角色 | 落地方式 | 身份 |
| --- | --- | --- |
| 研究负责人 | 你：立项、授权、最终验收；合入 `owner` 级 PR（契约同步、工作流和合并规则） | 你的 GitHub 账号 |
| 独立审计方 | `audit` 工作流：规则取自目标分支，只读 PR 代码不执行，结论写成绑定头提交的评审 | 工作流的 `GITHUB_TOKEN`（github-actions） |
| 受保护组件维护者 | 分支保护 + 自动合并：`checks` 和 `audit` 都通过、批准有效、与主干同步才合入 | GitHub 本身 |
| 外网发布人 | `publish` 工作流：主干每次更新，按该提交生成外网档可信目录，附构建来源证明 | 工作流的 `GITHUB_TOKEN` |
| 独立执行与评测服务 | 现有 `launcher/` 跑在目标机上，三类密钥分给不同系统账号 | 目标机系统账号 |
| 开发会话、RSI 代理 | Agent 会话，只开分支和 PR | 不含管理员权限的凭据 |

合并级别见 AGENTS.md 第七节。判定脚本是 `tools/merge_scope.py`。

## 一次性设置（研究负责人做一次）

前提：本说明所在的 PR 已合入主干，三个工作流已在主干上。下面的命令里，`$REPO` 是 `owner/name`。

**1. 审计用的模型密钥。** 在仓库 Settings → Secrets and variables → Actions 里新建 `ANTHROPIC_API_KEY`。这个密钥只给 `audit` 工作流用，不要放进任何文件。

**2. 允许工作流提交批准评审，默认只读。**

```bash
gh api -X PUT "repos/$REPO/actions/permissions/workflow" -f default_workflow_permissions=read -F can_approve_pull_request_reviews=true
```

**3. 打开自动合并，合并后删除分支。**

```bash
gh api -X PATCH "repos/$REPO" -F allow_auto_merge=true -F delete_branch_on_merge=true
```

**4. 主干分支保护。**

```bash
gh api -X PUT "repos/$REPO/branches/main/protection" --input - <<'JSON'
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
```

这几个设置分别对应契约里的要求：
- `strict`：合并前必须与主干同步，合入结果就是受审内容（00§5.2#7@1.3）。
- `dismiss_stale_reviews`：新提交作废已有批准。
- `require_last_push_approval`：最后一次推送须由推送者以外的人批准，起草者不能自批。
- `enforce_admins: false`：只为让你以管理员身份合入 `owner` 级 PR。

**5. Agent 的凭据不能有管理员权限。** 这是独立性的关键。Agent 会话如果持有管理员权限或能绕过分支保护，上面的设置对它就不起作用。请确认 Agent 用的 GitHub 凭据最多只有 `contents: write` 和 `pull-requests: write`，没有 `administration`，也不在分支保护的绕过名单里。

**6. 执行端的密钥分离（在目标机上）。** 00§4 要求签批密钥、回执密钥和评测数据不落在同一个执行身份上。

| 系统账号 | 能读 | 用途 |
| --- | --- | --- |
| `panel-issue` | 签批密钥 | 运行 `launcher.intake` 签发授权 |
| `panel-exec` | 回执密钥、获批的面板视图 | 运行 `launcher.service` 执行任务、签发回执 |
| `panel-eval` | 独立标签库、登记目录 | 运行 `panel-eval compare` 判定 |

三个账号互相读不到对方的密钥文件，Agent 的账号一个都读不到。具体挂载和权限见 [M9-SERVICE.md](M9-SERVICE.md)。

## 核对一次

设置完成后，按下面四步各验一次，之后不用再管：

1. 开一个只改文档的 PR：`checks` 和 `audit` 都应通过，审计机器人批准后自动合入。
2. 开一个改 `contracts/` 或 `.github/` 的 PR：`audit` 应给出"由研究负责人合入"的评审并失败，不能自动合入。
3. 在一个已获批准的 PR 上再推一个提交：原批准应被作废，`audit` 重新运行。
4. 主干更新后，`publish` 的运行记录里应有 `trusted-<提交>` 构件和来源证明；本地用 `gh attestation verify` 能验过。

## 已知限制

- **审计机器人是模型读代码。** 它可能看漏，也可能被候选代码里的文字诱导。缓解措施有三条：测试由 `checks` 在没有密钥的环境里如实运行；审计规则取自目标分支；拿不准时按证据不足处理。高风险改动（授权、计量、判定）仍建议你在最终验收时抽查。
- **受保护改动一律全量审计。** 1.3 允许的轻量级还没有等价性闸门。
- **外网档以外的发布不在这里。** 回网档仍由内网发布（00§5.1）。
- **`launcher/` 还没拆出信任内核**（AGENTS.md 第八节）。
