# 研究授权、合并与发布

[00§4](contracts/00_constitution.md)规定研究负责人在立项或改目标、授权或扩额、最终验收时决策。立项与授权可一次完成。独立服务按授权安排轮次、卡位、种子与分轮额度，统一预留和结算，失败也计费。到期、额度不足或完整性失败就停发，保留在途记录。原范围内修复后重新送审。停止服务或不再续发授权即可叫停。

分析定案、锁定前超过 50 次的搜索记录复核、无泄露故障重跑的复核由独立审计方办理。保管人隔离执行锁定确认。开发对照可自动更新，正式晋级仍须独立核实和最终采纳。跨网和生产审批另按 00§6、05§4 办理。

## 代码合并

[路径分级](tools/merge_scope.py)取最严一级。普通和受保护 PR 由提交方在转为待审时用现有身份开启 [GitHub 自动合并](https://docs.github.com/en/pull-requests/how-tos/merge-and-close-pull-requests/automatically-merging-a-pull-request)。可用 `gh pr merge <编号> --auto --merge --match-head-commit <头提交SHA>`。主干变化须同步重审，新提交作废旧批准。

| 级别 | 范围和现行处理 |
| --- | --- |
| ordinary | 普通代码、配方、测试和说明。主干按已审定的范围自动批准。 |
| protected | 受保护包、发布链、预算、环境检查等。变更受保护包时在同一 PR 将 `PROTECTED_VERSION` 加一。主干反例和完整验收通过后，独立审计账号用只读 Codex 核对完整差异。 |
| owner | 契约、工作流、合并规则和 AGENTS.md。负责人处理，须按 00§5.2 逐版复核。候选不能放行自己。 |

[checks](.github/workflows/checks.yml) 无密钥测试。[audit](.github/workflows/audit.yml) 从主干只读复核，独立任务用临时 `GITHUB_TOKEN` 写评审和状态。两者均无代码写权限。GitHub 按分支保护合入，审计拒绝或证据不足时保留 PR。合入不启动研究、不切换在途版本、不授权晋级。

## 一次性配置

1. 保持主干严格同步、必需检查 `checks` 与 `audit`、至少一次批准、新提交作废旧批准及最后推送者以外的批准。开启仓库自动合并和 Actions 提交评审。
2. 仅在限 `main` 分支的环境 `panel-audit` 配置独立 OpenAI 项目的 `AUDIT_OPENAI_KEY`。确认允许将外网代码提交给 [Codex Action](https://developers.openai.com/codex/github-action)，按 API 用量计费。
3. 现场证明复用独立验收服务，仅将其 GitHub 数字 ID 填入仓库变量 `SITE_AUDITOR_ID`。验收服务核对实际权限、隔离、设备、金丝雀及适用的复现或效果要求后，在 PR 头提交写 [commit status](https://docs.github.com/en/rest/commits/statuses#create-a-commit-status)。context 用 `site/<PR号>/<完整基线SHA>`，state 为 `success`，description 为环境锁 SHA-256，target_url 为 HTTPS 验收证据链接。签发、执行、沙箱或评测入口变更强制核对，其他改动由独立审计判定是否需要。CPU 结果不能代替现场证明。并行等待最多 30 分钟，晚到时只重跑失败的回写任务，沿用原审计结果。

## 发布与部署

主干推送触发 [publish](.github/workflows/publish.yml)，按合入提交产生外网可信副本和来源证明。托管机只代表 CPU 环境，昇腾用与目标匹配的 `PUBLISH_RUNNER`。回网档由内网发布。见[部署说明](DEPLOY.md)。

[设置脚本](.github/setup-governance.sh)仅供初始化，重跑会覆盖配置。开发身份不得有管理、写工作流、写状态或绕过保护的权限。

目标机的独立审计任务投递冻结复核摘要，验收任务投递设备验收记录，调度器投递独占租约。这三项可以自动办理。入口见 [M9 启动](M9-START.md)。
