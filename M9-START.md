# M9 受监督启动

本页记录能实际执行的步骤。[M9 设计稿](M9.md)中涉及自动晋级、申请锁定数据、旧版融合目标的设想均受[契约集 1.0](contracts/README.md)约束。

## 能验证什么

* 开发机可以在独立工作区跑两次提议、训练、推理、双期判定和反馈。每次只改一个模型因子。首轮关闭线性捷径，两期都通过时下一轮减少数值分段，其他情况优先检查归一化收缩。
* 启动前检查合成正例、证据不足、候选截止期越界、违规读取、缺少回填声明和同种子复现。训练与推理经 `launcher`，判定经 `evaluator.cli compare`。每次都重训两臂的三个同号种子，每个模型在两个后续锚点推理。完整面板仅传给评测器。
* 正式预检核对实际环境、独立只读发布副本和安装记录。成功时仍返回 `training_authorized=false`。缺少附件、版本无法探测、锁不匹配、清单不一致或目录可写时，命令退出码为 2。
* 现有研究入口只执行 `supervised`、`synthetic`、`cpu` 的组合。无真实面板、锁定令牌、独立登记服务或在线晋级权限。公开样例中的试验次数上限与 NPU 卡时审批相互独立。

## 开发机首次演练

在干净的仓库根目录运行。使用安装了模型依赖的纯 CPU 环境，确保 Git 可用。工作目录与账本必须位于代码目录之外，使用未被占用的规范路径，不跟随目录链接。每次演练都显式传入策略。

```bash
base="$(mktemp -d)"
base="$(cd "$base" && pwd -P)"
python3 -m rsi.cli preflight
python3 -m rsi.cli round --steps 2 --policy rsi/policy.example.json \
  --work-root "$base/work" --ledger-root "$base/records"
python3 -m rsi.cli status --policy rsi/policy.example.json \
  --work-root "$base/work" --ledger-root "$base/records"
python3 -m rsi.cli stamp --policy rsi/policy.example.json \
  --work-root "$base/work" --ledger-root "$base/records"
```

两步正常结束应有 12 次试验训练、24 次无标签推理、4 次逐期比较、2 份草稿，待结算为零。启动前的合成自检单独记录，不计入试验。CPU 显存只报数。评测器可能确认读取签名齐全，宿主仍将开发回执标为不可登记、未晋级。不能从合成比较推断实际 AUC 收益。

## 分步审批和复核

在另一对工作与账本目录执行。内置演练可用 `round --dry-run` 先验证金丝雀并冻结计划。外部输入用 `plan --card "$CARD" --recipe "$RECIPE"`，只接受已声明的三个单因素变化。外部卡必须经过 `run --approve`。批准值取自审阅过的完整计划摘要。

```bash
python3 -m rsi.cli plan --policy "$POLICY" --work-root "$WORK" --ledger-root "$RECORDS"
python3 -m rsi.cli run --approve "$PLAN_SHA256" --policy "$POLICY" \
  --work-root "$WORK" --ledger-root "$RECORDS"
python3 -m rsi.cli views --policy "$POLICY" --work-root "$WORK" --ledger-root "$RECORDS"
```

* `$WORK/cards/` 与 `$WORK/recipes/auto/` 保存冻结的实验卡与规范化配方。训练和推理在不同目录。开发专用随机密钥和合成面板不应分享或入库。
* `$RECORDS/events.jsonl` 在排他锁内追加。问题、依赖、每次预留、启动、结算、评测查询和回执都带摘要。独立的 `head.json` 检测截断。宿主账本用于发现损坏与重复调度，无法替代独立签名的正式登记。
* `$RECORDS/views/human_dashboard.md` 给人阅读。`agent_summary.json` 仅保留聚合反馈和预算状态。`notes/` 的六节草稿用 `stamp` 核对原始判定字节和字段引用。核对通过后仍为草稿。
* 单卡预留同时覆盖对照和候选。未完成结算、缺回执、签名或前提失败、同种子漂移、基础设施错误率超限、连续跨期分歧都会阻止盲目续跑。先查看 `status`，再由宿主核对原始启动器记录和日志。已领取的卡使用原 `run_id` 查账。不得删除账本或反复提交以获取新判定。
* 同一轮不允许变更策略。跨轮沿用同一账本和工作目录才能保留父链与查询历史。候选指纹含实际交付源码、计算后端、输入、初始权重、配方、对照和种子，不使用卡片名称去重。

## 独立安装与正式预检

先按[离线部署](DEPLOY.md)安装两包。编排器在部署包之外运行。从编排器所在目录启动，使用配套环境中的解释器，`$CODE` 指向实际版本目录。发布方在独立只读位置提供可信清单。部署者先验签并验证归档摘要，再隔离代码、密钥、登记目录与数据访问，关闭网络。

```bash
"$PYTHON" -EsB -m rsi.cli preflight --formal --code-root "$CODE" --trust-root "$TRUSTED"
```

开发包复核时只传 `--code-root "$CODE"`。实际执行时给各条命令传入同一版本目录和解释器。源码仓库、开发锁、测试代签、评测签名与正式审批分别承担不同职责。未签发的检出、缺少可信副本或不一致的正式发布均不得切换成开发模式继续判定。

## 真实搜索之前

| 依赖 | 必须核实的事项 |
| --- | --- |
| 00§4–5、03§2 | 发布方审批的锁和两份清单，受保护组件版本，实际 NPU、CANN 与依赖闭包，独立复核和对应验收 |
| 01§5–9、03§1.1 | 维护者冻结的数据与视图、标签投影、密钥和登记目录隔离、无网络、运行账号对非授权资料不可读 |
| 02§5–6、04§1 | 正式问题预登记、固定的两条强树对照、独立判定期和受控锁定期。科研挑战使用纯单网，不做融合 |
| 03§4.1–4.2 | 评审人书面登记整轮卡时、实测单卡容量与复现性、计费与失败回收、跨轮共享人群查询历史 |
| 04§4 | 已证实可跨期外推的筛选条件和获批权限。快筛默认关闭。保管人独立控制锁定批次 |

旧面板的输入版本由元数据决定，报告里的 `contract_target` 仅说明代码面向的接口。合成视图和旧版面板仍需正式适配器的版本及字段审查。现有受保护代码中的 CANN 探测尚未实现，发布附件齐全时也会拒绝正式启动。受保护代码变更需要走 00§5.2。

M8 的历史命令移至 [m8_replay](m8_replay/)。仅用于复现既有分析，不提供正式登记能力。两个外部包、自动生成的配方、测试密钥和结果都不进入模型交付包。

## 导入历史开发证据

先在独立目录冻结历史汇总、训练报告与评测器原始回执，保留原始字节。在导入前从冻结方取得 JSON 清单及其 SHA-256。复核命令只读取清单明列的文件，拒绝未使用项、路径别名、摘要变化、重复及缺失。每个快照使用独立的输出文件。

```bash
python3 -m rsi.seed_history --source-root "$HISTORY" --manifest "$MANIFEST" \
  --manifest-sha256 "$MANIFEST_SHA256" --out "$PRIOR_JSON"
```

使用安装包时与上文一样，显式传入 `--code-root "$CODE"` 并使用配套解释器。清单按 `rsi-history-v1` 组织。字段样例见 [合成回放测试](tests/test_m9_history.py)。

| 字段 | 内容 |
| --- | --- |
| `schema_version`、`snapshot_id` | 格式版本、冻结批次标识 |
| `sources` | 显式输入根内每个 JSON 的相对路径及原字节 SHA-256。历史回执按批次子目录和原相对路径登记 |
| `history` | 含 `task`、`panel`、增量汇总文件 `review`、固定对照文件 `references`、批次到汇总文件的映射 `batches` 和预计配置数 `expected_configs`。只做排序核查时填 `null` |
| `ranks` | 含 `task`、`anchor`、`feature_end`、`reference`、`low` 和 `high`。每一侧声明 `dataset`，`evaluation` 按种子指定已有评测 JSON，`models` 按候选、种子指定训练报告。只导入历史时填 `null` |

同一批内保留全部候选和对照，逐一核对两组人群、三个种子和两档重采样。先验中的两项旧筛选标志沿用冻结汇总，未重新解释为当前决策。历史费用和试验总数无法从这些文件还原。输出与当前轮的成本、问题登记、晋级和锁定查询分离，保留历史复核要求。旧评测文件缺少训练产物签名时，候选名称与训练报告的对应关系依赖冻结清单。摘要只能发现冻结之后的字节变化。

排序诊断逐一比对候选的配方、输入列、训练窗、监督截止期和同号种子。只按评测器已有的单种子标量取序，三种子合计用于比较均值顺序。前 k 名命中率取两侧名单交集大小除以 k，边界并列时留空。Kendall τ-b 保留并列修正。相对对照的一致率排除平局并记录实际分母。跨规模人群可能重叠，跨期外推和短轮次快筛均须另行核验。
