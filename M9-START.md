# M9 启动与验收

使用[契约集 1.3](contracts/README.md)。本机演练只运行合成数据。正式开发按以下顺序执行，真实锁定查询、自动晋级和融合搜索尚未开放。

1. [离线部署](DEPLOY.md)并完成[正式预检](#独立安装与正式预检)。
2. 数据方按[七窗准备手册](doc/operations/M9-DATA.md)生成开发视图和独立标签库。
3. 按[执行手册](doc/operations/M9-SERVICE.md#自动冻结签批与启动)自动冻结并接续授权内的轮次。[单轮交接](#同一轮材料到达后自动接续)供原单轮接口使用。
4. 核对[开发反馈](#将整轮开发汇总写成可复核草稿)。研究授权和最终采纳见[治理说明](GOVERNANCE.md)。

## 能验证什么

* 开发机可以在独立工作区跑两次提议、训练、推理、双期判定和反馈。每次只改一个模型因子。首轮关闭线性捷径，两期都通过时下一轮减少数值分段，其他情况优先检查归一化收缩。
* 启动前检查合成正例、证据不足、候选截止期越界、违规读取、缺少回填声明和同种子复现。训练与推理经 `launcher`，判定经 `evaluator.cli compare`。每次都重训两臂的三个同号种子，每个模型在两个后续锚点推理。完整面板仅传给评测器。
* 正式预检核对实际环境、独立只读发布副本和安装记录。成功时仍返回 `training_authorized=false`。缺少附件、版本无法探测、锁不匹配、清单不一致或目录可写时，命令退出码为 2。
* 本地演练入口只执行 `supervised`、`synthetic`、`cpu` 的组合。无真实面板、锁定令牌、独立登记服务或在线晋级权限。公开样例中的试验次数上限与 NPU 卡时审批相互独立。

## 无训练空跑

在干净的开发检出和纯 CPU 环境运行。只需一个独立空目录即可核对合成反例、单因素提议、计划冻结、两期评测和回传。

```bash
base="$(mktemp -d)"
python3 -m rsi.cli rehearse --base "$(cd "$base" && pwd -P)"
```

空跑将候选提议的摘要写入 `preview.json`。评测器只比较由合成历史特征生成的固定算例。结果在 `returns/fixture/`，标记 `proposal_evaluated=false`、`registrable=false`、`training_authorized=false`。不调用训练或推理，不产生调度账本、密钥或可领取的计划。两期算例单独计数。复现性显示 `not_run`，须另跑下方含训练的演练。已有的 `round --dry-run` 用于冻结可继续执行的计划，仍会运行包含训练复现的金丝雀。

## 开发机首次演练

在干净的仓库根目录运行。使用安装了模型依赖的纯 CPU 环境，确保 Git 可用。一条命令跑完：

```bash
base="$(mktemp -d)"
python3 -m rsi.cli drill --base "$(cd "$base" && pwd -P)"
```

`--base` 须在代码目录之外，不存在或为空。命令在其下建 `work/` 与 `records/`，依次做演练、草稿核对和状态汇总，输出里给出看板路径。默认用 `rsi/policy.example.json`、两步。它与下面的分步命令走同一套核对，只开放合成、受监督、CPU 的组合。

需要逐步观察时，工作目录与账本同样位于代码目录之外，使用未被占用的规范路径，不跟随目录链接，每条命令都显式传入策略。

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

## 合成演练的分步执行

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
* 每次按整张实验卡预留对照、候选和所有配对种子。每个种子有一次训练和每个判定期一次独立推理。按各进程的超时上限预留占卡时长，按启动器实际回执逐项结算。CPU 计为零 NPU 卡时。推理失败仍计已占用的卡时，试验次数只按已启动的训练累计。回执不齐时停机待核，禁止按零成本再次发令。
* 从已分配的槽中按完成事件补位。每个槽同时最多执行一次训练及其后续推理，领取顺序和返回顺序按冻结的任务清单，完成速度不改变模型、种子和对照。此处不做物理设备的发现或授权。
* 未完成结算、缺回执、签名或前提失败、同种子漂移、基础设施错误率超限、连续跨期分歧都会阻止盲目续跑。先查看 `status`，再由宿主核对原始启动器记录和日志。已领取的卡使用原 `run_id` 查账。不得删除账本或反复提交以获取新判定。
* 同一轮不允许变更策略。跨轮沿用同一账本和工作目录才能保留父链与查询历史。候选指纹含实际交付源码、计算后端、输入、初始权重、配方、对照和种子，不使用卡片名称去重。

## 回传与复核

每个完成双期判定的开发计划自动生成 `$RECORDS/returns/<card_id>/`。目录含两份评测器聚合结果及 `manifest.json`。清单绑定问题、计划、运行、逐种子签名记录摘要、计次、文件长度和内容摘要。原始凭据、密钥、模型、标签、逐用户分数、路径和堆栈不随目录回传。开发回传永远不可登记，保留在同一安全域（00§6、03§5.1、07§3.1）。

在同一代码版本和工作区可按原计划重新核对本轮。若完整原始证据仍在、回传目录尚未生成，可执行 `seal` 从头生成目录。已有目录逐字节核对，缺件、链接、多余文件或摘要漂移一律拒绝，不能覆盖。命令不会重跑训练或查询评测器。`stamp` 同时核对新版回执对应的回传目录和分析草稿，只读复核。

```bash
python3 -m rsi.cli seal --policy "$POLICY" --work-root "$WORK" --ledger-root "$RECORDS"
python3 -m rsi.cli stamp --policy "$POLICY" --work-root "$WORK" --ledger-root "$RECORDS"
```

## 一次批准多轮额度

按 03§4.2@1.2，研究负责人在同一份策略的 `budget` 内写明 `budget_id`、`max_card_hours`、`max_trials` 和 `expires_on`（`YYYY-MM-DD`，按 UTC 当日结束）。保留原有的 `soft_fraction`。仅旧版合成演练的单轮策略不带编号和到期日，不允许用命令行更改轮次。两种授权的合并计数、原子预留和停发规则相同。

将获批的常设策略放在代码目录外的一个专用持久目录。每次只换轮次编号，无需复制策略、另建账本或重新批准额度。以下示例只运行内置合成任务。

```bash
python3 -m rsi.cli round  --policy "$POLICY" --round-id first
python3 -m rsi.cli round  --policy "$POLICY" --round-id second
python3 -m rsi.cli status --policy "$POLICY" --round-id second
```

工作目录默认在策略旁的 `work/`，账本固定在同级 `records/`。看板中的 `allowance` 合并同一预算编号下所有轮次的已启动、预留与剩余额度。上限和到期日不能逐轮修改。额度不足以容纳整张实验卡、已到收尾线或已过期时停止新试验，已启动任务仍可结算。一次性 `drill` 拒绝常设预算。外部卡仍须核对计划摘要。

开发策略模板的 `gates.no_progress_trials` 取 M9 §7.2 的初始值 45。每张卡按原定种子与时期执行完再检查。只计实际启动的训练，包括对照与失败。沿父链合并时按试验去重。只有同一问题所有判定期的评测凭证均通过，才清零该分支的连续无进展计数。预算、累计成本、历史查询和独立复核要求全部保留。

严格超过上限时，后续提议跳过关闭的分支，不能退回它的祖先自动再开一条线。其他开放末端可继续。状态投影中的 `progress` 列出各已结案卡的计数和关闭标志。旧版受监督 CPU 合成策略仍能复验，缺这一字段时不套用新门槛。真实服务另需在受保护账本内对所有发令路径执行同一核验。

开发账本只能在同一目录内合并计数。禁止复制策略到其他目录、删除账本或跨机器各建一份来重置额度。正式多机执行须由独立登记服务统一预留与结算。常设预算只覆盖获批范围，不授予锁定评测、晋级或回网权限。

## 独立安装与正式预检

先按[离线部署](DEPLOY.md)安装两包。编排器在部署包之外运行。从编排器所在目录启动，使用配套环境中的解释器，`$CODE` 指向实际版本目录。发布方在独立只读位置提供可信清单。部署者先验签并验证归档摘要，再隔离代码、密钥、登记目录与数据访问，关闭网络。

```bash
"$PYTHON" -EsB -m rsi.cli preflight --formal --code-root "$CODE" --trust-root "$TRUSTED"
```

编排器先在宿主检查安装标记、代码文件集与摘要、解释器和两包的锁。发布包还要核对三份独立只读附件及整个代码目录的只读权限，再执行目标包的严格环境自检。省略 `--formal` 不会放宽发布包核验。核对安装记录不能代替安装前的归档验签和部署账号的只读保护。

计划中的源码摘要绑定交付范围内的 Python 文件，按实际字节计算。打包器与宿主共用文件筛选规则。仅用于演练的 `tools/m9_fixture.py`、编排器和未晋级配方留在宿主。配方、契约、发布清单和环境锁分别核验。旧检出若已把演练器计入源码摘要，保留旧记录，使用目标版本重新生成草案并核对编号，禁止改写已登记问题。

开发包复核时只传 `--code-root "$CODE"`。实际执行时给各条命令传入同一版本目录和解释器。源码仓库、开发锁、测试代签、评测签名与正式审批分别承担不同职责。未签发的检出、缺少可信副本或不一致的正式发布均不得切换成开发模式继续判定。

## 真实搜索之前

| 依赖 | 必须核实的事项 |
| --- | --- |
| 00§4–5、03§2 | 发布方审批的锁和两份清单，受保护组件版本，实际 NPU、CANN 与依赖闭包，独立复核和对应验收 |
| 01§5–9、03§1.1 | 经独立审计后冻结的数据与视图、标签投影、密钥和登记目录隔离、无网络、运行账号对非授权资料不可读 |
| 02§5–6、04§1 | 正式问题预登记、固定的两条强树对照、独立判定期和受控锁定期。科研挑战使用纯单网，不做融合 |
| 03§4.1–4.2 | 研究负责人授权中登记总卡时、实测单卡容量与复现性、计费与失败回收、跨轮共享人群查询历史 |
| 04§4 | 已证实可跨期外推的筛选条件和获批权限。快筛默认关闭。保管人独立控制锁定批次 |

旧面板的输入版本由元数据决定，报告里的 `contract_target` 仅说明代码面向的接口。合成视图和旧版面板仍需正式适配器的版本及字段审查。CANN 版本须由当前进程的后端、工具包和运行时一致报出，缺项或冲突时拒绝有卡发布。受保护代码变更需要走 00§5.2。

M8 的脚本、原始配置和专用测试保留在归档标签 [m8-original](https://github.com/risogorrindo634-commits/panel-lab/tree/m8-original)，对应提交 `3eeea2c363d1e2059dc0739187750c1222899c9f`。历史命令使用标签里的 `rsi/`，与当前主干的编排器分开，产物只供复现。编排器、自动生成的配方、测试密钥和结果都不进入模型交付包。

在仓库外指定空目录 `$ARCHIVE`，无需切换当前工作分支。

```bash
git fetch origin tag m8-original
test "$(git rev-parse 'm8-original^{commit}')" = 3eeea2c363d1e2059dc0739187750c1222899c9f
mkdir "$ARCHIVE"
git archive m8-original | tar -xf - -C "$ARCHIVE"
(cd "$ARCHIVE" && python3 -m pytest tests/ --require-full-suite)
```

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

## 在提议前核对经验与冲突

```bash
python3 -m rsi.priors
```

命令只输出 JSON。按 [06](contracts/06_lessons.md) 的原编号列出 23 项经验。第七节的四个暂缓方向没有条目号，用主题名区分。另列[历史开发分析](doc/2026-12-17阶段总结.md)中的保留、拆分和暂缓方向。具体数值及旧口径由历史导入工具按快照核对。开发分析不能取得正式证据资格。

提议器按实际因素选择引用。合成卡核对因素、冲突、理由和引用，删除或调换引用会在训练前被拒绝。分群专家仍使用同一份输入和主标签，经验表降低其后续搜索优先级。既有分析同时改动了分群和多任务，因此保留单因素复核，并在首轮草案和 VQ 矩阵里写清理由。监督对照单列辅助标签的适用范围。改变输入表示的提议须说明信息变化。已登记的对照和执行顺序不受排序建议影响。

[04§1](contracts/04_research_contract.md) 的挑战目标只写入问题。经验中的跨期波动和同类方案增益量级都不用于计算判定门槛。新增经验条目不会增加可执行因素、修改预算或开启快筛。新草案的来源信息参与摘要，原草案用生成它的版本复核，不在原路径上覆盖。

## 核验首轮开发窗口

Yambda-5B 首轮保留五个训练窗，用 32 个完整周覆盖两次时间外判定。运行 `python3 -m rsi.windows --evidence "$summary"`，其中 `$summary` 指向数据方提供的 JSON。字段如下。

| 字段 | 含义 |
| --- | --- |
| `dataset`、`task`、`data_version` | 固定 `yambda_5b`、`drop_50` 和数据方提供的非空版本 |
| `complete_weeks` | 从 0 到 31 顺序列出本问题的完整周整数，不含额外时期 |
| `available_at` | 逐窗以末周的字符串为键，值为全部训练监督实际最晚可用周。无延迟示例为 `{"11":15,"13":17,"15":19,"17":21,"19":23}` |
| `negatives_observable` | 数据方已核实所有任务窗口中负例均可观察到窗口结束，布尔值必须为真 |

核验输出两次判定的历史与标签边界、计划和摘要指纹。第 23 周末可使用同周已揭晓的监督。延迟到第 24 周或缺失任何一周都拒绝。若另立三窗问题，显式传 `--profile three`，清单仅列 0–27 周，训练末周为 11、13、15，判定末周为 19、23。工具只检查声明的一致性，不探测额外数据，也不签发授权。视图、来源、签名和独立确认须分别核实，详见[实验方案](doc/design/面板格式实验方案.md#yambda-首轮开发窗口)。

## 首轮研究草案

在宿主上运行 `python3 -m rsi.first_round`。它把已有决定写成可重验的输入。预算参数照录研究负责人已经批准的授权上限，未签名的命令行参数不能给调度端授权。受保护组件仍须核对签名、发布来源和累计用量。这里的每一步都只生成 `draft`，不会触发训练、评测或晋级。

```bash
python3 -m rsi.first_round --round-id "$ROUND_ID" --max-card-hours "$HOURS" \
  --code-root "$CODE" --out "$WORK/draft.json"
```

首轮主候选为 `joint_E`，最小消融为 `joint_J`。程序检查二者只相差 `moe`，均从头训练，固定 `drop_50` 主标签。五个训练窗使用相同的训练用户切分，J1、J2 使用同一份模型。种子为 17、29、43。对冻结强树、同输入强树分别请求 strict「更高」。每个时期的绝对 ΔAUC 均须严格大于 0.200，并另需独立锁定确认。任何一个开发窗口失败都不追加种子或平移时间窗。

本次提议把四组树特征各配 31、63 两档叶数，其他参数取对应树配方。每种组合跑三个同号种子，共 24 次 CPU 训练。按第 19 周训练窗的同一留出集合上已报的三种子平均验证 AUC 取最大，平分按预登记顺序。训练次数全部入账。选定和冻结参数之后才能登记比较问题，判定期与锁定期不参与调参。两种对照完全同输入、同监督和同调参流程时，可由受保护端核验后复用签名产物，但保留两个问题。

准备端交付下列材料时，按已有输入推进，无需手填模型结果。

| 输入 | 内容 |
| --- | --- |
| `--evidence` | 上节的开发覆盖摘要。未提供时只生成窗口与调参方案 |
| `--catalog` 和 `--views` | 准备端的开发清单及隔离视图根目录，两者一起使用。清单含 `evidence_sha256` 和按时间升序的 `views`。每行提供 `anchor`、`feature_end`、`role`、`view_sha256`、`eval_users_sha256`。前五项视图角色为 `train`，名单摘要为 null。后两项为 `inference`，应评 ID 摘要单独给宿主，禁止写入模型的投影元数据。可用方案中的 A01、R13、R15、R17、A02、J1、J2（或 A03），也可用 W 加对应末周 |
| `--trials` | 保护端导出的训练留出汇总。顶层含已绑定视图的 `proposal_sha256`、`split=train_holdout`、`anchor_end=19`、`validation_sha256`、`trials`。每行含 `arm`、`seed`、`run_id`、`record_sha256`、`recipe_sha256`、`population_sha256`、`validation_sha256`、`val_auc`。缺项、重复、跨方案、换人群或掺入额外指标均拒绝 |

```bash
python3 -m rsi.first_round --round-id "$ROUND_ID" --max-card-hours "$HOURS" \
  --code-root "$CODE" --evidence "$COVERAGE" --catalog "$CATALOG" --views "$VIEWS" \
  --out "$WORK/search.json"
python3 -m rsi.first_round --round-id "$ROUND_ID" --max-card-hours "$HOURS" \
  --code-root "$CODE" --evidence "$COVERAGE" --catalog "$CATALOG" --views "$VIEWS" \
  --trials "$TRIALS" --out "$WORK/requests.json"
```

搜索计划固定后，选参程序只消费训练侧汇总。目录核对不打开监督表，不读取逐用户预测或判定结果。视图摘要取准备端回执的规范 JSON 摘要。准备端和启动器负责校验标签原件、覆盖资格与签名，登记服务核对 24 份训练记录及失败、重试历史。同一批回执到达次序不同，问题标识不变。原路径只允许逐字节相同的输出。

## VQ 监督和路由消融

按 M9 §10 单独生成待登记的实验矩阵。它和首轮 `joint_E` / `joint_J` 有独立的问题与配方，不追加到任何已批准的预算。生成时传入空目录或新目录。复核命令从同一个基线独立重建全部文件，拒绝缺项、多余内容和字节变化。

```bash
python3 -m rsi.space --reference recipes/joint_VQ.json --profile historical --out "$DRAFT"
python3 -m rsi.space --reference recipes/joint_VQ.json --profile historical --verify "$DRAFT"
```

| 排布 | 训练末周 | 判定末周 | 说明 |
| --- | --- | --- | --- |
| `historical` | 11、13、15 | 19、27 | 沿用 A02、A03 开发时点，需 32 个完整周 |
| `three` | 11、13、15 | 19、23 | 缩短到 28 周的独立问题 |
| `five` | 11、13、15、17、19 | 23、27 | 与首轮五窗的时间排布相同 |

三个排布都可由 `rsi.windows --profile` 检查覆盖摘要。矩阵输出到 `matrix.json`，六份配方写到该目录下的 `recipes/auto/`。分别在单任务、四任务、十一任务下开关四专家路由，并在路由固定时将两种辅助监督分别与单任务比较。每个排布共七组对照，固定三个同号种子，计划 18 次单网训练和 36 次推理。第二个判定窗复用第一个判定窗的同批权重。十一任务包含阈值区间损失，结果只解释整套监督变化。

配方中显式给出 `model.repertoire_train_ends`。旧版未指定该字段时保持原来的三窗协议。新配方要求准备端把训练视图投影到各自申请的任务，按原定可用期发布监督，各臂的特征、主标签和主任务人群保持一致。原版受保护组件的 346 列面板仅登记到 A02。更新的锚点仍须由维护者登记并冻结，脚本不扩大发布范围。比较摘要仅标识设计，不能代替正式的问题、来源、应评清单或签名。该矩阵不训练、不授予调度权限，不产生强树挑战结论。

### 冻结不同监督组合的输入草案

```bash
python3 -m rsi.projections --reference recipes/joint_VQ.json --profile five \
  --evidence "$EVIDENCE" --catalog "$VQ_CATALOG" --views "$VQ_VIEWS" --out "$VQ_INPUTS"
```

`--evidence` 对应同一排布的开发覆盖摘要。准备端在首轮清单每行增加按配方顺序排列的 `tasks` 列表。按时间排列各期，每个训练窗依次放 1、4、11 项监督，两个推理窗都只给主任务。五窗共 17 份视图，三窗共 11 份。目录名依次为锚点、`tasks4-锚点`、`tasks11-锚点`，推理目录为锚点。这里只接受上表时间对应的 A01、R13、R15、R17、A02、J1、A03 或 J2，路径由程序推导。各文件独立，无链接。

程序先核对整份清单的范围，再核对回执、实际特征文件、主任务定义、十二周 346 列和第 11 周冻结的曲目坐标。每份视图有独立回执，同一锚点的三份投影还要有相同输入摘要。主任务预测四周，`silent_1w` 预测一周，本排布的标签按窗末揭晓。程序不打开标签表，不核实其中的逐行值。准备端另须保证主标签逐行相等，启动器须核对挂载和训练报告，评测器须核对来源链。草案不能代替这些证据。

## 从首轮问题生成可复核的任务清单

授权开发视图就绪后，宿主可用一条命令输出已知的训练任务。使用与首轮草案相同的七视图开发清单。以下命令可重复执行，`--verify` 从原始输入重建并逐字节比对。

```bash
python3 -m rsi.study --round-id "$ROUND" --max-card-hours "$CAP" \
  --evidence "$EVIDENCE" --views "$VIEWS" --catalog "$CATALOG" --out "$SEARCH"
python3 -m rsi.study --round-id "$ROUND" --max-card-hours "$CAP" \
  --evidence "$EVIDENCE" --views "$VIEWS" --catalog "$CATALOG" --trials "$TRAIN_REPORTS" --out "$STUDY"
python3 -m rsi.study --round-id "$ROUND" --max-card-hours "$CAP" \
  --evidence "$EVIDENCE" --views "$VIEWS" --catalog "$CATALOG" --trials "$TRAIN_REPORTS" --out "$STUDY" --verify
```

| 已有输入 | 累计训练 | 累计推理 | 判定请求 |
| --- | --- | --- | --- |
| 只给开发覆盖摘要和视图 | 24 次训练侧树搜索 | 0 | 0 |
| 补齐 24 份训练侧回执的汇总 | 24 次树、6 次单网 | 6 次树、12 次单网 | 6 次 |
| 同时预登记 VQ 消融 | 24 次树、24 次单网 | 6 次树、48 次单网 | 20 次 |

只有已批准范围含消融时才在三条命令都加 `--include-vq` 并使用同一份五窗 17 视图清单。表中计数不含独立的复现、金丝雀、失败与重试。实际消耗按启动器及合并后的受保护账本另核。变更消融范围会改变 `study_sha256`。补齐同一次调参的回执会改变 `graph_sha256`，`study_sha256` 和既有调参任务指纹保持不变。

每个推理请求只引用同种子、同模型的训练指纹。每项比较绑定两边的三对预测、判定期、应评清单和问题，两个时间窗复用同一权重。两棵树须经独立核验可以复用时，才可按表共用调参和推理产物。保护端在选参后分别登记两个问题。图中的任务是累计清单，不能重新发出已完成的调参任务。调度端还要核对独立发布、权限、范围摘要、问题登记、已执行任务及全部预算。该命令没有设备、签名、查询或执行权限。

## 同一轮材料到达后自动接续

独立端应先按[首轮预检和独占设备](doc/operations/M9-SERVICE.md#首轮预检和独占设备)用正式审批执行一次 `--preflight`。这一步不创建 `allocation.json`。首次投递由独立端按相同参数去掉 `--preflight` 执行，宿主从收到额度开始接续。

`rsi.handoff` 是宿主和独立登记服务之间的一种文件接口。使用它时，服务一次读取已有的整轮批准与冻结范围。服务投递 `allocation.json` 后，可由宿主一次调用等待两次回执，无需逐卡、逐种子、逐阶段重复确认。这里不接收密钥或任意命令，不启动训练子进程。由服务核对授权、历史额度、实际空闲设备、金丝雀、物理隔离和预登记，独立执行训练、推理和评测。

```bash
"$PYTHON" -EsB -m rsi.handoff --code-root "$CODE" --trust-root "$TRUSTED" \
  --inbox "$INBOX" --work-root "$WORK" --ledger-root "$RECORDS" \
  --evidence "$EVIDENCE" --catalog "$CATALOG" --views "$VIEWS" \
  --wait-seconds 3600
```

示例给调参和整轮回执共用一小时的等待时间。宿主在前台等待，收到文件才重新执行完整预检和阶段核验。等待到期会返回 `timed_out=true` 及 `awaiting_tune` 或 `awaiting_study`，保留已发请求，可用原目录和相同参数继续。等待时长不改变卡时、授权有效期、已启动任务或服务端的超时策略。文件校验本身可以在期限之后完成。省略该选项或设为零时仍按单步执行。失败响应或材料错误立即停止。后续独立授权的一轮也支持此选项，不能用它跨轮。

前提是离线安装的 1.3 外网包与独立可信附件通过正式预检。上文的覆盖摘要和开发投影清单保持不变。投递目录及其父目录由独立账号控制，对宿主只读。部署者还须保护挂载点和上层目录。文件摘要只能发现内容变化，独立服务在投递前负责核验批准和签名，宿主回传的请求不具备执行权限。

| 独立服务投递 | 宿主处理与本轮状态 |
| --- | --- |
| `allocation.json` | 从既有授权取得轮次和卡时，用批准范围重建调参清单。生成 `$WORK/tune.json`，返回 `awaiting_tune` |
| `tune-response.json` | 校验 24 份训练留出记录，复用训练指纹，按事先规则选树并构造两期问题。生成 `$WORK/study.json`，返回 `awaiting_study` |
| `study-response.json` | 核对环境、范围、逐项来源和计费，含所有未入围树。保存原始汇总、六节草稿并复核，返回 `draft_checked` |

`allocation.json` 使用 `schema_version=m9-allocation-v1`。字段为 `round_id`、`scope`（仅 `development` 或 `synthetic`）、`authorization_sha256`（已有批准的摘要）、`study_sha256`（选树前即冻结的范围）、`include_vq`、`max_card_hours`、`version`、`env_id`、`protected_version` 和 `protected_sha256`（受保护包清单文件的 SHA-256）。标有测试用途的验收包只能走合成范围。总额度和授权不得因换工作目录或接续阶段而重置。

请求使用 `m9-intent-v1`，以 `request_sha256` 为幂等键。服务必须核对原批准、整个任务图和前序响应，按轮次和指纹去重，第二阶段不重训第一阶段已完成的树。响应包含 `schema_version=m9-response-v1`、`request_sha256`、`code`、`payload` 和 `payload_sha256`。后者取规范 JSON 加一个换行后的文件字节 SHA-256。`DONE` 时，两次负载依次为 `rsi.first_round --trials` 接收的训练留出汇总和 `rsi.notes --packet` 接收的反馈。失败时只返回固定状态，负载为 `null`。服务原子投递并保留原件。不得在原位置改写授权、失败或成功回执。

重复调用只接受相同内容，丢失或变化的回执会中止接续。工作区和账本都不替代受保护服务的登记。[单轮接口](doc/operations/M9-SERVICE.md) 仅覆盖一次性首轮七视图，须通过独立发布与现场验收后部署。签发或启动权限不能由本接口、测试包、可写收件目录或普通检出取得。没有真实材料时继续用上文的合成演练。

### 可选的双树挑战报告

逐期“更高”与 [04§1](contracts/04_research_contract.md) 的挑战目标是两个问题。即使每个开发期都判为更高，只要某一期对任一强树的种子平均 ΔAUC 恰好为 0.200，也没有超过目标。点估计和各配对区间分别展示。严禁从格式化后的均值、某个种子或区间下界推断挑战结果。

独立服务可在整轮成功时投递 `m9-response-v2`。保留原请求、`code=DONE`、原开发汇总和 `payload_sha256`，同一响应另附 `challenge` 与 `challenge_sha256`。摘要取对象的规范 JSON 加一个换行后的 SHA-256。服务应当先核验原问题、判定、配对和签名，再一次性投递。调参和失败响应只接受原版。原版整轮回传继续生成原草稿，返回 `challenge.status=not_reported`，没有挑战结论。

| `challenge` 的内容 | 来源与约束 |
| --- | --- |
| `schema_version`、`profile`、`scope` | `m9-challenge-v1`，限 `external` 档，同一 `synthetic` 或 `development` 范围 |
| `packet_sha256`、`registration_sha256`、`evaluation_sha256` | 原开发文件摘要、同一登记摘要和独立评测汇总原件摘要。原件和密钥留在受保护服务 |
| `candidates` | 用登记的主候选名称索引，完整保留 `development`、`conclusion`、`references`、`missed`、`mathematically_unreachable`。每个缺口只列 `reference`、`anchor`。三个字段 `independent_confirmation`、`registrable`、`promoted` 均为 `false` |
| 每个候选的 `references` | `frozen` 与 `same_input` 各有评测器原有的合并 `verdict` 和两期 `periods`。即使两条问题引用相同树，也要保留两个问题及各自的回执 |
| 每个时期 | `anchor`、`request_sha256`、`result_sha256`、与开发汇总逐字段一致的 `judgement`，以及 `mean_reference_auc`、`std_candidate_auc`、`std_reference_auc`、`std_d_auc` 和 `pairs`。三项配对各含 `seed`、`d_auc`、`d_ap`、`ci_auc` |

核对成功后，`rsi.handoff` 在工作目录保存 `challenge.json`，并返回 `challenge.status=reported`、证据摘要、各候选的开发状态、结论与缺口。重新接续会复核原投递与本地副本。宿主仅核对摘要、种子、区间形状和来源一致性，不复算指标或合并判定。缺乏独立确认时不能返回正式成功。报告不增加预算、调度、查询或晋级权限。

## 将整轮开发汇总写成可复核草稿

`rsi.notes` 接收上节选树完成后的累计清单，以及受保护端在核验问题、启动器签名、所有父模型和逐期判定后导出的最小汇总。由独立渠道取得汇总**原始文件字节**的 SHA-256。以下命令只核对一致性，签名验证留在保护端。

```bash
python3 -m rsi.notes --graph "$STUDY" --packet "$FEEDBACK" \
  --packet-sha256 "$APPROVED_DIGEST" --ledger-root "$RECORDS"
python3 -m rsi.notes --graph "$STUDY" --packet "$FEEDBACK" \
  --packet-sha256 "$APPROVED_DIGEST" --ledger-root "$RECORDS" --verify
```

汇总版本为 `m9-feedback-v1`，只接收 external 档的合成验收或开发反馈。每份汇总只覆盖一份任务清单。具体字段可参考[合成回传样例构造](tests/test_m9_feedback.py)。不可在汇总中加入原始标签、预测值、用户明细、路径、日志、私钥或锁定反馈。

| 字段 | 来源与含义 |
| --- | --- |
| `scope`、`profile`、`written` | 分别为 synthetic 或 development、external、记录日期。另有 schema_version、env_id 和 protected_sha256 |
| `graph_sha256`、`study_sha256`、`registration_sha256` | 完整任务清单、事前范围和独立登记的摘要 |
| `jobs` | 按 fingerprint 与清单一一对应。给出本次 record_sha256、训练父记录 parent_sha256、退出码 exit_code 和 card_hours。首轮训练无父记录 |
| `comparisons` | 按 request_sha256 对应每项问题和时期。result_sha256 引用完整判定。predictions 按 candidate、reference 及预先约定的同号种子顺序引用推理记录。judgement 保留评测器的原始未舍入标量、配对数、期望、方向和结论 |
| `usage` | 包含训练、预测、查询总次数与训练和预测各自的卡时。清单外的复现等另给 other_ 前缀的分项，必须能同总数对账。pending 必须为零 |

只对齐全、同一口径的成功记录生成六节草稿。失败、在途和未解决的异常应保存在原账本，不能从汇总中删除以获得通过。草稿在 `notes/`，逐项回传字段在 `comparisons/`，核对摘要最后写入 `views/`。重复调用只补齐同一快照缺少的文件，有内容冲突会拒绝覆盖。`--verify` 只读。源汇总、图和摘要仍需独立保存。这个操作不启动训练、不增加判定查询、不作晋级或达标结论。

## 根据开发反馈提出下一组单网假设

在 `rsi.handoff` 增加 `--next-out "$NEXT"` 后，收到完整回传并复核草稿时会自动创建下一组消融提案。该目录与代码、已有账本、工作区、只读投递目录和输入分别存放。若用新版代码复盘已有的完整证据，也可单独执行下面的命令。

```bash
python3 -m rsi.followup --graph "$STUDY" --packet "$FEEDBACK" \
  --packet-sha256 "$APPROVED_DIGEST" --ledger-root "$RECORDS" \
  --code-root "$CODE" --out "$NEXT"
python3 -m rsi.followup --graph "$STUDY" --packet "$FEEDBACK" \
  --packet-sha256 "$APPROVED_DIGEST" --ledger-root "$RECORDS" \
  --code-root "$CODE" --verify "$NEXT"
```

先核对原图、独立摘要、账目、六节草稿和原配方。只查看已返回的逐期结论，不查询评测器。生成的 `matrix.json` 记录来源、反馈所影响的候选、接收者、时期、人群摘要、问题、停止条件与配方摘要。合成输入只生成合成提案。支持的五窗 VQ 反馈须已记录先验且与当前基准一致。后续假设不获得原轮的额度、正式资格或旧权重。重复执行按原始证据重建并比对，不覆盖已提交矩阵。

| 原来的开发反馈 | 后续选择 |
| --- | --- |
| 只有首轮主候选和最小消融 | 原样保留六个 VQ 组合，仅根据双期路由证据决定先调度哪一组 |
| 已完成 VQ | 十一任务下两期的路由对照均为“通过”时，后续采用专家路由。其他情形先用共享网络，保留不确定性。该选择不表示两者等价 |
| 已完成 VQ 且所选路由的十一任务相对单任务在两期均“通过” | 优先研究首周分支。其余情形优先拆分曲目表示和参数平均。两条线均保留，所有时期和相同种子都纳入 |

扩展计划有九个单网配方，按原监督与路由固定其他因素。完整输入和移除曲目组的输入各有主任务版、多任务版及多任务关闭权重平均版。另三组按[首周分支](recipes/README.md#m9-首周风险分支)逐项核对分布监督、边际化和条件损失。完整七天方案也直接对照多任务基准，这一项只解释整体效果。

代码改变时要匹配重训。311 列视图须实际移除曲目方向、覆盖率和对应的拟合记录，独立核对相同可见列、主任务训练行和应评人群。复听信息仍在，不能宣称通用迁移。对 346 和 311 列分别核对同输入强树。矩阵的训练与推理次数只估计单网全量重训，不含独立树搜索、复现和失败重试。服务核查已有额度与累计账本、明确覆盖范围并登记后才能真正发令。

### 只做两组单网后接续六组 VQ

首轮只测 `joint_E` 和 `joint_J` 时，得到的六臂草案也能交给 `rsi.followup_inputs`。使用下方同一套输入和命令，换用下表列出的准备清单。首轮的 7 份视图必须已经使用相同的 346 列和冻结曲目坐标。补齐 10 份多任务训练投影后，不能更换主标签、留出人群、历史、判定期或应评名单。准备端逐行核验投影，再独立投递清单和文件摘要。

| 字段 | 要求 |
| --- | --- |
| `schema_version`、`scope`、`matrix_sha256` | 分别为 `m9-vq-continuation-catalog-v1`、原回传范围、由此次反馈生成的六臂矩阵的规范 JSON 摘要 |
| `rows_identical`、`same_primary`、`same_auxiliary` | 准备端确认各窗共同历史、训练行和切分一致，主任务与共有辅助标签逐行相同。三项均为布尔值 true |
| `projections` | [已有的 17 份投影清单](#冻结不同监督组合的输入草案)，包括 `evidence_sha256` 和 `views` |

`m9-vq-followup-study-v1` 单列新轮次，按原网格在 346 列训练侧选树。完整清单有 24 次树训练、6 次树推理、18 次单网训练及 36 次单网推理。每期有 7 项监督或路由消融，另将原 VQ 十一任务专家与冻结强树、同输入强树各比较一次，两期共 18 次查询。首轮反馈只决定先测哪种路由，不能从这次的六个结果里补选挑战主候选。两臂的训练与判定不重复列入。重训的树必须独立登记和核验。

若首轮已经完整预登记并完成六组 VQ，直接进入九组方案，不能按本节重做。若分开完成，只有六臂回传完整核验后才可生成九组提案。此时 `--next-out` 必须与前两轮目录分离。该参数只生成提案，不触发新轮次。

### 核对后续单网的可见输入

```bash
python3 -m rsi.followup_inputs --code-root "$CODE" \
  --graph "$STUDY" --packet "$FEEDBACK" --packet-sha256 "$APPROVED_DIGEST" \
  --ledger-root "$RECORDS" --evidence "$EVIDENCE" --views "$VIEWS" \
  --catalog "$NEXT_CATALOG" --catalog-sha256 "$NEXT_CATALOG_DIGEST" --out "$BOUND"
```

将最后一项换成 `--verify "$BOUND"` 可只读复核。宿主从原草稿确定是接续六臂还是九臂，核对独立提供的原回传和新清单两份文件摘要。宿主不读标签。换批次、换期或重做输入需重新立题。

### 核对后续九个单网的可见输入

从完整的五窗消融反馈重新生成九臂计划时，选定路由的 1 项和 11 项监督视图、预测视图与应评人群均须原样保留。

新清单格式为 `m9-followup-catalog-v1`。准备端要先核对 311 列共同历史的物理值、原始顺序、训练和留出划分及主辅任务内容，再按下表出具清单。清单文件的独立摘要由可信渠道提供，宿主不为其签名。

| 字段 | 要求 |
| --- | --- |
| schema_version、scope、matrix_sha256 | 格式标识、与原反馈一致的范围及后续九臂矩阵的规范 JSON 摘要 |
| evidence_sha256、item_sha256 | 开发覆盖摘要及 346 列视图对应的首窗曲目拟合摘要 |
| windows | 按时间排列的 5 个训练窗、2 个推理窗。每个元素提供 anchor、views 及下列核验项 |
| rows_identical、common_columns、same_primary | 共同历史逐行相等，列数 311。主任务及人群一致，两项布尔值均为 true |
| same_auxiliary、eval_users_sha256 | 训练窗为 true 和 null，推理窗为 null 和已核验名单摘要 |
| views | 目录名到视图回执规范摘要的映射，只含本窗所需项 |

每个训练窗有五份视图。以 A01 为例，完整输入为 `A01`、`tasks11-A01` 和 `tasks19-A01`，剥离曲目的输入为 `slim-A01` 和 `slim-tasks11-A01`。每个推理窗仅需两份无标签主任务视图，如 `J1` 和 `slim-J1`。共 29 份，前轮的四项监督视图不参与。新增 8 个七天阈值与七天静默均在第 1 周可用，其余监督仍为 4 周。每份配方只绑定自己的视图。绑定记录只供交接，不能发起训练、重置预算或替代保护端的逐行核验。

### 后续调参与两期回传

在视图核对命令中增加 `--round-id "$NEXT_ROUND" --max-card-hours "$NEXT_LIMIT"` 会固定调参范围，得到上面的六臂草案或下表的九臂 `m9-followup-study-v1` 草案。再加 `--trials "$NEXT_TRIALS" --trials-sha256 "$NEXT_TRIALS_DIGEST"` 生成完整任务。两个阶段分别指定新输出。预算参数用于核对范围，编排器不执行训练。

| 阶段 | 本轮固定的工作 |
| --- | --- |
| 训练侧选参 | 346 和 311 列分别按四个特征族、两项叶数和三个种子拟合，共 48 份回执。两组共用相同的主任务训练人群和训练侧留出。按各自的三种子留出均值选树，同分按登记顺序 |
| 预测准备 | 九个单网各三种子，共 27 次从头训练。两项强树各复用选参时已有的三个训练记录。两期共 54 次单网推理和 12 次树推理 |
| 预登记问题 | 每期 11 项单网对照。完整与剥离版本的多任务单网分别对照冻结树和同输入树，再增加 4 项。两个角色都引用完整输入树时仍保留两次查询。共 30 次判定 |
| 复核 | 逐条绑定 141 项任务和 30 项判定。复现、额外试验和失败仍由独立服务累计。可见两轮或三轮的查询数仅作局部核对，全分支、历史及人工查询由独立账本归集 |

服务完成历史、实际预算、只读输入和问题核对后，宿主可在同一个交接入口推进。前一轮的 `--graph`、`--packet` 和 `--ledger-root` 在此分别改用以下父轮参数。新回传存入独立目录。

```bash
python3 -m rsi.handoff --code-root "$CODE" --trust-root "$TRUST" \
  --inbox "$NEXT_INBOX" --work-root "$NEXT_WORK" --ledger-root "$NEXT_RECORDS" \
  --evidence "$EVIDENCE" --views "$VIEWS" --catalog "$NEXT_CATALOG" \
  --catalog-sha256 "$NEXT_CATALOG_DIGEST" --parent-graph "$STUDY" \
  --parent-packet "$FEEDBACK" --parent-packet-sha256 "$APPROVED_DIGEST" \
  --parent-ledger "$RECORDS"
```

新投递使用 `m9-followup-allocation-v1`，保留首轮额度快照的全部字段，要求 `include_vq=true`，增加 `parent_packet_sha256` 和 `catalog_sha256`。轮次必须不同，原授权不能自行续用。常设预算仍由服务跨轮扣减。每阶段等待只读投递，成功后保留六节草稿。六臂可增加 `--next-out` 生成九臂草案。九臂到此结束。合成流程与开发流程禁止互换。

按两臂、六臂、九臂分三轮完成时，可见的查询数至少为 6 + 18 + 30 = 54。原始回传摘要、轮次和用量随中间结果保留。超过 50 次的复核发生在提交锁定评测前，不能把这三份摘要当作全部谱系及共享人群的最终总账。

### 核对跨轮冻结树

后续六组或九组单网的原基准是父轮已冻结的 346 列强树。三轮接续时需逐对核验前两轮、后两轮的产物。发出训练侧请求前，编排器比对原网格、主任务视图和种子。收到选参回传时还会比对入选配置、两期推理视图和名单。同输入树可以因 311 列投影单独选参。若完整输入重训的入选配置变了，现有两角色共用原树的方案不再适用，必须停止自动接续。服务应保留原基准，对变化的比较另立问题。

独立服务必须核对实际产物。若按当前重训计划执行，可另外用以下命令比对受保护端在两轮分别提供的摘要。每个输入的摘要均从独立渠道取得。工具没有访问模型、预测文件或标签的入口。

```bash
python3 -m rsi.frozen_control \
  --parent-graph "$STUDY" --parent-packet "$FEEDBACK" --parent-packet-sha256 "$APPROVED_DIGEST" \
  --parent-proof "$OLD_TREE" --parent-proof-sha256 "$OLD_TREE_SHA" \
  --graph "$NEXT_WORK/graph.json" --packet "$NEXT_WORK/packet.json" --packet-sha256 "$NEXT_DIGEST" \
  --proof "$REBUILT_TREE" --proof-sha256 "$REBUILT_TREE_SHA" --out "$CONTROL_CHECK"
```

改用 `--verify "$CONTROL_CHECK"` 可逐字节复验。回执采用 `m9-frozen-replay-v1`，含 `schema_version`、`synthetic`、`registrable=false`、`env_id`、`registration_sha256`、`arm`、`rows`。每个训练或推理任务提供 `job_id`、`record_sha256` 和 `artifact_sha256`，分别绑定原签名启动记录和权重或预测文件。训练另提供 `config_sha256`、`recipe_sha256`、`population_sha256`、`validation_sha256`。两次重训的启动记录不能相同，三个种子的实际权重、配置和两期预测必须分别一致。按 04 §3 直接复用签名结果时，须在独立服务登记复用，不能再次计为重训。摘要一致性复核不签发资格。

## 训练侧的独立树对照

按 02 §7 和 04 §2–3，树和单网各自经启动器运行。树配方仍然走原有的训练和推理入口，单次只拟合一组超参数。示例 [逐期历史](recipes/tree_history.json) 和 [历史加统计量](recipes/tree_statistics.json) 都接受按时间递增的多个训练窗。单窗须显式设 `joint=false`。示例参数只用于说明配置格式，选定强树需要训练侧的调参记录。

* 训练视图由准备端投影到主任务，监督只取 train。树和单网共用验证哈希、逐窗主标签筛选和清单校验。比较前逐窗核对视图、训练用户、训练行及最末窗留出用户摘要。
* 四个特征族都保留所有逐期数值、类别、在场标志、历史值及其可见性和静态列。统计量版本另加近期四期和全窗的在场期数、均值、均值差与全窗标准差。[合格行为](recipes/tree_qualified.json)在原始历史上增加近四周合格次数、末周次数、近四周和前四周的平滑比值、全窗零次周数。[合并统计](recipes/tree_qualified_statistics.json)同时加上这两组统计量。后两者仅限合格行为列定义明确的十二周桥数据 drop_50。分箱只用拟合行，留出集只在训练侧选参。每种参数组合均需独立计次，先冻结树再登记判定问题。
* 树仅在 CPU 上运行。权重用 safetensors 保存库原生文本的字节，预测核对版本、特征指纹、拟合状态、标签窗口、截止期和权重摘要。训练与预测的独立签名由启动器覆盖。部署方须隔离两类产物并核对 CPU 计费，程序的自报不能代替启动器审计。
* 只有输入、监督和调参流程均一致时，冻结树与同输入树才可复用同一签名结果。单网不得继承或挂载树权重、预测、叶编码、残差或教师信号。开发演练不能登记为正式问题。
