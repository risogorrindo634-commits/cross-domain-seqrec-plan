# M9 资源池 v2

资源池使用 v2 调度。新登记的公开 Yambda 五窗训练默认按设备清单执行。旧限额流程仍校验明确的总量和期限。原单轮和 v1 任务按[原版本手册](https://github.com/risogorrindo634-commits/panel-lab/blob/4ff3850/M9-SERVICE.md)在原安装上结算，不能共用余额。研究授权和发布见[治理说明](../../GOVERNANCE.md)。

## 输入和权限

[离线安装](../../DEPLOY.md)后，部署系统固定身份、绝对路径、只读挂载和启动参数。运行端均非特权、断网，密钥至少 32 字节且权限 0600。服务身份可禁止登录，同一职责跨节点复用。只在调度主机运行独立评测。

| 身份 | 可见材料与职责 |
| --- | --- |
| 准备 | [数据方](M9-DATA.md)交付的三个目录。自动冻结，输出草案和复核原件，无密钥 |
| 签发 | 只读复核原件、独立摘要和审批密钥。签发并读回验签，不能访问评测数据 |
| 执行 | 调度、CPU 和卡位共用回执密钥与签名账本。快照只开放视图、清单和覆盖摘要，隐藏完整面板、标签库及原始数据 |
| 评测 | 只读快照及独立标签库，不挂执行账本或任何密钥。按 Linux 对端 UID 接收六份只读预测，复验后调用唯一评测器 |

训练沙箱只挂载获批运行库、代码、对应的投影和必要权重。禁止挂载服务套接字、账本、密钥或完整面板。目标机须实测 bubblewrap 隔离、断网、可见设备、金丝雀和复现。CPU 演练不能替代现场验收。

## 指定设备后连续研究

公开 Yambda 的五窗监督研究在契约 1.5 生效、负责人采纳并通过现场验收后，使用 `m9-intake-devices-v1`。这是受保护准备端的输入。研究者只指定研究范围和可用设备，无需为每组配方填写数字或续期。七窗评测、测试查询和锁定均不从这份清单取得权限。

- 部署端沿用下表的 `source`、五个训练 `anchors`、`paths`、计划与回执密钥摘要、`workers`。第一项是调度 CPU，其余卡位按主机与物理卡号确定。只派给已验收、独占且空闲的卡位。
- 用系统分配的 `series_id` 和上次的 `closing` 取代 `budget`。首次登记的 `closing` 填 `null`，后续由部署端投递上一批独立核账的原件。保持同一编号和控制目录，各批次的 `state` 目录在不同父路径下，以该编号命名。各批使用新 `work` 与 `inbox`，同批恢复沿用原件。
- `template` 只有 `training_only=pwm-yambda-v1`、`round_id`、`memory_bytes`、`site`。单次限时和内存不变。不要传 `max_card_hours` 或 `expires`。每台设备的独占租约仍必须有实际到期时间。准备端按任务数乘以单次最长预留推导旧任务图格式的 `max_card_hours`，它不限制后续批次。
- 每批仍核对已发布版本、精确任务图、配方、独立确认、身份及验收。原采纳范围内的变更由服务绑定当批证据。沿用旧批的回执会被拒绝。已签记录的 `budget.policy=devices-v1` 只表示按设备执行，`budget_id` 用于索引账本。旧限额记录不能删除字段改为此模式。
- 任务图耗尽后执行端返回 `space_exhausted`。核对签名账本、清空在途预留并按下方恢复说明结转。下一项假设经登记后可接续，禁止无新方案重复执行。改变设备、目标、主要对照、冻结数据、受保护实现或环境不得沿用原采纳。

## 限额计划

从已复核提交提取只读计划副本 `git archive "$REVIEWED_COMMIT" 'rsi/*.py' | tar -x -C "$PLANNER"`。准备计划 `SPEC` 和独立审核结果 `REVIEW` 由系统只读投递，文件和祖先归 UID 0 且组与其他人不可写。字段以 [intake](../../launcher/intake.py) 和 [campaign](../../launcher/campaign.py) 为准。

| SPEC 字段 | 取值 |
| --- | --- |
| schema_version | `m9-intake-v2` |
| source | `{"export":"/mnt/batch/export","truth":"/mnt/batch/truth","vault":"/mnt/batch/vault"}`，替换为实际路径 |
| anchors | 按第 11、13、15、17、19、23、27 周排列的锚点名 |
| paths | code、planner、trust、state、inbox、work。state 以 budget_id 命名，执行端独占写入，0700。inbox 由执行端写、宿主只读，work 为空且只读 |
| planner_sha256、key_sha256 | 计划副本相对文件名到文件摘要映射的规范 JSON 摘要、回执密钥字节摘要 |
| template | round_id、max_card_hours、expires（UTC 秒）、memory_bytes、site。site 含 runtime、bwrap、bwrap_sha256、dev、proc、env、seconds |
| budget | budget_id、rounds、trials、card_hours、cards、prior_rounds、prior_trials、prior_card_hours、prior_queries、goal_sha256、classes_sha256。按授权和累计账目填写 |
| workers | 每项含 host、slot、acceptance、lease。第一项是调度主机 CPU，slot 为 `"cpu"`、lease 为 null。每机最多一个 CPU，另有至少一个物理卡位，证明及租约路径各自独立 |

## 只用训练窗的监督研究

[用户状态演化第二轮](../pwm/bridge.md)使用 v2 的专用范围。普通跨期研究保持原有七窗流程，两者的签批、登记、输出及账本不得互换。

1. 在 `template` 中显式指定 `"training_only": "pwm-yambda-v1"`。只列五个训练锚点，依次截至 11、13、15、17、19 周。准备端只读已复核的训练投影、覆盖证据和清单。交付清单可沿用七窗的公开摘要，但后两窗不开放，禁止读取其视图。仍填实际 `truth` 和 `vault` 的拒读检查路径，核对来源、权限与真实目录身份，不能以空目录代替。准备、签发、执行账号均不可读或遍历。快照只冻结五个训练视图，`truth_sha256` 必须为空对象。
2. 运行 `python3 -B -m doc.pwm.pilot --recipes "$PWD/recipes"` 复算提案。独立复核目标、全部配方与历史消耗。草案可同时省略 `goal_sha256` 和 `classes_sha256`，准备端按已核验计划自动填入两项。只提供一项或提供错误值会拒绝。复核或负责人采纳与签发绑定完整草案，[执行端](../../launcher/pwm_training.py)再按签批复算，不再把种子、模型数量和配方摘要抄进启动器。当前提案为 9 组 × 3 种子，共 27 次训练。首轮 21 次的登记只适用于原计划，`--initial` 仅供复算。每项单卡、超时不超过 7,200 秒。每项按时限加一秒预留。只在有限额时核对剩余卡时。授权不从配置、日志或已结束研究推导。跨版本结转保留原预算编号和历史。
3. 保持下述准备、独立复核、签发、登记、租约、验收和调度流程。只启动 `run_m9_worker --schedule` 与逐卡的 `run_m9_worker --slot "$SLOT"`。CPU 负责调度，不能领取训练。禁止启动评测服务或指定评测参数。缺少真实交付、适用的复核或采纳依据、目标机验收中的任何一项均拒绝执行。
4. 核对单写调度机、共享盘的原子硬链接与替换。不同主机同时追加一个文件时，本机锁不能保证安全。每项使用独立的 `registry/<fingerprint>/trials.jsonl` 和 `recipes/<fingerprint>.json`。按同一预算的签名账本核对所有分支及失败尝试。恢复时保留未结算、取消和拒绝记录。故障不得按未启动处理。
5. 单轮容得下时一次排完。分轮时按模型整组安排配对种子，调度端在同一授权内自动登记和接续，重启沿用原账。每份 `round-<序号>.json` 只回传本轮的 `m9-pwm-pilot-feedback-v1`。跨轮核对同种子读序、训练人群、末轮诊断、成本和谱系。穷尽清单即停，不依成绩追加任务、登记正式结论或晋级。任何判定仍须另走既有唯一评测器。回退时停止新派发，保留已登记和在途账目，禁止用旧程序继续同一新图。

### 单人阶段

[00§5.3](../../contracts/00_constitution.md#53-单人阶段的外网正式发布) 仅适用于上述五窗。部署端根据研究负责人对最终交付的确认，核对本人身份、精确合入树、现场验收、数据来源、授权原件和冻结结果。在原 `--review` 位置由系统只读投递一份规范 JSON 对象加换行。记录由部署端生成，使用者无需手填，无需新增密钥或启动审计服务。

| 内容 | 字段 |
| --- | --- |
| 类型、负责人和采纳时间 | `schema_version=m9-owner-yambda-v1`、`owner_id`（平台数字身份）、`accepted_at`（UTC 秒） |
| 版本与验收原件 | `base`、`commit`、`tree`、`contract_set`、`env_id`、`protected_sha256`、`evidence_sha256` |
| 冻结与授权范围 | `catalog_sha256`、`draft_sha256`。后者覆盖实际五窗任务、允许的变更、资源、账户路径及适用的到期时间 |

准备端核对正式安装记录中的完整提交、环境、受保护包、数据清单及草案，复算后保留 `owner-adoption.json` 并返回 `owner_adopted`。签发端重新读取系统原件并逐字比对。只有投递方有权确认身份及原始证据，草案、留档和短提交前缀均不能单独授权。常规复核原件保持原格式。恢复独立审计时停止按该采纳发新任务，保留在途和历史账目。

## 自动冻结、签批与启动

由监督进程在对应身份下运行各命令。以下简写只接受部署方固定的入口和参数。`WAIT` 是等待缺失材料的秒数。坏件立即拒绝。准备端和签发端分别独占新建的 DELIVERY 与 ISSUED，父目录不可写，受限读组可用 2750，发布文件为 0440。

```bash
run_m9_service() {
  "$PYTHON" -IB -c 'import sys, importlib; sys.path.insert(0,sys.argv.pop(1)); sys.exit(importlib.import_module("launcher."+sys.argv.pop(1)).main())' "$CODE" "$@"
}

run_m9_service intake --spec "$SPEC" --review "$REVIEW" --out "$DELIVERY" --wait-seconds "$WAIT"
run_m9_service intake --draft "$DELIVERY/reviewed.json" --review "$REVIEW" \
  --authority "$ISSUER_KEY" --out "$ISSUED" --wait-seconds "$WAIT"
```

准备端发布 `freeze.json` 和 `draft.json`。常规流程由独立审计任务核对来源、对应范围的窗口、授权和摘要后投递 REVIEW，内容为草案规范 JSON 字节（不含末尾 LF）的 SHA-256 小写十六进制加 LF。禁止自动回填起草端自报的摘要。卡位离线不阻塞签发。

签发成功后，部署端核对签发结果，将审批原件的系统只读副本作为 VERIFIED_COPY，按预算编号唯一登记。控制目录只有系统端可写，所有节点读取一致的历史与 `active`。同版恢复无需重新登记。

```bash
python3 -m tools.mandate --directory "$BUDGET_DIR" --approval "$VERIFIED_COPY"
```

下列评测和 CPU 工作进程命令只用于普通跨期研究。评测套接字放在按预算编号固定的持久目录，评测账号独占写入，组仅允许执行账号连接。评测端在同目录按问题写入 `query-*.json` 独立计数，重启、换机或升级须保留，重复查询拒绝执行。调度端和评测端共用原审批摘要。各执行进程按所在节点选用一条命令，现场单独预检可追加 `--preflight`。

```bash
approval="$ISSUED/approval.json"
active="$BUDGET_DIR/active"
run_m9_service judge --approval "$approval" --authority "$active" --issuer-uid "$ISSUER_UID" \
  --exec-uid "$EXEC_UID" --eval-socket "$EVAL_SOCKET" --wait-seconds "$WAIT"

run_m9_worker() {
  run_m9_service service --approval "$approval" --authority "$active" --issuer-uid "$ISSUER_UID" \
    --key "$RECORD_KEY" --wait-seconds "$WAIT" "$@"
}
run_m9_worker --schedule --eval-uid "$EVAL_UID" --eval-socket "$EVAL_SOCKET"
run_m9_worker --cpu
run_m9_worker --slot "$SLOT"
```

## 运行与恢复

- 调度主机单写。各节点同路径、时钟同步，共享盘需支持跨机一致读、排他硬链接、原子改名和目录 fsync。验收证明由系统端按 [station](../../launcher/campaign.py) 投递规范 JSON 加 LF，绑定主机、设备、安装和配置。改变这些条件时重新验收。
- CPU 不要租约。卡位由设备管理方核对独占、进程和利用率，运行 `python3 -IB tools/slot_check.py --proc "$PROC" --slot "$SLOT"` 验证映射。租约含 host、slot、exclusive=true、mapping_checked=true、expires 和 authorization_sha256，有效期覆盖任务。卡忙自动退避，不抢占。启动状态不明时保留预留，不自动重发。
- 查看 `inbox/round-N.json`。跨轮用 summary 和签名账本核账，不能累加重复引用的树任务。异常时保留原件，同版按原命令和有效授权恢复。断链、缺失或不确定的执行结果须先独立核账。
- 跨版本先停旧服务，在原调度机用 `--close` 清账。独立部署端核对签名、快照、零未决和累计用量，将原件通过 `tools.mandate --closing "$CLOSING"` 结转。跨机先全部加 `--stage` 预写，摘要一致后去掉该参数，先工作端后调度端提交。失联或不一致则停止切换。
