# M9 独立执行与评测

首选[自动冻结、签批与启动](#自动冻结签批与启动)，连续执行可设一轮或多轮。原单轮工作目录仍按[运行与交接](#运行与交接)处理。新签批和执行程序须配套部署，在途任务沿用原版本。宿主不接触密钥、完整面板或标签库。开发结果不自动晋级。

## 账号和安装

在同一受审的 1.3 外网安装上配置以下独立非特权账号。服务由部署方固定参数启动。每个身份仅挂载所需文件，密钥至少 32 字节，权限 0600 或更严。UID、路径、环境和只读挂载由部署系统提供，不能由研究进程指定。

| 身份 | 允许访问 | 输出 |
| --- | --- | --- |
| 准备端 `launcher.intake` | 三路准备材料、批准范围、验收与独立复核材料，不持密钥 | 快照、草案与复核过的原件 |
| 签发端 `launcher.issuer` | 只读草案、独立复核摘要和唯一的审批 HMAC 密钥 | `approval.json` 与验签回执 `verified.json` |
| 执行端 `launcher.service` | 签发原件和回执、投影、回执密钥、设备租约、执行账本 | 已验签的预测和读取记录摘要、签名结算 |
| 评测端 `launcher.judge` | 签发原件和回执、七窗投影、两期完整面板和独立库，不持密钥 | 独立预检状态与成功的配对结果 |

只向执行端开放快照中的 `views`、`catalog.json` 和 `evidence.json`。在执行和签发账号的挂载命名空间隐藏 `truth`、`vault` 及原始数据。评测端与执行端在每台机器上用本地 Unix 套接字连接，双方按 Linux 内核提供的 UID 验证身份，训练沙箱不挂载套接字。评测端不挂载执行账本。执行端核验父链、签名、截止期与登记副本，传递六个只读预测文件描述符、文件摘要和核验结果。评测端复查预测字节、名单和冻结数据，用唯一评测器判定。缺少独立端就停发，不回退为同进程评测。

## 部署前提

1. 按[部署说明](../../DEPLOY.md)安装正式包，核验可信附件、解释器和受审版本。[RC4 记录](../../cross-review/2026-12-18-m9-rc4.md)仅供历史复查，当前版本须独立复核与目标机验收。
2. 调度器按预算核账并独占获准卡位。原单轮接口仅限首次独占一个物理槽位，不能复制或清空状态目录、复用已耗额度。
3. 从已复核提交提取独立的计划副本。该目录只能含 rsi 顶层 Python 源码，拒绝字节码、二进制扩展、链接和可写文件。它与宿主检出、发布代码包分别放置。只允许保护端加载经过批准摘要核对的副本。

```bash
git archive "$REVIEWED_COMMIT" 'rsi/*.py' | tar -x -C "$PLANNER"
```

4. 数据方按[首轮准备说明](M9-DATA.md)交付 01§5、§8 的只读投影，完整开发面板与标签库分开存放。训练视图只含 train 监督，推理视图只含当期名单及特征。模型侧 meta 的任务只含名称和时间边界。旧的混合标签面板或直接复用旧导出物不适用。完整面板带 test_labels 登记项，独立库每期只有 test_labels.parquet。服务对名单按用户 ID 核验，评测器对非空测试标签逐行核验，再调用原有校验和判定实现。
5. 在目标 Linux 上独立验收 bubblewrap、用户和网络命名空间、设备节点与 CANN。服务本身也须在断网环境内。运行库只读白名单应精确到已核对的解释器、系统库和厂商库，不能含用户目录、额外数据、套接字、嵌套敏感挂载或密钥。用不含业务秘密的反例验证子进程看不到宿主进程、密钥、标签库、其他卡、其他视图及登记目录。缺隔离器或不兼容时停止，不切回普通启动器。

### 目标节点预检

RC2 对 bubblewrap 0.4.1 使用空环境启动和显式 `--setenv`，固定 `USER=m9-worker` 供 PyTorch 解析缓存路径。无需挂载宿主账号表。运行库白名单要包含实际动态加载器、解释器与必要的系统依赖。单独调用 `Sandbox.command` 只生成参数，服务执行必须使用 `Sandbox.run`，由它清空环境并关闭继承的描述符。

申请资源时同时核对计算进程、设备分配和驱动命名空间归属。即使计算利用率为零，其他容器独占的卡也不能分配给新沙箱。若驱动返回资源占用或沙箱可见卡数不为一，停止本次上卡流程，保留拒绝证据，等待调度方交付可独占的设备。禁止抢占容器、打开全局设备共享或用宿主机测试代替隔离验收。详见 [RC2 验收报告](../../cross-review/2026-12-18-m9-rc2.md)。

RC3 的 `site.slot` 仍为物理卡号，只挂载对应的一个计算节点及公共管理节点。目标驱动在单卡挂载命名空间内重新编号，故 `ASCEND_RT_VISIBLE_DEVICES=0` 指向唯一的逻辑卡。上线前应从宿主的驱动命名空间表核实该逻辑卡对应批准的物理卡，同时确认计算进程落在指定卡。若不匹配，停止部署。开发验收见 [RC3 复测报告](../../cross-review/2026-12-18-m9-rc3.md)。

### 首轮预检和独占设备

[RC4 复核记录](../../cross-review/2026-12-18-m9-rc4.md)列出受审代码、验证范围和失败反例。正式运行前，按下面的入口先加 `--preflight`。它仍然要求有效的正式审批、独立可信副本和现场验收文件。使用同一份审批和三个空目录 `state`、`inbox`、`work`。服务可以读 `work`，不能写。

1. 依次核对五个训练投影、两个推理投影、两期完整开发面板和两个独立标签目录。首轮使用 346 列、12 周历史、4 周目标和第 11 周冻结的同一份曲目向量。训练末周依次为 11、13、15、17、19，推理末周为 23、27。相同结构的指纹允许跨期复用，每期身份由清单和视图回执分别绑定。
2. 对推理期从完整面板抽取白名单字段，与推理投影逐项核对，包括标签时间边界和可用期。特征分片和名单须同名、内容相同，完整面板另有 `labels.parquet`。完整面板与独立标签库使用独立普通文件，禁止硬链接和符号链接。预检仅对测试标签文件核对存在性、大小与冻结摘要。查询登记后，评测器复验并核对真实标签。
3. 空沙箱依次检查 CPU 运行库和单卡上下文。子进程只得到只读运行库、代码和临时输出，不挂载业务视图、权重、计划副本或凭据。CPU 不得暴露昇腾设备。单卡须只有获批计算节点和三个管理节点，逻辑 0 可实际分配张量，型号和 CANN 与受审核环境相符。超时、回执缺失或不一致均中止。
4. 预检成功返回 `state=preflight_passed` 和 `training_authorized=false`。它不投递额度、不登记问题、不运行训练或预测。首次投递和两阶段新登记前都会重新检查设备。重放已完成阶段无需再次做设备探针。预检也会短暂使用设备，必须在调度方批准的独占窗口内执行。

预检失败时入口返回非零退出码。参数已解析的预检异常在标准输出给出 `state=blocked` 和失败类别，标准错误只供受保护的运维端诊断。材料不齐时先更正交付，设备不符时先核对宿主进程、容器分配和驱动命名空间。现场验收是当时的记录，不能保证以后不被外部调度中断。超时或中断后先核对有无预留、查询及已启动记录，禁止通过删除账本重试。

## 批准文件与摘要

单轮草案使用 UTF-8 规范 JSON 加 LF，签发前不含 signature。独立审计端确认草案摘要后，与连续研究共用下方签发和评测命令。原单轮包含五个训练窗和两个判定窗，共 30 次训练、18 次预测和 6 次比较。

| 字段 | 来源 |
| --- | --- |
| schema_version | m9-independent-first-v1 |
| version、env_id、protected_version、protected_sha256 | 正式安装版本号、环境锁文件摘要、维护者版本号、受保护清单文件摘要。验收专用包拒绝 |
| round_id、study_sha256、max_card_hours | 依据同一提交、已批准视图和卡时，以 rsi.study.build 不含 VQ、不传 reports 的输出为准 |
| expires、memory_bytes | 到期 UTC Unix 秒整数、单卡实测总字节数。按 90% 核查峰值 |
| key_sha256、planner_sha256、acceptance_sha256 | 记录密钥原字节摘要、计划副本相对文件名到文件摘要映射的规范 JSON 摘要、验收文件原字节摘要 |
| truth_sha256 | 仅含两个开发锚点名。每值为对象的规范 JSON 摘要，其中 panel 取 panel_io.views.manifest(完整面板目录)，vault 取 launcher.core.tree_digests(独立标签目录) |
| paths | code、planner、trust、evidence、catalog、views、truth、vault、state、inbox、work、acceptance，均为互不包含的绝对规范路径。truth 和 vault 指向各自数据集目录，下一级是锚点 |
| site | runtime 为只读运行库路径数组，bwrap 和 bwrap_sha256 指定隔离程序和文件摘要，dev 与 proc 为标准设备和进程挂载点，slot 为物理卡号整数，seconds 为单任务秒数上限，env 只接受 launcher/sandbox.py 所列的库、工具包与线程设置 |
| signature | 审批方签名。投递的 authorization_sha256 绑定含签名的完整对象 |

验收文件只含 env_id、protected_sha256、study_sha256、exclusive_slot 和值为 true 的 isolation、canaries、reproducibility。由验收方根据实测结果生成，保留原始证据。服务核对签批摘要与范围，不自行把这些布尔值当作已执行现场验收。

## 运行与交接

state 为专用持久目录，服务账号所有、0700。inbox 由该账号独占写入，推荐 2750，宿主通过组只读访问，父目录也须对宿主只读。两个目录的父目录均不可由服务账号写入。work 是固定请求投递目录，服务只有读取权限。宿主默认私有工作区的请求应由部署层原字节原子复制到 work，授予服务组只读权限；不得共享宿主账本或其他工作文件。目录、挂载点和祖先由部署方固定。

由受保护监督进程以审核过的固定参数调用以下入口。CODE 指向具体版本目录，PYTHON 指向配套安装的虚拟环境解释器。

在空工作区先执行以下预检。预检成功且已进入正式调度窗口后，由同一监督进程去掉 `--preflight` 推进。参数来源和访问权限保持一致。

```bash
"$PYTHON" -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from launcher.service import main; sys.exit(main())' \
  "$CODE" --approval "$ISSUED/approval.json" --proof "$ISSUED/verified.json" \
  --issuer-uid "$ISSUER_UID" --eval-socket "$EVAL_SOCKET" --eval-uid "$EVAL_UID" \
  --key "$RECORD_KEY" --preflight
```

| 调用时已有的请求 | 服务动作 | 宿主动作 |
| --- | --- | --- |
| 无 | 正式预检、核验审批和范围，投递 allocation.json | 按 [交接命令](../../M9-START.md) 生成 tune.json |
| tune.json | 逐字节核对重建请求，登记调参图，投递 tune-response.json | 只依赖训练留出汇总生成 study.json |
| 两份请求 | 核对原件、登记完整问题后执行余下任务，再投递 study-response.json | 核账并生成 draft_checked 草稿 |

宿主请求只是意图。服务只使用自身重建的配方、任务、挂载和命令。查询、预留、结算及阶段响应的签名原件只保存在 state。轮询应检查返回 JSON 的 state，blocked 也是失败。启动前异常可能只返回非零退出码。重复调用只核对原件，不能用于重新计费。阶段开始后中断或响应丢失时保留预留、失败记录、启动日志及只读原件，停止调用，由独立方核账。无法证明未启动的任务不能自动释放额度。回退仅撤下该服务入口，保留登记资料，不要切换在跑实验的版本。

## 连续开发研究（独立审批 m9-campaign-v1）

此入口由独立开发会话起草，涉及受保护执行与预算，须经独立复核、维护者采纳、`publish` 工作流发布（[治理说明](../../GOVERNANCE.md)）。保留首轮 v1 接口。两种审批不能共用状态目录，已有单轮批准不能转成常设批准。没有安装守护进程，也不改变运行中的服务。

### 审批与资源

按上文的规范 JSON 和独立签名方式制作新审批，顶层仅有下表字段。审批签名覆盖策略、所有节点、时限和累计额度。计划副本需包含 `rsi/continuous.py`，以审批固定的摘要为准。

| 字段 | 内容 |
| --- | --- |
| schema_version | m9-campaign-v1 |
| signature、key_sha256、planner_sha256 | 沿用上文独立验签定义。同一预算下的执行进程共用审批与回执密钥，签发和评测端均不可读回执密钥 |
| paths | 同首轮，去掉 acceptance。各节点规范路径一致。state 末级目录名为 budget_id。work 保留为空且只读，服务内部自行重建下一轮，无需宿主生成请求 |
| template | 上文首轮对象中的 version、env_id、protected_version、protected_sha256、round_id、study_sha256、max_card_hours、expires、memory_bytes、truth_sha256 和 site。site 去掉 slot。max_card_hours 为每轮上限，expires 是整份常设预算的截止时间 |
| budget | budget_id、rounds、trials、card_hours、cards、prior_trials、prior_card_hours、prior_queries。总次数包含 CPU 训练，卡时包括训练和预测。前三项历史消耗由审批端核账后填入 prior 字段，含共享开发人群、时期的其他分支和人工查询，不能重复授权余额 |
| workers | 非空数组。各项只含 host（本机 nodename）、slot（物理号）、acceptance（验收文件绝对路径）、acceptance_sha256、lease（外部只读独占租约绝对路径）。同主机不得重复卡位 |

上限为 20 轮、160 卡时、16 张空闲卡。实际用更小的获批额度。首轮 24 次 CPU 选树加 6 次单网训练，之后每轮 6 次单网训练。无历史开销且跑满 20 轮时共 144 次训练，另有 246 次预测和 120 次逐期查询。预算编号、总试验次数、截止时间均由研究负责人写入授权（03§4.2@1.2）。旧试验消耗需要先对账。旧单轮任务继续执行时不得重复分配同一额度。

每个获批物理槽位由外部调度器独占整个运行窗口。租约为独立账号只读提供的 JSON 对象，字段仅含 host、slot、exclusive（true）、expires（与审批一致）、authorization_sha256（含签名的审批对象摘要）。申请前核实驱动归属，无法保证独占就不要投递。服务再核对租约、npu-smi 进程、利用率与沙箱映射。卡忙时拒绝上卡，无抢占、容器变更或自动换卡。

### 运行与恢复

所有节点须共享同一个受保护 state 和 inbox、同一安装与数据路径、同步时钟和一致的身份权限。每个预算编号由发布方分配唯一的持久目录和独立回执密钥，禁止另建第二份目录、并发签发同号预算或回滚文件。共享文件系统须实测跨主机 flock 排他性、硬链接、原子替换、fsync 和读写一致性。禁止使用只在单机生效的文件锁或不支持锁的共享盘。为每个进程另设 CPU、内存限制，防止并发树搜索挤占其他工作。

对每个获批空闲卡位在独立服务账号下先执行以下命令。通过预检后去掉 `--preflight` 运行，每个槽位一个长驻进程。预检不登记、不启动研究。无需为后续轮次逐次调用。执行器以两秒间隔等待依赖。跨主机只通过共享文件领取任务，不开放网络监听。

```bash
"$PYTHON" -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from launcher.service import main; sys.exit(main())' \
  "$CODE" --approval "$ISSUED/approval.json" --proof "$ISSUED/verified.json" \
  --issuer-uid "$ISSUER_UID" --eval-socket "$EVAL_SOCKET" --eval-uid "$EVAL_UID" \
  --key "$RECORD_KEY" --slot "$SLOT" --preflight
```

- 每次领取前检查签名账本、轮次、试验次数、到期时间、并发、单轮及累计卡时。每个 NPU 任务按超时秒数加一秒预留。启动器实测计费。失败占名额。超时或回执异常停发，已运行任务仍可结算。未结算预留保留，超过任务时限加 300 秒停止发新任务，禁止自动重试。不得删除锁文件来恢复。
- `campaign.lock` 同时保存签名追加链，`campaign.json` 为最后签名快照。任务图、预留、结算、问题和反馈各有独立原件。断链、回滚或写入中断须由独立方复核。每轮向 inbox 投递 `round-N.json`。packet.usage 表示完整比较图所引用的资源，包含复用的 CPU 任务，跨轮累计读取 summary 和账本，禁止对 packet.usage 直接相加。
- 首轮固定训练侧获选树。后续复用验签后的树权重和预测。按两期两种树对照中最低的 evaluator 报告 ΔAUC 选择开发父候选，同步改变两臂一个参数，保留有无 MoE 的消融。变更范围仅为宽度、丢弃率、学习率、层数、权重衰减和轮数。训练不接收树分数。逐期反馈供探索，不能替代独立锁定判定。
- 最弱项严格大于 0.200、基线后连续五轮未刷新最佳值、轮数或资源用尽、无剩余配方时停止。任何硬闸门异常须查看 blocked 或非零退出码，核对未结算任务。没有自动晋级、修改审批、追加预算或提交代码的入口。

## 自动冻结、签批与启动

由监督进程在各自身份下启动以下四个入口，同一授权内无需按轮次、阶段或卡位再次确认。`WAIT` 为等待材料的正整数秒数。材料齐备立即推进，坏件直接拒绝，等待超时或已登记任务异常不自动重发。

### 输入和权限

- 由部署方固定准备服务的参数。配置文件和独立确认文件采用系统账号只读投递，文件及祖先目录归 UID 0 且组和其他人不可写，不能放在共享临时目录。业务进程不使用 root。该约定是本实现的投递方式。复核人无需持有 root 凭据。
- `DELIVERY` 和 `ISSUED` 分别由准备、签发账号独占写入，采用独立的新目录，父目录不可由对应账号写入。可用 2750 和受限读组，发布文件为 0440。签发账号只读挂载 `reviewed.json` 与 `REVIEW`，签发目录对消费端只读。执行端和评测端从指定签发 UID 的只读目录核对审批及其规范字节摘要。禁止传递审批密钥副本。
- 按[准备手册](M9-DATA.md)交付三个独立只读目录。`source` 填入下方对象，使用部署端实际绝对路径。`anchors` 按第 11、13、15、17、19、23、27 周排列。冻结端直接读取 `coverage.json`、`catalog.json` 和 `views/`，从两期完整面板重建投影并与交付清单核对。面板保留 1.1 数据版本。旧的单路径 `source` 仍接受 `evidence.json`、`panel/` 和 `vault/` 布局。

```json
{"export": "/mnt/batch/export", "truth": "/mnt/batch/truth", "vault": "/mnt/batch/vault"}
```

- 所有路径使用绝对规范路径。建议在源端只读挂载同一版本，避免准备期间换批次。发布后复验已有快照，不从变化的源重写它。新数据必须分配新的输出和审批路径。

### 准备计划

部署方由批准的范围填充一次计划。以下为完整字段，严格拒绝多余项。除注明的差异外沿用上文常设审批。

| 字段 | 值或来源 |
| --- | --- |
| schema_version | m9-intake-v1 |
| source、anchors | 面板输入根目录，以及按 11、13、15、17、19、23、27 周顺序排列的锚点名数组 |
| paths | 仅 code、planner、trust、state、inbox、work。冻结路径由服务生成 |
| planner_sha256、key_sha256 | 受审计划副本摘要、执行端记录密钥摘要 |
| budget | 常设审批的完整预算对象，含历史占用、编号和试验总数 |
| template | 仅 round_id、max_card_hours、expires、memory_bytes 和 site。site 仅 runtime、bwrap、bwrap_sha256、dev、proc、env、seconds |
| workers | 每项仅 host、slot、acceptance、lease。验收材料及租约均由独立方投递 |

### 自动接续

准备端先冻结七窗并发出 `freeze.json`。设备验收任务独立投递本批次各卡材料，准备端再输出 `draft.json`。独立审计任务核验真实来源、窗口、授权范围和摘要后，在受控位置投递 `REVIEW`，内容为草案规范字节（不含末尾 LF）的 SHA-256 小写十六进制加一个 LF。不能把准备进程的输出自动回填成独立确认。

```bash
"$PYTHON" -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from launcher.intake import main; sys.exit(main())' \
  "$CODE" --spec "$SPEC" --review "$REVIEW" --out "$DELIVERY" --wait-seconds "$WAIT"
```

签发端等待复核原件，复查 `REVIEW` 并签名，读回验签后原子投递 `verified.json`。调度器按 `authorization_sha256` 投递租约。以下命令用于常设审批，旧单轮接口将 `--draft` 指向已独立复核的无签名草案。

```bash
"$PYTHON" -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from launcher.issuer import main; sys.exit(main())' \
  "$CODE" --draft "$DELIVERY/reviewed.json" --review "$REVIEW" --authority "$ISSUER_KEY" \
  --out "$ISSUED" --wait-seconds "$WAIT"
```

每台执行节点启动一个评测进程。套接字位于评测账号独占写入的本机运行目录，组仅允许执行账号连接。授权到期退出。不同授权使用不同目录。

```bash
"$PYTHON" -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from launcher.judge import main; sys.exit(main())' \
  "$CODE" --approval "$ISSUED/approval.json" --proof "$ISSUED/verified.json" \
  --issuer-uid "$ISSUER_UID" --eval-socket "$EVAL_SOCKET" --exec-uid "$EXEC_UID" --wait-seconds "$WAIT"
```

执行端每个获批槽位一个工作进程，等待验签回执、评测端与独占租约。仅做现场验收时追加 `--preflight`。

```bash
"$PYTHON" -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from launcher.service import main; sys.exit(main())' \
  "$CODE" --approval "$ISSUED/approval.json" --proof "$ISSUED/verified.json" \
  --issuer-uid "$ISSUER_UID" --eval-socket "$EVAL_SOCKET" --eval-uid "$EVAL_UID" \
  --key "$RECORD_KEY" --slot "$SLOT" --wait-seconds "$WAIT"
```
