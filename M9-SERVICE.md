# M9 独立执行服务候选版

新计划见[按需接入与统一调度](#按需接入与统一调度)。以下 v1 操作保留给已签批任务。禁止把现有工作目录、余额或凭据直接迁入候选版本。


首轮手动交接、连续开发研究和[自动冻结、签批与启动](#自动冻结签批与启动)使用不同入口。下述前两段仅适用于原首轮接口。

只处理 1.1 外网正式安装包上的一次开发研究。五个训练窗、两个开发判定窗，单任务 drop_50。八套树配方各三个种子，用最后训练窗留出集选树，复用获选的三个训练产物。两个神经网络各训练三个种子。总计 30 次训练、18 次预测、6 次逐期比较。网络不使用树的分数或权重。

一次调用推进到下一处缺少请求的位置。没有网络监听、任意命令、自动重试或签发审批的入口。输出采用 m9-response-v1。宿主能生成复核草稿，不能由此宣布双树挑战通过。扩展消融、跨轮常设额度、锁定期及晋级均不在此候选范围。

## 部署前提

1. 完成 [RC4 独立复核](cross-review/2026-12-18-m9-rc4.md)。按 [发布说明](DEPLOY.md) 安装正式外网包。维护方核对独立可信附件、安装路径、解释器以及外部计划副本后，才能启动服务。只在受保护账号、干净的服务环境运行。禁止允许宿主选择解释器、入口、导入路径、审批文件或密钥。
2. 运行账号应为专用非特权账号。服务持有两份至少 32 字节、权限 0600 或更严的不同密钥材料。审批使用共享 HMAC 验证密钥，启动器使用单独的记录密钥。审批文件还必须由其他账号在不可替换的只读位置提供。HMAC 验证方也具备计算同一 MAC 的能力，独立审批的信任根包括文件所有权、不可写挂载及受控父目录。
3. 从已复核提交提取独立的计划副本。该目录只能含 rsi 顶层 Python 源码，拒绝字节码、二进制扩展、链接和可写文件。它与宿主检出、发布代码包分别放置。只允许保护端加载经过批准摘要核对的副本。

```bash
git archive "$REVIEWED_COMMIT" 'rsi/*.py' | tar -x -C "$PLANNER"
```

4. 数据方按[首轮准备说明](M9-DATA.md)交付 01§5、§8 的只读投影，完整开发面板与标签库分开存放。训练视图只含 train 监督，推理视图只含当期名单及特征。模型侧 meta 的任务只含名称和时间边界。旧的混合标签面板或直接复用旧导出物不适用。完整面板带 test_labels 登记项，独立库每期只有 test_labels.parquet。服务对名单按用户 ID 核验，评测器对非空测试标签逐行核验，再调用原有校验和判定实现。
5. 调度方在签发前核对历史账、可用预算和卡占用，为整段有效期独占分配一个物理槽位，配置设备访问控制、内存和时间上限。每个任务串行使用一张卡，树任务不挂卡。只接受首次、无其他同轮试验的一次性额度。禁止并发签发另一份同轮批准或克隆、还原、清空状态目录。服务锁只覆盖这份独立持久账本，不能替代集群调度器或跨机共享配额管理。
6. 在目标 Linux 上独立验收 bubblewrap、用户和网络命名空间、设备节点与 CANN。服务本身也须在断网环境内。运行库只读白名单应精确到已核对的解释器、系统库和厂商库，不能含用户目录、额外数据、套接字、嵌套敏感挂载或密钥。用不含业务秘密的反例验证子进程看不到宿主进程、密钥、标签库、其他卡、其他视图及登记目录。缺隔离器或不兼容时停止，不切回普通启动器。

### 目标节点预检

RC2 对 bubblewrap 0.4.1 使用空环境启动和显式 `--setenv`，固定 `USER=m9-worker` 供 PyTorch 解析缓存路径。无需挂载宿主账号表。运行库白名单要包含实际动态加载器、解释器与必要的系统依赖。单独调用 `Sandbox.command` 只生成参数，服务执行必须使用 `Sandbox.run`，由它清空环境并关闭继承的描述符。

申请资源时同时核对计算进程、设备分配和驱动命名空间归属。即使计算利用率为零，其他容器独占的卡也不能分配给新沙箱。若驱动返回资源占用或沙箱可见卡数不为一，停止本次上卡流程，保留拒绝证据，等待调度方交付可独占的设备。禁止抢占容器、打开全局设备共享或用宿主机测试代替隔离验收。详见 [RC2 验收报告](cross-review/2026-12-18-m9-rc2.md)。

RC3 的 `site.slot` 仍为物理卡号，只挂载对应的一个计算节点及公共管理节点。目标驱动在单卡挂载命名空间内重新编号，故 `ASCEND_RT_VISIBLE_DEVICES=0` 指向唯一的逻辑卡。上线前应从宿主的驱动命名空间表核实该逻辑卡对应批准的物理卡，同时确认计算进程落在指定卡。若不匹配，停止部署。开发验收见 [RC3 复测报告](cross-review/2026-12-18-m9-rc3.md)。

### 首轮预检和独占设备

[RC4 复核记录](cross-review/2026-12-18-m9-rc4.md)列出受审代码、验证范围和失败反例。正式运行前，按下面的入口先加 `--preflight`。它仍然要求有效的正式审批、独立可信副本和现场验收文件。使用同一份审批和三个空目录 `state`、`inbox`、`work`。服务可以读 `work`，不能写。

1. 依次核对五个训练投影、两个推理投影、两期完整开发面板和两个独立标签目录。首轮使用 346 列、12 周历史、4 周目标和第 11 周冻结的同一份曲目向量。训练末周依次为 11、13、15、17、19，推理末周为 23、27。相同结构的指纹允许跨期复用，每期身份由清单和视图回执分别绑定。
2. 对推理期从完整面板抽取白名单字段，与推理投影逐项核对，包括标签时间边界和可用期。特征分片和名单须同名、内容相同，完整面板另有 `labels.parquet`。完整面板与独立标签库使用独立普通文件，禁止硬链接和符号链接。预检仅对测试标签文件核对存在性、大小与冻结摘要。查询登记后，评测器复验并核对真实标签。
3. 空沙箱依次检查 CPU 运行库和单卡上下文。子进程只得到只读运行库、代码和临时输出，不挂载业务视图、权重、计划副本或凭据。CPU 不得暴露昇腾设备。单卡须只有获批计算节点和三个管理节点，逻辑 0 可实际分配张量，型号和 CANN 与受审核环境相符。超时、回执缺失或不一致均中止。
4. 预检成功返回 `state=preflight_passed` 和 `training_authorized=false`。它不投递额度、不登记问题、不运行训练或预测。首次投递和两阶段新登记前都会重新检查设备。重放已完成阶段无需再次做设备探针。预检也会短暂使用设备，必须在调度方批准的独占窗口内执行。

预检失败时入口返回非零退出码。参数已解析的预检异常在标准输出给出 `state=blocked` 和失败类别，标准错误只供受保护的运维端诊断。材料不齐时先更正交付，设备不符时先核对宿主进程、容器分配和驱动命名空间。现场验收是当时的记录，不能保证以后不被外部调度中断。超时或中断后先核对有无预留、查询及已启动记录，禁止通过删除账本重试。

## 批准文件与摘要

审批方在外部受控流程生成一个 UTF-8 JSON 对象，使用 rsi.schema.canonical 规范字节加 LF。signature 取 launcher.core.sign 对其余字段计算的 HMAC-SHA256。不得在命令行传密钥值。以下为完整字段约定。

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
  "$CODE" --approval "$APPROVAL" --authority "$APPROVAL_KEY" --key "$RECORD_KEY" --preflight
```

| 调用时已有的请求 | 服务动作 | 宿主动作 |
| --- | --- | --- |
| 无 | 正式预检、核验审批和范围，投递 allocation.json | 按 [交接命令](M9-START.md) 生成 tune.json |
| tune.json | 逐字节核对重建请求，登记调参图，投递 tune-response.json | 只依赖训练留出汇总生成 study.json |
| 两份请求 | 核对原件、登记完整问题后执行余下任务，再投递 study-response.json | 核账并生成 draft_checked 草稿 |

宿主请求只是意图。服务只使用自身重建的配方、任务、挂载和命令。查询、预留、结算及阶段响应的签名原件只保存在 state。轮询应检查返回 JSON 的 state，blocked 也是失败。启动前异常可能只返回非零退出码。重复调用只核对原件，不能用于重新计费。阶段开始后中断或响应丢失时保留预留、失败记录、启动日志及只读原件，停止调用，由独立方核账。无法证明未启动的任务不能自动释放额度。回退仅撤下该服务入口，保留登记资料，不要切换在跑实验的版本。

## 连续开发研究（独立审批 m9-campaign-v1）

此入口由独立开发会话起草，涉及受保护执行与预算，经 `audit` 工作流全量审计、分支保护合入、`publish` 工作流发布（GOVERNANCE.md）。保留首轮 v1 接口。两种审批不能共用状态目录，已有单轮批准不能转成常设批准。没有安装守护进程，也不改变运行中的服务。

### 审批与资源

按上文的规范 JSON 和独立签名方式制作新审批，顶层仅有下表字段。审批签名覆盖策略、所有节点、时限和累计额度。计划副本需包含 `rsi/continuous.py`，以审批固定的摘要为准。

| 字段 | 内容 |
| --- | --- |
| schema_version | m9-campaign-v1 |
| signature、key_sha256、planner_sha256 | 沿用上文独立验签定义。所有工作进程读取同一份审批和回执密钥 |
| paths | 同首轮，去掉 acceptance。各节点规范路径一致。state 末级目录名为 budget_id。work 保留为空且只读，服务内部自行重建下一轮，无需宿主生成请求 |
| template | 上文首轮对象中的 version、env_id、protected_version、protected_sha256、round_id、study_sha256、max_card_hours、expires、memory_bytes、truth_sha256 和 site。site 去掉 slot。max_card_hours 为每轮上限，expires 是整份常设预算的截止时间 |
| budget | budget_id、rounds、trials、card_hours、cards、prior_trials、prior_card_hours、prior_queries。总次数包含 CPU 训练，卡时包括训练和预测。前三项历史消耗由审批端核账后填入 prior 字段，含共享开发人群、时期的其他分支和人工查询，不能重复授权余额 |
| workers | 非空数组。各项只含 host（本机 nodename）、slot（物理号）、acceptance（验收文件绝对路径）、acceptance_sha256、lease（外部只读独占租约绝对路径）。同主机不得重复卡位 |

上限为 20 轮、160 卡时、16 张空闲卡。实际用更小的获批额度。首轮 24 次 CPU 选树加 6 次单网训练，之后每轮 6 次单网训练。无历史开销且跑满 20 轮时共 144 次训练，另有 246 次预测和 120 次逐期查询。预算编号、总试验次数、截止时间均由研究负责人写入授权（03§4.2@1.3）。旧试验消耗需要先对账。旧单轮任务继续执行时不得重复分配同一额度。

每个获批物理槽位由外部调度器独占整个运行窗口。租约为独立账号只读提供的 JSON 对象，字段仅含 host、slot、exclusive（true）、expires（与审批一致）、authorization_sha256（含签名的审批对象摘要）。申请前核实驱动归属，无法保证独占就不要投递。服务再核对租约、npu-smi 进程、利用率与沙箱映射。卡忙时拒绝上卡，无抢占、容器变更或自动换卡。

### 运行与恢复

所有节点须共享同一个受保护 state 和 inbox、同一安装与数据路径、同步时钟和一致的身份权限。每个预算编号由发布方分配唯一的持久目录和独立回执密钥，禁止另建第二份目录、并发签发同号预算或回滚文件。共享文件系统须实测跨主机 flock 排他性、硬链接、原子替换、fsync 和读写一致性。禁止使用只在单机生效的文件锁或不支持锁的共享盘。为每个进程另设 CPU、内存限制，防止并发树搜索挤占其他工作。

对每个获批空闲卡位在独立服务账号下先执行以下命令。通过预检后去掉 `--preflight` 运行，每个槽位一个长驻进程。预检不登记、不启动研究。无需为后续轮次逐次调用。执行器以两秒间隔等待依赖。跨主机只通过共享文件领取任务，不开放网络监听。

```bash
"$PYTHON" -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from launcher.service import main; sys.exit(main())' \
  "$CODE" --approval "$APPROVAL" --authority "$APPROVAL_KEY" --key "$RECORD_KEY" --slot "$SLOT" --preflight
```

- 每次领取前检查签名账本、轮次、试验次数、到期时间、并发、单轮及累计卡时。每个 NPU 任务按超时秒数加一秒预留。启动器实测计费。失败占名额。超时或回执异常停发，已运行任务仍可结算。未结算预留保留，超过任务时限加 300 秒停止发新任务，禁止自动重试。不得删除锁文件来恢复。
- `campaign.lock` 同时保存签名追加链，`campaign.json` 为最后签名快照。任务图、预留、结算、问题和反馈各有独立原件。v2 对有完整签名意图的写入中断按下文自动前滚。断链、回滚或证据冲突交独立核账。每轮向 inbox 投递 `round-N.json`。packet.usage 表示完整比较图所引用的资源，包含复用的 CPU 任务，跨轮累计读取 summary 和账本，禁止对 packet.usage 直接相加。
- 首轮固定训练侧获选树。后续复用验签后的树权重和预测。按两期两种树对照中最低的 evaluator 报告 ΔAUC 选择开发父候选，同步改变两臂一个参数，保留有无 MoE 的消融。变更范围仅为宽度、丢弃率、学习率、层数、权重衰减和轮数。训练不接收树分数。逐期反馈供探索，不能替代独立锁定判定。
- 最弱项严格大于 0.200、基线后连续五轮未刷新最佳值、轮数或资源用尽、无剩余配方时停止。任何硬闸门异常须查看 blocked 或非零退出码，核对未结算任务。没有自动晋级、修改审批、追加预算或提交代码的入口。

## 自动冻结、签批与启动

本入口为连续开发研究准备一份新的常设审批。单轮也可显式批准 rounds 为 1。沿用原单轮批准时继续使用原入口。数据准备和执行端分别运行在两个非特权账号下，均不能兼作 RSI 代理。只在同一受审版本、独立只读安装和可信调度环境中使用。

### 输入和权限

- 由部署方固定准备服务的参数。配置文件和独立确认文件采用系统账号只读投递，文件及祖先目录归 UID 0 且组和其他人不可写，不能放在共享临时目录。业务进程不使用 root。该约定是本实现的投递方式。复核人无需持有 root 凭据。
- 输出使用专用的新目录，属准备账号，父目录不可由它写入。建议设置专用共享组与 2750，保证发布文件为 0440、快照目录为 0550。仅独立执行账号可按组读取。文件系统须支持目录锁、同盘原子改名和 fsync。训练进程只读挂载指定视图。禁止让共享组包含研究或训练账号。
- 两端各自安全配置同一审批密钥的私有副本，记录密钥只在执行端。只在配置中登记记录密钥摘要。密钥、源面板、标签、审批、现场报告和实际路径均不进入仓库。调度服务单独负责独占，不能把空闲探测当作授权。
- 输入为适配器已构建的 1.1 面板。source 下有 evidence.json、panel/锚点名、vault/判定锚点名/test_labels.parquet。五个训练窗只含训练标签、meta 和特征，可带已有 receipt。两个判定窗还需完整 meta、训练标签和 eval_users/drop_50.parquet。独立库预先物理分离。准备服务不读取原始事件，不解码测试标签。只认显式给出的七个名字，拒绝额外面板文件、链接、锁定锚点、错周或不符的冻结坐标。运行前预留冻结副本空间，判定分片在完整面板和模型投影中各占一份。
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

### 一次复核后的接续

准备服务可与各卡位执行进程同时拉起。下例中 WAIT 为正整数秒。只等待缺失材料，坏件立即拒绝，不循环重试已登记任务。

```bash
"$PYTHON" -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from launcher.intake import main; sys.exit(main())' \
  "$CODE" --spec "$SPEC" --review "$REVIEW" --out "$DELIVERY" \
  --authority "$ISSUER_KEY" --wait-seconds "$WAIT"
```

1. 准备账号自动生成 snapshot 和 freeze.json，后者仅含摘要、版本和锚点信息。独立验收方依据该批次生成上文定义的每卡验收文件。不得用模拟文件或过往其他版本的记录代替。
2. 准备账号核验后投递 draft.json，输出 review_sha256。独立审计方核对冻结的来源、版本、窗序、内容摘要和范围（00§5.1@1.3）；预算和设备由执行与评测服务按研究负责人的授权自动核对（03§4.2@1.3）。复核通过后由部署方的独立流程将 draft.json 规范 JSON 字节的 SHA-256 小写十六进制和一个 LF 投递到 REVIEW。摘要计算不含文件末尾的 LF。禁止把准备账号打印的值自动回写成独立确认。
3. 服务重新核对，使用审批密钥生成 approval.json，发出 authorization_sha256。调度方在真实独占窗口内按该摘要投递各卡位租约。不得让签发端或训练端自行声称设备已独占。
4. 在各获准节点由独立执行账号预先运行下列命令。审批到达后自动验签，等待本卡租约，再进入连续服务。已有材料立即处理。仅验收可追加 --preflight。等待超时不会登记试验，须核对缺件后再启动。旧的输出文件不能被覆盖，执行端始终复查签名与账本。

```bash
"$PYTHON" -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from launcher.service import main; sys.exit(main())' \
  "$CODE" --approval "$DELIVERY/approval.json" --authority "$APPROVAL_KEY" \
  --key "$RECORD_KEY" --slot "$SLOT" --wait-seconds "$WAIT"
```

## 按需接入与统一调度

本节为开发会话起草的候选实现，须走 00§5.2 发布流程。研究账号只负责开发。复用独立发布设施运行准备端，调度端与所有工作进程使用同一非特权执行身份。无需为审批、设备、每台机器或每个实验单独申请登录账号。保留上文独立准备与执行的读写边界、双密钥和可信投递要求。

1. 用上文准备命令和同一规格，版本改为 `m9-intake-v2`。workers 第一项是调度主机的 CPU，slot 填字符串 `cpu`，lease 填 null。每台主机至多一个 CPU 项，至少一个候选物理卡。候选卡可多于并发上限。每项都指定独立的 acceptance 绝对路径，卡位另有各自的租约路径。所有节点仍使用同一受审外网环境和安装路径。
2. 准备端生成 `m9-campaign-v2` 草案，绑定范围、快照和每项预期证明的摘要。按上文复核一次整份草案。即便部分设备离线也能完成签发。证明不能由执行服务自行生成。部署方现场验收通过后仅向对应节点只读投递 UID 0 所有的规范 JSON 加一个 LF，内容按 `launcher.campaign.station` 定义。host 是实际 nodename，exclusive_slot 是物理号或 cpu，site_sha256 是不含 slot 的 site 的规范摘要。还包括 memory_bytes、env_id、protected_sha256 和三个验收布尔值 isolation、canaries、reproducibility。更换硬件、配置、发布或环境后撤销旧证明并重新验收。
3. v2 的 budget 还须带 prior_rounds、goal_sha256 和 classes_sha256。后两项绑定预登记目标及获准变更范围。执行命令的 `--authority` 传下文唯一预算目录里的 active。旧版单行摘要不能用于新研究。审批密钥只留在准备端，回执密钥只在执行端。
4. 使用上文执行命令，调度主机将 `--slot "$SLOT"` 换为 `--schedule`，每台获批 CPU 主机另起一个 `--cpu`，各卡保留 `--slot "$SLOT"`。均可附加 `--preflight`。等待参数只约束审批和本机证明。任务授权截止时间限制后续运行。调度主机不可多活，故障后在原主机用原命令恢复。工作进程无需跨机抢账本锁。共享目录必须保证原子改名、排他硬链接、目录 fsync 和跨节点一致可见。上线前在隔离的空目录验证这些语义及跨机时钟。
5. 外部资源管理方按需提供独占租约，在 v1 字段外增加 mapping_checked 为 true。租约签出前由设备管理方运行 `python3 -IB tools/slot_check.py --proc "$PROC" --slot "$SLOT"` 检查驱动的隔离映射，还要独立确认设备独占、进程和利用率。专属映射、异常或未知状态不得签出。截止可早于授权但必须覆盖任务超时。任务执行期间不得撤回或转租。CPU 不申请租约。卡忙、无租约或租约不足时仅本机退避，最长 30 秒。服务不停止已有进程或调整容器。派发后 60 秒未取得启动权可撤销。启动权和撤销权互斥，未决或已启动任务不能重复分发。
6. 训练失败、启动后失联或查询中断时，保留原账并核查签名回执。拒绝用空目录、删除记录或补跑单个有利种子的方式恢复。既有单轮和 v1 入口只用于原授权。不得将新旧入口计入两份相同的可用余额。

验收至少覆盖同号异机证明、缺席设备、CPU 与 NPU 独立派发、卡忙改派、已启动失联、旧票重放、签名篡改、单轮 48 个任务和预算恢复。合成测试无法代替真实昇腾与跨机文件系统验收。

## 独立审计和发布

以下工具只从受信安装运行。首次引入、改动闸门或改变授权边界时，必须由旧控制和独立审计验证，不能用新工具给自己的 PR 签发资格。工具不申请 GitHub 权限，不自动提供审计结论，不允许提交者选择替代审计。仓库镜像及远端分支引用由受信调度端更新，合入须通过平台保护和基线并发检查。

1. 部署端固定受保护目录，文件及祖先归系统管理，非特权身份不可写。policy.json 记录目标摘要 goal、预算编号 budget、截止时间 expires、环境锁摘要 environment、数据范围 data、配方范围 recipes、变更类别 classes、镜像中的 target 和 source 引用、维护与发布 UID maintainer 和 publisher，以及独立审计 UID 数组 auditors。每个角色使用独立权限和凭据，目录、名册及实际请求内容不能由开发端投递。
2. request.json 绑定同一研究范围、发起 UID author、完整 base 和 candidate 提交、预期 tree、contract 字符串 1.3、受保护 revision、到期时间及 tests 摘要。evidence.json 逐项登记 suite、negative、isolation、ascend、storage、replay 六份只读证据的 SHA-256，原件在 tests 下同名。对象摘要按排序、无空白、UTF-8 规范 JSON 计算，不含末尾 LF。tests 是 evidence.json 的对象摘要。
3. 全量审计时受信端调用 tools.release_gate.assign，按研究目标、预算及固定名册确定唯一审计身份。该身份独立获取证据和完整差异，使用其自己的只读提交目录交付规范 JSON 加一个 LF。字段为 request 和 policy 的对象摘要、auditor、tree、revision、tier（full）、verdict，结论限 pass、reject、insufficient。受信归档进程使用下列第一条命令核实文件身份并永久保留首次意见，冲突封锁该案。后两条命令分别由维护和发布身份运行，受信设施把合入前成功输出写为 before.json。候选必须包含当前基线，且与源分支头完全一致。

```bash
python3 -m tools.release_gate --repo "$MIRROR" --directory "$AUDIT" --collect "$DECISION"
python3 -m tools.release_gate --repo "$MIRROR" --directory "$AUDIT"
python3 -m tools.release_gate --repo "$MIRROR" --directory "$AUDIT" --merged "$MERGED"
```

4. 普通自动闸门只允许已独立登记的既有模型、配方文件和 launcher/queue.json，policy.ordinary 为精确路径列表，classes 为其对象摘要。request.kind 填 ordinary。受信闸门提供 ordinary.json，绑定 request、policy、tests 摘要，verdict 为 pass、independent_eval 与 canaries 为 true、unresolved 为 0。默认没有该登记表。闸门按 Git 实际差异判级，混合改动从严。普通改动的受保护版本不变。首次引入仓内版本序列从 1 起，既有外网发布编号不重写。
5. 等价自动闸门只在独立审定的 policy.equivalent 精确路径内启用。当前实现对既有内核和评测模块核对语法树，版本文件只允许整数递增。独立服务在相同输入上对比原可信基线和候选，投递 equivalent.json，绑定 request、policy、tests 摘要、baseline 和 candidate 提交、inputs 摘要、相等的 baseline_output 和 candidate_output 摘要、all_samples 为 true 及 verdict 为 pass。缺证、结果不等或存在审计记录时转全量审计。正式数据构建、发布链及闸门本身不能使用等价路径。
6. 若平台强制新提交作废旧批准、合前同步及头提交必需检查，由受信集成设置 policy.platform_enforced 为 true，投递 platform.json，绑定 request 和 policy 摘要、merged、base、head、checks_head，dismiss_stale 和 strict 必须为 true。只接受与当前合入记录一致的证明。未启用时核验双亲合并树或同步后的快进提交。
7. tools.publish external 的 --audit 指向同一受信目录。发布时再次核对目标引用、平台证明或合入树、证据、环境锁和受保护版本。只有受信发布服务可将附件置于正式挂载点。基线移动、审计意见冲突或依赖变化时停止，重新独立核验。

## 授权生命周期和版本切换

每份预算由独立控制设施唯一定位到一个权威历史，各端只读消费本机受保护的投递副本。不得以换目录、恢复旧备份、切换版本或更换身份来重发余额。控制设施只允许一个写端。控制文件和历史事件由系统身份保管，研究、训练和执行端均不可写。跨机须提供一致读，不能从任一节点无法及时看见版本切换的缓存挂载分发授权。

```bash
python3 -m tools.mandate --directory "$BUDGET_DIR" --approval "$VERIFIED_COPY"
```

- VERIFIED_COPY 由部署端独立验签后原样投递。部署端默认根据已核验副本和本机历史生成版本登记指令，无须另行请示。可选的 --instruction 必须绑定 action、authorization（整份签批摘要）、scope（launcher.mandate.binding 的输出）、previous（上一事件摘要，初次为 JSON null 的摘要）、receipt（指令证据摘要）。不得使用研究进程提交的任意路径、声明或自行填写的结算值。
- register 只接受新预算编号。叫停研究时直接停止执行服务或不再续发授权。同版重启只需原命令、原有效授权和原账本，不需要签发恢复指令。派单中的 cancel 只用于未启动任务的超时回收，不改变研究授权。
- 同版恢复不做结转。跨版本升级先停止旧调度和工作服务，保留旧目录，由同一调度主机以 `--close` 代替 `--schedule`。执行端取得原写锁，收齐在途结算后输出签名清账原件，未决或评测中断不得结转。独立部署端核对旧版本、签名、最新快照和累计用量。确认停机期间原账未变化后，向 advance 传 `--closing "$CLOSING"`。原件绑定旧 authorization、generation（原登记事件摘要）、snapshot、closed、pending 和 totals。receipt 等于原件摘要。累计 rounds、trials、card_hours 和 queries 必须与新版 prior 逐项相等。已登记未完成的当轮按一轮计。
- 编排文件 `launcher/queue.json` 随包交付，不纳入受保护清单。只允许 order 为 listed 或 reverse，backoff 为 1 到 30 的整数秒。信任内核解释声明，验证设备、登记、预算和签名，独占启动及结算权限。普通策略不能提供可执行代码、路径、任务或预算。

### 双端停发与故障恢复

- 跨机升级由独立部署端对每台机器预写同一条 advance（追加 `--stage`）。全员事件摘要一致后去掉该参数提交，工作端在前，调度端最后。失联或不一致时不得切换。禁止将本机目录锁用作跨机互斥。
- v2 调度端先同步签名 `campaign.next` 及目录，再追加和同步链、替换快照并同步目录，最后清理意图。重启验证原授权、历史前缀、旧快照和待写入字节，仅补全已证明的后缀。此机制不重跑训练或评测。缺失、冲突和未知执行结果仍停发。
- 验收运行 `python3 -m pytest tests/test_continuity.py tests/test_m9_mandate.py`。支持私有挂载空间和 loop 的隔离 Linux 验收机可在受信代码根目录执行 `bash tests/continuity_ext4.sh "$TMP_PARENT" "$QA_UID" "$QA_GID" "$QA_PYTHON"`。挂载步骤需要特权，合成数据夹具降权运行。只传独立临时目录，不接入业务盘或运行中账本。
