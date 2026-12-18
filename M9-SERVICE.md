# M9 首轮独立执行服务候选版

只处理 1.1 外网正式安装包上的一次开发研究。五个训练窗、两个开发判定窗，单任务 drop_50。八套树配方各三个种子，用最后训练窗留出集选树，复用获选的三个训练产物。两个神经网络各训练三个种子。总计 30 次训练、18 次预测、6 次逐期比较。网络不使用树的分数或权重。

一次调用推进到下一处缺少请求的位置。没有网络监听、任意命令、自动重试或签发审批的入口。输出采用 m9-response-v1。宿主能生成复核草稿，不能由此宣布双树挑战通过。扩展消融、跨轮常设额度、锁定期及晋级均不在此候选范围。

## 部署前提

1. 完成 [独立复核](cross-review/2026-12-18-m9-rc.md)。按 [发布说明](DEPLOY.md) 安装正式外网包。维护方核对独立可信附件、安装路径、解释器以及外部计划副本后，才能启动服务。只在受保护账号、干净的服务环境运行。禁止允许宿主选择解释器、入口、导入路径、审批文件或密钥。
2. 运行账号应为专用非特权账号。服务持有两份至少 32 字节、权限 0600 或更严的不同密钥材料。审批使用共享 HMAC 验证密钥，启动器使用单独的记录密钥。审批文件还必须由其他账号在不可替换的只读位置提供。HMAC 验证方也具备计算同一 MAC 的能力，独立审批的信任根包括文件所有权、不可写挂载及受控父目录。
3. 从已复核提交提取独立的计划副本。该目录只能含 rsi 顶层 Python 源码，拒绝字节码、二进制扩展、链接和可写文件。它与宿主检出、发布代码包分别放置。只允许保护端加载经过批准摘要核对的副本。

```bash
git archive "$REVIEWED_COMMIT" 'rsi/*.py' | tar -x -C "$PLANNER"
```

4. 数据方交付 01§5、§8 的只读投影，完整开发面板与标签库分开存放。训练视图只含 train 监督，推理视图只含当期名单及特征。模型侧 meta 的任务只含名称和时间边界。旧的混合标签面板或直接复用旧导出物不适用。完整面板带 test_labels 登记项，独立库每期只有 test_labels.parquet。服务对名单按用户 ID 核验，评测器对非空测试标签逐行核验，再调用原有校验和判定实现。
5. 调度方在签发前核对历史账、可用预算和卡占用，为整段有效期独占分配一个物理槽位，配置设备访问控制、内存和时间上限。每个任务串行使用一张卡，树任务不挂卡。只接受首次、无其他同轮试验的一次性额度。禁止并发签发另一份同轮批准或克隆、还原、清空状态目录。服务锁只覆盖这份独立持久账本，不能替代集群调度器或跨机共享配额管理。
6. 在目标 Linux 上独立验收 bubblewrap、用户和网络命名空间、设备节点与 CANN。服务本身也须在断网环境内。运行库只读白名单应精确到已核对的解释器、系统库和厂商库，不能含用户目录、额外数据、套接字、嵌套敏感挂载或密钥。用不含业务秘密的反例验证子进程看不到宿主进程、密钥、标签库、其他卡、其他视图及登记目录。缺隔离器或不兼容时停止，不切回普通启动器。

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

```bash
"$PYTHON" -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from launcher.service import main; sys.exit(main())' \
  "$CODE" --approval "$APPROVAL" --authority "$APPROVAL_KEY" --key "$RECORD_KEY"
```

| 调用时已有的请求 | 服务动作 | 宿主动作 |
| --- | --- | --- |
| 无 | 正式预检、核验审批和范围，投递 allocation.json | 按 [交接命令](M9-START.md) 生成 tune.json |
| tune.json | 逐字节核对重建请求，登记调参图，投递 tune-response.json | 只依赖训练留出汇总生成 study.json |
| 两份请求 | 核对原件、登记完整问题后执行余下任务，再投递 study-response.json | 核账并生成 draft_checked 草稿 |

宿主请求只是意图。服务只使用自身重建的配方、任务、挂载和命令。查询、预留、结算及阶段响应的签名原件只保存在 state。轮询应检查返回 JSON 的 state，blocked 也是失败。启动前异常可能只返回非零退出码。重复调用只核对原件，不能用于重新计费。阶段开始后中断或响应丢失时保留预留、失败记录、启动日志及只读原件，停止调用，由独立方核账。无法证明未启动的任务不能自动释放额度。回退仅撤下该服务入口，保留登记资料，不要切换在跑实验的版本。
