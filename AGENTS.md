# AGENTS.md

给接手这个仓库的 Agent 看的一页。目的只有一个：**让你改完的代码，产出的数字还是可信的。**

这个仓库的全部价值在于「每一个数字都站得住」。所以这里绝大多数规矩不是风格偏好，是某条契约
或某次教训的直接后果。遇到规矩挡路时，先去读它背后的那一节，不要绕过去。

## 一、先读什么

按这个顺序，不要跳：

1. [`contracts/`](./contracts/) 里和你这次改动相关的章节。契约是上位规则。
2. [`技术实现方案.md`](./技术实现方案.md)：里程碑表（M0–M10）、模型层签名、`UsageLedger` 那一节、
   风险表、问题说明。你这次要做的那个里程碑的**验收条件**写在里面，照着它做。
3. [`README.md`](./README.md)：目录职责和四条常用命令。
4. 你要改的那个包里的模块 docstring。写代码时的判断理由多半写在那里，不在这个文件里。

契约 1.2 共八份：00 宪法，01 数据、02 评测、03 运行、04 科研、05 迁移五份正式契约，06 经验库与 07 工程实践两份参考资料。旧编号的对照见 [`contracts/README.md`](./contracts/README.md)。

**1.2 只同步了契约原文，新治理机制尚未实施。** 1.2 的研究负责人与独立审计方分工、独立维护与发布服务、回执绑定与自动执行（00§4、00§5.2#7–10@1.2）在代码和部署里都还没有落地。代码仍以 1.1 为目标（`train.py` 的 `TARGET_CONTRACT_SET`、`rsi/handoff.py` 只接收 1.1 外网版），本文件第七节的闸门照旧执行。面板登记的是生成时的契约版本（00§7#2），01 在 1.2 无内容改动，已建的 1.1 面板照常有效。

## 二、三条红线

这三条做错了，产出的数字就是废的，而且往往看不出来：

1. **`contracts/` 只读。** 不「顺手修个错字」，代码也不往里写任何文件。契约要改，由契约负责人
   按 00§7 改原文、写变更记录、升版本号；本仓的副本须与内网原文逐字节一致。00§5.1 要求评测器、
   启动器和 RSI 驱动每次启动都核对 `contracts/SHA256SUMS` 和 `PROTECTED_SHA256SUMS`，任何一份不一致
   就拒绝运行。1.1 起发布分两档（00§5.1）：**外网档**由外网发布人用
   `python3 -m tools.publish external` 从已复核的提交生成到仓库外的只读可信目录，用于公开数据上的
   正式判定；**回网档**仍由内网提供，回网和上线只认它。核对由 `panel_io/integrity.py` 实现。
   没有可信目录时产出的数字只作开发用途。
2. **训练代码不读 `split == 'test'` 的标签**（01 §8 规则 2）。这是 `UsageLedger` 存在的理由。
   不要为了「看一眼效果」临时绕开它，哪怕只是本地跑一次——`train_report.json` 里那份
   `data_usage` 是之后所有判定的前提。
3. **不自己算指标。** AUC / AP / 判定只有 [`evaluator/`](./evaluator/) 一个实现，别处不许再写一份。
   要判定就调它或读它写出的 JSON（02 §8，护栏 3）。

## 三、不变量清单

每条后面是守着它的东西。你的改动如果让其中一条失效，先停下来问人，不要自己放宽。

| 不变量 | 出处 | 谁在守 |
| --- | --- | --- |
| 读 test 标签直接抛错 | 01 §8 规则 2 | `ledger/usage.py` 的 `open_labels`；`tests/test_usage_ledger.py` 有反例 |
| 拿不到 `UsageLedger` 就拿不到 `PanelReader` | 03 §1 | `tests/test_usage_ledger.py` 里一条 AST 静态扫描：`train.py`、`predict.py`、`model/` 里不许出现 `PanelReader(` |
| 读特征的路碰不到标签表 | 01 §9 | `open_features` 没有 `task` / `split` 参数，传了是 `TypeError` |
| 只从命令行显式参数读业务文件 | 03 §1 | 未 `register` 的面板读不到；`doctor` 查写死路径和环境变量 |
| `data_usage` 与实际读取一致 | 03 §1 | `UsageLedger` 自己记账，`tools/selftest.py` 第五项对账 |
| 同种子两次训练，验证指标差 ≤ 1e-4 | 03 §3 | `tools/selftest.py` 第七项；读取顺序指纹写进报告 |
| 只写 `--out` 和可写白名单 | 03 §1 | `env_policy.WRITABLE_DIRS`；`tests/test_train_predict.py` 比对文件集和 mtime |
| 依赖只用白名单里那几个 | 03 §2 | `env_policy.DEPENDENCIES`，`doctor` 查 import |
| 权重走 safetensors，不许 pickle | 03 §1 | `model/net.py`；测试查没有 `.pt` / `.pkl` |
| 三套哈希盐互不相同 | 审视（三） | `panel_io/hashing.py` |
| 配方是 JSON，没有 yaml | 03 §2 白名单里没有 yaml | `model/config.py` 的 `load_recipe` 直接拒 |
| 不做早停、不按测试集挑 epoch | 06§3#2，审视（二） | `use` 枚举里没有 `early_stop`，`recipe` 里没有 `patience`，两者都会报错 |
| 两份哈希清单和 `ENV_LOCK` 存在就必须一致，缺了只作开发用途 | 00§5.1、03§2 | `panel_io/integrity.py`，评测器和 RSI 驱动启动时调用，`doctor` 报告；`tests/test_integrity.py` 有反例 |
| `ENV_LOCK` 必须写明档位；只有外网档可写 `npu: none`，且实际也不能有卡 | 00§5.1@1.1、03§2@1.1 | `panel_io/integrity.py`；`tests/test_integrity.py` 末尾有反例 |
| 外网档只从提交生成、只写到仓库外的新目录、生成后按正式口径自核并设只读 | 00§5.1@1.1 | `tools/publish.py`；`tests/test_publish.py` 有工作区改动、覆盖旧目录、有卡缺 CANN、篡改等反例 |
| 常设预算跨轮合并计数，内容不可改，到期即停 | 03§4.2@1.1 | `rsi/dag_ledger.py` 的 `capacity`；`tests/test_m9_ledger.py` 末尾有反例 |
| 判定只认经启动器产生、签名有效的产物 | 03§1.1 | `launcher/`；`tests/test_launcher.py` 有换权重、换预测、改记录、断父链、直接运行产物等反例 |
| 判定前核对读取记录：签名、绑定、推理未挂标签、与自报对照 | 02§6 前提 2 | `evaluator/access.py`，`compare` 里并入前提检查；`tests/test_access_log.py` 有换预测、改记录、换密钥、断父链、推理挂标签、挂载越界等反例 |
| 没有签名读取记录的结论不可登记 | 02§6 前提 2、00§2#3 | `Comparison.registrable` 要求每份 `AccessReport` 都 `verified`；`tests/test_premise.py` 有反例 |

## 四、起环境

```bash
python3 -m pip install numpy pandas pyarrow torch safetensors pytest scikit-learn lightgbm
```

两个坑：

- **`download.pytorch.org` 在这个沙箱里被代理挡住**，所以 torch 是从 PyPI 装的
  （装到的是带 CUDA 的包，CPU 上照常跑）。**这个版本号不要当内网的参考**，内网装什么由那边的
  审批决定。
- 落盘走 parquet 要 `pyarrow`。没装它时校验器和评测器仍然工作（走内存表），但
  `tools.selftest` 跑不起来。

## 五、四条命令

改完代码，这四条都要过。`python3 -m tools.check` 按顺序跑完四条并汇总；改动小时先用
`--quick`（doctor、判定样例和守红线的那几组测试，一分钟左右），`--full` 加完整验收。

```bash
python3 -m tools.doctor      # 环境自检；--strict 让警告也算失败
python3 -m pytest tests/     # 查看实际执行数与跳过原因
python3 -m tools.selftest    # M3 自检：合成数据上跑通 train / predict，八项
python3 -m evaluator.cli samples   # 复现 02 §8 的判定样例表
```

完整验收另用 `python3 -m pytest tests/ --require-full-suite`，模块或用例被跳过就返回失败。

还有第五条，**只在昇腾机器上**跑，因为它查的三件事在没有卡的机器上都验不了：

```bash
python3 -m tools.ascend_check --limit-gb <这张卡的显存>   # M4 的三条验收
```

它造一张 700 列的合成宽面板，跑单卡冒烟、同种子两次 1e-4（03 §3）、分块后的显存峰值，
外加风险 2 要的那个不分块对照。在 CPU 上也跑得动（CI 里就是），但显存那两条会标成
「只报数、不判定」而不是通过。03 §4.1 的单卡显存上限是所用卡容量的 90%（1.0 的默认值），
`--limit-gb` 传卡的容量（字节数除以 2³⁰，单位 GiB），脚本自己乘 0.9。卡的容量只有在卡上才知道，编一个数字去判等于把验收
做成假的。

`selftest` 默认用 `recipes/smoke.json`，不是代码里的默认超参。因为默认的 6 轮 / lr 1e-3 /
batch 64 在小面板上只有十几步梯度，学不出东西，自检会假失败。理由写在
`tools/selftest.py` 的 `DEFAULT_RECIPE` 注释里，M4 改了学习率、轮数和自检面板的用户数，
理由也在那里。

## 六、写代码的约定

- **注释、docstring、报错消息一律中文**，和现有代码一致。
- **报错要引契约章节**，像 `01 §8 规则 2`。看报错的人要能直接去翻原文。
- **判断理由写在代码旁边**，不要只写在 PR 里。PR 会沉下去，注释不会。
- **新的消除歧义的决定**，如果契约和方案都没写，在 PR 里单独列出来让人拍。方案留白的地方不少，
  自己定了就要说。
- 不写死任何目录和文件名；路径只从参数来。
- 新加一个包，记得同时改 `pyproject.toml` 的 `packages` 和 `env_policy.OWN_PACKAGES`，
  业务包还要加进 `BUSINESS_PACKAGES`，否则静态扫描看不见它。

## 七、改动流程

1. 开分支，分支名带里程碑号，像 `m3-train-predict-skeleton`。
2. 写代码**和测试**。每条新的不变量配一个故意违规的反例测试，不然它只是注释。
3. 跑上面那四条命令。
4. 开 PR。PR 正文按仓库现有的 Before / After / How 形状写，并单列一节说清自己替方案拍的决定。
5. **非受保护代码通过下列闸门后，Agent 可自动合入主干。** 必须走 PR，禁止自批、直接推主干或绕过分支保护。合并只更新仓库，不切换运行版本、不发布、不晋级。

### 自主发起试验

评审人批准轮次、计划范围和预算后，Agent 可在授权内自主设计、排队和发起试验，通过受保护服务完成登记与执行。**无需按实验卡、物理卡、种子或阶段重复请示。** 评审人可一次批准多轮计划和常设预算。仅有预算余额不能扩大轮次、数据、候选或资源范围。

- 每次启动前，由独立执行端核对授权、冻结问题与输入、金丝雀、额度和设备可用性。按同一预算编号统一预留和结算，失败也计数。额度不足、过期、证据缺失或闸门失败时停止新任务，保留账本，不自动重试或重置额度。
- 只调度获准且空闲的设备。在独立分支和工作目录开发，固定每个任务的代码、配方与数据版本。不得抢占设备、覆盖产物、切换或重启在跑实验。
- 未覆盖的新轮次、扩权或追加预算须先获人工批准。分析定案、锁定确认、晋级、回网与入网、受保护组件的采纳和发布仍由契约指定角色办理（00§4–5、03§4.2）。

### 自动合并条件

以下条件须全部满足。缺项时保留 PR，修复后重新核验。范围有疑问或触及人工审批事项时交维护者处理。

1. 按完整差异和实际作用核对范围。可自动合并已授权的模型、配方、非受保护特征处理及普通工程优化、测试和文档。涉及 00§5 受保护内容、正式数据和切分、访问控制、预算、审批规则、CI 闸门或分支保护的 PR 不得自动合并。混合改动按最严格的规则处理。
2. 第五节四条命令和完整套件通过，无跳过。适用的上卡验收、数据隔离、泄漏检查、金丝雀及可复现性检查通过。影响模型效果时，须有可追溯的独立评测回执，达到预登记的合入标准。纯工程改动须有对应的回归检查。
3. 非起草者独立复核通过，所有阻塞意见已解决，仓库必需检查通过。复核和检查对应当前 PR 头提交，合并前核对最新基线。提交更新须重新复核，基线变化须重新验证合并结果。PR 记录证据和回滚方式，不含敏感信息。
4. 仅使用仓库允许的合并方式。无权合并、检查缺失或存在冲突时不得强行合入。Agent 不能通过修改本规则授权自己合并。

## 八、现在在哪，坑在哪

主干已有 M4 的列编码与时间编码、两个桥数据适配器、M8 的独立复核及部分 M9 工具。
模型有多条输入路径，先查配方和 [Yambda 说明](YAMBDA.md)，不要只按里程碑推断启用的机制。
[交叉评审回复](cross-review/2026-12-15-response.md) 逐项记录版本差异和未闭合的限制。

- `ledger/` 只是代码包（`UsageLedger`），已移出可写白名单。白名单由 `tools/env_policy.py` 的
  `WRITABLE_DIRS` 定义（`out`、`runs`、`recipes/auto`、`tmp`）。M9 的 `rsi/` 把账本写在代码目录之外，见 [启动说明](M9-START.md)。
- 00§5.1 的双清单核对和 03§2 的 `ENV_LOCK` 环境核对已在 `panel_io/integrity.py` 实现。仓库检出本身
  没有附件，所以直接运行都是 `development`；外网档用 `tools.publish external` 生成可信目录后，
  按 [DEPLOY.md](DEPLOY.md) 打包安装才进入正式档。CANN 版本从 torch_npu 的三个组件接口核对。
  [独立服务候选版](M9-SERVICE.md) 需独立复核、目标机验收和维护者采纳后才能发布。
- 受保护包（`launcher`、`evaluator`、`panel_io`、`adapters`）：运行中的 RSI 代理不能写也不能起草；
  人发起的开发会话可以起草，在模块 docstring 或 PR 里标明来源，交给不是起草者的评审人复核，
  通过验收样例后由维护者采纳并升 `PROTECTED_SHA256SUMS` 的版本（00§5.2@1.1）。
- 启动器在 `launcher/`（03§1.1），评测器已按 02§6 前提 2 核对 `access_log.json`（`evaluator/access.py`）：
  签名密钥和登记目录只从 `panel-eval compare --key / --registry` 显式参数来，缺了就按两档处理——
  哈希清单齐全或 `--formal` 时拒绝判定，开发阶段只记 note 并把 `registrable` 压成 False。
  M9 的 `rsi/` 经启动器训练和推理、经 `evaluator.cli compare` 判定，但只开放 `supervised` + `synthetic` + `cpu`，
  宿主仍把开发回执标为不可登记（[M9-START.md](M9-START.md)）。M8 已归档到标签 [m8-original](https://github.com/risogorrindo634-commits/panel-lab/tree/m8-original)，仅供独立复现。
  真正的只读挂载、账号隔离和断网要靠部署。
- 03 §4.1 的单卡显存上限默认是卡容量的 90%，推理吞吐在外网只登记、回内网再测；计划须引用评审人批准的
  单轮上限或常设预算（03§4.2）。CPU 的 `memory.peak_bytes` 为 `null`，不能据此通过单卡验收。
- `UsageLedger` 中的非常规读取需显式打开开关、写明理由并登记。训练禁止读取测试标签的红线不变。
- 通用 `train.py` 拒绝预训练面板和非零预训练轮数。单独准备的物品特征也不能当成此入口已支持预训练。

M9 的 `rsi/` 目前只开放受监督的合成闭环，自动晋级、真实锁定查询和融合搜索都不开放（M9-START.md）。
自主范围按第七节和[技术实现方案](技术实现方案.md#搜索空间是声明的权限按改动类分级)执行。授权不会自动开启真实执行服务或改变仓库权限。
