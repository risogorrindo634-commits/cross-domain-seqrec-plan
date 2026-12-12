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

六份契约分别是：01 数据、02 评测、03 运行时、04 教训、05 边界、06 工程参照。

## 二、三条红线

这三条做错了，产出的数字就是废的，而且往往看不出来：

1. **`contracts/` 只读。** 任何情况下不改、不生成、不「顺手修个错字」。契约要改，是在内网改原文、
   重走导出审批，再逐字节复制过来。按要求 1 这里不做哈希核对，所以这一条靠你自觉，加 `doctor`
   的只读检查兜一层。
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
| 不做早停、不按测试集挑 epoch | 04 §3.2，审视（二） | `use` 枚举里没有 `early_stop`，`recipe` 里没有 `patience`，两者都会报错 |

## 四、起环境

```bash
python3 -m pip install numpy pandas pyarrow torch safetensors pytest
```

两个坑：

- **`download.pytorch.org` 在这个沙箱里被代理挡住**，所以 torch 是从 PyPI 装的
  （装到的是带 CUDA 的包，CPU 上照常跑）。**这个版本号不要当内网的参考**，内网装什么由那边的
  审批决定。
- 落盘走 parquet 要 `pyarrow`。没装它时校验器和评测器仍然工作（走内存表），但
  `tools.selftest` 跑不起来。

## 五、四条命令

改完代码，这四条都要过：

```bash
python3 -m tools.doctor      # 环境自检；--strict 让警告也算失败
python3 -m pytest tests/     # 当前 299 条
python3 -m tools.selftest    # M3 自检：合成数据上跑通 train / predict，八项
python3 -m evaluator.cli samples   # 复现 02 §8 的判定样例表
```

还有第五条，**只在昇腾机器上**跑，因为它查的三件事在没有卡的机器上都验不了：

```bash
python3 -m tools.ascend_check --limit-gb <这张卡的显存>   # M4 的三条验收
```

它造一张 700 列的合成宽面板，跑单卡冒烟、同种子两次 1e-4（03 §3）、分块后的显存峰值，
外加风险 2 要的那个不分块对照。在 CPU 上也跑得动（CI 里就是），但显存那两条会标成
「只报数、不判定」而不是通过——03 §4.1 的单卡显存上限还空着，编一个数字去判等于把验收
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
5. **停在这里，人来合。** 不要自己合主干，也不要自己批自己的 PR。

## 八、现在在哪，坑在哪

M0 到 M3 在主干上。这四步都不碰真数据、不要昇腾卡。

M3 的模型层是**骨架，不是模型**：`model/net.py` 的 `PanelNet` 刻意什么都不建模（按位置归一化 +
按 `present` 加权池化 + 线性头）。它的用处是把整条路跑通、把三道闸门立起来。M4 才实装分段线性
数值嵌入、按列时间编码、跨列混合和线性捷径——`PARAM_GROUPS`（`projection` / `body` / `head` /
`norm`）和 `recipe` 的字段已经按那个结构留好了，M4 不该再动一次接口。

几处已知的留白，接手前先知道：

- **`ledger/` 既是代码包，又在 `env_policy.WRITABLE_DIRS` 里**（因为方案要往
  `ledger/trials.jsonl` 写）。M8 之前得定下来：要么把运行期产物挪走，要么把包改名。现在这样
  能跑，但说不通。
- **03 §4.1 的三项上限还是待填**（单卡显存、推理吞吐、总卡时）。M9 的预算自检压在它们上面。
- **`train_report.json` 的 `memory.peak_bytes` 在 CPU 上是 `null`**，没有编一个数出来。
- **`--unsafe-read` 开关在 M3 里是空转的**（没有任何路径用它），但盖章的字段先留着了，见风险 1。
- 预训练面板现在只是「读了并登记」，没有真的预训练。M4 要补。

M9 规划里还有一层 `rsi/`，是正式的 Agent 自主试验层：四个角色、十一条护栏、三类金丝雀、五道
人工闸门，自主级别从 L0 起且只能由人升级。那一层和这个文件不是一回事——这个文件讲的是**人让你
改代码时怎么改**。`rsi/` 落地前，所有试验的发起和合并都由人决定。
