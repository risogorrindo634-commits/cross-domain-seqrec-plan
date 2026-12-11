# 03 运行契约：接口、环境与资源预算

版本 0.3 · 2026-12-10 · 只读

0.3 的改动：

- 读写范围改为“只从显式参数读取，只写 `--out`”；
- 增加 RSI 累计搜索预算（4.2 节）。

0.2 的改动：

- `train` 增加 `--pretrain-panel` 和 `--init` 两个参数；
- `train_report.json` 必须登记数据用途和截止期；
- `predict` 必须覆盖应评用户清单。

## 1. 命令行接口

新仓对外只提供两个入口。内网适配层只调用这两个入口。

```text
train   --panel <anchor_dir> [--panel <anchor_dir> ...] --task <name> --out <dir>
        --seed <int> [--pretrain-panel <anchor_dir> ...] [--init <model_dir>]
        [--devices <n>] [--recipe <file>]
predict --model <dir> --panel <anchor_dir> --task <name> --out <dir>
```

- `--panel`：带该任务标签的面板，用于监督训练。
- `--pretrain-panel`：只读特征的面板，可以没有标签，用于预训练或拟合统计量。
- `--init`：从已有模型继续训练，继承那个模型登记的全部数据用途。
- 模型只能读这三个参数给出的数据，不得读取别的数据。

`train` 输出到 `--out`：

- 权重：safetensors，不得用 pickle 保存代码对象；
- `config.json`：重建模型需要的全部参数；
- `train_report.json`：每个 epoch 的训练 / 验证指标、总耗时、单卡显存峰值、参数量、所用 recipe 的哈希；另有一个 `data_usage` 列表，格式见下面的例子。

```json
"data_usage": [
  {"panel": "yambda_500m/A01", "use": "pretrain",   "reads": "features",        "cutoff": 19},
  {"panel": "yambda_500m/A01", "use": "norm_stats", "reads": "features",        "cutoff": 19},
  {"panel": "yambda_500m/A02", "use": "finetune",   "reads": "labels:churn",    "cutoff": 27, "split": "train"},
  {"panel": "yambda_500m/A02", "use": "early_stop", "reads": "labels:churn",    "cutoff": 27, "split": "train"},
  {"from_init": "<model_dir>",  "use": "inherited",  "data_usage": ["…原样复制…"]}
]
```

- `use` 取 `pretrain`、`norm_stats`、`finetune`、`early_stop` 或 `inherited`。
- `cutoff` 按 01 第 9 节计算：读特征时取面板的 `feature_end`，读标签时取该任务的 `available_at`。
- 新仓的训练代码负责如实填写 `data_usage`。评测器按 02 第 6 节核对；表中缺项，与越界同样处理。

`predict` 的要求：

- 输出 `result_0.csv`，格式见 02 第 1 节。
- 必须给面板 `eval_users/<task>.parquet` 里的每个用户都输出分数；缺任何一个就报错退出，不写出部分结果。
- 写 `predict_report.json`：耗时、用户数、每秒处理用户数，以及模型 `data_usage` 中最晚的截止期。

读写范围：

- 业务文件（面板、模型、recipe）只从显式传入的参数读取，即 `--panel`、`--pretrain-panel`、`--init`、`--model`、`--recipe`；
- 产物只写到 `--out`；
- 输入路径一律只读，不读环境变量里的数据路径，不写死任何盘符或目录。

## 2. 环境

- 硬件和软件栈与内网相同：NPU 型号、CANN、Python、torch、torch_npu 的版本两边一致。
- 依赖白名单：Python 标准库、numpy、pandas、pyarrow、torch、torch_npu、scikit-learn、lightgbm、safetensors。要加新依赖，必须先在本文件登记并重新走导出审批。版本固定，能打成离线安装包。
- 不依赖 deepspeed。单机多卡用 `torch.distributed`（HCCL 后端）。
- 不用 CUDA 专属算子，不写自定义算子。
- 运行时不联网，不下载任何权重或数据。

## 3. 可复现

- 同一硬件、同一种子、同一面板，两次 `train` 的验证指标差异要在 1e-4 以内。
- 数据读取顺序由种子决定并写入报告。

## 4. 资源预算

### 4.1 单次训练与推理（硬上限）

下表的“参照”是现网模型的量级，用来定尺度：

| 项 | 参照 | 上限 |
| --- | --- | --- |
| 周模型一次训练（约 200 万用户 × 12 周 × 60 列） | 现网预训练 4 卡约 0.5 小时 | 4 卡 2 小时 |
| 月模型一次训练（数百万用户 × 6 月） | 现网 4 卡预训练约 7 小时、微调约 12 小时 | 不超过参照 |
| 宽表（约 700 列 × 26 周） | 现网大批量时显存是窄表的约 3 倍 | 单卡不得超出显存；超出时要能分块 |
| 单卡显存峰值 | （待填） | （待填） |
| 主机内存 | 工位约 500 GB | 数据按分片流式读，不得一次性全部装入 |
| 推理 | （待填） | 不低于现网推理吞吐的一半 |

超出上限的配置，不论指标多好都不能晋级。

### 4.2 RSI 搜索预算（累计）

单次训练都在上限以内的两个候选，一个试了 5 次，一个试了 100 次，含义并不相同：试得越多，越可能挑中一个只是运气好的结果。所以累计搜索量要单独登记。

- **候选谱系**：每个候选记录它的父候选。“谱系累计”是指从种子模型开始，沿父候选一路下来的全部试验。只算这条链上的试验，别的分支不计入。
- **每个候选登记**：
  - 谱系累计的试验次数（每启动一次 `train` 算一次，失败的也算）；
  - 谱系累计的 NPU 卡时（卡数 × 墙钟小时）；
  - 本候选自己的试验次数和卡时。
- **整轮 RSI 登记**：总试验次数和总卡时。总卡时有上限（待填），到达上限后 RSI 停止提出新试验，只完成已经在跑的确认。
- **多次试验的额外复核**：谱系累计试验超过 50 次的候选，除了开发用的时间外锚点，还必须在一个锁定锚点上通过 02 第 6 节的判定，才能晋级。
- 晋级记录里不带这些数字的，一律不予晋级。

## 5. 代码组织

- 单个 Python 包，入口固定。不 import 包外代码，只用白名单里的依赖。
- 模型结构与训练配方分开：结构在 `model/`，超参数和训练流程在 `recipes/`。
- 不对数据做静默修补。遇到不符合 01 的输入直接报错，并说明是哪一条。
