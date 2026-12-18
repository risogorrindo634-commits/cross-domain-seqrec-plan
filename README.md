# panel-lab 用户面板预测

用 Yambda 和 VK 公开数据验证面板构建、模型训练与独立评测。按[契约集 1.3](contracts/README.md)，科研挑战要求纯单网在每个判定期和独立锁定期，相对冻结强树与同输入强树的绝对 ΔAUC 均严格大于 0.200。迁移和上线分别登记。

## 从这里开始

- 开发改动看 [AGENTS.md](AGENTS.md)，合并和发布看 [GOVERNANCE.md](GOVERNANCE.md)。
- 本地验证从 [M9 空跑](M9-START.md#无训练空跑)开始。真实开发研究用[离线安装](DEPLOY.md)和 [M9 启动说明](M9-START.md)，需要独立执行环境和有效授权。
- 模型和验收见[技术实现方案](技术实现方案.md)、[面板实验设计](doc/design/面板格式实验方案.md)和[训练实现](doc/design/训练实现.md)。
- [M8 复现](doc/archive/M8.md)、[纯神经网络](doc/archive/NEURAL.md)、[Yambda](doc/archive/YAMBDA.md)、[VK](doc/archive/VK.md) 与 [M9 早期设计](doc/archive/M9.md)仅供历史查阅。

## 本地开发

```bash
python3 -m pip install numpy pandas pyarrow torch safetensors pytest scikit-learn lightgbm
python3 -m tools.check --quick
python3 -m tools.check --full
```

完整验收包含环境检查、无跳过测试、合成训练与推理自检、判定样例。CPU 结果不能替代目标机验收。仓库检出缺正式发布附件，仅供开发。

## 目录

| 目录 | 里程碑 | 做什么 |
| --- | --- | --- |
| [`contracts/`](./contracts/) | M0 | 契约 1.3 原文（00–07）的只读参照，与内网原文逐字节一致，代码不写；各版本的变更记录在其 README |
| [`tools/`](./tools/) | M0 | `doctor` 环境自检：依赖白名单、只读挂载、可写白名单、不写死路径、昇腾算子逐项 |
| [`panel_io/`](./panel_io/) | M1 | meta 解析、面板读写、01 §10 的全部校验项、合成面板生成器、三套互不相同的哈希 |
| [`evaluator/`](./evaluator/) | M2 | AUC/AP/阈值/Top-k lift、配对 bootstrap、判定三前提（含读取记录的签名核对）、σ₀ 与 T、五种结局 |
| [`ledger/`](./ledger/) | M3 | `UsageLedger`：所有面板读取都经过它，`data_usage`（03 §1）用于与启动器签名记录对账 |
| [`adapters/`](./adapters/) | M5、M7 | Yambda 与 VK 周表、单任务面板、训练与推理视图 |
| [`gbdt/`](./gbdt/) | 对照 | 活跃量、树模型及平均秩融合 |
| [`rsi/`](./rsi/) | M9 启动 | 受监督的合成闭环、正式预检、双期评测、谱系预算、回执与草稿核验 |
| [m8-original](https://github.com/risogorrindo634-commits/panel-lab/tree/m8-original) | M8 历史 | 只复现旧批次与[历史预算](doc/archive/YAMBDA.md#在同一轮累计试验次数和卡时)，不随模型包交付 |
| [`model/`](./model/) | M4 | 配置与 recipe、批转张量、按位置归一化、`PARAM_GROUPS` 按组继承、训练循环 |
| `train.py` / `predict.py` | M3 | 03 §1 的两个入口；`train_report.json` 与 `predict_report.json` |
| [`launcher/`](./launcher/) | 受保护 | 03§1.1 的启动器：只收隔离视图，生成并签名 `access_log.json`，登记试验与卡时，封存产物（`python3 -m launcher`） |
| [`recipes/`](./recipes/) | M3 | 超参数和训练流程（只有 JSON，白名单里没有 yaml）；`auto/` 留给 M9 |
| [tests/](tests/) | 验收 | 契约样例、反例和端到端检查 |
