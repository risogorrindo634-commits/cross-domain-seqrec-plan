# 跨域迁移实验方案：Yambda-5B 与 VK-LSVD

现行方案是 [面板格式实验方案.md](./面板格式实验方案.md)，按 [Thought 仓库](https://github.com/risogorrindo634-commits/Thought) 里的项目契约（contracts/01–06）重写。

契约只认"用户面板"格式，也就是每行一个用户一个周期、列是数值枚举和历史标签、没有物品轴；指标只有 AUC 和 AP；判定走配对 bootstrap。两个公开数据集在这里的角色是**桥数据集**：覆盖内部数据的形状范围、把契约 04 第 6 节的数据陷阱造出来、把代码送回内网。跨域迁移本身是次要问题，而且先验是不会有收益。

内容包括：

- 目标与定位，契约硬约束清单
- 两个适配器的面板列设计，锚点排布与周期号
- 三个任务的标签定义，数据陷阱与金丝雀回填列
- 模型结构、`train` / `predict` 接口、训练配方
- 实验矩阵与问题表，评测与判定口径
- 资源预算与登记，新仓结构与五条问题说明
- 风险与待核实

[技术实现方案.md](./技术实现方案.md) 是开工前的一次审视加落地方案。前半是从深度学习角度对面板格式方案的审视，最硬的一条是输入层把宽表一次线性投影会抹掉契约 04 §2.3 说的那点残余信息；并把目标定成数字：非饱和任务的时间外 AUC 要比「调好的 GBDT 加秩平均融合」高 0.010 以上，并说清证据在哪里不支持这个目标。后半分两层写实现：模型层（目录、关键签名、分段线性数值嵌入、让 `data_usage` 结构上填不错的 `UsageLedger`），以及一层薄的 Agent 使能层 `rsi/`（四个角色、结构化回执、按改动类分的自主级别、十一条代码级护栏、三类金丝雀、五道人工闸门、M0 到 M10 的里程碑与验收）。

上一版的序列推荐方案（NDCG@10、共享语义 ID 码本、faiss 全库排序）与契约的面板格式不是一类问题，已作废并从仓库里删除。两版的逐项差异见面板格式方案最后一节。

## 代码

单任务训练、昇腾单卡检查和两个单域试验入口已经接通。运行条件和隔离方式见 [Yambda 单域试验](./YAMBDA.md)及 [VK 单域试验](./VK.md)。

接手改代码前先看 [AGENTS.md](./AGENTS.md)：三条红线、不变量清单（每条配一个反例测试）、起环境的两个坑、四条必跑的命令，以及现在几处说不通的留白。

| 目录 | 里程碑 | 做什么 |
| --- | --- | --- |
| [`contracts/`](./contracts/) | M0 | 六份契约原文的只读参照，逐字节复制，不在这里改 |
| [`tools/`](./tools/) | M0 | `doctor` 环境自检：依赖白名单、只读挂载、可写白名单、不写死路径、昇腾算子逐项 |
| [`panel_io/`](./panel_io/) | M1 | meta 解析、面板读写、01 §10 的全部校验项、合成面板生成器、三套互不相同的哈希 |
| [`evaluator/`](./evaluator/) | M2 | AUC/AP/阈值/Top-k lift、配对 bootstrap、判定三前提、σ₀ 与 T、五种结局 |
| [`ledger/`](./ledger/) | M3 | `UsageLedger`：所有面板读取都经过它，`data_usage`（03 §1）因此填不错 |
| [`adapters/`](./adapters/) | M5、M7 | Yambda 与 VK 周表、单任务面板、训练与推理视图 |
| [`gbdt/`](./gbdt/) | 对照 | 活跃量、树模型及平均秩融合 |
| [`rsi/`](./rsi/) | M9 部分 | L0 固定配方、执行记账、评测核对、回执与成本汇总 |
| [`model/`](./model/) | M4 | 配置与 recipe、批转张量、按位置归一化、`PARAM_GROUPS` 按组继承、训练循环 |
| `train.py` / `predict.py` | M3 | 03 §1 的两个入口；`train_report.json` 与 `predict_report.json` |
| [`recipes/`](./recipes/) | M3 | 超参数和训练流程（只有 JSON，白名单里没有 yaml）；`auto/` 留给 M9 |
| [`tests/`](./tests/) | — | 校验器每条规则一个反例；02 §8 的七个判定样例加三个前提样例全部复现 |

```bash
python3 -m tools.doctor              # 环境自检，--strict 让警告也算失败
python3 -m evaluator.cli samples     # 复现 02 §8 的判定样例表
python3 -m panel_io.cli synth out/p  # 造一个合法的小面板（要装 pyarrow）
python3 -m panel_io.cli validate out/p
python3 -m tools.selftest           # M3 自检：合成数据上跑通 train / predict
python3 -m pytest tests/
```

M4 实装分段线性数值嵌入、按列时间编码、跨列混合和线性捷径。训练只支持单任务监督学习。训练资格和归一化人群共用同一份清单。以下三条由代码和测试共同约束。

- `split == 'test'` 读标签直接抛错（01 §8 规则 2）；
- 没从命令行传进来的面板读不到（03 §1：只从显式传入的参数读取）；
- 拿不到 `UsageLedger` 就拿不到 `PanelReader`，所以提不出一个「读了但没登记」的试验。
  `tests/test_usage_ledger.py` 里有一条静态扫描守着这一点。

`tools.selftest` 在合成面板上查八件事：整条路跑通、评测器读得进 `predict` 的输出、特征
真的接到了预测头上、梯度真的在流、`data_usage` 与实际读取一致、读 test 标签抛错、同种子
两次在 1e-4 以内（03 §3）、清单缺人就报错且不写出部分结果。它要装 `torch`、`safetensors`
和 `pyarrow`。

`contracts/` 只读，按要求 1 不做哈希核对，契约的变动靠 git 看。落盘走 parquet 的那条路要装 `pyarrow`；没装它时校验器和评测器照常工作，走内存表，`tests/test_parquet.py` 整个跳过。

昇腾单卡验收运行 `python3 -m tools.ascend_check --limit-gb <显存容量>`。试验日志、指标、模型、数据均留在仓库之外或忽略目录中。

[M8 独立用户复核](M8.md) 说明如何冻结首轮模型、隔离推理和执行 Q6 配对判定。

[M8 纯神经网络对照](NEURAL.md) 说明活动分支、训练侧选型与独立用户验证。
