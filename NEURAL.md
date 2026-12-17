# M8 · VK 纯神经网络对照

> 本文仅记录 [M8 原版](https://github.com/risogorrindo634-commits/cross-domain-seqrec-plan/blob/m8-original/NEURAL.md)。以下命令在标签 `m8-original` 的独立副本执行，产物只供历史复现。当前主干请使用 [M9 启动说明](M9-START.md)。

任务为 drop_50。模型面板输入到单个 logit，使用同一监督损失。树模型仅供 evaluator 独立比较。训练、验证和网络推理进程均不得挂载树模型、树预测或完整评测面板。

## 网络

前端对每周数值列做按位置归一化和投影。主干读出锚点期与出席期的平均表示。可选的活动分支直接从同一面板的前十二周计数计算三段四周总量、相对变化、各周平滑占比、相对最近四周均值的偏离、零事件周占比和集中度。它在任务头之前加到读出表示上，随主干共同反向传播。末四周的有效观看量是标签定义的历史基准，特征只使用锚点及以前的数据。

仅对明确约定列含义的桥数据启用。默认关闭，以兼容既有配置。若替换适配器，必须先核对前三列的语义和变换。

| 配方 | 注意力层数 | 活动分支 |
| --- | ---: | --- |
| activity_A | 2 | 关闭 |
| activity_B | 2 | 有效观看 |
| activity_C | 0 | 有效观看 |
| activity_D | 0 | 事件、长观看、有效观看 |

## 预登记与复现

固定原 VK 样本桶 0 的 B02 训练视图，验证用户按训练侧 25% 确定性切分。按结构分配四个进程，每进程独占一张可见卡，依次跑三个种子。下例为单进程串行等价命令。TRAIN、MODELS、SELECTION 由调用方指定。

```bash
for arm in A B C D; do
  for seed in 17 29 43; do
    python -m train --task drop_50 --panel "$TRAIN" --recipe "recipes/activity_$arm.json" --seed "$seed" --out "$MODELS/$arm/seed_$seed"
  done
done
python -m rsi.activity --models "$MODELS" --recipes recipes --out "$SELECTION"
```

只按末轮验证 AUC 的三种子均值选结构，平局按字母序。封存 selection.json 后只预测该结构。独立用户使用原适配器的哈希低三位为 2 的样本。聚合传入 `--frozen "$CLUSTERS" --neural`，生成面板传入 `--holdout --neural`，其余参数沿用 [M8 说明](M8.md)。仅使用其中的面板构建步骤。

在独立环境给 predict 挂载选中模型和 inference/B03。每个种子分别写出分数，保留对应 train_report.json。另在隔离进程使用首轮相同种子的冻结 GBDT 和 gbdt.yambda.read_matrix 生成独立对照分数。禁止平均种子预测。最后只由评测器访问 full/B03。

```bash
python -m evaluator.cli compare --panel "$FULL" --task drop_50 --candidate "$NET" --reference "$REF" --expect 更高 --view oot --seed 0 --n-boot 1000 --out "$REPORT"
```

按 02 §6 判定，另核对平均 ΔAUC 是否达到 0.010。只确认一次，禁止根据 B03 重选结构或种子。本轮只检查同域新用户，不推断其他域上的相对表现。

## 跨期开发验证与历史辅助任务

VK-NN-02 以 C 为对照。E 在主任务读出前加入最近四周的共享编码器。F 和 G 保持 E 结构，分别以 0.1、0.5 的权重叠加历史预测的平滑 L1 损失。训练报告的 train_loss 是总损失，验证损失始终只计算主任务。

历史任务有五对四周窗口。输入从第 0、1、2、3、4 周分别开始，只使用这四周的前三列和出席标记，预测随后四周有效观看总量与当前四周总量的 log1p 差。每对输入独立定标。最晚的目标在索引 11 结束，完全位于模型已读特征内。辅助头无法访问全窗表示，推理只走主任务输出。训练资格沿用主任务人群，历史目标因此也只代表这部分用户。

在原始桶 0 的 B01 训练，沿用上节的种子与四进程命令，将组名替换为 C E F G。B02 验证只取 train 中 val_split 的 25%，与 B01 拟合人群按固定用户哈希互斥。树对照使用 B01 已定的 31 叶和 150 轮。两个验证命令应分别运行，网络验证时不挂载树产物。

```bash
python -m rsi.temporal --panel "$B02" --out "$REF" reference --train "$B01"
python -m rsi.temporal --panel "$B02" --out "$VAL" validate --models "$MODELS" --recipes recipes
```

两份 development.json 的 users 和 n 必须一致。scores 按种子记录 AUC 和 AP。只有候选对 C 和树对照的三种子平均 AUC 均增加至少 0.003 且平均 AP 均上升，才建议独立用户复核。多个候选满足时按平均 AUC 最高、同分按字母序选择。这里只是开发筛选，不给出契约 02 §6 的正式判定。

## 训练人群与退火消融

VK-NN-03 只改变 B01 拟合规模及训练配方，沿用 VK-NN-02 的 B02 验证用户。准备端在原桶 B01 加入两个额外桶中的训练用户，先按全局用户编号及周排序，隔离后只将 train/B01 交给训练进程。保留原桶的完整切分便于 01 §10 校验，验证原桶测试清单摘要未变。额外两桶不得加入测试用户，也不生成之后的锚点。

```bash
python -m adapters.panels "$W0" "$OUT" vk --clusters "$K0" --extra "$W1" "$K1" --extra "$W2" "$K2"
```

W0 至 W2 为三个桶的周表，K0 至 K2 为各自簇文件，必须字节一致。此准备步骤会将三个桶截至第 15 周的记录放在内存排序，仅针对本轮的规模。

| 配方 | 训练视图 | 学习率 | dropout |
| --- | --- | --- | ---: |
| scale_S | 原桶 | 恒定 | 0.15 |
| scale_L | 扩样 | 恒定 | 0.15 |
| scale_H | 扩样 | 按轮次余弦退火 | 0.15 |
| scale_J | 扩样 | 按轮次余弦退火 | 0.30 |

模型和初始学习率沿用 C。退火末轮取初始学习率的十分之一。固定十轮，扩样也会增加优化步数。四进程分别指定独立可见卡，训练命令加 `--require-npu`，防止单进程回退到 CPU。模型目录按 S、L、H、J 分组，各有三个种子。使用上一节的 reference 命令重训扩样树对照，validate 子命令增加 `--scale`。核对原验证用户名单摘要和人数，比较各组与 S 及同规模树的平均 AUC 和 AP。此筛选不能替代独立用户评测。

## 残差层、特征交互与数值投影

VK-NN-04 沿用 J 的扩样 B01 训练人群、批大小、学习率和 dropout。四组均固定训练 18 轮，逐种子独立评测。第一组与 J 比较时，训练步数与退火时长同时变化。

| 配方 | 相对上一组的改动 |
| --- | --- |
| residual_K | 从 J 的十轮延长到十八轮 |
| residual_R | 在读出表示和任务头之间加两个预归一化残差块 |
| residual_X | 每块使用一个额外线性映射与激活后的隐藏表示逐元素相乘 |
| residual_N | 在原数值投影旁加入分段线性投影 |

残差分支更新前做 LayerNorm，直通路径保留原读出。乘性门控与普通残差块的隐藏宽度相同，门控会增加参数。分段投影对归一化后的每列计算三个折点为 −1、0、1 的 ReLU 基函数，与原投影相加。折点固定，不从验证集拟合。非线性变换后再次屏蔽缺席周，避免零填充被负折点变成正激活。默认配方不开启这些分支。

复用上一节扩样的训练视图，分别给 K、R、X、N 分配一张可见 NPU。以下为单组命令。模型目录仅保存这一组的三个种子，四组完成后统一验证。训练与神经网络验证进程均无须挂载树产物。

```bash
for seed in 17 29 43; do
  python -m train --panel "$B01_EXPANDED" --task drop_50 --require-npu --seed "$seed" --recipe "recipes/residual_$arm.json" --out "$MODELS/$arm/seed_$seed"
done
python -m rsi.temporal --panel "$B02" --out "$VAL" validate --models "$MODELS" --recipes recipes --residual
```

与同规模树对照核对开发验证用户名单及人数。三个种子平均验证 AUC 最高的结构优先，同分按 K、R、X、N 排序。开发筛选要求平均 AUC 相对树至少增加 0.003 且平均 AP 提高。另行报告与绝对增量 0.200 的距离。筛选与独立用户时间外判定分开，不能用开发比较代替正式结论。

## 单独验证折线投影

VK-NN-05 只把 J 的 hinge 打开，配方为 [hinge_J.json](recipes/hinge_J.json)。三个固定种子各训练十轮。种子 17 的附加复跑只用于复现检查。开发验证和原 J 使用同一份 B02 训练侧验证名单。用户从未出现在拟合或选型桶中的独立确认使用桶 3，固定原权重。

B02 已用于选型，标签截止第 20 周。因此确认只使用 B03，特征截止第 21 周，标签截止第 25 周。准备端须冻结原时长簇。不要把缺周的周表交给面板构造器。

```bash
python -m adapters.vk --events "$EVENTS" --items "$ITEMS" --frozen "$K0" --out "$WEEKS" --confirm
python -m adapters.panels "$WEEKS/weekly.parquet" "$PANELS" vk --holdout --confirm --clusters "$WEEKS/clusters.json"
```

训练视图仍为扩样 B01。树对照沿用跨期开发验证的训练人群、固定超参和种子，保存原树或重建并逐用户核对开发分数。只给独立的两个推理进程挂载 inference/B03 和各自的模型。树使用 read_matrix 的 B03 推理路径。网络评测报告保留拟合时的 data_usage 并追加选型时 UsageLedger 实际记录的 B02 训练侧验证用途，原训练产物只读。最后一次性用上文的 evaluator.cli compare 命令执行配对判定，分别报告契约结论和绝对 AUC 增量目标。
