# M8 · VK 纯神经网络对照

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
