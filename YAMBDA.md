# Yambda 单域试验

本入口在 Linux 上使用 Python 3.11+。面板准备需要 numpy、pandas 和 pyarrow。神经网络需要 torch、safetensors 和匹配的昇腾环境。树模型需要 LightGBM。执行器用文件锁避免并发启动同一轮。当前仅支持由人发起的 L0 单问题试验。它不会改代码、调预算或启动下一轮。

## 观测定义

只读 flat 目录的 multi_event.parquet。时间以相对秒计，每 604800 秒为一周。重复收听计入次数，同一周的曲目数按物品去重。有效收听满足事件为 listen 且播放比例至少为 50%。锚点周及此前三周有效次数为 H，随后四周为 F。H 小于 20 时标签未知，其余样本在 2F < H 时标正。观察窗缺失整周时停止。

每个用户有 12 个位置。特征包含 14 个原始统计量的 log1p 及窗口内截至该期的四周均值、标准差和最大值。缺席期保留 present=0 并将数值清零。无收听时播放比例记零，由收听次数区分。用户按固定哈希跨锚点切分。验证集按独立哈希从训练侧取四分之一。

| 锚点 | 特征 | 标签 | 职责 |
| --- | --- | --- | --- |
| A01 | 0–11 | 12–15 | 训练侧选择树的叶数和轮数 |
| A02 | 8–19 | 20–23 | 监督训练与拟合统计量 |
| A03 | 16–27 | 28–31 | 时间外开发比较 |

A04 不构造。50M 仅用于接通流程。两档数据可能有共同用户，不能当作两次独立验证。这里没有覆盖全量宽表、预训练、多任务或跨域结论。

## 分进程运行

以下变量由启动方显式传入。为每个阶段单独挂载所列输入，输入及代码只读，输出目录可写。准备侧、评测侧可见完整面板。训练和预测容器只挂载训练视图与无标签推理视图。评测与融合分开运行。文件摘要只能检查一致性，权限隔离仍依赖只读挂载和可信的准备进程。

1. 准备侧把 SCALE 设为 50m 或 500m，EVENTS 指向该档合并事件。WEEKLY 是周表文件，PANELS 是新目录。准备产物及其硬链接需要位于同一文件系统。

```bash
python -m adapters.yambda "$EVENTS" "$WEEKLY"
python -m adapters.panels "$WEEKLY" "$PANELS" "$SCALE"
```

2. 在 500m 上单独运行 CPU 对照。TRAIN 指向 train 目录，INFER 指向 inference/A03，BASE 是新输出目录。四项活跃度特征是近四周次数、最后一周次数、前后四周的平滑比值和窗口内无有效收听的周数。树模型使用全部周特征和这四项。调参只用 A01 训练侧验证子集。

```bash
python -m gbdt.yambda --train "$TRAIN" --inference "$INFER" --out "$BASE"
```

3. 仅挂载 train/A02 为 FIT、inference/A03 为 INFER。由启动方记录源码提交 REV、不可变镜像摘要 IMAGE 和单卡秒数上限 BUDGET。确认单卡可用、数据来源和预算后执行。可先在命令末尾加 `--pilot` 仅运行第一趟。继续时只移除该开关，沿用原目录和预算。计划冻结后修改任一项都会被拒绝。50m 一对种子，500m 三对。两臂唯一的模型配置差异是 n_bins 为 0 或 8，参数量随之变化。

```bash
python -m rsi.run --train "$FIT" --predict "$INFER" --scale "$SCALE" \
  --version "$REV" --image "$IMAGE" --budget "$BUDGET" --out "$RUN"
```

每次启动先写账本，完成后记录报告、预测和权重的摘要。已成功的作业可跳过。失败照常计入成本。进程被强杀导致 running 残留时，需人工核实已用卡时，执行器会阻止自动重试。预算对当前执行目录生效，跨目录由人核对总额。

4. 评测进程只读 RUN 和完整的 full/A03，写入独立 REPORT。检查器逐种子校验配方、用途、截止期、用户清单和文件，再调用 evaluator。重复提交同一目录只核对回执。保留 comparison.json 和 decision.json。若评测异常中断，先检查原输出。COSTS 由单独的成本汇总命令写入，可向 --runs 传入多个不同的执行目录，包含演练、失败和复跑。

```bash
python -m rsi.check --root "$RUN" --panel "$EVAL" --out "$REPORT"
python -m rsi.audit --runs "$RUN" --out "$COSTS"
```

5. 500m 的补充比较使用相同用户、种子和评测器。把 ARM 分别设为 linear 和 ple，FUSED 使用独立目录。融合进程不挂载评测标签。

```bash
python -m gbdt.fusion --model "$RUN/$ARM" --gbdt "$BASE/gbdt" --task drop_50 --out "$FUSED"
```

在独立评测进程中，用以下命令分别比较树模型与简单对照、神经网络与树模型、融合与对应单模型。每项使用独立的输出目录。只按预登记主比较生成决定，补充比较不用于选优。

```bash
python -m evaluator.cli compare --panel "$EVAL" --task drop_50 --view oot \
  --candidate "$CANDIDATE" --reference "$REFERENCE" --n-boot 1000 --seed 0 --out "$COMPARISON"
```
