# M7 · VK 单域试验

本入口复用 [Yambda 试验](YAMBDA.md) 的单卡执行器和评测器。两域分别冻结问题、账本和模型。本次只验证 VK 的单域效果。无跨域初始化或自动晋级。

## 准备

输入为 VK-LSVD 的 ur0.1 周目录和物品表。启动方用只读挂载传入 EVENTS 和 ITEMS。WEEKS 与 PANELS 是两个新目录，准备进程独占写权限。训练不能访问这些目录的上层路径。

```bash
python -m adapters.vk --events "$EVENTS" --items "$ITEMS" --out "$WEEKS" --workers 4
python -m adapters.panels "$WEEKS/weekly.parquet" "$PANELS" vk --clusters "$WEEKS/clusters.json"
```

- 第 0 到 24 周来自 train，25 周来自 validation。按用户编号固定混合取八分之一，用户切分用独立的域盐。工作文件包含抽样交互，须留在准备进程的私有目录。并发数控制同时处理的周数，聚合时每个工作线程需要容纳一周抽样数据及中间数组。
- 每周 18 项原始统计量包括交互数、观看超过十秒次数、完成至少一半次数、六类反馈次数、总观看秒数、平均观看秒数、完成率均值与标准差、视频平均时长和四个时长簇的占比。完成率封顶为 1。统一使用 log1p，再拼接截至该周且限定在窗口内的四周均值、标准差和最大值，共 72 列。
- 只按 0–11 周拟合侧用户的交互频次，对视频时长做一维四簇聚类。固定初值和列序，共用一个聚类文件，训练前核对摘要。时长簇不能解释为内容偏好簇。排除全期排名和训练范围未知的向量。
- 每四周末发布的整月交互总数回填至这四周，作为第 18 号源列（从零开始）。先丢弃整列，再计算滚动统计。校验器核对登记与输出结构，另用改变未来两周的反例检查值泄漏。
- 最近四周含锚点。有效观看至少 20 次才入组，之后四周有效观看次数严格少于一半为正例。B01 观察 0–11 周，标签到 15 周。B02 观察 5–16 周，标签到 20 周。B03 观察 10–21 周，标签到 25 周。B03 仅用作开发评测，没有锁定复核锚点。

## 运行

每段使用独立挂载权限。启动前先检查首锚点拟合人群、任务正例率及数据完整性。CPU 基线挂载 train 目录为 TRAIN，inference/B03 为 INFER。只在 B01 训练侧验证子集选择树的叶数和轮数。执行单卡对照时仅挂载 train/B02 为 FIT、inference/B03 为 INFER。先登记预算与代码镜像，固定 17、29、43 三对种子。首趟可加 --pilot。其余运行规则见 YAMBDA.md。

```bash
python -m gbdt.yambda --scale vk --train "$TRAIN" --inference "$INFER" --out "$BASE"
python -m rsi.run --scale vk --train "$FIT" --predict "$INFER" --out "$RUN" \
  --version "$REV" --image "$IMAGE" --budget "$BUDGET"
```

评测单独挂载 full/B03 为 EVAL，训练结果只读。额外报告两种神经网络相对 GBDT 以及各自平均秩融合的表现。补充项不改变主判定。各问题分开汇总成本。

```bash
python -m rsi.check --root "$RUN" --panel "$EVAL" --out "$REPORT"
python -m rsi.audit --runs "$RUN" --out "$COSTS"
```

### 多卡并发

在同一 Linux 容器中只暴露分配给本次试验的卡。多卡执行前先核验每个 ASCEND_RT_VISIBLE_DEVICES 编号对应单独的可见设备。向 rsi.run 传入 `--slots 4` 可同时跑四个独立单卡作业。每个进程使用自己的逻辑 0 号卡，批大小与优化步数不变。默认串行。如先用 --pilot 跑完第一趟，移除 --pilot 并加 --slots 4 即可分两批完成剩余五趟。

执行器按未完成的作业数均分剩余卡秒，下一批按实际耗时重新计算。任一作业失败，同批作业结算后停止。外层独占运行目录，线程间串行更新账本。运行计划里的 version 对应冻结的训练代码，试验中途更新调度器时另记 runner_sha256。并行缩短的是等待时间，预算按各个作业的卡秒累加。单个模型的分布式训练不在此选项范围内。
