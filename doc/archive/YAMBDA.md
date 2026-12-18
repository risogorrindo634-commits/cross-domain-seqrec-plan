# Yambda 单域试验

> 本文仅记录 [M8 原版](https://github.com/risogorrindo634-commits/panel-lab/blob/m8-original/YAMBDA.md)。以下命令在标签 `m8-original` 的独立副本执行，产物只供历史复现。当前主干请使用 [M9 启动说明](../../M9-START.md)。

本入口在 Linux 上使用 Python 3.11+。面板准备需要 numpy、pandas 和 pyarrow。神经网络需要 torch、safetensors 和匹配的昇腾环境。树模型需要 LightGBM。执行器用文件锁避免并发启动同一轮。当前仅支持由人发起的 L0 单问题试验。它不会改代码、调预算或启动下一轮。

面板准备的 `build.json` 在每个锚点同时给出 `users` 和 `within_bridge_user_range`。按 01 §2，以完整面板用户数是否在 10 万到 500 万之间（含端点）报告该项覆盖。小面板可用于开发，其成功不证明规模达标。这个字段与训练和评测资格无关，VK 共用相同口径。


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

## 五锚点、用户分群与多任务监督

YAM-JOINT-01 沿用 500M 的 12 周、85 列会话面板和原 A03 清单，A03 已用于开发。单锚点用 A02。五锚点依次为 A01、R13、R15、R17、A02，特征末周为 11、13、15、17、19，主标签最晚第 23 周可用。各窗的训练和验证按同一用户哈希分开，只报告最晚训练窗 A02 的验证指标。统计量按每窗实际训练用户拟合，全部窗的批次按种子混排。训练报告分别给出样本条数、去重人数和分窗训练用户摘要。

| 结构 | 单锚点 | 五锚点 |
| --- | --- | --- |
| 折线投影和有效收听历史 | hinge_J | joint_J |
| 增加四个分群专家 | joint_G | joint_E |
| 增加三个辅助任务 | joint_L | joint_M |
| 同时增加专家和辅助任务 | joint_H | joint_T |

另以 joint_K 跑两轮五锚点训练，供比较近似更新步数的影响。其余各组固定十轮，三个种子独立打分。专家层以近期有效收听规模和周间集中度初始化分群倾向，再用八个历史统计量学习软路由，验证报告提供平均权重、标准差和最大权重对应的人数。所有分支共用一个训练图，推理只取主任务头。

辅助任务均沿用主任务资格。silent_1w 在次周没有有效收听时为正，次周末发布。drop_days_50 和 drop_75 分别判断未来四周的有效收听天数下降超过一半、有效收听量下降超过四分之三，第四周末发布。读取器根据各窗主任务可用期选择能读的任务。每条样本的损失是主任务 BCE 加上可用辅助项平均 BCE 的一半，缺席任务和空标签不计，补位行整行不计。

按以下顺序独立挂载输入。构建端使用原始事件，训练端只需要 train，预测端只需要 inference/A03 和网络权重，树基线只用 train 和 inference/A03。完整 A03 只交给评测进程。下例展示主比较，调用者指定所有路径。单锚点训练只保留最后一个 --panel，单锚点树移除 --joint。不同配方和种子可在相互隔离的可见卡上并行运行。

```bash
python -m adapters.yambda "$EVENTS" "$WEEKLY" --detail
python -m adapters.panels "$WEEKLY" "$PANELS" 500m --detail session --joint

for seed in 17 29 43; do
  python -m train --require-npu --task drop_50 --seed "$seed" --recipe recipes/joint_T.json \
    --panel "$TRAIN/A01" --panel "$TRAIN/R13" --panel "$TRAIN/R15" --panel "$TRAIN/R17" \
    --panel "$TRAIN/A02" --out "$MODELS/seed_$seed"
done

for seed in 17 29 43; do
  python -m predict --model "$MODELS/seed_$seed" --panel "$INFER" --task drop_50 --out "$PRED/seed_$seed"
  cp "$MODELS/seed_$seed/train_report.json" "$PRED/seed_$seed/"
done

python -m gbdt.joint --train "$TRAIN" --inference "$INFER" --out "$BASE" --joint
python -m rsi.joint --candidate "$PRED" --reference "$BASE/gbdt" --panel "$INFER" --recipe recipes/joint_T.json
python -m evaluator.cli compare --panel "$EVAL" --task drop_50 --view oot --expect 更高 \
  --candidate "$PRED" --reference "$BASE/gbdt" --n-boot 1000 --seed 0 --out "$COMPARISON"
```

同窗树使用全部周、日及会话列和既有四项活动统计。训练侧按 A02 留出用户的评测器 AUC，从 7 或 31 叶与 50、150 或 300 轮的六种组合中固定一项。主比较是 joint_T 对五锚点树，另报各项消融。按评测器报告绝对 AUC 增量、AP 增量和配对区间，不按时间外结果调参。

### 5B 扩量

YAM-JOINT-02 使用 5B 的原始合并事件流重新构建同样的六个锚点。仍以五锚点组合网络对同窗树为主比较。另跑单锚基础、五锚基础和单锚树作对照。两档用户可重叠，按规模分别记账和评测，不构成两次独立确认。

```bash
python -m adapters.yambda "$EVENTS_5B" "$WEEKLY_5B" --detail
python -m adapters.panels "$WEEKLY_5B" "$PANELS_5B" 5b --detail session --joint
```

训练、推理和核对使用上一节的独立入口，把输入全部换为 5B 视图并指定新的输出目录。昇腾实验给 train 和 predict 都加上 `--require-npu`，禁止某个进程静默回退。服务器可为各配方和种子分配独立的可见设备。每个种子的预测只使用该种子训练出的权重。

[读取器与校验器](../../panel_io/bridge.py)按数据集名选择分片布局。准备端登记为 `yambda_500m`、`yambda_5b` 或 [`vk_ur01_eighth`](VK.md) 时，必须让同一用户的完整周期连续存放在同一片内，用户编号在片内及片间严格递增。即使仅有一个文件，也须满足这一约束。

500M 和 5B 的周期特征都按整人分片，在校验、归一化、训练和推理时逐片读取，包括收听配方使用的曲目枚举。同一用户的全部周期放在同一片。枚举直接解码为整数，历史标签的未知状态独立于出席标志。若有静态表，按用户标识对齐，重复或缺少用户时拒绝读取。用户索引、静态表、训练标签和顺序仍驻内存。50M、原始事件预处理和树的矩阵构造不在这项保证内。

500M 通过训练入口时默认按原有全局顺序置乱。每个并发进程在自己的 `--out` 下暂存各窗训练特征，退出时关闭临时文件。一个训练用户在一窗需要的字节数如下，各窗按实际训练人数累加。

- 只有周期数值列时，周数乘以（数值列数 + 1）再乘以 4。
- 有周期枚举或历史标签时，周数乘以 `4 × (数值列数 + 历史标签列数 + 1) + 8 × 枚举列数`，再按整人向上对齐到 8 字节。历史空值随原值暂存，到出批时拆分成值和已知掩码。暂存不包含用户 ID、静态表或监督目标。

报告的 `training_order` 记录各窗实际读序。直接使用账本时默认洗牌按分片和片内两级执行。要复现训练入口的全局读序，传入 `stream_order="global"` 并在 `reader.stage_features(out)` 作用域中迭代。

5B 视图要求分片内包含用户的完整周期，片间按用户严格递增。训练先洗分片、再洗片内用户，批次跨片衔接，整窗只补齐一次。该顺序按种子复现，与小面板的全局洗牌策略有差别。校验按片检查数值和顺序，跨片检查用户唯一性并核对完整的标签与应评清单。树基线在输出目录下使用临时磁盘映射，退出时释放，需要预留矩阵的磁盘空间。

定标时每个叶数固定训练到 300 轮，分别用第 50、150、300 轮的前缀打分，完整比较六个事前登记的配置。每种叶数的拟合开销只计一次。正式比较按选定配置重新训练三个种子。

### 五窗事件输入与同输入树

500M 和 5B 共用以下入口。五窗使用 A01、R13、R15、R17、A02 训练，A03 只用于推理和独立评测。下面两种输入分别准备，各目录必须互相独立。

```bash
python -m adapters.yambda "$EVENTS_5B" "$LISTEN_WEEKLY" --listens
python -m adapters.panels "$LISTEN_WEEKLY" "$LISTEN_VIEWS" 5b --detail listens --joint
python -m adapters.yambda "$EVENTS_5B" "$SESSION_WEEKLY" --sessions
python -m adapters.panels "$SESSION_WEEKLY" "$BEHAVIOR_VIEWS" 5b --detail behavior --joint
```

| 输入 | 每周布局 | 对应神经网络配方 | 树基线 |
| --- | --- | --- | --- |
| session | 85 列会话基础统计 | joint_T | 五窗或仅 A02 |
| [listens](../../adapters/LISTENS.md) | 145 列数值和 24 列曲目枚举 | listen_I | 五窗或仅 A02，288 个展平位置全部按类别登记 |
| [behavior](../../adapters/SESSION.md) | 221 列数值，含兴趣、质量、场内行为 | session_T | 五窗或仅 A02 |
| [冻结曲目](../../adapters/ITEM_SSL.md) | 85 列基础统计与 112 列日向量 | context_T | 仅 A02，A03 复用向量 |

五窗事件训练时，复制对应单窗 JSON 配方到新的显式路径，将 `train.joint` 设为 `true`，保留其余超参数。使用上文五窗命令，在训练和对账两处传入同一份新配方。单窗沿用原事件配方，仅传入 A02，对照树去掉 `--joint`。上述各组树都用 `gbdt.joint`。冻结向量在 A01 与 A02 的坐标系不同，禁止拼接拟合。五窗程序不接收任意静态表或历史标签列。

`rsi.joint` 检查树、网络、推理面板的列定义和冻结向量摘要，并核对两侧各训练窗的隔离视图回执摘要。推理视图也要与两份报告一致。旧报告缺少这些凭据时需要重新生成，不能只看人群和日期相同就补填。请在同一准备产物上对照，重新分片会改变回执。

树输入每行按 `(12 × (列数 + 1) + 4) × 4` 字节预留。5B 还需考虑跨窗合并矩阵、验证切片、类别编码和建树内存。文件分片不能限制原始聚合、曲目词表及邻曲计数表的峰值。上述布局允许比较，能否提升目标指标需要独立评测。

### 在空闲卡上并行跑固定消融

训练进程仍然只看各自分配的一张卡。每次用一个配方、一个种子独立训练，保留原批量和学习率。调用方先隔离训练视图和已分配的设备，再把容器内的逻辑卡号传给 `--slots`。例如下面用两张卡执行六项训练，`BUILD_ID` 应同时标明不可变的源码版本和运行环境。

```bash
python -m rsi.parallel --task drop_50 --version "$BUILD_ID" \
  --panel "$TRAIN/A01" --panel "$TRAIN/R13" --panel "$TRAIN/R15" \
  --panel "$TRAIN/R17" --panel "$TRAIN/A02" \
  --recipe J=recipes/joint_J.json --recipe T=recipes/joint_T.json \
  --seeds 17 29 43 --slots 0 1 --out "$BATCH"
```

- 每张卡完成一项就取下一项。每次调用都要求昇腾，默认单次最多 7,200 秒，在首次制定计划时可用 `--timeout` 缩短。续跑须保留相同的时限。单项子进程报错或超时只停该卡。输入、账本或输出校验失败时，整组停止发放新任务。已启动的其他进程仍会写回结果。
- 输出目录独占。`plan.json` 冻结有序任务、训练视图回执摘要、完整配方、版本、源码清单与时限。两个不同短名不得登记同一份规范化 JSON。`trials.json` 记录每次调用的逻辑卡号、状态、耗时、卡时与产物摘要。每次训练的日志和产物在 `$BATCH/<配方名>/seed_<种子>/`。预测示例中的 `MODELS` 可改指 `$BATCH/T`。
- `source` 逐文件记录两个入口、`tools/env_policy.py` 及其中登记的业务包内 Python 源文件的相对路径和 SHA-256。在同一目录内，源码增删或更改会阻止续跑。训练在已检查的安装根目录启动，输入和输出参数仍按调用时的路径解析。运行期间请只读挂载源码。清单检查不能判断外部依赖、驱动或两个检查时刻之间被替换又还原的内容，仍需在 `--version` 标明环境版本。
- 调度先登记任务，再建目录和写入配方。正常完成的摘要包含 `train.log`，失败时尽可能保留已有日志摘要。进程内只看得到 `npu:0`。可按 `--slots` 的顺序传入 `--host-slots`，将调度方声明的宿主号写在单次产物的 `assignment.json` 并核对摘要。此声明不改变设备可见性，不能证明实际硬件归属。没有声明时仅登记逻辑号。旧版计划不含完整源码或日志摘要，须归档并在新目录开始，不能原地补写历史证明。
- 可用 `--max-new 1` 先跑一项，再移除该参数，按新的可用卡数改 `--slots` 继续。重入会复核已有记录和文件，只发从未启动的任务。默认遇到失败记录停止。对日志、配方和失败目录文件摘要都可核对的子进程超时或退出错误，可显式加 `--continue-pending`，跳过封存的失败项，完成从未启动的任务。命令仍报告批次不完整并返回非零，完整评估继续拒绝。输入变化、准备失败、在途残留或回执损坏仍须停下核查。已启动过的失败项不原地重发，获准补做时用同一轮的新批次，只指定缺少的配方和种子。
- 入口不选模、不预测、不做评测。五锚点下 R17 的主标签到第 21 周才可用，A02 留出指标只供训练侧诊断。若要严格回放第 19 周末，训练只能挂载 A01、R13、R15。冻结后再由独立进程核对 A02。

### 在同一轮累计试验次数和卡时

`rsi.parallel` 可使用跨批次的 [03 §4.2 预算](https://github.com/risogorrindo634-commits/panel-lab/blob/m8-original/rsi/budget.py)。先在输出目录外准备 JSON，由 `BUDGET` 指向这个文件。候选名与配方的短名相同。每个候选的父候选在首次运行前声明，根的父候选用 `null`。本例中的 `T` 是 `J` 的子候选。契约没有填写总卡时上限时，`max_card_hours` 可为 `null`，只登记用量。有明确额度才填正数，单位为 NPU 卡时。

```json
{
  "round": "weekly",
  "max_card_hours": null,
  "parents": {"J": null, "T": "J"}
}
```

下例把同一轮分为两批，同一批次重入时保留原来的 `--batch-id`。两个批次的输出分别在 `$RUN/batches/base` 与 `$RUN/batches/variant`。完整评估时传入对应的批次目录。

```bash
for arm in J T
do
  case "$arm" in
    J) batch=base ;;
    T) batch=variant ;;
  esac
  python -m rsi.parallel --task drop_50 --version "$BUILD_ID" \
    --panel "$TRAIN/A01" --panel "$TRAIN/R13" --panel "$TRAIN/R15" \
    --panel "$TRAIN/R17" --panel "$TRAIN/A02" \
    --recipe "$arm=recipes/joint_$arm.json" --seeds 17 29 43 --slots 0 1 \
    --budget-plan "$BUDGET" --batch-id "$batch" --out "$RUN" || exit 1
done
```

- `round.json` 冻结父链和额度，保存批次计划及记录的摘要。`summary.total` 覆盖整轮，`summary.candidates` 按候选列出自身与父链的启动次数、已用和已预留卡时。父链不含兄弟候选。超过 50 次标记 `requires_locked_anchor`，仍需人工决定是否开锁定锚点并按 02 §6 评测。执行器不会开锁、晋级或决定下一轮。
- 只有共享同一输出根、采用该计划的作业才在一起扣减。文件系统需支持跨进程文件锁。不同根、独立执行器和历史目录要另行对账。批次之间不共用训练锁。发放时按每个单卡任务的冻结时限全额预留，余额不足则拒绝发放。进程结束后按实际墙钟时间结算，包括训练失败，启动前的目录或输入错误记零次。预留不能限制进程清理和产物校验的耗时，实际超额仍按实记录。
- 同一候选在不同批次保持同一份源码、任务和规范化配方。更换版本后请核对原轮次的候选归属。轮次摘要与历史批次不一致时停止发放，不删除旧试验，也不自动释放未结算的在途额度。未指定轮次时仍使用前面的独立批次模式。

### 早期三窗的复听分支和区间监督

这组可选配方固定回放第 19 周末。周号从 0 开始，只在第 11、13、15 周末截取十二周输入。每窗的主标签用其后四周，最后一次训练标签在第 19 周末可用。准备端仅导出 A01、R13、R15 训练视图与 A02 无标签推理视图，保留完整面板给独立评测进程。按用户固定划分验证集。训练从头开始，推理只输出 drop_50。

```bash
python -m adapters.yambda "$EVENTS" "$WEEKLY" --repertoire
python -m adapters.panels "$WEEKLY" "$PANELS" 500m --joint --detail repertoire
```

也支持将规模参数改为 5b。每次使用全新输出目录。周表只保留第 0 至 23 周，第 20 至 23 周只供准备标签。每次有效收听按同一用户、曲目过去 28 天内听过的不同日期数分为 0、1、2 至 3、至少 4 天四组，不含当天。每天每组记录有效次数、主动播放数、播放至少九成的次数、曲目数、同曲当日听满三次的播放总数、单曲最大播放数和播放秒数。每窗前四周的复听列清零，保证回看不越过左边界。85 列原输入和 196 列新增输入分别编码。复听分支最后一层初值为零。

令 H 和 F 分别为锚点前后四周的有效收听次数，前四周包含锚点。只对 H 至少为 20 的人监督。阈值标签按整数比较 16F < kH，k 依次为 2、4、6、7、8、9、10、12、14。4 和 8 沿用重度下降和主任务。模型围绕主任务分数构造八个有序阈值，按相邻累计概率之差得到十个互斥区间。mass 在四项联合损失上增加权重 0.25 的区间负对数似然。control 使用原四项损失，七个新增阈值不参与梯度。所有组仍读取相同的训练面板和标签，以便校验顺序和发布期。

| 配方 | 时间注意力层数 | 复听分支 | 监督 |
| --- | ---: | --- | --- |
| TB | 0 | 屏蔽 | control |
| TF | 0 | 启用 | control |
| TA | 1 | 屏蔽 | control |
| TC | 1 | 启用 | control |
| TO | 1 | 屏蔽 | mass |
| TH | 1 | 启用 | mass |
| CK | 1 | 启用 | mass |

CK 将 TH 的投影和折线换成按列时间编码、8 段嵌入、列混合及基础列线性捷径。两者同时改变了输入编码和捷径，差值不能单独归因给其中一个开关。要单独检查捷径，可在 CK 副本中仅关闭 `use_shortcut`，保留同样的训练人群和随机种子。用下方并行命令加入 `--recipe CK=recipes/joint_CK.json`，对照树时用相同种子并指定 `--arm CK`。入口只输出单网分数，树单独评估。

#### 其他事件分支也可以接列轴

在 `context_H/T`、`session_I/Q/B/T`、`listen_F/E/I/R` 的配方副本中，将 `input_layer` 改成 `columns`，设 `hinge=false`、`n_bins=8`，按对照决定是否开启 `use_shortcut`。分别沿用各自的完整事件面板。一次只能打开一种事件布局，投影配方与旧权重仍走原路径。

- 列混合、分箱嵌入和线性捷径共用前 85 列。训练报告中的 `model.n_tokens` 记录完整面板，`memory.column_tokens.encoded_tokens` 在列轴模式记录实际参与编码的列数。完整布局仍参与校验和加载。
- 收听系列的 60 个数值按槽位单独线性投影，四个对照都有这条路径。F 和 E 都不查曲目，I 和 R 共用各自模型内部的曲目表。会话系列的兴趣和质量对照屏蔽后面的事件槽。复听的屏蔽组不会读取扩展列来打分。

```bash
python -m rsi.parallel --task drop_50 --version "$BUILD_ID" \
  --panel "$TRAIN/A01" --panel "$TRAIN/R13" --panel "$TRAIN/R15" \
  --recipe TH=recipes/joint_TH.json --recipe TO=recipes/joint_TO.json \
  --recipe TC=recipes/joint_TC.json --recipe TA=recipes/joint_TA.json \
  --recipe TF=recipes/joint_TF.json --recipe TB=recipes/joint_TB.json \
  --seeds 17 29 43 --slots 0 1 2 3 --out "$BATCH"
python -m predict --model "$BATCH/TH/seed_17" --panel "$INFERENCE/A02" \
  --task drop_50 --out "$PRED" --require-npu
```

上例两条命令分别在训练和推理进程执行。训练仅挂载三份训练视图和显式配方，推理仅挂载冻结模型和 A02 推理视图。指标与配对判定统一交给 evaluator。训练报告中的末窗验证集属于 R15，不能当成 A02 的结果。

六份配方显式使用全局洗牌。训练在各自输出目录内按种子将数值列和出席掩码写入临时文件，再按批读取。文件不含用户编号或标签，离开训练作用域即关闭。每个并发任务需要预留三窗训练记录总数乘以 12 × 282 × 4 字节的可用空间。可用 `stream_order=shard` 对照分片洗牌。省略该字段沿用原读取策略。

### 在相同的 281 列上对照树基线

只做训练侧开发比较时，在上面的面板准备命令末尾添加 `--development`。准备进程另写 `development/A02`，只包含训练用户的标签。原有 `train` 仍只有三窗，`inference/A02` 仍无标签。两个训练进程只挂载三窗及各自需要的配方。模型、计划、评估代码和数据视图的版本必须一致。

1. 先执行上面的网络训练，再以 `TRAIN` 指向同一训练目录。每个种子独立拟合一个梯度提升树模型。树只使用主任务，固定 31 叶、900 轮。它按周展平出席标记和 281 列数值，末尾追加原会话基线的四个固定汇总。网络可用辅助标签和自己的固定变换。
2. 在独立评估进程中，把 `DEV` 指向隔离后的 `development/A02`，`BATCH` 指向完整并行批次，`TREES` 和 `REPORTS` 分别指向树和评估输出的父目录。拟合及评估都使用全新的种子子目录。

```bash
for seed in 17 29 43
do
  python -m rsi.repertoire fit --train "$TRAIN" --seed "$seed" --out "$TREES/seed_$seed"
done
```

```bash
for seed in 17 29 43
do
  python -m rsi.repertoire compare --panel "$DEV" --batch "$BATCH" --arm TH \
    --tree "$TREES/seed_$seed" --out "$REPORTS/seed_$seed"
done
```

评估只接受启用复听的候选，核对训练源码、三窗回执、逐窗入选用户摘要、种子和截止期。网络前向与树打分独立，树进程只收到去掉标签的临时数值矩阵。评估输出 `development.json`，包含同一网络相对树的 150、300、900 轮前缀的 AUC、AP 及按用户配对的区间。默认 1,000 次重采样，另开目录可用 `--n-boot 10000` 复核。三个前缀均报告，不依结果调整训练。评估监督最晚在第 23 周可见，单独登记。训练报告截止期仍是第 19 周。

输入的 25% 训练侧留出由全局用户哈希决定，日期与人群在开发中会复用，不能视为独立锁定评测。三窗拟合的临时数值矩阵每行占 `(12 × 282 + 4) × 4` 字节，评估只为留出用户分配同宽矩阵。临时文件退出时清除，LightGBM 建树所需的内存另计。该入口限定纯数值复听面板。其他已登记的五窗事件布局见[五窗事件输入与同输入树](#五窗事件输入与同输入树)。

### 如何读联合训练报告

- `training_population` 只汇总账本已经批准并排除验证用户之后的主任务训练标签。每个有效的用户和锚点组合计为一行。分母 `rows` 是行数，`users` 是去重人数。`anchors` 分窗列出样本数、正例数和正例率。`by_windows` 按一个人出现在多少个有效训练窗口分组，组内正例率仍以行为分母。同一人的多个标签可能不同。
- 出现次数可能受到较晚窗口任务资格的影响，只供审计。网络输入、损失权重、数据划分和验证指标均不使用该统计。重复窗口产生的行数不能当成独立人数。
- 每轮的 `train_loss` 是实际优化目标，按配方可包含可用辅助任务、区间监督或历史预测损失。`train_main_bce` 只统计同次训练前向的主任务二元交叉熵，排除补位和缺失主标签。纯主任务训练时两者相等。比较泛化能力仍使用独立评测器及同一人群。

### 相邻收听时距

自然停顿、较短的收听、成批记账都可能改变相邻事件的间隔。公开日志不能确定用户意图或真实播放时点。这里把间隔当作可观察的历史记录，检查它在曲库和周内行为之外还能否改善排序。

```bash
python -m adapters.yambda "$EVENTS" "$WEEKLY" --repertoire --interval
python -m adapters.panels "$WEEKLY" "$PANELS" 5b --joint --detail interval --development
```

也可把规模设为 `500m`。从每个用户第一条收听开始，保留同一秒的原顺序，忽略其他反馈动作。每周重新开始，间隔至少 1,800 秒视为新段。只比较同一段内相邻收听。以当前曲时长乘播放百分比估算播放量，超过 100% 的记录也保留。间隔减估算播放量按秒计。

| 顺序 | 分组 |
| --- | --- |
| 1 | 该周第一条或新段首条 |
| 2 | 同一段内与上一条同秒 |
| 3 | 间隔为正，差值小于 −5 秒 |
| 4 | 间隔为正，差值在闭区间 [−5, 5] 秒 |
| 5 | 间隔为正，差值大于 5 秒 |

每组依次统计播放次数、有效次数、自然来源有效次数、至少九成的次数、低于一成的次数、同段上一条有效的次数。首条的上一条有效次数恒为零。30 个新列接在原 281 列后面。时距只用当周，保留前四周的值，原复听列仍清零。第 20 周起不计算这两类特征。

训练时只挂载 `$PANELS/train`，在训练进程内记为 `$TRAIN`。下面六个配方都保留 TH、十一项监督和独立主头。每个模型独立训练。新增网络先分档编码，再比较三段四周及末周，最后加到原有分群专家的输入上。

```bash
python -m rsi.parallel --task drop_50 --version "$BUILD_ID" \
  --panel "$TRAIN/A01" --panel "$TRAIN/R13" --panel "$TRAIN/R15" \
  --recipe DM=recipes/joint_DM.json --recipe DF=recipes/joint_DF.json \
  --recipe DZ=recipes/joint_DZ.json --recipe DB=recipes/joint_DB.json \
  --recipe DN=recipes/joint_DN.json --recipe DQ=recipes/joint_DQ.json \
  --seeds 17 29 43 --slots 0 1 2 3 --out "$BATCH"
```

| 配方 | 时距分支实际使用的记录 |
| --- | --- |
| DM | 屏蔽全部 30 列 |
| DF | 五组、六项统计齐全 |
| DZ | 保留段首和同秒，将正间隔合成一组 |
| DB | 只区分段首和其余记录 |
| DN | 保留五组，每组只看播放次数 |
| DQ | 保留五组，每组只看播放和有效次数 |

按上节 `rsi.repertoire fit` 和 `compare` 的命令运行同输入树，网络臂改为 `DF`。树读取全部 311 列，不接收任何模型分数。另用独立目录在 `fit` 时加 `--augmented`，按同一组种子再做一次对照。这个选项对 281 列与 311 列均可用，按活跃量、个人分布和分群先验补 48 列，按四个时段、四种复听档分别补 13 项汇总及非空标志，共 272 列。都由既有输入直接计算。增强树仍只接受主任务监督。报告登记树列宽、是否增强和时距模式，比较时逐项核对。没有为消融臂删减树的输入。

311 列的全局洗牌每个样本需为 12 × 312 个单精度值预留空间。普通树临时矩阵每行 3,748 个单精度值，增强树每行 4,020 个。各模型的训练文件分开保存。

### 首窗冻结的每周曲目方向

这一组只使用 Yambda 5b。三窗训练与 A02 推理共用第 11 周末的同一份自监督词表。带日曲目上下文的分层模型有自己的冻结约定，见[按日汇总的方案](../../adapters/ITEM_SSL.md)。两种面板不能互换。

准备进程使用同一份原始合并事件文件。指定三个新输出位置 `EARLY`、`WEEKLY` 和 `PANELS`。

```bash
python -m adapters.item_ssl "$EVENTS" "$EARLY" --scale 5b --end 11
python -m adapters.yambda "$EVENTS" "$WEEKLY" --repertoire --interval --early-items "$EARLY"
python -m adapters.panels "$WEEKLY" "$PANELS" 5b --joint --detail taste --development
```

先按首窗词表对每首曲目的 16 维向量做等权去中心，再逐曲除以模长，分母下限为 `1e-6`。在原 311 列之后追加以下 35 列，保留负值和原始比例。只计算第 0 到 19 周的曲目明细。

| 列 | 每个用户周内的定义 |
| --- | --- |
| `c_311` 到 `c_326` | 全部已知收听的曲目向量均值，同曲重复收听重复计入 |
| `c_327` 到 `c_342` | 播放比例至少 50% 的已知收听的曲目向量均值 |
| `c_343` | 已知收听数除以全部收听数 |
| `c_344` | 已知有效收听数除以有效收听数 |
| `c_345` | 已知有效收听数除以已知收听数 |

分母为零时对应的均值或比例为零。未知曲目只影响覆盖率。准备端核对首窗的曲目集合、每周收听数、拟合日期与文件摘要。周表的 Parquet 元数据 `early_item_context` 传递拟合记录，重新导出周表时必须保留。面板指纹绑定词表文件摘要，跨锚点训练、预测和基线评估均核对。首窗拟合只读取历史收听，包含当时可见的无标签历史，不能把该实验解释为新用户冷启动验证。

训练进程只挂载 `$PANELS/train` 并记为 `$TRAIN`。以下四个配方均保留 DF 的时距分支、复听和十一项监督。投影只读取前 85 列，新列只能经过曲目分支。每个配方单独训练和推理。

```bash
python -m rsi.parallel --task drop_50 --version "$BUILD_ID" \
  --panel "$TRAIN/A01" --panel "$TRAIN/R13" --panel "$TRAIN/R15" \
  --recipe BM=recipes/joint_BM.json --recipe BK=recipes/joint_BK.json \
  --recipe BA=recipes/joint_BA.json --recipe BQ=recipes/joint_BQ.json \
  --seeds 17 29 43 --slots 0 1 2 3 --out "$BATCH"
```

| 配方 | 曲目分支 |
| --- | --- |
| BM | 关闭 |
| BK | 仅使用三项比例 |
| BA | 使用三项比例，方向只取全部已知收听 |
| BQ | 使用三项比例和两类方向，建模有效收听相对于全部收听的偏移 |

分支比较相邻周和更早周的方向，读出三个四周片段与末周的变化。最后一层从零开始，使四个配方的初始主头输出可直接核对。每批 2,048 个样本，全局洗牌每个样本需要暂存 12 × 347 个单精度值。

使用上文的 `rsi.repertoire fit` 和 `compare`，将 `--arm` 换成相应配方。树始终读取全部 346 列，普通树每行 4,168 个单精度值，另开目录用 `--augmented` 得到 4,440 列。树只使用主任务标签。评估进程独立挂载 `development/A02`，其训练侧留出只能用于开发比较。

### 曲目分支的参数平均对照

单独比较 [BQ](../../recipes/joint_BQ.json) 和 [VQ](../../recipes/joint_VQ.json) 时，在上述命令中使用 `--recipe BQ=recipes/joint_BQ.json --recipe VQ=recipes/joint_VQ.json`，指定新的输出目录，按可用设备设置 `--slots`。两个配方使用相同的输入、模型、监督和学习率。VQ 增加 `train.ema_samples`，取 466,000 个有效样本作为固定衰减尺度。在其他规模的面板上该值不随人数自动调整。

设一步中有 n 个有效主任务样本。每步更新后，原有平均参数的系数为 exp(−n / 466000)，新参数的系数为一减去该值。平均参数从训练开始时的模型初始化。末轮验证与落盘使用同一份平均参数。辅助任务数目对 n 没有影响。比较时核对累计有效样本、每轮更新次数和用户读取顺序。
