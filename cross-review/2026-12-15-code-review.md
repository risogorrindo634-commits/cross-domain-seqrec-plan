# 技术评审：三轮汇总（M8 阶段）

本文件是对本仓库的三轮独立只读技术评审的汇总。三轮分别在以下基线上进行：

| 轮次 | 日期 | 基线 | 当轮覆盖的改动 |
|---|---|---|---|
| 第一轮 | 2026-12-14 | `05a4a46`（PR #16 之后） | M0 → M8 的既有主干 |
| 第二轮 | 2026-12-14 | `b1eeb64`（PR #18 之后） | PR #17、#18：多锚点联合训练、分群专家、5B 分片读 |
| 第三轮 | 2026-12-15 | `84c02fc`（PR #19 之后） | PR #19：空闲卡并行执行器 |

**评审方式**：全程只读。每轮重新克隆到一次性工作副本，读代码、读 diff、跑只读命令和测试套件，
不改动仓库任何文件。三轮都没有提交、推分支或改动既有文件。本文件本身是三轮评审结束后应要求新增的，
除它所在的 `cross-review/` 目录外不触碰任何既有文件。

**评审环境的限制**（贯穿三轮，影响所有结论的可信度，请先读）：评审环境只装了 numpy、pandas、pytest，
没有 torch、pyarrow、safetensors，也没有昇腾卡。所以 `pytest tests/` 三轮都是绿的，但三轮都只跑了
221 条，跳过的模块从 7 个涨到 10 个，累计 **157 个测试函数**一次都没有执行。凡是标注"读码判断"的
结论，都没有实际运行验证过。

---

## 一、当前仍未解决的问题

三轮发现合并去重后的现状。**截至 `84c02fc`，第一轮点出的四条阻断级一条都没有修。**

### 阻断级

这四条的共同点是：不修的话，产出的数字要么答非所问，要么本身就是错的，而且从结果上看不出来。

#### 阻断 1：37 条实验配方中有 35 条关掉了四项待验证机制

现状：35 条配方是 `input_layer=projection, n_bins=0, use_shortcut=false, n_layers=0`，
只有 `smoke.json` 和 `wide700.json` 例外。分段线性数值嵌入、列轴输入层、捷径连接、时序层
—— 这四项正是整个方案要验证的对象，而绝大多数配方把它们全部关闭。

按"到底是什么在挡"分类（第三轮复核后的数字）：

| 挡住的原因 | 条数 | 配方 |
|---|---|---|
| `model/config.py` 的互斥块真的挡住 | 10 | `context_H/T`、`listen_E/F/I/R`、`session_B/I/Q/T` |
| 只因配方自己设了 `hinge: true` 才被迫用投影层 | 11 | `hinge_J`、`intraweek_T`、`residual_N`、八条 `joint_*` |
| 什么都没挡，纯粹是配方自己这么选的 | 14 | `activity_A~G`、`residual_K/R/X`、`scale_H/J/L/S` |

**其中 25 条只要改配方就能把四项机制开回来，不需要动代码。** 实测依据见"更正记录"第 1 条。

文件：`recipes/*.json`

#### 阻断 2：`model/config.py` 的互斥块从代码层禁止组合

```python
if model.behavior not in (...) or (model.behavior != "off" and (model.activity != "qualified"
        or model.input_layer != "projection" or model.hierarchy != "off"
        or model.listen_mode != "off" or model.use_shortcut or model.daily_encoder or model.window_encoder)):
    raise ConfigError("01 §3：会话模式需要独立的有效收听投影主干，关闭其他事件分支和捷径")
```

任何打开 `behavior` / `hierarchy` / `listen_mode` 的配方都不能同时用列轴或捷径。
影响上面表里的 10 条。这 10 条改配方没用，要动代码。

文件：`model/config.py:274-285`

#### 阻断 3：VK 时长表用 uint8，超过 255 秒静默回绕

```python
lut = np.zeros(int(keys.max()) + 1, dtype=np.uint8)
lut[keys] = d
```

上游只校验了"非空、为正、不重复"，没有上界检查。实测（numpy 2.5.3）：
`lut[[1,2,3]] = [100, 300, 256]` 得到 `[0, 100, 44, 0, 0]` —— 300 变成 44，256 变成 0，不报错。

污染路径：时长表 → `summarize()` 的 `t * 2 >= d` → `qualified` 列 → `adapters/panels.py` 的
`target()` 读 FIELDS 第 2 列算 `drop_50` 标签。也就是说，任何时长超过 255 秒的物品，
其完播判定和最终标签都是错的。音频/视频时长超过 255 秒是常态，不是边缘情况。

文件：`adapters/vk.py:50`

#### 阻断 4：昇腾上没有任何东西在守 1e-4 同种子可复现

03 §3 要求同种子在昇腾上复现到 1e-4。`seed_everything` 只有：

```python
torch.manual_seed(seed)
np.random.seed(seed % (2**32))
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
```

全仓库 grep `npu.manual_seed｜use_deterministic｜cudnn`：**0 命中**。没有 NPU 侧的种子设置，
没有确定性算子开关。这条不变量目前没有任何代码在守，也没有counterexample 测试覆盖
（`tests/test_ascend_check.py` 的 6 个测试在无 torch 时整模块跳过）。

相关但不解决此问题的改动：`train.py:87` 和 `predict.py:65` 的 `--require-npu` 会在拿不到
昇腾设备时立即停止，堵住了"以为在 NPU 上跑、其实静默回退到 CPU"。这是对的，但与可复现无关。

文件：`model/loop.py:79-85`

### 返工级

| # | 问题 | 文件 | 提出轮次 |
|---|---|---|---|
| R1 | `PanelReader` 把整张面板稠密物化进内存，违反 03 §4.1。**半修**：加了流式分片路径，但只对 `yambda_5b` 生效，VK 和 Yambda 500m 仍整表物化 | `panel_io/reader.py` | 一 |
| R2 | `pa.Table.from_batches([tail, b]).combine_chunks().to_batches()[0]` 只取第一个批次，`combine_chunks()` 返回多批时静默丢数据 | `adapters/yambda.py:131` | 一 |
| R3 | VK 数据集标识三处不一致（`vk_ur01_eighth` / ur0.1 / ur0.01） | `adapters/layout.py:21` 等 | 一 |
| R4 | 金丝雀列检查绑在数据集字符串字面量 `"vk_ur01_eighth"` 上，改名会让检查静默失效 | `panel_io/validate.py:492` | 一 |
| R5 | `train_loss` 在 `forecast_weight` 或 `aux_weight` 打开时不是 BCE，既不可解释也不能跨配方比较 | `model/loop.py:295-298` | 一（二加重） |
| R6 | `AGENTS.md` 第八节停在 M3，第 72 行仍写"当前 299 条"，第 114 行仍写"M0 到 M3 在主干上"，而主干已到 M8 | `AGENTS.md:72,114` | 一 |
| R7 | `pytest tests/` 在缺 torch/pyarrow 时静默只跑一半并返回绿色。三轮跳过模块 7 → 9 → 10，累计 157 个测试函数未执行 | `tests/` | 一（三加重） |
| R8 | 五个联合训练窗口重叠，跨窗重复出现的用户获得约五倍梯度权重；而合格条件 `h >= 20` 与标签相关，合并后训练集相对推理人群富集负例。**合并后的正例率在任何产物里都查不到**（`export_view` 剥掉 `positive_rate`，逐锚点摘要只记 panel/n_train/cutoff/sha256） | `model/joint.py`、`train.py`、`panel_io/views.py:52-57` | 二 |
| R9 | 流式读的闸门是 `meta.dataset == "yambda_5b"` 字符串字面量，散在三个文件里。与 R4 同类，但失败后果是 OOM 而非数值错 | `panel_io/reader.py`、`panel_io/validate.py:538`、`gbdt/joint.py:73` | 二 |
| R10 | 5B 规模只允许数值列（流式路径拒绝 enum/hist/static，树基线要求 85 列全数值，`build()` 要求 `scale=5b` 必须 `detail=session`），收听/行为/物品自监督几支在大规模下无路可走。**是否有意分期未找到书面决定** | `panel_io/reader.py`、`gbdt/joint.py:22-25`、`adapters/panels.py:131-136` | 二 |
| R11 | 并行执行器冻结的 `plan` 只哈希了 `rsi/parallel.py` 自己（`runner` 字段），`train.py`、`model/`、`adapters/`、`panel_io/` 都没进计划，`check_result` 也不比对任何代码版本。同一输出目录分两次跑（文档推荐的用法）若中间改了训练代码，前后两半代码不同且无痕迹。现有防线只有手填的 `--version`：改了会被 `freeze()` 挡住，不改就漏 | `rsi/parallel.py:113-130, 133-180` | 三 |
| R12 | `tests/test_parallel.py` 396 行 16 个测试全部跳过（第 10 行 `importorskip("pyarrow")`）。该模块的全部价值在于"人走开后相信它"，而重入校验、失败记账、卡位隔离出错的方式是**悄悄放行**。真正需要硬件的只有 `launch()`，`plan_for`/`pending_jobs`/`check_result` 都是纯文件与 JSON 逻辑 | `tests/test_parallel.py` | 三 |

### 建议级

| # | 问题 | 文件 |
|---|---|---|
| S1 | 三个种子对共用一次自助抽样权重，削弱了"每一对都要过"的约束力 | `evaluator/paired.py` |
| S2 | 退化重采样被计数但没有设阈值 | `evaluator/paired.py` |
| S3 | `topk_metrics` 的 docstring 与代码在加权 N 的口径上矛盾 | `evaluator/metrics.py` |
| S4 | `面板格式实验方案.md` 在锚点数量和早停登记上与代码不同步 | `面板格式实验方案.md` |
| S5 | VK 38 列问题已从结构上处理（好），但"每锚点 10 万–500 万用户"这条下限没有任何地方在检查 | — |
| S6 | `AnchorBatches.order` 在构造时定死，`PanelReader` 也只在构造时洗一次牌，每个 epoch 的批次顺序完全相同 | `model/joint.py` |
| S7 | `SegmentExperts` 写死数值列下标 2（`numeric[:, :, 2]`）。有 `check_activity` 按名字校验 `meta.columns[:3]` 兜底，但这层保护关系没有写在 `model/joint.py` 里 | `model/joint.py` |
| S8 | `gbdt/joint.py` 的跨窗校验 `if seen.intersection(users[val])` 恒真：循环里每轮都 `kept = users[~val]`，`seen` 结构上不含验证用户。真正起作用的检查在 `train.py` | `gbdt/joint.py:63-64` |
| S9 | 魔数：`len(ref.columns) != 85`、`threads=24 if large else 8`、饱和阈值 `0.92` | `gbdt/joint.py` |
| S10 | `--timeout` 被冻结在 `plan` 里，而 YAMBDA.md 说"可用 `--timeout` 缩短"。重入时实际可改的只有 `--slots` 和 `--max-new` | `rsi/parallel.py`、`YAMBDA.md` |
| S11 | 一次失败永久封住整个输出目录（`pending_jobs` 要求所有旧记录 `state == "done"`）。方向对，但代价是已完成的项要么重跑要么手工拼接。建议加 `--clear-failed <arm>/<seed>`。另：`train.log` 不在 `FILES` 里不参与哈希，而失败目录恰恰是要留给人核查的 | `rsi/parallel.py:183-213` |
| S12 | 没有卡时上限。`rsi/run.py:86-91` 现成的 `reserve(events, budget, max_runs)` 没有被 `rsi/parallel.py` 用上 | `rsi/parallel.py` |
| S13 | 两份各自维护的必备产物清单：`rsi/parallel.py:24` 的 `FILES` 与 `rsi/run.py:20-26` 的 `ARTIFACTS` | 两处 |
| S14 | 物理卡号只存在于 `trials.json`。因 `ASCEND_RT_VISIBLE_DEVICES` 重映射，所有 `train_report.json` 的 `device` 都是 `npu:0`，单看产物无法回溯哪张卡 | `rsi/parallel.py` |
| S15 | 两个短名指向内容相同的配方不会被发现。短名做了大小写不敏感去重，内容没有。`config["sha256"]` 现成在手 | `rsi/parallel.py:95-117` |
| S16 | `worker()` 中 `events.append` 排在建目录和写冻结配方之后，中间任一步失败会留下"有目录无记录"的状态，下次重入时整个目录作废。一次瞬时磁盘错误即可毁掉一个批次。与 S11 同类 | `rsi/parallel.py:277-295` |

---

## 二、已确认做得好、不要改动的地方

这些是三轮里核过、确认正确的设计。改动相关代码时请先读这一节。

### 泄漏闸门（结构性，不是检查）

1. **`UsageLedger` 的结构性保证**：拿不到账本就拿不到 `PanelReader`，所以
   `train_report.json` 的 `data_usage` 不可能填错。三道闸门：读测试标签直接抛错；
   只有已登记的面板能读；读特征的路径碰不到标签（`open_features` 没有 `task` / `split` 参数）。
2. **账本白名单化**（第二轮加强）：`if split != "train": raise LedgerError("01 §8 规则 2：只能读取 train 标签")`
   —— 从"黑名单挡测试标签"改成"白名单只放行训练标签"。同时加了"已登记面板的元数据不能替换"。
3. **辅助任务按可用期过滤**：`visible` 按 `available_at <= limit` 过滤，每个可见任务各自登记一条
   `DataUse` 带自己的截止期。过滤掉的留 `None` 占位而不是删掉，让辅助头位置不错位
   （缺的那列出 NaN 而不是整体左移）。
4. **`panel_io/tables.py` 的 `training_labels()`** 在 parquet 文件层做列投影和行过滤：
   `columns=["user_id","split",*tasks], filters=[("split","==","train")]`。
   未发布的辅助标签列和非训练行根本不进内存，比"读进来再筛"强一个量级。
5. **归一化统计量逐窗只用该窗账本批准的训练用户**：每个锚点各建
   `UserFilter(eligible=reader.selected_users)` 的归一化读者，不跨窗共用统计量。
6. **跨锚点训练/验证交叉守卫**：
   `if unique_users & val_reader.selected_users: raise TrainError("01 §8：锚点间出现训练与验证用户交叉")`
7. **A03 完整留作样本外推理面板**：`rsi/joint.py:38` 的
   `schedule = list(JOINT_ANCHORS.items())[:-1]` 让联合训练只用 A01/R13/R15/R17/A02，
   `guard()` 要求推理面板 `anchor == "A03"` 且 `pred["model_latest_cutoff"] == 23`。
   训练只看到第 23 周之前发布的标签，推理在第 27 周。
8. **`rsi/joint.py` 的 `_uses()` 做精确集合相等**，不是"至少包含"：树基线必须恰好五条 finetune，
   神经网络必须恰好五条 finetune + 五条 norm_stats + 十五条辅助 finetune，多一条少一条都报错。
9. **`rsi/check.py` 的 `guard()`**（单锚点路径）三轮未动，逐种子核对 `data_usage` 恰好两条、
   面板为 A02/B02、`norm_stats` 截到 `ends[1]`、`finetune` 截到 `ends[1]+4` 且 split 为 train。

### 并行执行器（第三轮新增，逐行核过）

10. **`_usage()` 是对账本的独立重算**，不信任 `train.py` 报出来的 `data_usage`，而是从面板 meta
    自己重算一遍再严格相等比对。与 `ledger/usage.py:290-327` 并排核过五项，全部吻合：
    字段集、`split` 的有无（norm_stats 行不带）、窗内行序（先 finetune 后 norm_stats）、
    主辅顺序（`for name in (task, *visible)`）、迟到辅助任务的过滤判据。
11. **对底层读账本的核对期望 `[*expected, last]`**：准确地多出最晚锚点训练侧留出用户的那一次
    重复读取（`data_usage` 去重而账本保留）。能把"恰好多一条、多的是哪一条"说准，
    说明是跑过账本而不是照着猜。
12. **`config["name"] = Path(FILES[0]).stem`**（`rsi/parallel.py:115-116`）——
    **这处很容易被当成笔误删掉，其实是对的。** 子进程读的是冻结副本 `recipe.json`，
    `load_recipe` 在配方没有显式 `name` 时按文件名命名，于是子进程会得到 `"recipe"`；
    父进程提前把自己这份改成同一个值，严格相等才能成立。而 `recipe_sha256` 是对原始 payload
    算的（`model/config.py:324`），不含派生出来的 `name`，所以搬运不影响身份证。
    两件事凑在一起才对，缺一个都会让每一项训练都校验失败。
13. **`ASCEND_RT_VISIBLE_DEVICES` 只设在子进程环境里**（用 `env` 前缀而非改 `os.environ`），
    在新解释器加载 torch 之前生效，不影响父进程和其他并行训练。
14. **`report["devices"] != 1` 和 `device != "npu:0"` 两道检查**钉死单卡，
    保证并行不会偷偷改变单次训练的批量和梯度。这是"并行只是并行，不是分布式训练"这个前提的守卫。
15. **作业按种子交错**（`for seed in args.seeds for arm in recipes`）：批次中途死掉时，
    手上留下的是若干组完整的同种子配对，而不是某一臂的全部种子。对配对比较这个顺序是对的。
16. **全程 fail-closed**：记录乱序或重复、有目录无记录、有记录没跑完、排队期间回执变化、
    计划内容变化，一律拒绝继续而不是尽力而为。符号链接检查铺到了锁、计划、记录、
    作业目录及其父目录和四个产物文件。

### 其他

17. **`panel_io/views.py` 的视图隔离**：训练视图只写 `split == "train"` 标签，推理视图不带标签，
    两者都剥掉 `positive_rate` 和 `n_population`；`verify_view()` 重算清单并断言。
18. **`panel_io/validate.py` 的 `_validate_parts()`**：分片各跑逐行规则，标签和应评清单按整窗跑，
    并检查相邻分片的用户序和"同一用户不跨片"。
19. **`gbdt/joint.py` 的调参只用训练侧留出用户**，并用"同一条提升序列的前缀"
    （`num_iteration=rounds`）省掉重复拟合，最终三个种子仍独立重训。
20. **`adapters/panels.py` 的辅助任务人群一致性校验**：
    `if not lab[name].notna().equals(lab[TASK].notna()): raise`。
    `silent_1w` 的 `available_at = e + 1`（首周中断在 e+1 就已知）而不是一刀切按 e+4，
    且与 `ledger` 和 `rsi/joint.py` 的 `AUX_LAGS` 三处一致。
21. **`model/joint.py` 的 `joint_loss` 逐样本掩码正确**：
    `primary = pad_mask * known[:, 0].float()`，辅助项再乘 `primary[:, None]`，
    主标签缺失的样本不会因为辅助标签存在而混进梯度。
22. **evaluator 整体**（三轮未改）：配对自助法、AUC 的 ties=0.5、与 sklearn 对齐的 AP、
    `T = max(2σ₀, 0.003)` 的判定阈值、四级方向 / 三级问题判定、最少三个种子
    —— 这部分写得严谨。

---

## 三、逐轮记录

### 第一轮（基线 `05a4a46`）

main 当时已从 M0 走到 M8（PR #16 合入），有 18 个远程分支。共提出 17 条：
阻断级 4 条（即上面的阻断 1–4）、返工级 7 条（R1–R7）、建议级 6 条（S1–S5 及一条"不要动"清单）。

当轮核对：`pytest tests/` 221 通过 7 跳过；29 条配方中 27 条关掉四项机制；
全仓库 grep 昇腾种子 0 命中；实测 numpy uint8 回绕行为。

### 第二轮（基线 `b1eeb64`）

`05a4a46..b1eeb64` 四个提交两条分支，29 个文件 +1505/−110：

- PR #17 `codex/m8-joint-moe`：多锚点联合训练、用户分群专家、多任务辅助头与时间掩码
- PR #18 `codex/m8-joint-scale`：分片处理 Yambda-5B 的联合训练与同窗树基线

新增 `model/joint.py`、`rsi/joint.py`、`gbdt/joint.py`、两个测试模块（480 行）、
八条 `recipes/joint_*.json`；`adapters/layout.py` 加 `LAYOUTS["5b"]` 和 `JOINT_ANCHORS`
（A01/R13/R15/R17/A02/A03）；`train.py` 把"多于一个面板就报错"换成真正的多锚点联合训练。

**四条阻断级一条未修，第一条还从 27 条扩大到 35 条**（八条新配方沿用同一套开关）。
返工级只有 R1 半修。**泄漏闸门没有被削弱，反而明显更严**（见第二节第 2–8 条）。
新提返工级 3 条（R8–R10）、建议级 6 条（S6–S9 及两条）。

当轮核对：`pytest tests/` 221 通过 9 跳过；八条新配方逐字段遍历；
`model/config.py` 互斥块逐行比对确认未动。

### 第三轮（基线 `84c02fc`）

`b1eeb64..84c02fc` 两个提交一条分支，PR #19 `codex/m8-parallel-trials`。
三个文件，**全是新增，一行删除都没有**：

```
 YAMBDA.md              |  17 +0
 rsi/parallel.py        | 341 +0
 tests/test_parallel.py | 396 +0
```

既有文件一个字都没动，所以前两轮全部问题原样未动 —— 这从 diff 本身即可断定，
四处阻断级现场也直接读过确认。

评审对象只有 `rsi/parallel.py`：把"固定配方 × 固定种子"分发到若干张空闲昇腾卡上串行执行、
并在事后复核每次训练账本的执行器。**逐行核过，没有找到泄漏问题，也没有找到正确性缺陷。**
重点核对的几处见第二节第 10–16 条。新提返工级 2 条（R11–R12）、建议级 7 条（S10–S16）。

当轮核对：`_usage()` 与 `ledger/usage.py:290-327` 五项并排比对；`recipe_sha256` 计算口径
（`model/config.py:187-188, 321-324`）确认不含派生的 `name`；`train.py` 的报告字段
（`devices`/`device`/`panels`/`pretrain_panels`）与 `check_result` 口径对得上；
`resolve_device` 确实返回 `npu:0`（`model/loop.py:70-72`）；`rsi/run.py` 的
`freeze`/`exclusive`/`atomic`/`digest`/`file_hash`/`reserve`；`pytest tests/` 221 通过 10 跳过。

---

## 四、更正记录

评审本身出过两处偏差，在此列明。

**更正 1（第二轮更正第一轮）**：第一轮把阻断 1 和阻断 2 绑在一起，结论是
"代码挡住了，改配方没用"。这个说法只对十分之三。

实测：`joint_T.json` 原样加载通过；把 `n_bins` 改成 8、`use_shortcut` 改成 true、
`n_layers` 改成 2，三项**分别都能加载通过**；只有 `input_layer="columns"` 被挡，
报的是 `03 §1：折线特征开关须为布尔值且只能在投影输入层启用`（`model/config.py:272-273`），
即 `model.hinge` 这一条，而不是会话/分层互斥块。把 `hinge` 关掉再开列轴，
`columns + bins=8 + shortcut=True + n_layers=2 + moe=True` 五项一起加载通过。

结论：35 条里 25 条只要改配方，10 条才要动代码。见第一节阻断 1 的分类表。

**更正 2（第三轮更正第二轮）**：第二轮写"新加的 `--require-npu`"指的是 `predict.py` 的。
`train.py` 的 `--require-npu`（第 87 行）其实更早就有，来自 `f76f381`，不是第二轮加的。

---

## 五、没有核实的事项

以下都是评审没有验证的，引用本文件结论时请连同这一节一起看。

**因为缺依赖**（评审环境只有 numpy / pandas / pytest，没有 torch、pyarrow、safetensors）：

- 10 个测试模块整模块跳过，合计 **157 个测试函数**未执行：
  `test_model_m4`(42)、`test_train_predict`(32)、`test_yambda`(19)、`test_parallel`(16)、
  `test_joint`(13)、`test_parquet`(12)、`test_vk`(10)、`test_ascend_check`(6)、
  `test_joint_scale`(6)、`test_holdout`(1)。
- `tools/selftest.py`、`tools/ascend_check.py`、`evaluator.cli samples` 都没跑。
- 联合训练的实际数值行为（跨窗交错、分群专家路由、辅助损失）全部是读码判断。

**因为没有昇腾卡**：

- `device == "npu:0"`、`ASCEND_RT_VISIBLE_DEVICES` 的卡位隔离、超时路径、
  子进程失败后卡位的释放，全部是读码判断。
- 并行执行器的重入行为（`pending_jobs` 对旧记录的复核、`--max-new` 续跑）没有实跑。

**没有找到书面依据**：

- 5B 规模"只登记数值列"是不是有意分期，三轮都没有在设计文档或提交信息里找到决定。
- PR #4 是否真的关掉了。
- Yambda 500M 的实际用户数（关系到建议级 S5 的每锚点用户数下限）。
