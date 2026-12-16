# 交叉评审待办清单

评审基线 `46e45dd`（main，含 PR #31 至 #33）。对应[三轮只读评审](2026-12-15-code-review.md)
及其[修改说明](2026-12-15-response.md)。本文只新增，不改动既有代码和文档。

本文列 **8 条**仍然认为该改的待办，与原始清单第五节一致，按优先级排。
已修复、已澄清且我接受的 24 项不在此列；我自己撤回的一条单列在文末。

每条写明：严重级别、涉及文件、现状、不改的后果、建议改法、首次提出的轮次与至今未动的轮数。
标「只靠读代码」的条目，受限于本机没有昇腾卡，也没有安装 torch、pyarrow、safetensors。

| 序号 | 级别 | 一句话 | 首提 | 未动 |
|---|---|---|---|---|
| 1 | 返工级 | 三处裸 import 让登记的验收命令跑不起来 | 第四轮 | 3 轮 |
| 2 | 返工级 | 训练入口没有 `import torch_npu` | 第六轮 | 1 轮 |
| 3 | 阻断级 | 50 份配方里 47 份是退化组合 | 第一轮 | 6 轮 |
| 4 | 返工级 | 昇腾同种子 1e-4 缺实跑记录和种子分支 | 第一轮 | 6 轮 |
| 5 | 建议级 | `--require-full-suite` 触发面只覆盖 exit 0 | 第六轮 | 1 轮 |
| 6 | 建议级 | `aggregate` 尾批 chunk 逐轮累积 | 第六轮 | 1 轮 |
| 7 | 建议级 | 「按数据集名判定分片布局」没有明文约束 | 第七轮 | 新增 |
| 8 | 建议级 | `direct: "masked"` 的三段式缺可跑兜底 | 第七轮 | 新增 |

---

## 1. 三处裸 import 让登记的验收命令跑不起来

**级别：返工级。** 第四轮提出，第五、六、七轮未动。

**涉及文件**

- `tests/test_ordinal.py:9` —— 裸 `import torch`
- `tests/test_repertoire_net.py:8` —— 裸 `import torch`
- `tests/test_repertoire.py:97` —— 函数内裸 `import pyarrow as pa`

**现状**

前两处由 PR #20 引入。实测 `46e45dd`：

```
python3 -m pytest tests/                       → exit 2，Interrupted: 2 errors during collection，0 个用例执行
python3 -m pytest tests/ --require-full-suite  → exit 2，同样 0 个用例执行
python3 -m pytest tests/ --ignore=tests/test_ordinal.py --ignore=tests/test_repertoire_net.py
                                               → 286 passed, 124 skipped, 1 failed
```

那一个 failed 就是第三处。

第四轮提这条时得到的答复是「先不改，有其他任务在改」，当时这条只影响本地开发。
这一轮情况变了：[修改说明](2026-12-15-response.md)的 R7 行已把
`python3 -m pytest tests/ --require-full-suite` 写成完整验收命令，而这条命令在 HEAD 上
同样是 exit 2、零用例，并且 `tests/conftest.py:38` 那句
「03 §2：完整验收有 N 个模块或用例被跳过」根本不会打印——收集期中断时走不到那里。

**不改的后果**

- 登记的验收门不产生任何证据。退出码 2 无法区分「两个测试模块写坏了」和「依赖真的缺了」。
- 本轮最大的两块新代码恰好全在需要依赖的那一侧，零可执行覆盖：
  `tests/test_mixed_parts.py` 31 个用例全部跳过，`tests/test_event_scale.py` 整模块跳过，
  `tests/test_joint.py` 整模块跳过。验收门即便跑起来也不会让它们执行，
  但至少会如实报出「有 124 个用例被跳过」，而不是一个 exit 2。

**建议改法**

三处各一行，改成 `pytest.importorskip`，仓库里已有 12 个文件在用这个写法。
前两处放模块顶部，第三处放函数首行或提到模块级。

---

## 2. 训练入口没有 `import torch_npu`

**级别：返工级。** 第六轮提出，第七轮未动。

**涉及文件：** `train.py`、`predict.py`、`model/loop.py:42`

**现状**

`grep -rn torch_npu --include=*.py` 在训练路径里只命中 `tools/doctor.py:299-306`
（`find_spec` 加 import 自检）和 `tools/env_policy.py`。`train.py` 和 `predict.py`
本轮都改过（各 +8 / +6，加 `view_sha256`），仍然没有这一行。

`model/loop.py:42` 的 `resolve_device` 写的是：

```python
npu = getattr(torch, "npu", None)
if npu is not None and callable(getattr(npu, "is_available", None)) and npu.is_available():
    return torch.device("npu:0")
```

文档侧：`contracts/03_runtime_contract.md:67` 把 torch_npu 列进依赖白名单，
`contracts/06_engineering_reference.md:90` 要求单卡前反向冒烟同时检验 torch_npu 和 CANN，
但没有一处写「训练入口需要 import torch_npu」。

**不改的后果**

若 torch_npu 不随 torch 自动注册，`torch.npu` 这个属性在 import 之前不存在，
`resolve_device` 直接落到 CPU。随后的拦截点是：带 `--require-npu` 时在那里报错；
不带时由 `rsi/parallel.py:184` 的 `report["device"] != "npu:0"` 判掉产物。
两种都是在跑完之后才发现，而不是启动时。

**只靠读代码。** 部分 torch_npu 构建通过 torch 插件入口点自动注册，
本机没有昇腾卡也没有安装 torch，无法实测属于哪一种。

**建议改法**

两个入口各加一段守卫式 import，再在 `AGENTS.md` 补一行说明：

```python
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
```

成本接近零，并且即便 torch_npu 本来就自动注册，这一行也不造成任何改变。

---

## 3. 50 份配方里 47 份是退化组合

**级别：阻断级**（原评审阻断级 1）。第一轮提出，第二至七轮未动。
现在已经完全不是代码问题，只差改 JSON。

**涉及文件：** `recipes/*.json`，判定逻辑在 `model/config.py:272-315`

**现状**

实测口径：用每份配方自己的 `model.tasks` 字段调 `load_recipe`。

| 项 | `84c02fc` | `c87b64f` | `46e45dd` |
|---|---|---|---|
| 配方 JSON 总数 | 37 | 44 | **50** |
| `projection` + `n_bins=0` + 无捷径 | 35 | 41 | **47** |
| 纯改 JSON 即可切到 `columns` + `n_bins=8` + 捷径 + 2 层 | — | 35 | **41** |
| 只能切到 1 层 | — | — | **6** |
| 仍被代码挡住 | 10 | 0 | **0** |

本轮新增的六份 `joint_DB / DF / DM / DN / DQ / DZ` 全部是
`projection / n_bins=0 / use_shortcut=false / n_layers=1 / hinge=true`，
因 `model/config.py:277` 的 `n_layers == 1` 约束只能切到 1 层。
退化比例从 41/44 变成 47/50。

B2 的修复（`model/config.py:272-315` 去掉 `input_layer != "projection"` 那几处限制）
在第五轮已实测通过 10/10：十份事件配方把 `hinge` 关掉后都能加载
`columns` + `n_bins=8` + `use_shortcut=true` + 2 层。也就是说机制全都开得回来。

**不改的后果**

M4 要比较的四个机制（列轴输入、分箱、线性捷径、多层主干）在登记的配方里几乎没有被打开过。
这一轮又新增六份退化配方，差距在扩大。等到实验阶段才发现覆盖不足，要重跑的是整批训练。

**建议改法**

从那 41 份里挑一打改 JSON，不动任何代码。最便宜的一批：
`activity_C` ~ `activity_G`、`residual_K / R / X`、`scale_H / J / L / S`。

**只靠读代码的部分：** `load_recipe` 只验配置，真正构造 `PanelNet` 需要 torch。

---

## 4. 昇腾同种子 1e-4 缺实跑记录和种子分支

**级别：返工级**（原评审列为阻断级 4；第五轮确认已有防线后我降一档）。
第一轮提出，第二至七轮未动。

**涉及文件：** `model/loop.py:61-66`

**现状**

`model/loop.py` 本轮完全没有改动。`seed_everything` 仍是：

```python
torch.manual_seed(seed)
np.random.seed(seed % (2**32))
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
```

没有 NPU 分支。全仓 `grep use_deterministic` 零命中。

`tools/ascend_check.py` 的「同种子两次 1e-4（03 §3）」对照一直都在，
用种子 20251212 跑两次 `_train`，比对 val_auc / val_ap / val_loss 以及读取顺序指纹，
容差 `REPRO_TOLERANCE = 1e-4`。第一轮我说「没有防线」是错的，第五轮已更正。
现在缺的是实跑记录，以及两条便宜的保险。

**不改的后果**

`03 §3` 要求同种子两次结果在 1e-4 以内。防线在，但没有一次记录证明它过。
真正在卡上不过的时候，要回头改的是初始化和读取顺序，波及面比现在大。

**只靠读代码。** 本机没有昇腾卡，`ascend_check` 跑不了。

**建议改法**

1. 在卡上跑一次 `ascend_check --recipe <候选>` 并留档（该入口已接受候选配方）。
2. `seed_everything` 照 CUDA 的样子补 NPU 分支。
3. 加一个开关，后面放 `torch.use_deterministic_algorithms(True, warn_only=True)`。

第 2、3 条即便在没有卡的机器上也不改变行为。

---

## 5. `--require-full-suite` 触发面只覆盖 exit 0

**级别：建议级。** 第六轮提出，第七轮未动。

**涉及文件：** `tests/conftest.py:33-35`

**现状**

```python
def pytest_sessionfinish(self, session, exitstatus):
    if self.skipped and exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
```

`tests/test_full_suite.py` 在隔离临时目录里证明了这套逻辑对模块级 `importorskip`
和运行期 `skip` 都给 exit 1 并打印计数。但那个测试用 `--confcutdir=.`
在 tmp 目录跑两个自造文件，证明的是 conftest 的逻辑，不是本仓库的 `tests/` 能过门。

**不改的后果**

全部用例都被跳过时，pytest 给的是 `NO_TESTS_COLLECTED`（exit 5），不是 `OK`，
这道门不触发，验收反而静悄悄地「通过」。

**建议改法**

触发面加上 `pytest.ExitCode.NO_TESTS_COLLECTED`。
注意这条的根因是第 1 条：裸 import 产生的是收集期 **ERROR**（Interrupted，exit 2），
不是 skip，无论触发面怎么放宽都走不到这段逻辑。两条要一起改才有效。

---

## 6. `aggregate` 尾批 chunk 逐轮累积

**级别：建议级。** 第六轮提出，第七轮未动。

**涉及文件：** `adapters/yambda.py`，`aggregate` 内的循环

**现状**

文件本轮改过（+23，加 `--interval` 开关和 `interval` 分支），这一处没变：

```python
b = pa.Table.from_batches([b])
if tail is not None:
    b = pa.concat_tables([tail, b])
```

`tail` 是上一次拼表的切片，每一轮再拼一次，chunk 数量逐轮叠加。
R2（只取首批的假设）已在 PR #22 修好，那是正确性问题；这一条是性能和内存。

**不改的后果**

5B 规模下批次很多，`b.column("uid").to_numpy()` 和 `searchsorted`
在碎片化的 ChunkedArray 上退化，峰值内存也跟着抬。不影响结果正确性。

**建议改法**

一行：`b = pa.concat_tables([tail, b]).combine_chunks()`。

---

## 7. 「按数据集名判定分片布局」没有明文约束

**级别：建议级。** 第七轮新增。

**涉及文件：** `panel_io/bridge.py:21-24`，`panel_io/reader.py:163`

**现状**

本轮把 `numeric_parts` 换成 `uses_feature_parts`：

```python
def uses_feature_parts(meta: PanelMeta) -> bool:
    return meta.dataset in (YAMBDA_LARGE, YAMBDA_MEDIUM, VK_SAMPLE)
```

原来 `numeric_parts` 对 500M 和 VK 还要求 `not meta.static` 且
`all(col.kind == "numeric")`；`panel_io/reader.py` 里也有一道

```python
if self._enum or self._hist or meta.static:
    raise ValueError("01 §6：流式会话面板只登记数值列")
```

本轮两处都去掉了，只剩数据集名判定。

方向上这正是 PR #31 的目的（为桥面板按整人分片读取枚举和历史标签），
而且 `panel_io/validate.py:545` 的 `validate_source` 跟着走了同一判定，没有分叉，
`panel_io/bridge.py` 开头的注释也写明「特征读序和校验必须走同一份判定」。
问题只在于：「这个面板的 parquet 到底是不是按整人分片的」现在完全押在
`source.user_index()` 上，而这个前提只写在 docstring 里。

**不改的后果**

将来新增一个同名但没有分片的面板，或者改了准备端的输出布局，
判定会照样放行，错误要到 `user_index()` 里才暴露。
`YAMBDA.md` 本轮已补了混合布局的暂存空间估算，但没写这个前提本身。

**只靠读代码。** `tests/test_mixed_parts.py` 的 31 个用例在本机全部跳过。

**建议改法**

在 `YAMBDA.md` 把「按数据集名判定分片布局，名字对应的准备产物必须按整人分片」
写成一句明文约束，和已有的暂存空间估算放在一起。

---

## 8. `direct: "masked"` 的三段式缺可跑兜底

**级别：建议级。** 第七轮新增。

**涉及文件：** `model/config.py:277-282`、`model/direct.py:16-17`、`model/net.py:324-328`

**现状**

`model/config.py` 允许 `direct` 取 `INTERVAL_MODES` 全部六档，含 `masked`；
`model/direct.py:16` 却对 `masked` 抛 `ModelError`；靠 `model/net.py:325` 的
`if cfg.direct not in ("off", "masked")` 才不去构造模块。
`recipes/joint_DM.json` 正是 `direct: "masked"`。

这个设计读下来是对的：`shared_columns` 末尾返回 `numeric=plan.numeric[:BASE]`，
主干只拿前 85 列；`Repertoire` 只拿 `batch.numeric[:, :, :REPERTOIRE_WIDTH]`；
`Direct` 为 None。时距列确实谁都读不到，`model/net.py:403`
那句「屏蔽时距不能通过完整数值矩阵绕回主干」属实。

**不改的后果**

「配置放行—模块拒绝—上层跳过」这三段分散在三个文件里，任何一处改动都会让
`joint_DM` 在构造模型时才炸。现在没有一个不依赖 torch 的测试守住这条链。

**建议改法**

加一个纯 `load_recipe` 的正例，断言六份 `joint_D*` 都能加载，
并断言 `masked` 之外的五档会走到 `Direct`。这类用例不需要 torch，在任何环境都能跑。

---

## 附：我撤回的一条

第六轮我列过第七条「500M 读序被静默升级成 `global`，没有写进 `YAMBDA.md`」。
这一条不成立，已撤回。

实测 `git show c87b64f:YAMBDA.md`，第 121 行当时就写着
「500M 纯数值面板通过训练入口时，默认按原有全局顺序置乱」，
`VK.md:20` 也写着「每个训练任务默认使用全局洗牌」。是我漏看了文档。

另记一次本文未采用的中间结果：第七轮第一次跑配方清扫时，
我把四个任务统一灌给所有配方，31 份报「03 §1：多任务必须给出 (0, 1] 的辅助权重」，
差点当成「被代码挡住」。按各配方自己的 `model.tasks` 重跑后是 0 份被挡。
错在我的脚本，不在仓库；上表第 3 条用的是更正后的数字。
