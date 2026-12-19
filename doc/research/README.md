# 公开研究手记

[查看研究页](https://risogorrindo634-commits.github.io/panel-lab/) · [并行问题](https://risogorrindo634-commits.github.io/panel-lab/#lineage) · [决策回放](https://risogorrindo634-commits.github.io/panel-lab/#decisions/20) · [研究路线](https://risogorrindo634-commits.github.io/panel-lab/#routes) · [Yambda 跨期验证](https://risogorrindo634-commits.github.io/panel-lab/#round)

[用户状态演化模型](https://risogorrindo634-commits.github.io/panel-lab/#pwm) 沿用 PWM（Panel World Model）作为研究代号。契约 1.5 的[近期水平与变化](https://risogorrindo634-commits.github.io/panel-lab/#pwm/windows)、[字段分组](https://risogorrindo634-commits.github.io/panel-lab/#pwm/grouping)与[组均值和跨周传递](https://risogorrindo634-commits.github.io/panel-lab/#pwm/bridge)、契约 1.4 的[首轮五窗训练](https://risogorrindo634-commits.github.io/panel-lab/#pwm/yambda)和契约 1.3 的[合成验证](https://risogorrindo634-commits.github.io/panel-lab/#pwm/bundle)分开展示。`pwm-summary.json` 只保留经复核的指标、成本和摘要引用。构建时核对固定摘要后将其嵌入入口页，不计入真实数据统计。事后诊断及 H8、H7 待检验解释见[研究记录](https://github.com/risogorrindo634-commits/panel-lab/blob/ab5a82e89c89d5084b00f30569aa099f60cd470f/doc/pwm/round-01.md)。

用公开数据上的 Yambda 5B 首批消融演示如何复核研究过程。主干保存静态页源文件和校验器。独立的 [Pages 分支](https://github.com/risogorrindo634-commits/panel-lab/tree/public-pages) 只放七个可公开的文件。它不参与研究安装、外网档签发、预算审批或版本切换。

## 怎么读

- 首页和路线页并列展示两条真实研究的[进度](https://risogorrindo634-commits.github.io/panel-lab/#home)、证据时间和下一步。跨期验证分开计执行与比较，五窗训练只计成功结算的任务。两者都不等同于实时设备占用。首页优先显示有执行快照的最新一轮。只有预登记时，首页保留上一轮数据。各轮不混合计算。
- 首轮三种子均值引用[研究回顾](../pwm/yambda-01.md)。只有配置、种子、回执摘要和训练内分数与原记录逐项匹配时才显示这段回顾。换一份已核验的报告也不能借用原结论。

- 顶部按阅读任务组织。研究路线页并列 Yambda 单网与强树、用户状态演化模型。真实训练探索和跨期验证分别立项，图中没有把二者串成自动晋级。保留 `#round` 和 `#pwm` 的详情链接。
- 时间线和决策回放的“研究记录”可以在训练探索、跨期验证、PWM 合成验证与五窗训练间切换。跨期验证的[执行顺序](https://risogorrindo634-commits.github.io/panel-lab/#timeline/round)只列实际结算，路由[决策规则](https://risogorrindo634-commits.github.io/panel-lab/#decisions/round)只在回传核验后展示逐期结论。PWM 的[分支先后](https://risogorrindo634-commits.github.io/panel-lab/#timeline/pwm)和[两步回放](https://risogorrindo634-commits.github.io/panel-lab/#decisions/pwm)分开标明并发、未触发和事后提案。
- 研究总览的数字只统计 Yambda 训练探索。按问题列出预期、观察、限制、决定和可能的反证。数值来自固定末轮报告，箭头使用原值方向。打开单次训练可反向查到所有引用。无成绩的失败尝试不能补零。
- Yambda 训练探索的时间线按批次画实际尝试，按问题画新增配置运行区间的并集。相同配置可回答多个问题。批次序号表示登记顺序，横轴表示真实时间。
- 训练探索的决策回放先显示计划中的科研原文摘录，以及立项时已有回执。后续结果默认折叠。明确引用需要原文和已完整结算的证据。此前缺少的记录无法从事后结果恢复。
- Yambda 跨期验证展示选参、训练、推理和逐期比较进度，只在整轮核对后显示原始结论。开发选择、真实的时间外比较和独立锁定确认分开。见[研究口径](../../contracts/04_research_contract.md)与[工程参考](../../contracts/07_engineering_reference.md)。

- 五窗训练按预登记矩阵排列，顺序不表示开工先后。已预留表示有派单、尚未确认启动。已启动包括分片解码和等待结算，无法据此推断实时 NPU 利用率。只计算已结算的卡时。首轮 21 项、第二轮 27 项、第三轮 15 项和第四轮 24 项分别在整批核验后展示固定末轮的训练内指标。没有测试查询、跨期判定或自动晋级。

## 复建一个已公开版本

使用与该次发布匹配的主干源码和同一 Pages 提交里的公开文件。研究摘录名称包含其完整 SHA-256。用下列命令从仓库外已有的干净静态目录 `PUBLIC` 复建到新的 `OUTPUT`。这里的示例不访问网络。

```bash
python3 -c 'import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
snapshot = json.loads(pathlib.Path(sys.argv[2]).read_bytes())
for field, filename in (("formal", "progress.json"), ("pilot", "pilot.json"), ("bridge", "bridge.json"),
                        ("grouping", "grouping.json")):
    if field in snapshot:
        (p / filename).write_text(json.dumps(snapshot[field], ensure_ascii=False), encoding="utf-8")
for i, row in enumerate(snapshot.get("followups", [])):
    (p / f"next-{i:04d}.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")' "$SCRATCH" "$PUBLIC/latest.json"
set --
if test -f "$SCRATCH/pilot.json"; then
    set -- --pilot "$SCRATCH/pilot.json"
fi
if test -f "$SCRATCH/bridge.json"; then
    set -- "$@" --bridge "$SCRATCH/bridge.json"
fi
if test -f "$SCRATCH/grouping.json"; then
    set -- "$@" --grouping "$SCRATCH/grouping.json"
fi
for packet in "$SCRATCH"/next-*.json; do
    if test -f "$packet"; then
        set -- "$@" --followup "$packet"
    fi
done

python3 -m tools.research_pages --source doc/research --study "$PUBLIC"/study-*.json \
  --progress "$SCRATCH/progress.json" "$@" --out "$OUTPUT"
python3 -m tools.research_pages --source doc/research --study "$PUBLIC"/study-*.json \
  --progress "$SCRATCH/progress.json" "$@" --out "$OUTPUT" --check
```

`SCRATCH` 是另外准备的空目录。用本地 HTTP 服务预览 `OUTPUT` 时只绑定本机回环地址。远程部署须使用 HTTPS，浏览器通过 Web Crypto 核对摘录后再展示。页面无第三方脚本、远程字体或分析服务。

## 第二轮研究与执行

沿“研究路线 → 用户状态演化模型 → 第二轮”进入 [配对图](https://risogorrindo634-commits.github.io/panel-lab/#pwm/bridge)。五个问题分别展示一对状态模型和会削弱假设的观察。深链接保留选中的问题。配方、比较方向及双机人工张量检查对应[提案版本](https://github.com/risogorrindo634-commits/panel-lab/blob/f95fbb65559ea8869b545e4b4c1c3d203399a8bd/doc/pwm/bridge.md)。

配对设计和执行证据分别来自预登记方案和[本轮实际交付](https://github.com/risogorrindo634-commits/panel-lab/commit/e3b18806ca432ab84ab7e712a1b2531da20fc846)。第二轮用独立任务图，含同批重训的 E、J 与七组状态模型，每组 3 个配对种子。[执行表](https://risogorrindo634-commits.github.io/panel-lab/#timeline/bridge)按配方与种子排列，[决策回放](https://risogorrindo634-commits.github.io/panel-lab/#decisions/bridge)给出每个问题的可证伪条件。整批回传核验后才展示已有训练内指标的配对差及其均值。主比较 M − S 之外，同时报告扣除当周差异的 (M − S) − (Lm − Ls)。这些结果不作时间外判定。

## 第三轮 · 同样的网络如何分组

[字段分组](https://risogorrindo634-commits.github.io/panel-lab/#pwm/grouping)比较 10 个均衡组 G、10 个语义组 N 和单组 U。同批重新训练 E 和 J。[交付版本](https://github.com/risogorrindo634-commits/panel-lab/commit/8b944009ac758f540d0d45f251f20c51b3152a2a)按[第二轮回顾](../pwm/yambda-02.md)引出的假设固定 5 个模型和 3 个种子。每根色条按字段数占比绘制分组，仅说明压缩方式，不能解释字段贡献。[执行表](https://risogorrindo634-commits.github.io/panel-lab/#timeline/grouping)与[决策回放](https://risogorrindo634-commits.github.io/panel-lab/#decisions/grouping)保留同一轮次。配对差要等 15 项全部成功并验签。

[研究方向与停止条件](https://risogorrindo634-commits.github.io/panel-lab/#pwm/agenda)用同一条路线展示下一批问题。已经核验的任务进度来自执行快照，人工输入检查、研究提案和工程缺口不计入真实训练。每个问题列出反例与可追溯的调研来源。

## 第四轮及后续实验

[研究方向](https://risogorrindo634-commits.github.io/panel-lab/#pwm/agenda)把每次预登记的主候选与同轮主网 E 的距离排列在一起。各轮显示的候选由登记时确定，避免事后挑选最高分。点击实验可查全部分支、相同种子下的 AUC 和 AP 差、参数量、峰值显存和费用。首三轮仍沿用原始证据链接。

[第四轮](https://risogorrindo634-commits.github.io/panel-lab/#pwm/windows)检验历史水平与显式差分的区别。[实验清单](rounds.json)保存经核对的执行版本、登记摘要、展示说明、分组、配对和停止条件。新增一轮时，在整批配方与执行端任务图对账后追加该项，并核对生成器中的清单摘要。清单本身不会生成训练记录。没有对应执行快照时不显示该轮。

## 更新方式与边界

GitHub Pages 由仓库管理员选用 `Deploy from a branch`，来源为 `public-pages` 的 `/ (root)`。一次完整的静态快照作为一个提交。独立分支不合并回主干，也不发布整个代码目录。

研究侧先核对允许公开的聚合报告和运行结果。新研究摘录只纳入复核过的问题、方案差异、配方、种子、训练计时、训练内指标与摘要引用。逐列复核后更新构建器中的内容摘要。**不得把本地研究工作目录、整份回执或任意日志作为网页目录**。摘要防止误用其他文件，不替代来源审计或评测签名。

Yambda 跨期进度在独立的核对端从已知研究计划提取，不把别的执行版本套入这份表。构建器只接受可公开的固定枚举、数值和 UTC 时间，不读原始反馈或密钥，不签字。已结算步骤记录配置、种子、任务类型、退出码与耗费。仅在已结束、已核验、两期三项问题齐备时附上各期评测器的原始摘要。数据包不包含服务器标识、用户级数据、预测向量和私有路径。

五窗训练的首轮用 `--pilot` 传入，第二轮另用 `--bridge`，第三轮再用 `--grouping`。第四轮起按执行顺序逐份追加 `--followup`。各自只认本轮的任务图、预登记配方顺序和三枚种子。后续各轮必须有已核验的前序记录，拒绝借用旧回执、在核验前夹带分数或错用参数量不匹配的对照。进度只含核对时间、执行状态、退出码和费用。回传核验完成后增加末轮 AUC、AP、预期步数、参数量、显存峰值和回执摘要。构建器检查枚举、范围和组合关系，来源仍由独立执行端验证。不得用自填的 `verified` 代替回传。

重要阶段结算后显式重建、复核并发布静态快照。打开的页面每 90 秒或回到前台时检查最新版本。**数据时间是源端最后核对时间**，不等于浏览器刷新时间。遇到旧快照、网络中断或版本变化时提示用户。没有向训练服务器开放接口，也没有把访问令牌放进网页。回退时在静态分支用新提交恢复上一份已复核的完整文件集，保留历史。
