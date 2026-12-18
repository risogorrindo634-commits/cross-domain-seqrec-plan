# M9 启动与验收

本地验证任选下面一种演练。有正式安装和研究授权时直接看[多轮执行](#一次批准多轮额度)。本地演练只用合成数据，结果不能登记或晋级。

## 无训练空跑

在仓库根目录用 CPU 环境检查提议、计划冻结、双期判定和回传。新建目录放在仓库外。

```bash
base="$(mktemp -d)"
python3 -m rsi.cli rehearse --base "$(cd "$base" && pwd -P)"
```

查看 `preview.json` 和 `returns/fixture/`。这里用固定算例检查评测器，候选尚未训练，`proposal_evaluated=false`。

## 开发机首次演练

需要验证训练、推理和复现时，在干净检出中运行以下命令。

```bash
base="$(mktemp -d)"
python3 -m rsi.cli drill --base "$(cd "$base" && pwd -P)"
```

默认跑两步，共 12 次试验训练、24 次无标签推理、4 次逐期比较和 2 份草稿。自检单独记录。完成后查看输出中的看板路径，待结算应为零。[分步命令](doc/operations/M9-REFERENCE.md#拆开查看本地演练)只在排查时使用。

## 一次批准多轮额度

按[治理说明](GOVERNANCE.md)确定目标和授权范围。正式开发在同一预算编号下累计历史消耗、预留和结算。用同一套服务跑一轮或多轮，授权内无需逐卡、逐轮确认。

1. 按[部署说明](DEPLOY.md)安装 1.3 外网包，完成下方预检。
2. 按[准备手册](doc/operations/M9-DATA.md)生成五个训练窗和两个判定窗。将 `export`、`truth`、`vault` 三个路径直接写入准备计划，无需重排文件。
3. 由部署系统按[执行手册](doc/operations/M9-SERVICE.md#自动冻结签批与启动)启动服务。准备端自动冻结，独立复核和设备验收材料到齐后签发。执行端等待评测服务和独占租约，登记后调度训练、推理和双期评测。
4. 从 `inbox/round-N.json` 查看逐轮反馈。剩余额度、到期时间和停止条件由执行端检查。材料不一致或结算中断时按[恢复说明](doc/operations/M9-SERVICE.md#运行与恢复)核账，保留原件。

当前只支持开发研究。真实锁定查询、自动晋级和融合搜索尚未开放。旧工作目录按[单轮交接](doc/operations/M9-REFERENCE.md#同一轮材料到达后自动接续)续办。需要核对[开发反馈](doc/operations/M9-REFERENCE.md#将整轮开发汇总写成可复核草稿)或[后续实验提案](doc/operations/M9-REFERENCE.md#根据开发反馈提出下一组单网假设)时另查对应章节。

## 独立安装与正式预检

在部署包外的编排器目录使用配套解释器。`CODE` 指向实际版本目录，`TRUSTED` 指向独立只读的发布附件。

```bash
"$PYTHON" -EsB -m rsi.cli preflight --formal --code-root "$CODE" --trust-root "$TRUSTED"
```

预检核对安装记录、代码摘要、锁、可信清单和实际环境。通过时仍返回 `training_authorized=false`。现场隔离、金丝雀和单卡复现由目标机验收，不能由 CPU 演练替代。
