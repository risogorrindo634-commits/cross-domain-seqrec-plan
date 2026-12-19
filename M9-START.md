# M9 启动与验收

本地验证任选下面一种演练。有正式安装和研究授权时直接看[多轮执行](#指定设备后连续研究)。本地演练只用合成数据，结果不能登记或晋级。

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

默认跑两步，共 12 次试验训练、24 次无标签推理、4 次逐期比较和 2 份草稿。自检单独记录。完成后查看输出中的看板路径，待结算应为零。

另有独立的 [用户状态演化模型（PWM）监督路线](doc/pwm/README.md)，用 `drill --route pwm` 明确指定。提议先比较整体方案，再依据两期反馈选择一种匹配消融。执行范围、预算和可登记性与普通合成演练相同。[Yambda 训练内对照](doc/pwm/pilot.md)单独描述真实数据候选，合成演练无法启动这些任务。

## 指定设备后连续研究

按[治理说明](GOVERNANCE.md)核对目标和设备清单。新登记的五窗监督研究使用[设备清单入口](doc/operations/M9-SERVICE.md#指定设备后连续研究)。独立服务核对计划和前批清账，在同一范围内连续记账，无需人工填写卡时、训练次数、轮数、并发数或有效期。训练步数和单次安全上限保持原值。

公开 Yambda 用户状态演化只需要五个训练窗，见[训练内交付](doc/operations/M9-SERVICE.md#只用训练窗的监督研究)。负责人可按 00§5.3 一次采纳，执行服务仍须完成现场验收和签发。下列七窗流程适用于普通跨期研究。

1. 按[部署说明](DEPLOY.md)安装 1.5 外网包，完成下方预检。
2. 按[准备手册](doc/operations/M9-DATA.md)生成五个训练窗和两个判定窗。将 `export`、`truth`、`vault` 三个路径直接写入准备计划，无需重排文件。
3. 七窗研究继续用[资源池 v2](doc/operations/M9-SERVICE.md)，单轮设 `rounds=1`。独立复核后自动签发并登记预算。设备按需接入，无需等所有卡上线。
4. 查看 `inbox/round-N.json` 的逐轮反馈。中断后按[恢复说明](doc/operations/M9-SERVICE.md#运行与恢复)核账。

旧授权在原版本继续，不能与新版本共用余额。真实锁定查询、自动晋级和融合搜索尚未开放。

## 独立安装与正式预检

在部署包外的编排器目录使用配套解释器。`CODE` 指向实际版本目录，`TRUSTED` 指向独立只读的发布附件。

```bash
"$PYTHON" -EsB -m rsi.cli preflight --formal --code-root "$CODE" --trust-root "$TRUSTED"
```

预检核对安装记录、代码摘要、锁、可信清单和实际环境。通过时仍返回 `training_authorized=false`。现场隔离、金丝雀和单卡复现由目标机验收，不能由 CPU 演练替代。
