"""07§3–5：从同一事件快照投影开发摘要、人工记录与可重建的六节草稿。"""

from collections import Counter
from pathlib import Path

from rsi import progress, pwm
from rsi.dag_ledger import halt_reason, outstanding, remaining, spent, totals
from rsi.schema import canonical, digest, file_hash, plain, read, require, save


def summary(rows, policy):
    """向提议端只返回固定字段。避免透传路径、命令行、诊断文本和评测人群明细。"""
    costs = spent(rows, policy)
    cap = policy["budget"]
    tight = (costs["launched_trials"] + costs["reserved_trials"] >= cap["max_trials"] * cap["soft_fraction"]
             or cap["max_card_hours"] and
             costs["card_hours"] + costs["reserved_hours"] >= cap["max_card_hours"] * cap["soft_fraction"])
    blocked = halt_reason(rows, policy)
    budget = remaining(rows, policy)
    return {
        "scope": "development", "registrable": False, "promoted": False, "screening": False,
        "snapshot": rows[-1]["sha256"] if rows else None,
        "state": "halted" if blocked else "reconcile" if outstanding(rows) else "idle",
        "halt_reason": blocked, "budget": "expired" if budget["expired"] else "tight" if tight else "normal",
        "allowance": budget, "progress": progress.summary(rows, policy),
        "failures": dict(Counter(r["code"] for r in rows if r["event"] == "settled" and r["code"] != "DONE")),
        "completed": [{"card_id": r["card_id"], "factor": r["factor"], "feedback": r["feedback"]}
                      for r in rows if r["event"] == "receipt" and r["code"] == "DONE"],
        "comparisons": [{"card_id": r["card_id"], "panel": r["panel"],
                         **{k: r["judgement"][k] for k in ("verdict", "direction", "mean_d_auc", "mean_d_ap")}}
                        for r in rows if r["event"] == "comparison"],
    }


def _evidence(root: Path, rows: list[dict], card: str) -> list[dict]:
    output = []
    for row in rows:
        if row["event"] != "comparison" or row["card_id"] != card:
            continue
        anchor = row["panel"].split("/")[1]
        path = plain(root / "comparisons" / card / anchor / "comparison.json")
        require(file_hash(path) == row["comparison_sha256"], "07§4.4：比较文件变化，草稿需复核", "PREMISE_FAILED")
        payload = read(path)
        require(payload["panel"] == row["panel"] and all(payload["judgement"][k] == v
                for k, v in row["judgement"].items()), "07§4.4：字段引用与原始判定不一致", "PREMISE_FAILED")
        output.append(row)
    return output


def note(root: Path, rows, receipt: dict) -> bytes:
    card = receipt["card_id"]
    evidence = _evidence(root, rows, card)
    line = receipt["lineage_id"]
    question = receipt["question_id"]
    header = {"id": card, "lines": [line], "questions": [f"{line}/{question}"], "records": [receipt["sha256"]],
              "status": "draft", "written": receipt["written_at"][:10], "revised": None,
              "checked": digest([receipt["sha256"], [e["sha256"] for e in evidence]])}
    hypothesis = f"只改变 `model.{receipt['factor']}` 时，两期的配对比较是否支持开发假设？"
    next_step = "保留本次反馈，后续方案需独立冻结。技术失败先由宿主对账。"
    if line == pwm.LINEAGE:
        # 整体替换不能归因于一个字段。仅使用本条谱系预登记的固定问题，避免泄露外部输入。
        factor = receipt["factor"]
        hypothesis = pwm.QUESTIONS[factor][1]
        if receipt["code"] == "DONE":
            if factor == "pwm_bundle":
                child = pwm.followup(receipt["feedback"])
                next_step = pwm.RULE + " 对应的后续问题为 " + pwm.QUESTIONS[child][1]
            else:
                next_step = "合成分支在第二卡停止。真实数据、硬件执行和新研究因素仍需独立登记。"
    lines = ["```json", canonical(header).decode(), "```", "", "## 问题", "",
             hypothesis,
             "", "## 结论", "", "合成数据工程演练已完成，逐期结论仅用于核对流程。" if receipt["code"] == "DONE"
             else f"本次演练中止，失败类别为 `{receipt['code']}`。", "", "## 现象", ""]
    for item in evidence:
        anchor = item["panel"].split("/")[1]
        link = "/".join(("r:comparisons", card, anchor, "comparison.json#judgement."))
        values = item["judgement"]
        lines.append(f"- {anchor} 的 ΔAUC 为 [{values['mean_d_auc']:+.6f}]({link}mean_d_auc)，"
                     f"ΔAP 为 [{values['mean_d_ap']:+.6f}]({link}mean_d_ap)，评测器给出“{values['verdict']}”。")
    if not evidence:
        lines.append("没有完成可供引用的比较。")
    lines.extend(["", "## 假设与验证", "", "固定对照、应评人群、输入和种子，按登记因子逐期检查，不合并方向。",
                  "", "## 还不能说的", "", "样本是合成数据，不能推断真实能力、挑战结论或晋级资格。",
                  "", "## 下一步", "", next_step, ""])
    return "\n".join(lines).encode()


def stamp(root: Path, rows) -> int:
    """只核对引用和草稿完整性，永远不代替人将 draft 改为 settled。"""
    count = 0
    for receipt in rows:
        if receipt["event"] == "receipt":
            path = plain(root / "notes" / (receipt["card_id"] + ".md"))
            require(path.read_bytes() == note(root, rows, receipt), "07§4.4：引用或草稿变化，须复核", "PREMISE_FAILED")
            count += 1
    return count


def render(journal) -> dict:
    with journal.locked() as rows:
        root = journal.root
        data = summary(rows, journal.policy)
        costs = totals(rows, round_id=journal.policy["round_id"])
        balance = data["allowance"]
        quota = []
        if "budget_id" in balance:
            quota = [f"常设预算 `{balance['budget_id']}` 到期日为 {balance['expires_on']}（UTC，当日有效）。"
                     f"扣除各轮已启动与未结算预留后，余额为 {balance['remaining_trials']} 次、"
                     f"{balance['remaining_card_hours']:.6f} 卡时。"
                     + ("已到期，不再启动训练。" if balance["expired"] else ""), ""]
        lines = ["# 开发演练记录", "", "本页仅记录合成数据流程。未作正式登记、锁定查询或晋级。", "",
                 f"快照 `{data['snapshot']}`", "",
                 f"本轮已启动 {costs['launched_trials']} 次训练，未结算 {costs['reserved_trials']} 次，"
                 f"NPU 用量 {costs['card_hours']:.6f} 卡时，评测查询 {costs['queries']} 次。", "",
                 *quota, "| 实验卡 | 改动因子 | 状态 | 谱系试验 | 显存 |", "| --- | --- | --- | --- | --- |"]
        for receipt in rows:
            if receipt["event"] != "receipt":
                continue
            card = receipt["card_id"]
            save(root / "notes" / (card + ".md"), note(root, rows, receipt))
            lines.append(f"| [{card}](../notes/{card}.md) | {receipt['factor']} | {receipt['code']} "
                         f"| {receipt['lineage']['launched_trials']} | {receipt['memory']} |")
        if data["progress"]:
            limit = journal.policy["gates"]["no_progress_trials"]
            lines.extend(["", "## 跨期进展", "", f"仅当连续未获跨期通过的训练超过 {limit} 次时关闭该分支。"
                          "所有训练仍计入终身谱系和预算。", "",
                          "| 实验卡 | 未获跨期通过的训练次数 | 分支 |", "| --- | ---: | --- |"])
            for key, result in data["progress"].items():
                status = "关闭" if result["closed"] else "未关闭"
                lines.append(f"| {key} | {result['trials']} | {status} |")
        lines.extend(["", f"当前状态为 `{data['state']}`。逐次记录见 [开发日志](../events.jsonl)。", ""])
        save(root / "views/human_dashboard.md", "\n".join(lines).encode(), replace=True)
        save(root / "views/agent_summary.json", data, replace=True)
        return data
