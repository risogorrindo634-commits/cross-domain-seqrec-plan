"""04 §4、03 §4.2：PWM 提议、冻结、执行、两期反馈和停止规则的反例。"""
from copy import deepcopy
import json

import pytest

from rsi import cli, guard, plan, priors, propose, pwm, runner, schema, seal, views
from rsi.dag_ledger import Journal, totals
from test_m9_round import POLICY, checkout


def _inputs():
    return schema.read(POLICY), propose.baseline(schema.read(guard.SOURCE / "recipes/smoke.json"))


def _history(policy, verdicts):
    # 只用于验证提议映射的内存反例。可执行入口另用真实的启动器和评测器覆盖。
    common = dict(round_id=policy["round_id"], lineage_id=pwm.LINEAGE, card_id="parent")
    rows = [dict(event="plan", question_sha256="q", manifest={"factor": "pwm_bundle"}, **common)]
    rows.extend(dict(event="comparison", question_sha256="q", panel=panel, signed=True,
                     judgement={"verdict": verdict}, **common)
                for panel, verdict in zip(policy["judge_anchors"], verdicts, strict=True))
    rows.append(dict(event="receipt", factor="pwm_bundle", code="DONE", registrable=False,
                     promoted=False, feedback=verdicts, **common))
    return rows


@pytest.mark.parametrize("verdicts,field,control_value", [
    (["通过", "通过"], "pwm_state", False),
    (["未通过", "通过"], "pwm_grouping", "single"),
    (["通过", "证据不足"], "pwm_grouping", "single"),
])
def test_one_registered_difference(verdicts, field, control_value):
    policy, smoke = _inputs()
    root, first, base = pwm.propose(policy, smoke, [])
    assert root["factor"] == "pwm_bundle" and not root["parent_card_ids"] and base == smoke
    assert first["model"]["pwm"] == "factored" and first["train"] == smoke["train"]
    rows = _history(policy, verdicts)
    card, candidate, control = pwm.propose(policy, smoke, rows)
    assert candidate == first and card["parent_card_ids"] == ["parent"]
    assert control["model"][field] == control_value
    assert {**control, "model": {**control["model"], field: candidate["model"][field]}} == candidate
    assert card["priors_check"] == priors.review(card["factor"])
    assert card["priors_check"]["conflicts_with"] and card["priors_check"]["justification"]
    plan.validate(card, candidate, control, policy, pwm_inputs=(smoke, rows))
    with pytest.raises(schema.Blocked):
        plan.validate(card, candidate, control, policy)
    # 连摘要一起改也不能偷偷改学习率或让对照变成另一个模型。
    for changed in (candidate, control):
        original = deepcopy(changed)
        changed["train"]["lr"] *= 2
        rewritten = dict(card, recipe={"sha256": schema.digest(candidate),
                                       "path": schema.digest(candidate) + ".json"})
        with pytest.raises(schema.Blocked, match="登记"):
            plan.validate(rewritten, candidate, control, policy, pwm_inputs=(smoke, rows))
        changed.update(original)
    with pytest.raises(schema.Blocked):
        plan.validate(dict(card, hypothesis="替换问题"), candidate, control, policy, pwm_inputs=(smoke, rows))
    with pytest.raises(schema.Blocked, match="用完"):
        pwm.propose(policy, smoke, rows + [rows[0]])


@pytest.mark.parametrize("mutation", [
    lambda r: r.pop(2), lambda r: r[1].update(signed=False), lambda r: r[1].update(question_sha256="x"),
    lambda r: r[-1].update(feedback=["通过", "通过"]), lambda r: r[-1].update(code="INFRA_ERROR"),
    lambda r: r[-1].update(promoted=True), lambda r: r[-1].update(lineage_id="synth-panel"),
    lambda r: r[-1].update(round_id="elsewhere"), lambda r: r[1].update(panel="synth/A02"),
])
def test_refuse_mixed_missing_or_unsigned_feedback(mutation):
    policy, smoke = _inputs()
    rows = _history(policy, ["通过", "未通过"])
    mutation(rows)
    with pytest.raises(schema.Blocked):
        pwm.propose(policy, smoke, rows)


def test_route_never_opens_real_or_automated_execution():
    policy, smoke = _inputs()
    for patch in (dict(mode="autonomous"), dict(backend="npu"), dict(scope="development"),
                  dict(budget={**policy["budget"], "budget_id": "permanent"})):
        with pytest.raises(schema.Blocked, match="合成"):
            pwm.propose({**policy, **patch}, smoke, [])
    with pytest.raises(schema.Blocked, match="基准"):
        pwm.propose(policy, {**smoke, "train": {"epochs": 1}}, [])
    assert not (set(pwm.QUESTIONS) & set(propose.SPACE))
    assert not pwm.matrix()["training_authorized"] and not pwm.matrix()["registrable"]
    for args in (["round", "--policy", str(POLICY)], ["rehearse", "--base", "unused"]):
        with pytest.raises(SystemExit):
            cli.parser().parse_args([*args, "--route", "pwm"])


def test_supervised_pwm_cli_and_receipts(checkout, capsys):
    """由真实入口产出合成双卡结果。不能只检查默认演练命令的退出码。"""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    base = checkout.parent / "pwm"
    args = ["drill", "--base", str(base), "--code-root", str(checkout), "--route", "pwm", "--steps", "2"]
    result = cli.main(args)
    output = capsys.readouterr()
    assert result == 0, (output.out, output.err)
    summary = json.loads(output.out)["round"]
    assert summary["status"] == "done" and not summary["registrable"]
    settings, smoke = _inputs()
    runtime = guard.start(checkout, base / "work", base / "records")
    journal = Journal(runtime, settings)
    rows = journal.snapshot()
    plans = [r for r in rows if r["event"] == "plan"]
    receipts = [r for r in rows if r["event"] == "receipt"]
    assert len(plans) == len(receipts) == 2
    assert totals(rows) == summary["counts"] == dict(launched_trials=12, queries=4, card_hours=0,
                                                     reserved_trials=0, reserved_hours=0)
    assert len(list(runtime.work.rglob("predict_report.json"))) == 24
    assert rows[0]["event"] == "canary" and rows[0]["ok"]
    for i, (frozen, receipt) in enumerate(zip(plans, receipts, strict=True)):
        before = rows[:rows.index(frozen)]
        card, chosen, control = pwm.propose(settings, smoke, before)
        assert plan.verify(runtime, settings, frozen) == card
        note = (runtime.ledger / "notes" / (card["card_id"] + ".md")).read_text()
        assert card["hypothesis"] in note and "model.pwm_bundle" not in note
        assert frozen["manifest"]["protocol"] == "02§6@1.3"
        assert frozen["manifest"]["feedback_sha256"] == [r["sha256"] for r in receipts[:i]]
        assert frozen["parents"] == [r["card_id"] for r in receipts[:i]]
        assert frozen["manifest"]["candidate"] == chosen and frozen["manifest"]["reference"] == control
        assert receipt["code"] == "DONE" and not receipt["registrable"] and not receipt["promoted"]
        assert receipt["factor"] == card["factor"] and len(receipt["feedback"]) == 2
        for arm in ("reference", "candidate"):
            for seed in settings["seeds"]:
                folder = runner.location(runtime, frozen, arm, seed)
                config = schema.read(folder / "config.json")
                report = schema.read(folder / "train_report.json")
                assert config["contract_target"] == "1.3"
                if arm == "candidate" or i:
                    assert config["model"]["pwm"] == config["pwm_layout"]["bridge"] == "factored"
                    assert config["pwm_layout"]["plan"]["hist_reveal_lags"] == [4]
                    if arm == "candidate":
                        assert report["memory"]["pwm"]["body_macs_per_user"] == 130944
                        assert report["memory"]["pwm"]["score_bytes_per_layer"] == 129024
                    assert len(set(config["pwm_layout"]["group_ids"])) == (
                        1 if config["model"]["pwm_grouping"] == "single" else 2)
                else:
                    assert "pwm" not in config["model"] and "pwm_layout" not in config
                assert report["recipe_sha256"] == schema.digest(frozen["manifest"][arm])
                assert (folder / "model.safetensors").exists()
    assert len(seal.seal(runtime, journal)) == 2
    assert views.stamp(runtime.ledger, rows) == 2
    assert cli.main(args) == 2  # 不得覆盖已有演练账本。
