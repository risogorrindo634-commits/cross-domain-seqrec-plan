"""M9-B：真实 CLI、启动器、双期判定、重复领取和回执篡改。全程使用合成数据。"""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from rsi import artifact_check, canary, cli, guard, plan, runner, schema, views
from rsi.dag_ledger import Journal, totals
from tools.env_policy import DELIVERED_DIRS, ENTRY_MODULES


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "rsi/policy.example.json"


@pytest.fixture
def checkout(tmp_path):
    # 复制当前源码至独立的干净样本检出。测试不能依赖调用方无未提交改动。
    base = tmp_path.resolve() / "code"
    for name in DELIVERED_DIRS:
        shutil.copytree(ROOT / name, base / name, ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "auto", "m9_fixture.py"))
    for name in ENTRY_MODULES:
        shutil.copyfile(ROOT / name, base / name)
    (base / ".gitignore").write_text("__pycache__/\n*.pyc\n")
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=测试", "-c", "user.email=example@invalid",
                                                "-c", "commit.gpgsign=false", "commit", "-qm", "M9"]):
        subprocess.run(["git", *args], cwd=base, check=True)
    return base


def _options(code):
    return ["--code-root", str(code), "--policy", str(POLICY), "--work-root", str(code.parent / "work"),
            "--ledger-root", str(code.parent / "records")]


def _call(capsys, code, command, *args, expected=0):
    rc = cli.main([command, *_options(code), *args])
    output = capsys.readouterr()
    assert rc == expected, (output.out, output.err)
    return json.loads(output.out)


def test_cli_dirty_checkout_rejected(checkout, capsys):
    (checkout / "model" / "untracked.py").write_text("")
    result = _call(capsys, checkout, "round", expected=2)
    assert result["code"] == "POLICY_BLOCKED"
    assert not (checkout.parent / "records").exists()


def test_canary_failure_triggers_durable_halt_before_trials(checkout, capsys, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("故意破坏合成反例")

    monkeypatch.setattr(canary, "scenarios", broken)
    assert _call(capsys, checkout, "canary", expected=2)["code"] == "PREMISE_FAILED"
    assert _call(capsys, checkout, "round", expected=2)["code"] == "PREMISE_FAILED"
    assert _call(capsys, checkout, "status")["state"] == "halted"
    rows = [json.loads(line) for line in (checkout.parent / "records/events.jsonl").read_bytes().splitlines()]
    assert rows[0]["event"] == "canary" and not rows[0]["ok"]
    assert len([r for r in rows if r["event"] == "canary"]) == 1
    assert not totals(rows)["launched_trials"]


def test_one_supervised_round_no_mocked_results(checkout, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    work, root = checkout.parent / "work", checkout.parent / "records"
    settings = schema.read(POLICY)
    # 只冻结计划。故意给错批准摘要时，不得生成任何训练或查询。
    card = _call(capsys, checkout, "round", "--dry-run")
    assert card["launched_trials"] == 0
    assert _call(capsys, checkout, "run", "--approve", "0" * 64, expected=2)["code"] == "POLICY_BLOCKED"
    assert not (work / "runs").exists() and not (root / "comparisons").exists()
    result = _call(capsys, checkout, "run", "--approve", card["plan_sha256"])
    assert result["status"] == "done" and not result["registrable"]
    assert result["counts"] == {"launched_trials": 6, "card_hours": 0, "queries": 2,
                                 "reserved_trials": 0, "reserved_hours": 0}
    runtime = guard.start(checkout, work, root)
    journal = Journal(runtime, settings)
    rows = journal.snapshot()
    assert rows[0]["checks"] == {"gain": "通过", "future": "refused", "noise": "证据不足",
                                 "unsafe": "refused", "backfill": "refused", "reproducibility": "passed"}
    frozen, = [r for r in rows if r["event"] == "plan"]
    assert frozen["plan_sha256"] == card["plan_sha256"]
    assert plan.verify(runtime, settings, frozen)["card_id"] == card["card_id"]
    trial_rows = [json.loads(line) for line in (work / "inputs/registry/trials.jsonl").read_bytes().splitlines()]
    settled = [r for r in rows if r["event"] == "settled"]
    assert len(trial_rows) == len(settled) == 6
    assert {r["run_id"] for r in trial_rows} == {r["run_id"] for r in settled}
    assert all(r["code"] == "DONE" and r["peak_bytes"] is None for r in settled)
    assert all(r["launched"] and not r["uncertain"] for r in settled)
    receipts = [r for r in rows if r["event"] == "receipt"]
    assert len(receipts) == 1 and receipts[0]["memory"] == "只报数、不判定"
    assert receipts[0]["promoted"] is False and receipts[0]["registrable"] is False
    assert [(r["panel"], r["signed"]) for r in rows if r["event"] == "comparison"] == [
        ("synth/A01", True), ("synth/A02", True)]
    assert len(list((work / "runs").rglob("predict_report.json"))) == 12
    assert len(list((work / "runs").rglob("train_report.json"))) == 6
    for path in (work / "runs").rglob("access_log.json"):
        access = schema.read(path)
        assert access == schema.read(work / "inputs/registry/runs" / (access["run_id"] + ".json"))
        if access["role"] == "predict":
            assert all(not m["reads"].startswith("labels:") for m in access["mounts"])
            assert not (path.parent / "train_report.json").exists()
    for anchor in ("A01", "A02"):
        assert not (work / "inputs/views" / anchor / "labels.parquet").exists()
    assert _call(capsys, checkout, "stamp") == {"checked": 1, "status": "draft"}
    human = (root / "views/human_dashboard.md").read_bytes()
    agent = _call(capsys, checkout, "views")
    assert agent == _call(capsys, checkout, "status")
    assert (root / "views/human_dashboard.md").read_bytes() == human
    private = ("user_id", "eval_users", "Traceback", "command", "registry", "A04", "key", str(work))
    assert all(text not in json.dumps(agent) for text in private)
    duplicate = _call(capsys, checkout, "run", "--approve", card["plan_sha256"], expected=2)
    assert duplicate["code"] == "DUPLICATE" and duplicate["run_id"] == card["run_id"]
    assert totals(journal.snapshot()) == result["counts"]

    # 取证后才做破坏性反例，检查错卡、改配方、换录入与换比较文件都被拦下。
    with pytest.raises(schema.Blocked):
        plan.verify(runtime, settings, dict(frozen, card_id="forged"))
    recipe_path = work / "recipes/auto" / (frozen["recipe_sha256"] + ".json")
    original = recipe_path.read_bytes()
    recipe_path.write_bytes(original + b" ")
    with pytest.raises(schema.Blocked):
        plan.verify(runtime, settings, frozen)
    recipe_path.write_bytes(original)
    folder = runner.location(runtime, frozen, "candidate", 17)
    (folder / "extra.txt").write_text("非登记产物")
    with pytest.raises(schema.Blocked):
        artifact_check.training(folder, settings, frozen, frozen["manifest"]["candidate"], 17)
    comparison = root / "comparisons" / card["card_id"] / "A01/comparison.json"
    original = comparison.read_bytes()
    comparison.write_bytes(original + b"\n")
    with pytest.raises(schema.Blocked):
        views.stamp(root, rows)
    comparison.write_bytes(original)
    note = root / "notes" / (card["card_id"] + ".md")
    assert note.read_text().count("## ") == 6
    note.write_text("被替换的说明")
    with pytest.raises(schema.Blocked):
        views.stamp(root, rows)
    (work / "inputs/views/A01/labels.parquet").touch()
    with pytest.raises(schema.Blocked):
        plan.verify(runtime, settings, frozen)
