"""M9-A：编排层不导入交付代码，开发入口不能启用正式权限。"""

import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys

import pytest

from rsi import cli, guard, plan, policy, propose, schema
from tools.env_policy import DELIVERED_DIRS, READONLY_DIRS, WRITABLE_DIRS


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "rsi/policy.example.json"


@pytest.fixture
def settings():
    return schema.read(POLICY)


def _violations(source):
    problems = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            names = []
        for name in names:
            if name.split(".")[0] not in sys.stdlib_module_names | {"rsi"} and name != "tools.env_policy":
                problems.append(name)
        if isinstance(node, ast.Attribute) and node.attr in {"environ", "getenv", "import_module", "putenv"}:
            problems.append(node.attr)
        if isinstance(node, ast.Name) and node.id in {"__import__", "eval", "exec"}:
            problems.append(node.id)
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            problems.extend(a.name for a in node.names if a.name in {"getenv", "putenv", "environ"})
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if any(x in node.value for x in READONLY_DIRS) or re.match(r"^(?:/[\w.]|[a-zA-Z]:[\\/])", node.value):
                problems.append(node.value)
    return problems


def test_orchestrator_imports_and_delivery():
    modules = sorted((ROOT / "rsi").rglob("*.py"))
    assert len(modules) > 1
    for path in modules:
        assert not _violations(path.read_text()), path
    assert not {"rsi", "m8_replay"} & set(DELIVERED_DIRS)
    assert "ledger" not in WRITABLE_DIRS and "recipes/auto" in WRITABLE_DIRS
    assert not (ROOT / "rsi/run.py").exists()


def test_old_commands_and_package_cannot_reenter_the_main_checkout():
    """M9§2.2：旧代码留在标签，打包、静态扫描与业务测试均无需它。"""
    import tomllib
    from tools.env_policy import OWN_PACKAGES, BUSINESS_PACKAGES

    legacy = "m8_replay"
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]
    assert not (ROOT / legacy).exists()
    assert legacy not in {*OWN_PACKAGES, *BUSINESS_PACKAGES, *cfg["packages"], *cfg["package-data"]}
    for path in (ROOT / "tests").glob("test_*.py"):
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != legacy, path
            elif isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != legacy for a in node.names), path


@pytest.mark.parametrize("bad", [
    "import evaluator", "from panel_io import synth", "import train", "from os import getenv as read",
    "from m8_replay import parallel", "import m8_replay.run",
    "from yaml import safe_load", "os.environ.copy()", "os.getenv('TAG')", "from torch import optim",
    "importlib.import_module('model')", "__import__('ledger')", "x='contracts'", "x='/fixed/input'",
])
def test_isolation_scanner_rejects_forbidden_examples(bad):
    assert _violations(bad)


def test_child_process_uses_only_approved_entry_and_slot():
    command = guard.argv("launcher", "train", slot=3)
    assert command[:6] == ["env", "-u", "PYTHONPATH", "-u", "PYTHONHOME", "ASCEND_RT_VISIBLE_DEVICES=3"]
    assert "-EsB" in command
    with pytest.raises(schema.Blocked):
        guard.argv("train", "--panel", "private")


@pytest.mark.parametrize("raw", [b'{"x":1,"x":2}', b'{"x":{"z":0,"z":0}}', b'1e999', b'NaN', b'-Infinity', b'{'])
def test_bad_json(raw):
    with pytest.raises(schema.Blocked):
        schema.decode(raw)


def test_canonical_json_and_exclusive_write(tmp_path):
    path = tmp_path.resolve() / "nested/config.json"
    schema.save(path, {"b": 2, "a": 1})
    schema.save(path, {"a": 1, "b": 2})
    assert path.read_bytes() == b'{"a":1,"b":2}\n'
    with pytest.raises(schema.Blocked):
        schema.save(path, {"a": 2})
    link = path.parent.parent / "alias"
    link.symlink_to(path.parent, target_is_directory=True)
    for op in (schema.read, schema.file_hash, lambda p: schema.save(p, {}, replace=True)):
        with pytest.raises(schema.Blocked):
            op(link / path.name)
    assert schema.read(path)["a"] == 1


@pytest.mark.parametrize("field,value", [
    ("seeds", [17, 17, 43]), ("seeds", [17, 29, 43.0]), ("round_id", "../runs"),
    ("train_panels", ["synth/A01"]), ("judge_anchors", ["synth/A01", "synth/A04"]),
    ("train_panels", ["synth/.."]), ("scope", "production"), ("n_boot", 999),
    ("slots", [0]), ("delta", True), ("budget.max_card_hours", 1),
    ("limits.timeout_seconds", 7201), ("limits.max_parallel", False), ("limits.memory_bytes", 4),
    ("gates.repro_tolerance", 0.001), ("budget.soft_fraction", 0.0), ("budget.max_trials", 0),
    ("labels", "secret"), ("bootstrap_seed", float("inf")),
])
def test_policy_rejects_partial_changed_or_unsafe_options(settings, field, value):
    policy.check(settings)
    target = settings
    for part in field.split(".")[:-1]:
        target = target[part]
    target[field.split(".")[-1]] = value
    with pytest.raises(schema.Blocked):
        policy.check(settings)


def test_slots_and_budget_do_not_create_npu_authority(settings, tmp_path):
    runtime = guard.Runtime(ROOT, tmp_path, tmp_path, {"status": "development"}, "", "", None)
    guard.development(runtime, settings)
    settings.update(backend="npu", slots=[0, 1])
    settings["limits"]["memory_bytes"] = 1 << 30
    with pytest.raises(schema.Blocked):
        policy.check(settings)
    settings["budget"]["max_card_hours"] = 1
    policy.check(settings)
    with pytest.raises(schema.Blocked):
        guard.development(runtime, settings)
    settings["slots"] = [0, 0]
    with pytest.raises(schema.Blocked):
        policy.check(settings)


@pytest.mark.parametrize("field,value", [
    ("tier", "S"), ("card_id", "../escape"), ("factor", "learning_rate"),
    ("question.judge_anchors", ["synth/A01", "synth/A04"]), ("question.judge_on", ["test"]),
    ("question.init_from", "secret"), ("question.check_fusion", True), ("question.gbdt_reference", "tree"),
    ("question.objective", "challenge"), ("question.delta", True), ("question.expect", "不低于"),
    ("question.mode", "loose"), ("question.pretrain_panels", ["synth/A00"]), ("recipe.path", "../x"),
    ("recipe.sha256", "00"), ("execution.devices", True), ("execution.timeout_seconds", 900),
    ("priors_check.conflicts_with", ["先验"]), ("priors_check.cited_analyses", [None]),
    ("extra_args", ["--unsafe-read"]),
])
def test_experiment_card_rejects_undeclared_capability(settings, field, value):
    control = propose.baseline(schema.read(ROOT / "recipes/smoke.json"))
    card, recipe = propose.propose(settings, control, [])
    plan.validate(card, recipe, control, settings)
    node = card
    parts = field.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value
    with pytest.raises(schema.Blocked):
        plan.validate(card, recipe, control, settings)


def test_frozen_single_factor_and_parent_provenance(settings):
    control = propose.baseline(schema.read(ROOT / "recipes/smoke.json"))
    first, recipe = propose.propose(settings, control, [])
    bad = deepcopy(recipe)
    bad["train"]["epochs"] += 1
    with pytest.raises(schema.Blocked):
        plan.validate(first, bad, control, settings)
    settings["mode"] = "autonomous"
    with pytest.raises(schema.Blocked):
        plan.validate(first, recipe, control, settings)
    for evidence, expected in [(["通过", "通过"], "n_bins"), (["通过", "未通过"], "norm_shrink")]:
        next_card, chosen = propose.propose(settings, control, [{**first, "feedback": evidence}])
        plan.validate(next_card, chosen, control, settings)
        assert next_card["parent_card_ids"] == [first["card_id"]]
        assert next_card["factor"] == expected
        next_card["parent_card_ids"] = [next_card["card_id"]]
        with pytest.raises(schema.Blocked):
            plan.validate(next_card, chosen, control, settings)


@pytest.mark.parametrize("bad", ["early_stopping", "patience", "unsafe_read", "out", "split", "teacher", "gbdt"])
def test_hidden_recipe_fields(bad):
    with pytest.raises(schema.Blocked):
        schema.recipe({"model": {"nested": [{bad: True}]}, "train": {"epochs": 1}})


def test_alias_nested_outputs_and_dirty_code_rejected_before_work(tmp_path):
    base = tmp_path.resolve()
    link = base / "alias"
    link.symlink_to(base, target_is_directory=True)
    for path in (base / "work/out", link / "out", base / "work/../out"):
        with pytest.raises(schema.Blocked):
            guard.disjoint(base / "work", path)
    with pytest.raises(schema.Blocked):
        guard.installed(base)


def test_wrong_or_writable_trust_fails(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    code, trust = base / "code", base / "authority"
    report = {"contract": {"name": "SHA256SUMS"}, "protected": {"name": "PROTECTED_SHA256SUMS"}}
    for root in (code, trust):
        for name in ("contracts/SHA256SUMS", "contracts/ENV_LOCK", "PROTECTED_SHA256SUMS"):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("测试占位")
    for wrong in (None, code, trust):
        with pytest.raises(schema.Blocked):
            guard.check_publication(code, wrong, report)
    # root 运行测试时 chmod 仍然可写，这里只模拟文件系统已只读，仍真正逐字节比对。
    monkeypatch.setattr(os, "access", lambda *args: False)
    guard.check_publication(code, trust, report)
    (trust / "PROTECTED_SHA256SUMS").write_text("与代码包不一致")
    with pytest.raises(schema.Blocked):
        guard.check_publication(code, trust, report)


def test_formal_missing_attachments_no_work_no_ledger(tmp_path, capsys):
    base = tmp_path.resolve()
    work, ledger = base / "work", base / "ledger"
    args = ["round", "--formal", "--work-root", str(work), "--ledger-root", str(ledger),
            "--policy", str(POLICY), "--code-root", str(ROOT)]
    assert cli.main(args) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "POLICY_BLOCKED"
    assert not work.exists() and not ledger.exists()
