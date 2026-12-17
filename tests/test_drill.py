"""rsi.cli drill：一条命令的演练不得复用旧目录，免得把新演练记进旧账本。"""

import json

from rsi import cli


def test_drill_refuses_a_non_empty_base(tmp_path, capsys):
    (tmp_path / "old.json").write_text("{}")
    assert cli.main(["drill", "--base", str(tmp_path)]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["code"] == "POLICY_BLOCKED" and out["registrable"] is False


def test_drill_rejects_temporary_ledger_for_a_standing_budget(tmp_path, capsys):
    template = cli.guard.SOURCE / "rsi/policy.example.json"
    policy = json.loads(template.read_text())
    policy["budget"].update(budget_id="b1", expires_on="2999-12-31")
    file = tmp_path.resolve() / "policy.json"
    file.write_text(json.dumps(policy))
    base = tmp_path.resolve() / "new"
    assert cli.main(["drill", "--base", str(base), "--policy", str(file)]) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "POLICY_BLOCKED"
    assert not base.exists()


def test_drill_rejects_inside_code_before_creating_any_folder(tmp_path, capsys):
    code = tmp_path.resolve()
    base = code / "refused"
    assert cli.main(["drill", "--base", str(base), "--code-root", str(code)]) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "POLICY_BLOCKED"
    assert not base.exists()


def test_standing_policy_changes_only_round_and_never_ledger(tmp_path):
    import pytest
    from rsi import schema

    base = tmp_path.resolve()
    path = base / "approved.json"
    policy = json.loads((cli.guard.SOURCE / "rsi/policy.example.json").read_text())
    policy["budget"].update(budget_id="B1", expires_on="2999-12-31")
    budget = dict(policy["budget"])
    argv = ["round", "--policy", str(path), "--round-id", "second"]
    args = cli.parser().parse_args(argv)
    assert cli._roots(args, path, policy) == (base / "work", base / "records")
    assert policy["round_id"] == "second" and policy["budget"] == budget
    forbidden = cli.parser().parse_args(argv + ["--ledger-root", str(base / "reset")])
    with pytest.raises(schema.Blocked, match="共享账本"):
        cli._roots(forbidden, path, policy)
    del policy["budget"]["budget_id"]
    del policy["budget"]["expires_on"]
    with pytest.raises(schema.Blocked, match="单轮授权"):
        cli._roots(args, path, policy)
