"""rsi.cli drill：一条命令的演练不得复用旧目录，免得把新演练记进旧账本。"""

import json

from rsi import cli


def test_drill_refuses_a_non_empty_base(tmp_path, capsys):
    (tmp_path / "old.json").write_text("{}")
    assert cli.main(["drill", "--base", str(tmp_path)]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["code"] == "POLICY_BLOCKED" and out["registrable"] is False
