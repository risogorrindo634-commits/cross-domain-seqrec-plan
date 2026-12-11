"""两个命令行入口（契约 03 §5：遇到不符合 01 的输入直接报错，退出码非零）。

本机没装 pyarrow，所以落盘那条路走不通。`describe` 只读 meta.json，能照常测；
`validate` 在缺分片时要给一行人话而不是 traceback，这一条反而更该测。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluator import cli as eval_cli
from panel_io import cli as panel_cli
from panel_io.synth import make_panel


def _meta_only(tmp_path: Path) -> Path:
    d = tmp_path / "A00"
    d.mkdir()
    (d / "meta.json").write_text(
        json.dumps(make_panel().meta_json, ensure_ascii=False), encoding="utf-8"
    )
    return d


def test_describe_prints_the_anchor_summary(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code = panel_cli.main(["describe", str(_meta_only(tmp_path))])
    out = capsys.readouterr().out
    assert code == 0
    assert "synth/A00" in out
    assert "锚点 e = 11" in out
    assert "任务 churn" in out
    assert "拟合产物 content_kmeans" in out


def test_validate_without_shards_says_so_in_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    code = panel_cli.main(["validate", str(_meta_only(tmp_path))])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.startswith("panel-io: ")
    assert "01 §4" in captured.err
    assert captured.err.count("\n") == 1, "一行就够，不要 traceback"


def test_synth_without_pyarrow_fails_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """装了 pyarrow 就该写成功，没装就该给一行人话。两种都不是崩溃。"""
    out = tmp_path / "panel"
    code = panel_cli.main(["synth", str(out), "--users", "20", "--periods", "8"])
    captured = capsys.readouterr()
    if code == 0:
        assert (out / "meta.json").is_file()
    else:
        assert code == 2
        assert "pyarrow" in captured.err


def test_evaluator_samples_reproduces_the_whole_table(capsys: pytest.CaptureFixture) -> None:
    code = eval_cli.main(["samples"])
    out = capsys.readouterr().out
    assert code == 0
    for case in "ABCDEFG":
        assert f"样例 {case}" in out
    for premise in ("P1", "P2", "P3"):
        assert f"前提样例 {premise}" in out
    assert "全部复现" in out
