"""启动器（03§1.1）：每条职责配一个故意违规的反例。"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="经启动器跑 train 要 torch（03§2 白名单内）")
pytest.importorskip("pyarrow", reason="隔离视图要 pyarrow（03§2 白名单内）")
pytest.importorskip("safetensors", reason="03§1 禁止 pickle，权重用 safetensors")

from launcher import cli  # noqa: E402
from launcher.core import (  # noqa: E402
    ACCESS_LOG,
    RUNS_DIR,
    TRIALS_FILE,
    LaunchError,
    LaunchRequest,
    compare_self_report,
    launch,
    read_key,
    sign,
    verify_access_log,
)
from panel_io.synth import SynthConfig, make_panel  # noqa: E402
from panel_io.views import export_view  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SMOKE_RECIPE = REPO / "recipes" / "smoke.json"


def _unlock(path: Path) -> None:
    """封存的产物是只读的；测试要改它们来造反例，先放开写权限。"""
    for p in [path, *path.rglob("*")]:
        if p.exists() and not p.is_symlink():
            p.chmod(0o755 if p.is_dir() else 0o644)


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    """一份合成面板、两种视图、一把密钥、一个登记目录，外加一次成功的训练和推理。"""
    root = tmp_path_factory.mktemp("launcher")
    cfg = SynthConfig(n_users=600, n_periods=6, n_numeric=3, tasks=("churn",),
                      positive_rate=0.3, label_signal=0.85, seed=0)
    full = root / "full" / cfg.anchor
    make_panel(cfg).write(full)
    export_view(full, root / "train_view", training=True)
    export_view(full, root / "inf_view", training=False)
    key = root / "secret" / "key"
    key.parent.mkdir()
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    reg = root / "registry"
    w = dict(root=root, full=full, train_view=root / "train_view", inf_view=root / "inf_view", key=key, reg=reg)
    w["train_log"] = launch(_train(w, root / "model"))
    w["model"] = root / "model"
    w["predict_log"] = launch(_predict(w, root / "pred"))
    w["pred"] = root / "pred"
    return w


def _train(w: dict, out: Path, **over) -> LaunchRequest:
    kw = dict(role="train", out=out, key=w["key"], registry=w["reg"], task="churn",
              panels=[w["train_view"]], seed=11, recipe=SMOKE_RECIPE, extra_args=["--quiet"])
    kw.update(over)
    return LaunchRequest(**kw)


def _predict(w: dict, out: Path, **over) -> LaunchRequest:
    kw = dict(role="predict", out=out, key=w["key"], registry=w["reg"], task="churn",
              panels=[w["inf_view"]], model=w.get("model"), extra_args=["--quiet"])
    kw.update(over)
    return LaunchRequest(**kw)


def _copy_run(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    _unlock(dst)
    return dst


# ------------------------------------------------------------------ 正例


def test_train_and_predict_produce_signed_logs(world: dict) -> None:
    t, p = world["train_log"], world["predict_log"]
    assert t["exit_code"] == 0 and p["exit_code"] == 0
    assert [m["reads"] for m in t["mounts"]] == ["features", "labels:churn"]
    assert all(m["split"] == "train" for m in t["mounts"] if m["reads"].startswith("labels:"))
    assert [m["reads"] for m in p["mounts"]] == ["features", "eval_users:churn"]
    assert t["self_report"] == {"checked": True, "undeclared": [], "not_mounted": []}
    assert p["parents"][0]["run_id"] == t["run_id"]
    assert p["inherited"][0]["mounts"] == t["mounts"], "推理记录要带上模型自己的读取记录（03§1.1 第 2 条）"
    assert set(t["artifacts"]) >= {"config.json", "model.safetensors", "train_report.json"}
    assert set(p["artifacts"]) == {"predict_report.json", "result_0.csv"}
    assert t["integrity"] == "development" and t["env_id"] is None
    assert verify_access_log(world["pred"], world["key"].read_bytes(), world["reg"]) == p
    assert verify_access_log(world["model"], world["key"].read_bytes(), world["reg"]) == t


def test_outputs_are_sealed(world: dict) -> None:
    for p in [*world["model"].iterdir(), *world["pred"].iterdir()]:
        assert not os.access(p, os.W_OK) or os.geteuid() == 0, p
        assert (p.stat().st_mode & 0o222) == 0, f"{p} 没有封存成只读"


def test_every_train_launch_is_counted(world: dict) -> None:
    rows = [json.loads(x) for x in (world["reg"] / TRIALS_FILE).read_text().splitlines()]
    assert world["train_log"]["run_id"] in {r["run_id"] for r in rows}
    assert all("card_hours" in r for r in rows)
    assert world["predict_log"]["run_id"] not in {r["run_id"] for r in rows}, "推理不算试验"


def test_failed_train_is_still_counted_and_signed(world: dict, tmp_path: Path) -> None:
    """失败的也算（03§4.2）：任务名不存在，train.py 报错退出，试验仍然登记。"""
    log = launch(_train(world, tmp_path / "fail", task="no_such_task"))
    assert log["exit_code"] != 0
    rows = [json.loads(x) for x in (world["reg"] / TRIALS_FILE).read_text().splitlines()]
    assert any(r["run_id"] == log["run_id"] and r["exit_code"] != 0 for r in rows)
    assert log["self_report"] == {"checked": False}


# ------------------------------------------------------------------ 只挂载隔离视图


def test_full_panel_is_refused(world: dict, tmp_path: Path) -> None:
    """完整面板带 test 标签和 eval 统计，没有准备端回执，不能直接交给训练。"""
    with pytest.raises(LaunchError, match="没有准备端回执"):
        launch(_train(world, tmp_path / "o", panels=[world["full"]]))


def test_inference_view_cannot_be_a_training_panel(world: dict, tmp_path: Path) -> None:
    with pytest.raises(LaunchError, match="不是合格的隔离视图"):
        launch(_train(world, tmp_path / "o", panels=[world["inf_view"]]))


def test_training_view_cannot_feed_predict(world: dict, tmp_path: Path) -> None:
    """推理视图不得带标签（03§1.1 第 1 条）。"""
    with pytest.raises(LaunchError, match="不是合格的隔离视图"):
        launch(_predict(world, tmp_path / "o", panels=[world["train_view"]]))


def test_tampered_view_is_refused(world: dict, tmp_path: Path) -> None:
    view = tmp_path / "view"
    shutil.copytree(world["train_view"], view)
    meta = json.loads((view / "meta.json").read_text())
    meta["tasks"][0]["positive_rate"] = 0.5  # 往投影 meta 里塞回评测统计
    (view / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(LaunchError, match="不是合格的隔离视图"):
        launch(_train(world, tmp_path / "o", panels=[view]))


# ------------------------------------------------------------------ 路径与密钥


def test_out_must_be_empty(world: dict, tmp_path: Path) -> None:
    out = tmp_path / "o"
    out.mkdir()
    (out / "smuggled.json").write_text("{}")
    with pytest.raises(LaunchError, match="不存在或空的目录"):
        launch(_train(world, out))


def test_key_inside_a_visible_input_is_refused(world: dict, tmp_path: Path) -> None:
    view = tmp_path / "view"
    shutil.copytree(world["train_view"], view)
    key = view.parent / "view" / "features" / "k"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    with pytest.raises(LaunchError, match="子进程可见"):
        launch(_train(world, tmp_path / "o", panels=[view], key=key))


def test_registry_inside_out_is_refused(world: dict, tmp_path: Path) -> None:
    with pytest.raises(LaunchError, match="登记目录"):
        launch(_train(world, tmp_path / "reg" / "o", registry=tmp_path / "reg"))


@pytest.mark.parametrize("mode, data, message", [(0o644, 32, "属主以外"), (0o600, 8, "太短")])
def test_bad_keys_are_refused(tmp_path: Path, mode: int, data: int, message: str) -> None:
    key = tmp_path / "k"
    key.write_bytes(os.urandom(data))
    key.chmod(mode)
    with pytest.raises(LaunchError, match=message):
        read_key(key)


# ------------------------------------------------------------------ 读取记录的核对


def test_swapped_weights_are_detected(world: dict, tmp_path: Path) -> None:
    run = _copy_run(world["model"], tmp_path / "m")
    w = run / "model.safetensors"
    w.write_bytes(w.read_bytes()[:-1] + b"\0")
    with pytest.raises(LaunchError, match="产物与读取记录登记的摘要不一致"):
        verify_access_log(run, world["key"].read_bytes(), world["reg"])


def test_swapped_predictions_are_detected(world: dict, tmp_path: Path) -> None:
    run = _copy_run(world["pred"], tmp_path / "p")
    (run / "result_0.csv").write_text("USER_ID,churn\n")
    with pytest.raises(LaunchError, match="产物与读取记录登记的摘要不一致"):
        verify_access_log(run, world["key"].read_bytes(), world["reg"])


def test_extra_file_next_to_artifacts_is_detected(world: dict, tmp_path: Path) -> None:
    run = _copy_run(world["model"], tmp_path / "m")
    (run / "notes.txt").write_text("x")
    with pytest.raises(LaunchError, match="产物与读取记录登记的摘要不一致"):
        verify_access_log(run, world["key"].read_bytes(), world["reg"])


def test_edited_log_breaks_the_signature(world: dict, tmp_path: Path) -> None:
    """把标签截止期改小，冒充没越界。"""
    run = _copy_run(world["model"], tmp_path / "m")
    log = json.loads((run / ACCESS_LOG).read_text())
    log["mounts"][1]["cutoff"] -= 10
    (run / ACCESS_LOG).write_text(json.dumps(log))
    with pytest.raises(LaunchError, match="签名不符"):
        verify_access_log(run, world["key"].read_bytes(), world["reg"])


def test_re_signing_without_the_registry_copy_is_detected(world: dict, tmp_path: Path) -> None:
    """就算拿到密钥重新签名，登记目录里的副本对不上也拒绝。"""
    run = _copy_run(world["model"], tmp_path / "m")
    key = world["key"].read_bytes()
    log = json.loads((run / ACCESS_LOG).read_text())
    log["mounts"][1]["cutoff"] -= 10
    log["signature"] = sign(log, key)
    (run / ACCESS_LOG).write_text(json.dumps(log))
    with pytest.raises(LaunchError, match="副本"):
        verify_access_log(run, key, world["reg"])


def test_wrong_key_is_refused(world: dict) -> None:
    with pytest.raises(LaunchError, match="签名不符"):
        verify_access_log(world["model"], os.urandom(32), world["reg"])


def test_missing_parent_record_breaks_the_chain(world: dict, tmp_path: Path) -> None:
    reg = tmp_path / "reg"
    shutil.copytree(world["reg"], reg)
    (reg / RUNS_DIR / f"{world['train_log']['run_id']}.json").unlink()
    with pytest.raises(LaunchError, match="父记录"):
        verify_access_log(world["pred"], world["key"].read_bytes(), reg)


def test_model_trained_without_launcher_cannot_be_used(world: dict, tmp_path: Path) -> None:
    """直接跑 train.py 的产物没有读取记录，不能当 --model（03§1.1：直接运行的产物不能用于判定）。"""
    run = _copy_run(world["model"], tmp_path / "m")
    (run / ACCESS_LOG).unlink()
    with pytest.raises(LaunchError, match="不是经启动器产生的产物"):
        launch(_predict(world, tmp_path / "o", model=run))


def test_failed_train_cannot_be_a_parent(world: dict, tmp_path: Path) -> None:
    failed = tmp_path / "fail"
    launch(_train(world, failed, task="no_such_task"))
    with pytest.raises(LaunchError, match="不是成功完成的训练产物"):
        launch(_predict(world, tmp_path / "o", model=failed))


# ------------------------------------------------------------------ 自报对照


def test_self_report_comparison_finds_undeclared_mounts() -> None:
    """视图里有两列标签、自报只申报了一列：多出的那列要被找出来（03§1：与越界同样处理）。"""
    mounts = [
        {"panel": "d/A1", "reads": "features", "cutoff": 9},
        {"panel": "d/A1", "reads": "labels:churn", "cutoff": 13, "split": "train"},
        {"panel": "d/A1", "reads": "labels:drop", "cutoff": 13, "split": "train"},
    ]
    usage = [
        {"panel": "d/A1", "use": "finetune", "reads": "labels:churn", "cutoff": 13},
        {"panel": "d/A1", "use": "norm_stats", "reads": "features", "cutoff": 9},
        {"panel": "d/A1", "use": "early_stop", "reads": "labels:churn", "cutoff": 13},
        {"panel": "d/A0", "use": "pretrain", "reads": "features", "cutoff": 5},
    ]
    got = compare_self_report(mounts, usage)
    assert got["undeclared"] == [["d/A1", "labels:drop", 13]]
    assert got["not_mounted"] == [["d/A0", "features", 5]]


# ------------------------------------------------------------------ 命令行


def test_cli_returns_child_exit_code_and_forwards_args(world: dict, tmp_path: Path) -> None:
    common = ["--key", str(world["key"]), "--registry", str(world["reg"]), "--task", "churn"]
    code = cli.main(["predict", *common, "--out", str(tmp_path / "o"), "--model", str(world["model"]),
                     "--panel", str(world["inf_view"]), "--", "--quiet"])
    assert code == 0
    assert cli.main(["predict", *common, "--out", str(tmp_path / "o2"), "--model", str(world["model"]),
                     "--panel", str(world["full"])]) == 2


def test_cli_formal_refuses_without_lists(world: dict, tmp_path: Path) -> None:
    common = ["--key", str(world["key"]), "--registry", str(world["reg"]), "--task", "churn", "--formal"]
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", *common, "--out", str(tmp_path / "o"), "--model", str(world["model"]),
                  "--panel", str(world["inf_view"])])
    assert exc.value.code == 2


# ------------------------------------------------------------------ 转发参数白名单与计账兜底


@pytest.mark.parametrize(
    "role, bad_extra",
    [
        ("train", ["--panel", "/tmp/evil"]),
        ("train", ["--pretrain-panel", "/tmp/evil"]),
        ("train", ["--init", "/tmp/evil"]),
        ("train", ["--recipe", "/tmp/evil.json"]),
        ("train", ["--seed", "999"]),
        ("train", ["--task", "other"]),
        ("train", ["--devices", "8"]),
        ("train", ["--out", "/tmp/elsewhere"]),
        ("train", ["--unsafe-read"]),
        ("train", ["--batch-size", "64"]),
        ("train", ["--device-cache-mib", "-1"]),
        ("predict", ["--model", "/tmp/evil"]),
        ("predict", ["--panel", "/tmp/evil"]),
        ("predict", ["--task", "other"]),
        ("predict", ["--out", "/tmp/elsewhere"]),
        ("predict", ["--batch-size", "0"]),
        ("predict", ["--unknown-flag"]),
    ],
)
def test_forbidden_extra_args_are_refused(world: dict, tmp_path: Path, role: str, bad_extra: list[str]) -> None:
    """03§1.1：禁止通过 `--` 转发覆盖输入、父模型、配方、种子、卡数、输出路径或账本开关。"""
    req = _train(world, tmp_path / "o", extra_args=bad_extra) if role == "train" else _predict(
        world, tmp_path / "o", extra_args=bad_extra
    )
    with pytest.raises(LaunchError, match="转发参数"):
        launch(req)


def test_allowed_extra_args_are_recorded_and_signed(world: dict, tmp_path: Path) -> None:
    """白名单内的转发参数必须规范化写入 access_log 并纳入签名（03§1.1）。"""
    log = launch(_predict(world, tmp_path / "p_extra", extra_args=["--quiet", "--batch-size=128"]))
    assert log["exit_code"] == 0
    assert log["extra_args"] == ["--quiet", "--batch-size", "128"]
    # 篡改 extra_args 必须破坏签名
    tampered = dict(log, extra_args=["--quiet"])
    assert tampered["signature"] != sign(tampered, world["key"].read_bytes())


def test_missing_or_symlink_recipe_refused_before_launch(world: dict, tmp_path: Path) -> None:
    """--recipe 必须在启动子进程前验证存在且非符号链接，不能在训练结束后崩掉丢计账。"""
    with pytest.raises(LaunchError, match="--recipe"):
        launch(_train(world, tmp_path / "o1", recipe=tmp_path / "missing.json"))
    link = tmp_path / "link.json"
    link.symlink_to(SMOKE_RECIPE)
    with pytest.raises(LaunchError, match="--recipe"):
        launch(_train(world, tmp_path / "o2", recipe=link))


def test_compare_self_report_handles_none_and_mixed_types() -> None:
    """自报字段含 None 或字符串 cutoff 时不能在排序时抛 TypeError 导致丢计账。"""
    mounts = [{"panel": "d/A1", "reads": "features", "cutoff": 9}]
    usage = [
        {"panel": None, "use": "norm_stats", "reads": "features", "cutoff": None},
        {"panel": "d/A1", "use": "norm_stats", "reads": "features", "cutoff": "9"},
    ]
    got = compare_self_report(mounts, usage)
    assert got["undeclared"] == [["d/A1", "features", 9]]
    assert len(got["not_mounted"]) == 2


def test_code_digest_covers_evaluator() -> None:
    """predict.py 依赖 evaluator.predictions，代码摘要必须覆盖 evaluator。"""
    from launcher.core import CODE_DIRS

    assert "evaluator" in CODE_DIRS


def test_trial_still_recorded_when_child_writes_symlink(world: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """03§4.2：即使子进程写出非法符号链接导致后续封存/摘要失败，试验次数和卡时也必须入账。"""
    import subprocess
    from launcher import core

    reg = tmp_path / "reg"
    out = tmp_path / "bad_out"

    def fake_run(cmd, cwd, check=False):
        (Path(cwd) / "evil_link").symlink_to(SMOKE_RECIPE)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(core.subprocess, "run", fake_run)
    with pytest.raises(LaunchError, match="符号链接"):
        launch(_train(world, out, registry=reg))
    rows = [json.loads(x) for x in (reg / TRIALS_FILE).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["card_hours"] >= 0


def test_hash_binds_tree_and_rejects_directory_links(tmp_path):
    from launcher.core import CODE_DIRS, ENTRY_FILES, code_digest

    assert "gbdt" in CODE_DIRS
    for folder in CODE_DIRS:
        (tmp_path / folder).mkdir()
    for name in ENTRY_FILES:
        (tmp_path / name).write_text("")
    tree = tmp_path / "gbdt" / "control.py"
    tree.write_text("x = 1")
    before = code_digest(tmp_path)
    tree.write_text("x = 2")
    assert code_digest(tmp_path) != before
    (tree.parent / "alias").symlink_to(tmp_path / "model", target_is_directory=True)
    with pytest.raises(LaunchError, match="符号链接"):
        code_digest(tmp_path)


@pytest.mark.parametrize("extra", [
    ["--quiet", "--quiet"], ["--device-cache-mib=8", "--device-cache-mib", "12"],
])
def test_repeated_options_refused_before_launch(world, tmp_path, extra):
    with pytest.raises(LaunchError, match="只能指定一次"):
        launch(_train(world, tmp_path / "out", extra_args=extra))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("kind", ["hardlink", "reserved", "fifo"])
def test_invalid_child_output_is_charged_and_not_sealed(world, tmp_path, monkeypatch, kind):
    import subprocess
    from launcher import core

    sentinel = tmp_path / "file"
    sentinel.write_bytes(b"keep")
    original = sentinel.stat().st_mode

    def fake_run(cmd, cwd, check=False):
        if kind == "hardlink":
            os.link(sentinel, cwd / "bad")
        elif kind == "fifo":
            os.mkfifo(cwd / "bad")
        else:
            (cwd / ACCESS_LOG).write_text("{}")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(core.subprocess, "run", fake_run)
    registry = tmp_path / "reg"
    with pytest.raises(LaunchError, match="03§1.1"):
        launch(_train(world, tmp_path / "out", registry=registry))
    assert sentinel.stat().st_mode == original and sentinel.read_bytes() == b"keep"
    assert len((registry / TRIALS_FILE).read_text().splitlines()) == 1
    assert not list((registry / RUNS_DIR).iterdir())


@pytest.mark.parametrize("bad", ["[]", "{", '{"k":1,"k":2}', '{"signature":"损坏"}'])
def test_malformed_records_are_a_premise_failure(world, tmp_path, bad):
    run = _copy_run(world["model"], tmp_path / "model")
    (run / ACCESS_LOG).write_text(bad)
    with pytest.raises(LaunchError, match="03§1.1"):
        verify_access_log(run, world["key"].read_bytes(), world["reg"])
