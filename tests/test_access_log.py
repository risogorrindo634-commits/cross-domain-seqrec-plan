"""评测器核对读取记录（02§6 前提 2）：每条职责配一个故意违规的反例。

反例的重点是「光有签名不够」：下面几例里的记录签名都是有效的（用真密钥重签过，登记目录
副本也同步改了），但挂载清单本身越界、或推理挂了标签，评测器照样要拒判。
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="经启动器跑 train 要 torch（03§2 白名单内）")
pytest.importorskip("pyarrow", reason="隔离视图要 pyarrow（03§2 白名单内）")
pytest.importorskip("safetensors", reason="03§1 禁止 pickle，权重用 safetensors")

from evaluator.access import AccessReport, check_access_logs, check_run  # noqa: E402
from evaluator.premise import RunDir, parse_data_usage  # noqa: E402
from launcher.core import ACCESS_LOG, RUNS_DIR, LaunchRequest, launch, sign  # noqa: E402
from panel_io.meta import PanelMeta  # noqa: E402
from panel_io.synth import SynthConfig, make_panel  # noqa: E402
from panel_io.views import export_view  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SMOKE_RECIPE = REPO / "recipes" / "smoke.json"
TASK = "churn"


def _unlock(path: Path) -> None:
    for p in [path, *path.rglob("*")]:
        if p.exists() and not p.is_symlink():
            p.chmod(0o755 if p.is_dir() else 0o644)


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    """一次真实的 train + predict，外加密钥、登记目录和评测锚点。"""
    root = tmp_path_factory.mktemp("access")
    cfg = SynthConfig(n_users=600, n_periods=6, n_numeric=3, tasks=(TASK,),
                      positive_rate=0.3, label_signal=0.85, seed=0)
    full = root / "full" / cfg.anchor
    make_panel(cfg).write(full)
    export_view(full, root / "train_view", training=True)
    export_view(full, root / "inf_view", training=False)
    key_path = root / "secret" / "key"
    key_path.parent.mkdir()
    key_path.write_bytes(os.urandom(32))
    key_path.chmod(0o600)
    reg = root / "registry"
    train_log = launch(LaunchRequest(
        role="train", out=root / "model", key=key_path, registry=reg, task=TASK,
        panels=[root / "train_view"], seed=11, recipe=SMOKE_RECIPE, extra_args=["--quiet"],
    ))
    predict_log = launch(LaunchRequest(
        role="predict", out=root / "pred", key=key_path, registry=reg, task=TASK,
        panels=[root / "inf_view"], model=root / "model", extra_args=["--quiet"],
    ))
    return dict(
        root=root, key_path=key_path, key=key_path.read_bytes(), reg=reg,
        anchor=PanelMeta.load(full), pred=root / "pred", model=root / "model",
        train_log=train_log, predict_log=predict_log,
    )


def _run_dir(world: dict, *dirs: Path, seeds: tuple[int, ...] | None = None, usage: list[dict] | None = None) -> RunDir:
    if seeds is None:
        seeds = (11,) if len(dirs) == 1 else tuple(range(len(dirs)))
    return RunDir(
        name="x",
        seeds=seeds,
        usage=tuple(parse_data_usage(usage or [])),
        prediction_paths=tuple(dirs),
    )


def _check(world: dict, run: RunDir, *, strict: bool = True, side="candidate", view="internal") -> AccessReport:
    """默认走 internal 口径：合成面板的 `available_at` 晚于锚点，train 标签只有内部口径允许（01§9）。"""
    return check_access_logs(
        run, world["anchor"], side=side, view=view,
        key_path=world["key_path"], registry=world["reg"], strict=strict,
    )


def _forge(world: dict, src: Path, dst: Path, mutate) -> Path:
    """复制一次预测产物，改掉读取记录后用真密钥重签，登记目录副本一起改。

    这是「签名有效但内容违规」的反例工厂：签名这一关它过得去。
    """
    shutil.copytree(src, dst)
    _unlock(dst)
    log = json.loads((dst / ACCESS_LOG).read_text(encoding="utf-8"))
    log.pop("signature")
    log["run_id"] = uuid.uuid4().hex  # 换个 run_id，免得污染 world 里那份登记副本
    mutate(log)
    log["signature"] = sign(log, world["key"])
    text = json.dumps(log, ensure_ascii=False, indent=2, sort_keys=True)
    (dst / ACCESS_LOG).write_text(text, encoding="utf-8")
    (world["reg"] / RUNS_DIR / f"{log['run_id']}.json").write_text(text, encoding="utf-8")
    return dst


# ------------------------------------------------------------------ 正例


def test_launcher_output_passes(world: dict) -> None:
    rep = _check(world, _run_dir(world, world["pred"]))
    assert rep.status == "verified" and rep.failures == ()
    assert rep.runs[0]["role"] == "predict"
    assert rep.runs[0]["run_id"] == world["predict_log"]["run_id"]
    assert rep.runs[0]["parents"] == [world["train_log"]["run_id"]]
    assert rep.verified is True


def test_oot_view_refuses_training_on_the_anchor_own_labels(world: dict) -> None:
    """同一份产物换成 oot 口径就越界：锚点自己 train 用户的标签只有 internal 允许（01§9）。"""
    rep = _check(world, _run_dir(world, world["pred"]), view="oot")
    assert rep.status == "failed"
    assert any(f.kind == "out_of_bounds" and "labels:churn" in f.detail for f in rep.failures)


def test_report_is_json_serialisable(world: dict) -> None:
    rep = _check(world, _run_dir(world, world["pred"]))
    assert json.loads(json.dumps(rep.to_json(), ensure_ascii=False))["status"] == "verified"


# ------------------------------------------------------------------ 反例：签名与绑定


def test_swapped_prediction_is_caught(world: dict, tmp_path: Path) -> None:
    """换预测：签名没动，但产物摘要对不上（03§1.1 第 5 条）。"""
    dst = tmp_path / "swapped"
    shutil.copytree(world["pred"], dst)
    _unlock(dst)
    (dst / "result_0.csv").write_text("USER_ID,churn\nu0,0.500000\n", encoding="utf-8")
    rep = _check(world, _run_dir(world, dst))
    assert rep.status == "failed"
    assert [f.kind for f in rep.failures] == ["bad_access_log"]
    assert "摘要不一致" in rep.failures[0].detail


def test_edited_log_without_resign_is_caught(world: dict, tmp_path: Path) -> None:
    dst = tmp_path / "edited"
    shutil.copytree(world["pred"], dst)
    _unlock(dst)
    log = json.loads((dst / ACCESS_LOG).read_text(encoding="utf-8"))
    log["mounts"] = []
    (dst / ACCESS_LOG).write_text(json.dumps(log, ensure_ascii=False), encoding="utf-8")
    rep = _check(world, _run_dir(world, dst))
    assert rep.status == "failed" and "签名不符" in rep.failures[0].detail


def test_wrong_key_refuses(world: dict, tmp_path: Path) -> None:
    other = tmp_path / "other_key"
    other.write_bytes(os.urandom(32))
    other.chmod(0o600)
    rep = check_access_logs(
        _run_dir(world, world["pred"]), world["anchor"], side="candidate", view="internal",
        key_path=other, registry=world["reg"], strict=True,
    )
    assert rep.status == "failed" and "签名不符" in rep.failures[0].detail


def test_missing_registry_copy_refuses(world: dict, tmp_path: Path) -> None:
    """登记目录空了：产物自带的记录再漂亮也不算（00§2#3 自证不算证据）。"""
    empty = tmp_path / "empty_registry"
    (empty / RUNS_DIR).mkdir(parents=True)
    rep = check_access_logs(
        _run_dir(world, world["pred"]), world["anchor"], side="candidate", view="internal",
        key_path=world["key_path"], registry=empty, strict=True,
    )
    assert rep.status == "failed" and "副本" in rep.failures[0].detail


def test_broken_parent_chain_refuses(world: dict, tmp_path: Path) -> None:
    """父记录（训练那次）被删：递归验证断链（03§1.1 第 5 条）。"""
    reg2 = tmp_path / "reg2"
    shutil.copytree(world["reg"], reg2)
    (reg2 / RUNS_DIR / f"{world['train_log']['run_id']}.json").unlink()
    rep = check_access_logs(
        _run_dir(world, world["pred"]), world["anchor"], side="candidate", view="internal",
        key_path=world["key_path"], registry=reg2, strict=True,
    )
    assert rep.status == "failed" and "父记录" in rep.failures[0].detail


def test_key_must_not_be_world_readable(world: dict, tmp_path: Path) -> None:
    loose = tmp_path / "loose_key"
    loose.write_bytes(os.urandom(32))
    loose.chmod(0o644)
    rep = check_access_logs(
        _run_dir(world, world["pred"]), world["anchor"], side="candidate", view="internal",
        key_path=loose, registry=world["reg"], strict=True,
    )
    assert rep.status == "failed" and rep.failures[0].kind == "bad_access_log"


# ------------------------------------------------------------------ 反例：签名有效但内容违规


def test_labels_mounted_during_inference_refuses(world: dict, tmp_path: Path) -> None:
    """02§6 前提 2 末句：产生预测的那次推理不许挂载任何监督标签。"""
    def mutate(log: dict) -> None:
        log["mounts"].append({
            "panel": world["anchor"].panel_id, "dataset": world["anchor"].dataset,
            "view_sha256": "x", "reads": f"labels:{TASK}",
            "cutoff": world["anchor"].anchor_period - 1, "split": "test",
        })

    dst = _forge(world, world["pred"], tmp_path / "leaky", mutate)
    rep = _check(world, _run_dir(world, dst))
    assert rep.status == "failed"
    assert "label_in_inference" in {f.kind for f in rep.failures}


def test_late_mount_refuses_even_with_valid_signature(world: dict, tmp_path: Path) -> None:
    """挂载的截止期越过评测锚点：签名有效也拒判（01§9）。"""
    def mutate(log: dict) -> None:
        log["mounts"][0]["cutoff"] = world["anchor"].anchor_period + 3

    dst = _forge(world, world["pred"], tmp_path / "late", mutate)
    rep = _check(world, _run_dir(world, dst))
    assert rep.status == "failed"
    assert "out_of_bounds" in {f.kind for f in rep.failures}


def test_late_inherited_mount_refuses(world: dict, tmp_path: Path) -> None:
    """继承链上的训练挂载越界同样拒判：不能靠 --model 把未来数据洗白。"""
    def mutate(log: dict) -> None:
        log["inherited"][0]["mounts"][0]["cutoff"] = world["anchor"].anchor_period + 1

    dst = _forge(world, world["pred"], tmp_path / "late_parent", mutate)
    rep = _check(world, _run_dir(world, dst))
    assert rep.status == "failed"
    assert any(f.kind == "out_of_bounds" and "继承自" in f.detail for f in rep.failures)


def test_eval_users_mount_is_not_checked_as_data(world: dict) -> None:
    """应评清单不是特征也不是标签，不参与截止期检查（02§3）。"""
    rep = _check(world, _run_dir(world, world["pred"]))
    assert rep.status == "verified"
    assert any(m["reads"].startswith("eval_users:") for m in world["predict_log"]["mounts"])


# ------------------------------------------------------------------ 反例：自报对照


def test_self_report_mismatch_refuses(world: dict) -> None:
    """启动器记下的自报对照有未申报项 → 与越界同样处理（03§1 最后一句）。

    这一项的数据来源是启动器在训练结束时签名记下的 `self_report`，评测器只认那份结果，
    不自己再去读 `train_report.json`（00§2#3）。所以这里直接验这一步的判定。
    """
    from evaluator.access import _self_report_failures

    log = {
        "role": "train",
        "run_id": "r1",
        "self_report": {
            "checked": True,
            "undeclared": [["synth/A00", "labels:churn", 15]],
            "not_mounted": [["synth/B00", "features", 3]],
        },
    }
    fails = _self_report_failures(log, world["reg"], "candidate")
    assert [f.kind for f in fails] == ["self_report_mismatch", "self_report_mismatch"]
    assert "没申报" in fails[0].detail and "没挂载" in fails[1].detail


def test_self_report_of_inherited_train_run_is_checked(world: dict) -> None:
    """推理记录自己没有自报，要顺着继承链去看训练那次的（02§6 前提 2：继承的训练记录按原用途核对）。"""
    from evaluator.access import _self_report_failures

    log = json.loads((world["pred"] / ACCESS_LOG).read_text(encoding="utf-8"))
    assert log["inherited"], "推理记录里应当带着训练那次的继承链"
    assert _self_report_failures(log, world["reg"], "candidate") == []
    # 登记目录副本被换成一份"有未申报项"的记录时，这一项要报出来
    empty = world["root"] / "noreg"
    (empty / RUNS_DIR).mkdir(parents=True, exist_ok=True)
    assert _self_report_failures(log, empty, "candidate") == [], "副本缺失由签名那一关负责，不在这里重复报"


def test_unchecked_self_report_counts_as_missing_usage(world: dict) -> None:
    from evaluator.access import _self_report_failures

    fails = _self_report_failures(
        {"role": "train", "run_id": "r1", "self_report": {"checked": False}}, world["reg"], "reference"
    )
    assert [f.kind for f in fails] == ["missing_usage"]
    assert fails[0].side == "reference"


# ------------------------------------------------------------------ 缺记录 / 缺密钥的两档


def test_missing_log_is_refused_when_strict(world: dict, tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "result_0.csv").write_text("USER_ID,churn\n", encoding="utf-8")
    rep = _check(world, _run_dir(world, plain), strict=True)
    assert rep.status == "failed" and rep.failures[0].kind == "no_access_log"


def test_missing_log_is_only_noted_in_development(world: dict, tmp_path: Path) -> None:
    plain = tmp_path / "plain2"
    plain.mkdir()
    rep = _check(world, _run_dir(world, plain), strict=False)
    assert rep.status == "absent" and rep.failures == () and rep.notes
    assert rep.verified is False, "开发档也不能登记（02§6 前提 2）"


@pytest.mark.parametrize("strict,expect", [(True, "failed"), (False, "absent")])
def test_no_key_follows_the_same_two_tiers(world: dict, strict: bool, expect: str) -> None:
    rep = check_access_logs(
        _run_dir(world, world["pred"]), world["anchor"], side="candidate", view="internal",
        key_path=None, registry=None, strict=strict,
    )
    assert rep.status == expect
    assert rep.verified is False


def test_no_run_dirs_is_absent(world: dict) -> None:
    rep = _check(world, _run_dir(world))
    assert rep.status == "absent" and rep.verified is False


# ------------------------------------------------------------------ 反例：角色、退出码、任务、锚点、种子去重、正式完整性与跨域


def test_train_dir_cannot_pass_as_prediction_dir(world: dict) -> None:
    """02§1：判定只认经启动器运行 predict 的产物，直接传入 train 目录必须拒绝。"""
    rep = _check(world, _run_dir(world, world["model"], seeds=(11,)))
    assert rep.status == "failed"
    assert any(f.kind == "bad_access_log" and "predict" in f.detail for f in rep.failures)


def test_nonzero_exit_code_predict_is_refused(world: dict, tmp_path: Path) -> None:
    """03§5.1#2：失败的 predict 运行即使签名有效也不得通过核对。"""
    dst = _forge(world, world["pred"], tmp_path / "failed_pred", lambda log: log.__setitem__("exit_code", 1))
    rep = _check(world, _run_dir(world, dst))
    assert rep.status == "failed"
    assert any(f.kind == "bad_access_log" and "exit_code=1" in f.detail for f in rep.failures)


def test_wrong_task_is_refused(world: dict) -> None:
    """02§1：推理记录的任务名与评测任务不一致时拒绝。"""
    rep = check_access_logs(
        _run_dir(world, world["pred"]),
        world["anchor"],
        side="candidate",
        view="internal",
        key_path=world["key_path"],
        registry=world["reg"],
        strict=True,
        task="other_task",
    )
    assert rep.status == "failed"
    assert any(f.kind == "bad_access_log" and "other_task" in f.detail for f in rep.failures)


def test_wrong_anchor_panel_is_refused_even_when_earlier(world: dict, tmp_path: Path) -> None:
    """02§1、03§1.1：更早锚点上的合法推理结果不能冒充目标评测锚点的预测。"""
    later_cfg = SynthConfig(
        n_users=600, n_periods=6, n_numeric=3, tasks=(TASK,), anchor="A09", feature_start=10, seed=0
    )
    later_anchor = make_panel(later_cfg).meta()
    rep = check_access_logs(
        _run_dir(world, world["pred"]),
        later_anchor,
        side="candidate",
        view="oot",
        key_path=world["key_path"],
        registry=world["reg"],
        strict=True,
        task=TASK,
    )
    assert rep.status == "failed"
    assert any(f.kind == "bad_access_log" and later_anchor.panel_id in f.detail for f in rep.failures)


def test_mismatched_seed_directory_is_refused(world: dict) -> None:
    """02§6.1、07§2.2：目录标注的种子与父训练记录种子不一致时拒绝。"""
    rep = _check(world, _run_dir(world, world["pred"], seeds=(99,)))
    assert rep.status == "failed"
    assert any(f.kind == "bad_access_log" and "种子" in f.detail for f in rep.failures)


def test_duplicated_predict_or_parent_model_across_seeds_is_refused(world: dict, tmp_path: Path) -> None:
    """02§6.1：同一份推理目录复制多份，或同一单种子模型多次推理，都不能冒充多种子。"""
    # 1. 复制同一推理产物
    rep_same = _check(world, _run_dir(world, world["pred"], world["pred"], seeds=(11, 11)))
    assert rep_same.status == "failed"
    assert any("同一份推理运行" in f.detail for f in rep_same.failures)

    # 2. 对同一个训练模型再跑一次独立推理（不同 predict run_id，相同 parent_run_id）
    pred2 = tmp_path / "pred2"
    launch(LaunchRequest(
        role="predict", out=pred2, key=world["key_path"], registry=world["reg"], task=TASK,
        panels=[world["root"] / "inf_view"], model=world["model"], extra_args=["--quiet"],
    ))
    rep_parent = _check(world, _run_dir(world, world["pred"], pred2, seeds=(11, 11)))
    assert rep_parent.status == "failed"
    assert any("同一个父训练模型" in f.detail for f in rep_parent.failures)


def test_formal_mode_refuses_development_integrity_artifacts(world: dict) -> None:
    """00§5.1、contracts/README.md：正式判定必须拒绝开发态产物与缺失/不匹配的 env_id。"""
    rep = check_access_logs(
        _run_dir(world, world["pred"]),
        world["anchor"],
        side="candidate",
        view="internal",
        key_path=world["key_path"],
        registry=world["reg"],
        strict=True,
        require_verified_integrity=True,
        expected_env_id="a" * 64,
    )
    assert rep.status == "failed"
    assert any("开发态产物" in f.detail for f in rep.failures)
    assert any("env_id" in f.detail for f in rep.failures)


def test_cross_domain_cutoff_ignores_self_report_and_uses_protected_source_cutoffs(
    world: dict, tmp_path: Path
) -> None:
    """00§2#3、01§9：跨域源域截止期不得采信自报 train_report.json，只认受保护 source_cutoffs。"""
    from launcher.core import record_digest

    # 源域挂载先登记到父训练记录，再让预测继承。仅改预测摘要属于另一个违规反例。
    def add_source(log: dict) -> None:
        log["mounts"].append({
            "panel": "other_ds/S01",
            "dataset": "other_ds",
            "view_sha256": "x",
            "reads": "features",
            "cutoff": 12,
        })

    parent_dir = _forge(world, world["model"], tmp_path / "parent", add_source)
    parent = json.loads((parent_dir / ACCESS_LOG).read_text())

    def inherit(log: dict) -> None:
        log["parents"] = [{"run_id": parent["run_id"], "record_sha256": record_digest(parent),
                           "artifacts": parent["artifacts"]}]
        log["inherited"] = [{"run_id": parent["run_id"], "mounts": parent["mounts"]}]

    dst = _forge(world, world["pred"], tmp_path / "xdom", inherit)
    # 故意在自报里塞一个极大的 source_dev_anchor_end，必须被忽略并判为 incomparable_cutoff
    inflated_self_report = [{
        "panel": "other_ds/S01",
        "use": "pretrain",
        "reads": "features",
        "cutoff": 12,
        "dataset": "other_ds",
        "source_dev_anchor_end": 99999,
    }]
    rep_untrusted = check_access_logs(
        _run_dir(world, dst, usage=inflated_self_report),
        world["anchor"],
        side="candidate",
        view="internal",
        key_path=world["key_path"],
        registry=world["reg"],
        strict=True,
    )
    assert rep_untrusted.status == "failed"
    assert "incomparable_cutoff" in {f.kind for f in rep_untrusted.failures}

    # 从受保护参数显式传入源域上限：<= 15 通过，10 则越界拒绝
    rep_ok = check_access_logs(
        _run_dir(world, dst),
        world["anchor"],
        side="candidate",
        view="internal",
        key_path=world["key_path"],
        registry=world["reg"],
        strict=True,
        source_cutoffs={"other_ds": 15},
    )
    assert rep_ok.status == "verified"

    rep_oob = check_access_logs(
        _run_dir(world, dst),
        world["anchor"],
        side="candidate",
        view="internal",
        key_path=world["key_path"],
        registry=world["reg"],
        strict=True,
        source_cutoffs={"other_ds": 10},
    )
    assert rep_oob.status == "failed"
    assert "out_of_bounds" in {f.kind for f in rep_oob.failures}


def test_missing_log_in_one_seed_does_not_hide_tampered_log_in_another(world: dict, tmp_path: Path) -> None:
    """开发档下另一个种子缺 access_log.json 时，仍须核对已存在的记录，不得放过篡改。"""
    tampered = tmp_path / "tampered"
    shutil.copytree(world["pred"], tampered)
    _unlock(tampered)
    (tampered / "result_0.csv").write_text("USER_ID,churn\nu0,0.500000\n", encoding="utf-8")
    plain = tmp_path / "plain"
    plain.mkdir()
    rep = _check(world, _run_dir(world, tampered, plain, seeds=(11, 22)), strict=False)
    assert rep.status == "failed"
    assert any(f.kind == "bad_access_log" for f in rep.failures)


@pytest.mark.parametrize("kind", ["omitted", "early", "other_view", "duplicate", "missing_parent_artifacts"])
def test_parent_chain_and_inference_view_must_match_even_when_signed(world, tmp_path, kind):
    def mutate(log):
        if kind == "omitted":
            log["inherited"] = []
        elif kind == "early":
            for m in log["mounts"]:
                m["cutoff"] -= 1
        elif kind == "other_view":
            log["mounts"][1]["view_sha256"] = "a" * 64
        elif kind == "duplicate":
            log["mounts"].append(log["mounts"][-1])
        else:
            del log["parents"][0]["artifacts"]
    dst = _forge(world, world["pred"], tmp_path / "inconsistent", mutate)
    rep = _check(world, _run_dir(world, dst))
    assert rep.status == "failed" and any(f.kind == "bad_access_log" for f in rep.failures)


def test_seed_list_must_cover_every_output(world):
    rep = _check(world, _run_dir(world, world["pred"], seeds=()))
    assert rep.status == "failed" and "整数种子" in rep.failures[0].detail
