"""`train` / `predict` 两个入口（M3）。

这个文件查的是契约里对这两个入口的硬要求，一条一个反例：

- 03 §1 的读写范围：没传进来的面板读不到，产物只写 `--out`；
- 03 §1 的 `train_report.json` 必填项；
- 03 §1 的 `predict` 覆盖要求：缺一个就报错退出，**不写出部分结果**；
- 03 §3 的可复现：同种子两次在 1e-4 以内，不同种子的读取顺序指纹不一样；
- 审视（二）：recipe 里不接受 `patience`；
- `PARAM_GROUPS`：`--init` 按组继承，`norm` 永远重拟合。

要 torch 和 pyarrow，缺了整个文件跳过（和 `tests/test_parquet.py` 的做法一致）。
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="M3 的模型层要 torch（03 §2 白名单内）")
pytest.importorskip("pyarrow", reason="写合成面板要 pyarrow（03 §2 白名单内）")
pytest.importorskip("safetensors", reason="03 §1 禁止 pickle，权重用 safetensors")

import predict as predict_entry  # noqa: E402
import train as train_entry  # noqa: E402
from model.config import (  # noqa: E402
    CONFIG_FILE,
    PREDICT_REPORT_FILE,
    RESULT_FILE,
    TRAIN_REPORT_FILE,
    WEIGHTS_FILE,
    ConfigError,
    load_recipe,
    recipe_sha256,
)
from model.loop import TrainError, meta_fingerprint  # noqa: E402
from model.net import ModelError, PanelNet, load_init  # noqa: E402
from panel_io.meta import EVAL_USERS_DIR, META_FILE, PanelMeta  # noqa: E402
from panel_io.synth import SynthConfig, make_panel  # noqa: E402
from panel_io.validate import validate_panel  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SMOKE_RECIPE = REPO / "recipes" / "smoke.json"


def _write_panel(root: Path, *, seed: int = 0, n_users: int = 1200, signal: float = 0.85) -> Path:
    # 1200 个用户：M4 的网有几千个参数，160 个用户上它会把训练集背下来，而几十个验证用户
    # 上的 AUC 抖动有 ±0.15，于是「学到了埋进去的信号」那一条会随机失败（见 tools/selftest.py
    # 的 DEFAULT_RECIPE 注释）。规模仍然远低于 01 §2 对真实面板的下限，那是另一回事。
    cfg = SynthConfig(
        n_users=n_users,
        n_periods=6,
        n_numeric=3,
        tasks=("churn",),
        positive_rate=0.3,
        label_signal=signal,
        seed=seed,
    )
    panel = make_panel(cfg)
    anchor_dir = root / "panel" / cfg.anchor
    panel.write(anchor_dir)
    assert validate_panel(anchor_dir) == [], "合成面板本身必须合法，否则后面测的是别的东西"
    return anchor_dir


@pytest.fixture(scope="module")
def panel_dir(tmp_path_factory) -> Path:
    return _write_panel(tmp_path_factory.mktemp("panel_root"))


@pytest.fixture(scope="module")
def trained(tmp_path_factory, panel_dir) -> Path:
    out = tmp_path_factory.mktemp("trained")
    assert (
        train_entry.main(
            [
                "--panel",
                str(panel_dir),
                "--task",
                "churn",
                "--out",
                str(out),
                "--seed",
                "11",
                "--recipe",
                str(SMOKE_RECIPE),
                "--quiet",
            ]
        )
        == 0
    )
    return out


# --------------------------------------------------------------- train 的产物


def test_train_writes_the_three_artifacts(trained):
    """03 §1：权重（safetensors）、config.json、train_report.json。"""
    assert (trained / WEIGHTS_FILE).is_file()
    assert (trained / CONFIG_FILE).is_file()
    assert (trained / TRAIN_REPORT_FILE).is_file()
    assert not list(trained.glob("*.pt")), "03 §1：不得用 pickle 保存代码对象"
    assert not list(trained.glob("*.pkl"))


def test_train_report_has_every_required_field(trained):
    """03 §1：每个 epoch 的指标、总耗时、单卡显存峰值、参数量、recipe 哈希、data_usage。"""
    report = json.loads((trained / TRAIN_REPORT_FILE).read_text(encoding="utf-8"))
    assert report["recipe_sha256"] == recipe_sha256(json.loads(SMOKE_RECIPE.read_text("utf-8")))
    assert report["model"]["n_params"] > 0
    assert report["timing"]["total_seconds"] > 0
    assert "peak_bytes" in report["memory"], "显存峰值这一项要在，哪怕 CPU 上是 null"
    epochs = json.loads(SMOKE_RECIPE.read_text("utf-8"))["train"]["epochs"]
    assert len(report["epochs"]) == epochs
    for row in report["epochs"]:
        assert row["train_loss"] is not None
        assert row["train_loss"] == row["train_main_bce"]
        assert row["val_auc"] is not None
    assert report["data_usage"], "03 §1：data_usage 不能是空的；02 §6 里缺项等同越界"
    # 03 §3：读取顺序由种子决定并写入报告
    assert report["order_fingerprint"]["train"] != report["order_fingerprint"]["val"]


def test_train_report_records_no_early_stopping(trained):
    """审视（二）：固定训满 epochs 取最后权重，data_usage 里不该有 early_stop。"""
    report = json.loads((trained / TRAIN_REPORT_FILE).read_text(encoding="utf-8"))
    assert report["early_stopping"]["enabled"] is False
    assert all(u.get("use") != "early_stop" for u in report["data_usage"])


def test_training_distinguishes_interface_from_input_format(trained, panel_dir):
    """00§5：旧面板不得因为重新训练就被标成新版数据。"""
    meta = PanelMeta.load(panel_dir)
    for name in (TRAIN_REPORT_FILE, CONFIG_FILE):
        result = json.loads((trained / name).read_bytes())
        assert result["panel_contract_versions"] == {meta.panel_id: meta.contract_version}
        assert result["contract_target"] == "1.4"


def test_data_usage_cutoffs_follow_the_contract(trained, panel_dir):
    """01 §9：读特征取 feature_end，读标签取该任务的 available_at。"""
    report = json.loads((trained / TRAIN_REPORT_FILE).read_text(encoding="utf-8"))
    meta = PanelMeta.load(panel_dir)
    by_use = {u["use"]: u for u in report["data_usage"] if "panel" in u}
    assert by_use["norm_stats"]["cutoff"] == meta.feature_end
    assert by_use["finetune"]["cutoff"] == meta.tasks["churn"].available_at
    assert by_use["finetune"]["split"] == "train", "01 §8 规则 2：只读 train"
    assert set(by_use) == {"norm_stats", "finetune"}


def test_train_report_data_usage_matches_the_actual_reads(trained):
    """M3 的第二条验收，在真正跑完一次 train 的报告上查一遍。"""
    report = json.loads((trained / TRAIN_REPORT_FILE).read_text(encoding="utf-8"))
    logged = {(u["panel"], u["use"], u["reads"], u.get("split")) for u in report["data_usage"]}
    actual = {(r["panel"], r["use"], r["reads"], r.get("split")) for r in report["ledger"]["reads"]}
    assert logged == actual


def test_train_learns_the_planted_signal(trained):
    """面板带信号时验证 AUC 要明显高于 0.5：否则特征没接到预测头上。"""
    report = json.loads((trained / TRAIN_REPORT_FILE).read_text(encoding="utf-8"))
    assert report["metrics"]["val_auc"] > 0.6


def test_train_is_reproducible_with_the_same_seed(tmp_path, panel_dir):
    """03 §3：同一硬件、同一种子、同一面板，两次 train 的验证指标差异在 1e-4 以内。"""
    reports = []
    for name in ("a", "b"):
        out = tmp_path / name
        assert (
            train_entry.main(
                [
                    "--panel",
                    str(panel_dir),
                    "--task",
                    "churn",
                    "--out",
                    str(out),
                    "--seed",
                    "5",
                    "--recipe",
                    str(SMOKE_RECIPE),
                    "--quiet",
                ]
            )
            == 0
        )
        reports.append(json.loads((out / TRAIN_REPORT_FILE).read_text(encoding="utf-8")))
    for key in ("val_auc", "val_ap", "val_loss"):
        assert abs(reports[0]["metrics"][key] - reports[1]["metrics"][key]) <= 1e-4
    assert reports[0]["order_fingerprint"] == reports[1]["order_fingerprint"]


def test_a_different_seed_changes_the_read_order(tmp_path, panel_dir):
    outs = []
    for seed in (1, 2):
        out = tmp_path / f"seed{seed}"
        train_entry.main(
            [
                "--panel",
                str(panel_dir),
                "--task",
                "churn",
                "--out",
                str(out),
                "--seed",
                str(seed),
                "--recipe",
                str(SMOKE_RECIPE),
                "--quiet",
            ]
        )
        outs.append(json.loads((out / TRAIN_REPORT_FILE).read_text(encoding="utf-8")))
    assert outs[0]["order_fingerprint"]["train"] != outs[1]["order_fingerprint"]["train"]


# ------------------------------------------------------- train 的几条反例


def test_train_rejects_a_task_the_panel_does_not_have(tmp_path, panel_dir):
    with pytest.raises(TrainError, match="没有任务"):
        train_entry.main(
            [
                "--panel",
                str(panel_dir),
                "--task",
                "没有这个任务",
                "--out",
                str(tmp_path / "out"),
                "--seed",
                "0",
                "--quiet",
            ]
        )


def test_train_rejects_multiple_devices(tmp_path, panel_dir):
    """M3 只跑单卡。多卡随 M4 一起做，不假装支持。"""
    with pytest.raises(TrainError, match="--devices"):
        train_entry.main(
            [
                "--panel",
                str(panel_dir),
                "--task",
                "churn",
                "--out",
                str(tmp_path / "out"),
                "--seed",
                "0",
                "--devices",
                "4",
                "--quiet",
            ]
        )


def test_train_rejects_an_invalid_panel(tmp_path):
    """03 §5：遇到不符合 01 的输入直接报错，并说明是哪一条。"""
    panel = make_panel(SynthConfig(n_users=40, n_periods=6, tasks=("churn",), seed=1))
    # 把一个数值列改成非有限数（01 §6）
    panel.features.loc[0, "c_000"] = float("inf")
    anchor = tmp_path / "broken" / "A00"
    panel.write(anchor)
    with pytest.raises(TrainError) as exc:
        train_entry.main(
            [
                "--panel",
                str(anchor),
                "--task",
                "churn",
                "--out",
                str(tmp_path / "out"),
                "--seed",
                "0",
                "--quiet",
            ]
        )
    assert "违规" in str(exc.value)
    assert "01 §" in str(exc.value), "错误文本要带上契约节号"


def test_train_writes_nothing_outside_out(tmp_path, panel_dir):
    """03 §1：产物只写到 --out。"""
    out = tmp_path / "out"
    before = {p for p in panel_dir.rglob("*") if p.is_file()}
    stamps = {p: p.stat().st_mtime_ns for p in before}
    train_entry.main(
        [
            "--panel",
            str(panel_dir),
            "--task",
            "churn",
            "--out",
            str(out),
            "--seed",
            "0",
            "--recipe",
            str(SMOKE_RECIPE),
            "--quiet",
        ]
    )
    after = {p for p in panel_dir.rglob("*") if p.is_file()}
    assert after == before, "输入路径一律只读"
    assert all(p.stat().st_mtime_ns == stamps[p] for p in after)


# --------------------------------------------------------------- predict


def test_predict_covers_the_eval_user_list(tmp_path, trained, panel_dir):
    """03 §1：清单里每个用户都要有分数；02 §1：分数在 [0, 1]，保留 6 位小数。"""
    import pandas as pd

    out = tmp_path / "pred"
    assert (
        predict_entry.main(
            [
                "--model",
                str(trained),
                "--panel",
                str(panel_dir),
                "--task",
                "churn",
                "--out",
                str(out),
                "--quiet",
            ]
        )
        == 0
    )
    listed = pd.read_parquet(panel_dir / EVAL_USERS_DIR / "churn.parquet")["user_id"].astype(str)
    result = pd.read_csv(out / RESULT_FILE, dtype={"USER_ID": str})
    assert list(result.columns) == ["USER_ID", "churn"]
    assert set(result["USER_ID"]) == set(listed)
    assert len(result) == len(listed)
    assert result["churn"].between(0.0, 1.0).all()
    for text in (out / RESULT_FILE).read_text(encoding="utf-8").splitlines()[1:]:
        assert len(text.split(",")[1].split(".")[1]) == 6, "02 §1：分数保留 6 位小数"


def test_predict_report_has_the_required_fields(tmp_path, trained, panel_dir):
    """03 §1：耗时、用户数、每秒用户数、模型 data_usage 中最晚的截止期。"""
    out = tmp_path / "pred"
    predict_entry.main(
        [
            "--model",
            str(trained),
            "--panel",
            str(panel_dir),
            "--task",
            "churn",
            "--out",
            str(out),
            "--quiet",
        ]
    )
    report = json.loads((out / PREDICT_REPORT_FILE).read_text(encoding="utf-8"))
    assert report["n_users"] > 0
    assert report["seconds"] > 0
    assert report["users_per_second"] > 0
    meta = PanelMeta.load(panel_dir)
    assert report["model_latest_cutoff"] == meta.tasks["churn"].available_at
    assert report["panel_contract_version"] == meta.contract_version


def test_predict_errors_and_writes_nothing_when_a_user_is_missing(tmp_path, trained, panel_dir):
    """03 §1：缺任何一个就报错退出，不写出部分结果。写了半份比不写更害人。"""
    import pandas as pd

    from panel_io.tables import canonical_user_digest

    broken = tmp_path / "panel_missing"
    broken.mkdir(parents=True)
    for item in panel_dir.rglob("*"):
        target = broken / item.relative_to(panel_dir)
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.write_bytes(item.read_bytes())
    listed = broken / EVAL_USERS_DIR / "churn.parquet"
    frame = pd.read_parquet(listed)
    frame = pd.concat(
        [frame, pd.DataFrame({"user_id": pd.Series(["u999999"], dtype=object)})], ignore_index=True
    )
    frame.to_parquet(listed, index=False)
    meta_json = json.loads((broken / META_FILE).read_text(encoding="utf-8"))
    for task in meta_json["tasks"]:
        if task["name"] == "churn":
            task["eval_users"]["n"] = int(len(frame))
            task["eval_users"]["sha256"] = canonical_user_digest(frame["user_id"])
    (broken / META_FILE).write_text(json.dumps(meta_json, ensure_ascii=False), encoding="utf-8")

    out = tmp_path / "pred_missing"
    with pytest.raises(predict_entry.PredictError, match="没有分数"):
        predict_entry.main(
            [
                "--model",
                str(trained),
                "--panel",
                str(broken),
                "--task",
                "churn",
                "--out",
                str(out),
                "--quiet",
            ]
        )
    assert not (out / RESULT_FILE).exists(), "不写出部分结果"


def test_predict_checks_the_eval_user_digest(tmp_path, trained, panel_dir):
    """02 §2.2：清单的 sha256 与 meta 不一致就报错。清单一换，结论就不再回答同一个问题。"""
    import pandas as pd

    broken = tmp_path / "panel_digest"
    broken.mkdir(parents=True)
    for item in panel_dir.rglob("*"):
        target = broken / item.relative_to(panel_dir)
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.write_bytes(item.read_bytes())
    listed = broken / EVAL_USERS_DIR / "churn.parquet"
    frame = pd.read_parquet(listed).iloc[:-1]
    frame.to_parquet(listed, index=False)  # 人少了一个，但 meta 里的 sha256 没改
    from evaluator.predictions import PredictionError

    with pytest.raises(PredictionError, match="sha256"):
        predict_entry.main(
            [
                "--model",
                str(trained),
                "--panel",
                str(broken),
                "--task",
                "churn",
                "--out",
                str(tmp_path / "pred_digest"),
                "--quiet",
            ]
        )


def test_predict_refuses_a_panel_with_different_columns(tmp_path, trained):
    """列定义不一样的面板上，形状对得上也不该用：列的含义变了。"""
    other = _write_panel(tmp_path / "other", seed=4, n_users=60)
    meta_json = json.loads((other / META_FILE).read_text(encoding="utf-8"))
    meta_json["columns"][0]["group"] = "换了一个语义组"
    (other / META_FILE).write_text(json.dumps(meta_json, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(predict_entry.PredictError, match="列定义"):
        predict_entry.main(
            [
                "--model",
                str(trained),
                "--panel",
                str(other),
                "--task",
                "churn",
                "--out",
                str(tmp_path / "pred_other"),
                "--quiet",
            ]
        )


def test_predict_needs_the_train_report_for_the_cutoff(tmp_path, trained, panel_dir):
    """03 §1：predict_report 要记模型 data_usage 里最晚的截止期，拿不到就记不了。"""
    stripped = tmp_path / "model_without_report"
    stripped.mkdir()
    for name in (WEIGHTS_FILE, CONFIG_FILE):
        (stripped / name).write_bytes((trained / name).read_bytes())
    with pytest.raises(predict_entry.PredictError, match="train_report.json"):
        predict_entry.main(
            [
                "--model",
                str(stripped),
                "--panel",
                str(panel_dir),
                "--task",
                "churn",
                "--out",
                str(tmp_path / "pred"),
                "--quiet",
            ]
        )


# ----------------------------------------------------------------- recipe


def test_recipe_rejects_patience():
    """审视（二）：早停去掉了。想做早停消融，走 ablation 字段登记。"""
    payload = {"name": "带早停的", "train": {"patience": 2}}
    path = Path(__import__("tempfile").mkdtemp()) / "r.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="patience"):
        load_recipe(path)


def test_recipe_sha256_ignores_formatting(tmp_path):
    """身份证取规范化字节：换缩进、换键序，哈希不变。"""
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text('{"name":"x","train":{"epochs":3,"lr":0.01}}', encoding="utf-8")
    b.write_text('{\n  "train": {\n    "lr": 0.01,\n    "epochs": 3\n  },\n  "name": "x"\n}', encoding="utf-8")
    assert load_recipe(a).sha256 == load_recipe(b).sha256


def test_recipe_rejects_yaml(tmp_path):
    """03 §2 的依赖白名单里没有 yaml。"""
    path = tmp_path / "r.yaml"
    path.write_text("epochs: 3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="JSON"):
        load_recipe(path)


def test_recipe_rejects_unknown_fields(tmp_path):
    path = tmp_path / "r.json"
    path.write_text('{"name":"x","trian":{"epochs":3}}', encoding="utf-8")
    with pytest.raises(ConfigError, match="不认识的顶层字段"):
        load_recipe(path)


def test_recipe_refuses_to_inherit_norm(tmp_path):
    """按位置的归一化统计量永远重拟合：继承过来等于把旧面板的分布和它的截止期带进来。"""
    path = tmp_path / "r.json"
    path.write_text('{"name":"x","train":{"init_groups":["body","norm"]}}', encoding="utf-8")
    with pytest.raises(ConfigError, match="norm"):
        load_recipe(path)


# ------------------------------------------------------- --init 按组继承


def _net(panel_dir: Path, *, d_model: int | None = None) -> PanelNet:
    """按自检配方建一个和 `trained` 同构的网。

    M4 起结构跟着 recipe 走（层数、d_col、分段数），所以这里不能再用 `ModelConfig()` 的
    缺省值：那会建出一个层数不同的网，`load_init` 报的就不是「该不该继承」，而是「结构
    压根不一样」。`d_model` 传了就覆盖，用来故意造一次形状对不上。
    """
    from model.columns import ColumnPlan

    meta = PanelMeta.load(panel_dir)
    recipe = load_recipe(SMOKE_RECIPE, tasks=("churn",))
    cfg = recipe.model if d_model is None else replace(recipe.model, d_model=d_model)
    return PanelNet(cfg, meta_fingerprint(meta), plan=ColumnPlan.from_meta(meta))


def test_load_init_inherits_only_the_named_groups(trained, panel_dir):
    """A1 / A2 两个消融就是 recipe 里的一个字段，不用改代码。"""
    from safetensors.torch import load_file

    model = _net(panel_dir)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    incoming = load_file(str(trained / WEIGHTS_FILE))
    from model.config import PARAM_GROUPS

    body_prefixes = PARAM_GROUPS["body"]  # ('body.', 'readout.')：读出层也是共享的那一组
    usage = load_init(model, trained, ["body"])
    assert usage.groups == ("body",)
    assert [n for n in usage.loaded if n.startswith(body_prefixes)] == list(usage.loaded)
    assert usage.loaded, "body 组里应该有参数被装进来"
    after = model.state_dict()
    for name in after:
        if name.startswith(body_prefixes):
            assert torch.equal(after[name], incoming[name]), f"{name} 应该等于继承来的那一份"
            assert not torch.equal(after[name], before[name]), f"{name} 居然和随机初始化一样"
        elif name.startswith(("head.", "mix.", "skip.")):
            assert torch.equal(after[name], before[name]), f"{name} 不在 body 组里，不该被继承"


def test_load_init_never_inherits_norm(trained, panel_dir):
    model = _net(panel_dir)
    with pytest.raises(ModelError, match="永远重拟合"):
        load_init(model, trained, ["norm"])


def test_load_init_reports_shape_mismatch_instead_of_skipping(trained, panel_dir):
    """换了宽度的模型上继承，要报出来：『以为继承了其实没继承』是最难查的一类错。"""
    model = _net(panel_dir, d_model=32)  # 自检配方那份是 16
    usage = load_init(model, trained, ["body"])
    assert usage.shape_mismatch, "形状对不上的参数要进 shape_mismatch，不能悄悄跳过"
    assert any("body." in line for line in usage.shape_mismatch)


def test_load_init_needs_weights(tmp_path, panel_dir):
    empty = tmp_path / "空的"
    empty.mkdir()
    with pytest.raises(ModelError, match=WEIGHTS_FILE):
        load_init(_net(panel_dir), empty, ["body"])


# ------------------------------------------------------------------ selftest


def test_selftest_passes_end_to_end(tmp_path):
    """M3 的第一条验收：合成数据上 selftest 跑通。"""
    from tools.selftest import run_selftest

    results = run_selftest(tmp_path)
    failed = [f"{r.name}: {r.detail}" for r in results if not r.ok]
    assert not failed, "selftest 没全过：" + "；".join(failed)
    assert len(results) == 8


def test_fit_statistics_only_on_supervised_training_users(trained):
    reads = json.loads((trained / TRAIN_REPORT_FILE).read_text())["ledger"]["reads"]
    norm, = [r for r in reads if r["use"] == "norm_stats"]
    train, val = [r for r in reads if r["use"] == "finetune"]
    assert norm["n_users"] == train["n_users"] < train["n_users"] + val["n_users"]


def test_model_task_must_match(trained, tmp_path, panel_dir):
    import shutil
    model = tmp_path / "model"
    shutil.copytree(trained, model)
    config = model / CONFIG_FILE
    config.write_text(json.dumps(dict(json.loads(config.read_text()), task="other")))
    with pytest.raises(predict_entry.PredictError, match="单头"):
        predict_entry.main(["--panel", str(panel_dir), "--task", "churn", "--model", str(model),
                            "--out", str(tmp_path / "out")])


def test_holdout_features_cannot_change_statistics(tmp_path):
    """固定拟合样本，任意放大验证与测试特征也不能改变均值或分段点。"""
    from safetensors.torch import load_file
    from panel_io.hashing import keep_fraction
    from panel_io.views import export_view

    panel = make_panel(SynthConfig(n_users=300, n_periods=6, n_numeric=3, tasks=("churn",), seed=11))
    holdout = {r.user_id for r in panel.labels.itertuples()
               if r.split == "test" or keep_fraction(r.user_id, 0.25, "val_split")}
    assert holdout
    recipe = json.loads(SMOKE_RECIPE.read_text())
    recipe["train"]["epochs"] = 1
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe))
    def fit(name):
        full = tmp_path / name
        panel.write(full)
        view = tmp_path / (name + "_view")
        export_view(full, view, training=True)
        out = tmp_path / (name + "_out")
        train_entry.main(["--panel",str(view),"--out",str(out),"--seed","11","--task","churn",
                          "--recipe",str(path),"--quiet"])
        return load_file(str(out / WEIGHTS_FILE))
    before=fit("base")
    features=panel.features
    mask=features.user_id.isin(holdout) & (features.present==1)
    assert mask.any()
    features.loc[mask,"c_000"]+=1000
    after=fit("perturbed")
    for key in ("norm.mean","norm.std","norm.bins.edges"):
        assert torch.equal(before[key],after[key])


def test_require_npu_blocks_cpu_fallback(tmp_path, panel_dir, monkeypatch):
    """03 §3：指定昇腾时，硬件不可用不能悄悄换到 CPU。"""
    import torch

    monkeypatch.setattr(train_entry, "resolve_device", lambda _: torch.device("cpu"))
    with pytest.raises(TrainError, match="昇腾设备"):
        train_entry.main([
            "--panel", str(panel_dir), "--task", "churn", "--seed", "17",
            "--out", str(tmp_path / "out"), "--require-npu",
        ])
    assert not (tmp_path / "out/train_report.json").exists()
