"""M9 §10：合成训练视图上的六种 VQ 组合，监督投影与跨期读取记录的反例。"""

from dataclasses import replace
import json
import shutil

import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("torch")
pytest.importorskip("safetensors")

from test_taste import example, read, RECIPES
import predict
import train
from model.config import ConfigError, ModelConfig, load_model_config, parse_recipe
from model.errors import ModelError
from model.repertoire_layout import check_forecast, check_windows
from panel_io.meta import PanelMeta
from panel_io.repertoire import TASKS, TRAIN_ENDS
from panel_io.views import manifest, verify_view

ENDS = tuple(TRAIN_ENDS.values())


def config(n_tasks, moe, ends=ENDS):
    recipe = read(RECIPES / "joint_VQ.json")
    recipe["model"].update(repertoire_train_ends=list(ends), moe=moe, tasks=list(TASKS[:n_tasks]),
                           ordinal="mass" if n_tasks == 11 else "off")
    recipe["train"].update(epochs=1, batch_size=128, aux_weight=0.5 if n_tasks > 1 else 0.0)
    return recipe


def parse(payload):
    return parse_recipe(payload, path=None, tasks=("drop_50",)).model


def projection(src, path, tasks):
    """只用合成准备端已导出的训练分区。保留原特征，不复制未申请的标签。"""
    assert verify_view(src, "yambda_5b/" + src.name, "train")
    path.mkdir(parents=True)
    shutil.copytree(src / "features", path / "features")
    meta = read(src / "meta.json")
    meta["tasks"] = [t for t in meta["tasks"] if t["name"] in tasks]
    (path / "meta.json").write_text(json.dumps(meta))
    labels = pd.read_parquet(src / "labels.parquet", columns=["user_id", "split", *tasks])
    assert set(labels["split"]) == {"train"}
    labels.to_parquet(path / "labels.parquet", index=False)
    receipt = read(src / "receipt.json") | {"files": manifest(path)}
    (path / "receipt.json").write_text(json.dumps(receipt))
    return path


def test_six_arms_same_users(example, tmp_path):
    root = example / "views"
    expected = None
    for n in (1, 4, 11):
        tasks = TASKS[:n]
        views = [projection(root / "train" / a, tmp_path / f"n{n}" / a, tasks) for a in TRAIN_ENDS]
        panels = [x for path in views for x in ("--panel", str(path))]
        for moe in (False, True):
            arm = tmp_path / f"arm-{n}-{moe}"
            recipe, out, scores = arm.with_suffix(".json"), arm / "net", arm / "scores"
            recipe.write_text(json.dumps(config(n, moe)))
            train.main([*panels, "--recipe", str(recipe), "--task", TASKS[0], "--seed", "17",
                        "--out", str(out), "--quiet"])
            cfg = load_model_config(out)
            assert cfg.tasks == tasks and cfg.moe is moe and cfg.repertoire_train_ends == ENDS
            report = read(out / "train_report.json")
            assert ("validation_routing" in report) is moe
            if moe:
                assert len(report["validation_routing"]["mean"]) == 4
            assert all(a["auxiliary"] == list(tasks[1:]) for a in report["anchors"])
            assert len(report["data_usage"]) == len(views) * (1 + n)
            assert all(r.get("split", "train") == "train" for r in report["data_usage"])
            # 各臂只改变监督与路由，不借不同验证人群或不同输入替模型赚分。
            population = (report["training_population"], report["val_split"], report["order_fingerprint"],
                          report["model"]["meta_fingerprint"], report["adapter_fitted"])
            if expected is None:
                expected = population
            assert expected == population
            args = ["--model", str(out), "--panel", str(root / "inference/A02"), "--task", TASKS[0], "--quiet"]
            predict.main([*args, "--out", str(scores)])
            assert read(scores / "predict_report.json")["model_latest_cutoff"] == 19
            assert list(pd.read_csv(scores / "result_0.csv")) == ["USER_ID", TASKS[0]]
            # 保留最晚截止期不变，改早窗的一行。推理必须先拒绝，不输出伪装合规的分数。
            report["data_usage"][0]["cutoff"] -= 1
            (out / "train_report.json").write_text(json.dumps(report))
            with pytest.raises(predict.PredictError, match="01 §9"):
                predict.main([*args, "--out", str(arm / "bad")])
            assert not (arm / "bad").exists()


@pytest.mark.parametrize("ends", [[], None, [11, 13], [11, 13, 15.0], [True, 13, 15],
                                  [11, 13, 13], [11, 15, 13], [11, 13, 15, 17, 21], "11,13,15"])
def test_ends(ends):
    recipe = config(1, False)
    recipe["model"].update(repertoire_train_ends=ends)
    with pytest.raises(ConfigError, match="01 §2"):
        parse(recipe)


@pytest.mark.parametrize("change", [
    dict(ordinal="mass"), dict(ordinal="control"), dict(tasks=list(TASKS[:2])),
    dict(tasks=list(TASKS[:3]) + ["drop_days_50"]), dict(tasks=list(TASKS[:3]) + ["ratio_02"]),
    dict(tasks=list(TASKS)), dict(repertoire="off"), dict(activity="off"), dict(moe=0),
    dict(use_shortcut=True), dict(daily_encoder=True), dict(direct="off"),
])
def test_bad_combination(change):
    recipe = config(4, False)
    recipe["model"].update(change)
    with pytest.raises(ConfigError, match="01 §|03 §"):
        parse(recipe)


def test_original_and_five():
    recipe = read(RECIPES / "joint_VQ.json")
    assert "repertoire_train_ends" not in parse(recipe).to_json()
    for n, moe in [(1, True), (4, False), (11, False)]:
        arm = config(n, moe)
        del arm["model"]["repertoire_train_ends"]
        with pytest.raises(ConfigError, match="01 §"):
            parse(arm)
    assert parse(recipe).tasks == TASKS
    for n in (1, 4, 11):
        cfg = parse(config(n, False, (*ENDS, 17, 19)))
        assert cfg.repertoire_train_ends == (*ENDS, 17, 19)
        assert ModelConfig.from_json(cfg.to_json()) == cfg


def test_registered_only(example):
    root = example / "views"
    metas = [PanelMeta.load(root / "train" / a) for a in TRAIN_ENDS]
    target = PanelMeta.load(root / "inference/A02")
    check_windows(metas, tasks=TASKS, train_ends=ENDS)
    for tasks in (TASKS[:1], TASKS[:4]):
        with pytest.raises(ModelError, match="01 §8"):
            check_windows(metas, tasks=tasks, train_ends=ENDS)
    late = replace(metas[0], tasks=dict(metas[0].tasks, silent_1w=replace(
        metas[0].tasks["silent_1w"], available_at=15)))
    for invalid in [metas[1:], metas[::-1], [late, *metas[1:]],
                    [replace(metas[0], anchor="X"), *metas[1:]]]:
        with pytest.raises(ModelError, match="01 §8"):
            check_windows(invalid, tasks=TASKS, train_ends=ENDS)

    usage = []
    for meta in metas:
        info = dict(panel=meta.panel_id, dataset=meta.dataset)
        usage.extend([dict(info, use="norm_stats", reads="features", cutoff=meta.feature_end),
                      dict(info, use="finetune", reads="labels:drop_50", cutoff=meta.feature_end + 4, split="train")])
    check_forecast(target, TASKS[:1], ENDS, usage[::-1])
    with pytest.raises(ModelError, match="01 §8"):
        check_windows(metas, tasks=TASKS[:1])
    for bad in [usage[1:], usage + [usage[0]], [usage[1], *usage[1:]], [None, *usage[1:]]]:
        with pytest.raises(ModelError, match="01 §9"):
            check_forecast(target, TASKS[:1], ENDS, bad)
    for bad in [dict(dataset="other"), dict(panel="other/A01"), dict(use="pretrain"), dict(cutoff=15.0),
                dict(split="test"), dict(reads="labels:silent_1w"), dict(from_init="x"), dict(data_usage=[])]:
        with pytest.raises(ModelError, match="01 §9"):
            check_forecast(target, TASKS[:1], ENDS, [usage[0], usage[1] | bad, *usage[2:]])
    shifted = replace(target.tasks[TASKS[0]], label_end=24)
    for bad in [metas[-1], replace(target, anchor="unknown"), replace(target, tasks={TASKS[0]: shifted})]:
        with pytest.raises(ModelError, match="01 §"):
            check_forecast(bad, TASKS[:1], ENDS, usage)
    with pytest.raises(ModelError, match="01 §9"):
        check_forecast(target, TASKS[:1], (*ENDS, 17, 19), usage)
