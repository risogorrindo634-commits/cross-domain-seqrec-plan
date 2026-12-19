"""01 §6、§8、04 §2。历史四周的任务对齐只改变训练期辅助损失。"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from model.config import ConfigError, TrainConfig, load_recipe, parse_recipe
from model.errors import TrainError
from model.loop import eligible_history_loss
from test_model_m4 import build, make_batch, make_plan


TARGETS = ("eligible_change", "eligible_drop_50")


def recipe(target):
    return dict(model=dict(input_layer="projection", use_shortcut=False, n_bins=0,
                           n_layers=1, activity="qualified", window_encoder=True),
                train=dict(epochs=2, batch_size=32, forecast_weight=0.3, forecast_target=target))


def parse(spec):
    return parse_recipe(spec, path=None, tasks=("drop_50",))


def test_registered_recipes_isolate_history_objective():
    folder = Path(__file__).resolve().parents[1] / "recipes"
    names = ("base", "change", "eligible", "drop")
    variants = [load_recipe(folder / f"joint_window_{name}.json", tasks=("drop_50",)) for name in names]
    base, full, eligible, drop = variants
    assert len({r.sha256 for r in variants}) == 4
    assert all(r.model == base.model for r in variants)
    assert base.model.window_encoder and base.train.forecast_weight == 0
    assert full.train == replace(base.train, forecast_weight=0.3)
    assert eligible.train == replace(full.train, forecast_target="eligible_change")
    assert drop.train == replace(eligible.train, forecast_target="eligible_drop_50")


def example(rows):
    plan = make_plan(n_periods=12)
    batch = make_batch(plan, b=len(rows), absent=False)
    batch.numeric[:, :, 2] = torch.log1p(torch.tensor(rows, dtype=torch.float32))
    model = build(plan, batches=[batch], activity="qualified", window_encoder=True,
                  input_layer="projection", n_bins=0)
    return model, batch


def test_legacy_report_and_mode_guards():
    default = recipe("log_change")
    explicit = parse(default)
    del default["train"]["forecast_target"]
    assert explicit.train == parse(default).train
    assert "forecast_target" not in explicit.to_json()["train"]
    for value in ("", "drop_50", True, 1, None, [], {}):
        with pytest.raises(ConfigError, match="04 §2"):
            TrainConfig(forecast_target=value)
    for target in TARGETS:
        matched = parse(recipe(target))
        assert matched.model == explicit.model
        assert matched.to_json()["train"]["forecast_target"] == target
        for case in ("权重", "编码器", "辅助监督"):
            cfg = recipe(target)
            if case == "权重":
                cfg["train"]["forecast_weight"] = 0
            elif case == "编码器":
                cfg["model"]["window_encoder"] = False
            else:
                cfg["model"]["tasks"] = ["drop_50", "other"]
                cfg["train"]["aux_weight"] = 0.5
            with pytest.raises(ConfigError):
                parse(cfg)


def test_equal_odd_and_unobserved_history():
    pairs = [(19, 0), (20, 9), (20, 10), (21, 10), (21, 11), (200, 100)]
    model, batch = example([[h, 0, 0, 0, f, 0, 0, 0, 0, 0, 0, 0] for h, f in pairs])
    # 每行只留第一对相邻四周，避免后面的滚动窗口影响手算。
    batch.present[:, 8:] = 0
    with torch.no_grad():
        model.window.forecast.weight.zero_()
        model.window.forecast.bias.fill_(2.0)
    _, h, f, valid = model.window.eligible_history(batch.numeric, batch.present)
    assert list(zip(h[:, 0].tolist(), f[:, 0].tolist(), strict=True)) == pairs
    assert valid[:, 0].tolist() == [False, True, True, True, True, True]
    assert not valid[:, 1:].any()
    value, count = eligible_history_loss(model, batch, "eligible_drop_50")
    assert count.item() == 5
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.full((5,), 2.0), torch.tensor([1., 0., 1., 0., 0.]))
    torch.testing.assert_close(value, expected)
    _, continuous_count = eligible_history_loss(model, batch, "eligible_change")
    assert count == continuous_count
    for week in range(8):
        missing = batch.present.clone()
        missing[:, week] = 0
        for target in TARGETS:
            loss, count = eligible_history_loss(model, batch._replace(present=missing), target)
            assert loss.item() == count.item() == 0
            assert loss.requires_grad


def test_history_zero_is_distinct_from_absence():
    model, batch = example([[5] * 4 + [0] * 8])
    _, h, f, valid = model.window.eligible_history(batch.numeric, batch.present)
    assert h[0, 0] == 20 and f[0, 0] == 0 and valid.sum() == 1
    assert valid[0, 0]
    batch.present[0, 7] = 0
    for target in TARGETS:
        model.zero_grad()
        loss, pairs = eligible_history_loss(model, batch, target)
        assert loss.item() == pairs.item() == 0
        loss.backward()
        assert not model.window.forecast.weight.grad.any()


def test_each_earlier_window_is_blind_to_its_later_four_weeks():
    model, batch = example([[5] * 12])
    original = model.window.eligible_history(batch.numeric, batch.present)
    for i in range(5):
        changed = batch.numeric.clone()
        changed[:, i + 4:i + 8, :3] = 0
        changed.requires_grad_()
        pred, h, f, valid = model.window.eligible_history(changed, batch.present)
        torch.testing.assert_close(pred[:, i], original[0][:, i])
        assert h[0, i] == 20 and f[0, i] == 0 and original[2][0, i] == 20 and valid[0, i]
        assert not h.requires_grad and not f.requires_grad
        pred[0, i].backward()
        assert not changed.grad[:, :i].any() and not changed.grad[:, i + 4:].any()
        assert changed.grad[:, i:i + 4].abs().sum() > 0


@pytest.mark.parametrize("target", TARGETS)
def test_mask_row_weights_and_inference(target):
    model, batch = example([[6] * 12, [8] * 4 + [0] * 8, [8] * 12, [10] * 12, [1] * 12])
    batch.present[1, 8:] = 0
    batch = batch._replace(numeric=batch.numeric.requires_grad_(),
                           pad_mask=torch.tensor([1., 1., 1., 0., 1.]),
                           label=torch.tensor([0., 1., float("nan"), 1., 1.]))
    loss, count = eligible_history_loss(model, batch, target)
    assert count.item() == 6
    pred, h, f, _ = model.window.eligible_history(batch.numeric, batch.present)
    if target == "eligible_change":
        expected = torch.nn.functional.smooth_l1_loss(pred, torch.log1p(f) - torch.log1p(h), reduction="none")
    else:
        expected = torch.nn.functional.binary_cross_entropy_with_logits(pred, (2 * f < h).float(), reduction="none")
    torch.testing.assert_close(loss, (expected[0].mean() + expected[1, 0]) / 2)
    loss.backward()
    assert not batch.numeric.grad[2:].any()
    assert model.window.project[0].weight.grad.abs().sum() > 0
    assert model.window.forecast.weight.grad.abs().sum() > 0
    assert eligible_history_loss(model, batch._replace(label=None), target)[0] == 0
    assert eligible_history_loss(model, batch._replace(label=1 - batch.label), target)[0] == loss
    with torch.no_grad():
        x = batch._replace(label=None)
        before = model(x)
        model.window.forecast.weight.add_(100)
        torch.testing.assert_close(model(x), before, atol=0, rtol=0)
    with pytest.raises(TrainError):
        eligible_history_loss(model, batch, "bad")
    model.window = None
    with pytest.raises(TrainError):
        eligible_history_loss(model, batch, target)


@pytest.mark.parametrize("target", TARGETS)
def test_training_view_and_cache(tmp_path, target):
    pytest.importorskip("pyarrow")
    pytest.importorskip("safetensors")
    from panel_io.synth import SynthConfig, make_panel
    from panel_io.views import export_view
    from test_device_cache import _compare

    # 只给训练程序传入合成的训练投影，固定所有历史窗口合格，便于独立核对计数。
    panel = make_panel(SynthConfig(dataset="yambda_50m", n_users=128, n_numeric=3, tasks=("drop_50",),
                                   n_enum=0, n_hist=0, n_static_numeric=0, n_static_enum=0))
    panel.meta_json["columns"][1]["transform"] = "log1p"
    panel.features["present"] = np.int8(1)
    for i, v in enumerate((10, 8, 6)):
        panel.features[f"c_{i:03}"] = np.float32(np.log1p(v))
    source = tmp_path / "synthetic"
    panel.write(source)
    view = tmp_path / "train"
    export_view(source, view, training=True)
    _compare(tmp_path, ["--panel", str(view), "--task", "drop_50"], recipe(target))
    report = json.loads((tmp_path / "cache" / "train_report.json").read_text())
    assert report["recipe"]["train"]["forecast_target"] == target
    assert all(row["history_pairs"] == 5 * row["n_train"] for row in report["epochs"])
    assert all(row["train_loss"] > row["train_main_bce"] for row in report["epochs"])
    assert len(report["data_usage"]) == 2
    assert {(r["reads"], r.get("split")) for r in report["data_usage"]} == {
        ("features", None), ("labels:drop_50", "train")}
