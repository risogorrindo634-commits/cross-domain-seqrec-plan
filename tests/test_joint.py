"""M8 联合训练。边界、对账、跨窗用户隔离和多任务掩码都要有反例。"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("safetensors")

import predict  # noqa: E402
import train  # noqa: E402
from adapters.panels import auxiliary_targets, build, target  # noqa: E402
from ledger.usage import LedgerError, UsageLedger  # noqa: E402
from model.batch import to_tensors  # noqa: E402
from model.columns import ColumnPlan  # noqa: E402
from model.config import ConfigError, ModelConfig, load_recipe  # noqa: E402
from model.errors import ModelError  # noqa: E402
from model.joint import AnchorBatches, SegmentExperts, joint_loss  # noqa: E402
from model.loop import TrainError  # noqa: E402
from model.net import PanelNet  # noqa: E402
from panel_io.reader import UserFilter  # noqa: E402
from panel_io.synth import SynthConfig, make_panel  # noqa: E402
from panel_io.tables import canonical_user_digest  # noqa: E402


def _panel(start=0, *, tasks=("drop_50", "aux"), late=False):
    panel = make_panel(SynthConfig(
        n_users=160, n_numeric=3, n_enum=0, n_static_numeric=0, n_static_enum=0, n_hist=0,
        tasks=tasks, feature_start=start, anchor=f"R{start}", seed=37,
    ))
    panel.meta_json["fitted"] = []
    if len(tasks) > 1 and not late:
        panel.meta_json["tasks"][1].update(
            label_start=start + 12, label_end=start + 12, available_at=start + 12,
        )
    return panel


def _reader(ledger, panel, **kwargs):
    meta = ledger.register(meta=panel.meta(), source=panel.source())
    return ledger.open_labels(meta, "drop_50", "finetune", "train", auxiliary=("aux",), **kwargs)


def test_boundaries_and_missing_week(tmp_path):
    days = np.zeros((4, 17, 7))
    days[:, 8:12, 0] = 5
    days[3, 8, 0] = 4
    days[0, 12:14, 0] = 5
    days[1, 13, 0] = 5
    days[2, 12, 0] = 4
    days[:, 16] = 99
    q = days.sum(2)
    aux = auxiliary_targets(q, days, 11)
    assert target(q, 11)[:3].tolist() == [0, 1, 1]
    assert aux["drop_75"][:3].tolist() == [0, 0, 1]
    assert aux["silent_1w"][:3].tolist() == [0, 1, 0]
    assert aux["drop_days_50"][:3].tolist() == [0, 1, 1]
    assert all(pd.isna(v[3]) for v in aux.values())
    with pytest.raises(ValueError, match="完整"):
        auxiliary_targets(q[:, :15], days[:, :15], 11)
    with pytest.raises(ValueError, match="500m"):
        build(tmp_path, tmp_path, "vk", detail="session", joint=True)


def test_auxiliary_is_masked_by_own_anchor_and_ledger():
    ledger = UsageLedger()
    # 第一窗辅助标签在第 19 周才可见。第二窗虽然准许读到 19，也不能让第一窗提前使用。
    readers = [
        _reader(ledger, _panel(late=True)),
        _reader(ledger, _panel(4)),
        _reader(ledger, _panel(6, tasks=("drop_50",))),
    ]
    batches = [next(iter(reader)) for reader in readers]
    assert [r.auxiliary for r in readers] == [(None,), ("aux",), (None,)]
    assert [(u.panel, u.cutoff) for u in ledger.uses if u.reads == "labels:aux"] == [("synth/R4", 16)]
    assert all(np.isnan(b.label[:b.n_real, 1]).all() for b in (batches[0], batches[2]))
    y = torch.tensor(np.concatenate([b.label for b in batches]))
    mask = torch.tensor(np.concatenate([b.pad_mask for b in batches]))
    scores = torch.zeros_like(y, requires_grad=True)
    loss, n = joint_loss(scores, y, mask, 0.5)
    loss.backward()
    assert n == sum(r.n_users for r in readers)
    assert torch.isfinite(loss)
    assert (scores.grad[:, 1] != 0).equal(torch.isfinite(y[:, 1]) & mask.bool())
    assert not scores.grad[~mask.bool()].any()
    assert scores.grad[:, 1].abs().sum() > 0
    with pytest.raises(ModelError, match="对齐"):
        joint_loss(scores[:, :1], y, mask, 0.5)


def test_unknown_primary_and_absent_tasks_have_zero_grad():
    labels = torch.tensor([[float("nan"), 1.], [0., float("nan")], [1., 0.]])
    logits = torch.zeros_like(labels, requires_grad=True)
    loss, n = joint_loss(logits, labels, torch.tensor([1., 1., 0.]), 0.5)
    loss.backward()
    assert n == 1
    assert logits.grad.tolist() == [[0., 0.], [0.5, 0.], [0., 0.]]
    empty, count = joint_loss(logits, labels, torch.zeros(3), 0.5)
    assert count == 0 and empty.item() == 0


def test_ledger_rejects_auxiliary_bypass_and_substituted_meta():
    ledger = UsageLedger()
    panel = _panel()
    meta = ledger.register(meta=panel.meta(), source=panel.source())
    for split, aux in [("test", ("aux",)), ("other", ("aux",)), ("train", ("drop_50",)),
                       ("train", ("aux", "aux"))]:
        with pytest.raises(LedgerError):
            ledger.open_labels(meta, "drop_50", "finetune", split, auxiliary=aux)
    with pytest.raises(LedgerError, match="替换"):
        ledger.open_labels(replace(meta, feature_end=40), "drop_50", "finetune", "train")
    assert not ledger.uses


def test_anchor_order_is_reproducible_and_covers_once():
    ledger = UsageLedger()
    readers = [_reader(ledger, _panel(i), batch_size=9, shuffle=True, seed=17+i) for i in (0, 2)]
    first = AnchorBatches(readers, 17)
    assert first.order_fingerprint() == AnchorBatches(readers, 17).order_fingerprint()
    assert first.order_fingerprint() != AnchorBatches(readers, 29).order_fingerprint()
    assert [b.user_id.tolist() for b in first] == [b.user_id.tolist() for b in first]
    for i, reader in enumerate(readers):
        actual = [uid for j, b in zip(first.order, first) if i == j for uid in b.user_id if uid]
        assert len(actual) == reader.n_users and set(actual) == reader.selected_users


def test_anchor_compatibility():
    a, b = _panel().meta(), _panel(4).meta()
    train._check_anchors([a, b], "drop_50", True)
    for other in (replace(b, dataset="other"), replace(b, columns=b.columns[::-1]),
                  replace(b, tasks={"drop_50": replace(b.tasks["drop_50"], label_end=25)})):
        with pytest.raises(TrainError, match="不一致"):
            train._check_anchors([a, other], "drop_50", True)
    for metas, joint in (([a, b], False), ([b], True), ([a, a], True), ([b, a], True)):
        with pytest.raises(TrainError):
            train._check_anchors(metas, "drop_50", joint)
    delayed = replace(a, tasks={"drop_50": replace(a.tasks["drop_50"], available_at=20)})
    with pytest.raises(TrainError, match="晚于"):
        train._check_anchors([delayed, b], "drop_50", True)


def test_routing_is_history_only_and_experts_receive_gradients():
    torch.manual_seed(13)
    moe = SegmentExperts(8, 0.0)
    x = torch.zeros(5, 12, 3)
    present = torch.ones(5, 12, 1)
    x[:4, -4:, 2] = torch.log1p(torch.tensor([
        [5., 5., 5., 5.], [0., 0., 0., 20.], [100., 100., 100., 100.], [0., 0., 0., 400.]
    ]))
    present[-1] = 0
    gates = moe.weights(x, present)
    assert gates[:4].argmax(1).tolist() == [0, 1, 2, 3]
    assert torch.allclose(gates.sum(1), torch.ones(5))
    x[-1] = 900
    assert torch.equal(moe.weights(x, present), gates)
    y = moe(torch.randn(5, 8), x, present)
    y.square().mean().backward()
    assert all(m[0].weight.grad.abs().sum() > 0 for m in [*moe.experts, moe.router])


def test_model_prediction_uses_primary_only():
    panel = _panel()
    reader = _reader(UsageLedger(), panel, batch_size=64)
    batch = to_tensors(next(iter(reader)))
    cfg = ModelConfig(input_layer="projection", n_bins=0, n_layers=0, moe=True,
                      activity="qualified", tasks=("drop_50", "aux"))
    net = PanelNet(cfg, "test", plan=ColumnPlan.from_meta(panel.meta()))
    net.eval()
    y = net(batch)
    logits = net(batch, all_tasks=True)
    assert y.shape == (64,) and torch.equal(y, logits[:, 0])
    joint_loss(logits, batch.label, batch.pad_mask, 0.5)[0].backward()
    assert net.aux_head.weight.grad.abs().sum() > 0
    assert net.param_counts().get("(未分组)", 0) == 0
    with torch.no_grad():
        net.aux_head.bias.add_(100.)
    assert torch.equal(y, net(batch._replace(label=None)))


@pytest.mark.parametrize("model,options", [
    ({"tasks": ["aux", "drop_50"]}, {"aux_weight": 0.5}),
    ({"tasks": ["drop_50", "drop_50"]}, {"aux_weight": 0.5}),
    ({"tasks": "drop_50"}, {}),
    ({"moe": True}, {}),
    ({"moe": 1, "activity": "qualified"}, {}),
    ({}, {"joint": 1}),
    ({}, {"aux_weight": 0.1}),
    ({"tasks": ["drop_50", "aux"]}, {}),
    ({"tasks": ["drop_50", "aux"]}, {"aux_weight": True}),
    ({"tasks": ["drop_50", "aux"]}, {"aux_weight": -1}),
])
def test_recipe_rejects_silent_mistakes(tmp_path, model, options):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(dict(model=model, train=options)))
    with pytest.raises(ConfigError):
        load_recipe(path, tasks=("drop_50",))


def test_train_and_predict_across_anchors(tmp_path):
    recipe = tmp_path / "joint.json"
    recipe.write_text(json.dumps(dict(
        model=dict(input_layer="projection", n_layers=0, tasks=["drop_50", "aux"]),
        train=dict(joint=True, aux_weight=0.5, epochs=2, batch_size=32),
    )))
    panels = [_panel(late=True), _panel(4)]
    args = []
    train_ids = set()
    for panel in panels:
        path = tmp_path / panel.meta().anchor
        panel.write(path)
        args.extend(["--panel", str(path)])
        labels = panel.labels
        kept = labels[(labels.split == "train") & labels.drop_50.notna()]
        train_ids.update(u for u in kept.user_id if not UserFilter(0.25, purpose="val_split").keep(u))
    args.extend(["--seed", "17", "--recipe", str(recipe), "--task", "drop_50", "--quiet"])
    out = tmp_path / "model"
    train.main([*args, "--out", str(out)])
    report = json.loads((out / "train_report.json").read_text())
    assert report["train_users"] == len(train_ids) < report["metrics"]["n_train"]
    pop = report["training_population"]
    assert pop["users"] == len(train_ids) and pop["rows"] == report["metrics"]["n_train"]
    assert sum(a["positive"] for a in pop["anchors"]) == pop["positive"]
    assert all(e["train_loss"] > e["train_main_bce"] > 0 for e in report["epochs"])
    assert report["anchors"][0]["sha256"] == canonical_user_digest(train_ids)
    assert report["metrics"]["n_train"] == sum(p["n_train"] for p in report["anchors"])
    assert [p["auxiliary"] for p in report["anchors"]] == [[None], ["aux"]]
    assert sorted((d["panel"], d["reads"], d["cutoff"]) for d in report["data_usage"]) == [
        ("synth/R0", "features", 11), ("synth/R0", "labels:drop_50", 15),
        ("synth/R4", "features", 15), ("synth/R4", "labels:aux", 16),
        ("synth/R4", "labels:drop_50", 19),
    ]
    assert all(d.get("split") != "test" for d in report["data_usage"])
    later = tmp_path / "later"
    _panel(12, tasks=("drop_50",)).write(later)
    (later / "labels.parquet").unlink()
    dest = tmp_path / "pred"
    predict.main(["--panel", str(later), "--model", str(out), "--task", "drop_50",
                  "--out", str(dest), "--quiet"])
    assert pd.read_csv(dest / "result_0.csv").columns.tolist() == ["USER_ID", "drop_50"]
    config = out / "config.json"
    bad = json.loads(config.read_text())
    bad["model"]["tasks"].reverse()
    config.write_text(json.dumps(bad))
    with pytest.raises(predict.PredictError, match="主任务"):
        predict.main(["--panel", str(later), "--model", str(out), "--task", "drop_50",
                      "--out", str(tmp_path / "rejected")])
    with pytest.raises(TrainError, match="所有锚点"):
        recipe.write_text(recipe.read_text().replace('"aux"', '"absent"'))
        train.main([*args, "--out", str(tmp_path / "missing")])


def test_factorial_recipes():
    recipes = Path(__file__).resolve().parents[1] / "recipes"
    settings = set()
    for arm in "SGLHJEMTK":
        recipe = load_recipe(recipes / ("hinge_J.json" if arm == "S" else f"joint_{arm}.json"),
                             tasks=("drop_50",))
        assert recipe.train.epochs == (2 if arm == "K" else 10)
        if arm != "K":
            settings.add((recipe.train.joint, recipe.model.moe, bool(recipe.train.aux_weight)))
    assert len(settings) == 8


def test_comparison_guard_rejects_misalignment_and_crossing():
    from copy import deepcopy
    from panel_io.meta import meta_fingerprint
    from rsi.artifact_check import check_schedule, same_training_population, check_forecast

    def guard(left, right, forecast, meta, recipe, seed):
        task = "drop_50"
        view = dict(panel=meta.panel_id, feature_end=meta.feature_end, view_sha256="a" * 64,
                    eval_users=meta.tasks[task].eval_users.sha256)
        windows = [dict(panel=panel, feature_end=19, available_at=23, view_sha256="b" * 64)]
        aux = dict(zip(recipe.model.tasks[1:], [20, 23, 23], strict=True))
        check_schedule(left, [dict(windows[0], auxiliary=aux)], task, seed)
        check_schedule(dict(right, panels=[panel]), windows, task, seed, normalization=False)
        other = dict(right, model=dict(meta_fingerprint=right["meta_fingerprint"]),
                     metrics=dict(n_train=right["train_rows"], n_val=right["n_val"]))
        same_training_population(left, other, fingerprint=meta_fingerprint(meta), views=windows)
        check_forecast(forecast, windows, task, view)
        check_forecast(dict(forecast, view_sha256=right["view_sha256"]), windows, task, view)
        assert right["pred_users"] == forecast["n_users"] == meta.tasks[task].eval_users.n

    meta = replace(_panel(16).meta(), dataset="yambda_500m", anchor="A03")
    recipe = load_recipe(Path(__file__).resolve().parents[1] / "recipes" / "joint_L.json",
                         tasks=("drop_50",))
    panel = "yambda_500m/A02"
    users = meta.tasks["drop_50"].eval_users
    pred = dict(task="drop_50", panel=meta.panel_id, model_dataset=panel,
                n_users=users.n, model_latest_cutoff=23,
                eval_users=dict(sha256=users.sha256))
    anchor = dict(panel=panel, n_train=38, cutoff=23, sha256="f" * 64)
    main = dict(panel=panel, reads="labels:drop_50", use="finetune", cutoff=23, split="train")
    tree = dict(seed=17, task="drop_50", train_users=38, anchors=[anchor], data_usage=[main],
                n_val=3, train_rows=38, pred_users=users.n)
    uses = [main, dict(panel=panel, reads="features", use="norm_stats", cutoff=19)]
    for task, end in zip(recipe.model.tasks[1:], [20, 23, 23]):
        uses.append(dict(main, reads=f"labels:{task}", cutoff=end))
    net = dict(seed=17, task="drop_50", train_users=38, panels=[panel], data_usage=uses,
               anchors=[dict(anchor, auxiliary=list(recipe.model.tasks[1:]))],
               ledger=dict(registered_panels=[panel], unsafe_read=[]), epochs=[{}] * 10,
               metrics=dict(n_train=38, n_val=3), recipe_sha256=recipe.sha256,
               recipe=recipe.to_json(), early_stopping=dict(enabled=False))
    pred["view_sha256"] = tree["view_sha256"] = "a" * 64
    anchor["view_sha256"] = net["anchors"][0]["view_sha256"] = "b" * 64
    tree["meta_fingerprint"] = meta_fingerprint(meta)
    net["model"] = dict(meta_fingerprint=meta_fingerprint(meta))
    guard(net, tree, pred, meta, recipe, 17)
    for change in (None, "c" * 64):
        with pytest.raises(ValueError, match="推理视图"):
            guard(net, dict(tree, view_sha256=change), pred, meta, recipe, 17)
        with pytest.raises(ValueError, match="推理视图"):
            guard(net, tree, dict(pred, view_sha256=change), meta, recipe, 17)
        with pytest.raises(ValueError, match="特征定义"):
            guard(net, dict(tree, meta_fingerprint=change), pred, meta, recipe, 17)
        with pytest.raises(ValueError, match="特征定义"):
            guard(dict(net, model=dict(meta_fingerprint=change)), tree, pred, meta, recipe, 17)
        bad = deepcopy(tree)
        bad["anchors"][0]["view_sha256"] = change
        with pytest.raises(ValueError, match="训练视图"):
            guard(net, bad, pred, meta, recipe, 17)
    bad = deepcopy(tree)
    bad["anchors"][0]["sha256"] = "e" * 64
    with pytest.raises(ValueError, match="同窗"):
        guard(net, bad, pred, meta, recipe, 17)
    with pytest.raises(ValueError, match="清单"):
        guard(net, tree, dict(pred, model_latest_cutoff=24), meta, recipe, 17)
    with pytest.raises(ValueError, match="清单"):
        guard(net, tree, dict(pred, model_dataset="yambda_5b/A02"), meta, recipe, 17)
    for mutation in (dict(split="test"), dict(cutoff=21)):
        bad = deepcopy(net)
        bad["data_usage"][2].update(mutation)
        with pytest.raises(ValueError, match="逐窗"):
            guard(bad, tree, pred, meta, recipe, 17)
    with pytest.raises(ValueError, match="登记"):
        guard(dict(net, panels=[panel, "yambda_500m/A03"]), tree, pred, meta, recipe, 17)


def test_parquet_does_not_load_late_auxiliary(tmp_path, monkeypatch):
    panel = _panel(late=True)
    panel.write(tmp_path / "p")
    calls = []
    original = pd.read_parquet

    def watch(path, **kw):
        if path.name == "labels.parquet":
            calls.append(kw)
        return original(path, **kw)

    monkeypatch.setattr(pd, "read_parquet", watch)
    ledger = UsageLedger()
    meta = ledger.register(tmp_path / "p")
    ledger.open_features(meta, "norm_stats")
    assert not calls
    ledger.open_labels(meta, "drop_50", "finetune", "train", auxiliary=("aux",))
    assert calls == [dict(columns=["user_id", "split", "drop_50"], filters=[("split", "==", "train")])]


def test_population_by_windows_after_validation_filter():
    from collections import Counter
    from panel_io.reader import training_population

    ledger = UsageLedger()
    panels = [_panel(), _panel(4)]
    # 让两窗资格部分重叠且正例只出现在两个组中的不同位置，捕获按洗牌次序错配。
    b = panels[1].labels
    kept = b.index[(b.split == "train") & b.drop_50.notna()]
    b.loc[kept[::3], "drop_50"] = np.nan
    for i, p in enumerate(panels):
        lab = p.labels
        indices = lab.index[(lab.split == "train") & lab.drop_50.notna()]
        lab.loc[indices, "drop_50"] = i
    filt = UserFilter(0.25, purpose="val_split", complement=True)
    readers = [_reader(ledger, p, user_filter=filt, shuffle=True, seed=19 + i)
               for i, p in enumerate(panels)]
    before = ledger.to_json()
    report = training_population(readers)
    assert ledger.to_json() == before
    counts = Counter(u for r in readers for u in r.selected_users)
    a, b = report["by_windows"]
    assert a["windows"] == 1 and b["windows"] == 2
    assert a["positive"] == 0 and b["positive_rate"] == 0.5
    assert a["rows"] == list(counts.values()).count(1)
    assert b["users"] == report["positive"] == readers[1].n_users
    assert report["positive_rate"] == readers[1].n_users / sum(counts.values())
    assert [x["positive_rate"] for x in report["anchors"]] == [0, 1]
    assert not any(u in json.dumps(report) for u in counts)
    with pytest.raises(ValueError, match="锚点"):
        training_population([readers[0], readers[0]])
    with pytest.raises(ValueError, match="补集"):
        training_population([_reader(UsageLedger(), _panel(), user_filter=UserFilter(.25, "val_split"))])
    with pytest.raises(ValueError, match="切分"):
        training_population([readers[0], _reader(UsageLedger(), _panel(4))])
    readers[0]._tables["label"][0, 0] = np.nan
    with pytest.raises(ValueError, match="二值"):
        training_population(readers)
