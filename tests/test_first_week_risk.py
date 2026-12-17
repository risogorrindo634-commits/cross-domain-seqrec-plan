"""M9 §10、01 §8：七天档位监督、条件风险、预测隔离和训练窗口反例。"""

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("safetensors")

import predict
import train
from adapters.panels import build
from adapters.yambda import aggregate, WEEK
from ledger.usage import UsageLedger
from model.columns import ColumnPlan
from model.config import ConfigError, ModelConfig, load_model_config
from model.errors import ModelError
from model.first_week import FirstWeek, marginal_logit, objective, threshold_logits
from model.net import PanelNet
from model.ordinal import objective as ordinal_loss, ordered
from model.repertoire_layout import (
    WEEK_MODES, WEEK_TASKS, WEEK_THRESHOLDS, check_week_order, check_windows, check_forecast,
)
from panel_io.meta import PanelMeta
from panel_io.repertoire import TASKS, TRAIN_ENDS
from panel_io.taste import WIDTH
from panel_io.views import manifest
from test_m9_vq import ENDS, config, parse, projection
from test_repertoire_net import sample
from test_taste import example, read


def spec(mode="conditional", ends=ENDS):
    data = config(11, True, ends)
    data["model"].update(first_week=mode, tasks=list(WEEK_TASKS))
    return data


@pytest.mark.parametrize("mode", WEEK_MODES)
def test_roundtrip_and_old_defaults(mode):
    assert "first_week" not in parse(config(11, True)).to_json()
    for ends in (ENDS, (*ENDS, 17, 19)):
        cfg = parse(spec(mode, ends))
        assert cfg.first_week == mode and cfg.tasks == WEEK_TASKS
        assert ModelConfig.from_json(cfg.to_json()) == cfg


@pytest.mark.parametrize("update", [
    dict(first_week="off"), dict(first_week="free"), dict(first_week=True), dict(first_week=None),
    dict(tasks=list(TASKS)), dict(tasks=list(WEEK_TASKS[:-1])), dict(ordinal="control"),
    dict(tasks=list(TASKS) + list(reversed(WEEK_THRESHOLDS))), dict(direct="masked"),
    dict(repertoire="baseline"), dict(taste="off"), dict(repertoire_train_ends=[]),
])
def test_unregistered_update(update):
    data = spec()
    data["model"].update(update)
    with pytest.raises(ConfigError, match="01 §"):
        parse(data)


def test_log_domain_and_half_boundary():
    raw = torch.randn(7, 10, dtype=torch.float64)
    c = torch.randn(7, 9, dtype=torch.float64)
    weights = raw.softmax(1)
    expected = (weights[:, :-1] * c.sigmoid()).sum(1)
    torch.testing.assert_close(marginal_logit(raw, c).sigmoid(), expected)
    torch.testing.assert_close(threshold_logits(raw).sigmoid(), weights.cumsum(1)[:, 1:9])
    shift = torch.full((7, 10), 1e10)
    torch.testing.assert_close(marginal_logit(shift, c.float()), marginal_logit(shift * 0, c.float()))
    torch.testing.assert_close(threshold_logits(shift), threshold_logits(shift * 0))
    # 2F7 == H 进入最后一档，条件概率必须严格为零。两端对数质量均应有限。
    raw = torch.full((2, 10), -2000.0)
    raw[0, -1] = raw[1, 0] = 2000.0
    raw.requires_grad_()
    risk = marginal_logit(raw, torch.full((2, 9), 1000.0))
    assert risk[0] < -1000 and risk[1] > 500
    risk.sum().backward()
    assert torch.isfinite(risk).all() and torch.isfinite(raw.grad).all()
    with pytest.raises(ModelError, match="01 §8"):
        marginal_logit(raw[:, :9], c[:2])


@pytest.mark.parametrize("mode", WEEK_MODES)
def test_no_label_path_or_hidden_initialization(mode):
    plan = ColumnPlan(numeric=tuple(f"c_{i:03}" for i in range(WIDTH)),
                      numeric_group_ids=(0,) * WIDTH, n_periods=12)
    torch.manual_seed(29)
    old = PanelNet(parse(config(11, True)), "首周", plan=plan).eval()
    expected_rng = torch.random.get_rng_state()
    torch.manual_seed(29)
    net = PanelNet(parse(spec(mode)), "首周", plan=plan).eval()
    assert torch.equal(torch.random.get_rng_state(), expected_rng)
    assert all(torch.equal(net.state_dict()[k], p) for k, p in old.state_dict().items())
    assert not net.param_counts().get("(未分组)", 0)
    x = sample()
    b = x._replace(numeric=torch.cat((x.numeric, torch.rand(7, 12, WIDTH - 281)), dim=2), label=None)
    score = net(b)
    assert torch.equal(score, net(b._replace(label=torch.randn(7, 19))))
    full = net(b, all_tasks=True)
    short, (mass, conditional) = net(b, all_tasks=True, week_terms=True)
    assert full.shape == (7, 19) and torch.equal(score, full[:, 0])
    assert torch.equal(short, full[:, :11])
    assert torch.all(full[:, 12:] >= full[:, 11:-1])
    if mode == "auxiliary":
        assert conditional is None and torch.equal(old(b), score)
    else:
        assert torch.all(conditional[:, 1:] <= conditional[:, :-1])
        assert torch.equal(marginal_logit(mass, conditional), score)
        score.sum().backward()
        for p in (net.first_week.mass.weight, net.first_week.delta.weight, net.head.weight):
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    with pytest.raises(ModelError, match="03 §1"):
        net(b, week_terms=True)
    with pytest.raises(ModelError, match="03 §1"):
        old(b, all_tasks=True, week_terms=True)


def test_loss_uses_observed_bucket_only_and_excludes_unknown_rows():
    y = torch.zeros(6, 19)
    y[0, 1] = 1
    y[0, 0] = 1
    y[0, 11:] = 1
    y[1, 13:] = 1
    # 第三行达到首周半量，第四行补位，第五行主标签未知，第六行档位缺失。
    y[4, 0] = torch.nan
    y[5, -1] = torch.nan
    pad = torch.tensor([1., 1., 1., 0., 1., 1.])
    scores = ordered(torch.zeros(6, 11))
    mass = torch.randn(6, 10, requires_grad=True)
    cond = torch.randn(6, 9, requires_grad=True)
    base, n = ordinal_loss(scores, y[:, :11], pad, "mass", 0.5)
    aux, _ = objective(scores, (mass, None), y, pad, "auxiliary", 0.5)
    marginal, _ = objective(scores, (mass, cond), y, pad, "marginal", 0.5)
    total, count = objective(scores, (mass, cond), y, pad, "conditional", 0.5)
    ce = torch.nn.functional.cross_entropy(mass[:3], torch.tensor([0, 3, 9]))
    torch.testing.assert_close(base + 0.2 * ce, aux)
    torch.testing.assert_close(aux, marginal)
    observed = torch.nn.functional.softplus(-cond[0, 0]) + torch.nn.functional.softplus(cond[1, 3])
    torch.testing.assert_close(marginal + 0.2 * observed / 3, total)
    assert n == count == 4
    total.backward()
    assert torch.nonzero(cond.grad).tolist() == [[0, 0], [1, 3]]
    assert torch.count_nonzero(mass.grad[3:]) == 0
    with pytest.raises(ModelError, match="01 §8"):
        objective(scores, (mass, None), y, pad, "conditional", 0.5)
    with pytest.raises(ModelError, match="01 §8"):
        FirstWeek(4, "off")



@pytest.fixture(scope="module")
def week_views(example, tmp_path_factory):
    """只改合成事件。预测期无新增标签，首窗曲目拟合期早于全部新增事件。"""
    root = tmp_path_factory.mktemp("week-projections")
    raw = pd.read_parquet(example / "events.parquet")
    # 使部分用户首周即达到或超过半量，所有新任务均有正负样本。
    week = raw.timestamp // WEEK
    e = raw.loc[(raw.uid % 7 == week % 7) & week.isin([12, 14, 16])
                & (raw.timestamp % WEEK == 3600)]
    extra = [e.assign(timestamp=e.timestamp + k * 10) for k in range(1, 19)]
    events = root / "events.parquet"
    pd.concat([raw, *extra], ignore_index=True).sort_values(["uid", "timestamp"]).to_parquet(events, index=False)
    table = root / "weekly.parquet"
    aggregate(events, table, batch_size=5000, repertoire=True, interval=True, early_items=example / "frozen")
    build(table, root / "views", "5b", detail="taste", joint=True, development=True)
    counts = pd.read_parquet(table, columns=["uid", "week", "qualified"])
    for a, end in TRAIN_ENDS.items():
        p = projection(root / "views/train" / a, root / "train" / a, TASKS)
        label = pd.read_parquet(p / "labels.parquet")
        meta = read(p / "meta.json")
        one = next(t for t in meta["tasks"] if t["name"] == "silent_1w")
        # 只为已投影的训练用户按整数比较生成首周辅助列，不向模型提供原始计数。
        users = label["user_id"].str[1:].astype(int)
        q = counts.loc[counts.uid.isin(users)].pivot(index="uid", columns="week", values="qualified")
        q = q.reindex(index=users, columns=range(end + 2)).fillna(0).to_numpy(dtype=np.int64)
        h, f = q[:, end-3:end+1].sum(1), q[:, end + 1]
        for k, task in enumerate(WEEK_THRESHOLDS, 1):
            label[task] = pd.array(np.where(h < 20, np.nan, 16 * f < k * h), dtype="Int8")
            assert set(label[task].dropna()) == {0, 1}
            meta["tasks"].append(dict(one, name=task,
                                      eval_users=dict(one["eval_users"], file=f"eval_users/{task}.parquet")))
        label.to_parquet(p / "labels.parquet", index=False)
        (p / "meta.json").write_text(json.dumps(meta))
        receipt = read(p / "receipt.json") | {"files": manifest(p)}
        (p / "receipt.json").write_text(json.dumps(receipt))
    return root


def test_bad_date_or_task(week_views):
    metas = [PanelMeta.load(week_views / "train" / a) for a in TRAIN_ENDS]
    check_windows(metas, tasks=WEEK_TASKS, train_ends=ENDS)
    for key in ("label_start", "label_end", "available_at"):
        task = WEEK_THRESHOLDS[-1]
        changed = dict(metas[0].tasks)
        changed[task] = replace(changed[task], **{key: getattr(changed[task], key) + 1})
        with pytest.raises(ModelError, match="01 §8"):
            check_windows([replace(metas[0], tasks=changed), *metas[1:]], tasks=WEEK_TASKS, train_ends=ENDS)
    with pytest.raises(ModelError, match="01 §8"):
        check_windows(metas, tasks=TASKS, train_ends=ENDS)


def test_nested_and_cross_period_labels(week_views):
    ledger = UsageLedger()
    meta = ledger.register(week_views / "train/A01")
    r = ledger.open_labels(meta, TASKS[0], "finetune", "train", auxiliary=WEEK_TASKS[1:])
    check_week_order(r)
    # 只在合成训练副本中注入缺失、非单调，或四周仍在阈值以下但首周已过线的矛盾。
    labels = r._ordered_labels
    for changed in ({11: np.nan}, {11: 1, 12: 0}, {1: 1, 11: 0}, {0: 1}, {3: 1}, {4: 1}, {5: 1}, {6: 1}):
        labels[0] = 0
        for k, value in changed.items():
            labels[0, k] = value
        with pytest.raises(ValueError, match="01 §8"):
            check_week_order(r)


def test_identical_population_order_and_future_blind_inference(week_views, tmp_path):
    args = [x for a in TRAIN_ENDS for x in ("--panel", str(week_views / "train" / a))]
    target = week_views / "views/inference/A02"
    assert not (target / "labels.parquet").exists()
    meta = PanelMeta.load(target)
    expected = None
    for mode in WEEK_MODES:
        path = tmp_path / (mode + ".json")
        path.write_text(json.dumps(spec(mode)))
        out, result = tmp_path / mode, tmp_path / ("forecast-" + mode)
        train.main([*args, "--task", TASKS[0], "--seed", "17", "--recipe", str(path),
                    "--out", str(out), "--quiet"])
        assert load_model_config(out) == parse(spec(mode))
        report = read(out / "train_report.json")
        usage = report["data_usage"]
        assert len(usage) == 60 and all(r.get("split", "train") == "train" for r in usage)
        population = (report["training_population"], report["val_split"], report["order_fingerprint"],
                      report["model"]["meta_fingerprint"], report["adapter_fitted"])
        if expected is None:
            expected = population
        assert expected == population
        predict.main(["--model", str(out), "--task", TASKS[0], "--panel", str(target),
                      "--out", str(result), "--quiet"])
        assert list(pd.read_csv(result / "result_0.csv")) == ["USER_ID", TASKS[0]]
        assert read(result / "predict_report.json")["model_latest_cutoff"] == 19
        check_forecast(meta, WEEK_TASKS, ENDS, usage)
        # 最大截止期仍相同，但第一期首周监督的可用期被错报为四周。
        row = next(r for r in usage if r["reads"] == "labels:partial_07_01" and r["panel"].endswith("/A01"))
        assert row["cutoff"] == 12
        row["cutoff"] += 3
        with pytest.raises(ModelError, match="01 §9"):
            check_forecast(meta, WEEK_TASKS, ENDS, usage)
