"""01 §6、§9、§10，04 §4。八段刻度的拟合边界、稀疏反例与因果性。"""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch", reason="03 §2：分段嵌入需要张量运算")

from doc.pwm.bridge_probe import _check
from model import loop
from model.config import ConfigError, ModelConfig
from model.errors import ModelError
from model.net import load_weights, save_model
from model.norm import QuantileBins
from test_pwm import _net, _plan, make_batch


def test_sparse_choice_uses_only_training_edges_and_keeps_other_columns():
    """04 §4：常数列与连续列都可能有零值。只对分位点挤在一起的列回退。"""
    net = _net(_plan(n_numeric=4), n_bins=8, pwm_grid="sparse")
    v = torch.zeros(10000)
    z = torch.linspace(-1, 1, 10000)
    sparse = v.clone()
    sparse[-200:] = torch.linspace(.02, 2, 200)
    sparse = (sparse - sparse.mean()) / sparse.std(unbiased=False)
    x = torch.stack((sparse, z, v, z), dim=-1).unsqueeze(1)
    bins = QuantileBins(4, 8)
    bins.accumulate(x, torch.ones_like(x[:, :, :1]))
    bins.finalize()
    old = bins.edges.clone()
    grid = net.mix._edges(bins.edges)
    assert torch.equal(old, bins.edges)
    fixed = torch.tensor([-8., -4., -2., -1., 0., 1., 2., 4., 8.])
    assert all(torch.equal(grid[i], fixed) for i in (0, 2))
    assert all(torch.equal(grid[i], old[i]) for i in (1, 3))
    assert not torch.equal(grid[1], fixed)
    with pytest.raises(ModelError, match="分位点"):
        net.mix._edges(None)
    with pytest.raises(ModelError, match="分位点"):
        net.mix._edges(old[:2])


def test_no_rounding_threshold_or_batch_leak():
    net = _net(_plan(n_numeric=2), n_bins=8, pwm_grid="sparse")
    # 在单精度尾数处构造恰好四段与只有三段达到最窄宽度的例子。
    edges = torch.tensor([[-.13, -.12, -.11, -.10, -.09, 1., 2., 3., 4.],
                          [-.13, -.12, -.11, -.10, -.08, 1., 2., 3., 4.]])
    out = net.mix._edges(edges)
    assert torch.equal(out[0], net.mix.grid[0]) and torch.equal(out[1], edges[1])
    net.norm.bins.edges.copy_(edges)
    batch = make_batch(net.plan, absent=False)
    altered = batch._replace(numeric=batch.numeric.clone())
    altered.numeric[1:] = 1e5
    with torch.no_grad():
        torch.testing.assert_close(net(batch)[0], net(altered)[0], rtol=0, atol=0)
    assert torch.equal(net.norm.bins.edges, edges)


@pytest.mark.parametrize("mode,expected", [("fixed", 0), ("default", 1), ("sparse", 1)])
def test_training_passes_preserve_width_and_normalization(monkeypatch, mode, expected):
    plan = _plan(n_numeric=11)
    net = _net(plan, pwm_grid=mode, n_bins=8)
    batch = make_batch(plan, seed=941)
    reads = []
    reader = object()

    def batches(source, device):
        assert source is reader and device == torch.device("cpu")
        reads.append(1)
        yield batch

    monkeypatch.setattr(loop, "iter_tensor_batches", batches)
    note = loop.fit_normalizer(net, [reader], torch.device("cpu"))
    assert len(reads) == 1 + expected
    assert note == {"norm_stats": 1, "bins": expected}
    assert net.norm.bins.is_fitted and bool(net.norm.bins.enabled) == bool(expected)
    assert net.enc.ple.weight.shape == (11, 8, 4)
    assert net.n_params == _net(plan, n_bins=8).n_params
    restored = ModelConfig.from_json(net.cfg.to_json())
    assert restored == net.cfg and ("pwm_grid" in net.cfg.to_json()) == (mode != "default")
    assert torch.isfinite(net(batch)).all()


@pytest.mark.parametrize("mode", ("fixed", "sparse"))
@pytest.mark.parametrize("grouping", ("semantic", "single", "balanced"))
def test_grid_survives_chunks_column_reorder_and_future_perturbation(tmp_path, mode, grouping):
    plan = _plan(n_numeric=11, n_periods=12)
    cfg = dict(n_bins=8, pwm_grid=mode, pwm_grouping=grouping, pwm_state=False)
    net = _net(plan, **cfg)
    other = _net(plan, **cfg, column_chunks=5, recompute_chunks=True)
    other.load_state_dict(net.state_dict())
    batch = make_batch(plan, absent=False)
    assert _check(net, other, batch)["future_gradient"] == 0
    silence = batch._replace(present=torch.zeros_like(batch.present))
    assert torch.isfinite(net(silence)).all()
    assert not torch.equal(net.input_stage(silence), net.input_stage(batch._replace(
        numeric=torch.zeros_like(batch.numeric))))
    save_model(net, tmp_path)
    rev = replace(plan, numeric=plan.numeric[::-1], numeric_group_ids=plan.numeric_group_ids[::-1])
    moved = _net(rev, **cfg)
    load_weights(moved, tmp_path)
    torch.testing.assert_close(net(batch), moved(batch._replace(numeric=batch.numeric.flip(2))), atol=0, rtol=0)
    with pytest.raises(ModelError):
        load_weights(_net(plan, **{**cfg, "pwm_grid": "default"}), tmp_path)


@pytest.mark.parametrize("bad", [
    dict(pwm_grid="auto"), dict(pwm_grid=True), dict(n_bins=0), dict(n_bins=4),
    dict(pwm="off"), dict(pwm="local"), dict(pwm="block"), dict(pwm_causal=False),
])
def test_bad_grid_is_refused(bad):
    with pytest.raises(ConfigError):
        ModelConfig(**{**dict(pwm="factored", pwm_grid="sparse", n_bins=8), **bad})


def test_fixed_requires_numeric_and_skips_data_derived_edges():
    with pytest.raises(ModelError, match="数值列"):
        _net(_plan(n_numeric=0), pwm_grid="fixed", n_bins=8)
    m = _net(_plan(n_numeric=3), pwm_grid="fixed", n_bins=8)
    assert torch.equal(m.mix._edges(None), m.mix._edges(torch.full((3, 9), torch.nan)))


def test_matched_grid_proposal_and_linear_capacity_control():
    from pathlib import Path
    from doc.pwm import pilot
    from doc.pwm.bridge_probe import probe
    from doc.pwm.bridge_review import review
    from launcher import device_pool, pwm_training
    from rsi import pwm_pilot, schema

    root = Path(__file__).resolve().parents[1]
    v = pwm_training.proposal(root)
    q = pilot.proposal(root / "recipes")
    old = pwm_pilot.window_proposal(root / "recipes")
    assert q["pilot"]["trials"] == 18 and q["pilot"]["test_queries"] == 0
    assert q["protocol"]["classes"] == v["classes"] and q["protocol"]["goal"] == v["goal"]
    assert not q["training_authorized"] and not q["registrable"]
    assert device_pool.plan_family(v) == device_pool.plan_family(old)
    assert device_pool.workload(v) != device_pool.workload(old)
    assert device_pool.job_hours(v, 7199) == 36
    pair, base = v["pair"], pwm_pilot.GRID_PARENT
    assert list(pair) == v["classes"]["order"] == [
        "joint_E", "joint_J", "pwm_grid_sparse", base, "pwm_grid_linear", "pwm_grid_fixed"]
    for k in ("joint_E", "joint_J", base):
        assert pair[k] == old["pair"][k]
    assert all(m["train"] == pair[base]["train"] for m in pair.values())
    assert len({schema.digest(m["model"]) for m in pair.values()}) == 6
    for k in ("fixed", "sparse"):
        name = "pwm_grid_"+k
        assert pair[name]["model"] == dict(pair[base]["model"], pwm_grid=k)
        assert q["shapes"][name]["parameters"] == q["shapes"][base]["parameters"]
    assert pair["pwm_grid_linear"]["model"] == dict(pair[base]["model"], n_bins=0)
    assert q["shapes"][base]["parameters"] - q["shapes"]["pwm_grid_linear"]["parameters"] == 346*7*8
    with pytest.raises(schema.Blocked):
        probe(root / "recipes", "pwm_grid_fixed", windows=True)
    with pytest.raises(schema.Blocked):
        pilot.proposal(root / "recipes", windows=True, grouping=True)
    with pytest.raises(schema.Blocked):
        review(root, [], windows=True, grid=True)


def test_resolution_depends_on_the_support_not_only_sparsity():
    """04 §4：固定八段可以拓宽某些尾部的线性基，也可能浪费连续列的表示空间。"""
    from model.embed import PiecewiseLinearEmbedding

    values = torch.stack((
        torch.cat((torch.zeros(9800), torch.linspace(.02, 2, 200))),
        torch.linspace(-1, 1, 10000),
        torch.cat((torch.zeros(9800), torch.ones(200))),
    ), dim=1)
    x = ((values - values.mean(0)) / values.std(0, unbiased=False)).unsqueeze(1)
    bins = QuantileBins(3, 8)
    bins.accumulate(x, torch.ones_like(x[:, :, :1]))
    bins.finalize()
    layer = _net(_plan(n_numeric=3), n_bins=8, pwm_grid="sparse").mix
    ple = PiecewiseLinearEmbedding(3, 8, 8)

    def ranks(edges):
        ramps = ple.features(x, edges).squeeze(1).transpose(0, 1).double()
        centered = ramps - ramps.mean(dim=1, keepdim=True)
        return torch.linalg.matrix_rank(centered, atol=1e-6).tolist()

    original = ranks(bins.edges)
    fixed = ranks(layer.grid)
    mixed = ranks(layer._edges(bins.edges))
    assert original[0] < fixed[0] and original[1] > fixed[1]
    assert original[2] == fixed[2] == 1
    assert mixed == [fixed[0], original[1], 1]
