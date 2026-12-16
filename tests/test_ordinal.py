"""阈值两侧的严格比较、任务登记、互斥概率质量、未知目标和补位。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from adapters.ordinal import thresholds
from adapters.panels import auxiliary_targets, target
from model.config import ConfigError, load_recipe
from model.errors import ModelError
from model.joint import joint_loss
from model.ordinal import (
    POSITIONS,
    TASKS,
    log_mass,
    objective,
    ordered,
    ordered_columns,
)


def counts():
    q = np.zeros((35, 24), dtype=np.float32)
    q[:, 19] = 32
    q[:33, 20] = np.arange(33)
    q[33, 19] = 19
    q[34, 19] = 20
    return q


def test_exact_boundaries():
    q = counts()
    aux = auxiliary_targets(q, np.repeat(q[:, :, None], 7, axis=-1), 19)
    labels = {"drop_50": target(q, 19), **aux, **thresholds(q, 19)}
    for k, j in zip((2, 4, 6, 7, 8, 9, 10, 12, 14), POSITIONS, strict=True):
        values = labels[TASKS[j]]
        assert values[2 * k - 1] == 1 and values[2 * k] == 0 and values[2 * k + 1] == 0
        assert pd.isna(values[33]) and values[34] == 1
    assert tuple(labels) == TASKS


def test_ends():
    q = counts()
    q[:, 15] = 32
    v = thresholds(q, 15)
    q[:, 20:] = 1234
    for k, z in thresholds(q, 15).items():
        assert z.equals(v[k])
    with pytest.raises(ValueError):
        thresholds(q[:, :23], 19)
    with pytest.raises(ValueError):
        thresholds(q, 20)


@pytest.mark.parametrize("v", [-1, 1.5, np.inf, np.nan, 2**25])
def test_reject_bad_counts(v):
    q = counts()
    q[10, 23] = v
    with pytest.raises(ValueError):
        thresholds(q, 19)


def labels():
    y = torch.zeros((10, 11), dtype=torch.double)
    for j, t in enumerate(POSITIONS):
        y[: j + 1, t] = 1
    return y


def test_mass_identity():
    rng = torch.Generator().manual_seed(17)
    x = torch.randn((10, 11), generator=rng, dtype=torch.double, requires_grad=True)
    out = ordered(x)
    assert torch.equal(out[:, :3], x[:, :3])
    score = ordered_columns(out).sigmoid()
    assert (score.diff(dim=1) > 0).all()
    with_edges = torch.cat(
        (torch.zeros_like(score[:, :1]), score, torch.ones_like(score[:, :1])), dim=1
    )
    mass = log_mass(out).exp()
    torch.testing.assert_close(mass, with_edges.diff(dim=1))
    torch.testing.assert_close(mass.sum(1), torch.ones_like(mass[:, 0]))
    y = labels()
    mask = torch.ones(10)
    base, n = joint_loss(out[:, :4], y[:, :4], mask, 0.5)
    obj, k = objective(out, y, mask, "mass", 0.5)
    assert n == k == 10
    torch.testing.assert_close(obj, base - 0.25 * mass.diagonal().log().mean())
    obj.backward()
    assert torch.isfinite(x.grad).all() and (x.grad.abs().sum(0) > 0).all()


@pytest.mark.parametrize("v", [-90.0, 90.0])
def test_extreme_logits(v):
    x = torch.full((10, 11), v, requires_grad=True)
    y = labels().float()
    loss, n = objective(ordered(x), y, torch.ones(10), "mass", 0.5)
    loss.backward()
    assert n == 10 and torch.isfinite(loss) and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("mode", ["control", "mass"])
def test_padding_or_unknown(mode):
    x = torch.zeros((10, 11), dtype=torch.double, requires_grad=True)
    y = labels()
    y[0, 0] = float("nan")
    pad = torch.ones(10)
    pad[1] = 0
    z = ordered(x) if mode == "mass" else x
    a, n = objective(z, y, pad, mode, 0.5)
    b, m = objective(z[2:], y[2:], pad[2:], mode, 0.5)
    torch.testing.assert_close(a, b)
    a.backward()
    assert x.grad[:2].abs().sum() == 0 and n == m == 8
    if mode == "control":
        assert x.grad[:, 4:].abs().sum() == 0


def test_incomplete():
    x = torch.randn(10, 11, dtype=torch.double)
    z = ordered(x)
    y = labels()
    y[:, 4] = float("nan")
    pad = torch.ones(10)
    a, n = objective(z, y, pad, "mass", 0.5)
    b, m = joint_loss(z[:, :4], y[:, :4], pad, 0.5)
    torch.testing.assert_close(a, b)
    assert n == m
    with pytest.raises(ModelError):
        ordered(x[:, :10])
    with pytest.raises(ModelError):
        objective(z, y, pad, "invalid", 0.5)


@pytest.mark.parametrize(
    "key,value",
    [
        ("ordinal", "invalid"),
        ("moe", False),
        ("tasks", list(TASKS[::-1])),
        ("tasks", list(TASKS[:-1])),
    ],
)
def test_guard(key, value, tmp_path):
    p = Path(__file__).parents[1] / "recipes/joint_TH.json"
    cfg = json.loads(p.read_text())
    cfg["model"][key] = value
    out = tmp_path / "invalid.json"
    out.write_text(json.dumps(cfg))
    with pytest.raises(ConfigError):
        load_recipe(out, tasks=("drop_50",))
