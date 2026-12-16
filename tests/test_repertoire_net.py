"""复听跨日分支的参数、顺序、遮蔽、分组与相同模型恢复。"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from model.batch import TensorBatch
from model.columns import ColumnPlan
from model.config import ConfigError, load_recipe
from model.net import PanelNet, load_weights, save_model
from model.ordinal import POSITIONS, objective


def make(name):
    torch.manual_seed(17)
    cfg = load_recipe(Path("recipes") / f"joint_{name}.json", tasks=("drop_50",)).model
    cols = ColumnPlan(
        numeric=tuple(f"c_{i:03}" for i in range(281)),
        numeric_group_ids=(0,) * 281,
        n_periods=12,
    )
    return PanelNet(cfg, "曲库", plan=cols).eval()


def sample():
    x = torch.log1p(
        torch.randint(
            1, 16, (7, 12, 281), generator=torch.Generator().manual_seed(176)
        ).float()
    )
    y = torch.zeros(7, 11)
    for i, j in enumerate(POSITIONS):
        y[: i + 1, j] = 1
    t = torch.empty(7, 12, 0)
    return TensorBatch(
        np.arange(7),
        x,
        t.long(),
        t,
        t,
        torch.ones(7, 12, 1),
        t[:, 0, :],
        t[:, 0, :].long(),
        y,
        torch.ones(7),
    )


@pytest.mark.parametrize("mode", ["TB", "TA", "TF", "TO", "TC", "TH"])
def test_controls(mode, tmp_path):
    n = make(mode)
    b = sample()
    assert torch.equal(n(b), make("TB" if mode in ("TB", "TF") else "TA")(b))
    if n.repertoire is not None:
        torch.nn.init.normal_(n.repertoire.readout[-1].weight)
    ref = n(b)
    for start, end in [(85, 281)]:
        x = b.numeric.clone()
        x[:, :, start:end] = 0
        uses = mode in ("TF", "TC", "TH")
        assert torch.equal(ref, n(b._replace(numeric=x))) != uses
    x = b.numeric.clone()
    x[:, :4, 85:] = 1e6
    assert torch.equal(ref, n(b._replace(numeric=x)))
    assert not n.param_counts().get("(未分组)", 0)
    save_model(n, tmp_path)
    m = make(mode)
    load_weights(m, tmp_path)
    assert torch.equal(m(b), ref)


@pytest.mark.parametrize("name", ["TF", "TC", "TH"])
def test_grad_and_mask(name):
    n = make(name)
    b = sample()
    mask = b.present.clone()
    mask[:, 6] = 0
    x = b.numeric.clone()
    x[:, 6, :] = 1e6
    before = n.repertoire.inputs(b.numeric, mask)
    after = n.repertoire.inputs(x, mask)
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
    logits = n(b, all_tasks=True)
    assert torch.equal(logits[:, 0], n(b))
    loss, k = objective(logits, b.label, b.pad_mask, n.cfg.ordinal, 0.5)
    loss.backward()
    assert (n.cuts.weight.grad.abs().sum().item() > 0) == (name == "TH")
    assert k == 7 and n.repertoire.readout[-1].weight.grad.abs().sum() > 0


def test_recipe_reject(tmp_path):
    cfg = json.loads(Path("recipes/joint_TF.json").read_text())
    cfg["train"]["stream_order"] = "reversed"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ConfigError):
        load_recipe(p, tasks=("drop_50",))


@pytest.mark.parametrize("name", ["TB", "TA", "TO"])
def test_removed(name):
    b = sample()
    n = make(name)
    x = b.numeric.clone()
    x[:, :, 85:] = 1e5
    assert n.repertoire is None and torch.equal(n(b), n(b._replace(numeric=x)))
    assert make("TH").param_counts() == make("TC").param_counts()


def test_bad_combination(tmp_path):
    cfg = json.loads(Path("recipes/joint_TH.json").read_text())
    cfg["model"]["use_shortcut"] = True
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ConfigError):
        load_recipe(path, tasks=("drop_50",))
