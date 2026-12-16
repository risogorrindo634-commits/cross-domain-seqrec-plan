"""03 §3。逐步手算参数更新，核验主任务掩码、结算时点和既有配方。"""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("safetensors")

from model import loop  # noqa: E402
from model.config import ConfigError, TrainConfig, load_recipe  # noqa: E402
from test_device_cache import _compare  # noqa: E402
from test_joint import _panel  # noqa: E402


@pytest.mark.parametrize("value", [True, False, -1, 1.0, 0.5, None, "2", [], 10**400])
def test_invalid_samples(tmp_path, value):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"train": {"ema_samples": value}}))
    with pytest.raises(ConfigError, match="03 §3.*ema_samples"):
        load_recipe(path)


def test_only_training_changes():
    recipes = Path(__file__).resolve().parents[1] / "recipes"
    base = load_recipe(recipes / "joint_BQ.json", tasks=("drop_50",))
    smooth = load_recipe(recipes / "joint_VQ.json", tasks=("drop_50",))
    assert base.model == smooth.model
    assert base.sha256 != smooth.sha256
    assert "ema_samples" not in base.train.to_json()
    assert smooth.train == replace(base.train, ema_samples=466000)
    assert smooth.to_json()["train"]["ema_samples"] == 466000


def test_one_final_copy_and_frozen_values():
    m = torch.nn.Linear(1, 1).double()
    m.bias.requires_grad_(False)
    m.register_buffer("stat", torch.ones(1))
    with torch.no_grad():
        m.weight.fill_(2.)
        ema = loop._ParameterEMA(m, 8)
        with pytest.raises(loop.TrainError, match="03 §3"):
            ema.finish()
        for n in (0, -1, 1.5, math.nan, math.inf):
            with pytest.raises(loop.TrainError, match="01 §8"):
                ema.record(n)
        m.weight.fill_(5.)
        ema.record(6)
        assert m.weight.item() == 5.
        m.weight.fill_(-3.)
        m.bias.fill_(21.)
        m.stat.fill_(4.)
        ema.record(2)
    assert m.weight.item() == -3.
    ema.finish()
    first = 5. + (2. - 5.) * math.exp(-6 / 8)
    assert m.weight.item() == pytest.approx(-3. + (first + 3.) * math.exp(-2 / 8))
    assert m.bias.item() == 21. and m.stat.item() == 4.
    assert ema.updates == 2 and m.weight.grad is None
    with pytest.raises(loop.TrainError, match="03 §3"):
        ema.finish()
    with pytest.raises(loop.TrainError, match="03 §3"):
        ema.record(4)


class _Bias(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.score = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))

    def forward(self, batch):
        assert batch.label is None
        return self.score.expand(len(batch.pad_mask))


@pytest.mark.parametrize("validation", [False, True])
@pytest.mark.parametrize("samples", [0, 3])
def test_real_optimizer_and_mask(monkeypatch, validation, samples):
    # 第一批跳过。第二批两行有效。最后一批的未知标签和补位都不计入平均权重。
    from model.batch import TensorBatch

    def batch(y, mask):
        return TensorBatch(*([None] * 8), torch.tensor(y), torch.tensor(mask, dtype=torch.float32))

    batches = [batch([math.nan, math.nan, 0.], [1, 1, 0]),
               batch([1., 1., 0.], [1, 1, 0]), batch([1., math.nan, 0.], [1, 1, 0])]
    model = _Bias()
    seen, live = [], []
    original = torch.optim.AdamW.step

    def capture(opt, *args, **kwargs):
        result = original(opt, *args, **kwargs)
        live.append(model.score.item())
        return result

    def evaluate(net, reader, device):
        seen.append(net.score.item())
        return None, None, None, 0

    monkeypatch.setattr(torch.optim.AdamW, "step", capture)
    monkeypatch.setattr(loop, "iter_tensor_batches", lambda *args: iter(batches))
    monkeypatch.setattr(loop, "evaluate", evaluate)
    cfg = TrainConfig(epochs=2, ema_samples=samples)
    rows = loop.train_epochs(model, train_reader=[], val_reader=[] if validation else None,
                             cfg=cfg, device=torch.device("cpu"))
    assert len(live) == 4 and [r.n_train for r in rows] == [3, 3]
    final = 0.
    for raw, n in zip(live, [2, 1, 2, 1], strict=True):
        final = raw + (final - raw) * math.exp(-n / samples) if samples else raw
    assert model.score.item() == pytest.approx(final)
    assert seen == pytest.approx([live[1], final] if validation else [])
    for row in rows:
        if samples:
            assert row.to_json()["ema_updates"] == 2
        else:
            assert "ema_updates" not in row.to_json()


def test_joint_ema_report_and_cache(tmp_path):
    args = ["--task", "drop_50"]
    for panel in (_panel(late=True), _panel(4)):
        path = tmp_path / panel.meta().anchor
        panel.write(path)
        args.extend(["--panel", str(path)])
    cfg = dict(model=dict(input_layer="projection", n_layers=0, tasks=["drop_50", "aux"]),
               train=dict(joint=True, aux_weight=0.5, epochs=2, batch_size=32, ema_samples=64))
    _compare(tmp_path, args, cfg)
    for name in ("default", "cache"):
        report = json.loads((tmp_path / name / "train_report.json").read_text())
        steps = sum(math.ceil(a["n_train"] / 32) for a in report["anchors"])
        assert report["parameter_ema"] == dict(decay_samples=64, updates=2 * steps,
            valid_samples=2 * report["metrics"]["n_train"], applied_after_epoch=2)
        assert report["epochs"][-1]["val_auc"] == round(report["metrics"]["val_auc"], 6)
        assert report["early_stopping"]["enabled"] is False
