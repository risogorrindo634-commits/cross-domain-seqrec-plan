"""07§3.2：复核只消费事先登记的模型、问题和时间用途。"""

from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
from adapters.layout import VK
from m8_replay.holdout import ARMS, SEEDS, register
from m8_replay.run import atomic, read


def test_refuse_changed_source(tmp_path):
    question = tmp_path / "question.json"
    clusters = tmp_path / "clusters.json"
    atomic(question, read(Path(__file__).parents[1] / "m8_replay/vk_q6.json"))
    atomic(clusters, {"max_period": 11, "centers": [5, 10, 15, 20]})
    for arm in ARMS:
        for seed in SEEDS:
            d = tmp_path / arm / f"seed_{seed}"
            d.mkdir(parents=True)
            labels = {
                "panel": VK.panel(2),
                "use": "finetune",
                "reads": "labels:drop_50",
                "split": "train",
                "cutoff": 20,
            }
            other = (
                dict(labels, panel=VK.panel(1), cutoff=15)
                if arm == "gbdt"
                else {
                    "panel": VK.panel(2),
                    "use": "norm_stats",
                    "reads": "features",
                    "cutoff": 16,
                }
            )
            atomic(
                d / "train_report.json",
                {
                    "task": "drop_50",
                    "seed": seed,
                    "panels": [VK.panel(2)],
                    "data_usage": [labels, other],
                    "model": {"n_bins": 8 if arm == "ple" else 0},
                },
            )
            for f in ("trees.txt", "config.json", "model.safetensors"):
                (d / f).write_text("测试")

    def freeze():
        register(question, tmp_path, tmp_path / "gbdt", clusters, tmp_path / "plan")

    freeze()
    freeze()
    (tmp_path / "ple/seed_17/model.safetensors").write_text("被替换")
    with pytest.raises(ValueError, match="已有登记"):
        freeze()
    report = tmp_path / "gbdt/seed_17/train_report.json"
    atomic(report, dict(read(report), seed=29))
    with pytest.raises(ValueError, match="种子"):
        freeze()
    atomic(question, dict(read(question), seeds=[17]))
    with pytest.raises(ValueError, match="问题"):
        freeze()
