"""纯网络候选的配对、平局与缺失值处理。"""

import pytest

from m8_replay.activity import SEEDS, choose


def test_choose_complete_and_paired():
    rows = {k: dict.fromkeys(SEEDS, 0.7) for k in "DCBA"}
    assert choose(rows) == "A"
    rows["C"][29] = 0.8
    assert choose(rows) == "C"
    rows["C"][17] = float("nan")
    with pytest.raises(ValueError):
        choose(rows)
    del rows["C"][17]
    with pytest.raises(ValueError):
        choose(rows)
    del rows["C"]
    with pytest.raises(ValueError):
        choose(rows)


def test_forecast_configuration_and_cutoff(tmp_path):
    import json
    from adapters.layout import VK
    from model.config import ConfigError, load_recipe
    from m8_replay.temporal import check_source

    path = tmp_path / "config.json"
    for w in (-1, 2, "0.1", 0.1):
        path.write_text(json.dumps({"train": {"forecast_weight": w}}))
        with pytest.raises(ConfigError):
            load_recipe(path)
    recipe = load_recipe(None)
    report = {
        "seed": 17,
        "task": "drop_50",
        "panels": [VK.panel(1)],
        "recipe_sha256": recipe.sha256,
        "epochs": [{}] * recipe.train.epochs,
        "data_usage": [
            {
                "panel": VK.panel(1),
                "use": "norm_stats",
                "reads": "features",
                "cutoff": 11,
            },
            {
                "panel": VK.panel(1),
                "use": "finetune",
                "reads": "labels:drop_50",
                "cutoff": 15,
                "split": "train",
            },
        ],
    }
    check_source(report, 17, recipe)
    with pytest.raises(ValueError):
        check_source(report, 29, recipe)
    report["data_usage"][1]["cutoff"] = 20
    with pytest.raises(ValueError):
        check_source(report, 17, recipe)
