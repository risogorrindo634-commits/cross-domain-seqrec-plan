"""模型层（M3 骨架，M4 实装）。

这个包 import torch，所以 `panel_io` 和 `evaluator` 都不 import 它：M1 的校验器和 M2 的
评测器要能在没有 torch 的机器上跑。

M3 交付的是 `train` / `predict` 的骨架：`net.py` 里的 `PanelNet` 刻意什么都不建模，
只把整条路跑通。M4 换成分段线性数值嵌入 + 按列时间编码 + 跨列混合 + 线性捷径，对外的
三样东西（`forward` 签名、`PARAM_GROUPS`、`load_init`）不变。
"""

from model.config import (
    PARAM_GROUPS,
    ConfigError,
    ModelConfig,
    Recipe,
    TrainConfig,
    load_model_config,
    load_recipe,
    recipe_sha256,
)

__all__ = [
    "PARAM_GROUPS",
    "ConfigError",
    "ModelConfig",
    "Recipe",
    "TrainConfig",
    "load_model_config",
    "load_recipe",
    "recipe_sha256",
]
