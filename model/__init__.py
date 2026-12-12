"""模型层（M4）。

这个包 import torch，所以 `panel_io` 和 `evaluator` 都不 import 它：M1 的校验器和 M2 的
评测器要能在没有 torch 的机器上跑。

M3 这里是 `train` / `predict` 的骨架，`PanelNet` 刻意什么都不建模。M4 把方案 要改的（一）
实装成四块，对外的三样东西（`forward` 签名、`PARAM_GROUPS`、`load_init`）一字不动：

- `columns.py`：列清单（`ColumnPlan`），把 meta 里的列固定成一根列令牌轴；
- `norm.py`：按位置归一化，外加分段线性嵌入的分段点（`QuantileBins`）；
- `embed.py`：分段线性数值嵌入、枚举列查表、历史标签两通道、静态列；
- `encoder.py`：第一条轴，按列沿时间的深度可分离卷积；
- `mixer.py`：第二条轴，跨列混合（按列可加，所以能分块）；
- `net.py`：主干、读出、任务头，和 04 §2.3 那条线性捷径。

M7 还空着的：多任务头（`heads.py`）、簇形状编码、`joint_loss`。它们要第二个锚点和宽列
到位才有东西可对，提前写只能是猜测。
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
