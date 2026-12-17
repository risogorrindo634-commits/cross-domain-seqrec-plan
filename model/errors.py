"""模型层的异常。

单独一个文件，因为 `norm.py`、`embed.py`、`encoder.py`、`mixer.py` 都要抛它，而它们
都被 `net.py` import——放在 `net.py` 里会绕回来。`model.net` 仍然把它再导出一次，
M3 起 `from model.net import ModelError` 的写法不变。
"""

from __future__ import annotations


class ModelError(RuntimeError):
    """模型建不起来、统计量没拟合、或者权重装不进去。"""


class TrainError(RuntimeError):
    """训练跑不下去。"""


__all__ = ["ModelError", "TrainError"]
