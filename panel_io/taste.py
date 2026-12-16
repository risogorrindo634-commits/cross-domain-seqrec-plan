"""01 §3、§9。早期三窗和下一窗共享同一个首窗末的曲目坐标系。"""

from panel_io.bridge import YAMBDA_LARGE
from panel_io.item_context import DIM
from panel_io.repertoire import INTERVAL_WIDTH, TRAIN_ENDS, WINDOWS

END = TRAIN_ENDS["A01"]
GROUP = "早期曲目"
FIELDS = (
    *(f"taste_{scope}_{i:02}" for scope in ("all", "qualified") for i in range(DIM)),
    "known_ratio", "qualified_known_ratio", "known_qualified_ratio",
)
WIDTH = INTERVAL_WIDTH + len(FIELDS)
MODES = ("masked", "quality", "all", "coverage")


def check_digest(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("01 §9：早期曲目需要冻结权重的十六进制 SHA-256 摘要")
    return value


def check_frozen(meta):
    """列名相同但方向不同的两套向量不能在多窗训练、推理或独立对照间替换。"""
    if (
        meta.dataset != YAMBDA_LARGE or WINDOWS.get(meta.anchor) != meta.feature_end
        or meta.n_periods != 12 or meta.period_unit != "week"
        or meta.feature_start != meta.feature_end - 11
        or len(meta.columns) != WIDTH or len(meta.fitted) != 1
    ):
        raise ValueError("01 §3、§9：早期曲目只用于同一首窗词表下的 5b 十二周面板")
    ref = meta.fitted[0]
    if ref.name != "item_context" or ref.max_period != END or ref.max_period > meta.feature_end:
        raise ValueError("01 §9：三窗和下一窗均须使用首窗末冻结的曲目向量")
    for i, c in enumerate(meta.columns[INTERVAL_WIDTH:], INTERVAL_WIDTH):
        if (c.name, c.kind, c.transform, c.group) != (f"c_{i:03}", "numeric", "none", GROUP):
            raise ValueError(f"01 §3：早期曲目第 {i} 列必须保留原方向或覆盖率")
    return check_digest(ref.sha256)
