"""冻结曲目上下文的列定义和适配器拟合记录。"""

from panel_io.bridge import YAMBDA_EVENTS
from panel_io.listens import BASE, check_base_layout

DIM = 16
DAYS = 7
WIDTH = BASE + DAYS * DIM


def check_days(meta):
    """日行为位置和相对时间单位是分层网络的输入契约。"""
    check_base_layout(meta)
    if (
        meta.dataset not in YAMBDA_EVENTS
        or meta.n_periods != 12
        or meta.period_unit != "week"
        or len(meta.columns) not in (BASE, WIDTH)
    ):
        raise ValueError("01 §3：分层编码器要求 Yambda 的逐日行为与会话列")


def check_context(meta):
    """A03 必须沿用 A02 的冻结向量，不能重新拟合。"""
    check_days(meta)
    expected = {"A01": 11, "A02": 19, "A03": 19}.get(meta.anchor)
    if (
        expected is None
        or len(meta.columns) != WIDTH
        or any(
            (c.name, c.kind, c.group, c.transform)
            != (f"c_{i:03}", "numeric", "日曲目", "none")
            for i, c in enumerate(meta.columns[BASE:], BASE)
        )
        or len(meta.fitted) != 1
        or meta.fitted[0].name != "item_context"
        or meta.fitted[0].max_period != expected
        or expected > meta.feature_end
        or len(meta.fitted[0].sha256 or "") != 64
    ):
        raise ValueError("01 §9：曲目自监督面板的列定义或拟合截止期不符")
    return meta.fitted[0].sha256
